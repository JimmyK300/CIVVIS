"""Recurrent PPO trainer (16-step Truncated BPTT + FP16 AMP) and evaluation adapter.

Phase 1.5 / Phase 2 upgrades:
  - 16-step Truncated BPTT through `CivvisPolicyNet.macro_gru`, fusing multiple
    chunks in parallel per step for high RX 6900 XT occupancy while cleanly
    zeroing hidden state across episode `done` boundaries.
  - Native FP16 AMP (`torch.amp.autocast("cuda", dtype=torch.float16)` +
    `GradScaler`) tuned for AMD RDNA2 (RX 6900 XT), keeping GroupNorm,
    `macro_gru`, `segmented_log_softmax`, and PPO losses in FP32.
  - Turn-level `turn_ticks` tracked across rollouts and `TorchPolicyAdapter`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from civvis_rl import CITY_FEATURE_DIM, GLOBAL_DIM, PLANES, UNIT_FEATURE_DIM
from civvis_rl.model import (
    BatchedDecision,
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    merge_batched_decisions,
    segmented_evaluate,
    segmented_sample_and_logprob,
)


@dataclass
class RewardConfig:
    """Configurable reward shaping:
    - Phase 1 economic opening: `score_delta_scale=0.02`, `terminal_score_scale=1.0`, `terminal_win_bonus=2.0`.
    - Phase 2 tactical combat / Phase 3 full-game: `score_delta_scale=0.0`, `terminal_score_scale=0.0`, `terminal_win_bonus=1.0`.
    """

    score_delta_scale: float = 0.02
    terminal_score_scale: float = 1.0
    terminal_win_bonus: float = 2.0
    rejected_action_penalty: float = -0.005
    step_penalty: float = -0.001


def compute_phase1_reward(
    raw_reward: float,
    terminated: bool,
    truncated: bool,
    info: Dict[str, Any],
    rcfg: RewardConfig,
) -> float:
    r = rcfg.score_delta_scale * float(info.get("score_delta", 0))
    if info.get("actions_this_turn", 0) > 0:
        r += rcfg.step_penalty
    if info.get("last_rejected_error") is not None:
        r += rcfg.rejected_action_penalty
    if terminated or truncated:
        rl_score = float(info.get("score", 0))
        rival_score = float(info.get("lead_rival_score", 0))
        if info.get("rl_won", False):
            r += rcfg.terminal_win_bonus
        elif not info.get("rl_alive", True):
            r -= rcfg.terminal_win_bonus
        elif raw_reward < 0.0 and info.get("victory_type") not in (None, "score"):
            r -= rcfg.terminal_win_bonus
        elif raw_reward < 0.0 and rcfg.terminal_score_scale == 0.0:
            r -= rcfg.terminal_win_bonus
        if rcfg.terminal_score_scale != 0.0:
            r += rcfg.terminal_score_scale * math.tanh((rl_score - rival_score) / 50.0)
    return float(r)


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    max_grad_norm: float = 0.5
    ppo_epochs: int = 3
    minibatch_steps: int = 32  # total rollout time-steps per optimizer step (grouped as BPTT chunks)
    bptt_seq_len: int = 16     # truncated BPTT unroll length through `macro_gru`
    target_kl: Optional[float] = 0.03
    weight_decay: float = 1e-4
    use_amp: bool = True       # FP16 AMP on CUDA/ROCm (disabled automatically on CPU)


@dataclass
class RolloutStep:
    batch_cpu: BatchedDecision
    hidden_in: torch.Tensor   # [B, D] FP32 on CPU
    turn_ticks: torch.Tensor  # [B] bool on CPU (True on new turn / episode start)
    actions: torch.Tensor     # [B] long on CPU
    log_probs: torch.Tensor   # [B] float32 on CPU
    values: torch.Tensor      # [B] float32 on CPU
    rewards: torch.Tensor     # [B] float32 on CPU
    dones: torch.Tensor       # [B] float32 on CPU (1.0 if episode ended after this step)
    active: torch.Tensor      # [B] float32 on CPU (1.0 if env took a real action, 0.0 on auto-reset)


def load_policy_checkpoint(
    path: str | Path,
    device: torch.device,
) -> Tuple[CivvisPolicyNet, Dict[str, Any]]:
    """Load a Phase 2 `CivvisPolicyNet` checkpoint and return `(model, payload)`."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mc = ckpt.get("model_config", {})
    use_choice = bool(mc.get("use_choice_embeddings", "choice_emb_1.weight" in ckpt["model_state"]))
    model = CivvisPolicyNet(
        map_channels=int(mc.get("map_channels", 96)),
        d_model=int(mc.get("d_model", 128)),
        nhead=int(mc.get("nhead", 4)),
        transformer_layers=int(mc.get("transformer_layers", 3)),
        ffn_dim=int(mc.get("ffn_dim", 512)),
        num_loops=int(mc.get("num_loops", 7)),
        use_choice_embeddings=use_choice,
        choice_buckets=int(mc.get("choice_buckets", 2048)),
        choice_extra_dim=int(mc.get("choice_extra_dim", 8)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


class PPOTrainer:
    """Collects vectorized rollouts from `CivvisVecEnv` and runs clipped BPTT PPO updates."""

    def __init__(
        self,
        model: CivvisPolicyNet,
        device: torch.device,
        ppo_cfg: Optional[PPOConfig] = None,
        reward_cfg: Optional[RewardConfig] = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.cfg = ppo_cfg or PPOConfig()
        self.rcfg = reward_cfg or RewardConfig()
        self.use_amp = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            eps=1e-5,
            weight_decay=self.cfg.weight_decay,
        )
        self.total_env_steps = 0
        self.total_updates = 0

    def update(
        self,
        rollout: List[RolloutStep],
        last_values: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute GAE advantages and run `ppo_epochs` clipped Truncated-BPTT PPO updates."""
        T = len(rollout)
        assert T > 0
        B = rollout[0].rewards.shape[0]

        rewards = torch.stack([s.rewards for s in rollout], dim=0)    # [T, B]
        values = torch.stack([s.values for s in rollout], dim=0)      # [T, B]
        dones = torch.stack([s.dones for s in rollout], dim=0)        # [T, B]
        active = torch.stack([s.active for s in rollout], dim=0)      # [T, B]

        advantages = torch.zeros((T, B), dtype=torch.float32)
        last_gae = torch.zeros((B,), dtype=torch.float32)
        next_val = last_values.detach().cpu()

        for t in reversed(range(T)):
            non_term = 1.0 - dones[t]
            delta = rewards[t] + self.cfg.gamma * next_val * non_term - values[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_term * last_gae
            last_gae = last_gae * active[t]
            advantages[t] = last_gae
            next_val = values[t]

        returns = advantages + values

        # Normalize advantages over active transitions only
        act_mask = active > 0.5
        if act_mask.sum() > 1:
            act_adv = advantages[act_mask]
            adv_mean = act_adv.mean()
            adv_std = act_adv.std(unbiased=False).clamp_min(1e-8)
            norm_adv = (advantages - adv_mean) / adv_std
        else:
            norm_adv = advantages

        # Partition 0..T into contiguous BPTT chunks of length L (default 16)
        seq_len = max(1, min(self.cfg.bptt_seq_len, T))
        chunks: List[Tuple[int, int]] = []
        for s in range(0, T, seq_len):
            e = min(s + seq_len, T)
            if active[s:e].sum().item() > 0:
                chunks.append((s, e))

        # Group full-length chunks together to widen each GPU pass while unrolling L steps
        full_chunks = [c for c in chunks if (c[1] - c[0]) == seq_len]
        rem_chunks = [c for c in chunks if (c[1] - c[0]) != seq_len]
        chunks_per_mb = max(1, self.cfg.minibatch_steps // seq_len)

        self.model.train()
        pg_losses, vf_losses, entropies, kls, clip_fracs = [], [], [], [], []
        early_stop = False

        for _epoch in range(self.cfg.ppo_epochs):
            perm_idx = torch.randperm(len(full_chunks)).tolist() if full_chunks else []
            ordered_groups: List[List[Tuple[int, int]]] = []
            for i in range(0, len(perm_idx), chunks_per_mb):
                ordered_groups.append([full_chunks[j] for j in perm_idx[i : i + chunks_per_mb]])
            for rc in rem_chunks:
                ordered_groups.append([rc])

            for group in ordered_groups:
                L_g = group[0][1] - group[0][0]
                starts = [s for s, _ in group]

                self.optimizer.zero_grad(set_to_none=True)

                # Initial hidden state for each chunk in the group: [M * B, D]
                h = torch.cat([rollout[s].hidden_in for s in starts], dim=0).to(
                    self.device, non_blocking=True
                )

                mb_pg_num = torch.zeros((), dtype=torch.float32, device=self.device)
                mb_vf_num = torch.zeros((), dtype=torch.float32, device=self.device)
                mb_ent_num = torch.zeros((), dtype=torch.float32, device=self.device)
                mb_kl_num = torch.zeros((), dtype=torch.float32, device=self.device)
                mb_clip_num = torch.zeros((), dtype=torch.float32, device=self.device)
                mb_denom = torch.zeros((), dtype=torch.float32, device=self.device)

                for k in range(L_g):
                    step_idxs = [s + k for s in starts]
                    if k > 0:
                        prev_dones = torch.cat(
                            [rollout[t - 1].dones for t in step_idxs], dim=0
                        ).to(self.device, non_blocking=True)
                        h = h * (1.0 - prev_dones).unsqueeze(-1)

                    merged_gpu = merge_batched_decisions(
                        [rollout[t].batch_cpu for t in step_idxs]
                    ).to(self.device)
                    ticks = torch.cat([rollout[t].turn_ticks for t in step_idxs], dim=0).to(
                        self.device, non_blocking=True
                    )
                    acts = torch.cat([rollout[t].actions for t in step_idxs], dim=0).to(
                        self.device, non_blocking=True
                    )
                    old_lp = torch.cat([rollout[t].log_probs for t in step_idxs], dim=0).to(
                        self.device, non_blocking=True
                    )
                    old_val = torch.cat([rollout[t].values for t in step_idxs], dim=0).to(
                        self.device, non_blocking=True
                    )
                    mask = torch.cat([rollout[t].active for t in step_idxs], dim=0).to(
                        self.device, non_blocking=True
                    )
                    adv = torch.cat([norm_adv[t] for t in step_idxs], dim=0).to(
                        self.device, non_blocking=True
                    )
                    ret = torch.cat([returns[t] for t in step_idxs], dim=0).to(
                        self.device, non_blocking=True
                    )

                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                        logits, new_val, h = self.model(merged_gpu, h, turn_tick=ticks)

                    # Exact FP32 segmented log-softmax and PPO losses
                    new_lp, ent = segmented_evaluate(
                        logits, merged_gpu.cand_env_idx, merged_gpu.cand_counts, acts
                    )
                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)

                    pg_1 = -adv * ratio
                    pg_2 = -adv * torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
                    mb_pg_num = mb_pg_num + (torch.maximum(pg_1, pg_2) * mask).sum()

                    v_clipped = old_val + (new_val - old_val).clamp(-self.cfg.clip_eps, self.cfg.clip_eps)
                    vf_1 = (new_val - ret).pow(2)
                    vf_2 = (v_clipped - ret).pow(2)
                    mb_vf_num = mb_vf_num + 0.5 * (torch.maximum(vf_1, vf_2) * mask).sum()

                    mb_ent_num = mb_ent_num + (ent * mask).sum()
                    mb_denom = mb_denom + mask.sum()

                    with torch.no_grad():
                        mb_kl_num = mb_kl_num + (((ratio - 1.0) - log_ratio) * mask).sum()
                        mb_clip_num = mb_clip_num + (
                            ((ratio - 1.0).abs() > self.cfg.clip_eps).float() * mask
                        ).sum()

                denom = mb_denom.clamp_min(1.0)
                pg_loss = mb_pg_num / denom
                vf_loss = mb_vf_num / denom
                ent_mean = mb_ent_num / denom
                loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * ent_mean

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                approx_kl = (mb_kl_num / denom).item()
                clip_f = (mb_clip_num / denom).item()

                pg_losses.append(pg_loss.item())
                vf_losses.append(vf_loss.item())
                entropies.append(ent_mean.item())
                kls.append(approx_kl)
                clip_fracs.append(clip_f)

                if self.cfg.target_kl is not None and approx_kl > 1.5 * self.cfg.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break

        self.total_updates += 1
        return {
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "mean_return": float(returns[act_mask].mean().item()) if act_mask.any() else 0.0,
            "early_stop": 1.0 if early_stop else 0.0,
        }

    def save_checkpoint(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "total_env_steps": self.total_env_steps,
            "total_updates": self.total_updates,
            "model_config": {
                "arch_version": 3,
                "map_channels": self.model.map_channels,
                "d_model": self.model.d_model,
                "nhead": self.model.nhead,
                "transformer_layers": self.model.transformer_layers,
                "ffn_dim": self.model.ffn_dim,
                "num_loops": self.model.num_loops,
                "use_choice_embeddings": self.model.use_choice_embeddings,
                "choice_buckets": self.model.choice_buckets,
                "choice_extra_dim": self.model.choice_extra_dim,
                "in_planes": len(PLANES),
                "global_dim": GLOBAL_DIM,
                "unit_dim": UNIT_FEATURE_DIM,
                "city_dim": CITY_FEATURE_DIM,
            },
            "extra": extra or {},
        }
        torch.save(payload, p)


class TorchPolicyAdapter:
    """Runs a `CivvisPolicyNet` inside single-env or vectorized evaluation loops,
    tracking turn-level `turn_tick` for `macro_gru` and optional `TurnCycleGuard`."""

    def __init__(
        self,
        model: CivvisPolicyNet,
        device: torch.device,
        num_envs: int = 1,
        deterministic: bool = True,
        use_cycle_guard: bool = True,
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.num_envs = num_envs
        self.deterministic = deterministic
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.hidden = self.model.init_hidden(num_envs, device)
        self._last_turn = [-1] * num_envs
        self.guard = TurnCycleGuard(num_envs) if use_cycle_guard else None

    def reset_hidden(self, done_mask: Optional[List[bool]] = None) -> None:
        if done_mask is None:
            self.hidden.zero_()
            self._last_turn = [-1] * self.num_envs
            if self.guard is not None:
                for i in range(self.guard.num_envs):
                    self.guard.reset_env(i)
            return
        for i, d in enumerate(done_mask):
            if d:
                self.hidden[i].zero_()
                self._last_turn[i] = -1
                if self.guard is not None:
                    self.guard.reset_env(i)

    @torch.no_grad()
    def act_batch(
        self,
        obs_list: List[Dict[str, Any]],
        legal_list: List[Dict[str, Any]],
    ) -> Tuple[List[int], List[Dict[str, Any]]]:
        ticks_list: List[bool] = []
        for i, obs in enumerate(obs_list):
            t = int(obs["turn"])
            is_new = t != self._last_turn[i]
            self._last_turn[i] = t
            ticks_list.append(is_new)
        turn_ticks = torch.tensor(ticks_list, dtype=torch.bool, device=self.device)

        if self.guard is not None:
            filtered = [
                self.guard.filter_legal(i, int(obs_list[i]["turn"]), legal_list[i], obs_list[i])
                for i in range(len(obs_list))
            ]
        else:
            filtered = legal_list
        batch = collate_decisions(obs_list, filtered, device=self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            logits, _vals, next_h = self.model(batch, self.hidden, turn_tick=turn_ticks)
        local_acts, _lp, _ent = segmented_sample_and_logprob(
            logits, batch.cand_env_idx, batch.cand_counts, deterministic=self.deterministic
        )
        self.hidden = next_h
        local_list = local_acts.cpu().tolist()
        if self.guard is not None:
            orig_acts = [
                self.guard.record_action(i, filtered[i], local_list[i])
                for i in range(len(obs_list))
            ]
        else:
            orig_acts = local_list
        return orig_acts, filtered

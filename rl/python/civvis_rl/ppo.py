"""Recurrent PPO trainer and evaluation adapter for `CivvisPolicyNet`.

Key design choices for Phase 1 (50-turn economic opening):
  - Potential-based step shaping (`score_delta_scale * score_delta`) + terminal
    score margin `tanh((rl_score - rival_score) / 50)` + win/loss bonus so the
    agent gets immediate economic credit assignment while optimizing to beat
    the opponent by Turn 50.
  - Stores compact CPU `BatchedDecision` snapshots per rollout step and moves
    minibatches onto the RX 6900 XT (or CPU) during PPO updates, keeping VRAM
    usage tiny (<500 MB) and updates fast (~5-10 ms/minibatch).
  - Resets per-env GRU hidden state cleanly on `done` boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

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
    """Phase 1 economic-opening reward shaping (set `score_delta_scale=0.0`
    and `terminal_score_scale=0.0` for pure win/loss Phase 3 full-game PPO)."""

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
    minibatch_steps: int = 32  # each step has `num_envs` parallel transitions
    target_kl: Optional[float] = 0.03
    weight_decay: float = 1e-4


@dataclass
class RolloutStep:
    batch_cpu: BatchedDecision
    hidden_in: torch.Tensor   # [B, D] on CPU
    actions: torch.Tensor     # [B] long on CPU
    log_probs: torch.Tensor   # [B] float32 on CPU
    values: torch.Tensor      # [B] float32 on CPU
    rewards: torch.Tensor     # [B] float32 on CPU
    dones: torch.Tensor       # [B] float32 on CPU (1.0 if episode ended after this step)
    active: torch.Tensor      # [B] float32 on CPU (1.0 if env took a real action, 0.0 on auto-reset)


class PPOTrainer:
    """Collects vectorized rollouts from `CivvisVecEnv` and runs clipped PPO updates."""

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
        """Compute GAE advantages and run `ppo_epochs` clipped PPO updates."""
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
            # Zero out non-active placeholder ticks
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

        self.model.train()
        pg_losses, vf_losses, entropies, kls, clip_fracs = [], [], [], [], []
        early_stop = False

        # Process rollout steps in fused wide GPU minibatches (`minibatch_steps * B`
        # decisions per single GPU forward+backward pass) for high RX 6900 XT utilization.
        for _epoch in range(self.cfg.ppo_epochs):
            perm = torch.randperm(T).tolist()
            for start in range(0, T, self.cfg.minibatch_steps):
                mb_indices = perm[start : start + self.cfg.minibatch_steps]
                valid_steps = [t for t in mb_indices if rollout[t].active.sum().item() > 0]
                if not valid_steps:
                    continue

                self.optimizer.zero_grad(set_to_none=True)

                merged_gpu = merge_batched_decisions([rollout[t].batch_cpu for t in valid_steps]).to(
                    self.device
                )
                h_in = torch.cat([rollout[t].hidden_in for t in valid_steps], dim=0).to(self.device)
                acts = torch.cat([rollout[t].actions for t in valid_steps], dim=0).to(self.device)
                old_lp = torch.cat([rollout[t].log_probs for t in valid_steps], dim=0).to(self.device)
                old_val = torch.cat([rollout[t].values for t in valid_steps], dim=0).to(self.device)
                mask = torch.cat([rollout[t].active for t in valid_steps], dim=0).to(self.device)
                adv = torch.cat([norm_adv[t] for t in valid_steps], dim=0).to(self.device)
                ret = torch.cat([returns[t] for t in valid_steps], dim=0).to(self.device)
                denom = mask.sum().clamp_min(1.0)

                logits, new_val, _ = self.model(merged_gpu, h_in)
                new_lp, ent = segmented_evaluate(
                    logits, merged_gpu.cand_env_idx, merged_gpu.cand_counts, acts
                )

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)

                pg_1 = -adv * ratio
                pg_2 = -adv * torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
                pg_loss = (torch.maximum(pg_1, pg_2) * mask).sum() / denom

                v_clipped = old_val + (new_val - old_val).clamp(-self.cfg.clip_eps, self.cfg.clip_eps)
                vf_1 = (new_val - ret).pow(2)
                vf_2 = (v_clipped - ret).pow(2)
                vf_loss = 0.5 * (torch.maximum(vf_1, vf_2) * mask).sum() / denom

                ent_mean = (ent * mask).sum() / denom
                loss = pg_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * ent_mean
                loss.backward()

                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((((ratio - 1.0) - log_ratio) * mask).sum() / denom).item()
                    clip_f = ((((ratio - 1.0).abs() > self.cfg.clip_eps).float() * mask).sum() / denom).item()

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
                "map_channels": self.model.map_channels,
                "d_model": self.model.d_model,
            },
            "extra": extra or {},
        }
        torch.save(payload, p)


class TorchPolicyAdapter:
    """Runs a `CivvisPolicyNet` inside single-env or vectorized evaluation loops."""

    def __init__(
        self,
        model: CivvisPolicyNet,
        device: torch.device,
        num_envs: int = 1,
        deterministic: bool = True,
        use_cycle_guard: bool = True,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.deterministic = deterministic
        self.hidden = self.model.init_hidden(num_envs, device)
        self.guard = TurnCycleGuard(num_envs) if use_cycle_guard else None

    def reset_hidden(self, done_mask: Optional[List[bool]] = None) -> None:
        if done_mask is None:
            self.hidden.zero_()
            if self.guard is not None:
                for i in range(self.guard.num_envs):
                    self.guard.reset_env(i)
            return
        for i, d in enumerate(done_mask):
            if d:
                self.hidden[i].zero_()
                if self.guard is not None:
                    self.guard.reset_env(i)

    @torch.no_grad()
    def act_batch(
        self,
        obs_list: List[Dict[str, Any]],
        legal_list: List[Dict[str, Any]],
    ) -> Tuple[List[int], List[Dict[str, Any]]]:
        if self.guard is not None:
            filtered = [
                self.guard.filter_legal(i, int(obs_list[i]["turn"]), legal_list[i], obs_list[i])
                for i in range(len(obs_list))
            ]
        else:
            filtered = legal_list
        batch = collate_decisions(obs_list, filtered, device=self.device)
        logits, _vals, next_h = self.model(batch, self.hidden)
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

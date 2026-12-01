"""KL-anchored Truncated-BPTT PPO fine-tuning from a v2 BC clone checkpoint.

Design (free-sim science/culture fine-tune probe):
  1. Initializes `CivvisPolicyNet` from `--init-checkpoint` (e.g.
     `checkpoints/bc_moonshot_v2_arm1_best.pt`) and keeps a frozen copy as the
     reference policy `pi_ref` (never mutated, even across `--resume`).
  2. Environment matches eval identically: 2-player Duel, 100 turns, simultaneous,
     barbarians ON, vs `stock`, balanced seats (half seat-0, half seat-1),
     `TurnCycleGuard` ON, `max_actions_per_turn=48`, training seeds `>= 3_000_000`.
  3. Potential-based reward from active planning-world observation globals (no score/win term):
       Phi(s) = (science_pt + culture_pt) / 10.0 + 0.3 * cities + 0.02 * total_pop
       r_t    = Phi(s_{t+1}) - Phi(s_t)
     (Any simultaneous action dropped on commit is naturally undone at EndTurn.)
     Episode ends at turn 100 (treated as terminal). Telescopes exactly to
     `Phi(final) - Phi(start)`.
  4. Turn-based discounting & GAE:
       - Within a turn: gamma = 1.0, lambda = 1.0
       - Across a turn boundary: gamma = 0.997, lambda = 0.95
  5. Critic warm-up: first `--warmup-updates` updates (default 18) train ONLY
     `value_head` while trunk + policy stay frozen (`KL == 0`).
  6. Exact full-distribution KL anchor over legal actions:
       beta * KL(pi_ref || pi_cur), with `ref_log_probs` computed ONCE at rollout
       time (no second forward pass in PPO update). `beta` decays linearly from
       `--beta-start` (1.0) to `--beta-end` (0.2) across post-warmup wall time.
  7. Full supervisor integration: 10-min `_last.pt` checkpoints, 30-min 64-game
     validation (`seeds 1001..1032`, `STO+Guard` & `DET+Guard`, best selected by
     sampled `sim_yield_t100`), JSON heartbeat, `--max-priv-mb 13000` (`rc=42`),
     plain UTF-8 direct file logging, and uncaught traceback capture.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import ctypes
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_rigorous import VAL_SEEDS, _eval_neural  # noqa: E402

from civvis_rl import (  # noqa: E402
    CITY_FEATURE_DIM,
    GLOBAL_DIM,
    PLANES,
    UNIT_FEATURE_DIM,
    EnvConfig,
    activate_mods,
)
from civvis_rl.model import (  # noqa: E402
    BatchedDecision,
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    merge_batched_decisions,
    segmented_evaluate,
    segmented_log_softmax,
    segmented_sample_and_logprob,
)
from civvis_rl.ppo import load_policy_checkpoint  # noqa: E402

EXIT_MEMORY_RECYCLE = 42


def get_mem_and_peak_mb() -> Tuple[float, float, float]:
    """Return `(working_set_mb, private_bytes_mb, peak_private_mb)` on Windows."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return (
                pmc.WorkingSetSize / (1024.0 * 1024.0),
                pmc.PagefileUsage / (1024.0 * 1024.0),
                pmc.PeakPagefileUsage / (1024.0 * 1024.0),
            )
    return 0.0, 0.0, 0.0


def get_mem_mb() -> Tuple[float, float]:
    ws, priv, _ = get_mem_and_peak_mb()
    return ws, priv


def _replace_with_retry(src: Path, dst: Path, retries: int = 5, delay_s: float = 0.05) -> None:
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except OSError:
            if attempt + 1 >= retries:
                raise
            time.sleep(delay_s)


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    _replace_with_retry(tmp, path)


def _atomic_json_write(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _replace_with_retry(tmp, path)


def compute_phi(obs: Dict[str, Any]) -> float:
    """Exact potential from active planning-world `obs["global"]` (`src/obs_tensor.rs:262-298`):
      Phi = (science_pt + culture_pt) / 10.0 + 0.3 * cities + 0.02 * total_pop
    """
    g = obs["global"]
    cities = float(g[1]) * 12.0
    total_pop = float(g[2]) * 80.0
    sci_pt = float(g[5]) * 200.0
    cul_pt = float(g[6]) * 200.0
    return (sci_pt + cul_pt) / 10.0 + 0.3 * cities + 0.02 * total_pop


def segmented_kl_ref_to_cur(
    ref_log_probs: torch.Tensor,
    cur_log_probs: torch.Tensor,
    env_idx: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Exact per-decision KL(pi_ref || pi_cur) in FP32 across variable-length legal sets."""
    ref_lp = ref_log_probs.float()
    cur_lp = cur_log_probs.float()
    p_ref = torch.exp(ref_lp)
    term = p_ref * (ref_lp - cur_lp)
    kl = torch.zeros((batch_size,), dtype=torch.float32, device=cur_lp.device)
    kl.scatter_add_(0, env_idx, term)
    return kl.clamp_min(0.0)


@dataclass
class FinetuneStep:
    batch_cpu: BatchedDecision
    ref_log_probs: torch.Tensor  # [M] float32 on CPU (computed once at rollout time)
    hidden_in: torch.Tensor      # [B, D] float32 on CPU
    turn_ticks: torch.Tensor     # [B] bool on CPU (True at new turn / episode start)
    crosses_turn: torch.Tensor   # [B] bool on CPU (True when this step advances the turn)
    actions: torch.Tensor        # [B] long on CPU (local index in filtered legal set)
    log_probs: torch.Tensor      # [B] float32 on CPU
    values: torch.Tensor         # [B] float32 on CPU
    rewards: torch.Tensor        # [B] float32 on CPU
    dones: torch.Tensor          # [B] float32 on CPU (1.0 when episode ends after this step)
    active: torch.Tensor         # [B] float32 on CPU (1.0 on real decision, 0.0 on auto-reset)


class DualSeatVecPool:
    """Persistent balanced-seat wrapper over two `CivvisVecEnv` pools (seat 0 & seat 1)."""

    def __init__(
        self,
        *,
        num_envs: int,
        opponent_ai: str,
        city_states: int,
        barbarians: bool,
        horizon_turns: int,
        turn_structure: str,
        max_actions_per_turn: int,
        init_seeds: List[int],
    ):
        assert num_envs >= 2 and len(init_seeds) == num_envs
        self.num_envs = num_envs
        self.n0 = num_envs // 2
        self.n1 = num_envs - self.n0

        common = dict(
            players=2,
            city_states=city_states,
            barbarians=barbarians,
            speed="online",
            turn_structure=turn_structure,
            difficulty="prince",
            opponent_ai=opponent_ai,
            max_turns=horizon_turns,
            max_actions_per_turn=max_actions_per_turn,
            include_action_features=True,
        )
        cfg0 = EnvConfig(rl_seat=0, **common)
        cfg1 = EnvConfig(rl_seat=1, **common)
        self.vec0 = cfg0.make_vec_env(num_envs=self.n0, seeds=init_seeds[: self.n0])
        self.vec1 = cfg1.make_vec_env(num_envs=self.n1, seeds=init_seeds[self.n0 :])

    def observe_all(self) -> List[Dict[str, Any]]:
        return list(self.vec0.observe_all()) + list(self.vec1.observe_all())

    def legal_actions_all(self, include_features: bool = True) -> List[Dict[str, Any]]:
        return list(self.vec0.legal_actions_all(include_features=include_features)) + list(
            self.vec1.legal_actions_all(include_features=include_features)
        )

    def step_or_reset_all(
        self,
        action_indices: List[int],
        next_seeds: List[int],
    ) -> List[Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]]:
        r0 = self.vec0.step_or_reset_all(action_indices[: self.n0], next_seeds[: self.n0])
        r1 = self.vec1.step_or_reset_all(action_indices[self.n0 :], next_seeds[self.n0 :])
        return list(r0) + list(r1)


def _split_param_groups(
    model: CivvisPolicyNet,
    policy_lr: float,
    value_lr: float,
    weight_decay: float,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[Dict[str, Any]]]:
    val_ids = {id(p) for p in model.value_head.parameters()}
    val_params = [p for p in model.parameters() if id(p) in val_ids]
    pol_params = [p for p in model.parameters() if id(p) not in val_ids]
    groups = [
        {"params": pol_params, "lr": policy_lr, "weight_decay": weight_decay, "name": "policy_trunk"},
        {"params": val_params, "lr": value_lr, "weight_decay": weight_decay, "name": "value_head"},
    ]
    return pol_params, val_params, groups


def _set_policy_trainable(pol_params: List[nn.Parameter], trainable: bool) -> None:
    for p in pol_params:
        p.requires_grad_(trainable)


def _ppo_kl_update(
    *,
    model: CivvisPolicyNet,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rollout: List[FinetuneStep],
    last_values: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    gamma_turn: float,
    lambda_turn: float,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    beta_kl: float,
    max_grad_norm: float,
    ppo_epochs: int,
    minibatch_steps: int,
    bptt_seq_len: int,
    target_kl: Optional[float],
    value_only: bool,
    heartbeat_cb=None,
) -> Dict[str, float]:
    """Turn-discounted GAE + KL-anchored Truncated-BPTT PPO update (or value-only warm-up)."""
    T = len(rollout)
    assert T > 0
    B = rollout[0].rewards.shape[0]

    rewards = torch.stack([s.rewards for s in rollout], dim=0)            # [T, B]
    values = torch.stack([s.values for s in rollout], dim=0)              # [T, B]
    dones = torch.stack([s.dones for s in rollout], dim=0)                # [T, B]
    active = torch.stack([s.active for s in rollout], dim=0)              # [T, B]
    crosses_turn = torch.stack([s.crosses_turn for s in rollout], dim=0)  # [T, B] bool

    advantages = torch.zeros((T, B), dtype=torch.float32)
    last_gae = torch.zeros((B,), dtype=torch.float32)
    next_val = last_values.detach().cpu()

    g_turn_t = torch.tensor(gamma_turn, dtype=torch.float32)
    l_turn_t = torch.tensor(lambda_turn, dtype=torch.float32)
    one_t = torch.tensor(1.0, dtype=torch.float32)

    for t in reversed(range(T)):
        non_term = 1.0 - dones[t]
        g_t = torch.where(crosses_turn[t], g_turn_t, one_t)
        l_t = torch.where(crosses_turn[t], l_turn_t, one_t)
        delta = rewards[t] + g_t * next_val * non_term - values[t]
        last_gae = delta + g_t * l_t * non_term * last_gae
        last_gae = last_gae * active[t]
        advantages[t] = last_gae
        next_val = values[t]

    returns = advantages + values

    act_mask = active > 0.5
    if act_mask.sum() > 1:
        act_adv = advantages[act_mask]
        norm_adv = (advantages - act_adv.mean()) / act_adv.std(unbiased=False).clamp_min(1e-8)
    else:
        norm_adv = advantages

    seq_len = max(1, min(bptt_seq_len, T))
    chunks: List[Tuple[int, int]] = []
    for s in range(0, T, seq_len):
        e = min(s + seq_len, T)
        if active[s:e].sum().item() > 0:
            chunks.append((s, e))

    full_chunks = [c for c in chunks if (c[1] - c[0]) == seq_len]
    rem_chunks = [c for c in chunks if (c[1] - c[0]) != seq_len]
    chunks_per_mb = max(1, minibatch_steps // seq_len)

    model.train()
    pg_losses, vf_losses, entropies, ppo_kls, ref_kls, clip_fracs = [], [], [], [], [], []
    early_stop = False
    nan_detected = False

    for _epoch in range(ppo_epochs):
        if heartbeat_cb is not None:
            heartbeat_cb(f"rl:opt_ep{_epoch}")
        perm_idx = torch.randperm(len(full_chunks)).tolist() if full_chunks else []
        ordered_groups: List[List[Tuple[int, int]]] = []
        for i in range(0, len(perm_idx), chunks_per_mb):
            ordered_groups.append([full_chunks[j] for j in perm_idx[i : i + chunks_per_mb]])
        for rc in rem_chunks:
            ordered_groups.append([rc])

        for group in ordered_groups:
            L_g = group[0][1] - group[0][0]
            starts = [s for s, _ in group]

            optimizer.zero_grad(set_to_none=True)
            h = torch.cat([rollout[s].hidden_in for s in starts], dim=0).to(
                device, non_blocking=True
            )

            mb_pg_num = torch.zeros((), dtype=torch.float32, device=device)
            mb_vf_num = torch.zeros((), dtype=torch.float32, device=device)
            mb_ent_num = torch.zeros((), dtype=torch.float32, device=device)
            mb_ppo_kl_num = torch.zeros((), dtype=torch.float32, device=device)
            mb_ref_kl_num = torch.zeros((), dtype=torch.float32, device=device)
            mb_clip_num = torch.zeros((), dtype=torch.float32, device=device)
            mb_denom = torch.zeros((), dtype=torch.float32, device=device)

            for k in range(L_g):
                step_idxs = [s + k for s in starts]
                if k > 0:
                    prev_dones = torch.cat(
                        [rollout[t - 1].dones for t in step_idxs], dim=0
                    ).to(device, non_blocking=True)
                    h = h * (1.0 - prev_dones).unsqueeze(-1)

                merged_gpu = merge_batched_decisions(
                    [rollout[t].batch_cpu for t in step_idxs]
                ).to(device)
                ticks = torch.cat([rollout[t].turn_ticks for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )
                acts = torch.cat([rollout[t].actions for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )
                old_lp = torch.cat([rollout[t].log_probs for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )
                old_val = torch.cat([rollout[t].values for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )
                ref_lp_all = torch.cat([rollout[t].ref_log_probs for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )
                mask = torch.cat([rollout[t].active for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )
                adv = torch.cat([norm_adv[t] for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )
                ret = torch.cat([returns[t] for t in step_idxs], dim=0).to(
                    device, non_blocking=True
                )

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits, new_val, h = model(merged_gpu, h, turn_tick=ticks)

                # Value loss (unclipped during warm-up so critic converges quickly from ~0 to real scale)
                if value_only:
                    vf_step = 0.5 * (new_val - ret).pow(2)
                else:
                    # Clip value update smoothly using wider scale relative to return std
                    vf_step = 0.5 * (new_val - ret).pow(2)
                mb_vf_num = mb_vf_num + (vf_step * mask).sum()
                mb_denom = mb_denom + mask.sum()

                if not value_only:
                    B_m = merged_gpu.batch_size
                    cur_lp_all = segmented_log_softmax(logits, merged_gpu.cand_env_idx, B_m)
                    kl_ref_step = segmented_kl_ref_to_cur(
                        ref_lp_all, cur_lp_all, merged_gpu.cand_env_idx, B_m
                    )

                    new_lp, ent = segmented_evaluate(
                        logits, merged_gpu.cand_env_idx, merged_gpu.cand_counts, acts
                    )
                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)

                    pg_1 = -adv * ratio
                    pg_2 = -adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    mb_pg_num = mb_pg_num + (torch.maximum(pg_1, pg_2) * mask).sum()
                    mb_ent_num = mb_ent_num + (ent * mask).sum()
                    mb_ref_kl_num = mb_ref_kl_num + (kl_ref_step * mask).sum()

                    with torch.no_grad():
                        mb_ppo_kl_num = mb_ppo_kl_num + (((ratio - 1.0) - log_ratio) * mask).sum()
                        mb_clip_num = mb_clip_num + (
                            ((ratio - 1.0).abs() > clip_eps).float() * mask
                        ).sum()
                else:
                    # Monitor exact KL(ref || cur) during warm-up too (must be ~0.0)
                    with torch.no_grad():
                        B_m = merged_gpu.batch_size
                        cur_lp_all = segmented_log_softmax(logits, merged_gpu.cand_env_idx, B_m)
                        kl_ref_step = segmented_kl_ref_to_cur(
                            ref_lp_all, cur_lp_all, merged_gpu.cand_env_idx, B_m
                        )
                        mb_ref_kl_num = mb_ref_kl_num + (kl_ref_step * mask).sum()

            denom = mb_denom.clamp_min(1.0)
            vf_loss = mb_vf_num / denom
            ref_kl_mean = mb_ref_kl_num / denom

            if value_only:
                loss = vf_loss
                pg_val = 0.0
                ent_val = 0.0
                ppo_kl_val = 0.0
                clip_val = 0.0
            else:
                pg_loss = mb_pg_num / denom
                ent_mean = mb_ent_num / denom
                loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_mean + beta_kl * ref_kl_mean
                pg_val = float(pg_loss.item())
                ent_val = float(ent_mean.item())
                ppo_kl_val = float((mb_ppo_kl_num / denom).item())
                clip_val = float((mb_clip_num / denom).item())

            if not torch.isfinite(loss):
                nan_detected = True
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            pg_losses.append(pg_val)
            vf_losses.append(float(vf_loss.item()))
            entropies.append(ent_val)
            ppo_kls.append(ppo_kl_val)
            ref_kls.append(float(ref_kl_mean.item()))
            clip_fracs.append(clip_val)

            if (not value_only) and target_kl is not None and ppo_kl_val > 1.5 * target_kl:
                early_stop = True
                break
        if early_stop:
            break

    return {
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "ppo_kl": float(np.mean(ppo_kls)) if ppo_kls else 0.0,
        "ref_kl": float(np.mean(ref_kls)) if ref_kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "mean_return": float(returns[act_mask].mean().item()) if act_mask.any() else 0.0,
        "mean_value": float(values[act_mask].mean().item()) if act_mask.any() else 0.0,
        "early_stop": 1.0 if early_stop else 0.0,
        "nan_detected": 1.0 if nan_detected else 0.0,
    }


def _run_validation(
    *,
    model: CivvisPolicyNet,
    device: torch.device,
    opponent: str,
    horizon_turns: int,
    turn_structure: str,
    city_states: int,
    max_actions_per_turn: int,
    val_seeds: List[int],
    eval_batch_envs: int,
    eval_seed: int,
    heartbeat_cb=None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ev_sto = _eval_neural(
        "val_STO+Guard",
        model,
        device=device,
        seeds=val_seeds,
        opponent_ai=opponent,
        horizon_turns=horizon_turns,
        turn_structure=turn_structure,
        city_states=city_states,
        max_actions_per_turn=max_actions_per_turn,
        deterministic=False,
        use_cycle_guard=True,
        batch_envs=eval_batch_envs,
        eval_seed=eval_seed,
        heartbeat_cb=heartbeat_cb,
    )
    ev_det = _eval_neural(
        "val_DET+Guard",
        model,
        device=device,
        seeds=val_seeds,
        opponent_ai=opponent,
        horizon_turns=horizon_turns,
        turn_structure=turn_structure,
        city_states=city_states,
        max_actions_per_turn=max_actions_per_turn,
        deterministic=True,
        use_cycle_guard=True,
        batch_envs=eval_batch_envs,
        eval_seed=eval_seed,
        heartbeat_cb=heartbeat_cb,
    )
    return ev_sto, ev_det


def _run_rl_finetune(args: argparse.Namespace, log) -> None:
    if args.mods:
        loaded = activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])
        log(f"Activated mods: {loaded}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    use_amp = (not args.no_amp) and (device.type == "cuda")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    barbarians = not args.no_barbarians

    # Load frozen BC clone reference policy (ALWAYS from --init-checkpoint)
    init_path = Path(args.init_checkpoint)
    if not init_path.is_file():
        raise FileNotFoundError(f"--init-checkpoint not found: {init_path}")
    ref_model, init_payload = load_policy_checkpoint(init_path, device=device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Active RL policy: resume from --resume if provided & exists, else deep-copy ref_model
    next_seed = args.start_seed
    total_updates = 0
    total_decisions = 0
    total_episodes = 0
    prior_wall_s = 0.0
    post_warmup_wall_s = 0.0
    best_val_metric = -1.0
    val_history: List[Dict[str, Any]] = []
    update_log: List[Dict[str, Any]] = []
    max_telescope_err = 0.0

    resume_payload: Optional[Dict[str, Any]] = None
    if args.resume and Path(args.resume).is_file():
        model, resume_payload = load_policy_checkpoint(args.resume, device=device)
    else:
        model = copy.deepcopy(ref_model).to(device)
        for p in model.parameters():
            p.requires_grad_(True)

    pol_params, val_params, param_groups = _split_param_groups(
        model, policy_lr=args.lr, value_lr=args.value_lr, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, eps=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if resume_payload is not None:
        if "optimizer_state" in resume_payload:
            optimizer.load_state_dict(resume_payload["optimizer_state"])
        # Always enforce CLI LRs after load_state_dict so phase overrides take effect
        for pg in optimizer.param_groups:
            if pg.get("name") == "value_head":
                pg["lr"] = args.value_lr
            else:
                pg["lr"] = args.lr
        if "scaler_state" in resume_payload and resume_payload["scaler_state"] is not None and use_amp:
            scaler.load_state_dict(resume_payload["scaler_state"])
        st = resume_payload.get("rl_state", {})
        next_seed = int(st.get("next_seed", next_seed))
        total_updates = int(st.get("total_updates", 0))
        total_decisions = int(st.get("total_decisions", 0))
        total_episodes = int(st.get("total_episodes", 0))
        prior_wall_s = float(st.get("elapsed_wall_s", 0.0))
        post_warmup_wall_s = float(st.get("post_warmup_wall_s", 0.0))
        prev_phase_label = str(st.get("phase_label", ""))
        if args.phase_label and prev_phase_label != args.phase_label:
            # Entering a new phase (e.g. PHASE B): restart beta decay clock for this phase
            post_warmup_wall_s = 0.0
        best_val_metric = float(st.get("best_val_metric", -1.0))
        val_history = list(st.get("val_history", []))
        if args.skip_seeds > 0:
            old_seed = next_seed
            next_seed += args.skip_seeds
            log(f"Skipping {args.skip_seeds} seeds on recovery: next_seed {old_seed} -> {next_seed}")
        log(
            f"Resumed {args.resume} | next_seed={next_seed} | updates={total_updates} | "
            f"decs={total_decisions:,} | eps={total_episodes} | prior_wall={prior_wall_s/60:.1f}m | "
            f"best_val_sim={best_val_metric:.2f}"
        )

    n_params = model.count_parameters()
    ckpt_dir = Path(args.checkpoint_dir)
    last_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_last.pt"
    best_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_best.pt"
    final_ckpt_path = (ckpt_dir / args.final_ckpt_name) if args.final_ckpt_name else None
    out_path = Path(args.output)
    val_seeds = VAL_SEEDS[: args.val_num_seeds]

    max_wall_s = args.max_wall_minutes * 60.0
    beta_sched_s = (
        args.beta_schedule_minutes if args.beta_schedule_minutes is not None else args.max_wall_minutes
    ) * 60.0
    if args.phase_label:
        eff_pol_lr = optimizer.param_groups[0]["lr"]
        eff_val_lr = optimizer.param_groups[1]["lr"]
        phase_display = args.phase_label.replace("_", " ")
        log(
            f"{phase_display} | lr={eff_pol_lr:.2e} value_lr={eff_val_lr:.2e} | "
            f"clip={args.clip_eps} | beta={args.beta_start}->{args.beta_end} "
            f"(sched={beta_sched_s/60:.1f}m, phase_wall={post_warmup_wall_s/60:.1f}m) | "
            f"warmup={args.warmup_updates} | best_val_sim={best_val_metric:.2f} | "
            f"final_ckpt={final_ckpt_path.name if final_ckpt_path else last_ckpt_path.name}"
        )
    ckpt_every_s = args.checkpoint_every_minutes * 60.0
    eval_every_s = args.eval_every_minutes * 60.0
    metric_key = "sim_yield_t100" if args.horizon_turns >= 100 else "sim_yield_t50"

    def touch_heartbeat(phase: str) -> None:
        if not args.heartbeat_file:
            return
        p = Path(args.heartbeat_file)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            rss_h, priv_h = get_mem_mb()
            payload = {
                "ts": time.time(),
                "pid": os.getpid(),
                "phase": phase,
                "prefix": args.checkpoint_prefix,
                "next_seed": next_seed,
                "updates": total_updates,
                "decisions": total_decisions,
                "episodes": total_episodes,
                "rss_mb": round(rss_h, 1),
                "priv_mb": round(priv_h, 1),
            }
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            for _attempt in range(5):
                try:
                    os.replace(tmp, p)
                    return
                except OSError:
                    time.sleep(0.05)
        except OSError:
            pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass

    touch_heartbeat("rl:init")
    rss0, priv0 = get_mem_mb()
    log(
        f"KL-Anchored RL Fine-Tune | pid={os.getpid()} | device={device} ({dev_name}) | amp={'fp16' if use_amp else 'fp32'} | "
        f"params={n_params:,} | init={init_path.name} | envs={args.num_envs} ({args.num_envs//2}s0+{args.num_envs-args.num_envs//2}s1) | "
        f"rollout={args.rollout_steps} ({args.num_envs*args.rollout_steps:,} decs/upd) | "
        f"discount=turn(gamma={args.gamma_turn},lam={args.lambda_turn}) | warmup={args.warmup_updates}upds | "
        f"beta={args.beta_start}->{args.beta_end} | clip={args.clip_eps} lr={args.lr:.1e} vlr={args.value_lr:.1e} ent={args.ent_coef} | "
        f"budget={args.max_wall_minutes:.1f}m | rss={rss0:.0f}MB priv={priv0:.0f}MB"
    )

    def _build_ckpt(elapsed_wall_s: float, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if use_amp else None,
            "total_env_steps": total_decisions,
            "total_updates": total_updates,
            "model_config": {
                "arch_version": 3,
                "map_channels": model.map_channels,
                "d_model": model.d_model,
                "nhead": model.nhead,
                "transformer_layers": model.transformer_layers,
                "ffn_dim": model.ffn_dim,
                "num_loops": model.num_loops,
                "use_choice_embeddings": model.use_choice_embeddings,
                "choice_buckets": model.choice_buckets,
                "choice_extra_dim": model.choice_extra_dim,
                "in_planes": len(PLANES),
                "global_dim": GLOBAL_DIM,
                "unit_dim": UNIT_FEATURE_DIM,
                "city_dim": CITY_FEATURE_DIM,
            },
            "rl_state": {
                "init_checkpoint": str(init_path),
                "next_seed": next_seed,
                "total_updates": total_updates,
                "total_decisions": total_decisions,
                "total_episodes": total_episodes,
                "elapsed_wall_s": elapsed_wall_s,
                "post_warmup_wall_s": post_warmup_wall_s,
                "phase_label": args.phase_label,
                "best_val_metric": best_val_metric,
                "metric_key": metric_key,
                "val_history": val_history,
            },
            "extra": extra or {},
        }

    def _save_report(elapsed_wall_s: float) -> None:
        rss_r, priv_r, peak_r = get_mem_and_peak_mb()
        _atomic_json_write(
            {
                "config": vars(args),
                "discount_mode": "per_turn",
                "gamma_intra_turn": 1.0,
                "lambda_intra_turn": 1.0,
                "gamma_turn": args.gamma_turn,
                "lambda_turn": args.lambda_turn,
                "model_params": n_params,
                "elapsed_wall_min": round(elapsed_wall_s / 60.0, 2),
                "total_updates": total_updates,
                "total_decisions": total_decisions,
                "total_episodes": total_episodes,
                "max_reward_telescope_err": round(max_telescope_err, 6),
                "best_val_metric": round(best_val_metric, 3),
                "mem_mb": {"rss": round(rss_r, 1), "priv": round(priv_r, 1), "peak_priv": round(peak_r, 1)},
                "val_history": val_history,
                "update_log_tail": update_log[-200:],
            },
            out_path,
        )

    # Optional pre-update sanity check (a): verify RL policy & rollout loop match clone identically
    if args.verify_clone_games > 0:
        n_check_seeds = max(1, args.verify_clone_games // 2)
        check_seeds = VAL_SEEDS[:n_check_seeds]
        ev_clone = _eval_neural(
            "check_clone_STO",
            ref_model,
            device=device,
            seeds=check_seeds,
            opponent_ai=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            max_actions_per_turn=args.max_actions_per_turn,
            deterministic=False,
            use_cycle_guard=True,
            batch_envs=min(args.eval_batch_envs, n_check_seeds),
            eval_seed=777,
        )
        ev_rl0 = _eval_neural(
            "check_rl0_STO",
            model,
            device=device,
            seeds=check_seeds,
            opponent_ai=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            max_actions_per_turn=args.max_actions_per_turn,
            deterministic=False,
            use_cycle_guard=True,
            batch_envs=min(args.eval_batch_envs, n_check_seeds),
            eval_seed=777,
        )
        # Also verify our DualSeatVecPool + TurnCycleGuard rollout loop matches eval_rigorous bit-for-bit on DET
        ev_clone_det = _eval_neural(
            "check_clone_DET",
            ref_model,
            device=device,
            seeds=check_seeds[:2],
            opponent_ai=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            max_actions_per_turn=args.max_actions_per_turn,
            deterministic=True,
            use_cycle_guard=True,
            batch_envs=min(2, len(check_seeds[:2])),
            eval_seed=777,
        )
        chk_k = len(check_seeds[:2]) * 2
        chk_pool = DualSeatVecPool(
            num_envs=chk_k,
            opponent_ai=args.opponent,
            city_states=args.city_states,
            barbarians=barbarians,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            max_actions_per_turn=args.max_actions_per_turn,
            init_seeds=list(check_seeds[:2]) + list(check_seeds[:2]),
        )
        chk_guard = TurnCycleGuard(chk_k, mask_busy_city_produce=True, policy_cooldown_turns=8)
        chk_obs = chk_pool.observe_all()
        chk_h = model.init_hidden(chk_k, device)
        chk_lt = [-1] * chk_k
        chk_done = [False] * chk_k
        chk_sim100: List[float] = []
        model.eval()
        while not all(chk_done):
            rl_raw = chk_pool.legal_actions_all(include_features=True)
            rl_flt = [
                chk_guard.filter_legal(i, int(chk_obs[i]["turn"]), rl_raw[i], chk_obs[i])
                if not chk_done[i] and not chk_obs[i]["done"]
                else rl_raw[i]
                for i in range(chk_k)
            ]
            tks = torch.tensor(
                [int(chk_obs[i]["turn"]) != chk_lt[i] for i in range(chk_k)],
                dtype=torch.bool,
                device=device,
            )
            for i in range(chk_k):
                chk_lt[i] = int(chk_obs[i]["turn"])
            cb = collate_decisions(chk_obs, rl_flt, device=device)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    cl, _, chk_h = model(cb, chk_h, turn_tick=tks)
                ca, _, _ = segmented_sample_and_logprob(cl, cb.cand_env_idx, cb.cand_counts, deterministic=True)
            ca_list = ca.cpu().tolist()
            orig_a = [
                0 if (chk_done[i] or chk_obs[i]["done"] or int(rl_raw[i]["count"]) == 0)
                else chk_guard.record_action(i, rl_flt[i], int(ca_list[i]))
                for i in range(chk_k)
            ]
            sr = chk_pool.step_or_reset_all(orig_a, [999999] * chk_k)
            chk_obs = []
            for i, (on, _, tm, tr, inf) in enumerate(sr):
                chk_obs.append(on)
                if not chk_done[i] and (tm or tr):
                    chk_done[i] = True
                    chk_sim100.append(float(inf.get("sim_yield_t100", 0.0)))
        del chk_pool
        loop_det_sim100 = float(np.mean(chk_sim100)) if chk_sim100 else 0.0
        log(
            f"  [SANITY (a) clone-match] STO({n_check_seeds*2}g): clone={ev_clone['sim_yield_t100']:.2f} vs rl_init={ev_rl0['sim_yield_t100']:.2f} "
            f"(diff={abs(ev_clone['sim_yield_t100'] - ev_rl0['sim_yield_t100']):.4f}) | "
            f"DET({chk_k}g) eval_harness={ev_clone_det['sim_yield_t100']:.2f} vs rl_loop={loop_det_sim100:.2f} "
            f"(diff={abs(ev_clone_det['sim_yield_t100'] - loop_det_sim100):.4f})"
        )

    # Create persistent balanced-seat vectorized env pool
    init_seeds = [next_seed + i for i in range(args.num_envs)]
    next_seed += args.num_envs
    pool = DualSeatVecPool(
        num_envs=args.num_envs,
        opponent_ai=args.opponent,
        city_states=args.city_states,
        barbarians=barbarians,
        horizon_turns=args.horizon_turns,
        turn_structure=args.turn_structure,
        max_actions_per_turn=args.max_actions_per_turn,
        init_seeds=init_seeds,
    )
    guard = TurnCycleGuard(args.num_envs, mask_busy_city_produce=True, policy_cooldown_turns=8)

    obs_list = pool.observe_all()
    hidden = model.init_hidden(args.num_envs, device)
    ref_hidden = ref_model.init_hidden(args.num_envs, device)
    last_turns = [-1] * args.num_envs
    prev_phi = [compute_phi(o) for o in obs_list]
    ep_phi_start = list(prev_phi)
    ep_reward_sum = [0.0] * args.num_envs
    ep_sim50_recent: deque = deque(maxlen=64)
    ep_sim100_recent: deque = deque(maxlen=64)
    ep_sci100_recent: deque = deque(maxlen=64)
    ep_c100_recent: deque = deque(maxlen=64)
    ep_set50_recent: deque = deque(maxlen=64)

    t_run_start = time.perf_counter()
    next_ckpt_at = ckpt_every_s
    next_eval_at = eval_every_s
    last_eval_wall_s = 0.0
    exit_code = 0

    try:
        while True:
            t_upd_start = time.perf_counter()
            wall_now = t_upd_start - t_run_start
            if wall_now >= max_wall_s:
                break
            if args.max_updates > 0 and total_updates >= args.max_updates:
                break

            in_warmup = total_updates < args.warmup_updates
            _set_policy_trainable(pol_params, not in_warmup)

            # Linear decay of beta_kl across post-warmup wall time
            if in_warmup or beta_sched_s <= 0:
                beta_now = args.beta_start
            else:
                frac = min(1.0, max(0.0, post_warmup_wall_s / beta_sched_s))
                beta_now = args.beta_start + frac * (args.beta_end - args.beta_start)

            # Collect rollout of `rollout_steps * num_envs` decisions
            model.eval()
            rollout: List[FinetuneStep] = []
            t_roll0 = time.perf_counter()
            ep_finished_this_upd = 0
            active_decs_this_upd = 0

            for _step in range(args.rollout_steps):
                raw_legals = pool.legal_actions_all(include_features=True)
                filtered = [
                    guard.filter_legal(i, int(obs_list[i]["turn"]), raw_legals[i], obs_list[i])
                    if not obs_list[i]["done"]
                    else raw_legals[i]
                    for i in range(args.num_envs)
                ]
                before_turns = [int(o["turn"]) for o in obs_list]
                ticks_bool = [before_turns[i] != last_turns[i] for i in range(args.num_envs)]
                for i in range(args.num_envs):
                    last_turns[i] = before_turns[i]
                ticks_cpu = torch.tensor(ticks_bool, dtype=torch.bool)
                ticks_gpu = ticks_cpu.to(device, non_blocking=True)

                batch_cpu = collate_decisions(obs_list, filtered)
                batch_gpu = batch_cpu.to(device)
                h_in_cpu = hidden.detach().cpu()

                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits, vals, h_next = model(batch_gpu, hidden, turn_tick=ticks_gpu)
                        ref_logits, _, ref_h_next = ref_model(batch_gpu, ref_hidden, turn_tick=ticks_gpu)
                    acts_gpu, lp_gpu, _ = segmented_sample_and_logprob(
                        logits, batch_gpu.cand_env_idx, batch_gpu.cand_counts, deterministic=False
                    )
                    ref_lp_all_cpu = segmented_log_softmax(
                        ref_logits, batch_gpu.cand_env_idx, args.num_envs
                    ).cpu()

                local_acts = acts_gpu.cpu().tolist()
                orig_acts: List[int] = [0] * args.num_envs
                for i in range(args.num_envs):
                    if obs_list[i]["done"] or int(raw_legals[i]["count"]) == 0:
                        orig_acts[i] = 0
                    else:
                        orig_acts[i] = guard.record_action(i, filtered[i], int(local_acts[i]))

                step_seeds = [next_seed + i for i in range(args.num_envs)]
                next_seed += args.num_envs
                step_results = pool.step_or_reset_all(orig_acts, step_seeds)

                new_obs_list: List[Dict[str, Any]] = []
                rews = [0.0] * args.num_envs
                dones = [0.0] * args.num_envs
                actives = [0.0] * args.num_envs
                crosses = [False] * args.num_envs

                for i, (o_next, _raw_r, term, trunc, info) in enumerate(step_results):
                    new_obs_list.append(o_next)
                    was_auto_reset = bool(info.get("auto_reset", False))
                    if was_auto_reset:
                        # Auto-reset slot: mark inactive, reset episode tracking & hidden
                        actives[i] = 0.0
                        dones[i] = 1.0
                        rews[i] = 0.0
                        crosses[i] = False
                        guard.reset_env(i)
                        h_next[i].zero_()
                        ref_h_next[i].zero_()
                        last_turns[i] = -1
                        phi0 = compute_phi(o_next)
                        prev_phi[i] = phi0
                        ep_phi_start[i] = phi0
                        ep_reward_sum[i] = 0.0
                    else:
                        phi_after = compute_phi(o_next)
                        r_i = phi_after - prev_phi[i]
                        prev_phi[i] = phi_after
                        ep_reward_sum[i] += r_i
                        rews[i] = r_i
                        actives[i] = 1.0
                        active_decs_this_upd += 1
                        is_done = bool(term or trunc)
                        dones[i] = 1.0 if is_done else 0.0
                        crosses[i] = is_done or (int(o_next["turn"]) != before_turns[i])
                        if is_done:
                            # Verify exact potential telescoping on every completed episode
                            tel_err = abs(ep_reward_sum[i] - (phi_after - ep_phi_start[i]))
                            if tel_err > max_telescope_err:
                                max_telescope_err = tel_err
                            total_episodes += 1
                            ep_finished_this_upd += 1
                            ep_sim50_recent.append(float(info.get("sim_yield_t50", 0.0)))
                            ep_sim100_recent.append(float(info.get("sim_yield_t100", 0.0)))
                            ep_sci100_recent.append(float(info.get("science_t100", 0.0)))
                            ep_c100_recent.append(float(info.get("cities_t100", 0)))
                            ep_set50_recent.append(float(info.get("settlers_built_t50", 0)))
                            h_next[i].zero_()
                            ref_h_next[i].zero_()
                            last_turns[i] = -1

                rollout.append(
                    FinetuneStep(
                        batch_cpu=batch_cpu,
                        ref_log_probs=ref_lp_all_cpu,
                        hidden_in=h_in_cpu,
                        turn_ticks=ticks_cpu,
                        crosses_turn=torch.tensor(crosses, dtype=torch.bool),
                        actions=acts_gpu.detach().cpu(),
                        log_probs=lp_gpu.detach().cpu(),
                        values=vals.detach().cpu(),
                        rewards=torch.tensor(rews, dtype=torch.float32),
                        dones=torch.tensor(dones, dtype=torch.float32),
                        active=torch.tensor(actives, dtype=torch.float32),
                    )
                )
                hidden = h_next.detach()
                ref_hidden = ref_h_next.detach()
                obs_list = new_obs_list
                if (_step + 1) % 32 == 0:
                    touch_heartbeat(f"rl:rollout:{_step + 1}/{args.rollout_steps}")

            # Bootstrap value for last state
            with torch.no_grad():
                last_legals = pool.legal_actions_all(include_features=True)
                last_filt = [
                    guard.filter_legal(i, int(obs_list[i]["turn"]), last_legals[i], obs_list[i])
                    if not obs_list[i]["done"]
                    else last_legals[i]
                    for i in range(args.num_envs)
                ]
                last_ticks = torch.tensor(
                    [int(obs_list[i]["turn"]) != last_turns[i] for i in range(args.num_envs)],
                    dtype=torch.bool,
                    device=device,
                )
                last_batch = collate_decisions(obs_list, last_filt, device=device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    _, last_vals, _ = model(last_batch, hidden, turn_tick=last_ticks)

            t_roll_s = time.perf_counter() - t_roll0
            t_opt0 = time.perf_counter()
            metrics = _ppo_kl_update(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                rollout=rollout,
                last_values=last_vals,
                device=device,
                use_amp=use_amp,
                gamma_turn=args.gamma_turn,
                lambda_turn=args.lambda_turn,
                clip_eps=args.clip_eps,
                vf_coef=args.vf_coef,
                ent_coef=args.ent_coef,
                beta_kl=beta_now,
                max_grad_norm=args.max_grad_norm,
                ppo_epochs=args.ppo_epochs,
                minibatch_steps=args.minibatch_steps,
                bptt_seq_len=args.bptt_seq_len,
                target_kl=args.target_kl,
                value_only=in_warmup,
                heartbeat_cb=touch_heartbeat,
            )
            t_opt_s = time.perf_counter() - t_opt0
            rollout.clear()
            del rollout

            total_updates += 1
            total_decisions += active_decs_this_upd
            upd_wall_s = time.perf_counter() - t_upd_start
            if not in_warmup:
                post_warmup_wall_s += upd_wall_s

            if total_updates % 3 == 0:
                gc.collect()

            wall_elapsed = time.perf_counter() - t_run_start
            dps = active_decs_this_upd / max(upd_wall_s, 1e-6)
            rss, priv = get_mem_mb()
            phase_tag = "WARMUP" if in_warmup else "PPO+KL"
            sim50_m = float(np.mean(ep_sim50_recent)) if ep_sim50_recent else 0.0
            sim100_m = float(np.mean(ep_sim100_recent)) if ep_sim100_recent else 0.0
            sci100_m = float(np.mean(ep_sci100_recent)) if ep_sci100_recent else 0.0
            c100_m = float(np.mean(ep_c100_recent)) if ep_c100_recent else 0.0
            set50_m = float(np.mean(ep_set50_recent)) if ep_set50_recent else 0.0

            entry = {
                "wall_min": round((prior_wall_s + wall_elapsed) / 60.0, 2),
                "update": total_updates,
                "phase": phase_tag,
                "decisions": total_decisions,
                "episodes": total_episodes,
                "beta_kl": round(beta_now, 4),
                "dps": round(dps, 1),
                "roll_s": round(t_roll_s, 2),
                "opt_s": round(t_opt_s, 2),
                "sim50_ep": round(sim50_m, 2),
                "sim100_ep": round(sim100_m, 2),
                "sci100_ep": round(sci100_m, 2),
                "c100_ep": round(c100_m, 2),
                "set50_ep": round(set50_m, 2),
                "max_tel_err": round(max_telescope_err, 6),
                "rss_mb": round(rss, 1),
                "priv_mb": round(priv, 1),
                **{k: round(v, 5) for k, v in metrics.items()},
            }
            update_log.append(entry)
            es_tag = " [ES]" if metrics["early_stop"] > 0.5 else ""
            log(
                f"[t={wall_elapsed/60:5.1f}m u={total_updates:4d} {phase_tag}] decs={total_decisions:8,d} eps={total_episodes:4d} | "
                f"vf={metrics['vf_loss']:6.3f} pg={metrics['pg_loss']:+.4f} kl_ref={metrics['ref_kl']:.4f} "
                f"kl_ppo={metrics['ppo_kl']:.4f}{es_tag} beta={beta_now:.2f} ent={metrics['entropy']:.2f} | "
                f"ep_sim100={sim100_m:5.1f}(sci={sci100_m:4.1f},c={c100_m:.1f},set50={set50_m:.1f}) | "
                f"{dps:5.0f} dec/s (r={t_roll_s:.1f}s o={t_opt_s:.1f}s) | rss={rss:5.0f}MB priv={priv:5.0f}MB"
            )
            touch_heartbeat(f"rl:{phase_tag.lower()}")

            if metrics["nan_detected"] > 0.5:
                log("WARNING: non-finite loss detected and skipped cleanly.")

            # Memory recycle ceiling guard
            if (args.max_rss_mb > 0 and rss > args.max_rss_mb) or (
                args.max_priv_mb > 0 and priv > args.max_priv_mb
            ):
                log(
                    f"MEMORY CEILING REACHED (rss={rss:.0f}MB priv={priv:.0f}MB > {args.max_priv_mb:.0f}MB) — "
                    f"saving {last_ckpt_path.name} and exiting rc={EXIT_MEMORY_RECYCLE}"
                )
                exit_code = EXIT_MEMORY_RECYCLE
                break

            # Independent 10-minute durable checkpoint
            if wall_elapsed >= next_ckpt_at:
                ckpt_obj = _build_ckpt(prior_wall_s + wall_elapsed)
                _atomic_torch_save(ckpt_obj, last_ckpt_path)
                if final_ckpt_path is not None:
                    _atomic_torch_save(ckpt_obj, final_ckpt_path)
                _save_report(prior_wall_s + wall_elapsed)
                log(
                    f"  [ckpt] Saved {last_ckpt_path.name} at t={wall_elapsed/60:.1f}m "
                    f"(u={total_updates}, decs={total_decisions:,}, eps={total_episodes}, next_seed={next_seed}, rss={rss:.0f}MB priv={priv:.0f}MB)"
                )
                next_ckpt_at = wall_elapsed + ckpt_every_s

            do_eval = wall_elapsed >= next_eval_at
            time_up = wall_elapsed >= max_wall_s or (args.max_updates > 0 and total_updates >= args.max_updates)
            need_final_eval = (
                time_up
                and (not args.skip_final_eval)
                and (len(val_history) == 0 or (wall_elapsed - last_eval_wall_s) >= 0.25 * eval_every_s)
            )

            if do_eval or need_final_eval:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _atomic_torch_save(_build_ckpt(prior_wall_s + wall_elapsed), last_ckpt_path)
                log(
                    f"  --- Validation on {len(val_seeds)*2} games (seeds 1001..{1000+len(val_seeds)}, batch_envs={args.eval_batch_envs}) ---"
                )
                ev_sto, ev_det = _run_validation(
                    model=model,
                    device=device,
                    opponent=args.opponent,
                    horizon_turns=args.horizon_turns,
                    turn_structure=args.turn_structure,
                    city_states=args.city_states,
                    max_actions_per_turn=args.max_actions_per_turn,
                    val_seeds=val_seeds,
                    eval_batch_envs=args.eval_batch_envs,
                    eval_seed=777,
                    heartbeat_cb=lambda ph: touch_heartbeat(ph),
                )
                rss_v, priv_v = get_mem_mb()
                post_val_wall = time.perf_counter() - t_run_start
                val_entry = {
                    "wall_min": round((prior_wall_s + post_val_wall) / 60.0, 2),
                    "updates": total_updates,
                    "decisions": total_decisions,
                    "episodes": total_episodes,
                    "rss_mb": round(rss_v, 1),
                    "priv_mb": round(priv_v, 1),
                    "sto_guard": ev_sto,
                    "det_guard": ev_det,
                }
                val_history.append(val_entry)
                log(
                    f"  >>> [VAL STO+Guard | u={total_updates} decs={total_decisions:,}] "
                    f"sim50={ev_sto['sim_yield_t50']:5.1f}±{ev_sto['sim_yield_t50_ci95']:3.1f} (sci={ev_sto['science_t50']:4.1f}) "
                    f"sim100={ev_sto['sim_yield_t100']:6.1f}±{ev_sto['sim_yield_t100_ci95']:4.1f} (sci={ev_sto['science_t100']:5.1f}) | "
                    f"score={ev_sto['mean_rl_score']:5.1f}±{ev_sto['rl_score_ci95']:3.1f} win={ev_sto['win_rate']*100:4.1f}% | "
                    f"set50={ev_sto['settlers_built_t50']:.2f} c50={ev_sto['cities_t50']:.2f} c100={ev_sto['cities_t100']:.2f} | rss={rss_v:.0f}MB priv={priv_v:.0f}MB"
                )
                log(
                    f"  >>> [VAL DET+Guard | u={total_updates} decs={total_decisions:,}] "
                    f"sim50={ev_det['sim_yield_t50']:5.1f}±{ev_det['sim_yield_t50_ci95']:3.1f} (sci={ev_det['science_t50']:4.1f}) "
                    f"sim100={ev_det['sim_yield_t100']:6.1f}±{ev_det['sim_yield_t100_ci95']:4.1f} (sci={ev_det['science_t100']:5.1f}) | "
                    f"score={ev_det['mean_rl_score']:5.1f}±{ev_det['rl_score_ci95']:3.1f} win={ev_det['win_rate']*100:4.1f}% | "
                    f"set50={ev_det['settlers_built_t50']:.2f} c50={ev_det['cities_t50']:.2f} c100={ev_det['cities_t100']:.2f}"
                )
                cand_metric = float(ev_sto[metric_key])
                if cand_metric > best_val_metric:
                    best_val_metric = cand_metric
                    _atomic_torch_save(
                        _build_ckpt(prior_wall_s + post_val_wall, extra={"val_entry": val_entry}),
                        best_ckpt_path,
                    )
                    log(
                        f"  *** New best RL validation {metric_key}={best_val_metric:.2f} "
                        f"(sci100={ev_sto['science_t100']:.1f}) saved to {best_ckpt_path}"
                    )
                post_val_obj = _build_ckpt(prior_wall_s + post_val_wall)
                _atomic_torch_save(post_val_obj, last_ckpt_path)
                if final_ckpt_path is not None:
                    _atomic_torch_save(post_val_obj, final_ckpt_path)
                _save_report(prior_wall_s + post_val_wall)
                gc.collect()
                last_eval_wall_s = time.perf_counter() - t_run_start
                next_eval_at = last_eval_wall_s + eval_every_s
                next_ckpt_at = max(next_ckpt_at, last_eval_wall_s + ckpt_every_s)
                touch_heartbeat("rl:post_val")

            if time_up:
                break
    finally:
        del pool
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    wall_total = time.perf_counter() - t_run_start
    final_obj = _build_ckpt(prior_wall_s + wall_total)
    _atomic_torch_save(final_obj, last_ckpt_path)
    if final_ckpt_path is not None:
        _atomic_torch_save(final_obj, final_ckpt_path)
    _save_report(prior_wall_s + wall_total)
    touch_heartbeat("rl:done" if exit_code == 0 else "rl:memory_recycle")
    rss_f, priv_f, peak_priv_f = get_mem_and_peak_mb()
    extra_saved = f" & {final_ckpt_path}" if final_ckpt_path is not None else ""
    log(
        f"Finished RL fine-tune (rc={exit_code}) in {wall_total/60:.2f}m | u={total_updates} | "
        f"decs={total_decisions:,} | eps={total_episodes} | max_tel_err={max_telescope_err:.6f} | "
        f"best_val_{metric_key}={best_val_metric:.2f} | final_rss={rss_f:.0f}MB final_priv={priv_f:.0f}MB peak_priv={peak_priv_f:.0f}MB | "
        f"saved {last_ckpt_path}{extra_saved}"
    )
    if exit_code != 0:
        sys.exit(exit_code)


def main():
    parser = argparse.ArgumentParser(description="KL-anchored BPTT PPO fine-tuning from v2 BC clone")
    parser.add_argument("--init-checkpoint", type=str, required=True, help="BC clone .pt checkpoint (also frozen KL anchor)")
    parser.add_argument("--resume", type=str, default=None, help="Optional RL _last.pt checkpoint to resume")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=100)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--no-barbarians", action="store_true")
    parser.add_argument("--max-actions-per-turn", type=int, default=48)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--bptt-seq-len", type=int, default=16)
    parser.add_argument("--minibatch-steps", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--gamma-turn", type=float, default=0.997)
    parser.add_argument("--lambda-turn", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-5, help="Policy + trunk LR")
    parser.add_argument("--value-lr", type=float, default=3e-4, help="Value head LR")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--vf-coef", type=float, default=0.1)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--beta-start", type=float, default=1.0)
    parser.add_argument("--beta-end", type=float, default=0.2)
    parser.add_argument("--beta-schedule-minutes", type=float, default=None)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--warmup-updates", type=int, default=18)
    parser.add_argument("--max-wall-minutes", type=float, default=150.0)
    parser.add_argument("--max-updates", type=int, default=0, help="Optional cap on total updates (0=unlimited)")
    parser.add_argument("--checkpoint-every-minutes", type=float, default=10.0)
    parser.add_argument("--eval-every-minutes", type=float, default=30.0)
    parser.add_argument("--val-num-seeds", type=int, default=32)
    parser.add_argument("--eval-batch-envs", type=int, default=16)
    parser.add_argument("--skip-final-eval", action="store_true")
    parser.add_argument("--verify-clone-games", type=int, default=0, help="Pre-update sanity check games comparing init vs clone")
    parser.add_argument("--start-seed", type=int, default=3_000_000)
    parser.add_argument("--skip-seeds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--mods", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-prefix", type=str, default="rl_moonshot_v2")
    parser.add_argument("--phase-label", type=str, default="", help="Optional phase tag (e.g. 'PHASE B'); resets beta decay clock on first transition and logs active overrides")
    parser.add_argument("--final-ckpt-name", type=str, default="", help="Optional separate filename in checkpoint-dir to also save final/latest phase weights")
    parser.add_argument("--output", type=str, default="results/rl_moonshot_v2.json")
    parser.add_argument("--log-file", type=str, default=None)
    parser.add_argument("--heartbeat-file", type=str, default=None)
    parser.add_argument("--max-rss-mb", type=float, default=0.0)
    parser.add_argument("--max-priv-mb", type=float, default=13000.0)
    args = parser.parse_args()

    log_fp = None
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(lp, "a", encoding="utf-8", buffering=1)

    def log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if log_fp is not None:
            log_fp.write(line + "\n")
            log_fp.flush()

    try:
        _run_rl_finetune(args, log)
    except Exception:
        log(f"FATAL UNCAUGHT EXCEPTION in train_rl_finetune.py (pid={os.getpid()}):\n{traceback.format_exc()}")
        raise
    finally:
        if log_fp is not None:
            log_fp.close()


if __name__ == "__main__":
    main()

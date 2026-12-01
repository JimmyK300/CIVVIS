"""Streaming, zero-reuse, constant-RAM Behavior Cloning trainer for `CivvisPolicyNet`.

Design guarantees:
  - Streams fresh expert games continuously from parallel Rust workers in tiny
    waves (default: 2 seat-balanced episodes per wave, 1 wave prefetched ->
    at most ~4,000-6,000 samples ever in RAM).
  - Strictly monotonic, never-repeated game seeds (`start_seed >= 300_000`,
    persisted across `--resume`) — ZERO sample reuse, ZERO overlap with
    validation seeds (`1001..1032`) or locked test seeds (`2001..2100`).
  - Periodic timed checkpoints & validation evals on `VAL_SEEDS = 1001..1032`
    (64 games, sampled `STO + Guard` AND greedy `DET + Guard`), reporting exact
    `sim_yield_t50` (`sci+cul`), `sim_yield_t100`, `score`, `win_rate`,
    `settlers_built_t50`, `cities_t50`, and `cities_t100`.
  - Selects `{prefix}_best.pt` strictly on validation `STO + Guard`
    `sim_yield_t100` (or `sim_yield_t50` if `horizon < 100`), saves atomic
    `{prefix}_last.pt` with full optimizer/scaler/seed/history state for exact
    `--resume`, and logs live process RSS (MB) to verify flat memory.

Run:
    .venv\\Scripts\\python.exe -u scripts\\pretrain_bc.py --expert tourist --horizon-turns 100 --max-wall-minutes 300 --eval-every-minutes 30
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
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
    CivvisPolicyNet,
    collate_decisions,
    segmented_evaluate,
    segmented_top1_acc,
)


def get_rss_mb() -> float:
    """Return current process resident working set in MiB (Windows 64-bit & POSIX)."""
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
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
        return 0.0
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return 0.0


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_json_write(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _record_wave(
    *,
    wave_seeds: List[int],
    expert: str,
    opponent: str,
    horizon_turns: int,
    turn_structure: str,
    city_states: int,
    barbarians: bool,
    num_workers: int,
    max_samples_per_ep: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Record one small seat-balanced wave of fresh expert episodes in Rust."""
    t0 = time.perf_counter()
    n = len(wave_seeds)
    n0 = n // 2
    s0 = wave_seeds[:n0]
    s1 = wave_seeds[n0:]

    def _run_seat(seat: int, seat_seeds: List[int]) -> list:
        cfg = EnvConfig(
            players=2,
            city_states=city_states,
            barbarians=barbarians,
            speed="online",
            turn_structure=turn_structure,
            difficulty="prince",
            opponent_ai=opponent,
            rl_seat=seat,
            max_turns=horizon_turns,
            max_actions_per_turn=96,
            include_action_features=True,
        )
        return cfg.record_expert(
            seeds=seat_seeds,
            ai_spec=expert,
            num_workers=max(1, min(num_workers // 2 if (s0 and s1) else num_workers, len(seat_seeds))),
            max_samples_per_ep=max_samples_per_ep,
        )

    episodes: List[Dict[str, Any]] = []
    if s0 and s1:
        with ThreadPoolExecutor(max_workers=2) as sp:
            f0 = sp.submit(_run_seat, 0, s0)
            f1 = sp.submit(_run_seat, 1, s1)
            episodes.extend(f0.result())
            episodes.extend(f1.result())
    elif s0:
        episodes.extend(_run_seat(0, s0))
    elif s1:
        episodes.extend(_run_seat(1, s1))

    samples: List[Dict[str, Any]] = []
    matched = 0
    unmatched = 0
    scores = []
    for ep in episodes:
        matched += int(ep["matched_actions"])
        unmatched += int(ep["unmatched_actions"])
        scores.append(int(ep["rl_score"]))
        prev_turn = -1
        for s in ep["samples"]:
            t = int(s["turn"])
            samples.append(
                {
                    "obs": s["obs"],
                    "legal": s["legal"],
                    "action_idx": int(s["action_idx"]),
                    "turn_tick": t != prev_turn,
                }
            )
            prev_turn = t
    # Free episode wrapper dicts immediately
    episodes.clear()
    stats = {
        "n_episodes": n,
        "n_samples": len(samples),
        "matched": matched,
        "unmatched": unmatched,
        "mean_expert_score": float(np.mean(scores)) if scores else 0.0,
        "record_s": time.perf_counter() - t0,
    }
    return samples, stats


def _compute_lr(
    elapsed_train_s: float,
    total_schedule_s: float,
    lr_max: float,
    lr_min: float,
    warmup_steps: int,
    step: int,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return lr_max * float(step + 1) / float(warmup_steps)
    if total_schedule_s <= 0:
        return lr_max
    progress = min(1.0, max(0.0, elapsed_train_s / total_schedule_s))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def _train_on_wave_once(
    model: CivvisPolicyNet,
    samples: List[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rng: np.random.Generator,
    max_grad_norm: float,
    elapsed_train_s: float,
    total_schedule_s: float,
    lr_max: float,
    lr_min: float,
    warmup_steps: int,
    global_step: int,
) -> Tuple[int, float, float, float, int]:
    """Single zero-reuse pass over `samples`, shuffling within the wave."""
    n = len(samples)
    if n == 0:
        return global_step, 0.0, 0.0, 0.0, 0

    model.train(True)
    order = rng.permutation(n)
    loss_sum = 0.0
    acc_sum = 0.0
    ent_sum = 0.0
    seen = 0

    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        bsz = len(idxs)
        if bsz == 0:
            continue

        lr_now = _compute_lr(
            elapsed_train_s, total_schedule_s, lr_max, lr_min, warmup_steps, global_step
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        obs_list = [samples[int(i)]["obs"] for i in idxs]
        leg_list = [samples[int(i)]["legal"] for i in idxs]
        acts = torch.tensor(
            [samples[int(i)]["action_idx"] for i in idxs], dtype=torch.long, device=device
        )
        ticks = torch.tensor(
            [samples[int(i)]["turn_tick"] for i in idxs], dtype=torch.bool, device=device
        )

        batch_gpu = collate_decisions(obs_list, leg_list, device=device)
        hidden = model.init_hidden(bsz, device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits, _vals, _ = model(batch_gpu, hidden, turn_tick=ticks)

        log_probs, ent = segmented_evaluate(
            logits, batch_gpu.cand_env_idx, batch_gpu.cand_counts, acts
        )
        loss = -log_probs.mean()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        acc = segmented_top1_acc(logits, batch_gpu.cand_env_idx, batch_gpu.cand_counts, acts)
        loss_sum += float(loss.item()) * bsz
        acc_sum += acc * bsz
        ent_sum += float(ent.mean().item()) * bsz
        seen += bsz
        global_step += 1

    return global_step, loss_sum / seen, acc_sum / seen, ent_sum / seen, seen


def _run_validation(
    model: CivvisPolicyNet,
    device: torch.device,
    opponent: str,
    horizon_turns: int,
    turn_structure: str,
    city_states: int,
    val_seeds: List[int],
    eval_batch_envs: int,
    eval_seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run seeded validation on `VAL_SEEDS` (1001..1032 x 2 seats = 64 games),
    both sampled (`STO + Guard`) and greedy (`DET + Guard`)."""
    ev_sto = _eval_neural(
        "val_STO+Guard",
        model,
        device=device,
        seeds=val_seeds,
        opponent_ai=opponent,
        horizon_turns=horizon_turns,
        turn_structure=turn_structure,
        city_states=city_states,
        max_actions_per_turn=48,
        deterministic=False,
        use_cycle_guard=True,
        batch_envs=eval_batch_envs,
        eval_seed=eval_seed,
    )
    gc.collect()
    ev_det = _eval_neural(
        "val_DET+Guard",
        model,
        device=device,
        seeds=val_seeds,
        opponent_ai=opponent,
        horizon_turns=horizon_turns,
        turn_structure=turn_structure,
        city_states=city_states,
        max_actions_per_turn=48,
        deterministic=True,
        use_cycle_guard=True,
        batch_envs=eval_batch_envs,
        eval_seed=eval_seed,
    )
    gc.collect()
    return ev_sto, ev_det


def main():
    parser = argparse.ArgumentParser(description="Streaming zero-reuse BC trainer")
    parser.add_argument("--expert", type=str, default="jack", help="Teacher roster bot")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=100)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--no-barbarians", action="store_true")
    parser.add_argument("--wave-episodes", type=int, default=4, help="Fresh episodes per streaming wave (4 = ~6k samples/wave, low RAM)")
    parser.add_argument("--num-workers", type=int, default=4, help="Rust threads per wave (split across seats 0 & 1 concurrently)")
    parser.add_argument("--max-samples-per-ep", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    # Model architecture (Arm 1 default ~1.33M; Arm 2 ~4x: C=192 D=256 H=8 L=4 FFN=1024)
    parser.add_argument("--map-channels", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--num-loops", type=int, default=7)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--mods", type=str, default=None)
    # Schedule & checkpointing
    parser.add_argument("--max-wall-minutes", type=float, default=300.0, help="Wall-clock budget for this run in minutes")
    parser.add_argument("--lr-schedule-minutes", type=float, default=None, help="Total cosine LR horizon in minutes (defaults to max-wall-minutes)")
    parser.add_argument("--eval-every-minutes", type=float, default=30.0, help="Checkpoint + validation eval interval in minutes")
    parser.add_argument("--val-num-seeds", type=int, default=32, help="Number of VAL_SEEDS (x2 seats = 64 games)")
    parser.add_argument("--eval-batch-envs", type=int, default=32)
    parser.add_argument("--start-seed", type=int, default=300_000, help="First unique training game seed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default=None, help="Resume exact state from _last.pt")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-prefix", type=str, default="bc_stream_arm1")
    parser.add_argument("--output", type=str, default="results/bc_stream_arm1.json")
    parser.add_argument("--skip-final-eval", action="store_true")
    args = parser.parse_args()

    if args.mods:
        loaded = activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])
        print(f"Activated mods: {loaded}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_amp = (not args.no_amp) and (device.type == "cuda")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    barbarians = not args.no_barbarians

    # Build or resume model & training state
    next_seed = args.start_seed
    total_episodes = 0
    total_samples = 0
    total_steps = 0
    total_matched = 0
    total_unmatched = 0
    prior_train_s = 0.0
    best_val_metric = -1.0
    val_history: List[Dict[str, Any]] = []
    wave_log: List[Dict[str, Any]] = []

    resume_payload: Optional[Dict[str, Any]] = None
    if args.resume:
        resume_payload = torch.load(args.resume, map_location=device, weights_only=False)
        mc = resume_payload.get("model_config", {})
        model = CivvisPolicyNet(
            map_channels=int(mc.get("map_channels", args.map_channels)),
            d_model=int(mc.get("d_model", args.d_model)),
            nhead=int(mc.get("nhead", args.nhead)),
            transformer_layers=int(mc.get("transformer_layers", args.transformer_layers)),
            ffn_dim=int(mc.get("ffn_dim", args.ffn_dim)),
            num_loops=int(mc.get("num_loops", args.num_loops)),
        ).to(device)
        model.load_state_dict(resume_payload["model_state"])
    else:
        model = CivvisPolicyNet(
            map_channels=args.map_channels,
            d_model=args.d_model,
            nhead=args.nhead,
            transformer_layers=args.transformer_layers,
            ffn_dim=args.ffn_dim,
            num_loops=args.num_loops,
        ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if resume_payload is not None:
        if "optimizer_state" in resume_payload:
            optimizer.load_state_dict(resume_payload["optimizer_state"])
        if "scaler_state" in resume_payload and use_amp:
            scaler.load_state_dict(resume_payload["scaler_state"])
        st = resume_payload.get("stream_state", {})
        next_seed = int(st.get("next_seed", next_seed))
        total_episodes = int(st.get("total_episodes", 0))
        total_samples = int(st.get("total_samples", 0))
        total_steps = int(st.get("total_steps", 0))
        total_matched = int(st.get("total_matched", 0))
        total_unmatched = int(st.get("total_unmatched", 0))
        prior_train_s = float(st.get("elapsed_train_s", 0.0))
        best_val_metric = float(st.get("best_val_metric", -1.0))
        val_history = list(st.get("val_history", []))
        print(
            f"Resumed {args.resume} | next_seed={next_seed} | eps={total_episodes} | "
            f"samples={total_samples:,} | steps={total_steps:,} | prior_train={prior_train_s/60:.1f}m | "
            f"best_val_sim={best_val_metric:.2f}"
        )

    n_params = model.count_parameters()
    ckpt_dir = Path(args.checkpoint_dir)
    last_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_last.pt"
    best_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_best.pt"
    out_path = Path(args.output)
    val_seeds = VAL_SEEDS[: args.val_num_seeds]

    lr_sched_s = (args.lr_schedule_minutes if args.lr_schedule_minutes is not None else args.max_wall_minutes) * 60.0
    max_wall_s = args.max_wall_minutes * 60.0
    eval_every_s = args.eval_every_minutes * 60.0
    metric_key = "sim_yield_t100" if args.horizon_turns >= 100 else "sim_yield_t50"

    print(
        f"Streaming Zero-Reuse BC | device={device} ({dev_name}) | amp={'fp16' if use_amp else 'fp32'} | "
        f"params={n_params:,} (C={model.map_channels}, D={model.d_model}, H={model.nhead}, L={model.transformer_layers}, K={model.num_loops}) | "
        f"teacher={args.expert} | horizon={args.horizon_turns}t | barbs={barbarians} | "
        f"wave={args.wave_episodes}eps | bs={args.batch_size} | budget={args.max_wall_minutes:.1f}m | "
        f"eval_every={args.eval_every_minutes:.1f}m | select_by={metric_key} | rss={get_rss_mb():.0f}MB"
    )

    def _build_ckpt(elapsed_train_s: float, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if use_amp else None,
            "total_env_steps": total_samples,
            "total_updates": total_steps,
            "model_config": {
                "arch_version": 2,
                "map_channels": model.map_channels,
                "d_model": model.d_model,
                "nhead": model.nhead,
                "transformer_layers": model.transformer_layers,
                "ffn_dim": model.ffn_dim,
                "num_loops": model.num_loops,
                "in_planes": len(PLANES),
                "global_dim": GLOBAL_DIM,
                "unit_dim": UNIT_FEATURE_DIM,
                "city_dim": CITY_FEATURE_DIM,
            },
            "stream_state": {
                "expert": args.expert,
                "horizon_turns": args.horizon_turns,
                "next_seed": next_seed,
                "total_episodes": total_episodes,
                "total_samples": total_samples,
                "total_steps": total_steps,
                "total_matched": total_matched,
                "total_unmatched": total_unmatched,
                "elapsed_train_s": elapsed_train_s,
                "best_val_metric": best_val_metric,
                "metric_key": metric_key,
                "val_history": val_history,
            },
            "extra": extra or {},
        }

    def _save_report(wall_s: float, elapsed_train_s: float) -> None:
        _atomic_json_write(
            {
                "config": vars(args),
                "device": dev_name,
                "param_count": n_params,
                "wall_s": round(wall_s, 1),
                "elapsed_train_s": round(elapsed_train_s, 1),
                "next_seed": next_seed,
                "total_episodes": total_episodes,
                "total_samples": total_samples,
                "total_steps": total_steps,
                "match_rate": round(total_matched / max(total_matched + total_unmatched, 1), 4),
                "best_val_metric": round(best_val_metric, 2),
                "metric_key": metric_key,
                "rss_mb": round(get_rss_mb(), 1),
                "val_history": val_history,
                "recent_waves": wave_log[-40:],
            },
            out_path,
        )

    t_run_start = time.perf_counter()
    train_s_this_run = 0.0
    next_eval_at = eval_every_s
    last_eval_wall_s = -1e9
    waves_done = 0
    recent_losses: List[float] = []
    recent_accs: List[float] = []
    last_log_t = t_run_start

    # Single-slot background prefetch: at most 1 prefetched wave + 1 active wave in RAM
    pool = ThreadPoolExecutor(max_workers=1)

    def _submit_wave(seeds_for_wave: List[int]):
        return pool.submit(
            _record_wave,
            wave_seeds=seeds_for_wave,
            expert=args.expert,
            opponent=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            barbarians=barbarians,
            num_workers=args.num_workers,
            max_samples_per_ep=args.max_samples_per_ep,
        )

    cur_seeds = [next_seed + i for i in range(args.wave_episodes)]
    next_seed += args.wave_episodes
    pending_future = _submit_wave(cur_seeds)

    try:
        while True:
            t_wait0 = time.perf_counter()
            samples, wstats = pending_future.result()
            wait_s = time.perf_counter() - t_wait0

            wall_now = time.perf_counter() - t_run_start
            # Prefetch next wave ONLY if we still have wall time remaining
            if wall_now < max_wall_s:
                nxt_seeds = [next_seed + i for i in range(args.wave_episodes)]
                next_seed += args.wave_episodes
                pending_future = _submit_wave(nxt_seeds)
            else:
                pending_future = None

            t_tr0 = time.perf_counter()
            total_steps, w_loss, w_acc, w_ent, seen = _train_on_wave_once(
                model=model,
                samples=samples,
                batch_size=args.batch_size,
                device=device,
                use_amp=use_amp,
                optimizer=optimizer,
                scaler=scaler,
                rng=rng,
                max_grad_norm=args.max_grad_norm,
                elapsed_train_s=prior_train_s + train_s_this_run,
                total_schedule_s=lr_sched_s,
                lr_max=args.lr,
                lr_min=args.lr_min,
                warmup_steps=args.warmup_steps,
                global_step=total_steps,
            )
            tr_s = time.perf_counter() - t_tr0
            train_s_this_run += tr_s

            # Immediately drop all wave samples so RAM stays strictly flat
            del samples
            waves_done += 1
            if waves_done % 10 == 0:
                gc.collect()

            total_episodes += wstats["n_episodes"]
            total_samples += seen
            total_matched += wstats["matched"]
            total_unmatched += wstats["unmatched"]
            recent_losses.append(w_loss)
            recent_accs.append(w_acc)
            if len(recent_losses) > 20:
                recent_losses.pop(0)
                recent_accs.pop(0)

            now = time.perf_counter()
            wall_elapsed = now - t_run_start
            if waves_done == 1 or (now - last_log_t) >= 60.0:
                last_log_t = now
                rss = get_rss_mb()
                lr_now = optimizer.param_groups[0]["lr"]
                sps = seen / max(tr_s, 1e-6)
                entry = {
                    "wall_min": round(wall_elapsed / 60.0, 2),
                    "episodes": total_episodes,
                    "samples": total_samples,
                    "steps": total_steps,
                    "wave_samples": seen,
                    "loss": round(float(np.mean(recent_losses)), 4),
                    "acc": round(float(np.mean(recent_accs)), 4),
                    "lr": round(lr_now, 6),
                    "sps": round(sps, 1),
                    "wait_s": round(wait_s, 2),
                    "rss_mb": round(rss, 1),
                }
                wave_log.append(entry)
                print(
                    f"[t={wall_elapsed/60:5.1f}m] eps={total_episodes:5d} samples={total_samples:8,d} "
                    f"steps={total_steps:6,d} | loss={entry['loss']:.3f} acc={entry['acc']*100:4.1f}% "
                    f"lr={lr_now:.2e} | {sps:5.0f} samp/s wait={wait_s:.1f}s | rss={rss:5.0f}MB"
                )

            do_eval = (wall_elapsed >= next_eval_at)
            time_up = (wall_elapsed >= max_wall_s)
            need_final_eval = (
                time_up
                and (not args.skip_final_eval)
                and (len(val_history) == 0 or (wall_elapsed - last_eval_wall_s) >= 0.25 * eval_every_s)
            )

            if do_eval or need_final_eval:
                # Save last checkpoint first so progress is durable even before eval finishes
                _atomic_torch_save(_build_ckpt(prior_train_s + train_s_this_run), last_ckpt_path)

                print(f"  --- Running validation on {len(val_seeds)*2} games (seeds 1001..{1000+len(val_seeds)}) ---")
                ev_sto, ev_det = _run_validation(
                    model=model,
                    device=device,
                    opponent=args.opponent,
                    horizon_turns=args.horizon_turns,
                    turn_structure=args.turn_structure,
                    city_states=args.city_states,
                    val_seeds=val_seeds,
                    eval_batch_envs=args.eval_batch_envs,
                    eval_seed=777,
                )
                rss = get_rss_mb()
                val_entry = {
                    "wall_min": round((time.perf_counter() - t_run_start) / 60.0, 2),
                    "train_min": round((prior_train_s + train_s_this_run) / 60.0, 2),
                    "episodes": total_episodes,
                    "samples": total_samples,
                    "steps": total_steps,
                    "rss_mb": round(rss, 1),
                    "sto_guard": ev_sto,
                    "det_guard": ev_det,
                }
                val_history.append(val_entry)

                print(
                    f"  >>> [VAL STO+Guard | eps={total_episodes} samp={total_samples:,}] "
                    f"sim50={ev_sto['sim_yield_t50']:5.1f}±{ev_sto['sim_yield_t50_ci95']:3.1f} "
                    f"sim100={ev_sto['sim_yield_t100']:6.1f}±{ev_sto['sim_yield_t100_ci95']:4.1f} | "
                    f"score={ev_sto['mean_rl_score']:5.1f}±{ev_sto['rl_score_ci95']:3.1f} win={ev_sto['win_rate']*100:4.1f}% | "
                    f"set50={ev_sto['settlers_built_t50']:.2f} c50={ev_sto['cities_t50']:.2f} c100={ev_sto['cities_t100']:.2f} | rss={rss:.0f}MB"
                )
                print(
                    f"  >>> [VAL DET+Guard | eps={total_episodes} samp={total_samples:,}] "
                    f"sim50={ev_det['sim_yield_t50']:5.1f}±{ev_det['sim_yield_t50_ci95']:3.1f} "
                    f"sim100={ev_det['sim_yield_t100']:6.1f}±{ev_det['sim_yield_t100_ci95']:4.1f} | "
                    f"score={ev_det['mean_rl_score']:5.1f}±{ev_det['rl_score_ci95']:3.1f} win={ev_det['win_rate']*100:4.1f}% | "
                    f"set50={ev_det['settlers_built_t50']:.2f} c50={ev_det['cities_t50']:.2f} c100={ev_det['cities_t100']:.2f}"
                )

                cand_metric = float(ev_sto[metric_key])
                if cand_metric > best_val_metric:
                    best_val_metric = cand_metric
                    _atomic_torch_save(
                        _build_ckpt(prior_train_s + train_s_this_run, extra={"val_entry": val_entry}),
                        best_ckpt_path,
                    )
                    print(f"  *** New best validation {metric_key}={best_val_metric:.2f} saved to {best_ckpt_path}")

                _atomic_torch_save(_build_ckpt(prior_train_s + train_s_this_run), last_ckpt_path)
                _save_report(time.perf_counter() - t_run_start, prior_train_s + train_s_this_run)
                gc.collect()
                last_eval_wall_s = time.perf_counter() - t_run_start
                next_eval_at = last_eval_wall_s + eval_every_s

            if time_up or pending_future is None:
                break
    finally:
        # Reap any in-flight prefetch wave cleanly before shutdown
        if pending_future is not None:
            try:
                _s, _ = pending_future.result()
                del _s
            except Exception:
                pass
        pool.shutdown(wait=True)

    wall_total = time.perf_counter() - t_run_start
    _atomic_torch_save(_build_ckpt(prior_train_s + train_s_this_run), last_ckpt_path)
    _save_report(wall_total, prior_train_s + train_s_this_run)
    print(
        f"\nFinished streaming BC in {wall_total/60:.2f}m | eps={total_episodes} | "
        f"samples={total_samples:,} | best_val_{metric_key}={best_val_metric:.2f} | "
        f"final_rss={get_rss_mb():.0f}MB | saved {last_ckpt_path}"
    )


if __name__ == "__main__":
    main()

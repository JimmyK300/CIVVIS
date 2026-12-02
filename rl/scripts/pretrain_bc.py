"""Streaming, zero-reuse, constant-RAM Behavior Cloning trainer for `CivvisPolicyNet`.

Design guarantees:
  - Streams fresh expert games continuously from parallel Rust workers in tiny
    seat-balanced waves (default: 4 episodes = 2 seat-0 + 2 seat-1 concurrently).
  - Strictly monotonic, never-repeated game seeds (`start_seed >= 300_000`,
    persisted across `--resume`; supports `--skip-seeds K` on supervisor recovery).
  - Abandoned episodes (capped/timed out inside Rust) are dropped, counted, and
    logged with `(seed, seat, reason)` without blocking the wave.
  - Independent atomic `_last.pt` checkpoints every `--checkpoint-every-minutes` (10m)
    AND 64-game validation evals (`1001..1032`, `STO+Guard` & `DET+Guard`) every
    `--eval-every-minutes` (30m), selecting `_best.pt` strictly on validation
    `sim_yield_t100` while also logging `science_t100`, `sim_yield_t50`, `score`,
    `settlers_built_t50`, and `cities_t50`.
  - Plain UTF-8 direct file logging (`--log-file`) and JSON heartbeat updates
    (`--heartbeat-file`) on every wave and every validation chunk.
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
    ExpertRecorderPool,
    activate_mods,
)
from civvis_rl.model import (  # noqa: E402
    CivvisPolicyNet,
    collate_decisions,
    segmented_evaluate,
    segmented_top1_acc,
)

EXIT_MEMORY_RECYCLE = 42


def get_mem_mb() -> Tuple[float, float]:
    """Return `(working_set_mb, private_bytes_mb)` for this process."""
    ws, priv, _peak = get_mem_and_peak_mb()
    return ws, priv


def get_mem_and_peak_mb() -> Tuple[float, float, float]:
    """Return `(working_set_mb, private_bytes_mb, peak_private_bytes_mb)`."""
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
            return (
                pmc.WorkingSetSize / (1024.0 * 1024.0),
                pmc.PagefileUsage / (1024.0 * 1024.0),
                pmc.PeakPagefileUsage / (1024.0 * 1024.0),
            )
        return 0.0, 0.0, 0.0
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return rss, rss, rss
    except Exception:
        return 0.0, 0.0, 0.0


def get_rss_mb() -> float:
    return get_mem_mb()[0]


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


def _record_wave_from_pool(
    recorder_pool: ExpertRecorderPool,
    *,
    wave_seeds: List[int],
    expert: str,
    max_samples_per_ep: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Record one small seat-balanced wave using the persistent `ExpertRecorderPool`
    (zero OS thread creation/destruction per wave -> flat Windows native memory)."""
    t0 = time.perf_counter()
    episodes = recorder_pool.record_wave(
        seeds=wave_seeds,
        ai_spec=expert,
        max_samples_per_ep=max_samples_per_ep,
    )

    samples: List[Dict[str, Any]] = []
    matched = 0
    unmatched = 0
    kept_eps = 0
    abandoned_list: List[Dict[str, Any]] = []
    scores = []

    for ep in episodes:
        if ep.get("abandoned", False):
            abandoned_list.append(
                {
                    "seed": int(ep["seed"]),
                    "seat": int(ep.get("rl_seat", -1)),
                    "turns": int(ep.get("turns", 0)),
                    "reason": str(ep.get("abandon_reason", "unknown")),
                }
            )
            continue
        kept_eps += 1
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

    episodes.clear()
    stats = {
        "n_episodes": kept_eps,
        "abandoned": abandoned_list,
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
    base_wall_s: float,
    total_schedule_s: float,
    lr_max: float,
    lr_min: float,
    warmup_steps: int,
    global_step: int,
) -> Tuple[int, float, float, float, int, List[Dict[str, Any]]]:
    """Single zero-reuse pass over full `batch_size` chunks; returns `< batch_size`
    remainder samples so every GPU pass has a strictly fixed batch size (preventing
    MIOpen from compiling/caching new host solvers for irregular tail shapes)."""
    n = len(samples)
    if n < batch_size:
        return global_step, 0.0, 0.0, 0.0, 0, samples

    model.train(True)
    order = rng.permutation(n)
    n_full = (n // batch_size) * batch_size
    loss_sum = 0.0
    acc_sum = 0.0
    ent_sum = 0.0
    seen = 0
    t_pass_start = time.perf_counter()

    for start in range(0, n_full, batch_size):
        idxs = order[start : start + batch_size]
        bsz = len(idxs)

        lr_now = _compute_lr(
            base_wall_s + (time.perf_counter() - t_pass_start),
            total_schedule_s,
            lr_max,
            lr_min,
            warmup_steps,
            global_step,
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
        # Immediately release consumed sample dicts so wave RAM drains continuously
        for i in idxs:
            samples[int(i)] = None

        batch_gpu = collate_decisions(obs_list, leg_list, device=device)
        del obs_list, leg_list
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

    remainder = [samples[int(i)] for i in order[n_full:]]
    return global_step, loss_sum / seen, acc_sum / seen, ent_sum / seen, seen, remainder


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
    heartbeat_cb=None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    players: int = 2,
    barbarians: bool = True,
    victory_kwargs: Optional[Dict[str, bool]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run seeded validation on `val_seeds` (default 1001..1032 x 2 seats = 64 games),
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
        heartbeat_cb=heartbeat_cb,
        width=width,
        height=height,
        players=players,
        barbarians=barbarians,
        victory_kwargs=victory_kwargs,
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
        heartbeat_cb=heartbeat_cb,
        width=width,
        height=height,
        players=players,
        barbarians=barbarians,
        victory_kwargs=victory_kwargs,
    )
    gc.collect()
    return ev_sto, ev_det


def main():
    parser = argparse.ArgumentParser(description="Streaming zero-reuse BC trainer")
    parser.add_argument("--expert", type=str, default="moonshot", help="Teacher roster bot")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=100)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--players", type=int, default=2, help="Number of major civilizations (default 2)")
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--width", type=int, default=None, help="Optional explicit map width (default: Duel 44)")
    parser.add_argument("--height", type=int, default=None, help="Optional explicit map height (default: Duel 26)")
    parser.add_argument("--no-barbarians", action="store_true")
    parser.add_argument("--sim-victories-only", action="store_true", help="Enable science+culture+score only (religious/diplomatic/domination off)")
    parser.add_argument("--suite-note", type=str, default="", help="Optional suite banner logged at start (e.g. v3 new-suite notice)")
    parser.add_argument("--wave-episodes", type=int, default=2, help="Fresh episodes per streaming wave (2 = 1 seat-0 + 1 seat-1, low peak commit)")
    parser.add_argument("--num-workers", type=int, default=2, help="Persistent Rust recorder workers (alternating seats 0 & 1)")
    parser.add_argument("--max-samples-per-ep", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    # Model architecture (Arm 1 default ~1.33M; Arm 2 ~4.19x: C=192 D=256 H=8 L=4 FFN=1024)
    parser.add_argument("--map-channels", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--num-loops", type=int, default=7)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--mods", type=str, default=None)
    # Schedule, checkpointing, supervisor hooks & UTF-8 logging
    parser.add_argument("--max-wall-minutes", type=float, default=240.0)
    parser.add_argument("--lr-schedule-minutes", type=float, default=None)
    parser.add_argument("--checkpoint-every-minutes", type=float, default=10.0, help="Save _last.pt every N minutes independent of eval")
    parser.add_argument("--eval-every-minutes", type=float, default=30.0, help="Run validation eval every N minutes")
    parser.add_argument("--val-num-seeds", type=int, default=32, help="Number of VAL_SEEDS (x2 seats = 64 games)")
    parser.add_argument("--eval-batch-envs", type=int, default=16)
    parser.add_argument("--start-seed", type=int, default=300_000)
    parser.add_argument("--skip-seeds", type=int, default=0, help="Advance next_seed by K on resume to skip a stalled wave")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-prefix", type=str, default="bc_moonshot_arm1")
    parser.add_argument("--output", type=str, default="results/bc_moonshot_arm1.json")
    parser.add_argument("--log-file", type=str, default=None, help="Append plain UTF-8 log lines directly")
    parser.add_argument("--heartbeat-file", type=str, default=None, help="JSON heartbeat file updated every wave/eval chunk")
    parser.add_argument("--max-rss-mb", type=float, default=0.0, help="Optional Working-Set guard (0=disabled, use --max-priv-mb)")
    parser.add_argument("--max-priv-mb", type=float, default=13000.0, help="Hard Private-Bytes guard (MB): save _last.pt and exit(42) for clean supervisor recycle")
    parser.add_argument("--inject-stall-wave", type=int, default=-1, help="Testing hook: hang forever after wave N without updating heartbeat")
    parser.add_argument("--skip-final-eval", action="store_true")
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
        _run_streaming_bc(args, log)
    except Exception:
        log(f"FATAL UNCAUGHT EXCEPTION in pretrain_bc.py (pid={os.getpid()}):\n{traceback.format_exc()}")
        raise
    finally:
        if log_fp is not None:
            log_fp.close()


def _run_streaming_bc(args: argparse.Namespace, log) -> None:
    if args.mods:
        loaded = activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])
        log(f"Activated mods: {loaded}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    use_amp = (not args.no_amp) and (device.type == "cuda")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    barbarians = not args.no_barbarians
    victory_kwargs = (
        dict(
            victory_science=True,
            victory_culture=True,
            victory_religious=False,
            victory_diplomatic=False,
            victory_domination=False,
            victory_score=True,
        )
        if args.sim_victories_only
        else {}
    )
    map_desc = f"{args.width}x{args.height}" if (args.width and args.height) else "duel(44x26)"
    vic_desc = "sci+cul+score" if args.sim_victories_only else "all"

    next_seed = args.start_seed
    total_episodes = 0
    total_abandoned = 0
    total_samples = 0
    total_steps = 0
    total_matched = 0
    total_unmatched = 0
    prior_train_s = 0.0
    prior_wall_s = 0.0
    best_val_metric = -1.0
    val_history: List[Dict[str, Any]] = []
    abandoned_log: List[Dict[str, Any]] = []
    wave_log: List[Dict[str, Any]] = []

    resume_payload: Optional[Dict[str, Any]] = None
    if args.resume and Path(args.resume).is_file():
        resume_payload = torch.load(args.resume, map_location=device, weights_only=False)
        mc = resume_payload.get("model_config", {})
        use_choice = bool(
            mc.get("use_choice_embeddings", "choice_emb_1.weight" in resume_payload["model_state"])
        )
        model = CivvisPolicyNet(
            map_channels=int(mc.get("map_channels", args.map_channels)),
            d_model=int(mc.get("d_model", args.d_model)),
            nhead=int(mc.get("nhead", args.nhead)),
            transformer_layers=int(mc.get("transformer_layers", args.transformer_layers)),
            ffn_dim=int(mc.get("ffn_dim", args.ffn_dim)),
            num_loops=int(mc.get("num_loops", args.num_loops)),
            use_choice_embeddings=use_choice,
            choice_buckets=int(mc.get("choice_buckets", 2048)),
            choice_extra_dim=int(mc.get("choice_extra_dim", 8)),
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
        if "scaler_state" in resume_payload and resume_payload["scaler_state"] is not None and use_amp:
            scaler.load_state_dict(resume_payload["scaler_state"])
        st = resume_payload.get("stream_state", {})
        next_seed = int(st.get("next_seed", next_seed))
        total_episodes = int(st.get("total_episodes", 0))
        total_abandoned = int(st.get("total_abandoned", 0))
        total_samples = int(st.get("total_samples", 0))
        total_steps = int(st.get("total_steps", 0))
        total_matched = int(st.get("total_matched", 0))
        total_unmatched = int(st.get("total_unmatched", 0))
        prior_train_s = float(st.get("elapsed_train_s", 0.0))
        prior_wall_s = float(st.get("elapsed_wall_s", prior_train_s))
        best_val_metric = float(st.get("best_val_metric", -1.0))
        val_history = list(st.get("val_history", []))
        abandoned_log = list(st.get("abandoned_log", []))
        if args.skip_seeds > 0:
            old_seed = next_seed
            next_seed += args.skip_seeds
            log(f"Skipping {args.skip_seeds} seeds on recovery: next_seed {old_seed} -> {next_seed}")
        log(
            f"Resumed {args.resume} | next_seed={next_seed} | eps={total_episodes} (abandoned={total_abandoned}) | "
            f"samples={total_samples:,} | steps={total_steps:,} | prior_wall={prior_wall_s/60:.1f}m prior_train={prior_train_s/60:.1f}m | "
            f"best_val_sim={best_val_metric:.2f}"
        )
    elif args.skip_seeds > 0:
        next_seed += args.skip_seeds
        log(f"Starting with skip_seeds={args.skip_seeds} -> next_seed={next_seed}")

    n_params = model.count_parameters()
    ckpt_dir = Path(args.checkpoint_dir)
    last_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_last.pt"
    best_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_best.pt"
    out_path = Path(args.output)
    val_seeds = VAL_SEEDS[: args.val_num_seeds]

    lr_sched_s = (args.lr_schedule_minutes if args.lr_schedule_minutes is not None else args.max_wall_minutes) * 60.0
    max_wall_s = args.max_wall_minutes * 60.0
    ckpt_every_s = args.checkpoint_every_minutes * 60.0
    eval_every_s = args.eval_every_minutes * 60.0
    metric_key = "sim_yield_t100" if args.horizon_turns >= 100 else "sim_yield_t50"

    def touch_heartbeat(phase: str, active_seeds: Optional[List[int]] = None) -> None:
        if not args.heartbeat_file:
            return
        p = Path(args.heartbeat_file)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "ts": time.time(),
                "pid": os.getpid(),
                "phase": phase,
                "prefix": args.checkpoint_prefix,
                "next_seed": next_seed,
                "active_seeds": active_seeds or [],
                "episodes": total_episodes,
                "abandoned": total_abandoned,
                "samples": total_samples,
                "steps": total_steps,
                "rss_mb": round(get_rss_mb(), 1),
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

    touch_heartbeat("init")
    log(
        f"Streaming Zero-Reuse BC | pid={os.getpid()} | device={device} ({dev_name}) | amp={'fp16' if use_amp else 'fp32'} | "
        f"params={n_params:,} (C={model.map_channels}, D={model.d_model}, H={model.nhead}, L={model.transformer_layers}, K={model.num_loops}) | "
        f"teacher={args.expert} | horizon={args.horizon_turns}t | map={map_desc} cs={args.city_states} barbs={barbarians} vic={vic_desc} | "
        f"wave={args.wave_episodes}eps workers={args.num_workers} | bs={args.batch_size} | budget={args.max_wall_minutes:.1f}m | "
        f"ckpt_every={args.checkpoint_every_minutes:.1f}m | eval_every={args.eval_every_minutes:.1f}m | "
        f"select_by={metric_key} | rss={get_rss_mb():.0f}MB"
    )
    if args.suite_note:
        log(f"  [SUITE NOTICE] {args.suite_note}")
    elif args.sim_victories_only or (not barbarians) or (args.width is not None):
        log(
            "  [SUITE NOTICE] New v3 suite (seeds 1001..1032 val / 2001..2100 test on v3 map/barbarians/victory settings) — "
            "compare ONLY against the v3 teacher ceiling, not v2 numbers."
        )

    def _build_ckpt(
        elapsed_train_s: float,
        elapsed_wall_s: float,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if use_amp else None,
            "total_env_steps": total_samples,
            "total_updates": total_steps,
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
            "stream_state": {
                "expert": args.expert,
                "horizon_turns": args.horizon_turns,
                "next_seed": next_seed,
                "total_episodes": total_episodes,
                "total_abandoned": total_abandoned,
                "total_samples": total_samples,
                "total_steps": total_steps,
                "total_matched": total_matched,
                "total_unmatched": total_unmatched,
                "elapsed_train_s": elapsed_train_s,
                "elapsed_wall_s": elapsed_wall_s,
                "best_val_metric": best_val_metric,
                "metric_key": metric_key,
                "val_history": val_history,
                "abandoned_log": abandoned_log[-50:],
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
                "total_abandoned": total_abandoned,
                "total_samples": total_samples,
                "total_steps": total_steps,
                "match_rate": round(total_matched / max(total_matched + total_unmatched, 1), 4),
                "best_val_metric": round(best_val_metric, 2),
                "metric_key": metric_key,
                "rss_mb": round(get_rss_mb(), 1),
                "val_history": val_history,
                "abandoned_log": abandoned_log[-50:],
                "recent_waves": wave_log[-40:],
            },
            out_path,
        )

    t_run_start = time.perf_counter()
    train_s_this_run = 0.0
    next_ckpt_at = ckpt_every_s
    next_eval_at = eval_every_s
    last_eval_wall_s = -1e9
    waves_done = 0
    recent_losses: List[float] = []
    recent_accs: List[float] = []
    carry_samples: List[Dict[str, Any]] = []
    exit_code = 0

    # Persistent multi-worker Rust recorder pool (zero thread creation per wave!)
    n_rec_workers = max(2, args.num_workers)
    rec_seats = [i % args.players for i in range(n_rec_workers)]
    recorder_pool = ExpertRecorderPool(
        seats=rec_seats,
        opponent_ai=args.opponent,
        players=args.players,
        width=args.width,
        height=args.height,
        city_states=args.city_states,
        barbarians=barbarians,
        speed="online",
        turn_structure=args.turn_structure,
        difficulty="prince",
        max_turns=args.horizon_turns,
        max_actions_per_turn=96,
        **victory_kwargs,
    )
    pool = ThreadPoolExecutor(max_workers=1)

    def _submit_wave(seeds_for_wave: List[int]):
        return pool.submit(
            _record_wave_from_pool,
            recorder_pool,
            wave_seeds=seeds_for_wave,
            expert=args.expert,
            max_samples_per_ep=args.max_samples_per_ep,
        )

    cur_seeds = [next_seed + i for i in range(args.wave_episodes)]
    next_seed += args.wave_episodes
    pending_future = _submit_wave(cur_seeds)
    pending_seeds = cur_seeds

    try:
        while True:
            t_wait0 = time.perf_counter()
            samples, wstats = pending_future.result()
            consumed_seeds = pending_seeds
            wait_s = time.perf_counter() - t_wait0

            for ab in wstats["abandoned"]:
                total_abandoned += 1
                abandoned_log.append(ab)
                log(
                    f"  ! Abandoned episode dropped: seed={ab['seed']} seat={ab['seat']} "
                    f"turns={ab['turns']} reason={ab['reason']}"
                )

            wall_now = time.perf_counter() - t_run_start
            # Do NOT prefetch another wave if validation or time-cap is about to fire,
            # so zero prefetched sample buffers sit in RAM during validation!
            eval_imminent = (wall_now + 20.0 >= next_eval_at)
            if wall_now < max_wall_s and not eval_imminent:
                nxt_seeds = [next_seed + i for i in range(args.wave_episodes)]
                next_seed += args.wave_episodes
                pending_future = _submit_wave(nxt_seeds)
                pending_seeds = nxt_seeds
            else:
                pending_future = None
                pending_seeds = []

            if carry_samples:
                samples = carry_samples + samples
                carry_samples = []

            t_tr0 = time.perf_counter()
            total_steps, w_loss, w_acc, w_ent, seen, carry_samples = _train_on_wave_once(
                model=model,
                samples=samples,
                batch_size=args.batch_size,
                device=device,
                use_amp=use_amp,
                optimizer=optimizer,
                scaler=scaler,
                rng=rng,
                max_grad_norm=args.max_grad_norm,
                base_wall_s=prior_wall_s + (t_tr0 - t_run_start),
                total_schedule_s=lr_sched_s,
                lr_max=args.lr,
                lr_min=args.lr_min,
                warmup_steps=args.warmup_steps,
                global_step=total_steps,
            )
            tr_s = time.perf_counter() - t_tr0
            train_s_this_run += tr_s

            del samples
            waves_done += 1
            if waves_done % 5 == 0:
                gc.collect()

            total_episodes += wstats["n_episodes"]
            total_samples += seen
            total_matched += wstats["matched"]
            total_unmatched += wstats["unmatched"]
            if seen > 0:
                recent_losses.append(w_loss)
                recent_accs.append(w_acc)
                if len(recent_losses) > 20:
                    recent_losses.pop(0)
                    recent_accs.pop(0)

            touch_heartbeat("train", active_seeds=consumed_seeds)

            # Testing hook for Step 3 injected-stall verification
            if args.inject_stall_wave > 0 and waves_done == args.inject_stall_wave:
                _atomic_torch_save(
                    _build_ckpt(prior_train_s + train_s_this_run, prior_wall_s + (time.perf_counter() - t_run_start)),
                    last_ckpt_path,
                )
                log(f"INJECTED STALL AT wave={waves_done} (next_seed={next_seed}) — sleeping forever without heartbeat!")
                while True:
                    time.sleep(60.0)

            now = time.perf_counter()
            wall_elapsed = now - t_run_start
            rss, priv = get_mem_mb()
            lr_now = optimizer.param_groups[0]["lr"]
            sps = seen / max(tr_s, 1e-6)
            entry = {
                "wall_min": round(wall_elapsed / 60.0, 2),
                "wave": waves_done,
                "episodes": total_episodes,
                "abandoned": total_abandoned,
                "samples": total_samples,
                "steps": total_steps,
                "wave_samples": seen,
                "loss": round(float(np.mean(recent_losses)), 4) if recent_losses else 0.0,
                "acc": round(float(np.mean(recent_accs)), 4) if recent_accs else 0.0,
                "lr": round(lr_now, 6),
                "sps": round(sps, 1),
                "wait_s": round(wait_s, 2),
                "rss_mb": round(rss, 1),
                "priv_mb": round(priv, 1),
            }
            wave_log.append(entry)
            log(
                f"[t={wall_elapsed/60:5.1f}m w={waves_done:4d}] eps={total_episodes:5d} (abn={total_abandoned}) "
                f"samples={total_samples:8,d} steps={total_steps:6,d} | "
                f"loss={entry['loss']:.3f} acc={entry['acc']*100:4.1f}% lr={lr_now:.2e} | "
                f"{sps:5.0f} samp/s wait={wait_s:.1f}s | rss={rss:5.0f}MB priv={priv:5.0f}MB"
            )

            # Hard memory safety guard: recycle cleanly before risking OOM!
            if (args.max_rss_mb > 0 and rss > args.max_rss_mb) or (
                args.max_priv_mb > 0 and priv > args.max_priv_mb
            ):
                log(
                    f"MEMORY CEILING REACHED (rss={rss:.0f}MB > {args.max_rss_mb:.0f}MB or "
                    f"priv={priv:.0f}MB > {args.max_priv_mb:.0f}MB) — saving {last_ckpt_path.name} "
                    f"and exiting with code {EXIT_MEMORY_RECYCLE} for clean supervisor recycle!"
                )
                exit_code = EXIT_MEMORY_RECYCLE
                break

            # Independent 10-minute durable checkpoint save
            if wall_elapsed >= next_ckpt_at:
                _atomic_torch_save(_build_ckpt(prior_train_s + train_s_this_run, prior_wall_s + wall_elapsed), last_ckpt_path)
                _save_report(prior_wall_s + wall_elapsed, prior_train_s + train_s_this_run)
                log(
                    f"  [ckpt] Saved {last_ckpt_path.name} at t={wall_elapsed/60:.1f}m "
                    f"(eps={total_episodes}, samples={total_samples:,}, next_seed={next_seed}, rss={get_rss_mb():.0f}MB)"
                )
                next_ckpt_at = wall_elapsed + ckpt_every_s

            do_eval = (wall_elapsed >= next_eval_at)
            time_up = (wall_elapsed >= max_wall_s)
            need_final_eval = (
                time_up
                and (not args.skip_final_eval)
                and (len(val_history) == 0 or (wall_elapsed - last_eval_wall_s) >= 0.25 * eval_every_s)
            )

            if do_eval or need_final_eval:
                # Reap any in-flight prefetch wave? None should be running because of eval_imminent,
                # and if one was already queued, wait + discard before validation to keep peak commit low.
                if pending_future is not None:
                    _s_drop, _ = pending_future.result()
                    del _s_drop
                    pending_future = None
                    pending_seeds = []
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                _atomic_torch_save(_build_ckpt(prior_train_s + train_s_this_run, prior_wall_s + (time.perf_counter() - t_run_start)), last_ckpt_path)
                log(f"  --- Validation on {len(val_seeds)*2} games (seeds 1001..{1000+len(val_seeds)}, batch_envs={args.eval_batch_envs}) ---")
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
                    heartbeat_cb=lambda ph: touch_heartbeat(ph),
                    width=args.width,
                    height=args.height,
                    players=args.players,
                    barbarians=barbarians,
                    victory_kwargs=victory_kwargs,
                )
                rss, priv = get_mem_mb()
                val_entry = {
                    "wall_min": round((time.perf_counter() - t_run_start) / 60.0, 2),
                    "train_min": round((prior_train_s + train_s_this_run) / 60.0, 2),
                    "episodes": total_episodes,
                    "abandoned": total_abandoned,
                    "samples": total_samples,
                    "steps": total_steps,
                    "rss_mb": round(rss, 1),
                    "priv_mb": round(priv, 1),
                    "sto_guard": ev_sto,
                    "det_guard": ev_det,
                }
                val_history.append(val_entry)

                log(
                    f"  >>> [VAL STO+Guard | eps={total_episodes} samp={total_samples:,}] "
                    f"sim50={ev_sto['sim_yield_t50']:5.1f}±{ev_sto['sim_yield_t50_ci95']:3.1f} (sci={ev_sto['science_t50']:4.1f}) "
                    f"sim100={ev_sto['sim_yield_t100']:6.1f}±{ev_sto['sim_yield_t100_ci95']:4.1f} (sci={ev_sto['science_t100']:5.1f}) | "
                    f"score={ev_sto['mean_rl_score']:5.1f}±{ev_sto['rl_score_ci95']:3.1f} win={ev_sto['win_rate']*100:4.1f}% | "
                    f"set50={ev_sto['settlers_built_t50']:.2f} c50={ev_sto['cities_t50']:.2f} c100={ev_sto['cities_t100']:.2f} | rss={rss:.0f}MB priv={priv:.0f}MB"
                )
                log(
                    f"  >>> [VAL DET+Guard | eps={total_episodes} samp={total_samples:,}] "
                    f"sim50={ev_det['sim_yield_t50']:5.1f}±{ev_det['sim_yield_t50_ci95']:3.1f} (sci={ev_det['science_t50']:4.1f}) "
                    f"sim100={ev_det['sim_yield_t100']:6.1f}±{ev_det['sim_yield_t100_ci95']:4.1f} (sci={ev_det['science_t100']:5.1f}) | "
                    f"score={ev_det['mean_rl_score']:5.1f}±{ev_det['rl_score_ci95']:3.1f} win={ev_det['win_rate']*100:4.1f}% | "
                    f"set50={ev_det['settlers_built_t50']:.2f} c50={ev_det['cities_t50']:.2f} c100={ev_det['cities_t100']:.2f}"
                )

                cand_metric = float(ev_sto[metric_key])
                post_val_wall = time.perf_counter() - t_run_start
                if cand_metric > best_val_metric:
                    best_val_metric = cand_metric
                    _atomic_torch_save(
                        _build_ckpt(
                            prior_train_s + train_s_this_run,
                            prior_wall_s + post_val_wall,
                            extra={"val_entry": val_entry},
                        ),
                        best_ckpt_path,
                    )
                    log(f"  *** New best validation {metric_key}={best_val_metric:.2f} (sci100={ev_sto['science_t100']:.1f}) saved to {best_ckpt_path}")

                _atomic_torch_save(
                    _build_ckpt(prior_train_s + train_s_this_run, prior_wall_s + post_val_wall),
                    last_ckpt_path,
                )
                _save_report(prior_wall_s + post_val_wall, prior_train_s + train_s_this_run)
                gc.collect()
                last_eval_wall_s = time.perf_counter() - t_run_start
                next_eval_at = last_eval_wall_s + eval_every_s
                next_ckpt_at = max(next_ckpt_at, last_eval_wall_s + ckpt_every_s)
                touch_heartbeat("post_val")

                # Re-arm next wave if time still remains after validation!
                if (time.perf_counter() - t_run_start) < max_wall_s and pending_future is None:
                    nxt_seeds = [next_seed + i for i in range(args.wave_episodes)]
                    next_seed += args.wave_episodes
                    pending_future = _submit_wave(nxt_seeds)
                    pending_seeds = nxt_seeds

            if time_up:
                break
            if pending_future is None:
                nxt_seeds = [next_seed + i for i in range(args.wave_episodes)]
                next_seed += args.wave_episodes
                pending_future = _submit_wave(nxt_seeds)
                pending_seeds = nxt_seeds
    finally:
        if pending_future is not None:
            try:
                _s, _ = pending_future.result()
                del _s
            except Exception:
                pass
        pool.shutdown(wait=True)
        del recorder_pool

    wall_total = time.perf_counter() - t_run_start
    _atomic_torch_save(_build_ckpt(prior_train_s + train_s_this_run, prior_wall_s + wall_total), last_ckpt_path)
    _save_report(prior_wall_s + wall_total, prior_train_s + train_s_this_run)
    touch_heartbeat("done" if exit_code == 0 else "memory_recycle")
    rss_f, priv_f, peak_priv_f = get_mem_and_peak_mb()
    log(
        f"Finished streaming BC (rc={exit_code}) in {wall_total/60:.2f}m | eps={total_episodes} (abn={total_abandoned}) | "
        f"samples={total_samples:,} | best_val_{metric_key}={best_val_metric:.2f} | "
        f"final_rss={rss_f:.0f}MB final_priv={priv_f:.0f}MB peak_priv={peak_priv_f:.0f}MB | saved {last_ckpt_path}"
    )
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()

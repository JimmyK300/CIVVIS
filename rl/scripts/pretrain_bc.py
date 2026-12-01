"""Behavior Cloning (BC) warm-start for `CivvisPolicyNet` from CIVVIS built-in experts (`jack`/`stock`).

Collects seat-balanced expert episodes in parallel Rust worker threads via
`record_expert_episodes` (including 1-hex `Action::Move` decomposition of
`Action::MoveTo`), packs samples into fast GPU batches, trains with FP16 AMP
+ exact FP32 segmented cross-entropy, saves `checkpoints/bc_warmstart.pt`,
and evaluates immediately on the held-out canonical Phase 0 Suite A!

Run:
    .venv\\Scripts\\python.exe -u scripts\\pretrain_bc.py --episodes 24 --epochs 6 --expert jack
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_phase1 import CANONICAL_EVAL_SEEDS, evaluate_on_canonical_suite  # noqa: E402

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


def _flatten_samples(episodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten episodes into `(obs, legal, action_idx, turn_tick)` dicts."""
    out: List[Dict[str, Any]] = []
    for ep in episodes:
        prev_turn = -1
        for s in ep["samples"]:
            t = int(s["turn"])
            out.append(
                {
                    "obs": s["obs"],
                    "legal": s["legal"],
                    "action_idx": int(s["action_idx"]),
                    "turn_tick": t != prev_turn,
                }
            )
            prev_turn = t
    return out


def _run_epoch(
    model: CivvisPolicyNet,
    samples: List[Dict[str, Any]],
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    rng: np.random.Generator | None = None,
    max_grad_norm: float = 1.0,
) -> Tuple[float, float, float]:
    """Run one train or eval epoch over BC samples. Returns `(loss, top1_acc, entropy)`."""
    n = len(samples)
    if n == 0:
        return 0.0, 0.0, 0.0

    is_train = optimizer is not None
    model.train(is_train)

    order = rng.permutation(n) if (is_train and rng is not None) else np.arange(n)
    total_loss = 0.0
    total_correct = 0.0
    total_ent = 0.0
    total_count = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            obs_list = [samples[int(i)]["obs"] for i in idxs]
            leg_list = [samples[int(i)]["legal"] for i in idxs]
            acts = torch.tensor(
                [samples[int(i)]["action_idx"] for i in idxs],
                dtype=torch.long,
                device=device,
            )
            ticks = torch.tensor(
                [samples[int(i)]["turn_tick"] for i in idxs],
                dtype=torch.bool,
                device=device,
            )
            bsz = len(idxs)
            batch_gpu = collate_decisions(obs_list, leg_list, device=device)
            hidden = model.init_hidden(bsz, device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, _vals, _ = model(batch_gpu, hidden, turn_tick=ticks)

            log_probs, ent = segmented_evaluate(
                logits, batch_gpu.cand_env_idx, batch_gpu.cand_counts, acts
            )
            loss = -log_probs.mean()

            if is_train:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()

            acc = segmented_top1_acc(logits, batch_gpu.cand_env_idx, batch_gpu.cand_counts, acts)
            total_loss += float(loss.item()) * bsz
            total_correct += acc * bsz
            total_ent += float(ent.mean().item()) * bsz
            total_count += bsz

    return total_loss / total_count, total_correct / total_count, total_ent / total_count


def main():
    parser = argparse.ArgumentParser(description="Behavior Cloning warm-start from CIVVIS built-in expert")
    parser.add_argument("--expert", type=str, default="jack", help="Built-in expert AI (jack, stock, ...)")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--episodes", type=int, default=24, help="Total seat-balanced expert episodes")
    parser.add_argument("--horizon-turns", type=int, default=50)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-samples-per-ep", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--map-channels", type=int, default=96)
    parser.add_argument("--num-loops", type=int, default=7)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--mods", type=str, default=None, help="Comma-separated CIVVIS mod dirs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/bc_warmstart.pt")
    parser.add_argument("--output", type=str, default="results/bc_warmstart.json")
    args = parser.parse_args()

    if args.mods:
        loaded = activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])
        print(f"Activated mods: {loaded}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = (not args.no_amp) and (device.type == "cuda")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    # Collect seat-balanced episodes (disjoint from canonical 1001..1008)
    n0 = args.episodes // 2
    n1 = args.episodes - n0
    seeds0 = [200_000 + i for i in range(n0)]
    seeds1 = [200_000 + n0 + i for i in range(n1)]

    t_rec0 = time.perf_counter()
    episodes: List[Dict[str, Any]] = []
    for seat, seat_seeds in ((0, seeds0), (1, seeds1)):
        if not seat_seeds:
            continue
        cfg = EnvConfig(
            players=2,
            city_states=args.city_states,
            speed="online",
            turn_structure=args.turn_structure,
            difficulty="prince",
            opponent_ai=args.opponent,
            rl_seat=seat,
            max_turns=args.horizon_turns,
            max_actions_per_turn=96,
            include_action_features=True,
        )
        episodes.extend(
            cfg.record_expert(
                seeds=seat_seeds,
                ai_spec=args.expert,
                num_workers=args.num_workers,
                max_samples_per_ep=args.max_samples_per_ep,
            )
        )
    rec_s = time.perf_counter() - t_rec0

    matched = sum(int(ep["matched_actions"]) for ep in episodes)
    unmatched = sum(int(ep["unmatched_actions"]) for ep in episodes)
    match_rate = matched / max(matched + unmatched, 1)
    mean_exp_score = float(np.mean([ep["rl_score"] for ep in episodes]))
    mean_riv_score = float(np.mean([ep["rival_score"] for ep in episodes]))
    exp_win_rate = float(np.mean([1.0 if ep["rl_won"] else 0.0 for ep in episodes]))

    # Train/Val split by episode (prevents state leakage between train and val)
    val_eps = max(1, int(round(0.15 * len(episodes)))) if len(episodes) >= 4 else 1
    train_samples = _flatten_samples(episodes[:-val_eps])
    val_samples = _flatten_samples(episodes[-val_eps:])

    model = CivvisPolicyNet(map_channels=args.map_channels, num_loops=args.num_loops).to(device)
    n_params = model.count_parameters()
    print(
        f"BC Warm-Start | device={device} ({dev_name}) | amp={'fp16' if use_amp else 'fp32'} | "
        f"params={n_params:,} | expert={args.expert} | eps={len(episodes)} ({rec_s:.1f}s)"
    )
    print(
        f"  Expert stats: win={exp_win_rate*100:.1f}% | score={mean_exp_score:.1f} vs {mean_riv_score:.1f} | "
        f"match={matched}/{matched+unmatched} ({match_rate*100:.1f}%) | "
        f"train_samples={len(train_samples):,} | val_samples={len(val_samples):,}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state = None
    t_train0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_ep0 = time.perf_counter()
        tr_loss, tr_acc, tr_ent = _run_epoch(
            model,
            train_samples,
            batch_size=args.batch_size,
            device=device,
            use_amp=use_amp,
            optimizer=optimizer,
            scaler=scaler,
            rng=rng,
        )
        va_loss, va_acc, va_ent = _run_epoch(
            model,
            val_samples,
            batch_size=args.batch_size,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step()
        ep_s = time.perf_counter() - t_ep0
        row = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "train_ent": round(tr_ent, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
            "val_ent": round(va_ent, 4),
            "elapsed_s": round(ep_s, 2),
        }
        history.append(row)
        print(
            f"  [BC ep={epoch:2d}/{args.epochs}] tr_loss={tr_loss:.3f} tr_acc={tr_acc*100:5.1f}% | "
            f"va_loss={va_loss:.3f} va_acc={va_acc*100:5.1f}% | ent={va_ent:.2f} | {ep_s:.1f}s"
        )
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    train_s = time.perf_counter() - t_train0

    ev_det = None
    ev_sto = None
    if not args.skip_eval:
        ev_det = evaluate_on_canonical_suite(
            model,
            device=device,
            opponent_ai=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            max_actions_per_turn=48,
            deterministic=True,
            seeds=CANONICAL_EVAL_SEEDS,
        )
        ev_sto = evaluate_on_canonical_suite(
            model,
            device=device,
            opponent_ai=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            max_actions_per_turn=48,
            deterministic=False,
            seeds=CANONICAL_EVAL_SEEDS,
        )
        print(
            f"  >>> [BC Eval DET vs {args.opponent}] win={ev_det['win_rate']*100:5.1f}% | "
            f"score={ev_det['mean_rl_score']:5.1f} vs {ev_det['mean_rival_score']:5.1f} "
            f"(ratio={ev_det['score_ratio']:.2f}) | acts={ev_det['mean_total_actions']:.0f} | "
            f"top={ev_det['top_actions'][:5]}"
        )
        print(
            f"  >>> [BC Eval STO vs {args.opponent}] win={ev_sto['win_rate']*100:5.1f}% | "
            f"score={ev_sto['mean_rl_score']:5.1f} vs {ev_sto['mean_rival_score']:5.1f} "
            f"(ratio={ev_sto['score_ratio']:.2f}) | acts={ev_sto['mean_total_actions']:.0f}"
        )

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "total_env_steps": 0,
            "total_updates": 0,
            "model_config": {
                "arch_version": 2,
                "map_channels": model.map_channels,
                "d_model": model.d_model,
                "num_loops": model.num_loops,
                "in_planes": len(PLANES),
                "global_dim": GLOBAL_DIM,
                "unit_dim": UNIT_FEATURE_DIM,
                "city_dim": CITY_FEATURE_DIM,
            },
            "extra": {
                "source": "bc_warmstart",
                "expert": args.expert,
                "episodes": len(episodes),
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "match_rate": round(match_rate, 4),
                "best_val_loss": round(best_val_loss, 4),
                "eval_det": ev_det,
                "eval_sto": ev_sto,
            },
        },
        ckpt_path,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "config": vars(args),
        "device": dev_name,
        "param_count": n_params,
        "record_s": round(rec_s, 2),
        "train_s": round(train_s, 2),
        "expert_stats": {
            "episodes": len(episodes),
            "win_rate": round(exp_win_rate, 4),
            "mean_rl_score": round(mean_exp_score, 1),
            "mean_rival_score": round(mean_riv_score, 1),
            "matched_actions": matched,
            "unmatched_actions": unmatched,
            "match_rate": round(match_rate, 4),
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
        },
        "history": history,
        "eval_det": ev_det,
        "eval_sto": ev_sto,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved BC checkpoint to {ckpt_path.resolve()} and report to {out_path.resolve()}")


if __name__ == "__main__":
    main()

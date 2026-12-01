"""Evaluate any saved `CivvisPolicyNet` checkpoint on the canonical Phase 0 Suite A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

# Ensure sibling `train_phase1` helper is importable when invoked as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_phase1 import CANONICAL_EVAL_SEEDS, evaluate_on_canonical_suite  # noqa: E402
from civvis_rl import activate_mods  # noqa: E402
from civvis_rl.ppo import load_policy_checkpoint  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on canonical Suite A")
    parser.add_argument("checkpoints", nargs="+", help="Path(s) to .pt checkpoint files")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=50)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--max-actions-per-turn", type=int, default=48)
    parser.add_argument("--mods", type=str, default=None, help="Comma-separated CIVVIS mod dirs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.mods:
        loaded = activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])
        print(f"Activated mods: {loaded}")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    for ckpt_path in args.checkpoints:
        model, ckpt = load_policy_checkpoint(ckpt_path, device=device)

        ev_det = evaluate_on_canonical_suite(
            model,
            device=device,
            opponent_ai=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            max_actions_per_turn=args.max_actions_per_turn,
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
            max_actions_per_turn=args.max_actions_per_turn,
            deterministic=False,
            seeds=CANONICAL_EVAL_SEEDS,
        )
        entry = {
            "checkpoint": str(ckpt_path),
            "total_env_steps": int(ckpt.get("total_env_steps", 0)),
            "total_updates": int(ckpt.get("total_updates", 0)),
            "deterministic": ev_det,
            "stochastic": ev_sto,
        }
        results.append(entry)
        print(
            f"=== {ckpt_path} (updates={entry['total_updates']}, steps={entry['total_env_steps']:,}) ==="
        )
        print(
            f"  DET: win={ev_det['win_rate']*100:5.1f}% | score={ev_det['mean_rl_score']:5.1f} "
            f"vs {ev_det['mean_rival_score']:5.1f} (ratio={ev_det['score_ratio']:.2f}) | "
            f"acts={ev_det['mean_total_actions']:.0f} | top={ev_det['top_actions']}"
        )
        print(
            f"  STO: win={ev_sto['win_rate']*100:5.1f}% | score={ev_sto['mean_rl_score']:5.1f} "
            f"vs {ev_sto['mean_rival_score']:5.1f} (ratio={ev_sto['score_ratio']:.2f}) | "
            f"acts={ev_sto['mean_total_actions']:.0f} | top={ev_sto['top_actions']}"
        )

    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

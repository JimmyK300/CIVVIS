"""Phase 0 Reproducible Evaluation Harness against CIVVIS's Built-In AI.

Establishes a deterministic, seat-swapped evaluation suite on 1v1 Duel Pangaea
(Online speed, simultaneous turns) so every future RL checkpoint (Phase 1..4)
can be measured against the exact same seeds, seats, and built-in opponents:

  - Suite A (Phase 1 Economic Opening, 50-turn horizon):
      Python RL-loop baselines (`end_turn_only`, `random_legal`, `simple_priority`)
      and built-in `wheels` / `stock` measured by Turn-50 score, score ratio vs
      opponent, and cities/population proxy.
  - Suite B (Full-Game 1v1 Ladder, 250-turn Online cap, paired seats 0 & 1):
      Reproducible win-rate reference rungs:
        1. `wheels` (BasicAi) vs `stock` (AdvancedAi, Prince)
        2. `stock` vs `stock` (Prince parity sanity check — should be ~50%)
        3. `jack` (Deployment fog-honest AI) vs `stock` (Prince)
        4. `stock` (unhandicapped) vs `stock` (Deity handicap via `handicap_exempt`)

Run:
    .venv\\Scripts\\python.exe scripts\\eval_baseline.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from civvis_rl import EnvConfig, run_builtin_matches
from civvis_rl.baselines import EndTurnOnlyPolicy, RandomLegalPolicy, SimplePriorityPolicy


def evaluate_python_policy_opening(
    policy_name: str,
    policy_factory: Callable[[int], Any],
    seeds: List[int],
    opponent_ai: str,
    horizon_turns: int,
    turn_structure: str,
    city_states: int,
    num_envs: int,
) -> Dict[str, Any]:
    """Evaluate a Python RL policy over paired seats (rl_seat=0 and rl_seat=1)."""
    records = []
    t0 = time.perf_counter()
    for rl_seat in (0, 1):
        cfg = EnvConfig(
            players=2,
            city_states=city_states,
            speed="online",
            turn_structure=turn_structure,
            difficulty="prince",
            opponent_ai=opponent_ai,
            rl_seat=rl_seat,
            max_turns=horizon_turns,
            include_action_features=False,
        )
        # Process seeds in chunks of `num_envs` in parallel.
        for start in range(0, len(seeds), num_envs):
            batch_seeds = seeds[start : start + num_envs]
            k = len(batch_seeds)
            vec = cfg.make_vec_env(num_envs=k, seeds=batch_seeds)
            policies = [policy_factory(s * 17 + rl_seat) for s in batch_seeds]
            done = [False] * k
            last_info = [None] * k
            obs_list = vec.observe_all()
            while not all(done):
                legals = vec.legal_actions_all(include_features=False)
                acts = []
                for i in range(k):
                    if done[i] or obs_list[i]["done"]:
                        done[i] = True
                        acts.append(0)
                    else:
                        acts.append(policies[i].act(obs_list[i], legals[i]))
                if all(done):
                    break
                stepped = vec.step_or_reset_all(acts, batch_seeds)
                new_obs = []
                for i, (obs, _rew, term, trunc, info) in enumerate(stepped):
                    new_obs.append(obs)
                    if not done[i]:
                        last_info[i] = info
                        if term or trunc:
                            done[i] = True
                obs_list = new_obs
            for i, s in enumerate(batch_seeds):
                inf = last_info[i] or {}
                records.append(
                    {
                        "seed": s,
                        "rl_seat": rl_seat,
                        "turn": int(inf.get("turn", 0)),
                        "rl_won": bool(inf.get("rl_won", False)),
                        "rl_alive": bool(inf.get("rl_alive", True)),
                        "rl_score": int(inf.get("score", 0)),
                        "rival_score": int(inf.get("lead_rival_score", 0)),
                        "score_margin": int(inf.get("score", 0)) - int(inf.get("lead_rival_score", 0)),
                        "sim_dropped": int(inf.get("sim_dropped", 0)),
                    }
                )

    elapsed_s = time.perf_counter() - t0
    n = len(records)
    wins = sum(1 for r in records if r["rl_won"])
    mean_rl = sum(r["rl_score"] for r in records) / max(n, 1)
    mean_rival = sum(r["rival_score"] for r in records) / max(n, 1)
    summary = {
        "policy": policy_name,
        "opponent": opponent_ai,
        "horizon_turns": horizon_turns,
        "turn_structure": turn_structure,
        "games": n,
        "wins": wins,
        "win_rate": round(wins / max(n, 1), 4),
        "mean_rl_score": round(mean_rl, 1),
        "mean_rival_score": round(mean_rival, 1),
        "mean_score_margin": round(mean_rl - mean_rival, 1),
        "score_ratio": round(mean_rl / max(mean_rival, 1e-9), 3),
        "elapsed_s": round(elapsed_s, 2),
        "records": records,
    }
    print(
        f"[Opening {horizon_turns}t] {policy_name:16s} vs {opponent_ai:6s} | "
        f"games={n:2d} | win={summary['win_rate']*100:5.1f}% | "
        f"score={mean_rl:5.1f} vs {mean_rival:5.1f} (ratio={summary['score_ratio']:.2f}) | "
        f"{elapsed_s:5.1f}s"
    )
    return summary


def evaluate_builtin_rung(
    label: str,
    rl_seat_ai: str,
    opponent_ai: str,
    difficulty: str,
    seeds: List[int],
    turn_structure: str,
    city_states: int,
    max_turns: int,
    num_workers: int,
) -> Dict[str, Any]:
    """Paired seat-swapped full-game evaluation between two built-in AIs."""
    records = []
    t0 = time.perf_counter()
    for rl_seat in (0, 1):
        res = run_builtin_matches(
            seeds=seeds,
            rl_seat_ai=rl_seat_ai,
            opponent_ai=opponent_ai,
            num_workers=num_workers,
            players=2,
            city_states=city_states,
            speed="online",
            turn_structure=turn_structure,
            difficulty=difficulty,
            rl_seat=rl_seat,
            max_turns=max_turns,
        )
        records.extend(res)
    elapsed_s = time.perf_counter() - t0
    n = len(records)
    wins = sum(1 for r in records if r["rl_won"])
    draws = sum(1 for r in records if r["is_draw"])
    mean_turns = sum(int(r["turns"]) for r in records) / max(n, 1)
    mean_rl = sum(int(r["rl_score"]) for r in records) / max(n, 1)
    mean_rival = sum(int(r["lead_rival_score"]) for r in records) / max(n, 1)
    victory_counts: Dict[str, int] = {}
    for r in records:
        vt = r["victory_type"] or "none"
        victory_counts[vt] = victory_counts.get(vt, 0) + 1
    sim_planned = sum(int(r["sim_planned"]) for r in records)
    sim_dropped = sum(int(r["sim_dropped"]) for r in records)

    summary = {
        "label": label,
        "rl_seat_ai": rl_seat_ai,
        "opponent_ai": opponent_ai,
        "difficulty": difficulty,
        "turn_structure": turn_structure,
        "max_turns": max_turns,
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": n - wins - draws,
        "win_rate": round(wins / max(n, 1), 4),
        "mean_turns": round(mean_turns, 1),
        "mean_rl_score": round(mean_rl, 1),
        "mean_rival_score": round(mean_rival, 1),
        "victory_types": victory_counts,
        "sim_drop_pct": round((100.0 * sim_dropped / sim_planned) if sim_planned else 0.0, 2),
        "elapsed_s": round(elapsed_s, 2),
        "records": records,
    }
    print(
        f"[Full {max_turns:3d}t] {label:28s} | games={n:2d} | "
        f"W-D-L={wins}-{draws}-{n-wins-draws} ({summary['win_rate']*100:5.1f}%) | "
        f"turns={mean_turns:5.1f} | score={mean_rl:6.1f} vs {mean_rival:6.1f} | "
        f"drop={summary['sim_drop_pct']:4.2f}% | {elapsed_s:5.1f}s"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Phase 0 reproducible baseline evaluation")
    parser.add_argument("--num-seeds", type=int, default=8, help="Paired seeds (2x games with seat swap)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--output", type=str, default="results/eval_baseline.json")
    args = parser.parse_args()

    # Fixed canonical Phase 0 seed suite (do not change once published).
    seeds = [1001 + i for i in range(args.num_seeds)]

    report: Dict[str, Any] = {
        "suite": "phase0_1v1_duel_pangaea_online",
        "seeds": seeds,
        "seat_swapped": True,
        "turn_structure": args.turn_structure,
        "city_states": args.city_states,
        "opening_50t": [],
        "full_game_ladder": [],
    }

    print(f"=== Suite A: 50-Turn Economic Opening (vs stock, {len(seeds)*2} seat-swapped games) ===")
    report["opening_50t"].append(
        evaluate_python_policy_opening(
            "end_turn_only",
            lambda _s: EndTurnOnlyPolicy(),
            seeds,
            opponent_ai="stock",
            horizon_turns=50,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            num_envs=min(args.workers, len(seeds)),
        )
    )
    report["opening_50t"].append(
        evaluate_python_policy_opening(
            "random_legal",
            lambda s: RandomLegalPolicy(seed=s, end_turn_prob=0.15),
            seeds,
            opponent_ai="stock",
            horizon_turns=50,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            num_envs=min(args.workers, len(seeds)),
        )
    )
    report["opening_50t"].append(
        evaluate_python_policy_opening(
            "simple_priority",
            lambda s: SimplePriorityPolicy(seed=s),
            seeds,
            opponent_ai="stock",
            horizon_turns=50,
            turn_structure=args.turn_structure,
            city_states=args.city_states,
            num_envs=min(args.workers, len(seeds)),
        )
    )

    print(f"\n=== Suite B: Full-Game 1v1 Reference Ladder (250t Online cap, {len(seeds)*2} seat-swapped games) ===")
    for label, rl_ai, opp_ai, diff in [
        ("wheels vs stock (Prince)", "wheels", "stock", "prince"),
        ("stock vs stock (Prince)", "stock", "stock", "prince"),
        ("jack vs stock (Prince)", "jack", "stock", "prince"),
        ("stock vs stock (Deity opp)", "stock", "stock", "deity"),
    ]:
        report["full_game_ladder"].append(
            evaluate_builtin_rung(
                label=label,
                rl_seat_ai=rl_ai,
                opponent_ai=opp_ai,
                difficulty=diff,
                seeds=seeds,
                turn_structure=args.turn_structure,
                city_states=args.city_states,
                max_turns=250,
                num_workers=args.workers,
            )
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved reproducible eval baseline to {out_path.resolve()}")


if __name__ == "__main__":
    main()

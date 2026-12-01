"""Benchmark all 7 CIVVIS roster bots for 200 games each on the exact sim metric:
science/turn + culture/turn at Turn 50 and Turn 100 (plus score & win rate) on
the locked test seeds `2001..2100 x 2 seats` (100-turn horizon, barbarians ON).

Run:
    .venv\\Scripts\\python.exe -u scripts\\benchmark_roster_sim.py --output results\\roster_sim_ceiling_200g.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from civvis_rl import run_builtin_matches

ROSTER_BOTS = ["jack", "tourist", "moonshot", "holy", "forward", "siege", "swing"]
TEST_SEEDS = list(range(2001, 2101))  # 100 seeds x 2 seats = 200 locked test games


def _mean_ci95(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1)) / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, 1.96 * se


def main():
    parser = argparse.ArgumentParser(description="200-game roster bot sim-metric ceiling benchmark")
    parser.add_argument("--bots", nargs="+", default=ROSTER_BOTS)
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=100)
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--output", type=str, default="results/roster_sim_ceiling_200g.json")
    args = parser.parse_args()

    print(
        f"Roster Sim Ceiling | bots={args.bots} | 200 games each (seeds 2001..2100 x 2 seats) | "
        f"horizon={args.horizon_turns}t | barbarians=True | vs {args.opponent} | workers={args.num_workers}"
    )

    rows: List[Dict[str, Any]] = []
    for bot in args.bots:
        t0 = time.perf_counter()
        all_res = []
        for seat in (0, 1):
            all_res.extend(
                run_builtin_matches(
                    seeds=TEST_SEEDS,
                    rl_seat_ai=bot,
                    opponent_ai=args.opponent,
                    num_workers=args.num_workers,
                    players=2,
                    city_states=args.city_states,
                    barbarians=True,
                    speed="online",
                    turn_structure=args.turn_structure,
                    difficulty="prince",
                    rl_seat=seat,
                    max_turns=args.horizon_turns,
                )
            )
        elapsed_s = time.perf_counter() - t0
        n = len(all_res)
        wins = sum(1 for r in all_res if r["rl_won"])
        sc_m, sc_ci = _mean_ci95([float(r["rl_score"]) for r in all_res])
        rv_m, _ = _mean_ci95([float(r["lead_rival_score"]) for r in all_res])
        sim50_m, sim50_ci = _mean_ci95([float(r["sim_yield_t50"]) for r in all_res])
        sci50_m, _ = _mean_ci95([float(r["science_t50"]) for r in all_res])
        cul50_m, _ = _mean_ci95([float(r["culture_t50"]) for r in all_res])
        c50_m, _ = _mean_ci95([float(r["cities_t50"]) for r in all_res])
        sim100_m, sim100_ci = _mean_ci95([float(r["sim_yield_t100"]) for r in all_res])
        sci100_m, _ = _mean_ci95([float(r["science_t100"]) for r in all_res])
        cul100_m, _ = _mean_ci95([float(r["culture_t100"]) for r in all_res])
        c100_m, _ = _mean_ci95([float(r["cities_t100"]) for r in all_res])

        row = {
            "bot": bot,
            "games": n,
            "wins": wins,
            "win_rate": round(wins / n, 4),
            "mean_score": round(sc_m, 2),
            "score_ci95": round(sc_ci, 2),
            "mean_rival_score": round(rv_m, 2),
            "sim_yield_t50": round(sim50_m, 2),
            "sim_yield_t50_ci95": round(sim50_ci, 2),
            "science_t50": round(sci50_m, 2),
            "culture_t50": round(cul50_m, 2),
            "cities_t50": round(c50_m, 2),
            "sim_yield_t100": round(sim100_m, 2),
            "sim_yield_t100_ci95": round(sim100_ci, 2),
            "science_t100": round(sci100_m, 2),
            "culture_t100": round(cul100_m, 2),
            "cities_t100": round(c100_m, 2),
            "elapsed_s": round(elapsed_s, 2),
        }
        rows.append(row)
        print(
            f"  {bot:10s} | sim50={sim50_m:5.1f}±{sim50_ci:3.1f} (sci={sci50_m:4.1f} cul={cul50_m:4.1f} c50={c50_m:.2f}) | "
            f"sim100={sim100_m:6.1f}±{sim100_ci:4.1f} (sci={sci100_m:5.1f} cul={cul100_m:5.1f} c100={c100_m:.2f}) | "
            f"score={sc_m:6.1f}±{sc_ci:4.1f} | win={wins/n*100:5.1f}% | {elapsed_s:.1f}s"
        )

    rows_sorted = sorted(rows, key=lambda r: r["sim_yield_t100"], reverse=True)
    best = rows_sorted[0]
    print(
        f"\n>>> BEST SIM TEACHER (by T100 sci+cul): {best['bot']} | "
        f"sim50={best['sim_yield_t50']}±{best['sim_yield_t50_ci95']} | "
        f"sim100={best['sim_yield_t100']}±{best['sim_yield_t100_ci95']} | "
        f"score={best['mean_score']}±{best['score_ci95']} | win={best['win_rate']*100:.1f}%"
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "best_teacher": best["bot"],
                "ceiling": best,
                "ranking_by_sim100": rows_sorted,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved ceiling benchmark to {out_path.resolve()}")


if __name__ == "__main__":
    main()

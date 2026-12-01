"""Phase 0 Throughput Benchmark: 1, 4, 8, and 12 parallel environments.

Measures:
  1. Python RL interface loop throughput (`CivvisVecEnv`: observe + legal_actions
     + policy + step) for N = 1, 4, 8, 12 parallel envs over a 50-turn opening
     horizon (Phase 1 target), both with and without 136-dim action features.
  2. Pure-Rust parallel full-game simulation throughput (`run_builtin_matches`)
     for N = 1, 4, 8, 12 workers on 1v1 Duel Online games (both sequential and
     simultaneous turn structures), establishing the upper bound on simulation
     speed and time to 100,000 games.

Run:
    .venv\\Scripts\\python.exe scripts\\benchmark.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

from civvis_rl import EnvConfig, run_builtin_matches
from civvis_rl.baselines import SimplePriorityPolicy


def bench_vec_env_rl(
    worker_counts: List[int],
    turn_structure: str,
    horizon_turns: int,
    include_features: bool,
    opponent_ai: str,
    city_states: int,
) -> List[Dict[str, Any]]:
    rows = []
    for n in worker_counts:
        cfg = EnvConfig(
            players=2,
            city_states=city_states,
            speed="online",
            turn_structure=turn_structure,
            opponent_ai=opponent_ai,
            max_turns=horizon_turns,
            include_action_features=include_features,
        )
        seeds = [10_000 + i for i in range(n)]
        t_init0 = time.perf_counter()
        vec = cfg.make_vec_env(num_envs=n, seeds=seeds)
        init_s = time.perf_counter() - t_init0

        policies = [SimplePriorityPolicy(seed=500 + i) for i in range(n)]
        done_flags = [False] * n
        total_rl_steps = 0
        turns_completed = [0] * n

        t0 = time.perf_counter()
        obs_list = vec.observe_all()
        while not all(done_flags):
            legals = vec.legal_actions_all(include_features=include_features)
            actions = []
            next_seeds = []
            for i in range(n):
                if done_flags[i] or obs_list[i]["done"]:
                    done_flags[i] = True
                    actions.append(0)
                    next_seeds.append(seeds[i])
                else:
                    actions.append(policies[i].act(obs_list[i], legals[i]))
                    next_seeds.append(seeds[i])
                    total_rl_steps += 1
            if all(done_flags):
                break
            results = vec.step_or_reset_all(actions, next_seeds)
            new_obs = []
            for i, (obs, _rew, term, trunc, info) in enumerate(results):
                new_obs.append(obs)
                if not done_flags[i]:
                    turns_completed[i] = max(turns_completed[i], int(info["turn"]))
                    if term or trunc:
                        done_flags[i] = True
            obs_list = new_obs
        elapsed_s = time.perf_counter() - t0

        total_turns = sum(turns_completed)
        row = {
            "num_envs": n,
            "turn_structure": turn_structure,
            "include_features": include_features,
            "horizon_turns": horizon_turns,
            "opponent_ai": opponent_ai,
            "init_s": round(init_s, 3),
            "elapsed_s": round(elapsed_s, 3),
            "total_turns": total_turns,
            "total_rl_steps": total_rl_steps,
            "turns_per_sec": round(total_turns / max(elapsed_s, 1e-9), 2),
            "rl_steps_per_sec": round(total_rl_steps / max(elapsed_s, 1e-9), 2),
            "episodes_per_min": round((n / max(elapsed_s, 1e-9)) * 60.0, 2),
            "sec_per_episode_amortized": round(elapsed_s / n, 3),
        }
        rows.append(row)
        print(
            f"[RL {turn_structure:12s} feat={str(include_features):5s}] "
            f"envs={n:2d} | elapsed={elapsed_s:6.2f}s | "
            f"{row['turns_per_sec']:7.1f} turns/s | {row['rl_steps_per_sec']:7.1f} steps/s | "
            f"{row['episodes_per_min']:6.1f} eps/min"
        )
    return rows


def bench_builtin_full_games(
    worker_counts: List[int],
    turn_structure: str,
    games_per_point: int,
    ai_spec: str,
    city_states: int,
    max_turns: int,
) -> List[Dict[str, Any]]:
    rows = []
    for n in worker_counts:
        num_games = max(games_per_point, n)
        seeds = [20_000 + i for i in range(num_games)]
        t0 = time.perf_counter()
        results = run_builtin_matches(
            seeds=seeds,
            rl_seat_ai=ai_spec,
            opponent_ai=ai_spec,
            num_workers=n,
            players=2,
            city_states=city_states,
            speed="online",
            turn_structure=turn_structure,
            max_turns=max_turns,
        )
        elapsed_s = time.perf_counter() - t0
        total_turns = sum(int(r["turns"]) for r in results)
        mean_game_s = sum(float(r["elapsed_ms"]) for r in results) / (1000.0 * len(results))
        sim_planned = sum(int(r["sim_planned"]) for r in results)
        sim_dropped = sum(int(r["sim_dropped"]) for r in results)
        drop_pct = (100.0 * sim_dropped / sim_planned) if sim_planned > 0 else 0.0
        row = {
            "num_workers": n,
            "num_games": num_games,
            "turn_structure": turn_structure,
            "ai_spec": ai_spec,
            "max_turns": max_turns,
            "elapsed_s": round(elapsed_s, 3),
            "mean_single_game_s": round(mean_game_s, 3),
            "sec_per_game_amortized": round(elapsed_s / num_games, 3),
            "games_per_min": round((num_games / max(elapsed_s, 1e-9)) * 60.0, 2),
            "total_turns": total_turns,
            "turns_per_sec": round(total_turns / max(elapsed_s, 1e-9), 2),
            "sim_drop_pct": round(drop_pct, 2),
            "hours_for_100k_games": round((100_000.0 * (elapsed_s / num_games)) / 3600.0, 2),
        }
        rows.append(row)
        print(
            f"[Full {turn_structure:12s} ai={ai_spec:6s}] "
            f"workers={n:2d} games={num_games:2d} | wall={elapsed_s:6.2f}s | "
            f"avg_1g={mean_game_s:5.2f}s | amort={row['sec_per_game_amortized']:5.2f}s/g | "
            f"{row['games_per_min']:6.1f} g/min | {row['turns_per_sec']:7.1f} turns/s | "
            f"100k={row['hours_for_100k_games']:6.1f}h"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Phase 0 CIVVIS parallel benchmark")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8, 12])
    parser.add_argument("--rl-horizon", type=int, default=50)
    parser.add_argument("--full-games", type=int, default=12)
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--output", type=str, default="results/benchmark.json")
    args = parser.parse_args()

    print(
        f"Host: {platform.node()} | CPU logical cores: {os.cpu_count()} | "
        f"Workers: {args.workers}"
    )

    data: Dict[str, Any] = {
        "host": platform.node(),
        "logical_cpus": os.cpu_count(),
        "worker_counts": args.workers,
        "rl_horizon_turns": args.rl_horizon,
        "city_states": args.city_states,
        "rl_vec_env": [],
        "builtin_full_games": [],
    }

    # 1. Python RL interface loop (50-turn Phase 1 horizon)
    print("\n=== 1. Python RL Loop (CivvisVecEnv, 1v1 Duel Online, 50 turns, vs stock) ===")
    data["rl_vec_env"].extend(
        bench_vec_env_rl(
            args.workers,
            turn_structure="simultaneous",
            horizon_turns=args.rl_horizon,
            include_features=True,
            opponent_ai="stock",
            city_states=args.city_states,
        )
    )
    data["rl_vec_env"].extend(
        bench_vec_env_rl(
            args.workers,
            turn_structure="simultaneous",
            horizon_turns=args.rl_horizon,
            include_features=False,
            opponent_ai="stock",
            city_states=args.city_states,
        )
    )
    data["rl_vec_env"].extend(
        bench_vec_env_rl(
            args.workers,
            turn_structure="sequential",
            horizon_turns=args.rl_horizon,
            include_features=True,
            opponent_ai="stock",
            city_states=args.city_states,
        )
    )

    # 2. Pure-Rust full-game throughput (1v1 Duel Online, 250-turn cap)
    print("\n=== 2. Pure-Rust Full-Game Simulation (1v1 Duel Online, 250-turn cap) ===")
    data["builtin_full_games"].extend(
        bench_builtin_full_games(
            args.workers,
            turn_structure="simultaneous",
            games_per_point=args.full_games,
            ai_spec="wheels",
            city_states=args.city_states,
            max_turns=250,
        )
    )
    data["builtin_full_games"].extend(
        bench_builtin_full_games(
            args.workers,
            turn_structure="simultaneous",
            games_per_point=args.full_games,
            ai_spec="stock",
            city_states=args.city_states,
            max_turns=250,
        )
    )
    data["builtin_full_games"].extend(
        bench_builtin_full_games(
            args.workers,
            turn_structure="sequential",
            games_per_point=args.full_games,
            ai_spec="stock",
            city_states=args.city_states,
            max_turns=250,
        )
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path.resolve()}")


if __name__ == "__main__":
    main()

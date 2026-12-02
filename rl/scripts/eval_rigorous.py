"""Rigorous 200-game seeded evaluation harness with controls and loop diagnostics.

Fixes every flaw identified in the Phase 1 audit:
  1. Strict train / validation (selection) / test (reporting) seed separation:
     - Validation (checkpoint selection): seeds 1001..1032 x 2 seats = 64 games
     - Locked Test (reporting only):      seeds 2001..2100 x 2 seats = 200 games
     - Training seeds remain >= 100_000 (PPO) / >= 200_000 (BC).
  2. Deterministic seeded stochastic sampling (per-game RNG seed).
  3. Exact 95% confidence intervals on RL score, margin vs opponent, and win rate.
  4. Explicit mask controls (`random_legal` raw vs `random_legal + TurnCycleGuard`,
     `simple_priority` raw vs masked, neural policies with & without `TurnCycleGuard`).
  5. Rich behavioral diagnostics: mean cities/techs/civics/pop at Turn 50,
     action-kind breakdown (including `found_city`, `research`, `civic`, `produce`),
     and forced turn-cap rate (`actions_this_turn >= max_actions_per_turn`).

Run:
    .venv\\Scripts\\python.exe -u scripts\\eval_rigorous.py --checkpoints checkpoints\\bc_jack_128ep.pt --output results\\eval_rigorous_200g.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from civvis_rl import ACTION_KINDS, KIND_TO_INDEX, EnvConfig, activate_mods
from civvis_rl.baselines import EndTurnOnlyPolicy, RandomLegalPolicy, SimplePriorityPolicy
from civvis_rl.model import (
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    segmented_log_softmax,
)
from civvis_rl.ppo import load_policy_checkpoint


VAL_SEEDS = list(range(1001, 1033))    # 32 seeds x 2 seats = 64 games (selection only)
TEST_SEEDS = list(range(2001, 2101))   # 100 seeds x 2 seats = 200 games (locked reporting)

KEY_KINDS = (
    "found_city",
    "produce",
    "research",
    "civic",
    "improve",
    "move",
    "attack",
    "ranged",
    "fortify",
    "slot_policy",
    "unslot_policy",
    "end_turn",
)


def _mean_ci95(vals: List[float]) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    if n == 1:
        return mean, 0.0
    se = float(arr.std(ddof=1)) / math.sqrt(n)
    return mean, 1.96 * se


def _wilson_ci95(wins: int, n: int) -> Tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return p, max(0.0, center - half), min(1.0, center + half)


def _eval_scripted(
    name: str,
    policy_factory,
    seeds: List[int],
    opponent_ai: str,
    horizon_turns: int,
    turn_structure: str,
    city_states: int,
    max_actions_per_turn: int,
    use_cycle_guard: bool,
    batch_envs: int,
    eval_seed: int,
    width: Optional[int] = None,
    height: Optional[int] = None,
    players: int = 2,
    barbarians: bool = True,
    victory_kwargs: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    kind_counts: Counter[str] = Counter()
    turns_total = 0
    turns_capped = 0
    vkw = victory_kwargs or {}

    for rl_seat in (0, 1):
        cfg = EnvConfig(
            players=players,
            width=width,
            height=height,
            city_states=city_states,
            barbarians=barbarians,
            speed="online",
            turn_structure=turn_structure,
            difficulty="prince",
            opponent_ai=opponent_ai,
            rl_seat=rl_seat,
            max_turns=horizon_turns,
            max_actions_per_turn=max_actions_per_turn,
            include_action_features=False,
            **vkw,
        )
        pool_k = min(batch_envs, len(seeds))
        vec = None
        for chunk_start in range(0, len(seeds), pool_k):
            chunk_seeds = seeds[chunk_start : chunk_start + pool_k]
            real_k = len(chunk_seeds)
            padded_seeds = chunk_seeds + [chunk_seeds[-1]] * (pool_k - real_k)
            if vec is None:
                vec = cfg.make_vec_env(num_envs=pool_k, seeds=padded_seeds)
            else:
                vec.reset_all(padded_seeds)
            k = pool_k
            guard = TurnCycleGuard(k) if use_cycle_guard else None
            policies = [
                policy_factory(eval_seed * 100_003 + rl_seat * 10_007 + s)
                for s in padded_seeds
            ]
            done = [i >= real_k for i in range(k)]
            last_info: List[Dict[str, Any]] = [{} for _ in range(k)]
            last_obs = vec.observe_all()
            obs_list = last_obs
            turn_act_counts = [0] * k

            while not all(done):
                raw_legals = vec.legal_actions_all(include_features=False)
                acts: List[int] = [0] * k
                for i in range(k):
                    if done[i] or obs_list[i]["done"] or int(raw_legals[i]["count"]) == 0:
                        done[i] = True
                        acts[i] = 0
                        continue
                    leg = (
                        guard.filter_legal(i, int(obs_list[i]["turn"]), raw_legals[i], obs_list[i])
                        if guard is not None
                        else raw_legals[i]
                    )
                    chosen_local = int(policies[i].act(obs_list[i], leg))
                    orig_idx = (
                        guard.record_action(i, leg, chosen_local)
                        if guard is not None
                        else chosen_local
                    )
                    acts[i] = orig_idx
                    kname = ACTION_KINDS[int(raw_legals[i]["kinds"][orig_idx])]
                    kind_counts[kname] += 1
                    if kname == "end_turn":
                        turns_total += 1
                        turn_act_counts[i] = 0
                    else:
                        turn_act_counts[i] += 1
                        if turn_act_counts[i] >= max_actions_per_turn:
                            turns_total += 1
                            turns_capped += 1
                            turn_act_counts[i] = 0

                if all(done):
                    break
                stepped = vec.step_or_reset_all(acts, padded_seeds)
                new_obs = []
                for i, (obs, _r, term, trunc, info) in enumerate(stepped):
                    new_obs.append(obs)
                    if not done[i]:
                        last_info[i] = info
                        last_obs[i] = obs
                        if term or trunc:
                            done[i] = True
                obs_list = new_obs

            for i, s in enumerate(chunk_seeds):
                inf = last_info[i]
                g = last_obs[i]["global"]
                records.append(
                    {
                        "seed": s,
                        "rl_seat": rl_seat,
                        "turn": int(inf.get("turn", 0)),
                        "rl_won": bool(inf.get("rl_won", False)),
                        "rl_score": int(inf.get("score", 0)),
                        "rival_score": int(inf.get("lead_rival_score", 0)),
                        "science_t50": float(inf.get("science_t50", 0.0)),
                        "culture_t50": float(inf.get("culture_t50", 0.0)),
                        "sim_yield_t50": float(inf.get("sim_yield_t50", 0.0)),
                        "cities_t50": int(inf.get("cities_t50", 0)),
                        "science_t100": float(inf.get("science_t100", 0.0)),
                        "culture_t100": float(inf.get("culture_t100", 0.0)),
                        "sim_yield_t100": float(inf.get("sim_yield_t100", 0.0)),
                        "cities_t100": int(inf.get("cities_t100", 0)),
                        "settlers_built": int(inf.get("settlers_built", 0)),
                        "settlers_built_t50": int(inf.get("settlers_built_t50", 0)),
                        "total_actions": int(inf.get("total_actions", 0)),
                        "rejected_actions": int(inf.get("rejected_actions", 0)),
                        "cities": int(round(float(g[1]) * 12.0)),
                        "pop": int(round(float(g[2]) * 80.0)),
                        "techs": int(round(float(g[3]) * 78.0)),
                        "civics": int(round(float(g[4]) * 61.0)),
                    }
                )
        del vec
        gc.collect()

    return _summarize(name, records, kind_counts, turns_total, turns_capped, time.perf_counter() - t0)


@torch.no_grad()
def _eval_neural(
    name: str,
    model: CivvisPolicyNet,
    device: torch.device,
    seeds: List[int],
    opponent_ai: str,
    horizon_turns: int,
    turn_structure: str,
    city_states: int,
    max_actions_per_turn: int,
    deterministic: bool,
    use_cycle_guard: bool,
    batch_envs: int,
    eval_seed: int,
    heartbeat_cb=None,
    carry_hidden: bool = True,
    width: Optional[int] = None,
    height: Optional[int] = None,
    players: int = 2,
    barbarians: bool = True,
    victory_kwargs: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model.eval()
    use_amp = device.type == "cuda"
    records: List[Dict[str, Any]] = []
    kind_counts: Counter[str] = Counter()
    turns_total = 0
    turns_capped = 0
    vkw = victory_kwargs or {}

    for rl_seat in (0, 1):
        cfg = EnvConfig(
            players=players,
            width=width,
            height=height,
            city_states=city_states,
            barbarians=barbarians,
            speed="online",
            turn_structure=turn_structure,
            difficulty="prince",
            opponent_ai=opponent_ai,
            rl_seat=rl_seat,
            max_turns=horizon_turns,
            max_actions_per_turn=max_actions_per_turn,
            include_action_features=True,
            **vkw,
        )
        pool_k = min(batch_envs, len(seeds))
        vec = None
        for chunk_start in range(0, len(seeds), pool_k):
            if heartbeat_cb is not None:
                heartbeat_cb(f"eval:{name}:seat{rl_seat}:chunk{chunk_start}")
            chunk_seeds = seeds[chunk_start : chunk_start + pool_k]
            real_k = len(chunk_seeds)
            padded_seeds = chunk_seeds + [chunk_seeds[-1]] * (pool_k - real_k)
            if vec is None:
                vec = cfg.make_vec_env(num_envs=pool_k, seeds=padded_seeds)
            else:
                vec.reset_all(padded_seeds)
            k = pool_k
            guard = TurnCycleGuard(k) if use_cycle_guard else None
            # Deterministic per-game CPU RNGs for reproducible stochastic sampling
            rngs = [
                np.random.default_rng(eval_seed * 100_003 + rl_seat * 10_007 + s)
                for s in padded_seeds
            ]
            hidden = model.init_hidden(k, device)
            last_turns = [-1] * k
            done = [i >= real_k for i in range(k)]
            last_info: List[Dict[str, Any]] = [{} for _ in range(k)]
            last_obs = vec.observe_all()
            obs_list = last_obs
            turn_act_counts = [0] * k

            while not all(done):
                raw_legals = vec.legal_actions_all(include_features=True)
                filtered = [
                    guard.filter_legal(i, int(obs_list[i]["turn"]), raw_legals[i], obs_list[i])
                    if (guard is not None and not done[i] and not obs_list[i]["done"])
                    else raw_legals[i]
                    for i in range(k)
                ]
                ticks_bool = []
                for i in range(k):
                    t_cur = int(obs_list[i]["turn"])
                    ticks_bool.append(t_cur != last_turns[i])
                    last_turns[i] = t_cur
                ticks_gpu = torch.tensor(ticks_bool, dtype=torch.bool, device=device)

                batch = collate_decisions(obs_list, filtered, device=device)
                h_in = hidden if carry_hidden else model.init_hidden(k, device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits, _vals, next_h = model(batch, h_in, turn_tick=ticks_gpu)
                log_probs = segmented_log_softmax(logits, batch.cand_env_idx, k).cpu().numpy()
                if carry_hidden:
                    hidden = next_h

                acts: List[int] = [0] * k
                offset = 0
                for i, n_c in enumerate(batch.cand_counts):
                    seg_lp = log_probs[offset : offset + n_c]
                    offset += n_c
                    if done[i] or obs_list[i]["done"] or int(raw_legals[i]["count"]) == 0:
                        done[i] = True
                        acts[i] = 0
                        continue
                    if deterministic or n_c == 1:
                        chosen_local = int(np.argmax(seg_lp))
                    else:
                        probs = np.exp(seg_lp)
                        probs = probs / probs.sum()
                        chosen_local = int(rngs[i].choice(n_c, p=probs))
                    orig_idx = (
                        guard.record_action(i, filtered[i], chosen_local)
                        if guard is not None
                        else chosen_local
                    )
                    acts[i] = orig_idx
                    kname = ACTION_KINDS[int(raw_legals[i]["kinds"][orig_idx])]
                    kind_counts[kname] += 1
                    if kname == "end_turn":
                        turns_total += 1
                        turn_act_counts[i] = 0
                    else:
                        turn_act_counts[i] += 1
                        if turn_act_counts[i] >= max_actions_per_turn:
                            turns_total += 1
                            turns_capped += 1
                            turn_act_counts[i] = 0

                if all(done):
                    break
                stepped = vec.step_or_reset_all(acts, padded_seeds)
                new_obs = []
                for i, (obs, _r, term, trunc, info) in enumerate(stepped):
                    new_obs.append(obs)
                    if not done[i]:
                        last_info[i] = info
                        last_obs[i] = obs
                        if term or trunc:
                            done[i] = True
                obs_list = new_obs

            for i, s in enumerate(chunk_seeds):
                inf = last_info[i]
                g = last_obs[i]["global"]
                records.append(
                    {
                        "seed": s,
                        "rl_seat": rl_seat,
                        "turn": int(inf.get("turn", 0)),
                        "rl_won": bool(inf.get("rl_won", False)),
                        "rl_score": int(inf.get("score", 0)),
                        "rival_score": int(inf.get("lead_rival_score", 0)),
                        "science_t50": float(inf.get("science_t50", 0.0)),
                        "culture_t50": float(inf.get("culture_t50", 0.0)),
                        "sim_yield_t50": float(inf.get("sim_yield_t50", 0.0)),
                        "cities_t50": int(inf.get("cities_t50", 0)),
                        "science_t100": float(inf.get("science_t100", 0.0)),
                        "culture_t100": float(inf.get("culture_t100", 0.0)),
                        "sim_yield_t100": float(inf.get("sim_yield_t100", 0.0)),
                        "cities_t100": int(inf.get("cities_t100", 0)),
                        "settlers_built": int(inf.get("settlers_built", 0)),
                        "settlers_built_t50": int(inf.get("settlers_built_t50", 0)),
                        "total_actions": int(inf.get("total_actions", 0)),
                        "rejected_actions": int(inf.get("rejected_actions", 0)),
                        "cities": int(round(float(g[1]) * 12.0)),
                        "pop": int(round(float(g[2]) * 80.0)),
                        "techs": int(round(float(g[3]) * 78.0)),
                        "civics": int(round(float(g[4]) * 61.0)),
                    }
                )
        del vec
        gc.collect()

    return _summarize(name, records, kind_counts, turns_total, turns_capped, time.perf_counter() - t0)


def _summarize(
    name: str,
    records: List[Dict[str, Any]],
    kind_counts: Counter[str],
    turns_total: int,
    turns_capped: int,
    elapsed_s: float,
) -> Dict[str, Any]:
    n = len(records)
    wins = sum(1 for r in records if r["rl_won"])
    wr, wr_lo, wr_hi = _wilson_ci95(wins, n)
    rl_m, rl_ci = _mean_ci95([float(r["rl_score"]) for r in records])
    rv_m, rv_ci = _mean_ci95([float(r["rival_score"]) for r in records])
    mg_m, mg_ci = _mean_ci95([float(r["rl_score"] - r["rival_score"]) for r in records])
    sim50_m, sim50_ci = _mean_ci95([float(r["sim_yield_t50"]) for r in records])
    sci50_m, _ = _mean_ci95([float(r["science_t50"]) for r in records])
    cul50_m, _ = _mean_ci95([float(r["culture_t50"]) for r in records])
    sim100_m, sim100_ci = _mean_ci95([float(r["sim_yield_t100"]) for r in records])
    sci100_m, _ = _mean_ci95([float(r["science_t100"]) for r in records])
    cul100_m, _ = _mean_ci95([float(r["culture_t100"]) for r in records])
    c50_m, c50_ci = _mean_ci95([float(r["cities_t50"]) for r in records])
    c100_m, c100_ci = _mean_ci95([float(r["cities_t100"]) for r in records])
    set50_m, _ = _mean_ci95([float(r["settlers_built_t50"]) for r in records])
    set_all_m, _ = _mean_ci95([float(r["settlers_built"]) for r in records])

    per_game_kinds = {k: round(kind_counts.get(k, 0) / max(n, 1), 2) for k in KEY_KINDS}
    return {
        "name": name,
        "games": n,
        "wins": wins,
        "win_rate": round(wr, 4),
        "win_rate_ci95": [round(wr_lo, 4), round(wr_hi, 4)],
        "mean_rl_score": round(rl_m, 2),
        "rl_score_ci95": round(rl_ci, 2),
        "mean_rival_score": round(rv_m, 2),
        "mean_margin": round(mg_m, 2),
        "margin_ci95": round(mg_ci, 2),
        "score_ratio": round(rl_m / max(rv_m, 1e-9), 3),
        "sim_yield_t50": round(sim50_m, 2),
        "sim_yield_t50_ci95": round(sim50_ci, 2),
        "science_t50": round(sci50_m, 2),
        "culture_t50": round(cul50_m, 2),
        "cities_t50": round(c50_m, 2),
        "cities_t50_ci95": round(c50_ci, 2),
        "sim_yield_t100": round(sim100_m, 2),
        "sim_yield_t100_ci95": round(sim100_ci, 2),
        "science_t100": round(sci100_m, 2),
        "culture_t100": round(cul100_m, 2),
        "cities_t100": round(c100_m, 2),
        "cities_t100_ci95": round(c100_ci, 2),
        "settlers_built_t50": round(set50_m, 2),
        "settlers_built": round(set_all_m, 2),
        "mean_cities": round(float(np.mean([r["cities"] for r in records])), 2),
        "mean_pop": round(float(np.mean([r["pop"] for r in records])), 2),
        "mean_techs": round(float(np.mean([r["techs"] for r in records])), 2),
        "mean_civics": round(float(np.mean([r["civics"] for r in records])), 2),
        "mean_total_actions": round(float(np.mean([r["total_actions"] for r in records])), 1),
        "mean_rejected": round(float(np.mean([r["rejected_actions"] for r in records])), 2),
        "turns_capped_pct": round(100.0 * turns_capped / max(turns_total, 1), 2),
        "per_game_key_actions": per_game_kinds,
        "top_actions": kind_counts.most_common(10),
        "elapsed_s": round(elapsed_s, 2),
    }


@torch.no_grad()
def trace_single_game_opening(
    model: CivvisPolicyNet,
    device: torch.device,
    seed: int,
    opponent_ai: str,
    use_cycle_guard: bool,
    deterministic: bool,
    max_turns: int = 8,
    carry_hidden: bool = True,
) -> List[Dict[str, Any]]:
    """Inspect exact turn-by-turn actions (including repeated move/fortify cycles) on Turns 1..8."""
    cfg = EnvConfig(
        players=2,
        city_states=2,
        speed="online",
        turn_structure="simultaneous",
        difficulty="prince",
        opponent_ai=opponent_ai,
        rl_seat=0,
        max_turns=max_turns,
        max_actions_per_turn=48,
        include_action_features=True,
    )
    env = cfg.make_env(seed=seed)
    guard = TurnCycleGuard(1) if use_cycle_guard else None
    hidden = model.init_hidden(1, device)
    last_turn = -1
    obs = env.observe()
    trace: List[Dict[str, Any]] = []
    cur_t = int(obs["turn"])
    turn_acts: List[str] = []

    while not obs["done"] and int(obs["turn"]) <= max_turns:
        raw_leg = env.legal_actions(include_features=True)
        leg = guard.filter_legal(0, int(obs["turn"]), raw_leg, obs) if guard else raw_leg
        tick = torch.tensor([int(obs["turn"]) != last_turn], dtype=torch.bool, device=device)
        last_turn = int(obs["turn"])
        batch = collate_decisions([obs], [leg], device=device)
        h_in = hidden if carry_hidden else model.init_hidden(1, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, _, next_h = model(batch, h_in, turn_tick=tick)
        if carry_hidden:
            hidden = next_h
        lp = segmented_log_softmax(logits, batch.cand_env_idx, 1).cpu().numpy()
        local_idx = int(np.argmax(lp)) if deterministic else int(np.random.default_rng(seed).choice(len(lp), p=np.exp(lp) / np.exp(lp).sum()))
        orig_idx = guard.record_action(0, leg, local_idx) if guard else local_idx
        kname = ACTION_KINDS[int(raw_leg["kinds"][orig_idx])]
        eid = int(raw_leg["entity_ids"][orig_idx])
        tgt = raw_leg["targets"][orig_idx].tolist()
        turn_acts.append(f"{kname}(e={eid},t={tgt[0]},{tgt[1]})")
        obs, _r, term, trunc, info = env.step(orig_idx)
        if int(obs["turn"]) != cur_t or term or trunc:
            trace.append(
                {
                    "turn": cur_t,
                    "score": int(info["score"]),
                    "cities": int(len(obs["city_ids"])),
                    "units": int(len(obs["unit_ids"])),
                    "n_actions": len(turn_acts),
                    "sample_actions": turn_acts[:12],
                    "action_counts": Counter(a.split("(")[0] for a in turn_acts).most_common(6),
                }
            )
            cur_t = int(obs["turn"])
            turn_acts = []
    return trace


def _print_row(r: Dict[str, Any], log_fn=print) -> None:
    log_fn(
        f"  {r['name']:34s} | win={r['win_rate']*100:5.1f}% "
        f"[{r['win_rate_ci95'][0]*100:4.1f},{r['win_rate_ci95'][1]*100:4.1f}] | "
        f"score={r['mean_rl_score']:6.1f}±{r['rl_score_ci95']:4.1f} vs {r['mean_rival_score']:5.1f} | "
        f"sim50={r['sim_yield_t50']:5.1f}±{r['sim_yield_t50_ci95']:3.1f} (sci={r['science_t50']:4.1f}) "
        f"sim100={r['sim_yield_t100']:6.1f}±{r['sim_yield_t100_ci95']:4.1f} (sci={r['science_t100']:5.1f}) | "
        f"c50={r['cities_t50']:.2f} c100={r['cities_t100']:.2f} set50={r['settlers_built_t50']:.2f} | "
        f"capped={r['turns_capped_pct']:4.1f}% | {r['elapsed_s']:.1f}s"
    )


def main():
    parser = argparse.ArgumentParser(description="Rigorous 200-game seeded eval with mask controls")
    parser.add_argument("--suite", choices=["test", "val"], default="test", help="test=200g (2001..2100), val=64g (1001..1032)")
    parser.add_argument("--num-seeds", type=int, default=None, help="Override seed count (x2 seats)")
    parser.add_argument("--checkpoints", nargs="*", default=[], help="Neural .pt checkpoint path(s)")
    parser.add_argument("--modes", type=str, default="sto_guard,det_guard,sto_raw", help="Comma-separated neural modes: sto_guard,det_guard,sto_raw,det_raw")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=50)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--players", type=int, default=2, help="Number of major civilizations (default 2)")
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--width", type=int, default=None, help="Optional explicit map width (default: Duel 44)")
    parser.add_argument("--height", type=int, default=None, help="Optional explicit map height (default: Duel 26)")
    parser.add_argument("--no-barbarians", action="store_true", help="Disable barbarians")
    parser.add_argument("--sim-victories-only", action="store_true", help="Enable science+culture+score only (religious/diplomatic/domination off)")
    parser.add_argument("--suite-note", type=str, default="", help="Optional suite banner logged at start (e.g. v3 new-suite notice)")
    parser.add_argument("--max-actions-per-turn", type=int, default=48)
    parser.add_argument("--batch-envs", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=777)
    parser.add_argument("--mods", type=str, default=None)
    parser.add_argument("--skip-controls", action="store_true")
    parser.add_argument("--zero-hidden", action="store_true", help="Reset macro_gru hidden to zeros on every eval step (diagnostic A/B flag)")
    parser.add_argument("--log-file", type=str, default=None, help="Append plain UTF-8 log lines here")
    parser.add_argument("--heartbeat-file", type=str, default=None, help="Optional JSON heartbeat file updated per chunk")
    parser.add_argument("--output", type=str, default="results/eval_rigorous_200g.json")
    args = parser.parse_args()

    log_fp = None
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(lp, "a", encoding="utf-8", buffering=1)

    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_fp is not None:
            log_fp.write(msg + "\n")
            log_fp.flush()

    def touch_hb(phase: str) -> None:
        if not args.heartbeat_file:
            return
        p = Path(args.heartbeat_file)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"ts": time.time(), "pid": os.getpid(), "phase": phase}), encoding="utf-8")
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

    try:
        _run_eval_main(args, log, touch_hb)
    except Exception:
        log(f"FATAL UNCAUGHT EXCEPTION in eval_rigorous.py (pid={os.getpid()}):\n{traceback.format_exc()}")
        raise
    finally:
        if log_fp is not None:
            log_fp.close()


def _run_eval_main(args: argparse.Namespace, log, touch_hb) -> None:
    touch_hb("eval:init")

    if args.mods:
        loaded = activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])
        log(f"Activated mods: {loaded}")

    seeds = TEST_SEEDS if args.suite == "test" else VAL_SEEDS
    if args.num_seeds is not None:
        seeds = seeds[: args.num_seeds]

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(
        f"Rigorous Eval | suite={args.suite} ({len(seeds)*2} games = {len(seeds)} seeds x 2 seats) | "
        f"vs {args.opponent} ({args.players}p) | {args.horizon_turns}t {args.turn_structure} | map={map_desc} cs={args.city_states} "
        f"barbs={barbarians} vic={vic_desc} | eval_seed={args.eval_seed} | device={device}"
    )
    if args.suite_note:
        log(f"  [SUITE NOTICE] {args.suite_note}")
    elif args.sim_victories_only or (not barbarians) or (args.width is not None):
        log(
            "  [SUITE NOTICE] New v3 evaluation suite (different map/barbarians/victory settings) — "
            "compare ONLY against the v3 teacher ceiling, not v2 numbers."
        )

    results: List[Dict[str, Any]] = []
    if not args.skip_controls:
        controls = [
            ("random_legal (raw)", lambda s: RandomLegalPolicy(seed=s), False),
            ("random_legal + TurnCycleGuard", lambda s: RandomLegalPolicy(seed=s), True),
            ("simple_priority (raw)", lambda s: SimplePriorityPolicy(seed=s), False),
            ("simple_priority + TurnCycleGuard", lambda s: SimplePriorityPolicy(seed=s), True),
        ]
        for cname, fac, use_g in controls:
            touch_hb(f"eval:{cname}")
            r = _eval_scripted(
                cname,
                fac,
                seeds=seeds,
                opponent_ai=args.opponent,
                horizon_turns=args.horizon_turns,
                turn_structure=args.turn_structure,
                city_states=args.city_states,
                max_actions_per_turn=args.max_actions_per_turn,
                use_cycle_guard=use_g,
                batch_envs=args.batch_envs,
                eval_seed=args.eval_seed,
                width=args.width,
                height=args.height,
                players=args.players,
                barbarians=barbarians,
                victory_kwargs=victory_kwargs,
            )
            results.append(r)
            _print_row(r, log_fn=log)

    mode_map = {
        "det_raw": (True, False, "DET (raw)"),
        "det_guard": (True, True, "DET + Guard"),
        "sto_raw": (False, False, "STO (raw)"),
        "sto_guard": (False, True, "STO + Guard"),
    }
    requested_modes = [m.strip() for m in args.modes.split(",") if m.strip() in mode_map]

    traces: Dict[str, Any] = {}
    for ckpt_path in args.checkpoints:
        model, _payload = load_policy_checkpoint(ckpt_path, device=device)
        stem = Path(ckpt_path).stem
        for mkey in requested_modes:
            det, use_g, suffix = mode_map[mkey]
            r = _eval_neural(
                f"{stem} {suffix}",
                model,
                device=device,
                seeds=seeds,
                opponent_ai=args.opponent,
                horizon_turns=args.horizon_turns,
                turn_structure=args.turn_structure,
                city_states=args.city_states,
                max_actions_per_turn=args.max_actions_per_turn,
                deterministic=det,
                use_cycle_guard=use_g,
                batch_envs=args.batch_envs,
                eval_seed=args.eval_seed,
                heartbeat_cb=touch_hb,
                carry_hidden=not args.zero_hidden,
                width=args.width,
                height=args.height,
                players=args.players,
                barbarians=barbarians,
                victory_kwargs=victory_kwargs,
            )
            results.append(r)
            _print_row(r, log_fn=log)

        traces[f"{stem}_det_guard_seed{seeds[0]}"] = trace_single_game_opening(
            model,
            device,
            seed=seeds[0],
            opponent_ai=args.opponent,
            use_cycle_guard=True,
            deterministic=True,
            max_turns=8,
            carry_hidden=not args.zero_hidden,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "seeds": seeds,
                "results": results,
                "opening_traces": traces,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    touch_hb("eval:done")
    log(f"Saved rigorous eval to {out_path.resolve()}")


if __name__ == "__main__":
    main()

"""Phase 2 Tactical Combat Training: Randomized 20x20 Battlefield & Siege PPO.

Trains the unified `CivvisPolicyNet` (~1.35M params) on CIVVIS's built-in
tactical combat arenas (`battlefield`, `tactics_planet`, `tactics_ocean`) across
randomized eras with pure win/loss (+optional mild score shaping) PPO, 16-step
Truncated BPTT, and RDNA2 FP16 AMP.

Supports `--mods ../mods/bbg` to train directly under the BBG ruleset and
`--resume checkpoints/bc_warmstart.pt` to initialize from a BC or Phase 1 model.

Run:
    .venv\\Scripts\\python.exe -u scripts\\train_phase2_combat.py --updates 40 --num-envs 12
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_phase1 import _BalancedSeatVecEnv  # noqa: E402

from civvis_rl import ACTION_KINDS, EnvConfig, activate_mods  # noqa: E402
from civvis_rl.model import (  # noqa: E402
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    segmented_sample_and_logprob,
)
from civvis_rl.ppo import (  # noqa: E402
    PPOConfig,
    PPOTrainer,
    RewardConfig,
    RolloutStep,
    TorchPolicyAdapter,
    compute_phase1_reward,
)


COMBAT_EVAL_SEEDS = [5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008]


@torch.no_grad()
def evaluate_combat_suite(
    model: CivvisPolicyNet,
    device: torch.device,
    base_cfg: EnvConfig,
    deterministic: bool = True,
    seeds: List[int] = COMBAT_EVAL_SEEDS,
) -> Dict[str, Any]:
    """Held-out 16-game seat-swapped tactical combat evaluation."""
    t0 = time.perf_counter()
    records = []
    kind_counts: Counter[str] = Counter()

    for rl_seat in (0, 1):
        cfg = EnvConfig(**{**base_cfg.__dict__, "rl_seat": rl_seat})
        k = len(seeds)
        vec = cfg.make_vec_env(num_envs=k, seeds=seeds)
        adapter = TorchPolicyAdapter(model, device=device, num_envs=k, deterministic=deterministic)
        done = [False] * k
        last_info: List[Dict[str, Any]] = [{} for _ in range(k)]
        obs_list = vec.observe_all()

        while not all(done):
            legals = vec.legal_actions_all(include_features=True)
            acts, _filtered = adapter.act_batch(obs_list, legals)
            for i in range(k):
                if done[i] or obs_list[i]["done"]:
                    done[i] = True
                    acts[i] = 0
                else:
                    kind_id = int(legals[i]["kinds"][acts[i]])
                    kind_counts[ACTION_KINDS[kind_id]] += 1
            if all(done):
                break
            stepped = vec.step_or_reset_all(acts, seeds)
            new_obs = []
            for i, (obs, _rew, term, trunc, info) in enumerate(stepped):
                new_obs.append(obs)
                if not done[i]:
                    last_info[i] = info
                    if term or trunc:
                        done[i] = True
            obs_list = new_obs

        for i, s in enumerate(seeds):
            inf = last_info[i]
            records.append(
                {
                    "seed": s,
                    "rl_seat": rl_seat,
                    "turn": int(inf.get("turn", 0)),
                    "rl_won": bool(inf.get("rl_won", False)),
                    "rl_alive": bool(inf.get("rl_alive", True)),
                    "victory_type": inf.get("victory_type"),
                    "rl_score": int(inf.get("score", 0)),
                    "rival_score": int(inf.get("lead_rival_score", 0)),
                    "total_actions": int(inf.get("total_actions", 0)),
                }
            )

    elapsed_s = time.perf_counter() - t0
    n = len(records)
    wins = sum(1 for r in records if r["rl_won"])
    mean_rl = sum(r["rl_score"] for r in records) / max(n, 1)
    mean_rival = sum(r["rival_score"] for r in records) / max(n, 1)
    mean_turns = sum(r["turn"] for r in records) / max(n, 1)
    return {
        "games": n,
        "wins": wins,
        "win_rate": round(wins / max(n, 1), 4),
        "mean_turns": round(mean_turns, 1),
        "mean_rl_score": round(mean_rl, 1),
        "mean_rival_score": round(mean_rival, 1),
        "mean_total_actions": round(sum(r["total_actions"] for r in records) / max(n, 1), 1),
        "top_actions": kind_counts.most_common(8),
        "elapsed_s": round(elapsed_s, 2),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 2 tactical combat PPO training")
    parser.add_argument("--map-script", type=str, default="battlefield")
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--height", type=int, default=20)
    parser.add_argument("--horizon-turns", type=int, default=25)
    parser.add_argument("--tactics-cities", type=int, default=0, help="0=pure field combat, 1=siege")
    parser.add_argument("--tactics-era", type=str, default="random", help="ancient|classical|medieval|...|random")
    parser.add_argument("--no-flag", action="store_true", help="Disable center flag victory")
    parser.add_argument("--no-fog", action="store_true", help="Disable fog of war in arena")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--num-envs", type=int, default=12)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--ent-coef-end", type=float, default=0.003)
    parser.add_argument("--bptt-seq-len", type=int, default=16)
    parser.add_argument("--minibatch-steps", type=int, default=32)
    parser.add_argument("--score-shaping", type=float, default=0.0, help="Optional small score_delta weight")
    parser.add_argument("--map-channels", type=int, default=96)
    parser.add_argument("--num-loops", type=int, default=7)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--mods", type=str, default=None, help="Comma-separated CIVVIS mod dirs (e.g. ../mods/bbg)")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-prefix", type=str, default="phase2_combat")
    parser.add_argument("--output", type=str, default="results/phase2_combat.json")
    args = parser.parse_args()

    if args.mods:
        loaded = activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])
        print(f"Activated mods: {loaded}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = (not args.no_amp) and (device.type == "cuda")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    model = CivvisPolicyNet(map_channels=args.map_channels, num_loops=args.num_loops)
    n_params = model.count_parameters()

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded initial weights from {args.resume}")

    arena_cfg = EnvConfig.tactics_arena(
        map_script=args.map_script,
        width=args.width,
        height=args.height,
        max_turns=args.horizon_turns,
        opponent_ai=args.opponent,
        turn_structure=args.turn_structure,
        tactics_cities=args.tactics_cities,
        tactics_flag=not args.no_flag,
        tactics_fog=not args.no_fog,
        tactics_era=args.tactics_era,
    )

    ppo_cfg = PPOConfig(
        lr=args.lr,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        bptt_seq_len=args.bptt_seq_len,
        minibatch_steps=args.minibatch_steps,
        use_amp=use_amp,
    )
    reward_cfg = RewardConfig(
        score_delta_scale=args.score_shaping,
        terminal_score_scale=0.0,
        terminal_win_bonus=1.0,
        rejected_action_penalty=-0.005,
        step_penalty=-0.0005,
    )
    trainer = PPOTrainer(model, device=device, ppo_cfg=ppo_cfg, reward_cfg=reward_cfg)

    print(
        f"Phase 2 Combat PPO | device={device} ({dev_name}) | amp={'fp16' if use_amp else 'fp32'} | "
        f"params={n_params:,} | map={args.map_script} {args.width}x{args.height} cities={args.tactics_cities} "
        f"era={args.tactics_era} | envs={args.num_envs} | updates={args.updates} | vs={args.opponent}"
    )

    next_seed = 500_000
    init_seeds = [next_seed + i for i in range(args.num_envs)]
    next_seed += args.num_envs
    vec = _BalancedSeatVecEnv(arena_cfg, num_envs=args.num_envs, seeds=init_seeds)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{args.checkpoint_prefix}_best.pt"
    last_path = ckpt_dir / f"{args.checkpoint_prefix}_last.pt"

    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []
    best_wr = -1.0

    ev0 = evaluate_combat_suite(model, device=device, base_cfg=arena_cfg, deterministic=False)
    eval_history.append({"update": 0, "env_steps": 0, **{k: v for k, v in ev0.items() if k != "records"}})
    print(
        f"[Combat Eval u=   0 vs {args.opponent}] win={ev0['win_rate']*100:5.1f}% | "
        f"turns={ev0['mean_turns']:4.1f} | acts={ev0['mean_total_actions']:.0f} | "
        f"top={ev0['top_actions'][:5]} | {ev0['elapsed_s']:.1f}s"
    )

    obs = vec.observe_all()
    hidden = model.init_hidden(args.num_envs, device)
    last_turns = [-1] * args.num_envs
    guard = TurnCycleGuard(args.num_envs)
    ep_returns = np.zeros(args.num_envs, dtype=np.float64)
    t_start = time.perf_counter()

    for update in range(1, args.updates + 1):
        progress = (update - 1) / max(args.updates - 1, 1)
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = args.lr * (1.0 - 0.85 * progress)
        trainer.cfg.ent_coef = args.ent_coef + (args.ent_coef_end - args.ent_coef) * progress

        t_roll0 = time.perf_counter()
        model.eval()
        rollout: List[RolloutStep] = []
        ep_wins: List[float] = []
        completed_rets: List[float] = []

        for _step in range(args.rollout_steps):
            ticks_bool = []
            for i in range(args.num_envs):
                t_cur = int(obs[i]["turn"])
                ticks_bool.append(t_cur != last_turns[i])
                last_turns[i] = t_cur
            ticks_cpu = torch.tensor(ticks_bool, dtype=torch.bool)
            ticks_gpu = ticks_cpu.to(device)

            raw_legals = vec.legal_actions_all(include_features=True)
            legals = [
                guard.filter_legal(i, int(obs[i]["turn"]), raw_legals[i], obs[i])
                for i in range(args.num_envs)
            ]
            batch_cpu = collate_decisions(obs, legals)
            with torch.no_grad():
                batch_gpu = batch_cpu.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits, vals, next_hidden = model(batch_gpu, hidden, turn_tick=ticks_gpu)
                acts, lp, _ = segmented_sample_and_logprob(
                    logits, batch_gpu.cand_env_idx, batch_gpu.cand_counts, deterministic=False
                )
            local_list = acts.cpu().tolist()
            env_acts = [guard.record_action(i, legals[i], local_list[i]) for i in range(args.num_envs)]
            step_seeds = [next_seed + i for i in range(args.num_envs)]
            next_seed += args.num_envs

            stepped = vec.step_or_reset_all(env_acts, step_seeds)
            new_obs = []
            rews = np.zeros(args.num_envs, dtype=np.float32)
            dones = np.zeros(args.num_envs, dtype=np.float32)
            actives = np.zeros(args.num_envs, dtype=np.float32)

            for i, (o, raw_r, term, trunc, info) in enumerate(stepped):
                new_obs.append(o)
                if bool(info.get("auto_reset", False)):
                    dones[i] = 1.0
                    actives[i] = 0.0
                else:
                    r = compute_phase1_reward(raw_r, term, trunc, info, reward_cfg)
                    rews[i] = r
                    ep_returns[i] += r
                    actives[i] = 1.0
                    trainer.total_env_steps += 1
                    if term or trunc:
                        dones[i] = 1.0
                        ep_wins.append(1.0 if info["rl_won"] else 0.0)
                        completed_rets.append(float(ep_returns[i]))
                        ep_returns[i] = 0.0

            rollout.append(
                RolloutStep(
                    batch_cpu=batch_cpu,
                    hidden_in=hidden.detach().cpu(),
                    turn_ticks=ticks_cpu,
                    actions=acts.detach().cpu(),
                    log_probs=lp.detach().cpu(),
                    values=vals.detach().cpu(),
                    rewards=torch.from_numpy(rews),
                    dones=torch.from_numpy(dones),
                    active=torch.from_numpy(actives),
                )
            )
            hidden = next_hidden.detach()
            for i in range(args.num_envs):
                if dones[i] > 0.5:
                    hidden[i].zero_()
                    last_turns[i] = -1
                    guard.reset_env(i)
            obs = new_obs

        with torch.no_grad():
            last_ticks = torch.tensor(
                [int(obs[i]["turn"]) != last_turns[i] for i in range(args.num_envs)],
                dtype=torch.bool,
                device=device,
            )
            last_legals = vec.legal_actions_all(include_features=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _, last_vals, _ = model(
                    collate_decisions(obs, last_legals, device=device), hidden, turn_tick=last_ticks
                )
        roll_s = time.perf_counter() - t_roll0

        t_upd0 = time.perf_counter()
        metrics = trainer.update(rollout, last_vals)
        upd_s = time.perf_counter() - t_upd0

        sps = (args.rollout_steps * args.num_envs) / max(roll_s + upd_s, 1e-9)
        train_wr = float(np.mean(ep_wins)) if ep_wins else float("nan")
        mean_ret = float(np.mean(completed_rets)) if completed_rets else float("nan")
        history.append(
            {
                "update": update,
                "env_steps": trainer.total_env_steps,
                "roll_s": round(roll_s, 2),
                "upd_s": round(upd_s, 2),
                "steps_per_sec": round(sps, 1),
                "episodes_done": len(ep_wins),
                "train_win_rate": None if math.isnan(train_wr) else round(train_wr, 4),
                "train_ep_return": None if math.isnan(mean_ret) else round(mean_ret, 3),
                **{k: round(v, 4) for k, v in metrics.items()},
            }
        )
        if update == 1 or update % 5 == 0 or update == args.updates:
            wr_s = f"{train_wr*100:5.1f}% (n={len(ep_wins):2d})" if ep_wins else "  ---% (n= 0)"
            print(
                f"[u={update:4d}/{args.updates}] steps={trainer.total_env_steps:7d} | "
                f"roll={roll_s:4.1f}s upd={upd_s:4.1f}s ({sps:5.0f} sps) | "
                f"wr={wr_s} | ent={metrics['entropy']:.2f} kl={metrics['approx_kl']:.4f}"
            )

        if update % args.eval_every == 0 or update == args.updates:
            ev_det = evaluate_combat_suite(model, device=device, base_cfg=arena_cfg, deterministic=True)
            ev_sto = evaluate_combat_suite(model, device=device, base_cfg=arena_cfg, deterministic=False)
            eval_history.append(
                {
                    "update": update,
                    "env_steps": trainer.total_env_steps,
                    "deterministic": {k: v for k, v in ev_det.items() if k != "records"},
                    "stochastic": {k: v for k, v in ev_sto.items() if k != "records"},
                }
            )
            print(
                f"  >>> [Combat Eval u={update:4d} DET] win={ev_det['win_rate']*100:5.1f}% | "
                f"turns={ev_det['mean_turns']:4.1f} | acts={ev_det['mean_total_actions']:.0f} | "
                f"top={ev_det['top_actions'][:5]}"
            )
            print(
                f"  >>> [Combat Eval u={update:4d} STO] win={ev_sto['win_rate']*100:5.1f}% | "
                f"turns={ev_sto['mean_turns']:4.1f} | acts={ev_sto['mean_total_actions']:.0f}"
            )
            best_cand = max(ev_det["win_rate"], ev_sto["win_rate"])
            if best_cand >= best_wr:
                best_wr = best_cand
                trainer.save_checkpoint(
                    best_path, extra={"update": update, "eval_det": ev_det, "eval_sto": ev_sto}
                )

    trainer.save_checkpoint(last_path, extra={"update": trainer.total_updates})
    vec.close()
    wall_s = time.perf_counter() - t_start

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "device": dev_name,
                "param_count": n_params,
                "total_env_steps": trainer.total_env_steps,
                "total_wall_s": round(wall_s, 2),
                "history": history,
                "eval_history": eval_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nFinished Phase 2 Combat in {wall_s:.1f}s. Saved report to {out_path.resolve()}")


if __name__ == "__main__":
    main()

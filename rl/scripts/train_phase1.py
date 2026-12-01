"""Phase 1 Training: 50-Turn Economic Opening PPO on RX 6900 XT (ROCm) + Parallel Rust Envs.

Trains `CivvisPolicyNet` (~1.5M params) with clipped Recurrent PPO against CIVVIS's
built-in AI (`stock` by default) on 1v1 Duel Pangaea (Online speed, Simultaneous turns,
50-turn opening horizon) and periodically evaluates on the **held-out** canonical Phase 0
Suite A (seeds 1001..1008, seat-swapped = 16 games).

Run:
    .venv\\Scripts\\python.exe -u scripts\\train_phase1.py --updates 60 --num-envs 8
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import torch

from civvis_rl import ACTION_KINDS, EnvConfig, activate_mods
from civvis_rl.model import (
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    segmented_sample_and_logprob,
)
from civvis_rl.ppo import (
    PPOConfig,
    PPOTrainer,
    RewardConfig,
    RolloutStep,
    TorchPolicyAdapter,
    compute_phase1_reward,
)


CANONICAL_EVAL_SEEDS = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]


class _BalancedSeatVecEnv:
    """Runs half the parallel envs on `rl_seat=0` and half on `rl_seat=1`
    concurrently so the policy trains symmetrically on both simultaneous seats."""

    def __init__(self, base_cfg: EnvConfig, num_envs: int, seeds: List[int]):
        n0 = num_envs // 2
        n1 = num_envs - n0
        cfg0 = EnvConfig(**{**base_cfg.__dict__, "rl_seat": 0})
        cfg1 = EnvConfig(**{**base_cfg.__dict__, "rl_seat": 1})
        self.n0 = n0
        self.vec0 = cfg0.make_vec_env(num_envs=n0, seeds=seeds[:n0])
        self.vec1 = cfg1.make_vec_env(num_envs=n1, seeds=seeds[n0:])
        self._pool = ThreadPoolExecutor(max_workers=2)

    def observe_all(self):
        f0 = self._pool.submit(self.vec0.observe_all)
        f1 = self._pool.submit(self.vec1.observe_all)
        return f0.result() + f1.result()

    def legal_actions_all(self, include_features: bool = True):
        f0 = self._pool.submit(self.vec0.legal_actions_all, include_features)
        f1 = self._pool.submit(self.vec1.legal_actions_all, include_features)
        return f0.result() + f1.result()

    def step_or_reset_all(self, actions: List[int], next_seeds: List[int]):
        f0 = self._pool.submit(
            self.vec0.step_or_reset_all, actions[: self.n0], next_seeds[: self.n0]
        )
        f1 = self._pool.submit(
            self.vec1.step_or_reset_all, actions[self.n0 :], next_seeds[self.n0 :]
        )
        return f0.result() + f1.result()

    def close(self):
        self._pool.shutdown(wait=False)


@torch.no_grad()
def evaluate_on_canonical_suite(
    model: CivvisPolicyNet,
    device: torch.device,
    opponent_ai: str,
    horizon_turns: int,
    turn_structure: str,
    city_states: int,
    max_actions_per_turn: int,
    deterministic: bool = True,
    seeds: List[int] = CANONICAL_EVAL_SEEDS,
) -> Dict[str, Any]:
    """Held-out 16-game seat-swapped evaluation matching Phase 0 Suite A verbatim."""
    t0 = time.perf_counter()
    records = []
    kind_counts: Counter[str] = Counter()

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
            max_actions_per_turn=max_actions_per_turn,
            include_action_features=True,
        )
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
                    "rl_score": int(inf.get("score", 0)),
                    "rival_score": int(inf.get("lead_rival_score", 0)),
                    "rejected_actions": int(inf.get("rejected_actions", 0)),
                    "total_actions": int(inf.get("total_actions", 0)),
                }
            )

    elapsed_s = time.perf_counter() - t0
    n = len(records)
    wins = sum(1 for r in records if r["rl_won"])
    mean_rl = sum(r["rl_score"] for r in records) / max(n, 1)
    mean_rival = sum(r["rival_score"] for r in records) / max(n, 1)
    top_actions = kind_counts.most_common(8)
    return {
        "games": n,
        "wins": wins,
        "win_rate": round(wins / max(n, 1), 4),
        "mean_rl_score": round(mean_rl, 1),
        "mean_rival_score": round(mean_rival, 1),
        "mean_score_margin": round(mean_rl - mean_rival, 1),
        "score_ratio": round(mean_rl / max(mean_rival, 1e-9), 3),
        "mean_total_actions": round(sum(r["total_actions"] for r in records) / max(n, 1), 1),
        "top_actions": top_actions,
        "elapsed_s": round(elapsed_s, 2),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 1 50-turn opening PPO training")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=128, help="Steps per env per PPO update")
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--horizon-turns", type=int, default=50)
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--eval-opponent", type=str, default="stock")
    parser.add_argument("--balanced-seats", action="store_true", help="Split parallel envs 50/50 across rl_seat=0 and rl_seat=1")
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--max-actions-per-turn", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.996)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.012)
    parser.add_argument("--ent-coef-end", type=float, default=0.002)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-steps", type=int, default=32)
    parser.add_argument("--bptt-seq-len", type=int, default=16)
    parser.add_argument("--map-channels", type=int, default=96)
    parser.add_argument("--num-loops", type=int, default=7)
    parser.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP on GPU")
    parser.add_argument("--mods", type=str, default=None, help="Comma-separated CIVVIS mod dirs (e.g. ../mods/bbg)")
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--max-wall-minutes", type=float, default=None, help="Optional wall-clock budget in minutes (stops gracefully)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    parser.add_argument("--resume-weights-only", action="store_true", help="Load only model weights (e.g. from BC warm-start)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-prefix", type=str, default="phase1")
    parser.add_argument("--output", type=str, default="results/phase1_run.json")
    args = parser.parse_args()

    if args.mods:
        mod_paths = [m.strip() for m in args.mods.split(",") if m.strip()]
        loaded_mods = activate_mods(mod_paths)
        print(f"Activated mods: {loaded_mods}")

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
    print(
        f"Phase 1 PPO | device={device} ({dev_name}) | amp={'fp16' if use_amp else 'fp32'} | "
        f"params={n_params:,} (C={args.map_channels}, K={args.num_loops}, bptt={args.bptt_seq_len}) | "
        f"envs={args.num_envs} | rollout={args.rollout_steps}x{args.num_envs}={args.rollout_steps*args.num_envs} | "
        f"updates={args.updates} | opponent={args.opponent} | mode={args.turn_structure}"
    )

    ppo_cfg = PPOConfig(
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        ppo_epochs=args.ppo_epochs,
        minibatch_steps=args.minibatch_steps,
        bptt_seq_len=args.bptt_seq_len,
        use_amp=use_amp,
    )
    reward_cfg = RewardConfig()
    trainer = PPOTrainer(model, device=device, ppo_cfg=ppo_cfg, reward_cfg=reward_cfg)

    start_update = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if not args.resume_weights_only and "optimizer_state" in ckpt:
            trainer.optimizer.load_state_dict(ckpt["optimizer_state"])
            trainer.total_env_steps = int(ckpt.get("total_env_steps", 0))
            trainer.total_updates = int(ckpt.get("total_updates", 0))
            start_update = trainer.total_updates
        print(
            f"Resumed from {args.resume} (weights_only={args.resume_weights_only}, "
            f"start_update={start_update}, total_env_steps={trainer.total_env_steps:,})"
        )

    # Disjoint training seeds starting at 100_000 (canonical eval is 1001..1008).
    next_train_seed = 100_000 + start_update * args.rollout_steps * args.num_envs
    init_seeds = [next_train_seed + i for i in range(args.num_envs)]
    next_train_seed += args.num_envs

    train_cfg = EnvConfig(
        players=2,
        city_states=args.city_states,
        speed="online",
        turn_structure=args.turn_structure,
        difficulty="prince",
        opponent_ai=args.opponent,
        rl_seat=0,
        max_turns=args.horizon_turns,
        max_actions_per_turn=args.max_actions_per_turn,
        include_action_features=True,
    )
    if args.balanced_seats and args.num_envs >= 2:
        vec = _BalancedSeatVecEnv(train_cfg, num_envs=args.num_envs, seeds=init_seeds)
    else:
        vec = train_cfg.make_vec_env(num_envs=args.num_envs, seeds=init_seeds)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_best.pt"
    last_ckpt_path = ckpt_dir / f"{args.checkpoint_prefix}_last.pt"

    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []
    best_eval_score = -1e9

    # Baseline update-0 held-out eval against canonical eval opponent
    ev0 = evaluate_on_canonical_suite(
        model,
        device=device,
        opponent_ai=args.eval_opponent,
        horizon_turns=args.horizon_turns,
        turn_structure=args.turn_structure,
        city_states=args.city_states,
        max_actions_per_turn=args.max_actions_per_turn,
        deterministic=False,
    )
    eval_history.append(
        {"update": start_update, "env_steps": trainer.total_env_steps, **{k: v for k, v in ev0.items() if k != "records"}}
    )
    print(
        f"[Eval u={start_update:4d} vs {args.eval_opponent}] win={ev0['win_rate']*100:5.1f}% | "
        f"score={ev0['mean_rl_score']:5.1f} vs {ev0['mean_rival_score']:5.1f} "
        f"(ratio={ev0['score_ratio']:.2f}) | acts={ev0['mean_total_actions']:.0f} | {ev0['elapsed_s']:.1f}s"
    )

    obs = vec.observe_all()
    hidden = model.init_hidden(args.num_envs, device)
    last_turns = [-1] * args.num_envs
    guard = TurnCycleGuard(args.num_envs)
    ep_scores_rl: List[float] = []
    ep_scores_rival: List[float] = []
    ep_wins: List[float] = []
    ep_returns = np.zeros(args.num_envs, dtype=np.float64)
    completed_ep_returns: List[float] = []

    t_start = time.perf_counter()

    for update in range(1, args.updates + 1):
        # Linear LR and entropy annealing (tracks wall-clock progress when --max-wall-minutes is set)
        step_progress = (update - 1) / max(args.updates - 1, 1)
        if args.max_wall_minutes is not None and args.max_wall_minutes > 0:
            time_progress = (time.perf_counter() - t_start) / (args.max_wall_minutes * 60.0)
            progress = min(1.0, max(step_progress, time_progress))
        else:
            progress = step_progress
        frac = 1.0 - 0.9 * progress
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = args.lr * frac
        trainer.cfg.ent_coef = args.ent_coef + (args.ent_coef_end - args.ent_coef) * progress

        t_roll0 = time.perf_counter()
        model.eval()
        rollout: List[RolloutStep] = []
        ep_scores_rl.clear()
        ep_scores_rival.clear()
        ep_wins.clear()
        completed_ep_returns.clear()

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
                acts, lp, _ent = segmented_sample_and_logprob(
                    logits, batch_gpu.cand_env_idx, batch_gpu.cand_counts, deterministic=False
                )
            local_act_list = acts.cpu().tolist()
            env_act_list = [
                guard.record_action(i, legals[i], local_act_list[i])
                for i in range(args.num_envs)
            ]
            step_seeds = [next_train_seed + i for i in range(args.num_envs)]
            next_train_seed += args.num_envs

            stepped = vec.step_or_reset_all(env_act_list, step_seeds)

            new_obs = []
            rews = np.zeros(args.num_envs, dtype=np.float32)
            dones = np.zeros(args.num_envs, dtype=np.float32)
            actives = np.zeros(args.num_envs, dtype=np.float32)

            for i, (o, raw_r, term, trunc, info) in enumerate(stepped):
                new_obs.append(o)
                was_reset = bool(info.get("auto_reset", False))
                if was_reset:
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
                        ep_scores_rl.append(float(info["score"]))
                        ep_scores_rival.append(float(info["lead_rival_score"]))
                        ep_wins.append(1.0 if info["rl_won"] else 0.0)
                        completed_ep_returns.append(float(ep_returns[i]))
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

        steps_this_upd = args.rollout_steps * args.num_envs
        sps = steps_this_upd / max(roll_s + upd_s, 1e-9)
        mean_ep_rl = float(np.mean(ep_scores_rl)) if ep_scores_rl else float("nan")
        mean_ep_rv = float(np.mean(ep_scores_rival)) if ep_scores_rival else float("nan")
        mean_ep_ret = float(np.mean(completed_ep_returns)) if completed_ep_returns else float("nan")

        row = {
            "update": update,
            "env_steps": trainer.total_env_steps,
            "roll_s": round(roll_s, 2),
            "upd_s": round(upd_s, 2),
            "steps_per_sec": round(sps, 1),
            "episodes_done": len(ep_scores_rl),
            "train_rl_score": None if math.isnan(mean_ep_rl) else round(mean_ep_rl, 1),
            "train_rival_score": None if math.isnan(mean_ep_rv) else round(mean_ep_rv, 1),
            "train_ep_return": None if math.isnan(mean_ep_ret) else round(mean_ep_ret, 3),
            **{k: round(v, 4) for k, v in metrics.items()},
        }
        history.append(row)

        if update == 1 or update % 10 == 0 or update == args.updates:
            sc_str = (
                f"{mean_ep_rl:5.1f}/{mean_ep_rv:5.1f} (n={len(ep_scores_rl):2d})"
                if ep_scores_rl
                else "  ---/--- (n= 0)"
            )
            print(
                f"[u={start_update+update:4d}/{start_update+args.updates}] steps={trainer.total_env_steps:7d} | "
                f"roll={roll_s:4.1f}s upd={upd_s:4.1f}s ({sps:5.0f} sps) | "
                f"score={sc_str} | ret={mean_ep_ret:5.2f} | "
                f"pg={metrics['pg_loss']:+.3f} vf={metrics['vf_loss']:.3f} "
                f"ent={metrics['entropy']:.2f} kl={metrics['approx_kl']:.4f}"
            )

        wall_elapsed = time.perf_counter() - t_start
        time_budget_hit = (
            args.max_wall_minutes is not None
            and wall_elapsed >= args.max_wall_minutes * 60.0
        )
        is_last = (update == args.updates) or time_budget_hit

        if update % args.eval_every == 0 or is_last:
            ev_det = evaluate_on_canonical_suite(
                model,
                device=device,
                opponent_ai=args.eval_opponent,
                horizon_turns=args.horizon_turns,
                turn_structure=args.turn_structure,
                city_states=args.city_states,
                max_actions_per_turn=args.max_actions_per_turn,
                deterministic=True,
            )
            ev_sto = evaluate_on_canonical_suite(
                model,
                device=device,
                opponent_ai=args.eval_opponent,
                horizon_turns=args.horizon_turns,
                turn_structure=args.turn_structure,
                city_states=args.city_states,
                max_actions_per_turn=args.max_actions_per_turn,
                deterministic=False,
            )
            global_u = start_update + update
            eval_entry = {
                "update": global_u,
                "env_steps": trainer.total_env_steps,
                "deterministic": {k: v for k, v in ev_det.items() if k != "records"},
                "stochastic": {k: v for k, v in ev_sto.items() if k != "records"},
            }
            eval_history.append(eval_entry)
            print(
                f"  >>> [Eval u={global_u:4d} DET vs {args.eval_opponent}] win={ev_det['win_rate']*100:5.1f}% | "
                f"score={ev_det['mean_rl_score']:5.1f} vs {ev_det['mean_rival_score']:5.1f} "
                f"(ratio={ev_det['score_ratio']:.2f}) | acts={ev_det['mean_total_actions']:.0f} | "
                f"top={ev_det['top_actions'][:5]}"
            )
            print(
                f"  >>> [Eval u={global_u:4d} STO vs {args.eval_opponent}] win={ev_sto['win_rate']*100:5.1f}% | "
                f"score={ev_sto['mean_rl_score']:5.1f} vs {ev_sto['mean_rival_score']:5.1f} "
                f"(ratio={ev_sto['score_ratio']:.2f}) | acts={ev_sto['mean_total_actions']:.0f}"
            )
            best_cand = max(ev_det["mean_rl_score"], ev_sto["mean_rl_score"])
            if best_cand > best_eval_score:
                best_eval_score = best_cand
                trainer.save_checkpoint(
                    best_ckpt_path,
                    extra={"update": global_u, "eval_det": ev_det, "eval_sto": ev_sto},
                )

        if time_budget_hit:
            print(
                f"Reached wall-clock budget ({args.max_wall_minutes:.1f} min) at update {start_update + update}; stopping gracefully."
            )
            break

    trainer.save_checkpoint(last_ckpt_path, extra={"update": trainer.total_updates})
    if hasattr(vec, "close"):
        vec.close()
    total_wall_s = time.perf_counter() - t_start

    out = {
        "config": vars(args),
        "device": dev_name,
        "param_count": n_params,
        "total_env_steps": trainer.total_env_steps,
        "total_wall_s": round(total_wall_s, 2),
        "history": history,
        "eval_history": eval_history,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nFinished Phase 1 training in {total_wall_s:.1f}s. Saved report to {out_path.resolve()}")


if __name__ == "__main__":
    main()

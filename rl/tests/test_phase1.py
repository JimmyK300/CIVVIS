"""Unit and GPU integration tests for Phase 1 policy network and PPO trainer."""

import numpy as np
import pytest
import torch

from civvis_rl import CivvisEnv, EnvConfig
from civvis_rl.model import (
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    merge_batched_decisions,
    segmented_evaluate,
    segmented_log_softmax,
    segmented_sample_and_logprob,
)
from civvis_rl.ppo import PPOConfig, PPOTrainer, RewardConfig, RolloutStep, compute_phase1_reward


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_model_param_count_in_target_range():
    model = CivvisPolicyNet()
    n_params = model.count_parameters()
    # Plan target: ~1-3M parameters
    assert 1_000_000 <= n_params <= 3_000_000, f"Unexpected param count: {n_params}"


def test_segmented_log_softmax_matches_categorical():
    torch.manual_seed(0)
    counts = [1, 7, 23, 5]
    env_idx = torch.cat([torch.full((c,), i, dtype=torch.long) for i, c in enumerate(counts)])
    logits = torch.randn(sum(counts), dtype=torch.float32)
    actions = torch.tensor([0, 3, 19, 2], dtype=torch.long)

    lp, ent = segmented_evaluate(logits, env_idx, counts, actions)
    lp_all = segmented_log_softmax(logits, env_idx, len(counts))

    offset = 0
    for i, c in enumerate(counts):
        dist = torch.distributions.Categorical(logits=logits[offset : offset + c])
        assert torch.allclose(lp[i], dist.log_prob(actions[i]), atol=1e-5)
        assert torch.allclose(ent[i], dist.entropy(), atol=1e-5)
        assert torch.allclose(lp_all[offset : offset + c], dist.logits, atol=1e-5)
        offset += c


def test_forward_backward_on_real_env_batch():
    dev = _device()
    cfg = EnvConfig(
        players=2,
        city_states=1,
        speed="online",
        turn_structure="simultaneous",
        opponent_ai="wheels",
        max_turns=15,
    )
    vec = cfg.make_vec_env(num_envs=4, seeds=[501, 502, 503, 504])
    obs = vec.observe_all()
    legals = vec.legal_actions_all(include_features=True)

    model = CivvisPolicyNet().to(dev)
    h = model.init_hidden(4, dev)
    batch = collate_decisions(obs, legals, device=dev)
    logits, vals, h_next = model(batch, h)

    assert logits.shape == (sum(batch.cand_counts),)
    assert vals.shape == (4,)
    assert h_next.shape == (4, model.d_model)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(vals).all()

    acts, lp, ent = segmented_sample_and_logprob(logits, batch.cand_env_idx, batch.cand_counts)
    assert acts.shape == (4,)
    for i, c in enumerate(batch.cand_counts):
        assert 0 <= int(acts[i].item()) < c

    loss = -lp.mean() + vals.pow(2).mean() - 0.01 * ent.mean()
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 10
    assert all(np.isfinite(g) for g in grad_norms)


def test_mini_ppo_rollout_and_update():
    dev = _device()
    torch.manual_seed(42)
    cfg = EnvConfig(
        players=2,
        city_states=1,
        speed="online",
        turn_structure="simultaneous",
        opponent_ai="wheels",
        max_turns=15,
        max_actions_per_turn=32,
    )
    vec = cfg.make_vec_env(num_envs=2, seeds=[601, 602])
    model = CivvisPolicyNet()
    trainer = PPOTrainer(
        model,
        device=dev,
        ppo_cfg=PPOConfig(ppo_epochs=2, minibatch_steps=4),
        reward_cfg=RewardConfig(),
    )

    h = model.init_hidden(2, dev)
    obs = vec.observe_all()
    rollout = []
    next_seed = 700

    for _ in range(8):
        legals = vec.legal_actions_all(include_features=True)
        batch_cpu = collate_decisions(obs, legals)
        with torch.no_grad():
            logits, vals, h_next = model(batch_cpu.to(dev), h)
            acts, lp, _ = segmented_sample_and_logprob(logits, batch_cpu.cand_env_idx.to(dev), batch_cpu.cand_counts)
        act_list = acts.cpu().tolist()
        step_seeds = [next_seed + i for i in range(2)]
        next_seed += 2
        res = vec.step_or_reset_all(act_list, step_seeds)

        new_obs, rews, dones, actives = [], [], [], []
        for i, (o, raw_r, term, trunc, info) in enumerate(res):
            new_obs.append(o)
            was_reset = bool(info.get("auto_reset", False))
            if was_reset:
                rews.append(0.0)
                dones.append(1.0)
                actives.append(0.0)
            else:
                rews.append(compute_phase1_reward(raw_r, term, trunc, info, trainer.rcfg))
                dones.append(1.0 if (term or trunc) else 0.0)
                actives.append(1.0)

        rollout.append(
            RolloutStep(
                batch_cpu=batch_cpu,
                hidden_in=h.detach().cpu(),
                actions=acts.detach().cpu(),
                log_probs=lp.detach().cpu(),
                values=vals.detach().cpu(),
                rewards=torch.tensor(rews, dtype=torch.float32),
                dones=torch.tensor(dones, dtype=torch.float32),
                active=torch.tensor(actives, dtype=torch.float32),
            )
        )
        h = h_next.detach()
        for i, d in enumerate(dones):
            if d > 0.5:
                h[i].zero_()
        obs = new_obs

    with torch.no_grad():
        legals = vec.legal_actions_all(include_features=True)
        _, last_vals, _ = model(collate_decisions(obs, legals, device=dev), h)

    before_w = model.kind_head[-1].weight.detach().clone()
    metrics = trainer.update(rollout, last_vals)
    after_w = model.kind_head[-1].weight.detach()

    assert np.isfinite(metrics["pg_loss"])
    assert np.isfinite(metrics["vf_loss"])
    assert np.isfinite(metrics["entropy"])
    assert not torch.allclose(before_w, after_w)


def test_merge_batched_decisions_exact_equivalence():
    dev = _device()
    torch.manual_seed(7)
    cfg = EnvConfig(players=2, city_states=1, speed="online", turn_structure="simultaneous", opponent_ai="wheels", max_turns=10)
    vec = cfg.make_vec_env(num_envs=2, seeds=[801, 802])
    b1 = collate_decisions(vec.observe_all(), vec.legal_actions_all(include_features=True))
    vec.step_all([0, 0])
    b2 = collate_decisions(vec.observe_all(), vec.legal_actions_all(include_features=True))

    model = CivvisPolicyNet().to(dev).eval()
    h1 = torch.randn(2, model.d_model, device=dev)
    h2 = torch.randn(2, model.d_model, device=dev)
    with torch.no_grad():
        l1, v1, _ = model(b1.to(dev), h1)
        l2, v2, _ = model(b2.to(dev), h2)
        merged = merge_batched_decisions([b1, b2]).to(dev)
        lm, vm, _ = model(merged, torch.cat([h1, h2], dim=0))

    assert torch.allclose(lm, torch.cat([l1, l2], dim=0), atol=1e-4)
    assert torch.allclose(vm, torch.cat([v1, v2], dim=0), atol=1e-4)


"""Unit and GPU integration tests for Looped Hex-CNN, Macro GRU, BPTT PPO, and FP16 AMP."""

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from civvis_rl import KIND_TO_INDEX, EnvConfig
from civvis_rl.model import (
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    merge_batched_decisions,
    segmented_evaluate,
    segmented_log_softmax,
    segmented_sample_and_logprob,
)
from civvis_rl.ppo import (
    PPOConfig,
    PPOTrainer,
    RewardConfig,
    RolloutStep,
    TorchPolicyAdapter,
    compute_phase1_reward,
    load_policy_checkpoint,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_model_param_count_in_target_range():
    model = CivvisPolicyNet()
    n_params = model.count_parameters()
    # Phase 2 Looped Hex-CNN target: ~1.35M parameters
    assert 1_100_000 <= n_params <= 2_000_000, f"Unexpected param count: {n_params}"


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


def test_turn_cycle_guard_policy_cooldown():
    guard = TurnCycleGuard(num_envs=1, policy_cooldown_turns=8)
    slot_k = KIND_TO_INDEX["slot_policy"]
    unslot_k = KIND_TO_INDEX["unslot_policy"]
    end_k = KIND_TO_INDEX["end_turn"]

    def make_legal():
        return {
            "count": 3,
            "kinds": np.array([slot_k, unslot_k, end_k], dtype=np.int32),
            "kind_mask": np.zeros(len(KIND_TO_INDEX), dtype=np.bool_),
            "features": None,
            "entity_types": np.array([0, 0, 0], dtype=np.int8),
            "entity_ids": np.array([-1, -1, -1], dtype=np.int64),
            "targets": np.array([[-1, -1], [-1, -1], [-1, -1]], dtype=np.int32),
            "end_turn_idx": 2,
        }

    # Turn 5: slot a policy
    leg5 = guard.filter_legal(0, 5, make_legal())
    assert leg5["count"] == 3
    guard.record_action(0, leg5, 0)  # slot_policy

    # Turn 6 (1 turn later): unslot_policy must be masked, slot_policy & end_turn allowed
    leg6 = guard.filter_legal(0, 6, make_legal())
    assert unslot_k not in set(leg6["kinds"].tolist())
    assert slot_k in set(leg6["kinds"].tolist())

    # Turn 13 (8 turns later): cooldown expired, unslot_policy allowed again
    leg13 = guard.filter_legal(0, 13, make_legal())
    assert unslot_k in set(leg13["kinds"].tolist())


def test_macro_gru_turn_tick_gating():
    dev = _device()
    cfg = EnvConfig(players=2, city_states=1, turn_structure="simultaneous", opponent_ai="wheels", max_turns=10)
    vec = cfg.make_vec_env(num_envs=2, seeds=[511, 512])
    batch = collate_decisions(vec.observe_all(), vec.legal_actions_all(include_features=True), device=dev)

    model = CivvisPolicyNet().to(dev).eval()
    h0 = torch.randn(2, model.d_model, device=dev)
    ticks = torch.tensor([True, False], dtype=torch.bool, device=dev)
    with torch.no_grad():
        _, _, h1 = model(batch, h0, turn_tick=ticks)

    # Env 0 ticked -> changed; Env 1 did not tick -> bitwise identical
    assert not torch.allclose(h1[0], h0[0])
    assert torch.equal(h1[1], h0[1])


@pytest.mark.parametrize("arena", ["duel", "battlefield"])
def test_forward_backward_on_real_env_batch(arena):
    dev = _device()
    if arena == "duel":
        cfg = EnvConfig(
            players=2,
            city_states=1,
            speed="online",
            turn_structure="simultaneous",
            opponent_ai="wheels",
            max_turns=15,
        )
    else:
        cfg = EnvConfig.tactics_arena(
            map_script="battlefield",
            width=20,
            height=20,
            max_turns=15,
            opponent_ai="wheels",
            tactics_era="classical",
        )
    vec = cfg.make_vec_env(num_envs=4, seeds=[501, 502, 503, 504])
    obs = vec.observe_all()
    legals = vec.legal_actions_all(include_features=True)

    model = CivvisPolicyNet().to(dev)
    h = model.init_hidden(4, dev)
    batch = collate_decisions(obs, legals, device=dev)
    use_amp = dev.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        logits, vals, h_next = model(batch, h, turn_tick=torch.ones(4, dtype=torch.bool, device=dev))

    assert logits.dtype == torch.float32
    assert vals.dtype == torch.float32
    assert h_next.dtype == torch.float32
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
    assert model.macro_gru.weight_ih.grad is not None
    assert model.macro_gru.weight_ih.grad.norm().item() > 0.0


def test_mini_bptt_amp_ppo_rollout_update_and_checkpoint():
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
        ppo_cfg=PPOConfig(ppo_epochs=2, minibatch_steps=8, bptt_seq_len=4, use_amp=True),
        reward_cfg=RewardConfig(),
    )

    h = model.init_hidden(2, dev)
    last_turns = [-1, -1]
    obs = vec.observe_all()
    rollout = []
    next_seed = 700

    for _ in range(8):
        ticks = torch.tensor([int(obs[i]["turn"]) != last_turns[i] for i in range(2)], dtype=torch.bool)
        for i in range(2):
            last_turns[i] = int(obs[i]["turn"])
        legals = vec.legal_actions_all(include_features=True)
        batch_cpu = collate_decisions(obs, legals)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=trainer.use_amp):
                logits, vals, h_next = model(batch_cpu.to(dev), h, turn_tick=ticks.to(dev))
            acts, lp, _ = segmented_sample_and_logprob(
                logits, batch_cpu.cand_env_idx.to(dev), batch_cpu.cand_counts
            )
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
                turn_ticks=ticks,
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
                last_turns[i] = -1
        obs = new_obs

    with torch.no_grad():
        legals = vec.legal_actions_all(include_features=True)
        _, last_vals, _ = model(collate_decisions(obs, legals, device=dev), h)

    before_w = model.kind_head[-1].weight.detach().clone()
    before_gru = model.macro_gru.weight_ih.detach().clone()
    metrics = trainer.update(rollout, last_vals)
    after_w = model.kind_head[-1].weight.detach()
    after_gru = model.macro_gru.weight_ih.detach()

    assert np.isfinite(metrics["pg_loss"])
    assert np.isfinite(metrics["vf_loss"])
    assert np.isfinite(metrics["entropy"])
    assert not torch.allclose(before_w, after_w)
    assert not torch.allclose(before_gru, after_gru)

    # Checkpoint save + load roundtrip & TorchPolicyAdapter smoke test
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "test_ckpt.pt"
        trainer.save_checkpoint(ckpt_path, extra={"tag": "unit"})
        loaded, payload = load_policy_checkpoint(ckpt_path, device=dev)
        assert payload["model_config"]["arch_version"] >= 2
        assert payload["model_config"]["use_choice_embeddings"] is True
        assert payload["model_config"]["num_loops"] == 7
        adapter = TorchPolicyAdapter(loaded, device=dev, num_envs=2, deterministic=True)
        acts_out, _ = adapter.act_batch(obs, legals)
        assert len(acts_out) == 2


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


@pytest.mark.parametrize("shape", [(2, 16, 26, 44), (2, 16, 21, 23)])
@pytest.mark.parametrize("wraps", [True, False])
def test_subgrid_dilated2_conv3x3_exact_equivalence(shape, wraps):
    from civvis_rl.model import _dilated2_conv3x3, _pad_spatial

    torch.manual_seed(123)
    x = torch.randn(*shape, dtype=torch.float32)
    conv_d1 = torch.nn.Conv2d(shape[1], shape[1], kernel_size=3, dilation=1, padding=0, bias=False)
    y_fast = _dilated2_conv3x3(x, conv_d1, wraps_east_west=wraps)
    y_ref = torch.nn.functional.conv2d(_pad_spatial(x, 2, wraps), conv_d1.weight, dilation=2)
    assert torch.allclose(y_fast, y_ref, atol=1e-5)

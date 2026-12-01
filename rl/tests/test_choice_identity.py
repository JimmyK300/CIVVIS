"""Acceptance tests for v2 choice-identity encoding, cross-process hash stability,
and TurnCycleGuard candidate reindexing alignment."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch

from civvis_rl import (
    ACTION_KINDS,
    CHOICE_BUCKETS,
    CHOICE_EXTRA_DIM,
    CivvisEnv,
    ExpertRecorderPool,
)
from civvis_rl.model import CivvisPolicyNet, TurnCycleGuard, collate_decisions


def test_choice_ids_cross_process_determinism():
    """Acceptance 3b: exact same two FNV-1a hash IDs across two separate processes."""
    code = (
        "import json; from civvis_rl import CivvisEnv; "
        "e = CivvisEnv(seed=900001, opponent_ai='stock', turn_structure='simultaneous', max_turns=100, barbarians=True); "
        "e.reset(900001); e.step_builtin_turn('moonshot'); "
        "leg = e.legal_actions(include_features=True, include_tokens=True); "
        "print(json.dumps({'tokens': leg['choice_tokens'], 'ids': leg['choice_ids'].tolist(), 'extras': leg['choice_extras'].tolist()}))"
    )
    out1 = json.loads(subprocess.check_output([sys.executable, "-c", code], text=True))
    out2 = json.loads(subprocess.check_output([sys.executable, "-c", code], text=True))

    assert out1["tokens"] == out2["tokens"]
    assert out1["ids"] == out2["ids"]
    assert np.allclose(out1["extras"], out2["extras"])

    # Empty tokens must map strictly to (0, 0); non-empty tokens to 1..CHOICE_BUCKETS-1
    produce_ids = []
    for tok, (h1, h2) in zip(out1["tokens"], out1["ids"]):
        if tok == "":
            assert (h1, h2) == (0, 0)
        else:
            assert 1 <= h1 < CHOICE_BUCKETS
            assert 1 <= h2 < CHOICE_BUCKETS
            if tok.startswith("produce:"):
                produce_ids.append((tok, (h1, h2)))
    assert len(produce_ids) >= 3
    # Every distinct produce token must get a distinct (h1, h2) pair
    tok_set = {t for t, _ in produce_ids}
    id_set = {pair for _, pair in produce_ids}
    assert len(tok_set) == len(id_set)


def test_turn_cycle_guard_preserves_choice_alignment():
    """Acceptance 3c: after TurnCycleGuard filters candidates, every surviving candidate's
    features, choice_ids, choice_extras, and choice_tokens match the unfiltered Rust
    legal_actions at the original index returned by record_action()."""
    env = CivvisEnv(
        seed=900001,
        opponent_ai="stock",
        turn_structure="simultaneous",
        max_turns=100,
        barbarians=True,
    )
    env.reset(900001)
    # Advance 1 turn so city is founded and produce/research/civic options exist
    env.step_builtin_turn("moonshot")
    obs = env.observe()
    raw_leg = env.legal_actions(include_features=True, include_tokens=True)

    # Mark city as busy or simulate having already picked produce to force filtering
    guard = TurnCycleGuard(num_envs=1, mask_busy_city_produce=True, policy_cooldown_turns=8)
    turn = int(obs["turn"])

    # Pick a produce action via guard to add (produce, city_id) to _seen
    prod_idxs = [i for i in range(raw_leg["count"]) if ACTION_KINDS[raw_leg["kinds"][i]] == "produce"]
    assert len(prod_idxs) >= 2
    guard.filter_legal(0, turn, raw_leg, obs)
    orig0 = guard.record_action(0, raw_leg, prod_idxs[0])
    assert orig0 == prod_idxs[0]

    # Now filter_legal MUST drop all produce actions for that city, reindexing the rest
    filtered = guard.filter_legal(0, turn, raw_leg, obs)
    assert filtered["count"] < raw_leg["count"]
    assert filtered["choice_ids"].shape == (filtered["count"], 2)
    assert filtered["choice_extras"].shape == (filtered["count"], CHOICE_EXTRA_DIM)
    assert len(filtered["choice_tokens"]) == filtered["count"]

    orig_indices = filtered["_orig_indices"]
    for local_i in range(filtered["count"]):
        orig_i = int(orig_indices[local_i])
        assert int(filtered["kinds"][local_i]) == int(raw_leg["kinds"][orig_i])
        assert int(filtered["entity_types"][local_i]) == int(raw_leg["entity_types"][orig_i])
        assert int(filtered["entity_ids"][local_i]) == int(raw_leg["entity_ids"][orig_i])
        assert np.array_equal(filtered["targets"][local_i], raw_leg["targets"][orig_i])
        assert np.array_equal(filtered["features"][local_i], raw_leg["features"][orig_i])
        assert np.array_equal(filtered["choice_ids"][local_i], raw_leg["choice_ids"][orig_i])
        assert np.array_equal(filtered["choice_extras"][local_i], raw_leg["choice_extras"][orig_i])
        assert filtered["choice_tokens"][local_i] == raw_leg["choice_tokens"][orig_i]

    # Forward pass on filtered batch must succeed cleanly
    model = CivvisPolicyNet()
    batch = collate_decisions([obs], [filtered])
    h = model.init_hidden(1, torch.device("cpu"))
    logits, val, h2 = model(batch, h)
    assert logits.shape == (filtered["count"],)
    assert torch.isfinite(logits).all()


def test_v2_model_distinguishes_city_produce_items():
    """Acceptance 3a (fast unit check): a fresh v2 CivvisPolicyNet produces distinct
    logits across same-city produce items (unlike v1 where max_dlogit == 0.0)."""
    pool = ExpertRecorderPool(
        seats=[0, 1],
        opponent_ai="stock",
        players=2,
        city_states=2,
        barbarians=True,
        speed="online",
        turn_structure="simultaneous",
        max_turns=100,
    )
    eps = pool.record_wave(seeds=[900001, 900001], ai_spec="moonshot", max_samples_per_ep=4000, include_tokens=True)
    model = CivvisPolicyNet()
    model.eval()
    prod_checked = 0
    for ep in eps:
        for s in ep["samples"]:
            leg = s["legal"]
            t_idx = int(s["action_idx"])
            if ACTION_KINDS[int(leg["kinds"][t_idx])] != "produce":
                continue
            eid = int(leg["entity_ids"][t_idx])
            cp = np.nonzero(
                (leg["kinds"] == int(leg["kinds"][t_idx]))
                & (leg["entity_ids"] == eid)
            )[0]
            if len(cp) < 2:
                continue
            batch = collate_decisions([s["obs"]], [leg])
            h = model.init_hidden(1, torch.device("cpu"))
            with torch.no_grad():
                logits, _, _ = model(batch, h)
            cp_logits = logits[cp].numpy()
            assert float(np.max(np.abs(cp_logits - cp_logits[0]))) > 1e-6
            # Every pair of candidates in this city must have distinct (target, choice_ids)
            sigs = {
                (int(leg["targets"][j][0]), int(leg["targets"][j][1]), int(leg["choice_ids"][j][0]), int(leg["choice_ids"][j][1]))
                for j in cp
            }
            assert len(sigs) == len(cp)
            prod_checked += 1
            if prod_checked >= 15:
                break
        if prod_checked >= 15:
            break
    assert prod_checked >= 10

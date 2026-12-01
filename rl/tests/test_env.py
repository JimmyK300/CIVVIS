"""Determinism, contract, and parallelism tests for `civvis_rl`."""

import numpy as np
import pytest

from civvis_rl import (
    ACTION_FEATURE_WIDTH,
    ACTION_KINDS,
    CITY_FEATURE_DIM,
    ENTITY_TYPES,
    PLANES,
    UNIT_FEATURE_DIM,
    CivvisEnv,
    CivvisVecEnv,
    EnvConfig,
    run_builtin_matches,
)
from civvis_rl.baselines import EndTurnOnlyPolicy, RandomLegalPolicy, SimplePriorityPolicy


def test_metadata_constants():
    assert len(PLANES) == 25
    assert len(ACTION_KINDS) == 88
    assert ACTION_FEATURE_WIDTH == 136
    assert UNIT_FEATURE_DIM == 10
    assert CITY_FEATURE_DIM == 10
    assert list(ENTITY_TYPES) == ["civilization", "city", "unit"]


@pytest.mark.parametrize("turn_structure", ["sequential", "simultaneous"])
def test_observe_and_legal_actions_shapes(turn_structure):
    env = CivvisEnv(
        seed=42,
        players=2,
        city_states=2,
        speed="online",
        turn_structure=turn_structure,
        max_turns=25,
    )
    obs = env.observe()
    w, h = obs["width"], obs["height"]
    assert w == 44 and h == 26  # Duel preset for 2 players
    assert obs["planes"].shape == (25, h, w)
    assert obs["planes"].dtype == np.float32
    assert obs["global"].shape == (43,)
    assert obs["global"].dtype == np.float32
    assert obs["unit_features"].ndim == 2 and obs["unit_features"].shape[1] == UNIT_FEATURE_DIM
    assert obs["city_features"].ndim == 2 and obs["city_features"].shape[1] == CITY_FEATURE_DIM
    assert len(obs["unit_ids"]) == obs["unit_features"].shape[0]
    assert len(obs["city_ids"]) == obs["city_features"].shape[0]
    assert obs["turn"] == 1
    assert obs["alive"] is True
    assert obs["done"] is False

    # Fog-of-war sanity: on turn 1, most of the map must be unexplored.
    explored_frac = float(obs["planes"][1].mean())
    assert 0.0 < explored_frac < 0.25

    legal = env.legal_actions(include_features=True)
    n = legal["count"]
    assert n > 0
    assert legal["kinds"].shape == (n,)
    assert legal["kind_mask"].shape == (88,)
    assert legal["features"].shape == (n, 136)
    assert legal["entity_types"].shape == (n,)
    assert legal["entity_ids"].shape == (n,)
    assert legal["targets"].shape == (n, 2)
    assert legal["end_turn_idx"] >= 0
    assert np.all((legal["entity_types"] >= 0) & (legal["entity_types"] <= 2))
    assert np.isfinite(legal["features"]).all()

    # Fast mode without action features
    legal_fast = env.legal_actions(include_features=False)
    assert legal_fast["count"] == n
    assert legal_fast["features"] is None
    assert np.array_equal(legal_fast["kinds"], legal["kinds"])


@pytest.mark.parametrize("turn_structure", ["sequential", "simultaneous"])
def test_strict_determinism_and_reset(turn_structure):
    cfg = EnvConfig(
        players=2,
        city_states=1,
        speed="online",
        turn_structure=turn_structure,
        opponent_ai="wheels",
        max_turns=15,
    )

    def rollout(env, policy_seed):
        policy = SimplePriorityPolicy(seed=policy_seed)
        obs = env.observe()
        trace = [(obs["turn"], env.state_fingerprint(), float(obs["planes"].sum()))]
        for _ in range(80):
            if obs["done"]:
                break
            legal = env.legal_actions(include_features=True)
            act = policy.act(obs, legal)
            obs, reward, terminated, truncated, info = env.step(act)
            trace.append((info["turn"], env.state_fingerprint(), float(reward)))
            if terminated or truncated:
                break
        return trace

    e1 = cfg.make_env(seed=777)
    e2 = cfg.make_env(seed=777)
    t1 = rollout(e1, 99)
    t2 = rollout(e2, 99)
    assert t1 == t2

    # Resetting e1 back to seed 777 reproduces the exact same rollout.
    e1.reset(seed=777)
    t3 = rollout(e1, 99)
    assert t3 == t1


@pytest.mark.parametrize("turn_structure", ["sequential", "simultaneous"])
def test_vec_env_matches_single_envs(turn_structure):
    seeds = [101, 102, 103, 104]
    cfg = EnvConfig(
        players=2,
        city_states=1,
        speed="online",
        turn_structure=turn_structure,
        opponent_ai="wheels",
        max_turns=10,
    )
    singles = [cfg.make_env(seed=s) for s in seeds]
    vec = cfg.make_vec_env(num_envs=len(seeds), seeds=seeds)

    assert vec.fingerprints() == [e.state_fingerprint() for e in singles]

    policies_s = [RandomLegalPolicy(seed=10 + i) for i in range(len(seeds))]
    policies_v = [RandomLegalPolicy(seed=10 + i) for i in range(len(seeds))]

    for _ in range(20):
        vec_obs = vec.observe_all()
        vec_legals = vec.legal_actions_all(include_features=False)
        actions_v = []
        for i, (e, ps, pv) in enumerate(zip(singles, policies_s, policies_v)):
            o_s = e.observe()
            l_s = e.legal_actions(include_features=False)
            assert np.array_equal(o_s["planes"], vec_obs[i]["planes"])
            assert np.array_equal(o_s["global"], vec_obs[i]["global"])
            assert np.array_equal(l_s["kinds"], vec_legals[i]["kinds"])
            if o_s["done"]:
                actions_v.append(0)
                continue
            a_s = ps.act(o_s, l_s)
            a_v = pv.act(vec_obs[i], vec_legals[i])
            assert a_s == a_v
            e.step(a_s)
            actions_v.append(a_v)

        # Only step vec if none are done yet (10-turn game won't finish in 20 steps with EndTurn prob 0.15)
        if all(not o["done"] for o in vec_obs):
            vec.step_all(actions_v)
            assert vec.fingerprints() == [e.state_fingerprint() for e in singles]


def test_rl_seat_1_and_episode_termination():
    env = CivvisEnv(
        seed=55,
        players=2,
        city_states=0,
        speed="online",
        turn_structure="simultaneous",
        difficulty="king",
        opponent_ai="wheels",
        rl_seat=1,
        max_turns=12,
    )
    pol = EndTurnOnlyPolicy()
    done = False
    last_info = None
    for _ in range(30):
        obs = env.observe()
        if obs["done"]:
            done = True
            break
        legal = env.legal_actions(include_features=False)
        obs, reward, terminated, truncated, last_info = env.step(pol.act(obs, legal))
        if terminated or truncated:
            done = True
            break
    assert done is True
    assert last_info is not None
    assert last_info["turn"] <= 12
    assert last_info["sim_aborted"] is False


def test_run_builtin_matches_deterministic():
    r1 = run_builtin_matches(
        seeds=[11, 12],
        rl_seat_ai="wheels",
        opponent_ai="wheels",
        num_workers=2,
        players=2,
        city_states=0,
        speed="online",
        turn_structure="simultaneous",
        max_turns=30,
    )
    r2 = run_builtin_matches(
        seeds=[11, 12],
        rl_seat_ai="wheels",
        opponent_ai="wheels",
        num_workers=1,
        players=2,
        city_states=0,
        speed="online",
        turn_structure="simultaneous",
        max_turns=30,
    )
    assert len(r1) == 2
    for a, b in zip(r1, r2):
        assert a["seed"] == b["seed"]
        assert a["turns"] == b["turns"]
        assert a["winner"] == b["winner"]
        assert a["rl_score"] == b["rl_score"]
        assert a["sim_applied"] == b["sim_applied"]

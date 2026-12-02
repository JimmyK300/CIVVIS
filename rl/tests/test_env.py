"""Determinism, contract, fog-of-war, tactics arena, BC exporter, and mod tests for `civvis_rl`."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from civvis_rl import (
    ACTION_FEATURE_WIDTH,
    ACTION_KINDS,
    CITY_FEATURE_DIM,
    ENTITY_TYPES,
    GLOBAL_DIM,
    PLANES,
    PLANE_TO_INDEX,
    UNIT_FEATURE_DIM,
    CivvisEnv,
    CivvisVecEnv,
    EnvConfig,
    record_expert_episodes,
    run_builtin_matches,
)
from civvis_rl.baselines import EndTurnOnlyPolicy, RandomLegalPolicy, SimplePriorityPolicy


def test_metadata_constants():
    assert len(PLANES) == 33
    assert GLOBAL_DIM == 52
    assert len(ACTION_KINDS) == 88
    assert ACTION_FEATURE_WIDTH == 136
    assert UNIT_FEATURE_DIM == 14
    assert CITY_FEATURE_DIM == 15
    assert list(ENTITY_TYPES) == ["civilization", "city", "unit"]
    for extra in (
        "tile_food",
        "tile_prod",
        "tile_gold",
        "tile_science",
        "tile_culture",
        "fresh_water",
        "coastal",
        "passable",
    ):
        assert extra in PLANE_TO_INDEX


@pytest.mark.parametrize("turn_structure", ["sequential", "simultaneous"])
def test_observe_and_legal_actions_shapes_and_fog_honesty(turn_structure):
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
    assert obs["planes"].shape == (33, h, w)
    assert obs["planes"].dtype == np.float32
    assert obs["global"].shape == (52,)
    assert obs["global"].dtype == np.float32
    assert obs["unit_features"].ndim == 2 and obs["unit_features"].shape[1] == UNIT_FEATURE_DIM
    assert obs["city_features"].ndim == 2 and obs["city_features"].shape[1] == CITY_FEATURE_DIM
    assert len(obs["unit_ids"]) == obs["unit_features"].shape[0]
    assert len(obs["city_ids"]) == obs["city_features"].shape[0]
    assert obs["turn"] == 1
    assert obs["alive"] is True
    assert obs["done"] is False
    assert isinstance(obs["wraps_east_west"], bool)
    assert np.isfinite(obs["planes"]).all()
    assert np.isfinite(obs["global"]).all()

    # Fog-of-war honesty: on turn 1, most tiles are unexplored, and EVERY extra plane
    # (25..32) must be strictly 0.0 on unexplored tiles (no hidden-map leakage!).
    explored = obs["planes"][PLANE_TO_INDEX["explored"]] > 0.5
    explored_frac = float(explored.mean())
    assert 0.0 < explored_frac < 0.25
    unexplored = ~explored
    for p_idx in range(25, 33):
        assert float(np.abs(obs["planes"][p_idx][unexplored]).max()) == 0.0, (
            f"Fog leak detected in plane {PLANES[p_idx]}"
        )
    # Explored tiles must actually carry non-zero yield/passability signal.
    assert float(obs["planes"][PLANE_TO_INDEX["passable"]][explored].max()) > 0.5
    assert float(obs["planes"][PLANE_TO_INDEX["tile_food"]][explored].max()) > 0.0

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


def test_save_json_string_valid():
    env = CivvisEnv(seed=9, players=2, city_states=1, max_turns=10)
    raw = env.save_json_string()
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    assert parsed.get("format") == "civvis.save" or "game" in parsed


def test_phase2_tactics_battlefield_arena():
    cfg = EnvConfig.tactics_arena(
        map_script="battlefield",
        width=20,
        height=20,
        max_turns=15,
        opponent_ai="wheels",
        tactics_cities=0,
        tactics_era="classical",
    )
    env = cfg.make_env(seed=321)
    obs = env.observe()
    assert obs["width"] == 20 and obs["height"] == 20
    assert obs["planes"].shape == (33, 20, 20)
    assert obs["wraps_east_west"] is False
    # Tactical battlefield starts with an army of combat units
    assert len(obs["unit_ids"]) >= 2

    pol = RandomLegalPolicy(seed=3)
    for _ in range(40):
        if obs["done"]:
            break
        leg = env.legal_actions(include_features=True)
        obs, _r, term, trunc, _info = env.step(pol.act(obs, leg))
        if term or trunc:
            break


def test_record_expert_episodes_jack():
    eps = record_expert_episodes(
        seeds=[301, 302],
        ai_spec="jack",
        opponent_ai="wheels",
        num_workers=2,
        max_samples_per_ep=512,
        players=2,
        city_states=1,
        turn_structure="simultaneous",
        max_turns=10,
    )
    assert len(eps) == 2
    for ep in eps:
        assert ep["matched_actions"] > 0
        total = ep["matched_actions"] + ep["unmatched_actions"]
        assert ep["matched_actions"] / total >= 0.80
        assert len(ep["samples"]) == ep["matched_actions"]
        for s in ep["samples"][:10]:
            assert 0 <= s["action_idx"] < s["legal"]["count"]
            assert s["obs"]["planes"].shape[0] == 33
            assert s["obs"]["global"].shape == (52,)


def test_activate_mods_bbg_in_subprocess():
    bbg_dir = Path(__file__).resolve().parents[2] / "mods" / "bbg"
    assert bbg_dir.is_dir(), f"Missing BBG mod directory at {bbg_dir}"
    code = (
        "import civvis_rl; "
        f"mods = civvis_rl.activate_mods([{str(bbg_dir)!r}]); "
        "assert len(mods) == 1 and len(civvis_rl.active_mods()) == 1; "
        "env = civvis_rl.CivvisEnv(seed=7, players=2, city_states=1, max_turns=5, opponent_ai='wheels'); "
        "obs = env.observe(); "
        "assert obs['planes'].shape[0] == 33; "
        "leg = env.legal_actions(include_features=False); "
        "obs, r, term, trunc, info = env.step(leg['end_turn_idx']); "
        "print('OK', mods)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "OK" in res.stdout


def test_v3_victory_toggles_and_no_barbarians():
    cfg = EnvConfig(
        players=2,
        width=44,
        height=26,
        city_states=2,
        barbarians=False,
        speed="online",
        turn_structure="simultaneous",
        difficulty="prince",
        opponent_ai="stock",
        rl_seat=0,
        max_turns=8,
        victory_science=True,
        victory_culture=True,
        victory_religious=False,
        victory_diplomatic=False,
        victory_domination=False,
        victory_score=True,
    )
    env = cfg.make_env(seed=77)
    obs = env.observe()
    assert obs["planes"].shape == (33, 26, 44)
    raw = json.loads(env.save_json_string())
    vc = raw.get("victory_conditions") or raw.get("game", {}).get("victory_conditions")
    assert vc is not None
    assert vc["science"] is True
    assert vc["culture"] is True
    assert vc["score"] is True
    assert vc["religious"] is False
    assert vc["diplomatic"] is False
    assert vc["domination"] is False

    matches = run_builtin_matches(
        seeds=[77, 78],
        rl_seat_ai="backbone",
        opponent_ai="stock",
        num_workers=2,
        players=2,
        width=44,
        height=26,
        city_states=2,
        barbarians=False,
        turn_structure="simultaneous",
        max_turns=10,
        victory_science=True,
        victory_culture=True,
        victory_religious=False,
        victory_diplomatic=False,
        victory_domination=False,
        victory_score=True,
    )
    assert len(matches) == 2
    assert all(m["turns"] >= 10 for m in matches)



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

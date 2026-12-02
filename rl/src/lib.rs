//! PyO3 native extension module (`civvis_rl._native`) exposing deterministic
//! `CivvisEnv`, parallel `CivvisVecEnv`, and `run_builtin_matches` to Python.

mod env;
mod vec_env;

use std::path::PathBuf;

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::env::{
    action_feature_width, action_kinds, plane_names, EnvConfig, ExpertEpisode, ExpertSample,
    LegalActionsData, ObservationData, StepInfo, StepOutcome, CHOICE_BUCKETS, CHOICE_EXTRA_DIM,
    CITY_FEATURE_DIM, ENTITY_TYPE_NAMES, GLOBAL_DIM, UNIT_FEATURE_DIM,
};
use crate::vec_env::{
    record_expert_episodes_parallel, run_builtin_matches as run_builtin_matches_core,
    BuiltinMatchResult, CivvisVecEnvCore, ExpertRecorderPoolCore,
};

fn obs_to_pydict<'py>(py: Python<'py>, obs: ObservationData) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let planes_1d = PyArray1::from_vec(py, obs.planes);
    let planes = planes_1d
        .reshape([obs.num_planes, obs.height, obs.width])
        .map_err(|e| PyRuntimeError::new_err(format!("planes reshape failed: {e}")))?;
    let global = PyArray1::from_vec(py, obs.global);
    let unit_count = obs.unit_ids.len();
    let unit_ids = PyArray1::from_vec(py, obs.unit_ids);
    let unit_features = PyArray1::from_vec(py, obs.unit_features)
        .reshape([unit_count, UNIT_FEATURE_DIM])
        .map_err(|e| PyRuntimeError::new_err(format!("unit_features reshape failed: {e}")))?;
    let city_count = obs.city_ids.len();
    let city_ids = PyArray1::from_vec(py, obs.city_ids);
    let city_features = PyArray1::from_vec(py, obs.city_features)
        .reshape([city_count, CITY_FEATURE_DIM])
        .map_err(|e| PyRuntimeError::new_err(format!("city_features reshape failed: {e}")))?;

    d.set_item("planes", planes)?;
    d.set_item("global", global)?;
    d.set_item("unit_ids", unit_ids)?;
    d.set_item("unit_features", unit_features)?;
    d.set_item("city_ids", city_ids)?;
    d.set_item("city_features", city_features)?;
    d.set_item("width", obs.width)?;
    d.set_item("height", obs.height)?;
    d.set_item("turn", obs.turn)?;
    d.set_item("seat", obs.seat)?;
    d.set_item("score", obs.score)?;
    d.set_item("alive", obs.alive)?;
    d.set_item("done", obs.done)?;
    d.set_item("wraps_east_west", obs.wraps_east_west)?;
    Ok(d)
}

fn legal_to_pydict<'py>(py: Python<'py>, legal: LegalActionsData) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n = legal.count;
    let kinds = PyArray1::from_vec(py, legal.kinds);
    let kind_mask = PyArray1::from_vec(py, legal.kind_mask);
    let entity_types = PyArray1::from_vec(py, legal.entity_types);
    let entity_ids = PyArray1::from_vec(py, legal.entity_ids);
    let targets = PyArray1::from_vec(py, legal.targets)
        .reshape([n, 2])
        .map_err(|e| PyRuntimeError::new_err(format!("targets reshape failed: {e}")))?;
    let choice_ids = PyArray1::from_vec(py, legal.choice_ids)
        .reshape([n, 2])
        .map_err(|e| PyRuntimeError::new_err(format!("choice_ids reshape failed: {e}")))?;
    let choice_extras = PyArray1::from_vec(py, legal.choice_extras)
        .reshape([n, CHOICE_EXTRA_DIM])
        .map_err(|e| PyRuntimeError::new_err(format!("choice_extras reshape failed: {e}")))?;

    d.set_item("count", n)?;
    d.set_item("kinds", kinds)?;
    d.set_item("kind_mask", kind_mask)?;
    d.set_item("entity_types", entity_types)?;
    d.set_item("entity_ids", entity_ids)?;
    d.set_item("targets", targets)?;
    d.set_item("choice_ids", choice_ids)?;
    d.set_item("choice_extras", choice_extras)?;
    if let Some(toks) = legal.choice_tokens {
        d.set_item("choice_tokens", toks)?;
    } else {
        d.set_item("choice_tokens", py.None())?;
    }
    d.set_item("end_turn_idx", legal.end_turn_idx)?;

    if legal.has_features {
        let feat_w = action_feature_width();
        let features = PyArray1::from_vec(py, legal.features)
            .reshape([n, feat_w])
            .map_err(|e| PyRuntimeError::new_err(format!("features reshape failed: {e}")))?;
        d.set_item("features", features)?;
    } else {
        d.set_item("features", py.None())?;
    }
    Ok(d)
}

fn info_to_pydict<'py>(py: Python<'py>, info: StepInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("turn", info.turn)?;
    d.set_item("done", info.done)?;
    d.set_item("terminated", info.terminated)?;
    d.set_item("truncated", info.truncated)?;
    d.set_item("winner", info.winner)?;
    d.set_item("victory_type", info.victory_type)?;
    d.set_item("rl_won", info.rl_won)?;
    d.set_item("rl_alive", info.rl_alive)?;
    d.set_item("score", info.score)?;
    d.set_item("score_delta", info.score_delta)?;
    d.set_item("lead_rival_score", info.lead_rival_score)?;
    d.set_item("score_parts", info.score_parts.to_vec())?;
    d.set_item("science_t50", info.science_t50)?;
    d.set_item("culture_t50", info.culture_t50)?;
    d.set_item("sim_yield_t50", info.sim_yield_t50)?;
    d.set_item("cities_t50", info.cities_t50)?;
    d.set_item("science_t100", info.science_t100)?;
    d.set_item("culture_t100", info.culture_t100)?;
    d.set_item("sim_yield_t100", info.sim_yield_t100)?;
    d.set_item("cities_t100", info.cities_t100)?;
    d.set_item("settlers_built", info.settlers_built)?;
    d.set_item("settlers_built_t50", info.settlers_built_t50)?;
    d.set_item("actions_this_turn", info.actions_this_turn)?;
    d.set_item("total_actions", info.total_actions)?;
    d.set_item("rejected_actions", info.rejected_actions)?;
    d.set_item("last_rejected_error", info.last_rejected_error)?;
    d.set_item("sim_planned", info.sim_planned)?;
    d.set_item("sim_applied", info.sim_applied)?;
    d.set_item("sim_dropped", info.sim_dropped)?;
    d.set_item("sim_forced", info.sim_forced)?;
    d.set_item("sim_unit_conflicts", info.sim_unit_conflicts)?;
    d.set_item("sim_aborted", info.sim_aborted)?;
    Ok(d)
}

fn step_to_pytuple<'py>(
    py: Python<'py>,
    outcome: StepOutcome,
) -> PyResult<(Bound<'py, PyDict>, f32, bool, bool, Bound<'py, PyDict>)> {
    let obs = obs_to_pydict(py, outcome.obs)?;
    let info = info_to_pydict(py, outcome.info)?;
    Ok((obs, outcome.reward, outcome.terminated, outcome.truncated, info))
}

fn match_to_pydict<'py>(py: Python<'py>, r: BuiltinMatchResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("seed", r.seed)?;
    d.set_item("turns", r.turns)?;
    d.set_item("winner", r.winner)?;
    d.set_item("victory_type", r.victory_type)?;
    d.set_item("rl_seat", r.rl_seat)?;
    d.set_item("rl_won", r.rl_won)?;
    d.set_item("is_draw", r.is_draw)?;
    d.set_item("rl_score", r.rl_score)?;
    d.set_item("lead_rival_score", r.lead_rival_score)?;
    d.set_item("score_parts", r.score_parts.to_vec())?;
    d.set_item("science_t50", r.science_t50)?;
    d.set_item("culture_t50", r.culture_t50)?;
    d.set_item("sim_yield_t50", r.sim_yield_t50)?;
    d.set_item("cities_t50", r.cities_t50)?;
    d.set_item("science_t100", r.science_t100)?;
    d.set_item("culture_t100", r.culture_t100)?;
    d.set_item("sim_yield_t100", r.sim_yield_t100)?;
    d.set_item("cities_t100", r.cities_t100)?;
    d.set_item("sim_planned", r.sim_planned)?;
    d.set_item("sim_applied", r.sim_applied)?;
    d.set_item("sim_dropped", r.sim_dropped)?;
    d.set_item("sim_forced", r.sim_forced)?;
    d.set_item("sim_aborted", r.sim_aborted)?;
    d.set_item("elapsed_ms", r.elapsed_ms)?;
    Ok(d)
}

fn expert_sample_to_pydict<'py>(
    py: Python<'py>,
    s: ExpertSample,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("obs", obs_to_pydict(py, s.obs)?)?;
    d.set_item("legal", legal_to_pydict(py, s.legal)?)?;
    d.set_item("action_idx", s.action_idx)?;
    d.set_item("turn", s.turn)?;
    Ok(d)
}

fn expert_episode_to_pydict<'py>(
    py: Python<'py>,
    ep: ExpertEpisode,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("seed", ep.seed)?;
    d.set_item("rl_seat", ep.rl_seat)?;
    d.set_item("ai_spec", ep.ai_spec)?;
    d.set_item("turns", ep.turns)?;
    d.set_item("rl_won", ep.rl_won)?;
    d.set_item("rl_score", ep.rl_score)?;
    d.set_item("rival_score", ep.rival_score)?;
    d.set_item("matched_actions", ep.matched_actions)?;
    d.set_item("unmatched_actions", ep.unmatched_actions)?;
    d.set_item("abandoned", ep.abandoned)?;
    d.set_item("abandon_reason", ep.abandon_reason)?;
    let samples = PyList::empty(py);
    for s in ep.samples {
        samples.append(expert_sample_to_pydict(py, s)?)?;
    }
    d.set_item("samples", samples)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn parse_env_config(
    players: usize,
    width: Option<i32>,
    height: Option<i32>,
    city_states: Option<usize>,
    barbarians: bool,
    map_script: String,
    map_topology: String,
    speed: String,
    turn_structure: String,
    difficulty: String,
    opponent_ai: String,
    rl_seat: usize,
    max_turns: Option<u32>,
    civs: Option<Vec<String>>,
    randomize_civs: bool,
    max_actions_per_turn: usize,
    include_action_features: bool,
    start_era: usize,
    tactics_cities: Option<u8>,
    tactics_production: Option<u32>,
    tactics_gold: Option<u32>,
    tactics_turns_per_tech: Option<u32>,
    tactics_fog: Option<bool>,
    tactics_flag: Option<bool>,
    tactics_heal: Option<bool>,
    tactics_era: Option<String>,
    tactics_unique_units: Option<bool>,
    victory_science: bool,
    victory_culture: bool,
    victory_religious: bool,
    victory_diplomatic: bool,
    victory_domination: bool,
    victory_score: bool,
) -> EnvConfig {
    EnvConfig {
        players,
        width,
        height,
        city_states,
        barbarians,
        map_script,
        map_topology,
        speed,
        turn_structure,
        difficulty,
        opponent_ai,
        rl_seat,
        max_turns,
        civs: civs.unwrap_or_default(),
        randomize_civs,
        max_actions_per_turn,
        include_action_features,
        victory_science,
        victory_culture,
        victory_religious,
        victory_diplomatic,
        victory_domination,
        victory_score,
        start_era,
        tactics_cities,
        tactics_production,
        tactics_gold,
        tactics_turns_per_tech,
        tactics_fog,
        tactics_flag,
        tactics_heal,
        tactics_era,
        tactics_unique_units,
    }
}

// Keep unused imports clean (PyArray2/PyArray3 are return types of reshape).
#[allow(dead_code)]
fn _assert_array_types<'py>(
    _a: &Bound<'py, PyArray2<f32>>,
    _b: &Bound<'py, PyArray3<f32>>,
) {
}

/// Single deterministic CIVVIS RL environment backed by a 32 MiB-stack worker
/// so deep late-game AI/routing calls are safe from Python's main thread too.
#[pyclass(name = "CivvisEnv")]
pub struct PyCivvisEnv {
    vec: CivvisVecEnvCore,
    // Keep a direct single-env reference? Using a 1-worker CivvisVecEnvCore
    // guarantees 32 MiB stack safety on Windows even on Python's main thread!
    // We also keep cfg for quick describe/json helpers if needed, or route via env.
    direct_cfg: EnvConfig,
    last_seed: u64,
}

#[pymethods]
impl PyCivvisEnv {
    #[new]
    #[pyo3(signature = (
        seed=0,
        players=2,
        width=None,
        height=None,
        city_states=None,
        barbarians=true,
        map_script="pangaea".to_string(),
        map_topology="flat".to_string(),
        speed="online".to_string(),
        turn_structure="sequential".to_string(),
        difficulty="prince".to_string(),
        opponent_ai="stock".to_string(),
        rl_seat=0,
        max_turns=None,
        civs=None,
        randomize_civs=false,
        max_actions_per_turn=256,
        include_action_features=true,
        start_era=0,
        tactics_cities=None,
        tactics_production=None,
        tactics_gold=None,
        tactics_turns_per_tech=None,
        tactics_fog=None,
        tactics_flag=None,
        tactics_heal=None,
        tactics_era=None,
        tactics_unique_units=None,
        victory_science=true,
        victory_culture=true,
        victory_religious=true,
        victory_diplomatic=true,
        victory_domination=true,
        victory_score=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        seed: u64,
        players: usize,
        width: Option<i32>,
        height: Option<i32>,
        city_states: Option<usize>,
        barbarians: bool,
        map_script: String,
        map_topology: String,
        speed: String,
        turn_structure: String,
        difficulty: String,
        opponent_ai: String,
        rl_seat: usize,
        max_turns: Option<u32>,
        civs: Option<Vec<String>>,
        randomize_civs: bool,
        max_actions_per_turn: usize,
        include_action_features: bool,
        start_era: usize,
        tactics_cities: Option<u8>,
        tactics_production: Option<u32>,
        tactics_gold: Option<u32>,
        tactics_turns_per_tech: Option<u32>,
        tactics_fog: Option<bool>,
        tactics_flag: Option<bool>,
        tactics_heal: Option<bool>,
        tactics_era: Option<String>,
        tactics_unique_units: Option<bool>,
        victory_science: bool,
        victory_culture: bool,
        victory_religious: bool,
        victory_diplomatic: bool,
        victory_domination: bool,
        victory_score: bool,
    ) -> PyResult<Self> {
        let cfg = parse_env_config(
            players,
            width,
            height,
            city_states,
            barbarians,
            map_script,
            map_topology,
            speed,
            turn_structure,
            difficulty,
            opponent_ai,
            rl_seat,
            max_turns,
            civs,
            randomize_civs,
            max_actions_per_turn,
            include_action_features,
            start_era,
            tactics_cities,
            tactics_production,
            tactics_gold,
            tactics_turns_per_tech,
            tactics_fog,
            tactics_flag,
            tactics_heal,
            tactics_era,
            tactics_unique_units,
            victory_science,
            victory_culture,
            victory_religious,
            victory_diplomatic,
            victory_domination,
            victory_score,
        );
        let cfg_clone = cfg.clone();
        let vec = py
            .allow_threads(move || CivvisVecEnvCore::new(vec![cfg_clone], vec![seed]))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            vec,
            direct_cfg: cfg,
            last_seed: seed,
        })
    }

    #[pyo3(signature = (seed=None))]
    fn reset<'py>(&mut self, py: Python<'py>, seed: Option<u64>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(s) = seed {
            self.last_seed = s;
        }
        let mut out = py
            .allow_threads(|| self.vec.reset_all(vec![seed]))
            .map_err(PyRuntimeError::new_err)?;
        obs_to_pydict(py, out.pop().unwrap())
    }

    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut out = py
            .allow_threads(|| self.vec.observe_all())
            .map_err(PyRuntimeError::new_err)?;
        obs_to_pydict(py, out.pop().unwrap())
    }

    #[pyo3(signature = (include_features=None, include_tokens=true))]
    fn legal_actions<'py>(
        &self,
        py: Python<'py>,
        include_features: Option<bool>,
        include_tokens: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut out = py
            .allow_threads(|| self.vec.legal_actions_all(include_features, include_tokens))
            .map_err(PyRuntimeError::new_err)?;
        legal_to_pydict(py, out.pop().unwrap())
    }

    fn step<'py>(
        &self,
        py: Python<'py>,
        action_idx: usize,
    ) -> PyResult<(Bound<'py, PyDict>, f32, bool, bool, Bound<'py, PyDict>)> {
        let mut out = py
            .allow_threads(|| self.vec.step_all(vec![action_idx]))
            .map_err(PyRuntimeError::new_err)?;
        step_to_pytuple(py, out.pop().unwrap())
    }

    #[pyo3(signature = (ai_spec="stock"))]
    fn step_builtin_turn<'py>(
        &self,
        py: Python<'py>,
        ai_spec: &str,
    ) -> PyResult<(Bound<'py, PyDict>, f32, bool, bool, Bound<'py, PyDict>)> {
        let spec = ai_spec.to_string();
        let mut out = py
            .allow_threads(move || self.vec.step_builtin_turn_all(&spec))
            .map_err(PyRuntimeError::new_err)?;
        step_to_pytuple(py, out.pop().unwrap())
    }

    fn state_fingerprint(&self, py: Python<'_>) -> PyResult<u64> {
        let out = py
            .allow_threads(|| self.vec.fingerprints())
            .map_err(PyRuntimeError::new_err)?;
        Ok(out[0])
    }

    /// Save the authoritative game state to a CIVVIS `.save.json` file.
    fn save_json(&self, py: Python<'_>, path: String) -> PyResult<()> {
        py.allow_threads(move || self.vec.save_json_env(0, path))
            .map_err(PyRuntimeError::new_err)
    }

    /// Return the authoritative game state as a `civvis.save` JSON string.
    fn save_json_string(&self, py: Python<'_>) -> PyResult<String> {
        py.allow_threads(|| self.vec.save_json_string_env(0))
            .map_err(PyRuntimeError::new_err)
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.last_seed
    }

    #[getter]
    fn turn_structure(&self) -> String {
        self.direct_cfg.turn_structure.clone()
    }
}

/// Parallel vectorized CIVVIS RL environment running `num_envs` independent
/// games concurrently across dedicated 32 MiB-stack worker threads with the
/// Python GIL released.
#[pyclass(name = "CivvisVecEnv")]
pub struct PyCivvisVecEnv {
    vec: CivvisVecEnvCore,
}

#[pymethods]
impl PyCivvisVecEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        seeds=None,
        players=2,
        width=None,
        height=None,
        city_states=None,
        barbarians=true,
        map_script="pangaea".to_string(),
        map_topology="flat".to_string(),
        speed="online".to_string(),
        turn_structure="sequential".to_string(),
        difficulty="prince".to_string(),
        opponent_ai="stock".to_string(),
        rl_seat=0,
        max_turns=None,
        civs=None,
        randomize_civs=false,
        max_actions_per_turn=256,
        include_action_features=true,
        start_era=0,
        tactics_cities=None,
        tactics_production=None,
        tactics_gold=None,
        tactics_turns_per_tech=None,
        tactics_fog=None,
        tactics_flag=None,
        tactics_heal=None,
        tactics_era=None,
        tactics_unique_units=None,
        victory_science=true,
        victory_culture=true,
        victory_religious=true,
        victory_diplomatic=true,
        victory_domination=true,
        victory_score=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        num_envs: usize,
        seeds: Option<Vec<u64>>,
        players: usize,
        width: Option<i32>,
        height: Option<i32>,
        city_states: Option<usize>,
        barbarians: bool,
        map_script: String,
        map_topology: String,
        speed: String,
        turn_structure: String,
        difficulty: String,
        opponent_ai: String,
        rl_seat: usize,
        max_turns: Option<u32>,
        civs: Option<Vec<String>>,
        randomize_civs: bool,
        max_actions_per_turn: usize,
        include_action_features: bool,
        start_era: usize,
        tactics_cities: Option<u8>,
        tactics_production: Option<u32>,
        tactics_gold: Option<u32>,
        tactics_turns_per_tech: Option<u32>,
        tactics_fog: Option<bool>,
        tactics_flag: Option<bool>,
        tactics_heal: Option<bool>,
        tactics_era: Option<String>,
        tactics_unique_units: Option<bool>,
        victory_science: bool,
        victory_culture: bool,
        victory_religious: bool,
        victory_diplomatic: bool,
        victory_domination: bool,
        victory_score: bool,
    ) -> PyResult<Self> {
        let cfg = parse_env_config(
            players,
            width,
            height,
            city_states,
            barbarians,
            map_script,
            map_topology,
            speed,
            turn_structure,
            difficulty,
            opponent_ai,
            rl_seat,
            max_turns,
            civs,
            randomize_civs,
            max_actions_per_turn,
            include_action_features,
            start_era,
            tactics_cities,
            tactics_production,
            tactics_gold,
            tactics_turns_per_tech,
            tactics_fog,
            tactics_flag,
            tactics_heal,
            tactics_era,
            tactics_unique_units,
            victory_science,
            victory_culture,
            victory_religious,
            victory_diplomatic,
            victory_domination,
            victory_score,
        );
        let init_seeds = match seeds {
            Some(s) => s,
            None => (0..num_envs as u64).map(|i| 1000 + i).collect(),
        };
        let configs = vec![cfg; num_envs];
        let vec = py
            .allow_threads(move || CivvisVecEnvCore::new(configs, init_seeds))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { vec })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.vec.num_envs
    }

    #[pyo3(signature = (seeds=None))]
    fn reset_all<'py>(
        &self,
        py: Python<'py>,
        seeds: Option<Vec<u64>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let opt_seeds: Vec<Option<u64>> = match seeds {
            Some(s) => s.into_iter().map(Some).collect(),
            None => vec![None; self.vec.num_envs],
        };
        let outs = py
            .allow_threads(|| self.vec.reset_all(opt_seeds))
            .map_err(PyRuntimeError::new_err)?;
        let list = PyList::empty(py);
        for obs in outs {
            list.append(obs_to_pydict(py, obs)?)?;
        }
        Ok(list)
    }

    fn observe_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let outs = py
            .allow_threads(|| self.vec.observe_all())
            .map_err(PyRuntimeError::new_err)?;
        let list = PyList::empty(py);
        for obs in outs {
            list.append(obs_to_pydict(py, obs)?)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (include_features=None, include_tokens=false))]
    fn legal_actions_all<'py>(
        &self,
        py: Python<'py>,
        include_features: Option<bool>,
        include_tokens: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let outs = py
            .allow_threads(|| self.vec.legal_actions_all(include_features, include_tokens))
            .map_err(PyRuntimeError::new_err)?;
        let list = PyList::empty(py);
        for legal in outs {
            list.append(legal_to_pydict(py, legal)?)?;
        }
        Ok(list)
    }

    fn step_all<'py>(
        &self,
        py: Python<'py>,
        action_indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let outs = py
            .allow_threads(|| self.vec.step_all(action_indices))
            .map_err(PyRuntimeError::new_err)?;
        let list = PyList::empty(py);
        for outcome in outs {
            list.append(step_to_pytuple(py, outcome)?)?;
        }
        Ok(list)
    }

    fn step_or_reset_all<'py>(
        &self,
        py: Python<'py>,
        action_indices: Vec<usize>,
        next_seeds: Vec<u64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let outs = py
            .allow_threads(|| self.vec.step_or_reset_all(action_indices, next_seeds))
            .map_err(PyRuntimeError::new_err)?;
        let list = PyList::empty(py);
        for (outcome, was_reset) in outs {
            let (obs, rew, term, trunc, info) = step_to_pytuple(py, outcome)?;
            info.set_item("auto_reset", was_reset)?;
            list.append((obs, rew, term, trunc, info))?;
        }
        Ok(list)
    }

    #[pyo3(signature = (ai_spec="stock"))]
    fn step_builtin_turn_all<'py>(
        &self,
        py: Python<'py>,
        ai_spec: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let spec = ai_spec.to_string();
        let outs = py
            .allow_threads(move || self.vec.step_builtin_turn_all(&spec))
            .map_err(PyRuntimeError::new_err)?;
        let list = PyList::empty(py);
        for outcome in outs {
            list.append(step_to_pytuple(py, outcome)?)?;
        }
        Ok(list)
    }

    fn fingerprints(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        py.allow_threads(|| self.vec.fingerprints())
            .map_err(PyRuntimeError::new_err)
    }
}

/// Install one or more CIVVIS mod directories (e.g. `["../mods/bbg"]`) into
/// the process-global active ruleset. Must be called once before creating any
/// `CivvisEnv` or `CivvisVecEnv` instance.
#[pyfunction]
fn activate_mods(paths: Vec<String>) -> PyResult<Vec<String>> {
    let pb: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let loaded = civvis::mods::activate(&pb).map_err(PyRuntimeError::new_err)?;
    Ok(loaded.into_iter().map(|info| info.name).collect())
}

/// Return the names of mods currently installed in this process.
#[pyfunction]
fn active_mods() -> Vec<String> {
    civvis::mods::active_names()
}

/// Run a batch of full games in pure Rust across `num_workers` threads (with
/// the Python GIL released) using CIVVIS's built-in AIs on all seats.
#[pyfunction]
#[pyo3(signature = (
    seeds,
    rl_seat_ai="stock".to_string(),
    opponent_ai="stock".to_string(),
    num_workers=1,
    players=2,
    width=None,
    height=None,
    city_states=None,
    barbarians=true,
    map_script="pangaea".to_string(),
    map_topology="flat".to_string(),
    speed="online".to_string(),
    turn_structure="sequential".to_string(),
    difficulty="prince".to_string(),
    rl_seat=0,
    max_turns=None,
    civs=None,
    randomize_civs=false,
    start_era=0,
    tactics_cities=None,
    tactics_production=None,
    tactics_gold=None,
    tactics_turns_per_tech=None,
    tactics_fog=None,
    tactics_flag=None,
    tactics_heal=None,
    tactics_era=None,
    tactics_unique_units=None,
    victory_science=true,
    victory_culture=true,
    victory_religious=true,
    victory_diplomatic=true,
    victory_domination=true,
    victory_score=true,
))]
#[allow(clippy::too_many_arguments)]
fn run_builtin_matches<'py>(
    py: Python<'py>,
    seeds: Vec<u64>,
    rl_seat_ai: String,
    opponent_ai: String,
    num_workers: usize,
    players: usize,
    width: Option<i32>,
    height: Option<i32>,
    city_states: Option<usize>,
    barbarians: bool,
    map_script: String,
    map_topology: String,
    speed: String,
    turn_structure: String,
    difficulty: String,
    rl_seat: usize,
    max_turns: Option<u32>,
    civs: Option<Vec<String>>,
    randomize_civs: bool,
    start_era: usize,
    tactics_cities: Option<u8>,
    tactics_production: Option<u32>,
    tactics_gold: Option<u32>,
    tactics_turns_per_tech: Option<u32>,
    tactics_fog: Option<bool>,
    tactics_flag: Option<bool>,
    tactics_heal: Option<bool>,
    tactics_era: Option<String>,
    tactics_unique_units: Option<bool>,
    victory_science: bool,
    victory_culture: bool,
    victory_religious: bool,
    victory_diplomatic: bool,
    victory_domination: bool,
    victory_score: bool,
) -> PyResult<Bound<'py, PyList>> {
    let cfg = parse_env_config(
        players,
        width,
        height,
        city_states,
        barbarians,
        map_script,
        map_topology,
        speed,
        turn_structure,
        difficulty,
        opponent_ai,
        rl_seat,
        max_turns,
        civs,
        randomize_civs,
        256,
        false,
        start_era,
        tactics_cities,
        tactics_production,
        tactics_gold,
        tactics_turns_per_tech,
        tactics_fog,
        tactics_flag,
        tactics_heal,
        tactics_era,
        tactics_unique_units,
        victory_science,
        victory_culture,
        victory_religious,
        victory_diplomatic,
        victory_domination,
        victory_score,
    );
    let results = py
        .allow_threads(move || run_builtin_matches_core(cfg, seeds, rl_seat_ai, num_workers))
        .map_err(PyRuntimeError::new_err)?;
    let list = PyList::empty(py);
    for r in results {
        list.append(match_to_pydict(py, r)?)?;
    }
    Ok(list)
}

/// Record Behavior Cloning expert episodes in parallel across `num_workers`
/// threads (with the Python GIL released), decomposing `Action::MoveTo` into
/// 1-hex `Action::Move` hops matching `legal_actions()`.
#[pyfunction]
#[pyo3(signature = (
    seeds,
    ai_spec="jack".to_string(),
    opponent_ai="stock".to_string(),
    num_workers=4,
    max_samples_per_ep=4096,
    players=2,
    width=None,
    height=None,
    city_states=None,
    barbarians=true,
    map_script="pangaea".to_string(),
    map_topology="flat".to_string(),
    speed="online".to_string(),
    turn_structure="simultaneous".to_string(),
    difficulty="prince".to_string(),
    rl_seat=0,
    max_turns=Some(50),
    civs=None,
    randomize_civs=false,
    max_actions_per_turn=256,
    start_era=0,
    tactics_cities=None,
    tactics_production=None,
    tactics_gold=None,
    tactics_turns_per_tech=None,
    tactics_fog=None,
    tactics_flag=None,
    tactics_heal=None,
    tactics_era=None,
    tactics_unique_units=None,
    victory_science=true,
    victory_culture=true,
    victory_religious=true,
    victory_diplomatic=true,
    victory_domination=true,
    victory_score=true,
))]
#[allow(clippy::too_many_arguments)]
fn record_expert_episodes<'py>(
    py: Python<'py>,
    seeds: Vec<u64>,
    ai_spec: String,
    opponent_ai: String,
    num_workers: usize,
    max_samples_per_ep: usize,
    players: usize,
    width: Option<i32>,
    height: Option<i32>,
    city_states: Option<usize>,
    barbarians: bool,
    map_script: String,
    map_topology: String,
    speed: String,
    turn_structure: String,
    difficulty: String,
    rl_seat: usize,
    max_turns: Option<u32>,
    civs: Option<Vec<String>>,
    randomize_civs: bool,
    max_actions_per_turn: usize,
    start_era: usize,
    tactics_cities: Option<u8>,
    tactics_production: Option<u32>,
    tactics_gold: Option<u32>,
    tactics_turns_per_tech: Option<u32>,
    tactics_fog: Option<bool>,
    tactics_flag: Option<bool>,
    tactics_heal: Option<bool>,
    tactics_era: Option<String>,
    tactics_unique_units: Option<bool>,
    victory_science: bool,
    victory_culture: bool,
    victory_religious: bool,
    victory_diplomatic: bool,
    victory_domination: bool,
    victory_score: bool,
) -> PyResult<Bound<'py, PyList>> {
    let cfg = parse_env_config(
        players,
        width,
        height,
        city_states,
        barbarians,
        map_script,
        map_topology,
        speed,
        turn_structure,
        difficulty,
        opponent_ai,
        rl_seat,
        max_turns,
        civs,
        randomize_civs,
        max_actions_per_turn,
        true,
        start_era,
        tactics_cities,
        tactics_production,
        tactics_gold,
        tactics_turns_per_tech,
        tactics_fog,
        tactics_flag,
        tactics_heal,
        tactics_era,
        tactics_unique_units,
        victory_science,
        victory_culture,
        victory_religious,
        victory_diplomatic,
        victory_domination,
        victory_score,
    );
    let episodes = py
        .allow_threads(move || {
            record_expert_episodes_parallel(cfg, ai_spec, seeds, num_workers, max_samples_per_ep)
        })
        .map_err(PyRuntimeError::new_err)?;
    let list = PyList::empty(py);
    for ep in episodes {
        list.append(expert_episode_to_pydict(py, ep)?)?;
    }
    Ok(list)
}

/// Persistent multi-worker Behavior Cloning recorder pool. Reuses OS threads
/// and `CivvisEnvCore` instances across waves to avoid Windows per-thread heap
/// retention when streaming thousands of episodes.
#[pyclass(name = "ExpertRecorderPool")]
pub struct PyExpertRecorderPool {
    pool: ExpertRecorderPoolCore,
}

#[pymethods]
impl PyExpertRecorderPool {
    #[new]
    #[pyo3(signature = (
        seats,
        opponent_ai="stock".to_string(),
        players=2,
        width=None,
        height=None,
        city_states=None,
        barbarians=true,
        map_script="pangaea".to_string(),
        map_topology="flat".to_string(),
        speed="online".to_string(),
        turn_structure="simultaneous".to_string(),
        difficulty="prince".to_string(),
        max_turns=Some(100),
        civs=None,
        randomize_civs=false,
        max_actions_per_turn=96,
        start_era=0,
        tactics_cities=None,
        tactics_production=None,
        tactics_gold=None,
        tactics_turns_per_tech=None,
        tactics_fog=None,
        tactics_flag=None,
        tactics_heal=None,
        tactics_era=None,
        tactics_unique_units=None,
        victory_science=true,
        victory_culture=true,
        victory_religious=true,
        victory_diplomatic=true,
        victory_domination=true,
        victory_score=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        seats: Vec<usize>,
        opponent_ai: String,
        players: usize,
        width: Option<i32>,
        height: Option<i32>,
        city_states: Option<usize>,
        barbarians: bool,
        map_script: String,
        map_topology: String,
        speed: String,
        turn_structure: String,
        difficulty: String,
        max_turns: Option<u32>,
        civs: Option<Vec<String>>,
        randomize_civs: bool,
        max_actions_per_turn: usize,
        start_era: usize,
        tactics_cities: Option<u8>,
        tactics_production: Option<u32>,
        tactics_gold: Option<u32>,
        tactics_turns_per_tech: Option<u32>,
        tactics_fog: Option<bool>,
        tactics_flag: Option<bool>,
        tactics_heal: Option<bool>,
        tactics_era: Option<String>,
        tactics_unique_units: Option<bool>,
        victory_science: bool,
        victory_culture: bool,
        victory_religious: bool,
        victory_diplomatic: bool,
        victory_domination: bool,
        victory_score: bool,
    ) -> PyResult<Self> {
        let mut configs = Vec::with_capacity(seats.len());
        for rl_seat in seats {
            configs.push(parse_env_config(
                players,
                width,
                height,
                city_states,
                barbarians,
                map_script.clone(),
                map_topology.clone(),
                speed.clone(),
                turn_structure.clone(),
                difficulty.clone(),
                opponent_ai.clone(),
                rl_seat,
                max_turns,
                civs.clone(),
                randomize_civs,
                max_actions_per_turn,
                true,
                start_era,
                tactics_cities,
                tactics_production,
                tactics_gold,
                tactics_turns_per_tech,
                tactics_fog,
                tactics_flag,
                tactics_heal,
                tactics_era.clone(),
                tactics_unique_units,
                victory_science,
                victory_culture,
                victory_religious,
                victory_diplomatic,
                victory_domination,
                victory_score,
            ));
        }
        let pool = py
            .allow_threads(move || ExpertRecorderPoolCore::new(configs))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { pool })
    }

    #[getter]
    fn num_workers(&self) -> usize {
        self.pool.num_workers()
    }

    #[pyo3(signature = (seeds, ai_spec="moonshot".to_string(), max_samples_per_ep=4096, include_tokens=false))]
    fn record_wave<'py>(
        &self,
        py: Python<'py>,
        seeds: Vec<u64>,
        ai_spec: String,
        max_samples_per_ep: usize,
        include_tokens: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let episodes = py
            .allow_threads(move || {
                self.pool
                    .record_wave(seeds, ai_spec, max_samples_per_ep, include_tokens)
            })
            .map_err(PyRuntimeError::new_err)?;
        let list = PyList::empty(py);
        for ep in episodes {
            list.append(expert_episode_to_pydict(py, ep)?)?;
        }
        Ok(list)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCivvisEnv>()?;
    m.add_class::<PyCivvisVecEnv>()?;
    m.add_class::<PyExpertRecorderPool>()?;
    m.add_function(wrap_pyfunction!(activate_mods, m)?)?;
    m.add_function(wrap_pyfunction!(active_mods, m)?)?;
    m.add_function(wrap_pyfunction!(run_builtin_matches, m)?)?;
    m.add_function(wrap_pyfunction!(record_expert_episodes, m)?)?;
    m.add("PLANES", plane_names().to_vec())?;
    m.add("GLOBAL_DIM", GLOBAL_DIM)?;
    m.add("ACTION_KINDS", action_kinds().to_vec())?;
    m.add("ACTION_FEATURE_WIDTH", action_feature_width())?;
    m.add("UNIT_FEATURE_DIM", UNIT_FEATURE_DIM)?;
    m.add("CITY_FEATURE_DIM", CITY_FEATURE_DIM)?;
    m.add("CHOICE_BUCKETS", CHOICE_BUCKETS)?;
    m.add("CHOICE_EXTRA_DIM", CHOICE_EXTRA_DIM)?;
    m.add("ENTITY_TYPES", ENTITY_TYPE_NAMES.to_vec())?;
    Ok(())
}

// Keep CivvisEnvCore reachable for Rust unit tests if built as rlib.
#[allow(unused_imports)]
pub use crate::env::CivvisEnvCore as _RustEnvCore;

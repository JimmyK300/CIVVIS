//! Parallel vectorized environment pool (`CivvisVecEnvCore`) and pure-Rust
//! parallel built-in match runner (`run_builtin_matches`).
//!
//! Every worker runs on a dedicated OS thread with a 32 MiB stack, matching
//! `civvis::parallel::WORKER_STACK`, so deep late-game AI/routing calls never
//! overflow Windows's default thread stack.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use civvis::game::Game;
use civvis::simultaneous::{run_structured, SimultaneousCensus};

use crate::env::{
    build_game_options, build_seat_ais, sim_stats_at_turn, CivvisEnvCore, EnvConfig,
    ExpertEpisode, LegalActionsData, ObservationData, StepOutcome,
};

pub const WORKER_STACK_BYTES: usize = 32 * 1024 * 1024;

enum WorkerCmd {
    Reset {
        seed: Option<u64>,
        reply: mpsc::Sender<Result<ObservationData, String>>,
    },
    Observe {
        reply: mpsc::Sender<ObservationData>,
    },
    LegalActions {
        include_features: Option<bool>,
        include_tokens: bool,
        reply: mpsc::Sender<LegalActionsData>,
    },
    Step {
        action_idx: usize,
        reply: mpsc::Sender<Result<StepOutcome, String>>,
    },
    StepOrAutoReset {
        action_idx: usize,
        next_seed: u64,
        reply: mpsc::Sender<Result<(StepOutcome, bool), String>>,
    },
    StepBuiltinTurn {
        ai_spec: String,
        reply: mpsc::Sender<Result<StepOutcome, String>>,
    },
    Fingerprint {
        reply: mpsc::Sender<u64>,
    },
    SaveJson {
        path: String,
        reply: mpsc::Sender<Result<(), String>>,
    },
    SaveJsonString {
        reply: mpsc::Sender<Result<String, String>>,
    },
    Shutdown,
}

struct WorkerHandle {
    tx: mpsc::Sender<WorkerCmd>,
    join: Option<JoinHandle<()>>,
}

/// Vectorized pool of `N` deterministic `CivvisEnvCore` instances executing
/// concurrently across `N` dedicated 32 MiB-stack worker threads.
pub struct CivvisVecEnvCore {
    pub num_envs: usize,
    workers: Vec<WorkerHandle>,
}

impl CivvisVecEnvCore {
    pub fn new(configs: Vec<EnvConfig>, seeds: Vec<u64>) -> Result<Self, String> {
        if configs.is_empty() {
            return Err("num_envs must be >= 1".to_string());
        }
        if configs.len() != seeds.len() {
            return Err(format!(
                "configs.len() ({}) != seeds.len() ({})",
                configs.len(),
                seeds.len()
            ));
        }

        let num_envs = configs.len();
        let mut init_rxs = Vec::with_capacity(num_envs);
        let mut workers = Vec::with_capacity(num_envs);

        for (idx, (cfg, seed)) in configs.into_iter().zip(seeds.into_iter()).enumerate() {
            let (tx, rx) = mpsc::channel::<WorkerCmd>();
            let (init_tx, init_rx) = mpsc::channel::<Result<(), String>>();
            let join = thread::Builder::new()
                .name(format!("civvis-rl-env-{idx}"))
                .stack_size(WORKER_STACK_BYTES)
                .spawn(move || {
                    let mut env = match CivvisEnvCore::new(cfg, seed) {
                        Ok(env) => {
                            let _ = init_tx.send(Ok(()));
                            env
                        }
                        Err(err) => {
                            let _ = init_tx.send(Err(err));
                            return;
                        }
                    };
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            WorkerCmd::Reset { seed, reply } => {
                                let _ = reply.send(env.reset(seed));
                            }
                            WorkerCmd::Observe { reply } => {
                                let _ = reply.send(env.observe());
                            }
                            WorkerCmd::LegalActions {
                                include_features,
                                include_tokens,
                                reply,
                            } => {
                                let _ = reply.send(env.legal_actions_with_tokens(include_features, include_tokens));
                            }
                            WorkerCmd::Step { action_idx, reply } => {
                                let _ = reply.send(env.step(action_idx));
                            }
                            WorkerCmd::StepOrAutoReset {
                                action_idx,
                                next_seed,
                                reply,
                            } => {
                                if env.is_done() {
                                    match env.reset(Some(next_seed)) {
                                        Ok(obs) => {
                                            // Caller asked to step a finished env; reset instead.
                                            let outcome = StepOutcome {
                                                info: crate::env::StepInfo {
                                                    turn: obs.turn,
                                                    done: obs.done,
                                                    terminated: false,
                                                    truncated: false,
                                                    winner: None,
                                                    victory_type: None,
                                                    rl_won: false,
                                                    rl_alive: obs.alive,
                                                    score: obs.score,
                                                    score_delta: 0,
                                                    lead_rival_score: 0,
                                                    score_parts: [0; 9],
                                                    science_t50: 0.0,
                                                    culture_t50: 0.0,
                                                    sim_yield_t50: 0.0,
                                                    cities_t50: 0,
                                                    science_t100: 0.0,
                                                    culture_t100: 0.0,
                                                    sim_yield_t100: 0.0,
                                                    cities_t100: 0,
                                                    settlers_built: 0,
                                                    settlers_built_t50: 0,
                                                    actions_this_turn: 0,
                                                    total_actions: 0,
                                                    rejected_actions: 0,
                                                    last_rejected_error: None,
                                                    sim_planned: 0,
                                                    sim_applied: 0,
                                                    sim_dropped: 0,
                                                    sim_forced: 0,
                                                    sim_unit_conflicts: 0,
                                                    sim_aborted: false,
                                                },
                                                obs,
                                                reward: 0.0,
                                                terminated: false,
                                                truncated: false,
                                            };
                                            let _ = reply.send(Ok((outcome, true)));
                                        }
                                        Err(e) => {
                                            let _ = reply.send(Err(e));
                                        }
                                    }
                                } else {
                                    match env.step(action_idx) {
                                        Ok(outcome) => {
                                            let _ = reply.send(Ok((outcome, false)));
                                        }
                                        Err(e) => {
                                            let _ = reply.send(Err(e));
                                        }
                                    }
                                }
                            }
                            WorkerCmd::StepBuiltinTurn { ai_spec, reply } => {
                                let _ = reply.send(env.step_builtin_turn(&ai_spec));
                            }
                            WorkerCmd::Fingerprint { reply } => {
                                let _ = reply.send(env.state_fingerprint());
                            }
                            WorkerCmd::SaveJson { path, reply } => {
                                let _ = reply.send(env.save_json(&path));
                            }
                            WorkerCmd::SaveJsonString { reply } => {
                                let _ = reply.send(env.save_json_string());
                            }
                            WorkerCmd::Shutdown => break,
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn worker thread {idx}: {e}"))?;
            init_rxs.push(init_rx);
            workers.push(WorkerHandle {
                tx,
                join: Some(join),
            });
        }

        for (idx, rx) in init_rxs.into_iter().enumerate() {
            match rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => return Err(format!("env {idx} init failed: {err}")),
                Err(_) => return Err(format!("env {idx} worker panicked during init")),
            }
        }

        Ok(Self { num_envs, workers })
    }

    pub fn reset_all(&self, seeds: Vec<Option<u64>>) -> Result<Vec<ObservationData>, String> {
        if seeds.len() != self.num_envs {
            return Err(format!(
                "expected {} seeds, got {}",
                self.num_envs,
                seeds.len()
            ));
        }
        let mut rxs = Vec::with_capacity(self.num_envs);
        for (w, seed) in self.workers.iter().zip(seeds.into_iter()) {
            let (tx, rx) = mpsc::channel();
            w.tx.send(WorkerCmd::Reset { seed, reply: tx })
                .map_err(|_| "worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(self.num_envs);
        for rx in rxs {
            let obs = rx
                .recv()
                .map_err(|_| "worker terminated unexpectedly".to_string())??;
            out.push(obs);
        }
        Ok(out)
    }

    pub fn observe_all(&self) -> Result<Vec<ObservationData>, String> {
        let mut rxs = Vec::with_capacity(self.num_envs);
        for w in &self.workers {
            let (tx, rx) = mpsc::channel();
            w.tx.send(WorkerCmd::Observe { reply: tx })
                .map_err(|_| "worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(self.num_envs);
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| "worker terminated unexpectedly".to_string())?,
            );
        }
        Ok(out)
    }

    pub fn legal_actions_all(
        &self,
        include_features: Option<bool>,
        include_tokens: bool,
    ) -> Result<Vec<LegalActionsData>, String> {
        let mut rxs = Vec::with_capacity(self.num_envs);
        for w in &self.workers {
            let (tx, rx) = mpsc::channel();
            w.tx.send(WorkerCmd::LegalActions {
                include_features,
                include_tokens,
                reply: tx,
            })
            .map_err(|_| "worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(self.num_envs);
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| "worker terminated unexpectedly".to_string())?,
            );
        }
        Ok(out)
    }

    pub fn step_all(&self, action_indices: Vec<usize>) -> Result<Vec<StepOutcome>, String> {
        if action_indices.len() != self.num_envs {
            return Err(format!(
                "expected {} actions, got {}",
                self.num_envs,
                action_indices.len()
            ));
        }
        let mut rxs = Vec::with_capacity(self.num_envs);
        for (w, action_idx) in self.workers.iter().zip(action_indices.into_iter()) {
            let (tx, rx) = mpsc::channel();
            w.tx.send(WorkerCmd::Step {
                action_idx,
                reply: tx,
            })
            .map_err(|_| "worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(self.num_envs);
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| "worker terminated unexpectedly".to_string())??,
            );
        }
        Ok(out)
    }

    pub fn step_or_reset_all(
        &self,
        action_indices: Vec<usize>,
        next_seeds: Vec<u64>,
    ) -> Result<Vec<(StepOutcome, bool)>, String> {
        if action_indices.len() != self.num_envs || next_seeds.len() != self.num_envs {
            return Err("action_indices and next_seeds must match num_envs".to_string());
        }
        let mut rxs = Vec::with_capacity(self.num_envs);
        for ((w, action_idx), next_seed) in self
            .workers
            .iter()
            .zip(action_indices.into_iter())
            .zip(next_seeds.into_iter())
        {
            let (tx, rx) = mpsc::channel();
            w.tx.send(WorkerCmd::StepOrAutoReset {
                action_idx,
                next_seed,
                reply: tx,
            })
            .map_err(|_| "worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(self.num_envs);
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| "worker terminated unexpectedly".to_string())??,
            );
        }
        Ok(out)
    }

    pub fn step_builtin_turn_all(&self, ai_spec: &str) -> Result<Vec<StepOutcome>, String> {
        let mut rxs = Vec::with_capacity(self.num_envs);
        for w in &self.workers {
            let (tx, rx) = mpsc::channel();
            w.tx.send(WorkerCmd::StepBuiltinTurn {
                ai_spec: ai_spec.to_string(),
                reply: tx,
            })
            .map_err(|_| "worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(self.num_envs);
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| "worker terminated unexpectedly".to_string())??,
            );
        }
        Ok(out)
    }

    pub fn fingerprints(&self) -> Result<Vec<u64>, String> {
        let mut rxs = Vec::with_capacity(self.num_envs);
        for w in &self.workers {
            let (tx, rx) = mpsc::channel();
            w.tx.send(WorkerCmd::Fingerprint { reply: tx })
                .map_err(|_| "worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(self.num_envs);
        for rx in rxs {
            out.push(
                rx.recv()
                    .map_err(|_| "worker terminated unexpectedly".to_string())?,
            );
        }
        Ok(out)
    }

    pub fn save_json_env(&self, idx: usize, path: String) -> Result<(), String> {
        let w = self
            .workers
            .get(idx)
            .ok_or_else(|| format!("env index {idx} out of range"))?;
        let (tx, rx) = mpsc::channel();
        w.tx.send(WorkerCmd::SaveJson { path, reply: tx })
            .map_err(|_| "worker channel closed".to_string())?;
        rx.recv()
            .map_err(|_| "worker terminated unexpectedly".to_string())?
    }

    pub fn save_json_string_env(&self, idx: usize) -> Result<String, String> {
        let w = self
            .workers
            .get(idx)
            .ok_or_else(|| format!("env index {idx} out of range"))?;
        let (tx, rx) = mpsc::channel();
        w.tx.send(WorkerCmd::SaveJsonString { reply: tx })
            .map_err(|_| "worker channel closed".to_string())?;
        rx.recv()
            .map_err(|_| "worker terminated unexpectedly".to_string())?
    }
}

impl Drop for CivvisVecEnvCore {
    fn drop(&mut self) {
        for w in &self.workers {
            let _ = w.tx.send(WorkerCmd::Shutdown);
        }
        for w in &mut self.workers {
            if let Some(j) = w.join.take() {
                let _ = j.join();
            }
        }
    }
}

/// Result of one full-game built-in AI match run in pure Rust.
#[derive(Clone, Debug)]
pub struct BuiltinMatchResult {
    pub seed: u64,
    pub turns: u32,
    pub winner: Option<usize>,
    pub victory_type: Option<String>,
    pub rl_seat: usize,
    pub rl_won: bool,
    pub is_draw: bool,
    pub rl_score: i64,
    pub lead_rival_score: i64,
    pub score_parts: [i64; 9],
    pub science_t50: f32,
    pub culture_t50: f32,
    pub sim_yield_t50: f32,
    pub cities_t50: u16,
    pub science_t100: f32,
    pub culture_t100: f32,
    pub sim_yield_t100: f32,
    pub cities_t100: u16,
    pub sim_planned: u64,
    pub sim_applied: u64,
    pub sim_dropped: u64,
    pub sim_forced: u64,
    pub sim_aborted: bool,
    pub elapsed_ms: f64,
}

/// Run a batch of full games in parallel across `num_workers` 32 MiB-stack
/// threads using `civvis::simultaneous::run_structured` (Sequential or
/// Simultaneous). Used for raw-engine throughput benchmarks and reproducible
/// built-in AI baselines.
pub fn run_builtin_matches(
    cfg: EnvConfig,
    seeds: Vec<u64>,
    rl_seat_ai: String,
    num_workers: usize,
) -> Result<Vec<BuiltinMatchResult>, String> {
    if seeds.is_empty() {
        return Ok(Vec::new());
    }
    let workers = num_workers.max(1).min(seeds.len());
    let next_idx = Arc::new(AtomicUsize::new(0));
    let seeds = Arc::new(seeds);
    let cfg = Arc::new(cfg);
    let rl_seat_ai = Arc::new(rl_seat_ai);

    let mut handles = Vec::with_capacity(workers);
    for worker_id in 0..workers {
        let next_idx = Arc::clone(&next_idx);
        let seeds = Arc::clone(&seeds);
        let cfg = Arc::clone(&cfg);
        let rl_seat_ai = Arc::clone(&rl_seat_ai);
        let handle = thread::Builder::new()
            .name(format!("civvis-match-{worker_id}"))
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || -> Result<Vec<(usize, BuiltinMatchResult)>, String> {
                let mut local = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= seeds.len() {
                        break;
                    }
                    let seed = seeds[i];
                    let t0 = Instant::now();
                    let opts = build_game_options(&cfg, seed)?;
                    let mut g = Game::new_with(opts);
                    let mut ais = build_seat_ais(&g, &cfg, seed, Some(rl_seat_ai.as_str()))?;
                    let needs_fog = ais.iter().any(|a| a.uses_player_observation());
                    g.set_fog_memory(needs_fog);
                    g.set_war_ledger(false);
                    let census: SimultaneousCensus =
                        run_structured(&mut g, &mut ais).unwrap_or_default();
                    if !g.is_finished() && g.turn > g.max_turns {
                        g.finish_at_turn_limit();
                    }
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let rl_seat = cfg.rl_seat;
                    let rl_won = g.is_finished() && g.winning_players().contains(&rl_seat);
                    let rl_score = g.score(rl_seat);
                    let lead_rival_score = (0..cfg.players)
                        .filter(|&p| p != rl_seat)
                        .map(|p| g.score(p))
                        .max()
                        .unwrap_or(0);
                    let score_parts = g.score_parts(rl_seat);
                    let (science_t50, culture_t50, cities_t50) = sim_stats_at_turn(&g, rl_seat, 50);
                    let (science_t100, culture_t100, cities_t100) =
                        sim_stats_at_turn(&g, rl_seat, 100);
                    local.push((
                        i,
                        BuiltinMatchResult {
                            seed,
                            turns: g.reported_turn(),
                            winner: g.winner,
                            victory_type: g.victory_type.clone(),
                            rl_seat,
                            rl_won,
                            is_draw: g.is_draw(),
                            rl_score,
                            lead_rival_score,
                            score_parts,
                            science_t50,
                            culture_t50,
                            sim_yield_t50: science_t50 + culture_t50,
                            cities_t50,
                            science_t100,
                            culture_t100,
                            sim_yield_t100: science_t100 + culture_t100,
                            cities_t100,
                            sim_planned: census.planned,
                            sim_applied: census.applied,
                            sim_dropped: census.dropped,
                            sim_forced: census.forced,
                            sim_aborted: census.aborted,
                            elapsed_ms,
                        },
                    ));
                }
                Ok(local)
            })
            .map_err(|e| format!("failed to spawn match worker {worker_id}: {e}"))?;
        handles.push(handle);
    }

    let mut indexed: Vec<(usize, BuiltinMatchResult)> = Vec::with_capacity(seeds.len());
    for h in handles {
        let chunk = h
            .join()
            .map_err(|_| "match worker panicked".to_string())??;
        indexed.extend(chunk);
    }
    indexed.sort_by_key(|(i, _)| *i);
    Ok(indexed.into_iter().map(|(_, r)| r).collect())
}

/// Record a batch of Behavior Cloning expert episodes in parallel across
/// `num_workers` 32 MiB-stack threads. Preserves input seed order.
pub fn record_expert_episodes_parallel(
    cfg: EnvConfig,
    ai_spec: String,
    seeds: Vec<u64>,
    num_workers: usize,
    max_samples_per_ep: usize,
) -> Result<Vec<ExpertEpisode>, String> {
    if seeds.is_empty() {
        return Ok(Vec::new());
    }
    let workers = num_workers.max(1).min(seeds.len());
    let next_idx = Arc::new(AtomicUsize::new(0));
    let seeds = Arc::new(seeds);
    let cfg = Arc::new(cfg);
    let ai_spec = Arc::new(ai_spec);

    let mut handles = Vec::with_capacity(workers);
    for worker_id in 0..workers {
        let next_idx = Arc::clone(&next_idx);
        let seeds = Arc::clone(&seeds);
        let cfg = Arc::clone(&cfg);
        let ai_spec = Arc::clone(&ai_spec);
        let handle = thread::Builder::new()
            .name(format!("civvis-bc-{worker_id}"))
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || -> Result<Vec<(usize, ExpertEpisode)>, String> {
                let mut local = Vec::new();
                let mut env_opt: Option<CivvisEnvCore> = None;
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= seeds.len() {
                        break;
                    }
                    let seed = seeds[i];
                    let env = match env_opt.as_mut() {
                        Some(e) => e,
                        None => {
                            let created = CivvisEnvCore::new((*cfg).clone(), seed)?;
                            env_opt.insert(created)
                        }
                    };
                    let ep = env.record_expert_episode(&ai_spec, seed, max_samples_per_ep)?;
                    local.push((i, ep));
                }
                Ok(local)
            })
            .map_err(|e| format!("failed to spawn bc worker {worker_id}: {e}"))?;
        handles.push(handle);
    }

    let mut indexed: Vec<(usize, ExpertEpisode)> = Vec::with_capacity(seeds.len());
    for h in handles {
        let chunk = h
            .join()
            .map_err(|_| "bc worker panicked".to_string())??;
        indexed.extend(chunk);
    }
    indexed.sort_by_key(|(i, _)| *i);
    Ok(indexed.into_iter().map(|(_, ep)| ep).collect())
}

enum RecorderCmd {
    Record {
        seed: u64,
        ai_spec: String,
        max_samples: usize,
        include_tokens: bool,
        reply: mpsc::Sender<Result<ExpertEpisode, String>>,
    },
    Shutdown,
}

/// Persistent pool of 32 MiB-stack worker threads for zero-leak streaming
/// Behavior Cloning recording. Reuses both the OS threads and each worker's
/// `CivvisEnvCore` across waves so Windows heap / thread-local memory stays flat.
pub struct ExpertRecorderPoolCore {
    workers: Vec<WorkerHandleRec>,
}

struct WorkerHandleRec {
    tx: mpsc::Sender<RecorderCmd>,
    join: Option<JoinHandle<()>>,
}

impl ExpertRecorderPoolCore {
    pub fn new(configs: Vec<EnvConfig>) -> Result<Self, String> {
        if configs.is_empty() {
            return Err("ExpertRecorderPool requires at least 1 config".to_string());
        }
        let mut workers = Vec::with_capacity(configs.len());
        for (idx, cfg) in configs.into_iter().enumerate() {
            let (tx, rx) = mpsc::channel::<RecorderCmd>();
            let join = thread::Builder::new()
                .name(format!("civvis-rec-pool-{idx}"))
                .stack_size(WORKER_STACK_BYTES)
                .spawn(move || {
                    let mut env_opt: Option<CivvisEnvCore> = None;
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            RecorderCmd::Record {
                                seed,
                                ai_spec,
                                max_samples,
                                include_tokens,
                                reply,
                            } => {
                                let res = (|| {
                                    let env = match env_opt.as_mut() {
                                        Some(e) => e,
                                        None => {
                                            let created = CivvisEnvCore::new(cfg.clone(), seed)?;
                                            env_opt.insert(created)
                                        }
                                    };
                                    env.record_expert_episode_with_tokens(
                                        &ai_spec,
                                        seed,
                                        max_samples,
                                        include_tokens,
                                    )
                                })();
                                let _ = reply.send(res);
                            }
                            RecorderCmd::Shutdown => break,
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn recorder worker {idx}: {e}"))?;
            workers.push(WorkerHandleRec {
                tx,
                join: Some(join),
            });
        }
        Ok(Self { workers })
    }

    pub fn num_workers(&self) -> usize {
        self.workers.len()
    }

    /// Record one wave of `seeds` distributed round-robin across persistent workers
    /// (preserving input seed order).
    pub fn record_wave(
        &self,
        seeds: Vec<u64>,
        ai_spec: String,
        max_samples_per_ep: usize,
        include_tokens: bool,
    ) -> Result<Vec<ExpertEpisode>, String> {
        if seeds.is_empty() {
            return Ok(Vec::new());
        }
        let n_w = self.workers.len();
        let mut rxs = Vec::with_capacity(seeds.len());
        for (i, seed) in seeds.into_iter().enumerate() {
            let w = &self.workers[i % n_w];
            let (tx, rx) = mpsc::channel();
            w.tx.send(RecorderCmd::Record {
                seed,
                ai_spec: ai_spec.clone(),
                max_samples: max_samples_per_ep,
                include_tokens,
                reply: tx,
            })
            .map_err(|_| "recorder worker channel closed".to_string())?;
            rxs.push(rx);
        }
        let mut out = Vec::with_capacity(rxs.len());
        for rx in rxs {
            let ep = rx
                .recv()
                .map_err(|_| "recorder worker terminated unexpectedly".to_string())??;
            out.push(ep);
        }
        Ok(out)
    }
}

impl Drop for ExpertRecorderPoolCore {
    fn drop(&mut self) {
        for w in &self.workers {
            let _ = w.tx.send(RecorderCmd::Shutdown);
        }
        for w in &mut self.workers {
            if let Some(j) = w.join.take() {
                let _ = j.join();
            }
        }
    }
}

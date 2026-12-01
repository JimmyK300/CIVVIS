# Phase 0 Report: CIVVIS Rules & BBG Audit, Rust–Python RL Interface, Benchmarks & Baseline Evaluation

**Branch:** `phase0/rl-interface` (forked from `MartinHalvorson/CIVVIS` at `3d7a67c`)
**Host:** Windows 11, 20 logical CPUs, AMD Radeon RX 6900 XT, Rust 1.94.0, Python 3.12.1

---

## 1. Simulator Rules, Simultaneous Turns & BBG Compatibility Audit

### 1.1 Gathering Storm (GS) Core Fidelity — High
CIVVIS models the core Civilization VI Gathering Storm simulation with zero numeric drift across 29 audited Firaxis XML tables (`docs/FIDELITY.md`, `docs/MODIFIERS.md`):
- **Core systems implemented:** Online speed (`50%` cost, `66%` duration table, `250` turn cap), Duel–Ludicrous map sizes, 6 ported Firaxis map scripts (`Continents`, `Pangaea`, `Small_Continents`, `Island_Plates`, `InlandSea`, `Lakes`), Tech/Civic trees with Eurekas/Inspirations & overflow, all slottable GS policy cards, Governments & Anarchy, all 7 base Governors (`amani`, `liang`, `magnus`, `moksha`, `pingala`, `reyna`, `victor`), all 48 GS City-States, all 23 GS Pantheons & Religion/theological combat, Corps/Fleets/Armies/Armadas, Air combat & Nuclear WMDs, Loyalty/Free Cities, Golden/Dark/Heroic Ages & Dedications, World Congress, Climate/Disasters, Espionage, Trade Routes, Diplomacy/Grievances, and all 5 Victory types + Score.
- **Deterministic core:** Single `xoshiro256++` RNG (`src/rng.rs`) with isolated setup streams (`Game::new_with`), soft-float `libm` trig for cross-platform mapgen determinism, and zero RNG consumption on rejected `Game::apply()`.

### 1.2 Competitive BBG + BBM Compatibility — Major Gaps (Biggest Risk)
There is **no built-in BBG or BBM support** today (`mods/` ships only `modified-future-era`; `docs/COMPETITIVE.md:133-145`). While `--mods <dir>` supports JSON deep-merge overlays over the 30 whitelisted catalog files (`src/rules.rs:2595-2629`) — enough for numeric BBG cost/yield/policy/pantheon/governor tweaks — five structural gaps require Rust-side work before targeting competitive BBG:

| Gap | Current CIVVIS Behavior | Impact on Competitive BBG (1v1 / 6p FFA) |
|---|---|---|
| **1. Civ/Leader Kits & Modifiers** | ~8 fully modeled core leaders (`docs/COMPETITIVE.md:135`); many GS/NFP civs in `data/civs.json` are stubbed to flat `+1` yields; 558 of 637 GS modifier effect types unimplemented; no multi-leader personas; no Ibrahim (Ottoman governor); 36 unique units missing. | Fine for Phase 1–3 RL on a symmetric or core-leader subset; must implement BBG leader kits/modifiers before full BBG draft play. |
| **2. Map & Start Balance (BBM/BBS)** | No `Seven_Seas` / `Tilted_Axis` / `Highlands`; no Balanced/Legendary start normalization or ring 1–3 strategic resource guarantees; ~25–30% best–worst capital quality spread (`docs/COMPETITIVE.md:88-111`). | High start-RNG variance in 1v1; mitigated in eval via paired seat-swapped seeds, needs BBM-style start balancing for competitive parity. |
| **3. Simultaneous Combat Micro** | `src/simultaneous.rs` is turn-top snapshot planning (`PlanningRole::Seat`) followed by ascending seat-order commit (`g.current`), silently dropping stale/conflicting actions (`3–5%` drop rate measured in 1v1). No mid-turn reactions or action interleaving. | Good starting point for Phase 1–3 RL; Phase 4+ competitive play needs interleaved action ticks or dynamic/hybrid turn rules to learn reactive combat micro. |
| **4. Great Generals / Admirals Off-Map** | Great People are off-map charge entries (`data/great_people.json`, 147/213 modeled), not map units (`docs/FIDELITY.md:644`). | Removes Great General +5 CS / +1 Movement positional bubbles and escort/blocking tactics central to BBG warfare. |
| **5. Trade & Diplomacy Constraints** | `validate_trade` (`src/game/actions.rs:6560`) enforces AI utility profit gates (`> 0.25` eq. gold), preventing arbitrary human/teamer asymmetric trades; no MPH lobby rules (e.g. FFA alliance/trade bans). | Relevant primarily in Phase 5 (6p FFA / teamers). |

### 1.3 Upstream Engine Edge Case Found During Phase 0 Fuzzing
Random-action stress testing caught a real `legal_actions()` vs `apply()` mismatch in upstream CIVVIS:
- `src/game/actions/legal.rs:1687-1696` offers `Action::ProposeDeal { friendship: true, ... }` without checking `denounced_until`, and line `1713` sets `open_borders` checking only `pid` (not `o.id`), whereas `do_propose_deal` (`src/game/actions/diplomacy.rs:660-668`) rejects both with `Err("invalid diplomatic deal")`.
- Our RL wrapper (`rl/src/env.rs`) handles any engine-rejected legal action deterministically without crashing rollouts (tracking `rejected_actions` and `last_rejected_error` in `info`), relying on CIVVIS's zero-RNG-mutation guarantee on `Err`.

---

## 2. Deterministic Rust–Python RL Interface (`rl/`)

Implemented as a PyO3 + NumPy native extension (`civvis_rl._native`) with minimal additive Rust exports (`src/game/victory.rs`: `pub fn finish_at_turn_limit`; `src/simultaneous.rs`: `PreparedCycle`, `prepare_cycle`, `plan_prepared_seat`, `commit_cycle`):

- **API:** `CivvisEnv` and parallel `CivvisVecEnv` exposing `reset(seed)`, `observe()`, `legal_actions(include_features=True)`, `step(action_idx)`, `step_or_reset_all()`, `step_builtin_turn()`, and `state_fingerprint()`, plus `run_builtin_matches()`.
- **Turn modes:** Supports both `sequential` and `simultaneous` seamlessly under the same step API (in simultaneous mode, the RL seat acts on its `PlanningRole::Seat` snapshot and commits alongside AI seats in exact `g.current` cursor order).
- **Observations (`observe()`):** Strictly fog-of-war honest:
  - `planes`: `float32[25, H, W]` from `civvis::obs_tensor` (normalized `[0, 1]`)
  - `global`: `float32[43]` empire + 7 rival slots + turn/era scalars
  - `unit_ids` / `unit_features`: `float32[U, 10]` (own units sorted by ID)
  - `city_ids` / `city_features`: `float32[C, 10]` (own cities sorted by ID)
- **Hierarchical Legal Actions (`legal_actions()`):**
  - `kinds`: `int32[N]` across all 88 action kinds + `kind_mask`: `bool[88]`
  - `features`: `float32[N, 136]` from `civvis::action_space::legal_encoded`
  - `entity_types`: `int8[N]` (`0=civilization`, `1=city`, `2=unit`), `entity_ids`: `int64[N]`, `targets`: `int32[N, 2]`, and `end_turn_idx`.
- **Fair Opponent Handicaps:** Automatically sets `GameOptions.handicap_exempt = {rl_seat}` so King–Deity bonuses apply strictly to AI opponents.
- **Thread Safety & Windows Stack Safety:** Every worker env runs on a dedicated 32 MiB-stack OS thread (matching `civvis::parallel::WORKER_STACK`) with the Python GIL released via `py.allow_threads`.

---

## 3. Parallel Environment Benchmarks (1, 4, 8, 12 Envs)

Measured in release mode on 1v1 Duel Pangaea (`44x26`, Online speed, 2 city-states; full data in `rl/results/benchmark.json`):

### 3.1 Pure-Rust Full-Game Simulation (250-turn Online cap, 12 games/point)

| Mode & AI | Workers | Wall (s) | Mean 1-Game (s) | Amortized (s/game) | Games/min | Turns/sec | Est. 100k Games |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simultaneous (`wheels`) | 1 | 14.13 | 1.18 | 1.18 | 51.0 | 118.9 | 32.7 h |
| Simultaneous (`wheels`) | 4 | 3.90 | 1.17 | 0.33 | 184.5 | 430.5 | 9.0 h |
| Simultaneous (`wheels`) | **8** | **2.07** | **1.21** | **0.17** | **348.6** | **813.5** | **4.8 h** |
| Simultaneous (`wheels`) | 12 | 2.44 | 1.64 | 0.20 | 294.8 | 687.8 | 5.7 h |
| Sequential (`stock`) | 1 | 19.45 | 1.62 | 1.62 | 37.0 | 72.9 | 45.0 h |
| Sequential (`stock`) | 4 | 5.98 | 1.64 | 0.50 | 120.4 | 237.2 | 13.8 h |
| Sequential (`stock`) | **8** | **3.91** | **1.69** | **0.33** | **184.3** | **363.0** | **9.0 h** |
| Sequential (`stock`) | 12 | 4.28 | 2.07 | 0.36 | 168.3 | 331.4 | 9.9 h |
| Simultaneous (`stock`) | 1 | 24.93 | 2.08 | 2.08 | 28.9 | 54.8 | 57.7 h |
| Simultaneous (`stock`) | 4 | 11.17 | 2.14 | 0.93 | 64.5 | 122.4 | 25.9 h |
| Simultaneous (`stock`) | 8 | 8.57 | 2.20 | 0.71 | 84.0 | 159.4 | 19.9 h |
| Simultaneous (`stock`) | **12** | **7.60** | **2.55** | **0.63** | **94.8** | **180.0** | **17.6 h** |

### 3.2 Python RL Loop (`CivvisVecEnv`, 50-turn Opening Horizon, vs `stock`)

| Mode | Action Features (136-d) | Envs | Wall (s) | Turns/sec | RL Steps/sec | Episodes/min | Amortized (s/ep) |
|---|---|---:|---:|---:|---:|---:|---:|
| Simultaneous | True | 1 | 0.51 | 97.8 | 970.3 | 117.4 | 0.51 |
| Simultaneous | True | 4 | 1.48 | 134.8 | 1223.5 | 161.8 | 0.37 |
| Simultaneous | True | 8 | 2.53 | 158.0 | 1449.3 | 189.6 | 0.32 |
| Simultaneous | True | **12** | **3.39** | **176.8** | **1634.7** | **212.1** | **0.28** |
| Simultaneous | False | 12 | 3.41 | 176.2 | 1629.3 | 211.4 | 0.28 |
| Sequential | True | **12** | **2.51** | **238.9** | **1886.6** | **286.7** | **0.21** |

**Key Profiling Takeaways:**
1. **136-dim action encoding is effectively free** (`3.39s` vs `3.41s` at 12 envs) — opponent `stock` AI turn execution dominates wall time.
2. **8–12 workers is the sweet spot** on this 20-logical-core CPU (`348.6 games/min` -> **4.8 hours per 100k games** in lightweight simultaneous play; `184.3 games/min` -> **9.0 hours** vs `stock`).
3. **Lockstep straggler effect in `CivvisVecEnv`:** Because `step_all` waits for the slowest env on each step, an env executing `EndTurn` (running `stock`'s ~8ms search) stalls other envs doing 0.1ms intra-turn actions. For Phase 1–3 PPO, either async/queue-based stepping or neural self-play (where both seats batch on GPU with no scripted `AdvancedAi` stall) will unlock near-linear 8–12x scaling.

---

## 4. Reproducible Baseline Evaluation (`rl/scripts/eval_baseline.py`)

Canonical Phase 0 seed suite: seeds `1001..1008` × 2 seat-swapped runs = **16 games per matchup**, 1v1 Duel Pangaea, Online speed, 2 city-states, Simultaneous turns (`rl/results/eval_baseline.json`):

### Suite A: Phase 1 Target (50-Turn Economic Opening vs `stock`, Prince)

| Policy (Python RL Loop) | Games | Win Rate | Mean RL Turn-50 Score | Mean `stock` Score | Score Ratio |
|---|---:|---:|---:|---:|---:|
| `end_turn_only` | 16 | 0.0% | 0.4 | 105.2 | 0.00 |
| `random_legal` | 16 | 0.0% | 39.7 | 117.4 | 0.34 |
| `simple_priority` | 16 | 6.2% | 56.8 | 108.4 | 0.52 |

### Suite B: Full-Game 1v1 Reference Ladder (250-Turn Online Cap)

| Matchup | Games | W–D–L | Win Rate | Mean Turns | Mean Score (RL vs Opp) | Sim Drop Rate |
|---|---:|---:|---:|---:|---:|---:|
| `wheels` (BasicAi) vs `stock` (Prince) | 16 | 1–0–15 | 6.2% | 95.2 | 258.8 vs 295.3 | 3.77% |
| `stock` vs `stock` (Prince parity check) | 16 | 8–0–8 | **50.0%** | 117.5 | 368.8 vs 368.8 | 5.01% |
| `jack` (Deployment fog-honest) vs `stock` | 16 | 11–0–5 | **68.8%** | 127.8 | 754.6 vs 362.1 | 3.94% |
| `stock` (unhandicapped) vs `stock` (Deity opp) | 16 | 0–0–16 | 0.0% | 45.4 | 84.1 vs 273.4 | 3.07% |

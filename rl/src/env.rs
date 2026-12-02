//! Pure-Rust deterministic RL environment core wrapping `civvis::game::Game`.
//!
//! Supports both `TurnStructure::Sequential` and `TurnStructure::Simultaneous`
//! with a single uniform `reset / observe / legal_actions / step` API:
//! - In `Sequential` mode, the RL seat acts directly on the authoritative
//!   `Game`; on `EndTurn` (or whenever `g.current != rl_seat`), built-in AI
//!   opponents, city-states, and barbarians advance until the turn returns to
//!   `rl_seat` or the game ends.
//! - In `Simultaneous` mode, each turn prepares turn-top `PlanningRole::Seat`
//!   snapshots via `simultaneous::prepare_cycle`; the RL seat observes and
//!   acts on its private snapshot while recording its non-`EndTurn` action
//!   list. On `EndTurn` (or the per-turn action safety cap), rival/minor/barb
//!   seats plan on their snapshots and all plans commit onto the authoritative
//!   `Game` in exact cursor order via `simultaneous::commit_cycle`.

use std::collections::BTreeSet;

use civvis::action_space::{
    acting_unit, kind_index, kind_name, legal_encoded, Encoded, FEATURE_WIDTH, KINDS,
};
use civvis::ai::{Ai, BasicAi};
use civvis::elo::builtin_send_ai;
use civvis::game::{Action, Game, GameOptions, Item, UnitDelta, VictoryConditions};
use civvis::hex;
use civvis::obs::visibility;
use civvis::obs_tensor::{obs_tensor, PLANES as BASE_PLANES};
use civvis::setup::{
    turn_structure_from_id, GameSpeed, MapScript, MapSize, MapTopology, TacticsEra, TacticsRules,
    TurnStructure,
};
use civvis::simultaneous::{
    commit_cycle, plan_prepared_seat, prepare_cycle, PreparedCycle, SimultaneousCensus,
};
use civvis::strategies::build_named;
use civvis::Pos;

/// Entity hierarchy levels matching the hierarchical policy design:
/// 0 = Civilization (research, civics, policies, diplomacy, end_turn, ...)
/// 1 = City (produce, buy, city_strike, governors, keep/raze, ...)
/// 2 = Unit (move, attack, ranged, improve, found_city, spy, ...)
pub const ENTITY_CIVILIZATION: i8 = 0;
pub const ENTITY_CITY: i8 = 1;
pub const ENTITY_UNIT: i8 = 2;

pub const ENTITY_TYPE_NAMES: [&str; 3] = ["civilization", "city", "unit"];

/// 8 extra fog-honest spatial planes appended onto `civvis::obs_tensor::PLANES` (25 + 8 = 33).
pub const EXTRA_PLANES: [&str; 8] = [
    "tile_food",
    "tile_prod",
    "tile_gold",
    "tile_science",
    "tile_culture",
    "fresh_water",
    "coastal",
    "passable",
];

pub const TOTAL_PLANES: usize = BASE_PLANES.len() + EXTRA_PLANES.len(); // 33
pub const GLOBAL_DIM: usize = 43 + 9; // 52

/// Per-unit feature vector width in `ObservationData::unit_features`.
pub const UNIT_FEATURE_DIM: usize = 14;
/// Per-city feature vector width in `ObservationData::city_features`.
pub const CITY_FEATURE_DIM: usize = 15;
/// Number of hash buckets per independent choice-identity embedding table (0 = empty).
pub const CHOICE_BUCKETS: usize = 2048;
/// Cheap per-candidate numeric choice extras:
/// `[cost_norm, turns_norm, is_civilian_unit, is_military_unit, is_district, is_building, is_wonder, is_project_or_repair]`.
pub const CHOICE_EXTRA_DIM: usize = 8;

const FNV_SEED_1: u64 = 0x0000_0000_0000_0000;
const FNV_SEED_2: u64 = 0x9e37_79b9_7f4a_7c15;

/// Deterministic cross-process FNV-1a 64-bit hash mapped to `1..CHOICE_BUCKETS`
/// (`0` strictly reserved for empty token).
pub fn fnv1a_bucket(token: &str, seed: u64) -> i32 {
    if token.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &b in token.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3u64);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccdu64);
    h ^= h >> 33;
    1 + (h % ((CHOICE_BUCKETS - 1) as u64)) as i32
}

pub fn hash_choice_token(token: &str) -> (i32, i32) {
    (
        fnv1a_bucket(token, FNV_SEED_1),
        fnv1a_bucket(token, FNV_SEED_2),
    )
}

/// Configuration for a deterministic CIVVIS RL environment.
#[derive(Clone, Debug)]
pub struct EnvConfig {
    pub players: usize,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub city_states: Option<usize>,
    pub barbarians: bool,
    pub map_script: String,
    pub map_topology: String,
    pub speed: String,
    pub turn_structure: String,
    pub difficulty: String,
    pub opponent_ai: String,
    pub rl_seat: usize,
    pub max_turns: Option<u32>,
    pub civs: Vec<String>,
    pub randomize_civs: bool,
    pub max_actions_per_turn: usize,
    pub include_action_features: bool,
    // Victory condition toggles (default: all true, matching VictoryConditions::default())
    pub victory_science: bool,
    pub victory_culture: bool,
    pub victory_religious: bool,
    pub victory_diplomatic: bool,
    pub victory_domination: bool,
    pub victory_score: bool,
    // Phase 2 Tactical Arena & Era setup knobs
    pub start_era: usize,
    pub tactics_cities: Option<u8>,
    pub tactics_production: Option<u32>,
    pub tactics_gold: Option<u32>,
    pub tactics_turns_per_tech: Option<u32>,
    pub tactics_fog: Option<bool>,
    pub tactics_flag: Option<bool>,
    pub tactics_heal: Option<bool>,
    pub tactics_era: Option<String>,
    pub tactics_unique_units: Option<bool>,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            players: 2,
            width: None,
            height: None,
            city_states: None,
            barbarians: true,
            map_script: "pangaea".to_string(),
            map_topology: "flat".to_string(),
            speed: "online".to_string(),
            turn_structure: "sequential".to_string(),
            difficulty: "prince".to_string(),
            opponent_ai: "stock".to_string(),
            rl_seat: 0,
            max_turns: None,
            civs: Vec::new(),
            randomize_civs: false,
            max_actions_per_turn: 256,
            include_action_features: true,
            victory_science: true,
            victory_culture: true,
            victory_religious: true,
            victory_diplomatic: true,
            victory_domination: true,
            victory_score: true,
            start_era: 0,
            tactics_cities: None,
            tactics_production: None,
            tactics_gold: None,
            tactics_turns_per_tech: None,
            tactics_fog: None,
            tactics_flag: None,
            tactics_heal: None,
            tactics_era: None,
            tactics_unique_units: None,
        }
    }
}

pub fn parse_tactics_era(spec: &str) -> Result<TacticsEra, String> {
    match spec {
        "start" => Ok(TacticsEra::Start),
        "random" => Ok(TacticsEra::Random),
        "ancient" => Ok(TacticsEra::Fixed(0)),
        "classical" => Ok(TacticsEra::Fixed(1)),
        "medieval" => Ok(TacticsEra::Fixed(2)),
        "renaissance" => Ok(TacticsEra::Fixed(3)),
        "industrial" => Ok(TacticsEra::Fixed(4)),
        "modern" => Ok(TacticsEra::Fixed(5)),
        "atomic" => Ok(TacticsEra::Fixed(6)),
        "information" => Ok(TacticsEra::Fixed(7)),
        "future" => Ok(TacticsEra::Fixed(8)),
        other => {
            if let Some(rest) = other.strip_prefix("fixed:") {
                let era = rest
                    .parse::<usize>()
                    .map_err(|_| format!("invalid tactics_era `{other}`"))?;
                Ok(TacticsEra::Fixed(era))
            } else if let Some(rest) = other.strip_prefix("pool:") {
                let mask = rest
                    .parse::<u16>()
                    .map_err(|_| format!("invalid tactics_era `{other}`"))?;
                Ok(TacticsEra::Pool(mask))
            } else {
                Err(format!(
                    "unknown tactics_era `{other}`; expected start, random, era name (ancient..future), fixed:<n>, or pool:<mask>"
                ))
            }
        }
    }
}

pub fn parse_map_script(name: &str) -> Result<MapScript, String> {
    match name {
        "land_only" => Ok(MapScript::LandOnly),
        "lakes" => Ok(MapScript::Lakes),
        "inland_sea" => Ok(MapScript::InlandSea),
        "tenins_ball" | "tennis_ball" => Ok(MapScript::TeninsBall),
        "grand_canals" => Ok(MapScript::GrandCanals),
        "grand_canals_2" => Ok(MapScript::GrandCanalsTwo),
        "pangaea" => Ok(MapScript::Pangaea),
        "earth" => Ok(MapScript::Earth),
        "true_start_earth" => Ok(MapScript::TrueStartEarth),
        "continents" => Ok(MapScript::Continents),
        "small_continents" => Ok(MapScript::SmallContinents),
        "fjords" => Ok(MapScript::Fjords),
        "islands" => Ok(MapScript::Islands),
        "water_world" => Ok(MapScript::WaterWorld),
        "battlefield" => Ok(MapScript::Battlefield),
        "tactics_planet" => Ok(MapScript::TacticsPlanet),
        "tactics_ocean" => Ok(MapScript::TacticsOcean),
        other => Err(format!("unknown map_script: {other}")),
    }
}

pub fn parse_speed(name: &str) -> Result<(GameSpeed, &'static str), String> {
    match name {
        "online" => Ok((GameSpeed::Online, "online")),
        "quick" => Ok((GameSpeed::Quick, "quick")),
        "standard" => Ok((GameSpeed::Standard, "standard")),
        "epic" => Ok((GameSpeed::Epic, "epic")),
        "marathon" => Ok((GameSpeed::Marathon, "marathon")),
        other => Err(format!("unknown speed: {other}")),
    }
}

pub fn build_ai_by_name(spec: &str, seed: u64) -> Result<Box<dyn Ai + Send>, String> {
    if let Ok((ai, _canonical)) = build_named(spec) {
        return Ok(ai);
    }
    match spec {
        "advanced" | "advanced_domination" | "advanced_evolved" | "advanced_v1" | "basic"
        | "random" | "evolved" | "strategic" | "strategic_deep" => Ok(builtin_send_ai(spec, seed)),
        other => Err(format!(
            "unknown AI spec `{other}`; expected strategy roster name (jack, stock, holy, siege, moonshot, tourist, swing, forward, wheels, oldguard) or builtin name (advanced, basic, random, ...)"
        )),
    }
}

pub fn build_game_options(cfg: &EnvConfig, seed: u64) -> Result<GameOptions, String> {
    if cfg.players < 2 {
        return Err("players must be >= 2".to_string());
    }
    if cfg.rl_seat >= cfg.players {
        return Err(format!(
            "rl_seat ({}) must be < players ({})",
            cfg.rl_seat, cfg.players
        ));
    }
    let map_size = MapSize::for_players(cfg.players);
    let width = cfg.width.unwrap_or(map_size.width);
    let height = cfg.height.unwrap_or(map_size.height);
    let city_states = cfg.city_states.unwrap_or(map_size.default_city_states);
    let (speed_enum, speed_id) = parse_speed(&cfg.speed)?;
    let max_turns = cfg.max_turns.unwrap_or_else(|| speed_enum.turn_limit());
    let map_script = parse_map_script(&cfg.map_script)?;
    let map_topology = MapTopology::from_id(&cfg.map_topology)
        .ok_or_else(|| format!("unknown map_topology: {}", cfg.map_topology))?;
    let turn_structure = turn_structure_from_id(&cfg.turn_structure)
        .ok_or_else(|| format!("unknown turn_structure: {}", cfg.turn_structure))?;

    let mut opts = GameOptions::new(cfg.players, width, height, seed, max_turns, city_states);
    opts.barbarians = cfg.barbarians;
    opts.victory_conditions = VictoryConditions {
        science: cfg.victory_science,
        culture: cfg.victory_culture,
        religious: cfg.victory_religious,
        diplomatic: cfg.victory_diplomatic,
        domination: cfg.victory_domination,
        score: cfg.victory_score,
    };
    opts.map_script = map_script;
    opts.map_topology = map_topology;
    opts.speed = speed_id.to_string();
    opts.turn_structure = turn_structure;
    opts.difficulty = cfg.difficulty.clone();
    // Critical: exempt the RL seat from AI handicaps so difficulty bonuses
    // (King..Deity) apply only to opponent AI seats, never the RL learner.
    let mut exempt = BTreeSet::new();
    exempt.insert(cfg.rl_seat);
    opts.handicap_exempt = exempt;
    opts.civs = cfg.civs.clone();
    opts.randomize_civs = cfg.randomize_civs;
    opts.start_era = cfg.start_era;
    let mut tactics = TacticsRules::default();
    if let Some(v) = cfg.tactics_cities {
        tactics.cities = v;
    }
    if let Some(v) = cfg.tactics_production {
        tactics.production = v;
    }
    if let Some(v) = cfg.tactics_gold {
        tactics.gold = v;
    }
    if let Some(v) = cfg.tactics_turns_per_tech {
        tactics.turns_per_tech = v;
    }
    if let Some(v) = cfg.tactics_fog {
        tactics.fog = v;
    }
    if let Some(v) = cfg.tactics_flag {
        tactics.flag = v;
    }
    if let Some(v) = cfg.tactics_heal {
        tactics.heal = v;
    }
    if let Some(v) = cfg.tactics_unique_units {
        tactics.unique_units = v;
    }
    if let Some(ref era_str) = cfg.tactics_era {
        tactics.era = parse_tactics_era(era_str)?;
    }
    if let Some(mt) = cfg.max_turns {
        tactics.turn_limit = mt;
    }
    opts.tactics = tactics.for_script(map_script);
    Ok(opts)
}

pub fn build_seat_ais(
    g: &Game,
    cfg: &EnvConfig,
    seed: u64,
    rl_seat_ai_override: Option<&str>,
) -> Result<Vec<Box<dyn Ai + Send>>, String> {
    let mut ais: Vec<Box<dyn Ai + Send>> = Vec::with_capacity(g.players.len());
    for (pid, _p) in g.players.iter().enumerate() {
        let seat_seed = seed ^ 0x524C_4556_414C_0000u64 ^ (pid as u64);
        if pid >= cfg.players {
            ais.push(Box::new(BasicAi::new()));
        } else if pid == cfg.rl_seat {
            let spec = rl_seat_ai_override.unwrap_or("basic");
            ais.push(build_ai_by_name(spec, seat_seed)?);
        } else {
            ais.push(build_ai_by_name(&cfg.opponent_ai, seat_seed)?);
        }
    }
    Ok(ais)
}

/// Extract fog-honest capital/city position for a player if explored by `viewer_pid`.
fn player_explored_city_pos(g: &Game, viewer_pid: usize, target_player: usize) -> Option<Pos> {
    let explored = &g.players[viewer_pid].explored;
    let mut best: Option<(bool, u32, Pos)> = None;
    for c in g.cities.values() {
        if c.owner == target_player && explored.contains(&c.pos) {
            let cand = (c.is_capital, c.id, c.pos);
            match best {
                None => best = Some(cand),
                Some((is_cap, cid, _)) => {
                    if (cand.0 && !is_cap) || (cand.0 == is_cap && cand.1 < cid) {
                        best = Some(cand);
                    }
                }
            }
        }
    }
    best.map(|(_, _, p)| p)
}

fn player_civ_tag(g: &Game, target_player: usize) -> &str {
    g.players
        .get(target_player)
        .map(|p| p.civ.as_str())
        .unwrap_or("unknown")
}

/// Canonical, entity-ID-free and position-free choice token for ANY `Action`.
/// Exhaustive match so no `Action` variant can ever be silently dropped.
pub fn action_choice_token(g: &Game, action: &Action) -> String {
    match action {
        Action::Produce { item, .. } => match item {
            Item::Unit { unit } => format!("produce:unit:{}", unit.as_str()),
            Item::Formation { unit, formation } => {
                format!("produce:formation:{}:{}", unit.as_str(), formation)
            }
            Item::Building { building } => format!("produce:building:{}", building.as_str()),
            Item::District { district, .. } => format!("produce:district:{}", district.as_str()),
            Item::Wonder { wonder, .. } => format!("produce:wonder:{}", wonder.as_str()),
            Item::Repair { repair, .. } => format!("produce:repair:{}", repair.as_str()),
            Item::Project { project } => format!("produce:project:{}", project.as_str()),
            Item::Product { product } => format!("produce:product:{}", product.as_str()),
        },
        Action::Buy {
            unit,
            formation,
            currency,
            ..
        } => format!("buy:{}:{}:{}", currency, unit.as_str(), formation),
        Action::BuyBuilding {
            building, currency, ..
        } => format!("buy_building:{}:{}", currency, building.as_str()),
        Action::BuyDistrict {
            district, currency, ..
        } => format!("buy_district:{}:{}", currency, district.as_str()),
        Action::Improve { improvement, .. } => format!("improve:{}", improvement.as_str()),
        Action::MoveProduct { product, .. } => format!("move_product:{}", product.as_str()),
        Action::Research { tech } => format!("research:{}", tech.as_str()),
        Action::Civic { civic } => format!("civic:{}", civic.as_str()),
        Action::Government { government } => format!("government:{}", government.as_str()),
        Action::SlotPolicy { policy } => format!("slot_policy:{}", policy.as_str()),
        Action::UnslotPolicy { policy } => format!("unslot_policy:{}", policy.as_str()),
        Action::Promote { promotion, .. } => format!("promote:{}", promotion.as_str()),
        Action::Upgrade { to, .. } => format!("upgrade:{}", to),
        Action::SpyMission { mission, .. } => format!("spy_mission:{}", mission),
        Action::PromoteSpy { promotion, .. } => format!("promote_spy:{}", promotion.as_str()),
        Action::ChooseDedication { dedication } => format!("dedication:{}", dedication.as_str()),
        Action::RecruitGreatPerson { kind } => format!("recruit_gp:{}", kind),
        Action::PatronizeGreatPerson { kind, currency } => {
            format!("patronize_gp:{}:{}", currency, kind)
        }
        Action::ChoosePantheon { belief } => format!("pantheon:{}", belief.as_str()),
        Action::ChooseSecretSociety { society } => format!("society:{}", society.as_str()),
        Action::AppointGovernor { governor, .. } => format!("appoint_gov:{}", governor.as_str()),
        Action::ReassignGovernor { governor, .. } => format!("reassign_gov:{}", governor.as_str()),
        Action::PromoteGovernor {
            governor,
            promotion,
        } => format!("promote_gov:{}:{}", governor.as_str(), promotion.as_str()),
        Action::FoundReligion { follower, founder } => {
            format!("religion:{}:{}", follower.as_str(), founder.as_str())
        }
        Action::EvangelizeBelief { belief, .. } => format!("evangelize:{}", belief.as_str()),
        Action::WmdStrike { thermonuclear, .. } => {
            if *thermonuclear {
                "wmd:thermo".to_string()
            } else {
                "wmd:nuke".to_string()
            }
        }
        Action::AimMassDriver { ore, .. } => format!("mass_driver:{}", ore.as_str()),
        Action::CongressVote {
            resolution,
            choice,
            votes,
        } => format!("congress:{}:{}:{}", resolution.as_str(), choice, votes),
        Action::SendEnvoy { player } => format!("envoy:{}", player_civ_tag(g, *player)),
        Action::LevyMilitary { player } => format!("levy:{}", player_civ_tag(g, *player)),
        Action::DeclareWar { player } => format!("declare_war:{}", player_civ_tag(g, *player)),
        Action::DeclareWarWithCasusBelli {
            player,
            casus_belli,
        } => format!("war_cb:{}:{}", player_civ_tag(g, *player), casus_belli),
        Action::MakePeace { player } => format!("make_peace:{}", player_civ_tag(g, *player)),
        Action::Denounce { player } => format!("denounce:{}", player_civ_tag(g, *player)),
        Action::SendDelegation { player } => format!("delegation:{}", player_civ_tag(g, *player)),
        Action::SendEmbassy { player } => format!("embassy:{}", player_civ_tag(g, *player)),
        Action::ProposeDefensivePact { player } => {
            format!("defensive_pact:{}", player_civ_tag(g, *player))
        }
        Action::ProposeJointWar { player, target } => format!(
            "joint_war:{}:{}",
            player_civ_tag(g, *player),
            player_civ_tag(g, *target)
        ),
        Action::RequestPromise { player, promise } => {
            format!("promise:{}:{}", player_civ_tag(g, *player), promise)
        }
        Action::DemandGold { player, gold } => {
            format!("demand_gold:{}:{}", player_civ_tag(g, *player), (*gold as i64))
        }
        Action::ProposeDeal {
            player,
            give_gold,
            request_gold,
            open_borders,
            friendship,
            peace,
            alliance,
        } => format!(
            "deal:{}:g{}:r{}:ob{}:fr{}:p{}:al{}",
            player_civ_tag(g, *player),
            (*give_gold as i64),
            (*request_gold as i64),
            *open_borders as u8,
            *friendship as u8,
            *peace as u8,
            alliance.as_deref().unwrap_or("")
        ),
        Action::Trade {
            player,
            offer,
            request,
        } => format!(
            "trade:{}:{:?}:{:?}",
            player_civ_tag(g, *player),
            offer,
            request
        ),
        Action::AcceptDeal { deal } => format!("accept_deal:{}", deal % 16),
        Action::RejectDeal { deal } => format!("reject_deal:{}", deal % 16),
        // Spatial / entity-only actions (no choice payload)
        Action::Move { .. }
        | Action::MoveTo { .. }
        | Action::Swap { .. }
        | Action::Attack { .. }
        | Action::Ranged { .. }
        | Action::FoundCity { .. }
        | Action::FoundCorporation { .. }
        | Action::ContributeProject { .. }
        | Action::ContributeDistrict { .. }
        | Action::PerformConcert { .. }
        | Action::UpgradeUnit { .. }
        | Action::DisbandUnit { .. }
        | Action::Pillage { .. }
        | Action::RepairImprovement { .. }
        | Action::CoastalRaid { .. }
        | Action::AirRebase { .. }
        | Action::AirStrike { .. }
        | Action::AirPillage { .. }
        | Action::PriorityTarget { .. }
        | Action::AirPatrol { .. }
        | Action::BuyPlot { .. }
        | Action::AssignSpy { .. }
        | Action::Fortify { .. }
        | Action::CombineUnits { .. }
        | Action::LinkUnits { .. }
        | Action::UnlinkUnits { .. }
        | Action::TradeRoute { .. }
        | Action::AssignGovernor { .. }
        | Action::Spread { .. }
        | Action::TheologicalAttack { .. }
        | Action::CondemnHeretic { .. }
        | Action::HealReligious { .. }
        | Action::RemoveHeresy { .. }
        | Action::LaunchInquisition { .. }
        | Action::ConvertBarbarians { .. }
        | Action::CityStrike { .. }
        | Action::MassDriverStrike { .. }
        | Action::BuildRailroad { .. }
        | Action::EncampmentStrike { .. }
        | Action::DistrictStrike { .. }
        | Action::KeepCity { .. }
        | Action::RazeCity { .. }
        | Action::LiberateCity { .. }
        | Action::EndTurn => String::new(),
    }
}

/// Cheap per-candidate numeric choice extras:
/// `[cost_norm, turns_norm, is_civilian_unit, is_military_unit, is_district, is_building, is_wonder, is_project_or_repair]`.
fn action_choice_extras(
    g: &Game,
    pid: usize,
    sci_pt: f64,
    cul_pt: f64,
    action: &Action,
) -> [f32; CHOICE_EXTRA_DIM] {
    let mut out = [0.0f32; CHOICE_EXTRA_DIM];
    match action {
        Action::Produce { city, item } => {
            let cost = g.item_cost_for_city(pid, *city, item).max(0.0);
            let mult = g.item_prod_mult(pid, *city, Some(item)).max(0.1);
            let prod_rate = (g.city_yields(*city).production * mult).max(0.5);
            out[0] = (cost as f32 / 500.0).clamp(0.0, 2.0);
            out[1] = ((cost / prod_rate) as f32 / 30.0).clamp(0.0, 2.0);
            match item {
                Item::Unit { unit } => {
                    let is_civ = g
                        .rules
                        .units
                        .get(unit.as_str())
                        .is_some_and(|s| !matches!(s.class.as_str(), "military" | "support" | "religious"));
                    if is_civ {
                        out[2] = 1.0;
                    } else {
                        out[3] = 1.0;
                    }
                }
                Item::Formation { .. } => out[3] = 1.0,
                Item::District { .. } => out[4] = 1.0,
                Item::Building { .. } => out[5] = 1.0,
                Item::Wonder { .. } => out[6] = 1.0,
                Item::Project { .. } | Item::Product { .. } | Item::Repair { .. } => out[7] = 1.0,
            }
        }
        Action::Buy {
            unit,
            formation,
            currency,
            ..
        } => {
            let base_cost = g.rules.units.get(unit.as_str()).map_or(0.0, |u| u.cost);
            let fmult = match formation {
                1 => 2.0,
                2 => 3.0,
                _ => 1.0,
            };
            let mult = if currency == "faith" { 2.0 } else { 4.0 };
            let cost = g.game_speed.scale(base_cost) * fmult * mult;
            out[0] = (cost as f32 / 1000.0).clamp(0.0, 2.0);
            let is_civ = g
                .rules
                .units
                .get(unit.as_str())
                .is_some_and(|s| !matches!(s.class.as_str(), "military" | "support" | "religious"));
            if is_civ {
                out[2] = 1.0;
            } else {
                out[3] = 1.0;
            }
        }
        Action::BuyBuilding {
            building, currency, ..
        } => {
            let base_cost = g
                .rules
                .buildings
                .get(building.as_str())
                .map_or(0.0, |b| b.cost);
            let mult = if currency == "faith" { 2.0 } else { 4.0 };
            let cost = g.game_speed.scale(base_cost) * mult;
            out[0] = (cost as f32 / 1000.0).clamp(0.0, 2.0);
            out[5] = 1.0;
        }
        Action::BuyDistrict {
            district, currency, ..
        } => {
            let base_cost = g
                .rules
                .districts
                .get(district.as_str())
                .map_or(0.0, |d| d.cost);
            let mult = if currency == "faith" { 2.0 } else { 4.0 };
            let cost = g.game_speed.scale(base_cost) * mult;
            out[0] = (cost as f32 / 1000.0).clamp(0.0, 2.0);
            out[4] = 1.0;
        }
        Action::Research { tech } => {
            let cost = g.tech_cost(tech.as_str()).max(0.0);
            out[0] = (cost as f32 / 500.0).clamp(0.0, 2.0);
            out[1] = ((cost / sci_pt.max(1.0)) as f32 / 30.0).clamp(0.0, 2.0);
        }
        Action::Civic { civic } => {
            let cost = g.civic_cost(civic.as_str()).max(0.0);
            out[0] = (cost as f32 / 500.0).clamp(0.0, 2.0);
            out[1] = ((cost / cul_pt.max(1.0)) as f32 / 30.0).clamp(0.0, 2.0);
        }
        _ => {}
    }
    out
}

/// Extract hierarchical entity metadata and optional target hex from any `Action`,
/// resolving city/unit/player target positions from `g` so trade routes, spies,
/// district placements, swaps, and envoys are spatially grounded and distinct.
pub fn classify_action_in_world(g: &Game, pid: usize, action: &Action) -> (i8, i64, (i32, i32)) {
    let (et, eid, base_tgt) = classify_action(action);
    if base_tgt != (-1, -1) {
        return (et, eid, base_tgt);
    }
    let resolved = match action {
        Action::Produce { item, .. } => match item {
            Item::District { pos, .. } | Item::Wonder { pos, .. } | Item::Repair { pos, .. } => {
                Some(*pos)
            }
            _ => None,
        },
        Action::TradeRoute { city, .. }
        | Action::AssignSpy { city, .. }
        | Action::ContributeProject { city, .. }
        | Action::ContributeDistrict { city, .. } => g.cities.get(city).map(|c| c.pos),
        Action::MoveProduct { to, .. } => g.cities.get(to).map(|c| c.pos),
        Action::Swap { other, .. } => g.units.get(other).map(|u| u.pos),
        Action::CombineUnits { with, .. } | Action::LinkUnits { with, .. } => {
            g.units.get(with).map(|u| u.pos)
        }
        Action::CondemnHeretic { target_unit, .. } => g.units.get(target_unit).map(|u| u.pos),
        Action::SendEnvoy { player }
        | Action::LevyMilitary { player }
        | Action::DeclareWar { player }
        | Action::DeclareWarWithCasusBelli { player, .. }
        | Action::MakePeace { player }
        | Action::Denounce { player }
        | Action::SendDelegation { player }
        | Action::SendEmbassy { player }
        | Action::ProposeDefensivePact { player }
        | Action::ProposeJointWar { player, .. }
        | Action::RequestPromise { player, .. }
        | Action::DemandGold { player, .. }
        | Action::ProposeDeal { player, .. }
        | Action::Trade { player, .. } => player_explored_city_pos(g, pid, *player),
        _ => None,
    };
    (et, eid, resolved.unwrap_or((-1, -1)))
}

/// Extract hierarchical entity metadata and optional target hex from any `Action`.
pub fn classify_action(action: &Action) -> (i8, i64, (i32, i32)) {
    if let Some(uid) = acting_unit(action) {
        let target = action_target_pos(action).unwrap_or((-1, -1));
        return (ENTITY_UNIT, uid as i64, target);
    }
    match action {
        Action::ContributeProject { unit, .. }
        | Action::ContributeDistrict { unit, .. }
        | Action::CombineUnits { unit, .. }
        | Action::LinkUnits { unit, .. }
        | Action::UnlinkUnits { unit }
        | Action::TradeRoute { unit, .. }
        | Action::TheologicalAttack { unit, .. }
        | Action::CondemnHeretic { unit, .. }
        | Action::HealReligious { unit }
        | Action::RemoveHeresy { unit }
        | Action::LaunchInquisition { unit }
        | Action::EvangelizeBelief { unit, .. }
        | Action::ConvertBarbarians { unit }
        | Action::BuildRailroad { unit } => (
            ENTITY_UNIT,
            *unit as i64,
            action_target_pos(action).unwrap_or((-1, -1)),
        ),
        Action::AssignSpy { spy, .. }
        | Action::SpyMission { spy, .. }
        | Action::PromoteSpy { spy, .. } => (
            ENTITY_UNIT,
            *spy as i64,
            action_target_pos(action).unwrap_or((-1, -1)),
        ),
        Action::Produce { city, .. }
        | Action::Buy { city, .. }
        | Action::BuyBuilding { city, .. }
        | Action::BuyDistrict { city, .. }
        | Action::BuyPlot { city, .. }
        | Action::CityStrike { city, .. }
        | Action::WmdStrike { city, .. }
        | Action::EncampmentStrike { city, .. }
        | Action::DistrictStrike { city, .. }
        | Action::KeepCity { city }
        | Action::RazeCity { city }
        | Action::LiberateCity { city }
        | Action::AssignGovernor { city }
        | Action::AppointGovernor { city, .. }
        | Action::ReassignGovernor { city, .. } => (
            ENTITY_CITY,
            *city as i64,
            action_target_pos(action).unwrap_or((-1, -1)),
        ),
        Action::MoveProduct { from, .. } => (ENTITY_CITY, *from as i64, (-1, -1)),
        _ => (
            ENTITY_CIVILIZATION,
            -1,
            action_target_pos(action).unwrap_or((-1, -1)),
        ),
    }
}

fn action_target_pos(action: &Action) -> Option<Pos> {
    match action {
        Action::Move { to, .. }
        | Action::MoveTo { to, .. }
        | Action::AirRebase { to, .. }
        | Action::AirPatrol { to, .. } => Some(*to),
        Action::Attack { target, .. }
        | Action::Ranged { target, .. }
        | Action::CoastalRaid { target, .. }
        | Action::AirStrike { target, .. }
        | Action::AirPillage { target, .. }
        | Action::PriorityTarget { target, .. }
        | Action::SpyMission { target, .. }
        | Action::TheologicalAttack { target, .. }
        | Action::CityStrike { target, .. }
        | Action::WmdStrike { target, .. }
        | Action::MassDriverStrike { target }
        | Action::EncampmentStrike { target, .. }
        | Action::DistrictStrike { target, .. } => Some(*target),
        Action::FoundCorporation { pos }
        | Action::BuyDistrict { pos, .. }
        | Action::BuyPlot { pos, .. } => Some(*pos),
        Action::AimMassDriver { site, .. } => Some(*site),
        _ => None,
    }
}

/// Fog-honest spatial + global + own-entity observation snapshot.
#[derive(Clone, Debug)]
pub struct ObservationData {
    pub width: usize,
    pub height: usize,
    pub num_planes: usize,
    pub planes: Vec<f32>,
    pub global: Vec<f32>,
    pub unit_ids: Vec<i64>,
    pub unit_features: Vec<f32>,
    pub city_ids: Vec<i64>,
    pub city_features: Vec<f32>,
    pub turn: u32,
    pub seat: usize,
    pub score: i64,
    pub alive: bool,
    pub done: bool,
    pub wraps_east_west: bool,
}

/// Encoded legal action set for the current decision point.
#[derive(Clone, Debug)]
pub struct LegalActionsData {
    pub count: usize,
    pub kinds: Vec<i32>,
    pub kind_mask: Vec<bool>,
    pub features: Vec<f32>,
    pub has_features: bool,
    pub entity_types: Vec<i8>,
    pub entity_ids: Vec<i64>,
    pub targets: Vec<i32>,
    pub choice_ids: Vec<i32>,
    pub choice_extras: Vec<f32>,
    pub choice_tokens: Option<Vec<String>>,
    pub end_turn_idx: i32,
}

/// Extract exact authoritative `(science_pt, culture_pt, cities)` paid for `pid` at
/// `target_turn` from `Game::chronicle.turn_stats` (recorded on `PlanningRole::Off`).
/// Returns `(0.0, 0.0, 0)` if the civilization was eliminated before `target_turn`
/// or the game has not yet reached `target_turn`. If the game finished early while
/// `pid` was still alive, uses `pid`'s last recorded turn `<= target_turn`.
pub fn sim_stats_at_turn(g: &Game, pid: usize, target_turn: u32) -> (f32, f32, u16) {
    let p_u16 = pid as u16;
    if let Some(row) = g
        .chronicle
        .turn_stats
        .iter()
        .find(|r| r.player == p_u16 && r.turn == target_turn)
    {
        return (row.science, row.culture, row.cities);
    }
    if !g.players[pid].alive {
        return (0.0, 0.0, 0);
    }
    if g.is_finished() || g.reported_turn() >= target_turn {
        if let Some(row) = g
            .chronicle
            .turn_stats
            .iter()
            .rev()
            .find(|r| r.player == p_u16 && r.turn <= target_turn)
        {
            return (row.science, row.culture, row.cities);
        }
    }
    (0.0, 0.0, 0)
}

/// Summary info returned by `step()`.
#[derive(Clone, Debug)]
pub struct StepInfo {
    pub turn: u32,
    pub done: bool,
    pub terminated: bool,
    pub truncated: bool,
    pub winner: Option<usize>,
    pub victory_type: Option<String>,
    pub rl_won: bool,
    pub rl_alive: bool,
    pub score: i64,
    pub score_delta: i64,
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
    pub settlers_built: u32,
    pub settlers_built_t50: u32,
    pub actions_this_turn: usize,
    pub total_actions: u64,
    pub rejected_actions: u64,
    pub last_rejected_error: Option<String>,
    pub sim_planned: u64,
    pub sim_applied: u64,
    pub sim_dropped: u64,
    pub sim_forced: u64,
    pub sim_unit_conflicts: u64,
    pub sim_aborted: bool,
}

#[derive(Clone, Debug)]
pub struct StepOutcome {
    pub obs: ObservationData,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub info: StepInfo,
}

/// Active simultaneous-turn planning state for one cycle while the RL agent
/// selects actions against its private `PlanningRole::Seat` snapshot.
struct ActiveSimCycle {
    cycle_turn: u32,
    opened: (u32, usize),
    rl_world: Game,
    rl_unit_snapshot: Vec<(u32, Pos, i32)>,
    rl_actions: Vec<Action>,
    other_seats: Vec<(usize, Game)>,
}

/// Single deterministic CIVVIS RL environment.
pub struct CivvisEnvCore {
    pub cfg: EnvConfig,
    pub seed: u64,
    pub game: Game,
    ais: Vec<Box<dyn Ai + Send>>,
    cached_actions: Vec<Action>,
    actions_valid: bool,
    actions_this_turn: usize,
    total_actions: u64,
    rejected_actions: u64,
    last_rejected_error: Option<String>,
    prev_score: i64,
    truncated: bool,
    seen_settler_ids: BTreeSet<u32>,
    settlers_built: u32,
    settlers_built_t50: u32,
    sim_census: SimultaneousCensus,
    active_sim: Option<ActiveSimCycle>,
}

impl CivvisEnvCore {
    pub fn new(cfg: EnvConfig, seed: u64) -> Result<Self, String> {
        let mut env = Self::build_fresh(cfg, seed)?;
        env.prepare_for_rl_decision();
        Ok(env)
    }

    fn build_fresh(cfg: EnvConfig, seed: u64) -> Result<Self, String> {
        let opts = build_game_options(&cfg, seed)?;
        let mut game = Game::new_with(opts);
        let ais = build_seat_ais(&game, &cfg, seed, None)?;
        let needs_fog_memory = ais.iter().enumerate().any(|(pid, ai)| {
            pid != cfg.rl_seat && ai.uses_player_observation()
        });
        game.set_fog_memory(needs_fog_memory);
        game.set_war_ledger(false);
        let prev_score = game.score(cfg.rl_seat);
        let seen_settler_ids: BTreeSet<u32> = game
            .units
            .values()
            .filter(|u| u.owner == cfg.rl_seat && u.kind.as_str() == "settler")
            .map(|u| u.id)
            .collect();
        Ok(Self {
            cfg,
            seed,
            game,
            ais,
            cached_actions: Vec::new(),
            actions_valid: false,
            actions_this_turn: 0,
            total_actions: 0,
            rejected_actions: 0,
            last_rejected_error: None,
            prev_score,
            truncated: false,
            seen_settler_ids,
            settlers_built: 0,
            settlers_built_t50: 0,
            sim_census: SimultaneousCensus::default(),
            active_sim: None,
        })
    }

    /// Deterministically reset to `seed` (or reuse `self.seed` if `None`).
    pub fn reset(&mut self, seed: Option<u64>) -> Result<ObservationData, String> {
        let next_seed = seed.unwrap_or(self.seed);
        let mut fresh = Self::build_fresh(self.cfg.clone(), next_seed)?;
        fresh.prepare_for_rl_decision();
        *self = fresh;
        Ok(self.observe())
    }

    fn active_world(&self) -> &Game {
        if let Some(sim) = &self.active_sim {
            &sim.rl_world
        } else {
            &self.game
        }
    }

    fn is_over_turn_cap(&self) -> bool {
        self.game.turn > self.game.max_turns
    }

    pub fn is_done(&self) -> bool {
        self.game.is_finished()
            || !self.game.players[self.cfg.rl_seat].alive
            || self.truncated
            || self.sim_census.aborted
    }

    /// Advance non-RL seats (or prepare the next simultaneous cycle) so the
    /// environment is positioned cleanly at an RL decision or terminal state.
    fn prepare_for_rl_decision(&mut self) {
        self.actions_valid = false;
        self.cached_actions.clear();
        self.actions_this_turn = 0;

        if self.is_done() {
            return;
        }

        match self.game.turn_structure {
            TurnStructure::Sequential => {
                self.advance_sequential_to_rl();
            }
            TurnStructure::Simultaneous => {
                self.prepare_simultaneous_cycle();
            }
        }
    }

    fn advance_sequential_to_rl(&mut self) {
        let rl_seat = self.cfg.rl_seat;
        let max_guard = self.game.players.len().saturating_mul(4) + 16;
        let mut guard = 0usize;
        while !self.game.is_finished()
            && self.game.players[rl_seat].alive
            && !self.is_over_turn_cap()
            && self.game.current != rl_seat
        {
            guard += 1;
            if guard > max_guard {
                self.truncated = true;
                break;
            }
            let pid = self.game.current;
            self.ais[pid].take_turn(&mut self.game, pid);
            if self.game.current == pid && !self.game.is_finished() {
                // Force-resolve mandatory prompts (e.g. captured city fate) if AI left any.
                let mut closed = false;
                for _ in 0..64 {
                    if self.game.apply(pid, &Action::EndTurn).is_ok() || self.game.is_finished() {
                        closed = true;
                        break;
                    }
                    let next_mandatory = self
                        .game
                        .legal_actions(pid)
                        .into_iter()
                        .find(|a| !matches!(a, Action::EndTurn));
                    if let Some(act) = next_mandatory {
                        if self.game.apply(pid, &act).is_err() {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if !closed {
                    self.truncated = true;
                    break;
                }
            }
        }
        if !self.game.is_finished() && self.is_over_turn_cap() {
            self.game.finish_at_turn_limit();
            if !self.game.is_finished() {
                self.truncated = true;
            }
        }
    }

    fn prepare_simultaneous_cycle(&mut self) {
        self.active_sim = None;
        let rl_seat = self.cfg.rl_seat;
        loop {
            if self.game.is_finished()
                || !self.game.players[rl_seat].alive
                || self.sim_census.aborted
            {
                return;
            }
            if self.is_over_turn_cap() {
                self.game.finish_at_turn_limit();
                if !self.game.is_finished() {
                    self.truncated = true;
                }
                return;
            }
            let PreparedCycle {
                cycle_turn,
                opened,
                seats,
            } = prepare_cycle(&self.game);
            let mut rl_world_opt: Option<Game> = None;
            let mut other_seats: Vec<(usize, Game)> = Vec::with_capacity(seats.len());
            for (seat, world) in seats {
                if seat == rl_seat {
                    rl_world_opt = Some(world);
                } else {
                    other_seats.push((seat, world));
                }
            }
            if let Some(rl_world) = rl_world_opt {
                // Record a lightweight unit snapshot via Game::units::snapshot.
                let rl_unit_snapshot = rl_world
                    .units
                    .values()
                    .map(|u| (u.id, u.pos, u.hp))
                    .collect();
                self.active_sim = Some(ActiveSimCycle {
                    cycle_turn,
                    opened,
                    rl_world,
                    rl_unit_snapshot,
                    rl_actions: Vec::new(),
                    other_seats,
                });
                return;
            } else {
                // RL seat was not reached by cursor this cycle; commit AI seats and loop.
                let planned: Vec<(usize, Vec<Action>, UnitDelta)> = other_seats
                    .into_iter()
                    .map(|(seat, world)| {
                        let (actions, delta) = plan_prepared_seat(self.ais[seat].as_mut(), seat, world);
                        (seat, actions, delta)
                    })
                    .collect();
                let ok = commit_cycle(
                    &mut self.game,
                    cycle_turn,
                    opened,
                    planned,
                    &mut self.sim_census,
                );
                if !ok {
                    return;
                }
            }
        }
    }

    /// Build fog-honest spatial (33 planes) + global (52 scalars) + entity observations for the RL seat.
    pub fn observe(&self) -> ObservationData {
        let g = self.active_world();
        let pid = self.cfg.rl_seat;
        let tensor = obs_tensor(g, pid);
        let w = tensor.width as usize;
        let h = tensor.height as usize;
        let area = w * h;

        // Append 8 extra fog-honest spatial planes onto the 25 base planes (33 total).
        let (vis, explored) = visibility(g, pid);
        let mut planes = Vec::with_capacity(TOTAL_PLANES * area);
        planes.extend_from_slice(&tensor.data);
        let base_extra = planes.len();
        planes.resize(TOTAL_PLANES * area, 0.0f32);

        let tile_at = |p: Pos| -> Option<&civvis::world::Tile> {
            if vis.contains(&p) {
                g.map.get(p)
            } else {
                g.players[pid]
                    .remembered_tiles
                    .get(&p)
                    .map(|m| &m.tile)
                    .or_else(|| g.map.get(p))
            }
        };

        for pos in &explored {
            let Some(tile) = tile_at(*pos) else {
                continue;
            };
            let canon = hex::canon(*pos, g.map.width);
            let (col, row) = hex::axial_to_offset(canon.0, canon.1);
            if col < 0 || row < 0 || (col as usize) >= w || (row as usize) >= h {
                continue;
            }
            let cell = row as usize * w + col as usize;

            // Redact unrevealed resources & pillaged improvements so yields never leak fog/tech.
            let mut redacted = tile.clone();
            if redacted
                .resource
                .as_deref()
                .is_some_and(|res| !g.resource_visible_to(pid, res))
            {
                redacted.resource = None;
            }
            if redacted.pillaged {
                redacted.improvement = None;
            }
            let ty = g.rules.worked_tile_yields(&redacted);
            planes[base_extra + 0 * area + cell] = (ty.food as f32 / 8.0).clamp(0.0, 1.0);
            planes[base_extra + 1 * area + cell] = (ty.production as f32 / 8.0).clamp(0.0, 1.0);
            planes[base_extra + 2 * area + cell] = (ty.gold as f32 / 10.0).clamp(0.0, 1.0);
            planes[base_extra + 3 * area + cell] = (ty.science as f32 / 8.0).clamp(0.0, 1.0);
            planes[base_extra + 4 * area + cell] = (ty.culture as f32 / 8.0).clamp(0.0, 1.0);

            let fresh = tile.has_river()
                || g.nbrs(*pos).into_iter().any(|n| {
                    explored.contains(&n)
                        && tile_at(n).is_some_and(|t| {
                            t.terrain == "lake" || t.feature.as_deref() == Some("oasis")
                        })
                });
            if fresh {
                planes[base_extra + 5 * area + cell] = 1.0;
            }
            if !g.rules.is_water(tile)
                && g.nbrs(*pos).into_iter().any(|n| {
                    explored.contains(&n)
                        && tile_at(n)
                            .is_some_and(|t| matches!(t.terrain.as_str(), "coast" | "ocean"))
                })
            {
                planes[base_extra + 6 * area + cell] = 1.0;
            }
            if g.rules.is_passable(tile) {
                planes[base_extra + 7 * area + cell] = 1.0;
            }
        }

        // Append 9 extra empire global scalars (43 + 9 = 52 total).
        let p = &g.players[pid];
        let mut global = Vec::with_capacity(GLOBAL_DIM);
        global.extend_from_slice(&tensor.global);
        let has_active_research = if p.research.is_some() { 1.0 } else { 0.0 };
        let has_active_civic = if p.civic.is_some() { 1.0 } else { 0.0 };
        let research_pct = p
            .research
            .as_deref()
            .map_or(0.0, |t| (p.research_progress / g.tech_cost(t).max(1.0)) as f32)
            .clamp(0.0, 1.0);
        let civic_pct = p
            .civic
            .as_deref()
            .map_or(0.0, |c| (p.civic_progress / g.civic_cost(c).max(1.0)) as f32)
            .clamp(0.0, 1.0);
        let era_score_norm = (p.era_score as f32 / 25.0).clamp(0.0, 4.0);
        let settler_count = (g
            .units
            .values()
            .filter(|u| u.owner == pid && u.kind.as_str() == "settler")
            .count() as f32
            / 5.0)
            .clamp(0.0, 2.0);
        let builder_count = (g
            .units
            .values()
            .filter(|u| u.owner == pid && u.kind.as_str() == "builder")
            .count() as f32
            / 8.0)
            .clamp(0.0, 2.0);
        let active_war_count = (g
            .players
            .iter()
            .filter(|o| o.id != pid && o.alive && o.id < self.cfg.players && g.is_at_war(pid, o.id))
            .count() as f32
            / 7.0)
            .clamp(0.0, 1.0);
        let city_idle_count = (g
            .cities
            .values()
            .filter(|c| c.owner == pid && c.queue.is_empty())
            .count() as f32
            / 12.0)
            .clamp(0.0, 2.0);
        global.extend_from_slice(&[
            has_active_research,
            has_active_civic,
            research_pct,
            civic_pct,
            era_score_norm,
            settler_count,
            builder_count,
            active_war_count,
            city_idle_count,
        ]);

        // Own units (sorted by id for strict determinism) — 14 features/unit
        let mut units: Vec<_> = g.units.values().filter(|u| u.owner == pid).collect();
        units.sort_by_key(|u| u.id);
        let mut unit_ids = Vec::with_capacity(units.len());
        let mut unit_features = Vec::with_capacity(units.len() * UNIT_FEATURE_DIM);
        for u in units {
            let canon = hex::canon(u.pos, g.map.width);
            let (col, row) = hex::axial_to_offset(canon.0, canon.1);
            let spec = g.rules.units.get(&u.kind);
            let max_moves = spec.map_or(2.0, |s| s.moves.max(1.0));
            let range = spec.map_or(0, |s| s.range);
            let is_mil = spec.map_or(false, |s| s.strength > 0.0 || s.ranged_strength > 0.0);
            let is_settler = if u.kind.as_str() == "settler" { 1.0 } else { 0.0 };
            let is_builder = if u.kind.as_str() == "builder" { 1.0 } else { 0.0 };
            let is_ranged = if spec.is_some_and(|s| s.has_ranged_attack() && !s.siege) {
                1.0
            } else {
                0.0
            };
            let is_siege = if spec.is_some_and(|s| s.siege) { 1.0 } else { 0.0 };
            let strength = g.unit_strength(u, false);
            unit_ids.push(u.id as i64);
            unit_features.extend_from_slice(&[
                col as f32 / w.max(1) as f32,
                row as f32 / h.max(1) as f32,
                (u.hp as f32 / 100.0).clamp(0.0, 1.0),
                (u.moves_left as f32 / max_moves as f32).clamp(0.0, 2.0),
                (strength as f32 / 100.0).clamp(0.0, 2.0),
                (range as f32 / 4.0).clamp(0.0, 1.0),
                if is_mil { 1.0 } else { 0.0 },
                if u.acted { 0.0 } else { 1.0 },
                (u.charges as f32 / 6.0).clamp(0.0, 1.0),
                (u.level as f32 / 5.0).clamp(0.0, 1.0),
                is_settler,
                is_builder,
                is_ranged,
                is_siege,
            ]);
        }

        // Own cities (sorted by id for strict determinism) — 15 features/city
        let mut cities: Vec<_> = g.cities.values().filter(|c| c.owner == pid).collect();
        cities.sort_by_key(|c| c.id);
        let mut city_ids = Vec::with_capacity(cities.len());
        let mut city_features = Vec::with_capacity(cities.len() * CITY_FEATURE_DIM);
        for c in cities {
            let canon = hex::canon(c.pos, g.map.width);
            let (col, row) = hex::axial_to_offset(canon.0, canon.1);
            let strength = g.city_strength(c.id);
            let (build_pct, eta_norm) = if let Some(item) = c.queue.first() {
                let cost = g.item_cost_for_city(pid, c.id, item).max(1.0);
                let pct = (c.production / cost) as f32;
                let rem = (cost - c.production).max(0.0);
                let mult = g.item_prod_mult(pid, c.id, Some(item)).max(0.1);
                let prod_rate = (g.city_yields(c.id).production * mult).max(0.5);
                let eta = (rem / prod_rate) as f32;
                (pct.clamp(0.0, 1.0), (eta / 30.0).clamp(0.0, 2.0))
            } else {
                (0.0, 0.0)
            };
            let district_count = (c.districts.len() as f32 / 8.0).clamp(0.0, 2.0);
            let amenity_surplus = (g.city_amenity_surplus(c) as f32 / 6.0).clamp(-1.0, 1.0);
            let housing_headroom = (g.city_housing_headroom(c) as f32 / 6.0).clamp(-1.0, 1.0);

            city_ids.push(c.id as i64);
            city_features.extend_from_slice(&[
                col as f32 / w.max(1) as f32,
                row as f32 / h.max(1) as f32,
                (c.pop as f32 / 20.0).clamp(0.0, 2.0),
                (c.hp as f32 / 200.0).clamp(0.0, 1.0),
                (c.wall_hp as f32 / 300.0).clamp(0.0, 1.0),
                (strength as f32 / 100.0).clamp(0.0, 2.0),
                if c.is_capital { 1.0 } else { 0.0 },
                if c.queue.is_empty() { 0.0 } else { 1.0 },
                (c.buildings.len() as f32 / 15.0).clamp(0.0, 2.0),
                (c.production as f32 / 200.0).clamp(0.0, 2.0),
                build_pct,
                eta_norm,
                district_count,
                amenity_surplus,
                housing_headroom,
            ]);
        }

        ObservationData {
            width: w,
            height: h,
            num_planes: TOTAL_PLANES,
            planes,
            global,
            unit_ids,
            unit_features,
            city_ids,
            city_features,
            turn: g.turn,
            seat: pid,
            score: g.score(pid),
            alive: self.game.players[pid].alive,
            done: self.is_done(),
            wraps_east_west: g.map.wraps_east_west(),
        }
    }

    /// Enumerate (and cache) legal actions for the RL seat at the current
    /// decision point, returning kind IDs, kind mask, optional 136-dim action
    /// features, and hierarchical entity metadata.
    pub fn legal_actions(&mut self, include_features: Option<bool>) -> LegalActionsData {
        self.legal_actions_with_tokens(include_features, false)
    }

    pub fn legal_actions_with_tokens(
        &mut self,
        include_features: Option<bool>,
        include_tokens: bool,
    ) -> LegalActionsData {
        let with_features = include_features.unwrap_or(self.cfg.include_action_features);
        if self.is_done() {
            self.cached_actions.clear();
            self.actions_valid = true;
            return LegalActionsData {
                count: 0,
                kinds: Vec::new(),
                kind_mask: vec![false; KINDS.len()],
                features: Vec::new(),
                has_features: with_features,
                entity_types: Vec::new(),
                entity_ids: Vec::new(),
                targets: Vec::new(),
                choice_ids: Vec::new(),
                choice_extras: Vec::new(),
                choice_tokens: if include_tokens { Some(Vec::new()) } else { None },
                end_turn_idx: -1,
            };
        }

        let pid = self.cfg.rl_seat;
        let (actions, kinds, kind_mask, features) = if with_features {
            let g = self.active_world();
            let Encoded {
                actions,
                kinds,
                features,
                kind_mask,
            } = legal_encoded(g, pid);
            (
                actions,
                kinds.into_iter().map(|k| k as i32).collect::<Vec<_>>(),
                kind_mask.to_vec(),
                features,
            )
        } else {
            let g = self.active_world();
            let actions = g.legal_actions(pid);
            let mut kinds = Vec::with_capacity(actions.len());
            let mut kind_mask = vec![false; KINDS.len()];
            for a in &actions {
                let k = kind_index(a);
                kinds.push(k as i32);
                kind_mask[k] = true;
            }
            (actions, kinds, kind_mask, Vec::new())
        };

        let count = actions.len();
        let mut entity_types = Vec::with_capacity(count);
        let mut entity_ids = Vec::with_capacity(count);
        let mut targets = Vec::with_capacity(count * 2);
        let mut choice_ids = Vec::with_capacity(count * 2);
        let mut choice_extras = Vec::with_capacity(count * CHOICE_EXTRA_DIM);
        let mut choice_tokens = if include_tokens {
            Some(Vec::with_capacity(count))
        } else {
            None
        };
        let mut end_turn_idx: i32 = -1;

        {
            let g = self.active_world();
            // Compute empire science/culture per turn once for tech/civic ETA normalization
            let mut sci_pt = 0.0f64;
            let mut cul_pt = 0.0f64;
            for c in g.cities.values() {
                if c.owner == pid {
                    let cy = g.city_yields(c.id);
                    sci_pt += cy.science;
                    cul_pt += cy.culture;
                }
            }
            sci_pt = sci_pt.max(1.0);
            cul_pt = cul_pt.max(1.0);

            for (idx, action) in actions.iter().enumerate() {
                if matches!(action, Action::EndTurn) {
                    end_turn_idx = idx as i32;
                }
                let (etype, eid, (tq, tr)) = classify_action_in_world(g, pid, action);
                entity_types.push(etype);
                entity_ids.push(eid);
                targets.push(tq);
                targets.push(tr);

                let tok = action_choice_token(g, action);
                let (h1, h2) = hash_choice_token(&tok);
                choice_ids.push(h1);
                choice_ids.push(h2);
                let extras = action_choice_extras(g, pid, sci_pt, cul_pt, action);
                choice_extras.extend_from_slice(&extras);
                if let Some(ref mut toks) = choice_tokens {
                    toks.push(tok);
                }
            }
        }

        self.cached_actions = actions;
        self.actions_valid = true;

        LegalActionsData {
            count,
            kinds,
            kind_mask,
            features,
            has_features: with_features,
            entity_types,
            entity_ids,
            targets,
            choice_ids,
            choice_extras,
            choice_tokens,
            end_turn_idx,
        }
    }

    fn ensure_actions_cached(&mut self) {
        if !self.actions_valid {
            let pid = self.cfg.rl_seat;
            let actions = if self.is_done() {
                Vec::new()
            } else {
                self.active_world().legal_actions(pid)
            };
            self.cached_actions = actions;
            self.actions_valid = true;
        }
    }

    /// Return a compact human-readable description for cached action `idx`.
    pub fn describe_action(&mut self, action_idx: usize) -> Result<String, String> {
        self.ensure_actions_cached();
        let act = self
            .cached_actions
            .get(action_idx)
            .ok_or_else(|| format!("action_idx {action_idx} out of range ({})", self.cached_actions.len()))?;
        let (et, eid, target) = classify_action(act);
        Ok(format!(
            "{} [entity={}:{}, target=({},{})]",
            kind_name(act),
            ENTITY_TYPE_NAMES[et as usize],
            eid,
            target.0,
            target.1
        ))
    }

    /// Return JSON representation of cached action `idx`.
    pub fn action_json(&mut self, action_idx: usize) -> Result<String, String> {
        self.ensure_actions_cached();
        let act = self
            .cached_actions
            .get(action_idx)
            .ok_or_else(|| format!("action_idx {action_idx} out of range ({})", self.cached_actions.len()))?;
        serde_json::to_string(act).map_err(|e| e.to_string())
    }

    /// Apply action `action_idx` from the current legal action list.
    pub fn step(&mut self, action_idx: usize) -> Result<StepOutcome, String> {
        if self.is_done() {
            return Err("environment is already done; call reset()".to_string());
        }
        self.ensure_actions_cached();
        if self.cached_actions.is_empty() {
            // Rare edge case: env is not yet marked finished but has 0 legal actions.
            // Force-close the RL turn cleanly rather than failing with out-of-range.
            self.force_close_rl_turn();
            return Ok(self.build_step_outcome());
        }
        let action = self
            .cached_actions
            .get(action_idx)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "action_idx {action_idx} out of range (legal count = {})",
                    self.cached_actions.len()
                )
            })?;

        self.actions_valid = false;
        self.cached_actions.clear();

        let pid = self.cfg.rl_seat;
        let is_end_turn = matches!(action, Action::EndTurn);
        self.last_rejected_error = None;

        match self.game.turn_structure {
            TurnStructure::Sequential => {
                match self.game.apply(pid, &action) {
                    Ok(()) => {
                        self.total_actions += 1;
                    }
                    Err(err) => {
                        // Some upstream `legal_actions` entries (e.g. ProposeDeal when
                        // denounced) can be rejected by `apply()`. CIVVIS guarantees zero
                        // RNG/state mutation on Err, so treat as a counted no-op rather
                        // than crashing training rollouts.
                        self.rejected_actions += 1;
                        self.last_rejected_error = Some(err);
                    }
                }
                if is_end_turn {
                    self.actions_this_turn = 0;
                    self.advance_sequential_to_rl();
                } else {
                    self.actions_this_turn += 1;
                    if self.actions_this_turn >= self.cfg.max_actions_per_turn
                        && !self.game.is_finished()
                        && self.game.current == pid
                    {
                        let _ = self.game.apply(pid, &Action::EndTurn);
                        self.actions_this_turn = 0;
                        self.advance_sequential_to_rl();
                    }
                }
            }
            TurnStructure::Simultaneous => {
                let mut finish_cycle = is_end_turn;
                if let Some(sim) = self.active_sim.as_mut() {
                    if !is_end_turn {
                        match sim.rl_world.apply(pid, &action) {
                            Ok(()) => {
                                sim.rl_actions.push(action);
                                self.total_actions += 1;
                            }
                            Err(err) => {
                                self.rejected_actions += 1;
                                self.last_rejected_error = Some(err);
                            }
                        }
                        self.actions_this_turn += 1;
                        if self.actions_this_turn >= self.cfg.max_actions_per_turn {
                            finish_cycle = true;
                        }
                    } else {
                        self.total_actions += 1;
                    }
                } else {
                    return Err("internal error: no active simultaneous cycle".to_string());
                }

                if finish_cycle {
                    let sim = self.active_sim.take().expect("checked above");
                    self.commit_simultaneous_cycle(sim);
                    self.actions_this_turn = 0;
                    self.prepare_simultaneous_cycle();
                }
            }
        }

        Ok(self.build_step_outcome())
    }

    fn commit_simultaneous_cycle(&mut self, sim: ActiveSimCycle) {
        let rl_seat = self.cfg.rl_seat;
        // Compute a zero-conflict self-delta placeholder for the RL seat; `commit_cycle`
        // applies the exact `sim.rl_actions` vector and only uses `UnitDelta` for census telemetry.
        let rl_delta = {
            let snap = sim.rl_world.units.snapshot();
            let _ = &sim.rl_unit_snapshot;
            sim.rl_world.units.delta_since(&snap)
        };

        let mut planned: Vec<(usize, Vec<Action>, UnitDelta)> =
            Vec::with_capacity(sim.other_seats.len() + 1);
        planned.push((rl_seat, sim.rl_actions, rl_delta));

        for (seat, world) in sim.other_seats {
            let (actions, delta) = plan_prepared_seat(self.ais[seat].as_mut(), seat, world);
            planned.push((seat, actions, delta));
        }

        let _ok = commit_cycle(
            &mut self.game,
            sim.cycle_turn,
            sim.opened,
            planned,
            &mut self.sim_census,
        );
    }

    /// Play one full turn for the RL seat using a named built-in AI (useful for
    /// debugging, imitation rollouts, and raw-vs-RL overhead benchmarks).
    pub fn step_builtin_turn(&mut self, ai_spec: &str) -> Result<StepOutcome, String> {
        if self.is_done() {
            return Err("environment is already done; call reset()".to_string());
        }
        self.actions_valid = false;
        self.cached_actions.clear();

        let rl_seat = self.cfg.rl_seat;
        let seat_seed = self.seed ^ 0x4255_494C_5449_4E00u64 ^ (self.game.turn as u64);
        let mut agent = build_ai_by_name(ai_spec, seat_seed)?;

        match self.game.turn_structure {
            TurnStructure::Sequential => {
                let mark = self.game.log.len();
                agent.take_turn(&mut self.game, rl_seat);
                let taken = self.game.log.len().saturating_sub(mark) as u64;
                self.total_actions += taken.max(1);
                if self.game.current == rl_seat && !self.game.is_finished() {
                    let _ = self.game.apply(rl_seat, &Action::EndTurn);
                }
                self.actions_this_turn = 0;
                self.advance_sequential_to_rl();
            }
            TurnStructure::Simultaneous => {
                let mut sim = self
                    .active_sim
                    .take()
                    .ok_or_else(|| "no active simultaneous cycle".to_string())?;
                let (actions, _delta) = plan_prepared_seat(agent.as_mut(), rl_seat, sim.rl_world);
                self.total_actions += actions.len() as u64 + 1;
                let mut planned: Vec<(usize, Vec<Action>, UnitDelta)> =
                    Vec::with_capacity(sim.other_seats.len() + 1);
                // Re-attach empty delta for RL (exact actions are what commits).
                let dummy_snap = self.game.units.snapshot();
                let rl_delta = self.game.units.delta_since(&dummy_snap);
                planned.push((rl_seat, actions, rl_delta));
                for (seat, world) in sim.other_seats.drain(..) {
                    let (a, d) = plan_prepared_seat(self.ais[seat].as_mut(), seat, world);
                    planned.push((seat, a, d));
                }
                let _ok = commit_cycle(
                    &mut self.game,
                    sim.cycle_turn,
                    sim.opened,
                    planned,
                    &mut self.sim_census,
                );
                self.actions_this_turn = 0;
                self.prepare_simultaneous_cycle();
            }
        }

        Ok(self.build_step_outcome())
    }

    fn build_step_outcome(&mut self) -> StepOutcome {
        let rl_seat = self.cfg.rl_seat;
        let rl_alive = self.game.players[rl_seat].alive;
        let finished = self.game.is_finished();
        let terminated = finished || !rl_alive;
        let truncated = !terminated && (self.truncated || self.sim_census.aborted);
        let done = terminated || truncated;

        let rl_won = if finished {
            self.game.winning_players().contains(&rl_seat)
        } else {
            false
        };

        let reward = if terminated {
            if rl_won {
                1.0
            } else if self.game.is_draw() {
                0.0
            } else {
                -1.0
            }
        } else {
            0.0
        };

        let score = self.game.score(rl_seat);
        let score_delta = score - self.prev_score;
        self.prev_score = score;
        let score_parts = self.game.score_parts(rl_seat);
        let lead_rival_score = (0..self.cfg.players)
            .filter(|&p| p != rl_seat)
            .map(|p| self.game.score(p))
            .max()
            .unwrap_or(0);

        let cur_turn = self.game.reported_turn();
        for u in self.game.units.values() {
            if u.owner == rl_seat
                && u.kind.as_str() == "settler"
                && self.seen_settler_ids.insert(u.id)
            {
                self.settlers_built += 1;
                if cur_turn <= 50 {
                    self.settlers_built_t50 += 1;
                }
            }
        }
        let (science_t50, culture_t50, cities_t50) = sim_stats_at_turn(&self.game, rl_seat, 50);
        let (science_t100, culture_t100, cities_t100) =
            sim_stats_at_turn(&self.game, rl_seat, 100);

        let info = StepInfo {
            turn: cur_turn,
            done,
            terminated,
            truncated,
            winner: self.game.winner,
            victory_type: self.game.victory_type.clone(),
            rl_won,
            rl_alive,
            score,
            score_delta,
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
            settlers_built: self.settlers_built,
            settlers_built_t50: self.settlers_built_t50,
            actions_this_turn: self.actions_this_turn,
            total_actions: self.total_actions,
            rejected_actions: self.rejected_actions,
            last_rejected_error: self.last_rejected_error.clone(),
            sim_planned: self.sim_census.planned,
            sim_applied: self.sim_census.applied,
            sim_dropped: self.sim_census.dropped,
            sim_forced: self.sim_census.forced,
            sim_unit_conflicts: self.sim_census.unit_conflicts,
            sim_aborted: self.sim_census.aborted,
        };

        let obs = self.observe();
        StepOutcome {
            obs,
            reward,
            terminated,
            truncated,
            info,
        }
    }

    /// Deterministic FNV-1a fingerprint of authoritative world state + RNG + turn + scores.
    pub fn state_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.game.seed);
        mix(&mut h, self.game.turn as u64);
        mix(&mut h, self.game.current as u64);
        mix(&mut h, self.game.log.len() as u64);
        mix(&mut h, self.game.winner.map_or(u64::MAX, |w| w as u64));
        for p in &self.game.players {
            mix(&mut h, p.id as u64);
            mix(&mut h, p.alive as u64);
            mix(&mut h, self.game.score(p.id) as u64);
            mix(&mut h, p.gold.to_bits());
            mix(&mut h, p.research_progress.to_bits());
            mix(&mut h, p.civic_progress.to_bits());
        }
        let mut unit_ids: Vec<u32> = self.game.units.keys().copied().collect();
        unit_ids.sort_unstable();
        for id in unit_ids {
            let u = &self.game.units[&id];
            mix(&mut h, u.id as u64);
            mix(&mut h, u.owner as u64);
            mix(&mut h, u.pos.0 as u64);
            mix(&mut h, u.pos.1 as u64);
            mix(&mut h, u.hp as u64);
        }
        let mut city_ids: Vec<u32> = self.game.cities.keys().copied().collect();
        city_ids.sort_unstable();
        for id in city_ids {
            let c = &self.game.cities[&id];
            mix(&mut h, c.id as u64);
            mix(&mut h, c.owner as u64);
            mix(&mut h, c.pop as u64);
            mix(&mut h, c.hp as u64);
        }
        h
    }

    /// Serialize the authoritative `Game` into CIVVIS's native `civvis.save`
    /// JSON envelope (`civvis::protocol::save_value`), readable by `civvis play`
    /// and `POST /load`.
    pub fn save_json_string(&self) -> Result<String, String> {
        let value = civvis::protocol::save_value(&self.game)
            .map_err(|e| format!("serialize save failed: {e}"))?;
        serde_json::to_string(&value).map_err(|e| format!("encode save failed: {e}"))
    }

    /// Write the authoritative `Game` to `path` as a `.save.json` file.
    pub fn save_json(&self, path: &str) -> Result<(), String> {
        let json = self.save_json_string()?;
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir failed: {e}"))?;
            }
        }
        std::fs::write(path, json).map_err(|e| format!("write {path} failed: {e}"))
    }
}

pub fn action_feature_width() -> usize {
    FEATURE_WIDTH
}

pub fn action_kinds() -> &'static [&'static str] {
    &KINDS
}

pub fn plane_names() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(TOTAL_PLANES);
    out.extend_from_slice(&BASE_PLANES);
    out.extend_from_slice(&EXTRA_PLANES);
    out
}

/// One Behavior Cloning expert supervision sample `(obs, legal, action_idx)`.
#[derive(Clone, Debug)]
pub struct ExpertSample {
    pub obs: ObservationData,
    pub legal: LegalActionsData,
    pub action_idx: usize,
    pub turn: u32,
}

/// Complete recorded expert episode for BC warm-start.
#[derive(Clone, Debug)]
pub struct ExpertEpisode {
    pub seed: u64,
    pub rl_seat: usize,
    pub ai_spec: String,
    pub turns: u32,
    pub rl_won: bool,
    pub rl_score: i64,
    pub rival_score: i64,
    pub matched_actions: usize,
    pub unmatched_actions: usize,
    pub abandoned: bool,
    pub abandon_reason: Option<String>,
    pub samples: Vec<ExpertSample>,
}

impl CivvisEnvCore {
    /// Force-close the current RL turn and commit/advance to the next RL turn.
    fn force_close_rl_turn(&mut self) {
        let rl_seat = self.cfg.rl_seat;
        self.actions_valid = false;
        self.cached_actions.clear();
        self.actions_this_turn = 0;
        match self.game.turn_structure {
            TurnStructure::Sequential => {
                if !self.game.is_finished() && self.game.current == rl_seat {
                    let _ = self.game.apply(rl_seat, &Action::EndTurn);
                }
                self.advance_sequential_to_rl();
            }
            TurnStructure::Simultaneous => {
                if let Some(sim) = self.active_sim.take() {
                    self.commit_simultaneous_cycle(sim);
                    self.prepare_simultaneous_cycle();
                }
            }
        }
    }

    /// Record one complete episode played by built-in expert `ai_spec` (`jack`,
    /// `moonshot`, `tourist`, `stock`, etc.) on the RL seat, matching every
    /// expert decision (including decomposing `Action::MoveTo` into 1-hex
    /// `Action::Move` hops) against the exact `legal_actions()` list for clean
    /// Behavior Cloning supervision.
    ///
    /// Includes a hard iteration, turn-progress, and wall-clock guard so a
    /// degenerate turn or unresolved mandatory prompt can never hang a worker.
    pub fn record_expert_episode(
        &mut self,
        ai_spec: &str,
        seed: u64,
        max_samples: usize,
    ) -> Result<ExpertEpisode, String> {
        self.record_expert_episode_with_tokens(ai_spec, seed, max_samples, false)
    }

    pub fn record_expert_episode_with_tokens(
        &mut self,
        ai_spec: &str,
        seed: u64,
        max_samples: usize,
        include_tokens: bool,
    ) -> Result<ExpertEpisode, String> {
        self.reset(Some(seed))?;
        let rl_seat = self.cfg.rl_seat;
        let mut agent = build_ai_by_name(ai_spec, seed ^ 0x4558_5045_5254_0000u64)?;
        let mut samples = Vec::new();
        let mut matched_actions = 0usize;
        let mut unmatched_actions = 0usize;
        let mut abandoned = false;
        let mut abandon_reason: Option<String> = None;

        let ep_start = std::time::Instant::now();
        let max_episode_secs: u64 = 90;
        let max_outer_iters = (self.game.max_turns as usize).saturating_mul(2).max(64) + 32;
        let mut outer_iters = 0usize;

        while !self.is_done() && samples.len() < max_samples {
            if outer_iters >= max_outer_iters {
                abandoned = true;
                abandon_reason = Some(format!(
                    "iteration cap ({max_outer_iters}) reached at turn {}",
                    self.game.turn
                ));
                break;
            }
            if ep_start.elapsed().as_secs() >= max_episode_secs {
                abandoned = true;
                abandon_reason = Some(format!(
                    "wall-time cap ({max_episode_secs}s) reached at turn {}",
                    self.game.turn
                ));
                break;
            }
            outer_iters += 1;

            let before_turn = self.game.turn;
            let before_samples = samples.len();

            // Shadow-plan the expert's full turn on a clone of the active world
            let mut shadow = self.active_world().clone();
            let mark = shadow.log.len();
            agent.take_turn(&mut shadow, rl_seat);
            let mut plan_actions: Vec<Action> = shadow
                .log
                .since(mark)
                .take_while(|(pid, _)| *pid == rl_seat)
                .filter(|(_, a)| !matches!(a, Action::EndTurn))
                .map(|(_, a)| a.clone())
                .collect();
            plan_actions.push(Action::EndTurn);

            for expert_act in plan_actions {
                if self.is_done() || samples.len() >= max_samples {
                    break;
                }
                if ep_start.elapsed().as_secs() >= max_episode_secs {
                    abandoned = true;
                    abandon_reason = Some(format!(
                        "wall-time cap ({max_episode_secs}s) mid-turn at turn {}",
                        self.game.turn
                    ));
                    break;
                }

                // Never route `EndTurn` through the unmatched private-world branch:
                // if `EndTurn` is legal, step it normally; otherwise force-close the
                // turn so simultaneous cycles always commit and `game.turn` advances.
                if matches!(expert_act, Action::EndTurn) {
                    let legal = self.legal_actions_with_tokens(Some(true), include_tokens);
                    if legal.end_turn_idx >= 0 {
                        let idx = legal.end_turn_idx as usize;
                        let obs = self.observe();
                        let turn = obs.turn;
                        samples.push(ExpertSample {
                            obs,
                            legal,
                            action_idx: idx,
                            turn,
                        });
                        matched_actions += 1;
                        let _ = self.step(idx)?;
                    } else {
                        unmatched_actions += 1;
                        self.force_close_rl_turn();
                    }
                    break;
                }

                // Decompose `Action::MoveTo { unit, to }` into greedy 1-hex `Action::Move` steps
                // matching `legal_actions()`.
                if let Action::MoveTo { unit, to } = expert_act {
                    for _hop in 0..16 {
                        if self.is_done() || samples.len() >= max_samples {
                            break;
                        }
                        let cur_pos = match self.active_world().units.get(&unit) {
                            Some(u) if u.owner == rl_seat && u.moves_left > 0.0 && u.pos != to => {
                                u.pos
                            }
                            _ => break,
                        };
                        let cur_dist = hex::wdistance(cur_pos, to, self.active_world().map.width);
                        let legal = self.legal_actions_with_tokens(Some(true), include_tokens);
                        let best_move = self
                            .cached_actions
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, a)| match a {
                                Action::Move { unit: u, to: next } if *u == unit => {
                                    let d = hex::wdistance(*next, to, self.active_world().map.width);
                                    Some((d, idx))
                                }
                                _ => None,
                            })
                            .min_by_key(|(d, _)| *d);
                        if let Some((best_d, idx)) = best_move {
                            if best_d < cur_dist {
                                let obs = self.observe();
                                let turn = obs.turn;
                                samples.push(ExpertSample {
                                    obs,
                                    legal,
                                    action_idx: idx,
                                    turn,
                                });
                                matched_actions += 1;
                                let _ = self.step(idx)?;
                                continue;
                            }
                        }
                        break;
                    }
                    continue;
                }

                let legal = self.legal_actions_with_tokens(Some(true), include_tokens);
                if let Some(idx) = self.cached_actions.iter().position(|a| a == &expert_act) {
                    let obs = self.observe();
                    let turn = obs.turn;
                    samples.push(ExpertSample {
                        obs,
                        legal,
                        action_idx: idx,
                        turn,
                    });
                    matched_actions += 1;
                    let _ = self.step(idx)?;
                } else {
                    // Rare AI action outside `legal_actions()` — apply directly so state stays synced.
                    unmatched_actions += 1;
                    self.actions_valid = false;
                    self.cached_actions.clear();
                    match self.game.turn_structure {
                        TurnStructure::Sequential => {
                            let _ = self.game.apply(rl_seat, &expert_act);
                        }
                        TurnStructure::Simultaneous => {
                            if let Some(sim) = self.active_sim.as_mut() {
                                if sim.rl_world.apply(rl_seat, &expert_act).is_ok() {
                                    sim.rl_actions.push(expert_act);
                                }
                            }
                        }
                    }
                }
            }

            if abandoned {
                break;
            }

            // Progress guard: if the turn still did not advance, force-close once;
            // if still stuck with zero progress, abandon cleanly and report pending kinds.
            if !self.is_done() && self.game.turn == before_turn {
                self.force_close_rl_turn();
                if !self.is_done() && self.game.turn == before_turn && samples.len() == before_samples {
                    let leg = self.legal_actions(Some(false));
                    let mut pending: Vec<&'static str> = leg
                        .kinds
                        .iter()
                        .take(8)
                        .filter_map(|&k| KINDS.get(k as usize).copied())
                        .collect();
                    pending.sort_unstable();
                    pending.dedup();
                    abandoned = true;
                    abandon_reason = Some(format!(
                        "no turn progress at turn {} (pending_legal={:?})",
                        before_turn, pending
                    ));
                    break;
                }
            }
        }

        let rl_score = self.game.score(rl_seat);
        let rival_score = (0..self.cfg.players)
            .filter(|&p| p != rl_seat)
            .map(|p| self.game.score(p))
            .max()
            .unwrap_or(0);
        let rl_won = self.game.is_finished() && self.game.winning_players().contains(&rl_seat);

        Ok(ExpertEpisode {
            seed,
            rl_seat,
            ai_spec: ai_spec.to_string(),
            turns: self.game.reported_turn(),
            rl_won,
            rl_score,
            rival_score,
            matched_actions,
            unmatched_actions,
            abandoned,
            abandon_reason,
            samples,
        })
    }
}

//! Experiment E1 benchmark: paired `backbone` vs `moonshot` comparison on
//! base Gathering Storm rules (`mods=None`) to measure whether the engine's
//! dynamics allow competitive human sim take-off.
//!
//! Usage:
//!   cargo run --profile ci --bin bench_e1 -- --seeds 8 --threads 4 [--barbarians] [--out results.json]

use civvis::ai::{AdvancedAi, Ai, BackboneConfig, DedicationKeyMode};
use civvis::game::{Game, GameOptions, Item, TurnStats, VictoryConditions};
use civvis::name::Name;
use civvis::setup::{MapScript, CIV6_MAP_SIZES};
use civvis::strategies;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const CURVE_TURNS: [u32; 16] = [2, 5, 10, 15, 20, 25, 40, 50, 55, 60, 65, 70, 73, 75, 90, 100];
const EARLY_CHECKPOINT_TURNS: [u32; 6] = [2, 5, 10, 15, 20, 25];

#[derive(Clone, Debug, Default, Serialize)]
struct CitySnap {
    pop: i32,
    food: f64,
    production: f64,
    building: String,
}

#[derive(Clone, Debug, Default, Serialize)]
struct EarlyCheckpoint {
    turn: u32,
    cities: usize,
    total_pop: i32,
    total_food: f64,
    total_production: f64,
    total_science: f64,
    total_culture: f64,
    total_gold: f64,
    first_three_cities: Vec<CitySnap>,
    tiles_improved: usize,
    builders_alive: usize,
    traders_idle: usize,
    active_routes: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
struct MomentTally {
    count: i64,
    points: i64,
}

#[derive(Clone, Debug, Default, Serialize)]
struct ChopWindowStats {
    chops: usize,
    harvests: usize,
    prod: f64,
    food: f64,
    gold: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
struct CapitalWorkedSnap {
    turn: u32,
    pop: i32,
    food_stored: f64,
    growth_cost: f64,
    queue_head: String,
    focus: String,
    weight_food: f64,
    weight_prod: f64,
    food_target: f64,
    center_food: f64,
    center_prod: f64,
    worked_count: usize,
    worked_food_sum: f64,
    worked_prod_sum: f64,
    worked_tiles: Vec<(f64, f64)>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct CapitalStartTiles {
    best6_mean_fp: f64,
    best6_mean_food: f64,
    best6_mean_prod: f64,
    ring1_best2_mean_fp: f64,
    ring1_best2_mean_food: f64,
    ring1_best2_mean_prod: f64,
    has_fresh_water: bool,
    ring2_forests: usize,
    ring2_jungles: usize,
    ring2_marshes: usize,
    ring2_bonus_resources: usize,
}

fn format_item(item: &Item) -> String {
    match item {
        Item::Unit { unit } => format!("unit:{}", unit.as_str()),
        Item::Formation { unit, formation } => format!("formation{}:{}", formation, unit.as_str()),
        Item::Building { building } => format!("building:{}", building.as_str()),
        Item::District { district, .. } => format!("district:{}", district.as_str()),
        Item::Wonder { wonder, .. } => format!("wonder:{}", wonder.as_str()),
        Item::Repair { repair, .. } => format!("repair:{}", repair.as_str()),
        Item::Project { project } => format!("project:{}", project.as_str()),
        Item::Product { product } => format!("product:{}", product.as_str()),
    }
}

#[derive(Clone, Debug, Default, Serialize)]
struct EraChangeEvent {
    new_era: usize,
    turn: u32,
    era_score: i64,
    dark_threshold: i64,
    golden_threshold: i64,
    age: String,
    shortfall: i64,
}

#[derive(Clone, Debug, Default, Serialize)]
struct TurnPoint {
    turn: u32,
    cities: f64,
    pop: f64,
    science: f64,
    culture: f64,
    production: f64,
    gold: f64,
    sci_per_city: f64,
    sci_per_citizen: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
struct GameTelemetry {
    bot: String,
    seed: u64,
    seat: usize,
    civ: String,
    turns_played: u32,
    winner: Option<usize>,
    victory_type: Option<String>,
    seat_alive: bool,
    curve: BTreeMap<u32, TurnPoint>,
    early_checkpoints: BTreeMap<u32, EarlyCheckpoint>,
    // Timing checkpoints (owner pace)
    t_scout_1: Option<u32>,
    t_scout_2: Option<u32>,
    t_settler_1: Option<u32>,
    t_settler_2: Option<u32>,
    t_city_1: Option<u32>,
    t_city_2: Option<u32>,
    t_city_3: Option<u32>,
    t_first_builder: Option<u32>,
    t_first_trader: Option<u32>,
    t_first_district_placed: Option<u32>,
    t_pantheon: Option<u32>,
    t_currency: Option<u32>,
    t_first_ch: Option<u32>,
    t_first_market: Option<u32>,
    t_pp: Option<u32>,
    t_first_golden: Option<u32>,
    t_feudalism: Option<u32>,
    t_apprenticeship: Option<u32>,
    t_education: Option<u32>,
    cities_t30: u32,
    cities_t45: u32,
    cities_t60: u32,
    classical_age: String,
    medieval_age: String,
    classical_dedication: String,
    medieval_dedication: String,
    era_changes: Vec<EraChangeEvent>,
    era_moments: BTreeMap<usize, BTreeMap<String, MomentTally>>,
    chops_by_t25: ChopWindowStats,
    chops_by_t50: ChopWindowStats,
    chops_by_t73: ChopWindowStats,
    chops_total: ChopWindowStats,
    capital_worked_t5: Option<CapitalWorkedSnap>,
    capital_worked_t10: Option<CapitalWorkedSnap>,
    capital_start_tiles: Option<CapitalStartTiles>,
    // Per-game final counts
    commercial_hubs: usize,
    markets: usize,
    banks: usize,
    traders_built: usize,
    max_active_routes: i64,
    max_routes_to_capital: i64,
    routes_to_capital_share: f64,
    builders_built: usize,
    settlers_built: usize,
    industrial_zones: usize,
    campuses: usize,
    libraries: usize,
    universities: usize,
    theater_squares: usize,
    walls: usize,
    wonders: usize,
    gov_plazas: usize,
    audience_chambers: usize,
    first_golden_dedication: Option<String>,
    second_golden_dedication: Option<String>,
    all_golden_dedications: Vec<String>,
    governors: Vec<String>,
}

fn parse_bot_spec(spec: &str) -> (Box<dyn Ai + Send>, bool) {
    let (base, multi_route) = match spec.strip_suffix("+multi_route") {
        Some(b) => (b, true),
        None => (spec, false),
    };
    let ai: Box<dyn Ai + Send> = match base {
        "e1_orig" => {
            let mut cfg = BackboneConfig::default();
            cfg.dedication_key_mode = DedicationKeyMode::CountKeyed;
            cfg.interleave_settlers = false;
            cfg.governor_plan = BackboneConfig::bbg_governor_plan();
            cfg.suppress_science_until_turn = 32;
            cfg.capital_campus_after_ch = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "b123" => {
            let mut cfg = BackboneConfig::default();
            cfg.interleave_settlers = true;
            cfg.suppress_science_until_turn = 32;
            cfg.capital_campus_after_ch = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "b123_no_b1" => {
            let mut cfg = BackboneConfig::default();
            cfg.dedication_key_mode = DedicationKeyMode::CountKeyed;
            cfg.interleave_settlers = true;
            cfg.suppress_science_until_turn = 32;
            cfg.capital_campus_after_ch = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "b123_no_b2" => {
            let mut cfg = BackboneConfig::default();
            cfg.interleave_settlers = false;
            cfg.suppress_science_until_turn = 32;
            cfg.capital_campus_after_ch = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "b123_no_b3" => {
            let mut cfg = BackboneConfig::default();
            cfg.interleave_settlers = true;
            cfg.governor_plan = BackboneConfig::bbg_governor_plan();
            cfg.suppress_science_until_turn = 32;
            cfg.capital_campus_after_ch = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "b123_b4" => {
            let mut cfg = BackboneConfig::default();
            cfg.interleave_settlers = true;
            cfg.ancient_era_score_push = true;
            cfg.suppress_science_until_turn = 32;
            cfg.capital_campus_after_ch = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "b123_b6" => {
            let mut cfg = BackboneConfig::default();
            cfg.interleave_settlers = true;
            cfg.suppress_science_until_turn = 26;
            cfg.capital_campus_after_ch = false;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "b123_b4_b6" => {
            let mut cfg = BackboneConfig::default();
            cfg.interleave_settlers = true;
            cfg.ancient_era_score_push = true;
            cfg.suppress_science_until_turn = 26;
            cfg.capital_campus_after_ch = false;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "backbone_j1" => {
            let mut cfg = BackboneConfig::default();
            cfg.early_builders_chop = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "backbone_j2" => {
            let mut cfg = BackboneConfig::default();
            cfg.second_scout = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "backbone_j3" => {
            let mut cfg = BackboneConfig::default();
            cfg.era_score_pivot = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        "backbone_j123" => {
            let mut cfg = BackboneConfig::default();
            cfg.early_builders_chop = true;
            cfg.second_scout = true;
            cfg.era_score_pivot = true;
            Box::new(AdvancedAi::with_backbone(cfg))
        }
        other => strategies::find(other)
            .unwrap_or_else(|| panic!("unknown strategy or variant `{other}`"))
            .build(),
    };
    (ai, multi_route)
}

fn build_bot(name: &str) -> Box<dyn Ai + Send> {
    parse_bot_spec(name).0
}

fn run_single_game(
    bot_name: &str,
    opponent_name: &str,
    players: usize,
    width: i32,
    height: i32,
    map_script: MapScript,
    difficulty: &str,
    seed: u64,
    seat: usize,
    city_states: usize,
    max_turns: u32,
    barbarians: bool,
    force_multi_route: bool,
) -> GameTelemetry {
    let (bot_ai, spec_multi_route) = parse_bot_spec(bot_name);
    let mut opts = GameOptions::new(players, width, height, seed, max_turns, city_states);
    opts.map_script = map_script;
    opts.difficulty = difficulty.to_string();
    opts.handicap_exempt.insert(seat);
    opts.speed = "online".to_string();
    opts.barbarians = barbarians;
    opts.victory_conditions = VictoryConditions {
        science: true,
        culture: true,
        score: true,
        religious: false,
        diplomatic: false,
        domination: false,
    };
    opts.allow_multi_origin_trade_routes = if force_multi_route || spec_multi_route {
        true
    } else {
        true
    };

    let mut g = Game::new_with(opts);
    let mut bot_ai_opt = Some(bot_ai);
    let mut ais: Vec<Box<dyn Ai + Send>> = Vec::with_capacity(g.players.len());
    for pid in 0..g.players.len() {
        if g.players[pid].is_minor || g.players[pid].is_barbarian {
            ais.push(Box::new(civvis::ai::BasicAi::new()));
        } else if pid == seat {
            ais.push(bot_ai_opt.take().unwrap());
        } else {
            ais.push(build_bot(opponent_name));
        }
    }

    let mut seen_units: BTreeSet<u32> = g.player_unit_ids(seat).into_iter().collect();
    let mut scouts_built: usize = 0;
    let mut settlers_built: usize = 0;
    let mut builders_built: usize = 0;
    let mut traders_built: usize = 0;
    let mut prev_trader_stock: i64 = 0;
    let mut max_active_routes: i64 = 0;
    let mut prev_moment_counts: BTreeMap<String, i64> = BTreeMap::new();
    let mut prev_era_score: i64 = g.players[seat].era_score;

    let mut tel = GameTelemetry {
        bot: bot_name.to_string(),
        seed,
        seat,
        civ: g.players[seat].civ.to_string(),
        ..Default::default()
    };
    let mut last_golden_era: Option<usize> = None;

    let record_moments = |g: &Game,
                          era_bucket: usize,
                          prev_counts: &mut BTreeMap<String, i64>,
                          prev_score: &mut i64,
                          tel: &mut GameTelemetry| {
        let p = &g.players[seat];
        let has_taj = g
            .player_city_ids(seat)
            .into_iter()
            .any(|cid| g.cities[&cid].wonders.contains_key(&Name::new("taj_mahal")));
        let mut moment_pts_delta: i64 = 0;
        let bucket = tel.era_moments.entry(era_bucket).or_default();
        for (k, &cnt) in &p.counters {
            let Some(moment) = k.strip_prefix("historic_moment_awards:") else {
                continue;
            };
            let prev = prev_counts.get(moment).copied().unwrap_or(0);
            if cnt > prev {
                let delta = cnt - prev;
                prev_counts.insert(moment.to_string(), cnt);
                let base = g
                    .rules
                    .historic_moments
                    .get(moment)
                    .map_or(0, |spec| spec.era_score);
                let bonus = if has_taj && base >= 2 { 1 } else { 0 };
                let pts = delta * (base + bonus);
                moment_pts_delta += pts;
                let entry = bucket.entry(moment.to_string()).or_default();
                entry.count += delta;
                entry.points += pts;
            }
        }
        let cur_score = p.era_score;
        if cur_score > *prev_score {
            let ded_pts = (cur_score - *prev_score) - moment_pts_delta;
            if ded_pts > 0 {
                let entry = bucket.entry("DEDICATION".to_string()).or_default();
                entry.count += 1;
                entry.points += ded_pts;
            }
        }
        *prev_score = cur_score;
    };

    let capture_early_checkpoint = |g: &Game, tel: &mut GameTelemetry| {
        let turn = g.turn;
        if !EARLY_CHECKPOINT_TURNS.contains(&turn) {
            return;
        }
        let mut cids = g.player_city_ids(seat);
        cids.sort_unstable();
        let mut total_pop = 0i32;
        let mut total_food = 0.0f64;
        let mut total_production = 0.0f64;
        let mut total_science = 0.0f64;
        let mut total_culture = 0.0f64;
        let mut total_gold = 0.0f64;
        let mut improved_positions = BTreeSet::new();
        let mut first_three_cities = Vec::new();
        for (idx, &cid) in cids.iter().enumerate() {
            let c = &g.cities[&cid];
            let y = g.city_yields(cid);
            total_pop += c.pop;
            total_food += y.food;
            total_production += y.production;
            total_science += y.science;
            total_culture += y.culture;
            total_gold += y.gold;
            for &pos in &c.owned_tiles {
                if let Some(tile) = g.map.get(pos) {
                    if tile.improvement.is_some() && !tile.pillaged {
                        improved_positions.insert(pos);
                    }
                }
            }
            if idx < 3 {
                let building = c
                    .queue
                    .first()
                    .map(format_item)
                    .unwrap_or_else(|| "idle".to_string());
                first_three_cities.push(CitySnap {
                    pop: c.pop,
                    food: y.food,
                    production: y.production,
                    building,
                });
            }
        }
        let mut builders_alive = 0usize;
        let mut traders_idle = 0usize;
        for uid in g.player_unit_ids(seat) {
            match g.units[&uid].kind.as_str() {
                "builder" => builders_alive += 1,
                "trader" => traders_idle += 1,
                _ => {}
            }
        }
        let active_routes = g.active_routes(seat).max(0) as usize;
        tel.early_checkpoints.insert(
            turn,
            EarlyCheckpoint {
                turn,
                cities: cids.len(),
                total_pop,
                total_food,
                total_production,
                total_science,
                total_culture,
                total_gold,
                first_three_cities,
                tiles_improved: improved_positions.len(),
                builders_alive,
                traders_idle,
                active_routes,
            },
        );
        if (turn == 5 || turn == 10) && !cids.is_empty() {
            if let Some(&cap_cid) = cids.iter().find(|&&cid| g.cities[&cid].is_capital) {
                let c = &g.cities[&cap_cid];
                let plan = g.city_citizen_plan(cap_cid);
                let mut center = g.workable_tile_yields(c.pos);
                center.food = center.food.max(2.0);
                center.production = center.production.max(1.0);
                let mut worked_tiles = Vec::new();
                let mut worked_food_sum = 0.0;
                let mut worked_prod_sum = 0.0;
                for &pos in &plan.worked_tiles {
                    let wy = g.workable_tile_yields(pos);
                    worked_food_sum += wy.food;
                    worked_prod_sum += wy.production;
                    worked_tiles.push((wy.food, wy.production));
                }
                let snap = CapitalWorkedSnap {
                    turn,
                    pop: c.pop,
                    food_stored: c.food,
                    growth_cost: g.growth_cost(c.pop),
                    queue_head: c
                        .queue
                        .first()
                        .map(format_item)
                        .unwrap_or_else(|| "idle".to_string()),
                    focus: plan.strategy.focus.clone(),
                    weight_food: plan.strategy.weights.food,
                    weight_prod: plan.strategy.weights.production,
                    food_target: plan.strategy.food_target,
                    center_food: center.food,
                    center_prod: center.production,
                    worked_count: worked_tiles.len(),
                    worked_food_sum,
                    worked_prod_sum,
                    worked_tiles,
                };
                if turn == 5 {
                    tel.capital_worked_t5 = Some(snap);
                } else {
                    tel.capital_worked_t10 = Some(snap);
                }
            }
        }
    };

    let observe = |g: &Game,
                       tel: &mut GameTelemetry,
                       seen_units: &mut BTreeSet<u32>,
                       scouts_built: &mut usize,
                       settlers_built: &mut usize,
                       builders_built: &mut usize,
                       traders_built: &mut usize,
                       prev_trader_stock: &mut i64,
                       max_active_routes: &mut i64,
                       last_golden_era: &mut Option<usize>| {
        let p = &g.players[seat];
        let turn = g.turn;

        // Track newly created non-trader units (excluding turn-1 starting units).
        let mut idle_traders: i64 = 0;
        for uid in g.player_unit_ids(seat) {
            let kind = g.units[&uid].kind.as_str();
            if kind == "trader" {
                idle_traders += 1;
            }
            if seen_units.insert(uid) {
                match kind {
                    "scout" => {
                        *scouts_built += 1;
                        if *scouts_built == 1 && tel.t_scout_1.is_none() {
                            tel.t_scout_1 = Some(turn);
                        } else if *scouts_built == 2 && tel.t_scout_2.is_none() {
                            tel.t_scout_2 = Some(turn);
                        }
                    }
                    "settler" => {
                        *settlers_built += 1;
                        if *settlers_built == 1 && tel.t_settler_1.is_none() {
                            tel.t_settler_1 = Some(turn);
                        } else if *settlers_built == 2 && tel.t_settler_2.is_none() {
                            tel.t_settler_2 = Some(turn);
                        }
                    }
                    "builder" => {
                        *builders_built += 1;
                        if tel.t_first_builder.is_none() {
                            tel.t_first_builder = Some(turn);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Traders are removed on route start and respawned with a new id when
        // the route completes, so count actual trader acquisitions via net
        // increase in (active_routes + idle_traders).
        let active_r = g.active_routes(seat);
        let cur_trader_stock = active_r + idle_traders;
        if cur_trader_stock > *prev_trader_stock {
            *traders_built += (cur_trader_stock - *prev_trader_stock) as usize;
            if tel.t_first_trader.is_none() && *traders_built >= 1 {
                tel.t_first_trader = Some(turn);
            }
        }
        *prev_trader_stock = cur_trader_stock;
        *max_active_routes = (*max_active_routes).max(active_r);
        let cap_routes = g
            .routes
            .iter()
            .filter(|r| {
                r.owner == seat
                    && g.cities
                        .get(&r.dest)
                        .is_some_and(|c| c.owner == seat && c.is_capital)
            })
            .count() as i64;
        if cap_routes > tel.max_routes_to_capital {
            tel.max_routes_to_capital = cap_routes;
        }
        if active_r > 0 {
            // Track exact active route share into own capital at end of game below.
            tel.routes_to_capital_share = cap_routes as f64 / active_r as f64;
        }

        if g.world_era == 1 {
            if tel.classical_age.is_empty() {
                tel.classical_age = p.age.clone();
            }
            if tel.classical_dedication.is_empty() && !p.dedications.is_empty() {
                let mut deds: Vec<String> = p.dedications.iter().cloned().collect();
                deds.sort();
                tel.classical_dedication = deds.join("+");
            }
        }
        if g.world_era == 2 {
            if tel.medieval_age.is_empty() {
                tel.medieval_age = p.age.clone();
            }
            if tel.medieval_dedication.is_empty() && !p.dedications.is_empty() {
                let mut deds: Vec<String> = p.dedications.iter().cloned().collect();
                deds.sort();
                tel.medieval_dedication = deds.join("+");
            }
        }

        let cids = g.player_city_ids(seat);
        let n_cities = cids.len() as u32;
        if n_cities >= 1 && tel.t_city_1.is_none() {
            tel.t_city_1 = Some(turn);
        }
        if n_cities >= 2 && tel.t_city_2.is_none() {
            tel.t_city_2 = Some(turn);
        }
        if n_cities >= 3 && tel.t_city_3.is_none() {
            tel.t_city_3 = Some(turn);
        }
        if tel.t_pantheon.is_none() && p.pantheon.is_some() {
            tel.t_pantheon = Some(turn);
        }
        if tel.t_first_district_placed.is_none()
            && cids.iter().any(|cid| {
                let c = &g.cities[cid];
                !c.districts.is_empty()
                    || c.queue
                        .iter()
                        .any(|item| matches!(item, Item::District { .. }))
            })
        {
            tel.t_first_district_placed = Some(turn);
        }
        if turn == 30 {
            tel.cities_t30 = n_cities;
        }
        if turn == 45 {
            tel.cities_t45 = n_cities;
        }
        if turn == 60 {
            tel.cities_t60 = n_cities;
        }
        if tel.t_currency.is_none() && p.techs.contains(&Name::new("currency")) {
            tel.t_currency = Some(turn);
        }
        if tel.t_apprenticeship.is_none() && p.techs.contains(&Name::new("apprenticeship")) {
            tel.t_apprenticeship = Some(turn);
        }
        if tel.t_education.is_none() && p.techs.contains(&Name::new("education")) {
            tel.t_education = Some(turn);
        }
        if tel.t_pp.is_none() && p.civics.contains(&Name::new("political_philosophy")) {
            tel.t_pp = Some(turn);
        }
        if tel.t_feudalism.is_none() && p.civics.contains(&Name::new("feudalism")) {
            tel.t_feudalism = Some(turn);
        }
        if tel.t_first_ch.is_none()
            && cids
                .iter()
                .any(|cid| g.city_has_district_family(&g.cities[cid], Name::new("commercial_hub")))
        {
            tel.t_first_ch = Some(turn);
        }
        if tel.t_first_market.is_none()
            && cids
                .iter()
                .any(|cid| g.cities[cid].buildings.contains(&Name::new("market")))
        {
            tel.t_first_market = Some(turn);
        }
        if matches!(p.age.as_str(), "golden" | "heroic") {
            if tel.t_first_golden.is_none() {
                tel.t_first_golden = Some(turn);
            }
            if !p.dedications.is_empty() && *last_golden_era != Some(g.world_era) {
                *last_golden_era = Some(g.world_era);
                let mut deds: Vec<String> = p.dedications.iter().cloned().collect();
                deds.sort();
                let joined = deds.join("+");
                if tel.first_golden_dedication.is_none() {
                    tel.first_golden_dedication = Some(joined.clone());
                } else if tel.second_golden_dedication.is_none() {
                    tel.second_golden_dedication = Some(joined.clone());
                }
                tel.all_golden_dedications.push(joined);
            }
        }
    };

    let max_steps = (max_turns as usize + 2) * g.players.len().max(1);
    let mut last_world_era = g.world_era;
    for _ in 0..max_steps {
        if g.winner.is_some() || g.turn > max_turns {
            break;
        }
        let pid = g.current;
        if pid == seat {
            observe(
                &g,
                &mut tel,
                &mut seen_units,
                &mut scouts_built,
                &mut settlers_built,
                &mut builders_built,
                &mut traders_built,
                &mut prev_trader_stock,
                &mut max_active_routes,
                &mut last_golden_era,
            );
        }
        let pre_score = g.players[seat].era_score;
        let pre_dark = g.players[seat].normal_age_threshold;
        let pre_golden = g.players[seat].golden_age_threshold;
        let pre_tile_ops: Vec<(civvis::Pos, u32, Option<Name>, Option<Name>)> = if pid == seat {
            let mut v = Vec::new();
            for cid in g.player_city_ids(seat) {
                let c = &g.cities[&cid];
                for &pos in &c.owned_tiles {
                    if pos == c.pos {
                        continue;
                    }
                    if let Some(tile) = g.map.get(pos) {
                        if tile.district.is_none()
                            && tile.district_foundation.is_none()
                            && tile.wonder.is_none()
                            && (tile.feature.is_some() || tile.resource.is_some())
                        {
                            v.push((pos, cid, tile.feature, tile.resource));
                        }
                    }
                }
            }
            v
        } else {
            Vec::new()
        };
        if g.players[pid].alive {
            ais[pid].take_turn(&mut g, pid);
        }
        if pid == seat && !pre_tile_ops.is_empty() {
            let p = &g.players[seat];
            let completed = p
                .techs
                .iter()
                .filter(|t| g.rules.techs.contains_key(*t))
                .count()
                + p.civics
                    .iter()
                    .filter(|c| g.rules.civics.contains_key(*c))
                    .count();
            let all = (g.rules.techs.len() + g.rules.civics.len()).max(1);
            let base_scale = g.game_speed.scale(1.0) * (1.0 + 9.0 * completed as f64 / all as f64);
            let city_positions: BTreeSet<civvis::Pos> = g
                .cities
                .values()
                .map(|c| c.pos)
                .collect();
            for (pos, cid, pre_feat, pre_res) in pre_tile_ops {
                if city_positions.contains(&pos) {
                    continue;
                }
                let Some(tile) = g.map.get(pos) else { continue };
                if tile.district.is_some()
                    || tile.district_foundation.is_some()
                    || tile.wonder.is_some()
                {
                    continue;
                }
                let magnus_mult = if p
                    .governor_roster
                    .get("magnus")
                    .is_some_and(|st| {
                        st.city == Some(cid)
                            && g.turn >= st.assigned_turn.saturating_add(5)
                            && g.turn > st.disabled_until
                    })
                {
                    1.5
                } else {
                    1.0
                };
                let scale = base_scale * magnus_mult;
                let mut is_chop = false;
                let mut is_harvest = false;
                let mut prod = 0.0;
                let mut food = 0.0;
                let mut gold = 0.0;
                if let Some(feat) = pre_feat {
                    if tile.feature.is_none()
                        && matches!(feat.as_str(), "forest" | "jungle" | "marsh")
                    {
                        is_chop = true;
                        if let Some(spec) = g.rules.features.get(feat.as_str()) {
                            for (yt, base) in &spec.chop {
                                let amt = (base * scale).floor();
                                match yt.as_str() {
                                    "production" => prod += amt,
                                    "gold" => gold += amt,
                                    _ => food += amt,
                                }
                            }
                        }
                    }
                }
                if let Some(res) = pre_res {
                    if tile.resource.is_none() {
                        if let Some(h) = g
                            .rules
                            .resources
                            .get(res.as_str())
                            .and_then(|s| s.harvest.as_ref())
                        {
                            is_harvest = true;
                            let amt = (h.amount * scale).floor();
                            match h.yield_type.as_str() {
                                "production" => prod += amt,
                                "gold" => gold += amt,
                                _ => food += amt,
                            }
                        }
                    }
                }
                if is_chop || is_harvest {
                    let add = |w: &mut ChopWindowStats| {
                        if is_chop {
                            w.chops += 1;
                        }
                        if is_harvest {
                            w.harvests += 1;
                        }
                        w.prod += prod;
                        w.food += food;
                        w.gold += gold;
                    };
                    if g.turn <= 25 {
                        add(&mut tel.chops_by_t25);
                    }
                    if g.turn <= 50 {
                        add(&mut tel.chops_by_t50);
                    }
                    if g.turn <= 73 {
                        add(&mut tel.chops_by_t73);
                    }
                    add(&mut tel.chops_total);
                }
            }
        }
        if pid == seat && tel.capital_start_tiles.is_none() {
            if let Some(cap_cid) = g
                .player_city_ids(seat)
                .into_iter()
                .find(|cid| g.cities[cid].is_capital)
            {
                let cap_pos = g.cities[&cap_cid].pos;
                let has_fresh_water = g.map.get(cap_pos).is_some_and(|t| t.has_river())
                    || g.map.neighbors(cap_pos).into_iter().any(|n| {
                        g.map
                            .get(n)
                            .is_some_and(|t| t.feature.as_deref() == Some("oasis"))
                    });
                let mut ring2: Vec<(f64, f64, f64)> = Vec::new();
                let mut ring1: Vec<(f64, f64, f64)> = Vec::new();
                let mut forests = 0usize;
                let mut jungles = 0usize;
                let mut marshes = 0usize;
                let mut bonus_res = 0usize;
                for pos in g.map.disk(cap_pos, 2) {
                    if pos == cap_pos {
                        continue;
                    }
                    let Some(tile) = g.map.get(pos) else { continue };
                    match tile.feature.as_deref() {
                        Some("forest") => forests += 1,
                        Some("jungle") => jungles += 1,
                        Some("marsh") => marshes += 1,
                        _ => {}
                    }
                    if let Some(r) = tile.resource.as_deref() {
                        if g.rules
                            .resources
                            .get(r)
                            .and_then(|s| s.harvest.as_ref())
                            .is_some()
                        {
                            bonus_res += 1;
                        }
                    }
                    if g.rules.is_passable(tile) {
                        let y = g.rules.tile_yields(tile);
                        let row = (y.food + y.production, y.food, y.production);
                        ring2.push(row);
                        if g.map.distance(cap_pos, pos) == 1 {
                            ring1.push(row);
                        }
                    }
                }
                ring2.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                ring1.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                let top6 = &ring2[..ring2.len().min(6)];
                let k6 = top6.len().max(1) as f64;
                let top2 = &ring1[..ring1.len().min(2)];
                let k2 = top2.len().max(1) as f64;
                tel.capital_start_tiles = Some(CapitalStartTiles {
                    best6_mean_fp: top6.iter().map(|x| x.0).sum::<f64>() / k6,
                    best6_mean_food: top6.iter().map(|x| x.1).sum::<f64>() / k6,
                    best6_mean_prod: top6.iter().map(|x| x.2).sum::<f64>() / k6,
                    ring1_best2_mean_fp: top2.iter().map(|x| x.0).sum::<f64>() / k2,
                    ring1_best2_mean_food: top2.iter().map(|x| x.1).sum::<f64>() / k2,
                    ring1_best2_mean_prod: top2.iter().map(|x| x.2).sum::<f64>() / k2,
                    has_fresh_water,
                    ring2_forests: forests,
                    ring2_jungles: jungles,
                    ring2_marshes: marshes,
                    ring2_bonus_resources: bonus_res,
                });
            }
        }
        if g.world_era > last_world_era {
            record_moments(
                &g,
                last_world_era,
                &mut prev_moment_counts,
                &mut prev_era_score,
                &mut tel,
            );
            tel.era_changes.push(EraChangeEvent {
                new_era: g.world_era,
                turn: g.turn,
                era_score: pre_score,
                dark_threshold: pre_dark,
                golden_threshold: pre_golden,
                age: g.players[seat].age.clone(),
                shortfall: (pre_golden - pre_score).max(0),
            });
            last_world_era = g.world_era;
            prev_era_score = g.players[seat].era_score;
        } else {
            record_moments(
                &g,
                last_world_era,
                &mut prev_moment_counts,
                &mut prev_era_score,
                &mut tel,
            );
        }
        if pid == seat {
            observe(
                &g,
                &mut tel,
                &mut seen_units,
                &mut scouts_built,
                &mut settlers_built,
                &mut builders_built,
                &mut traders_built,
                &mut prev_trader_stock,
                &mut max_active_routes,
                &mut last_golden_era,
            );
            capture_early_checkpoint(&g, &mut tel);
        }
        let pre_score2 = g.players[seat].era_score;
        let pre_dark2 = g.players[seat].normal_age_threshold;
        let pre_golden2 = g.players[seat].golden_age_threshold;
        if g.winner.is_none() && g.current == pid {
            let _ = g.apply(pid, &civvis::game::Action::EndTurn);
        }
        if g.world_era > last_world_era {
            record_moments(
                &g,
                last_world_era,
                &mut prev_moment_counts,
                &mut prev_era_score,
                &mut tel,
            );
            tel.era_changes.push(EraChangeEvent {
                new_era: g.world_era,
                turn: g.turn,
                era_score: pre_score2,
                dark_threshold: pre_dark2,
                golden_threshold: pre_golden2,
                age: g.players[seat].age.clone(),
                shortfall: (pre_golden2 - pre_score2).max(0),
            });
            last_world_era = g.world_era;
            prev_era_score = g.players[seat].era_score;
        } else {
            record_moments(
                &g,
                last_world_era,
                &mut prev_moment_counts,
                &mut prev_era_score,
                &mut tel,
            );
        }
    }

    tel.turns_played = g.turn;
    tel.winner = g.winner;
    tel.victory_type = g.victory_type.clone();
    tel.seat_alive = g.players[seat].alive;
    tel.settlers_built = settlers_built;
    tel.builders_built = builders_built;
    tel.traders_built = traders_built;
    tel.max_active_routes = max_active_routes;

    // Extract per-turn stats from chronicle TurnStats.
    let seat_stats: BTreeMap<u32, TurnStats> = g
        .chronicle
        .turn_stats
        .iter()
        .filter(|row| row.player as usize == seat)
        .map(|row| (row.turn, *row))
        .collect();
    for &t in &CURVE_TURNS {
        let row = seat_stats
            .get(&t)
            .or_else(|| seat_stats.range(..=t).next_back().map(|(_, r)| r));
        if let Some(r) = row {
            let cities = r.cities as f64;
            let pop = r.pop as f64;
            let sci = r.science as f64;
            tel.curve.insert(
                t,
                TurnPoint {
                    turn: t,
                    cities,
                    pop,
                    science: sci,
                    culture: r.culture as f64,
                    production: r.production as f64,
                    gold: r.gold as f64,
                    sci_per_city: if cities > 0.0 { sci / cities } else { 0.0 },
                    sci_per_citizen: if pop > 0.0 { sci / pop } else { 0.0 },
                },
            );
        }
    }

    // Final infrastructure counts.
    for cid in g.player_city_ids(seat) {
        let c = &g.cities[&cid];
        if g.city_has_district_family(c, Name::new("commercial_hub")) {
            tel.commercial_hubs += 1;
        }
        if g.city_has_district_family(c, Name::new("industrial_zone")) {
            tel.industrial_zones += 1;
        }
        if g.city_has_district_family(c, Name::new("campus")) {
            tel.campuses += 1;
        }
        if g.city_has_district_family(c, Name::new("theater_square")) {
            tel.theater_squares += 1;
        }
        if g.city_has_district_family(c, Name::new("government_plaza")) {
            tel.gov_plazas += 1;
        }
        if c.buildings.contains(&Name::new("market")) {
            tel.markets += 1;
        }
        if c.buildings.contains(&Name::new("bank")) {
            tel.banks += 1;
        }
        if c.buildings.contains(&Name::new("library")) {
            tel.libraries += 1;
        }
        if c.buildings.contains(&Name::new("university")) {
            tel.universities += 1;
        }
        if c.buildings.contains(&Name::new("audience_chamber")) {
            tel.audience_chambers += 1;
        }
        if c.buildings.contains(&Name::new("walls"))
            || c.buildings.contains(&Name::new("medieval_walls"))
            || c.buildings.contains(&Name::new("renaissance_walls"))
        {
            tel.walls += 1;
        }
        tel.wonders += c.wonders.len();
    }
    let mut govs: Vec<(u32, String)> = g.players[seat]
        .governor_roster
        .iter()
        .map(|(k, v)| {
            let mut ps: Vec<&str> = v.promotions.iter().map(|n| n.as_str()).collect();
            ps.sort();
            (v.assigned_turn, format!("{}({})", k.as_str(), ps.join(",")))
        })
        .collect();
    govs.sort_by_key(|(t, _)| *t);
    tel.governors = govs.into_iter().map(|(_, s)| s).collect();

    tel
}

fn mean_opt(vals: impl Iterator<Item = Option<u32>>) -> (f64, usize, usize) {
    let mut sum = 0.0;
    let mut hit = 0usize;
    let mut tot = 0usize;
    for v in vals {
        tot += 1;
        if let Some(x) = v {
            sum += x as f64;
            hit += 1;
        }
    }
    (if hit > 0 { sum / hit as f64 } else { f64::NAN }, hit, tot)
}

fn fmt_opt(stat: (f64, usize, usize)) -> String {
    if stat.1 == 0 {
        format!("never (0/{})", stat.2)
    } else {
        format!("{:.1} ({}/{})", stat.0, stat.1, stat.2)
    }
}

fn print_summary(
    bot: &str,
    rows: &[GameTelemetry],
    players: usize,
    width: i32,
    height: i32,
    map_script: &str,
    difficulty: &str,
    city_states: usize,
    max_turns: u32,
) {
    let n = rows.len() as f64;
    println!("\n======================================================================");
    println!(
        "BOT: {bot} (N = {} games, {}x{} {map_script}, {}p vs {difficulty} stock, {} CS, Online, base GS, vic=sci+cul+score)",
        rows.len(),
        width,
        height,
        players,
        city_states
    );
    println!("======================================================================");
    println!(
        "{:>4} | {:>6} | {:>6} | {:>7} | {:>7} | {:>8} | {:>8} | {:>7} | {:>7}",
        "Turn", "Cities", "Pop", "Sci", "Cul", "Sci/City", "Sci/Cit", "Prod", "Gold"
    );
    println!("{}", "-".repeat(78));
    for &t in &CURVE_TURNS {
        let pts: Vec<&TurnPoint> = rows.iter().filter_map(|r| r.curve.get(&t)).collect();
        let k = pts.len().max(1) as f64;
        let cities = pts.iter().map(|p| p.cities).sum::<f64>() / k;
        let pop = pts.iter().map(|p| p.pop).sum::<f64>() / k;
        let sci = pts.iter().map(|p| p.science).sum::<f64>() / k;
        let cul = pts.iter().map(|p| p.culture).sum::<f64>() / k;
        let prod = pts.iter().map(|p| p.production).sum::<f64>() / k;
        let gold = pts.iter().map(|p| p.gold).sum::<f64>() / k;
        let spc = if cities > 0.0 { sci / cities } else { 0.0 };
        let spz = if pop > 0.0 { sci / pop } else { 0.0 };
        println!(
            "T{:>3} | {:>6.2} | {:>6.1} | {:>7.1} | {:>7.1} | {:>8.2} | {:>8.2} | {:>7.1} | {:>7.1}",
            t, cities, pop, sci, cul, spc, spz, prod, gold
        );
    }

    println!("\n--- Timing Checkpoints (mean turn when achieved, hit/total) ---");
    println!("  1st Scout:      {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_scout_1))));
    println!("  2nd Scout:      {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_scout_2))));
    println!("  1st Settler:    {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_settler_1))));
    println!("  2nd Settler:    {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_settler_2))));
    println!("  1st City:       {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_city_1))));
    println!("  2nd City:       {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_city_2))));
    println!("  3rd City:       {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_city_3))));
    println!("  1st Builder:    {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_first_builder))));
    println!("  1st Trader:     {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_first_trader))));
    println!("  1st District:   {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_first_district_placed))));
    println!("  Pantheon:       {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_pantheon))));
    println!("  Currency:       {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_currency))));
    println!("  1st Comm Hub:   {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_first_ch))));
    println!("  1st Market:     {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_first_market))));
    println!("  Political Phil: {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_pp))));
    println!("  1st Golden Age: {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_first_golden))));
    println!("  Feudalism:      {}  (owner target: 45-48)", fmt_opt(mean_opt(rows.iter().map(|r| r.t_feudalism))));
    println!("  Apprenticeship: {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_apprenticeship))));
    println!("  Education:      {}", fmt_opt(mean_opt(rows.iter().map(|r| r.t_education))));
    println!(
        "  Cities @ T30/T45/T60: {:.2} / {:.2} / {:.2}",
        rows.iter().map(|r| r.cities_t30 as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.cities_t45 as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.cities_t60 as f64).sum::<f64>() / n,
    );
    let mut cls_ages: BTreeMap<&str, usize> = BTreeMap::new();
    let mut med_ages: BTreeMap<&str, usize> = BTreeMap::new();
    let mut cls_golden = 0usize;
    let mut med_golden_heroic = 0usize;
    let mut med_fi = 0usize;
    let mut early_lt_max = 0usize;
    let mut early_lt_100 = 0usize;
    let mut early_reasons: BTreeMap<String, usize> = BTreeMap::new();
    for r in rows {
        *cls_ages.entry(r.classical_age.as_str()).or_default() += 1;
        *med_ages.entry(r.medieval_age.as_str()).or_default() += 1;
        if r.classical_age == "golden" {
            cls_golden += 1;
        }
        if matches!(r.medieval_age.as_str(), "golden" | "heroic") {
            med_golden_heroic += 1;
            if r.medieval_dedication.contains("free_inquiry") {
                med_fi += 1;
            }
        }
        if r.turns_played < max_turns {
            early_lt_max += 1;
            if r.turns_played < 100 {
                early_lt_100 += 1;
            }
            let who = match r.winner {
                Some(w) if w == r.seat => "seat_won",
                Some(_) => "rival_won",
                None => "no_winner",
            };
            let vtype = r.victory_type.as_deref().unwrap_or("none");
            let alive_s = if r.seat_alive { "alive" } else { "eliminated" };
            *early_reasons
                .entry(format!("{vtype}/{who}/{alive_s}"))
                .or_default() += 1;
        }
    }
    println!(
        "  Classical Ages: {cls_ages:?} ({:.1}% golden)  |  Medieval Ages: {med_ages:?} ({:.1}% golden/heroic, {:.1}% Med Free Inquiry)",
        100.0 * cls_golden as f64 / n,
        100.0 * med_golden_heroic as f64 / n,
        100.0 * med_fi as f64 / n,
    );
    println!(
        "  Early Ends (<T{max_turns}): {early_lt_max}/{} (<T100: {early_lt_100}/{}) | Breakdown: {early_reasons:?}",
        rows.len(),
        rows.len()
    );

    // Era-score telemetry per era transition
    let mut by_era: BTreeMap<usize, Vec<&EraChangeEvent>> = BTreeMap::new();
    for r in rows {
        for ev in &r.era_changes {
            by_era.entry(ev.new_era).or_default().push(ev);
        }
    }
    if !by_era.is_empty() {
        println!("\n--- Era-Score Telemetry at Era Changes ---");
        println!(
            "  {:12} | {:>5} | {:>6} | {:>9} | {:>8} | {:>7} | {:>7} | {:>14}",
            "New Era", "N", "Turn", "Gold/Her%", "EraScore", "DarkThr", "GoldThr", "MissShortfall"
        );
        for (era, evs) in &by_era {
            let era_name = match *era {
                1 => "Classical",
                2 => "Medieval",
                3 => "Renaissance",
                4 => "Industrial",
                5 => "Modern",
                6 => "Atomic",
                7 => "Information",
                _ => "Future",
            };
            let k = evs.len() as f64;
            let mean_turn = evs.iter().map(|e| e.turn as f64).sum::<f64>() / k;
            let mean_score = evs.iter().map(|e| e.era_score as f64).sum::<f64>() / k;
            let mean_dark = evs.iter().map(|e| e.dark_threshold as f64).sum::<f64>() / k;
            let mean_gold = evs.iter().map(|e| e.golden_threshold as f64).sum::<f64>() / k;
            let gh = evs
                .iter()
                .filter(|e| matches!(e.age.as_str(), "golden" | "heroic"))
                .count();
            let missed: Vec<i64> = evs
                .iter()
                .filter(|e| !matches!(e.age.as_str(), "golden" | "heroic"))
                .map(|e| e.shortfall)
                .collect();
            let miss_str = if missed.is_empty() {
                "none (0)".to_string()
            } else {
                let m = missed.iter().sum::<i64>() as f64 / missed.len() as f64;
                format!("{m:.1} (n={})", missed.len())
            };
            println!(
                "  {:12} | {:>5} | {:>6.1} | {:>8.1}% | {:>8.1} | {:>7.1} | {:>7.1} | {:>14}",
                era_name,
                evs.len(),
                mean_turn,
                100.0 * gh as f64 / k,
                mean_score,
                mean_dark,
                mean_gold,
                miss_str,
            );
        }
    }

    println!("\n--- Per-Game Build Totals (mean over {} games) ---", rows.len());
    println!(
        "  CommHub={:.2}  Market={:.2}  Bank={:.2}  TraderBuilt={:.2} (MaxActiveRoutes={:.2}, MaxRoutesToCap={:.2}, EndRoutesToCap={:.1}%)",
        rows.iter().map(|r| r.commercial_hubs as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.markets as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.banks as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.traders_built as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.max_active_routes as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.max_routes_to_capital as f64).sum::<f64>() / n,
        100.0 * rows.iter().map(|r| r.routes_to_capital_share).sum::<f64>() / n,
    );
    println!(
        "  Builder={:.2}  Settler={:.2}  IZ={:.2}  Campus={:.2} (Lib={:.2}, Uni={:.2})  Theater={:.2}",
        rows.iter().map(|r| r.builders_built as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.settlers_built as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.industrial_zones as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.campuses as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.libraries as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.universities as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.theater_squares as f64).sum::<f64>() / n,
    );
    println!(
        "  Walls={:.2}  Wonders={:.2}  GovPlaza={:.2}  AudienceChamber={:.2}",
        rows.iter().map(|r| r.walls as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.wonders as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.gov_plazas as f64).sum::<f64>() / n,
        rows.iter().map(|r| r.audience_chambers as f64).sum::<f64>() / n,
    );

    let mut ded1: BTreeMap<String, usize> = BTreeMap::new();
    let mut ded2: BTreeMap<String, usize> = BTreeMap::new();
    for r in rows {
        if let Some(ref d) = r.first_golden_dedication {
            *ded1.entry(d.clone()).or_default() += 1;
        }
        if let Some(ref d) = r.second_golden_dedication {
            *ded2.entry(d.clone()).or_default() += 1;
        }
    }
    println!("  1st Golden Dedication: {ded1:?}");
    println!("  2nd Golden Dedication: {ded2:?}");
    let mut xtab: BTreeMap<(String, String, String, String), usize> = BTreeMap::new();
    for r in rows {
        let key = (
            if r.classical_age.is_empty() { "none".to_string() } else { r.classical_age.clone() },
            if r.classical_dedication.is_empty() { "none".to_string() } else { r.classical_dedication.clone() },
            if r.medieval_age.is_empty() { "none".to_string() } else { r.medieval_age.clone() },
            if r.medieval_dedication.is_empty() { "none".to_string() } else { r.medieval_dedication.clone() },
        );
        *xtab.entry(key).or_default() += 1;
    }
    println!("  Age x Dedication Cross-Tab (cls_age, cls_ded -> med_age, med_ded: count):");
    for ((ca, cd, ma, md), cnt) in &xtab {
        println!("    {ca:>6} ({cd:<22}) -> {ma:>6} ({md:<22}): {cnt}");
    }

    // E1 pass mark check: sci/citizen >= 2.0 by T65-75 AND sci >= 150 at T75 with >= 8 cities
    let t65_spz = rows
        .iter()
        .filter_map(|r| r.curve.get(&65))
        .map(|p| p.sci_per_citizen)
        .sum::<f64>()
        / n;
    let t75_pts: Vec<&TurnPoint> = rows.iter().filter_map(|r| r.curve.get(&75)).collect();
    let t75_sci = t75_pts.iter().map(|p| p.science).sum::<f64>() / t75_pts.len().max(1) as f64;
    let t75_cities = t75_pts.iter().map(|p| p.cities).sum::<f64>() / t75_pts.len().max(1) as f64;
    let t75_pop = t75_pts.iter().map(|p| p.pop).sum::<f64>() / t75_pts.len().max(1) as f64;
    let t75_spz = if t75_pop > 0.0 { t75_sci / t75_pop } else { 0.0 };
    let pass_spz = t65_spz.max(t75_spz) >= 2.0;
    let pass_t75 = t75_sci >= 150.0 && t75_cities >= 8.0;
    println!(
        "\n  E1 PASS CHECK: T65 sci/cit={:.2}, T75 sci/cit={:.2} (need >=2.0: {}) | T75 sci={:.1} with {:.2} cities (need >=150 & >=8: {}) => {}",
        t65_spz,
        t75_spz,
        if pass_spz { "PASS" } else { "FAIL" },
        t75_sci,
        t75_cities,
        if pass_t75 { "PASS" } else { "FAIL" },
        if pass_spz && pass_t75 { "OVERALL PASS" } else { "OVERALL FAIL" }
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut seeds_n: usize = 8;
    let mut start_seed: u64 = 70_001;
    let mut threads: usize = 4;
    let mut players: usize = 2;
    let mut seats_per_seed: Option<usize> = None;
    let mut width: i32 = 74;
    let mut height: i32 = 46;
    let mut map_script_name: String = "pangaea".to_string();
    let mut difficulty: String = "prince".to_string();
    let mut city_states: usize = 5;
    let mut max_turns: u32 = 120;
    let mut barbarians: bool = false;
    let mut multi_route: bool = false;
    let mut out_path: Option<String> = None;
    let mut bots: Vec<String> = vec!["backbone".to_string(), "moonshot".to_string()];

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => {
                i += 1;
                seeds_n = args[i].parse().expect("invalid --seeds");
            }
            "--start-seed" => {
                i += 1;
                start_seed = args[i].parse().expect("invalid --start-seed");
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("invalid --threads");
            }
            "--players" => {
                i += 1;
                players = args[i].parse().expect("invalid --players");
            }
            "--seats" => {
                i += 1;
                seats_per_seed = Some(args[i].parse().expect("invalid --seats"));
            }
            "--width" => {
                i += 1;
                width = args[i].parse().expect("invalid --width");
            }
            "--height" => {
                i += 1;
                height = args[i].parse().expect("invalid --height");
            }
            "--size" => {
                i += 1;
                let id = args[i].to_lowercase();
                let spec = CIV6_MAP_SIZES
                    .iter()
                    .find(|s| s.id == id)
                    .unwrap_or_else(|| panic!("unknown --size `{id}`"));
                width = spec.width;
                height = spec.height;
            }
            "--map-script" | "--map" => {
                i += 1;
                map_script_name = args[i].clone();
            }
            "--difficulty" => {
                i += 1;
                difficulty = args[i].to_lowercase();
            }
            "--city-states" => {
                i += 1;
                city_states = args[i].parse().expect("invalid --city-states");
            }
            "--turns" => {
                i += 1;
                max_turns = args[i].parse().expect("invalid --turns");
            }
            "--barbarians" => {
                barbarians = true;
            }
            "--experimental-multi-route" => {
                multi_route = true;
            }
            "--bots" => {
                i += 1;
                bots = args[i].split(',').map(|s| s.trim().to_string()).collect();
            }
            "--out" => {
                i += 1;
                out_path = Some(args[i].clone());
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let map_script = MapScript::from_id(&map_script_name)
        .unwrap_or_else(|| panic!("unknown --map-script `{map_script_name}`"));
    let n_seats = seats_per_seed.unwrap_or(players).min(players).max(1);

    let t0 = Instant::now();
    println!(
        "E1 Benchmark: bots={bots:?}, players={players}, seeds={seeds_n} (start={start_seed}, x{n_seats} seats = {} games/bot), threads={threads}, {width}x{height} {map_script_name}, diff={difficulty}, cs={city_states}, turns={max_turns}, barbarians={barbarians}, vic=sci+cul+score",
        seeds_n * n_seats
    );

    let mut jobs: Vec<(String, u64, usize)> = Vec::new();
    for bot in &bots {
        for s in 0..seeds_n {
            let seed = start_seed + s as u64;
            for seat in 0..n_seats {
                jobs.push((bot.clone(), seed, seat));
            }
        }
    }

    let total_jobs = jobs.len();
    let cursor = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<GameTelemetry>> = Mutex::new(Vec::with_capacity(total_jobs));

    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= total_jobs {
                    break;
                }
                let (ref bot, seed, seat) = jobs[idx];
                let tel = run_single_game(
                    bot,
                    "stock",
                    players,
                    width,
                    height,
                    map_script,
                    &difficulty,
                    seed,
                    seat,
                    city_states,
                    max_turns,
                    barbarians,
                    multi_route,
                );
                let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
                if finished % 4 == 0 || finished == total_jobs {
                    eprintln!(
                        "[e1] {finished}/{total_jobs} done ({:.1}s) last={bot} s={seed} seat={seat} T75_sci={:.1} cities_T60={} turns={}",
                        t0.elapsed().as_secs_f64(),
                        tel.curve.get(&75).map_or(0.0, |p| p.science),
                        tel.cities_t60,
                        tel.turns_played
                    );
                }
                results.lock().unwrap().push(tel);
            });
        }
    });

    let all = results.into_inner().unwrap();
    for bot in &bots {
        let subset: Vec<GameTelemetry> = all.iter().filter(|r| r.bot == *bot).cloned().collect();
        print_summary(
            bot,
            &subset,
            players,
            width,
            height,
            &map_script_name,
            &difficulty,
            city_states,
            max_turns,
        );
    }

    if let Some(path) = out_path {
        let json = serde_json::to_string_pretty(&all).expect("serialize json");
        std::fs::write(&path, json).expect("write json");
        println!("\nWrote detailed per-game JSON to {path}");
    }
    println!("\nTotal elapsed: {:.1}s", t0.elapsed().as_secs_f64());
}

//! Open-loop replay of a real Civilization VI game on its own decoded map.
//!
//! Inputs (made by `tools/civ6_owner_game.py script`):
//!   --map    a decoded save (`tools/civ6_save_map.py --out`)
//!   --script per-turn human actions: city foundings, production per city,
//!            research and civic choices, builder improvements, pantheon,
//!            districts with their plots, starting units.
//! Every other seat is passive (no units, no cities). Each turn the binary
//! prints one JSON line with the human player's state at the START of the
//! turn (what the game's Player_Stats.csv row for that turn holds) and, per
//! city, the production its end of turn added (City_BuildQueue.csv's row).
//!
//!   owner_replay --map map01.json --script script.json --turns 30 \
//!       [--speed online] [--difficulty deity] [--mods mods/bbg-7.5.1-min] \
//!       [--worked DIR] > replay.jsonl
//!
//! --mods   rule overlays (comma-separated), loaded before the game exists;
//!          the BBG overlay also switches on its engine rules.
//! --worked a folder of decoded saves (`mapNN.json` per turn, with each
//!          city's `worked`/`locked` plots): on turn N every city at a decoded
//!          city's plot works exactly the decoded plots when their count fits
//!          its population (the owner's tile choices are in the saves, not
//!          the logs); otherwise the citizen governor chooses.

use civvis::game::{Action, Game, GameOptions, Item};
use civvis::name::Name;
use civvis::owner_replay::{
    align_owned_plots, apply_decoded_map, blank_game, force_worked_plots, place_decoded_cities,
    place_unit, teleport_unit, DecodedMap,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Deserialize, Default)]
struct Script {
    #[serde(default)]
    players: Vec<String>,
    #[serde(default)]
    start_units: Vec<StartUnit>,
    /// Techs known (for --state).
    #[serde(default)]
    techs: Vec<String>,
    /// Civics known (for --state).
    #[serde(default)]
    civics: Vec<String>,
    /// Items the save's cities have already completed (for --state):
    /// districts and wonders with their plots, buildings.
    #[serde(default)]
    items: Vec<Produce>,
    /// Government and policy cards in force (for --state; cards inferred).
    #[serde(default)]
    government: Option<String>,
    #[serde(default)]
    policies: Vec<String>,
    /// Trade routes running (for --state), origin and destination plots.
    #[serde(default)]
    routes: Vec<Route>,
    /// Pantheon belief already founded (for --state).
    #[serde(default)]
    pantheon: Option<String>,
    /// The save's turn (for --state): governors' establishment is judged
    /// against it.
    #[serde(default)]
    turn: Option<u32>,
    /// Governors of ours as the save has them (for --state).
    #[serde(default)]
    governors: Vec<SavedGovernor>,
    /// City-states and the envoys in them (for --state).
    #[serde(default)]
    city_states: Vec<SavedCityState>,
    /// Trade route slots from Great People already activated (for --state):
    /// Ibn Fadlan and Zhang Qian each grant one (GREATPERSON_HAVE_A_FREE_TRADE_ROUTE).
    #[serde(default)]
    great_person_trade_capacity: i64,
    /// What each city produces this turn (for --state): its per-item
    /// production multiplier is printed (policy cards like Colonization).
    #[serde(default)]
    producing: Vec<Produce>,
    #[serde(default)]
    turns: BTreeMap<u32, TurnScript>,
    /// The human's age (for --state): "golden", "dark", "heroic" or
    /// "normal", from DynamicEmpires.csv at the last era change.
    #[serde(default)]
    age: Option<String>,
    /// Dedications chosen at the last era change (for --state), CIVVIS
    /// names (`pen_brush_and_voice`).
    #[serde(default)]
    dedications: Vec<String>,
}

#[derive(Deserialize)]
struct SavedCityState {
    /// CIVVIS roster name (`Singapore`).
    name: String,
    /// Ours.
    envoys: i64,
    /// The most any rival has; seat 1 holds them.
    #[serde(default)]
    rival_envoys: i64,
}

#[derive(Deserialize)]
struct SavedGovernor {
    /// CIVVIS name (`magnus`).
    governor: String,
    /// The plot of the city it is assigned to.
    city: (i32, i32),
    #[serde(default)]
    promotions: Vec<String>,
    #[serde(default)]
    established: bool,
}

#[derive(Deserialize)]
struct StartUnit {
    kind: String,
    x: i32,
    y: i32,
}

#[derive(Deserialize, Default)]
struct TurnScript {
    #[serde(default)]
    found: Vec<(i32, i32)>,
    #[serde(default)]
    research: Option<String>,
    #[serde(default)]
    civic: Option<String>,
    /// City founding plot -> the item it produces at the end of this turn.
    #[serde(default)]
    produce: Vec<Produce>,
    #[serde(default)]
    improve: Vec<Improve>,
    #[serde(default)]
    pantheon: Option<String>,
    #[serde(default)]
    government: Option<String>,
    /// Policy cards slotted this turn (the log carries no card ids: inferred).
    #[serde(default)]
    policies: Vec<String>,
    /// Trade routes the owner started this turn (origin and destination plots).
    #[serde(default)]
    trade: Vec<Route>,
}

#[derive(Deserialize, Clone)]
struct Route {
    origin: (i32, i32),
    dest: (i32, i32),
    /// A foreign destination (for --state): the CIVVIS roster name of the
    /// city-state whose city stands on `dest`, or "major" for another
    /// civilization's city (seated on the stand-in rival, seat 1). The city is
    /// placed there when the board has none.
    #[serde(default)]
    foreign: Option<String>,
}

/// Start a trade route from `origin` to `dest` (both player 0's cities): an
/// idle trader of ours is moved to the origin, or one is put there when the
/// replay has none (its production ran late). Returns (ok, error, supplied).
fn start_route(game: &mut Game, r: &Route) -> (bool, Option<String>, bool) {
    start_route_to(game, r, &BTreeMap::new())
}

/// As [`start_route`], for a destination that may be foreign: a city-state's
/// city (its seat from `seats`, by roster name) or a major civilization's
/// (seat 1), placed on `dest` when the board has no city there.
fn start_route_to(game: &mut Game, r: &Route, seats: &BTreeMap<String, usize>) -> (bool, Option<String>, bool) {
    let dest = match &r.foreign {
        None => city_at(game, r.dest.0, r.dest.1),
        Some(kind) => {
            let pos = civvis::hex::offset_to_axial(r.dest.0, r.dest.1);
            let standing = game.cities.iter().find(|(_, c)| c.pos == pos).map(|(id, _)| *id);
            let seat = if kind == "major" { Some(1) } else { seats.get(kind).copied() };
            match (standing, seat) {
                (Some(id), _) => Some(id),
                (None, Some(seat)) => Some(game.place_city(seat, pos, None)),
                (None, None) => return (false, Some(format!("no seat for {kind}")), false),
            }
        }
    };
    let Some(dest) = dest else {
        return (false, Some("destination is not one of our cities".into()), false);
    };
    if city_at(game, r.origin.0, r.origin.1).is_none() {
        return (false, Some("origin is not one of our cities".into()), false);
    }
    let trader = game
        .units
        .iter()
        .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "trader")
        .map(|(id, _)| *id);
    let (unit, supplied) = match trader {
        Some(unit) => {
            teleport_unit(game, unit, r.origin.0, r.origin.1);
            (unit, false)
        }
        None => (place_unit(game, "trader", 0, r.origin.0, r.origin.1), true),
    };
    // A saved route ran, so the host allowed it: the engine's fixed range
    // limit yields to that evidence the way it yields to a host offer.
    let origin = city_at(game, r.origin.0, r.origin.1).expect("origin checked above");
    let offered = r.foreign.is_some()
        && !game.observed_route_options.contains_key(&(origin, dest));
    if offered {
        std::sync::Arc::make_mut(&mut game.observed_route_options).insert((origin, dest), Default::default());
    }
    let res = game.apply(0, &Action::TradeRoute { unit, city: dest });
    if offered {
        std::sync::Arc::make_mut(&mut game.observed_route_options).remove(&(origin, dest));
    }
    (res.is_ok(), res.err().map(|e| format!("{e:?}")), supplied)
}

#[derive(Deserialize)]
struct Produce {
    city: (i32, i32),
    item: String,
    #[serde(default)]
    at: Option<(i32, i32)>,
}

#[derive(Deserialize)]
struct Improve {
    x: i32,
    y: i32,
    improvement: String,
}

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn short(name: &str, prefix: &str) -> String {
    name.strip_prefix(prefix).unwrap_or(name).to_ascii_lowercase()
}

/// The Civ 6 queue item as a CIVVIS production item, or why not. Names go
/// through the mirror's Civ 6 vocabulary (`civvis::mirror::civvis_node_name`):
/// tier-named Government Plaza buildings (`BUILDING_GOV_TALL` is the Audience
/// Chamber), `DISTRICT_THEATER` (Theater Square), unique units filed under
/// their civilization (`UNIT_ROMAN_LEGION`), `BUILDING_CASTLE`, the museums
/// and the district projects (`PROJECT_ENHANCE_DISTRICT_CAMPUS`).
fn item(game: &Game, name: &str, at: Option<(i32, i32)>) -> Result<Item, String> {
    use civvis::mirror::{civvis_node_name, civvis_project_name};
    let rules = &game.rules;
    if name.starts_with("UNIT_") {
        return civvis_node_name(&rules.units, name, "UNIT_")
            .map(|unit| Item::Unit { unit: Name::new(&unit) })
            .ok_or(format!("unit {name} not in rules"));
    }
    if name.starts_with("DISTRICT_") {
        let district = civvis_node_name(&rules.districts, name, "DISTRICT_")
            .ok_or(format!("district {name} not in rules"))?;
        let (x, y) = at.ok_or(format!("district {district} has no decoded plot"))?;
        return Ok(Item::District {
            district: Name::new(&district),
            pos: civvis::hex::offset_to_axial(x, y),
        });
    }
    if name.starts_with("BUILDING_") {
        // Buildings first, as the mirror does: `BUILDING_TEMPLE` must not
        // reach the Temple of Artemis through the unique-prefix rule.
        if let Some(building) = civvis_node_name(&rules.buildings, name, "BUILDING_") {
            return Ok(Item::Building { building: Name::new(&building) });
        }
        let wonder = civvis_node_name(&rules.wonders, name, "BUILDING_")
            .ok_or(format!("building {name} not in rules"))?;
        let (x, y) = at.ok_or(format!("wonder {wonder} has no decoded plot"))?;
        return Ok(Item::Wonder {
            wonder: Name::new(&wonder),
            pos: civvis::hex::offset_to_axial(x, y),
        });
    }
    if name.starts_with("PROJECT_") {
        return civvis_project_name(rules, name)
            .map(|project| Item::Project { project: Name::new(&project) })
            .ok_or(format!("project {name} not in rules"));
    }
    Err(format!("unhandled item {name}"))
}

fn item_key(item: &Item) -> String {
    match item {
        Item::Unit { unit } => format!("unit:{unit}"),
        Item::Building { building } => format!("building:{building}"),
        Item::District { district, .. } => format!("district:{district}"),
        Item::Wonder { wonder, .. } => format!("wonder:{wonder}"),
        Item::Project { project } => format!("project:{project}"),
        other => format!("{other:?}"),
    }
}

fn city_at(game: &Game, x: i32, y: i32) -> Option<u32> {
    let pos = civvis::hex::offset_to_axial(x, y);
    game.cities.iter().find(|(_, c)| c.owner == 0 && c.pos == pos).map(|(id, _)| *id)
}

/// The cheapest tech (or civic) the engine lets player 0 start now.
fn cheapest(game: &Game, tech: bool) -> Option<Name> {
    let mut nodes: Vec<(f64, Name)> = if tech {
        game.rules.techs.iter().map(|(n, t)| (t.cost, n.clone())).collect()
    } else {
        game.rules.civics.iter().map(|(n, t)| (t.cost, n.clone())).collect()
    };
    nodes.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.as_str().cmp(b.1.as_str())));
    for (_, name) in nodes {
        let mut probe = game.clone();
        let action = if tech { Action::Research { tech: name.clone() } } else { Action::Civic { civic: name.clone() } };
        if probe.apply(0, &action).is_ok() {
            return Some(name);
        }
    }
    None
}

/// Start researching `node` (a tech, or a civic when `tech` is false). When
/// the engine refuses because another node is under way, that node's
/// progress goes into `bank`, the slot is emptied and `node` is started with
/// whatever `bank` held for it. Returns (ok, error, whether it banked).
fn switch_node(game: &mut Game, bank: &mut BTreeMap<String, f64>, node: &str, tech: bool) -> (bool, Option<String>, bool) {
    let action = if tech { Action::Research { tech: Name::new(node) } } else { Action::Civic { civic: Name::new(node) } };
    let first = game.apply(0, &action);
    if first.is_ok() {
        let p = &mut game.players[0];
        let restored = bank.remove(node).unwrap_or(0.0);
        if tech { p.research_progress = p.research_progress.max(restored) } else { p.civic_progress = p.civic_progress.max(restored) }
        return (true, None, false);
    }
    let p = &game.players[0];
    let (current, progress) = if tech { (p.research.clone(), p.research_progress) } else { (p.civic.clone(), p.civic_progress) };
    let Some(current) = current else {
        return (false, first.err().map(|e| format!("{e:?}")), false);
    };
    let mut probe = game.clone();
    if tech { probe.players[0].research = None; probe.players[0].research_progress = 0.0 } else { probe.players[0].civic = None; probe.players[0].civic_progress = 0.0 }
    if let Err(e) = probe.apply(0, &action) {
        return (false, Some(format!("{e:?}")), false);
    }
    bank.insert(current, progress);
    *game = probe;
    let restored = bank.remove(node).unwrap_or(0.0);
    let p = &mut game.players[0];
    if tech { p.research_progress = p.research_progress.max(restored) } else { p.civic_progress = p.civic_progress.max(restored) }
    (true, None, true)
}

/// Every seat ends its turn once; true when the game rolled to `turn + 1`.
fn advance(game: &mut Game) -> bool {
    let target = game.turn + 1;
    for _ in 0..game.players.len().max(1) * 2 {
        if game.turn >= target && game.current == 0 {
            return true;
        }
        let pid = game.current;
        if game.apply(pid, &Action::EndTurn).is_err() {
            return false;
        }
    }
    game.turn >= target && game.current == 0
}

/// Centre, worked tiles (offset coordinates) and districts behind a city's yields.
fn ledger_json(game: &Game, cid: u32) -> Value {
    let l = game.city_yield_ledger(cid);
    let off = |p: &civvis::Pos| {
        let (x, y) = civvis::hex::axial_to_offset(p.0, p.1);
        [x, y]
    };
    let y6 = |y: &civvis::rules::Yields| [y.food, y.production, y.gold, y.science, y.culture, y.faith];
    json!({
        "center": y6(&l.center),
        "tiles": l.tiles.iter().map(|(p, y)| json!({"at": off(p), "fpgscf": y6(y)})).collect::<Vec<_>>(),
        "districts": l.districts.iter().map(|(n, p, y)| json!({"d": n, "at": off(p), "fpgscf": y6(y)})).collect::<Vec<_>>(),
        "owned": game.cities[&cid].owned_tiles.iter().map(|p| json!({"at": off(p), "fpgscf": y6(&game.modeled_tile_yields(*p))})).collect::<Vec<_>>(),
    })
}

fn snapshot(game: &Game) -> Value {
    let p = &game.players[0];
    let mut totals = BTreeMap::from([
        ("food", 0.0),
        ("production", 0.0),
        ("science", 0.0),
        ("culture", 0.0),
        ("gold", 0.0),
        ("faith", 0.0),
    ]);
    let mut cities = vec![];
    let mut pop = 0;
    let mut owned = 0;
    for (cid, city) in game.cities.iter().filter(|(_, c)| c.owner == 0) {
        let y = game.city_yields_model(*cid);
        for (k, v) in [
            ("food", y.food),
            ("production", y.production),
            ("science", y.science),
            ("culture", y.culture),
            ("gold", y.gold),
            ("faith", y.faith),
        ] {
            *totals.get_mut(k).unwrap() += v;
        }
        pop += city.pop;
        owned += city.owned_tiles.len();
        let (x, yy) = civvis::hex::axial_to_offset(city.pos.0, city.pos.1);
        cities.push(json!({
            "name": city.name, "x": x, "y": yy, "pop": city.pop, "food_store": city.food,
            "progress": city.production, "producing": city.queue.first().map(item_key),
            "yields": {"food": y.food, "production": y.production, "science": y.science,
                       "culture": y.culture, "gold": y.gold, "faith": y.faith},
            "ledger": ledger_json(game, *cid),
        }));
    }
    json!({
        "turn": game.turn,
        "cities": cities.len(), "population": pop, "tiles_owned": owned,
        "techs": p.techs.len(), "civics": p.civics.len(),
        "gold_balance": p.gold, "faith_balance": p.faith,
        "research": p.research, "civic": p.civic,
        "yields": totals, "gold_per_turn_field": p.gold_per_turn,
        // Phase 9: gross Gold is `yields.gold` (Player_Stats' Gold column, P3.2);
        // the treasury pays maintenance out of it.
        "maintenance": {"units": game.unit_gold_maintenance(0),
                        "infrastructure": game.infrastructure_gold_maintenance(0)},
        "era_score": p.era_score, "age": p.age,
        // Historic moments awarded so far this game (moment -> count), to
        // diff against DynamicEmpires.csv moment by moment.
        "moments": p.counters.iter()
            .filter_map(|(k, v)| k.strip_prefix("historic_moment_awards:").map(|m| (m.to_string(), *v)))
            .collect::<BTreeMap<String, i64>>(),
        "city_list": cities,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(mods) = arg(&args, "--mods") {
        let loaded = civvis::mods::activate(&civvis::mods::parse_arg(&mods)).expect("load --mods");
        eprintln!("mods: {:?}", loaded.iter().map(|m| (&m.name, &m.files)).collect::<Vec<_>>());
    }
    let map: DecodedMap = serde_json::from_str(
        &std::fs::read_to_string(arg(&args, "--map").expect("--map")).expect("read map"),
    )
    .expect("parse map");
    let script: Script = serde_json::from_str(
        &std::fs::read_to_string(arg(&args, "--script").expect("--script")).expect("read script"),
    )
    .expect("parse script");
    let turns: u32 = arg(&args, "--turns").and_then(|t| t.parse().ok()).unwrap_or(30);
    let players = script.players.len().max(2);
    let mut options = GameOptions::new(players, map.width, map.height, 1, 500, 0);
    options.barbarians = false;
    options.speed = arg(&args, "--speed").unwrap_or_else(|| "online".into());
    options.difficulty = arg(&args, "--difficulty").unwrap_or_else(|| "deity".into());
    options.human_seats = [0usize].into_iter().collect();
    if !script.players.is_empty() {
        options.civs = script.players.clone();
    }
    let mut game = blank_game(options);
    let report = apply_decoded_map(&mut game, &map);
    eprintln!(
        "map: rivers {} cliffs {} (refused {}), vocabulary misses {:?}",
        report.rivers_written, report.cliffs_written, report.cliffs_refused, report.misses
    );
    eprintln!(
        "seats: {:?}; speed {:?}; difficulty {}",
        game.players.iter().map(|p| p.civ.clone()).collect::<Vec<_>>(),
        game.game_speed,
        game.difficulty
    );
    // --state: the board as one autosave has it (cities, population, owned
    // plots), printed once with every city's centre, city-level and owned-tile
    // yields; no turn is played.
    if args.iter().any(|a| a == "--state") {
        for t in &script.techs {
            game.players[0].techs.insert(Name::new(&short(t, "TECH_")));
        }
        // Civics before the cities: a civic-gated founding effect (BBG's
        // Trajan Monument) is decided when the city is placed.
        for c in &script.civics {
            game.players[0].civics.insert(Name::new(&short(c, "CIVIC_")));
        }
        let placed = place_decoded_cities(&mut game, &map, 0);
        let mut loaded = vec![];
        for p in &script.items {
            let Some(cid) = city_at(&game, p.city.0, p.city.1) else {
                loaded.push(json!({"item": p.item, "city": p.city, "error": "no city"}));
                continue;
            };
            match item(&game, &p.item, p.at) {
                Ok(it) => {
                    let ok = game.complete_saved_item(0, cid, &it);
                    loaded.push(json!({"item": p.item, "city": p.city, "ok": ok}));
                }
                Err(why) => loaded.push(json!({"item": p.item, "city": p.city, "error": why})),
            }
        }
        if let Some(belief) = &script.pantheon {
            game.players[0].faith = game.players[0].faith.max(1_000.0);
            let r = game.apply(0, &Action::ChoosePantheon { belief: Name::new(&short(belief, "BELIEF_")) });
            game.players[0].faith = 0.0;
            loaded.push(json!({"pantheon": belief, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        if script.great_person_trade_capacity != 0 {
            *game.players[0]
                .counters
                .entry("great_person_trade_capacity".into())
                .or_default() += script.great_person_trade_capacity;
            loaded.push(json!({"great_person_trade_capacity": script.great_person_trade_capacity, "ok": true}));
        }
        // City-states before routes: a route may run to a city-state's city.
        let mut cs_seats: BTreeMap<String, usize> = BTreeMap::new();
        for cs in &script.city_states {
            match game.load_saved_city_state(&cs.name, 0, cs.envoys, 1, cs.rival_envoys) {
                Ok(seat) => {
                    cs_seats.insert(cs.name.clone(), seat);
                    loaded.push(json!({"city_state": cs.name, "ok": true, "envoys": cs.envoys,
                        "rival_envoys": cs.rival_envoys, "suzerain": game.suzerain_of(seat)}))
                }
                Err(why) => loaded.push(json!({"city_state": cs.name, "error": why})),
            }
        }
        for route in &script.routes {
            let (ok, err, _) = start_route_to(&mut game, route, &cs_seats);
            loaded.push(json!({"route": [route.origin, route.dest], "foreign": route.foreign, "ok": ok, "err": err}));
        }
        if let Some(gov) = &script.government {
            let r = game.apply(0, &Action::Government { government: Name::new(&short(gov, "GOVERNMENT_")) });
            loaded.push(json!({"government": gov, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        for policy in &script.policies {
            let r = game.apply(0, &Action::SlotPolicy { policy: Name::new(&short(policy, "POLICY_")) });
            loaded.push(json!({"policy": policy, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        if let Some(turn) = script.turn {
            game.turn = turn;
        }
        if let Some(age) = &script.age {
            game.players[0].age = age.clone();
            game.players[0].dedications = script.dedications.iter().cloned().collect();
            loaded.push(json!({"age": age, "dedications": script.dedications, "ok": true}));
        }
        for g in &script.governors {
            // Amani sits in a city-state's city, placed above when a route
            // runs there.
            let anywhere = || {
                let pos = civvis::hex::offset_to_axial(g.city.0, g.city.1);
                game.cities.iter().find(|(_, c)| c.pos == pos).map(|(id, _)| *id)
            };
            let Some(cid) = city_at(&game, g.city.0, g.city.1).or_else(anywhere) else {
                loaded.push(json!({"governor": g.governor, "city": g.city, "error": "no city of ours there"}));
                continue;
            };
            match game.load_saved_governor(0, &g.governor, cid, &g.promotions, g.established) {
                Ok(unknown) => {
                    // The script's envoy count for this city-state already
                    // holds Amani's Messenger envoys, which the engine adds
                    // again for an established Amani: take them out once.
                    let minor = game.cities[&cid].owner;
                    if g.governor == "amani" && g.established && minor != 0 {
                        let mut extra = game.rules.governors["amani"]
                            .effects
                            .get("city_state_envoys")
                            .copied()
                            .unwrap_or(0.0) as i64;
                        for entry in game.players[0].envoys.iter_mut().filter(|e| e.0 == minor) {
                            let take = extra.min(entry.1);
                            entry.1 -= take;
                            extra -= take;
                        }
                    }
                    loaded.push(json!({"governor": g.governor, "city": g.city, "ok": true,
                        "established": g.established, "promotions_not_in_rules": unknown}))
                }
                Err(why) => loaded.push(json!({"governor": g.governor, "city": g.city, "error": why})),
            }
        }
        // What each city is producing this turn goes in its queue: some
        // yields only apply to the item under way (Industrial and
        // Militaristic city-state envoys).
        for p in &script.producing {
            if let (Some(cid), Ok(it)) = (city_at(&game, p.city.0, p.city.1), item(&game, &p.item, p.at)) {
                game.cities.get_mut(&cid).unwrap().queue = vec![it];
            }
        }
        // Items and policies change nothing about which plots are worked:
        // re-apply the decoded assignment (a completed district may sit on a
        // plot the governor would otherwise have used).
        for (save_id, cid) in &placed {
            if let Some(d) = map.cities.iter().find(|c| c.id == *save_id && c.owner == Some(0)) {
                force_worked_plots(&mut game, *cid, d);
            }
        }
        let mut cities = vec![];
        for (save_id, cid) in placed {
            let y = game.city_yields_model(cid);
            let l = game.city_yield_ledger(cid);
            let worked = l.tiles.iter().fold((0.0, 0.0), |a, (_, t)| (a.0 + t.food, a.1 + t.production));
            let c = &game.cities[&cid];
            let (x, yy) = civvis::hex::axial_to_offset(c.pos.0, c.pos.1);
            let item_mult = script
                .producing
                .iter()
                .find(|p| p.city == (x, yy))
                .and_then(|p| item(&game, &p.item, p.at).ok())
                .map(|it| game.item_prod_mult(0, cid, Some(&it)));
            cities.push(json!({"save_id": save_id, "name": c.name, "x": x, "y": yy, "pop": c.pop,
                "item_mult": item_mult,
                "total": {"food": y.food, "production": y.production, "science": y.science,
                          "culture": y.culture, "gold": y.gold, "faith": y.faith},
                "city_level_food": y.food - l.center.food - worked.0,
                "city_level_production": y.production - l.center.production - worked.1,
                "forced_worked": game.observed_city_worked_tiles.contains_key(&cid),
                "amenity_surplus": game.city_amenity_surplus(c),
                "amenity_local": game.city_local_amenities(c),
                "amenity_luxury": game.city_luxury_amenities(c),
                "amenity_needed": game.city_amenities_needed(c),
                "buildings": c.buildings.iter().map(|b| b.as_str().to_string()).collect::<Vec<_>>(),
                "ledger": ledger_json(&game, cid)}));
        }
        let luxuries: Vec<Value> = game
            .luxury_amenity_reaches(0)
            .into_iter()
            .map(|(name, reach)| json!([name.as_str(), reach]))
            .collect();
        println!("{}", json!({"cities": cities, "loaded": loaded, "luxuries": luxuries}));
        return;
    }
    // --food-bias X: the seat's citizen food bias (0 = engine default). The
    // owner's tile choices are not in the logs or decoded from the saves, so
    // this is the one knob that stands in for "the owner fed growth".
    if let Some(bias) = arg(&args, "--food-bias").and_then(|b| b.parse::<f64>().ok()) {
        game.players[0].citizen_food_bias = bias;
    }
    let mut settlers = vec![];
    for u in &script.start_units {
        let id = place_unit(&mut game, &u.kind, 0, u.x, u.y);
        if u.kind == "settler" {
            settlers.push(id);
        }
    }
    let empty = TurnScript::default();
    let mut want_tech: Option<String> = None;
    let mut tech_bank: BTreeMap<String, f64> = BTreeMap::new();
    let mut civic_bank: BTreeMap<String, f64> = BTreeMap::new();
    let mut want_civic: Option<String> = None;
    let worked_dir = arg(&args, "--worked");
    let mut forced_total = (0usize, 0usize);
    while game.turn <= turns {
        let t = game.turn;
        let ts = script.turns.get(&t).unwrap_or(&empty);
        let mut events: Vec<Value> = vec![];
        // The owner's worked plots for this turn, from the save at its start.
        let mut forced = vec![];
        if let Some(dir) = &worked_dir {
            let path = std::path::Path::new(dir).join(format!("map{t:02}.json"));
            if let Ok(text) = std::fs::read_to_string(&path) {
                let decoded: DecodedMap = serde_json::from_str(&text).expect("parse --worked map");
                for d in decoded.cities.iter().filter(|c| c.owner == Some(0)) {
                    if let Some(cid) = city_at(&game, d.x, d.y) {
                        let aligned = align_owned_plots(&mut game, cid, &decoded, d);
                        let ok = force_worked_plots(&mut game, cid, d);
                        forced_total.1 += 1;
                        forced_total.0 += usize::from(ok);
                        forced.push(json!({"city": [d.x, d.y], "applied": ok, "borders_aligned": aligned,
                                           "decoded": d.citizen_plots().len(), "pop": game.cities[&cid].pop}));
                    }
                }
            }
        }
        if !forced.is_empty() {
            events.push(json!({"worked": forced}));
        }
        // Government and cards scheduled for this turn are in force from its
        // start: a change made during turn c is already in the logged
        // start-of-turn stats of turn c + 1, which is where the script puts it.
        if let Some(gov) = &ts.government {
            let r = game.apply(0, &Action::Government { government: Name::new(&short(gov, "GOVERNMENT_")) });
            events.push(json!({"government": gov, "ok": r.is_ok()}));
        }
        // A turn's `policies` is the whole card set in force from then on:
        // cards no longer listed are unslotted first (a swap such as
        // Colonization for Urban Planning), cards already slotted stay.
        if !ts.policies.is_empty() {
            let want: Vec<Name> = ts.policies.iter().map(|p| Name::new(&short(p, "POLICY_"))).collect();
            let gone: Vec<Name> = game.players[0].policies.iter().copied().filter(|p| !want.contains(p)).collect();
            for policy in gone {
                let r = game.apply(0, &Action::UnslotPolicy { policy });
                events.push(json!({"unslot": policy.as_str(), "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
            }
        }
        for policy in &ts.policies {
            let name = Name::new(&short(policy, "POLICY_"));
            if game.players[0].policies.contains(&name) {
                continue;
            }
            let r = game.apply(0, &Action::SlotPolicy { policy: name });
            events.push(json!({"policy": policy, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        let start = snapshot(&game);
        // Foundings: any settler of ours, moved to the logged plot.
        for &(x, y) in &ts.found {
            let settler = game
                .units
                .iter()
                .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "settler")
                .map(|(id, _)| *id);
            // The log says the owner founded a city here this turn. When the
            // replay has no settler (its production ran late), one is put on
            // the plot so the founding still happens; the event says so.
            let (unit, supplied) = match settler {
                Some(unit) => (unit, false),
                None => (place_unit(&mut game, "settler", 0, x, y), true),
            };
            if supplied {
                events.push(json!({"found": [x, y], "settler_supplied_by_log": true}));
            }
            teleport_unit(&mut game, unit, x, y);
            let r = game.apply(0, &Action::FoundCity { unit });
            events.push(json!({"found": [x, y], "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        if let Some(belief) = &ts.pantheon {
            let action = Action::ChoosePantheon { belief: Name::new(&short(belief, "BELIEF_")) };
            let mut r = game.apply(0, &action);
            // The log says the owner founded it this turn: when the replay's
            // faith is short (its faith income is not modelled exactly), the
            // missing faith is supplied and the event says so.
            let mut supplied = 0.0;
            if r.is_err() {
                let need = game.pantheon_faith_cost();
                if game.players[0].faith < need {
                    supplied = need - game.players[0].faith;
                    game.players[0].faith = need;
                    r = game.apply(0, &action);
                }
            }
            events.push(json!({"pantheon": belief, "ok": r.is_ok(), "faith_supplied_by_log": supplied,
                               "err": r.err().map(|e| format!("{e:?}"))}));
        }

        // The owner's latest research / civic choice stays pending until the
        // engine takes it: CIVVIS refuses a switch while a node is under way
        // (it models per-node research banks only for mirrored games), so the
        // choice lands when the current node completes. An empty slot with no
        // logged choice takes the cheapest available node (the game's first
        // civic, Code of Laws, is never sent as a command).

        if let Some(tech) = &ts.research {
            want_tech = Some(short(tech, "TECH_"));
        }
        if let Some(civic) = &ts.civic {
            want_civic = Some(short(civic, "CIVIC_"));
        }
        // A switch away from a node under way keeps that node's progress
        // (Civ 6 banks every node; the engine does so only for mirrored
        // games), so the driver banks it here and restores it on return.
        if let Some(tech) = want_tech.clone() {
            if game.players[0].techs.contains(&Name::new(&tech)) {
                want_tech = None;
            } else if game.players[0].research.as_deref() != Some(tech.as_str()) {
                let (ok, err, banked) = switch_node(&mut game, &mut tech_bank, &tech, true);
                events.push(json!({"research": tech, "ok": ok, "err": err, "banked": banked}));
            }
        }
        if let Some(civic) = want_civic.clone() {
            if game.players[0].civics.contains(&Name::new(&civic)) {
                want_civic = None;
            } else if game.players[0].civic.as_deref() != Some(civic.as_str()) {
                let (ok, err, banked) = switch_node(&mut game, &mut civic_bank, &civic, false);
                events.push(json!({"civic": civic, "ok": ok, "err": err, "banked": banked}));
            }
        }
        if game.players[0].research.is_none() {
            if let Some(t) = cheapest(&game, true) {
                let ok = game.apply(0, &Action::Research { tech: t.clone() }).is_ok();
                events.push(json!({"research_default": t.as_str(), "ok": ok}));
            }
        }
        if game.players[0].civic.is_none() {
            if let Some(c) = cheapest(&game, false) {
                let ok = game.apply(0, &Action::Civic { civic: c.clone() }).is_ok();
                events.push(json!({"civic_default": c.as_str(), "ok": ok}));
            }
        }
        for route in &ts.trade {
            let (ok, err, supplied) = start_route(&mut game, route);
            events.push(json!({"trade": [route.origin, route.dest], "ok": ok, "err": err,
                               "trader_supplied_by_log": supplied}));
        }
        for imp in &ts.improve {
            let builder = game
                .units
                .iter()
                .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "builder")
                .map(|(id, _)| *id);
            // The log says the owner's builder worked this plot. When the
            // replay has none (a builder from a goody hut, or production
            // running late), one is put there; the event says so.
            let (unit, supplied) = match builder {
                Some(unit) => (unit, false),
                None => (place_unit(&mut game, "builder", 0, imp.x, imp.y), true),
            };
            teleport_unit(&mut game, unit, imp.x, imp.y);
            // REMOVE_FEATURE is the chop or clear the plot's feature takes.
            let what = match short(&imp.improvement, "IMPROVEMENT_").as_str() {
                "remove_feature" => {
                    let pos = civvis::hex::offset_to_axial(imp.x, imp.y);
                    match game.map.tiles.get(&pos).and_then(|t| t.feature.as_deref()) {
                        Some("forest") => "chop_woods".to_string(),
                        Some("jungle") => "chop_rainforest".to_string(),
                        Some("marsh") => "clear_marsh".to_string(),
                        other => format!("remove_feature:{}", other.unwrap_or("none")),
                    }
                }
                other => other.to_string(),
            };
            let known = matches!(what.as_str(), "chop_woods" | "chop_rainforest" | "clear_marsh" | "harvest_resource")
                || game.rules.improvements.contains_key(what.as_str());
            if !known {
                events.push(json!({"improve": [imp.x, imp.y], "what": what, "error": "not an improvement or operation"}));
                continue;
            }
            let r = game.apply(0, &Action::Improve { unit, improvement: Name::new(&what) });
            events.push(json!({"improve": [imp.x, imp.y], "what": what, "ok": r.is_ok(),
                               "builder_supplied_by_log": supplied,
                               "err": r.err().map(|e| format!("{e:?}"))}));
        }
        for p in &ts.produce {
            let Some(cid) = city_at(&game, p.city.0, p.city.1) else {
                events.push(json!({"produce": p.item, "city": p.city, "error": "no city"}));
                continue;
            };
            match item(&game, &p.item, p.at) {
                Ok(it) => {
                    let current = game.cities[&cid].queue.first().map(item_key);
                    if current.as_deref() != Some(item_key(&it).as_str()) {
                        let r = game.apply(0, &Action::Produce { city: cid, item: it.clone() });
                        events.push(json!({"produce": p.item, "city": p.city, "ok": r.is_ok(),
                                           "err": r.err().map(|e| format!("{e:?}"))}));
                    }
                }
                Err(why) => events.push(json!({"produce": p.item, "city": p.city, "error": why})),
            }
        }
        // What each city produces this turn (after the choices above).
        let before: BTreeMap<u32, (f64, Option<String>, f64)> = game
            .cities
            .iter()
            .filter(|(_, c)| c.owner == 0)
            .map(|(id, c)| (*id, (c.production, c.queue.first().map(item_key), game.city_yields_model(*id).production)))
            .collect();
        if !advance(&mut game) {
            eprintln!("game refused to advance at turn {t}");
            break;
        }
        let mut added = vec![];
        for (cid, (progress, producing, yield_p)) in &before {
            let Some(c) = game.cities.get(cid) else { continue };
            let (x, y) = civvis::hex::axial_to_offset(c.pos.0, c.pos.1);
            let now = c.queue.first().map(item_key);
            added.push(json!({"x": x, "y": y, "name": c.name, "producing": producing,
                              "progress_before": progress, "progress_after": c.production,
                              "completed": now != *producing, "production_yield": yield_p}));
        }
        println!("{}", json!({"turn": t, "start": start, "events": events, "end_of_turn": added}));
    }
    if worked_dir.is_some() {
        eprintln!("decoded worked plots applied on {}/{} city-turns", forced_total.0, forced_total.1);
    }
}

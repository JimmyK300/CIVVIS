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
//!       [--speed online] [--difficulty deity] > replay.jsonl

use civvis::game::{Action, Game, GameOptions, Item};
use civvis::name::Name;
use civvis::owner_replay::{
    apply_decoded_map, blank_game, place_decoded_cities, place_unit, teleport_unit, DecodedMap,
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
    #[serde(default)]
    turns: BTreeMap<u32, TurnScript>,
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

/// The Civ 6 queue item as a CIVVIS production item, or why not.
fn item(game: &Game, name: &str, at: Option<(i32, i32)>) -> Result<Item, String> {
    let rules = &game.rules;
    if let Some(rest) = name.strip_prefix("UNIT_") {
        let unit = rest.to_ascii_lowercase();
        return rules
            .units
            .contains_key(unit.as_str())
            .then(|| Item::Unit { unit: Name::new(&unit) })
            .ok_or(format!("unit {unit} not in rules"));
    }
    if let Some(rest) = name.strip_prefix("DISTRICT_") {
        let mut district = rest.to_ascii_lowercase();
        if district == "government" {
            district = "government_plaza".into();
        }
        if !rules.districts.contains_key(district.as_str()) {
            return Err(format!("district {district} not in rules"));
        }
        let (x, y) = at.ok_or(format!("district {district} has no decoded plot"))?;
        return Ok(Item::District {
            district: Name::new(&district),
            pos: civvis::hex::offset_to_axial(x, y),
        });
    }
    if let Some(rest) = name.strip_prefix("BUILDING_") {
        let building = rest.to_ascii_lowercase();
        if rules.wonders.contains_key(building.as_str()) {
            let (x, y) = at.ok_or(format!("wonder {building} has no decoded plot"))?;
            return Ok(Item::Wonder {
                wonder: Name::new(&building),
                pos: civvis::hex::offset_to_axial(x, y),
            });
        }
        return rules
            .buildings
            .contains_key(building.as_str())
            .then(|| Item::Building { building: Name::new(&building) })
            .ok_or(format!("building {building} not in rules"));
    }
    if let Some(rest) = name.strip_prefix("PROJECT_") {
        let project = rest.to_ascii_lowercase();
        return rules
            .projects
            .contains_key(project.as_str())
            .then(|| Item::Project { project: Name::new(&project) })
            .ok_or(format!("project {project} not in rules"));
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
        "city_list": cities,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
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
        let placed = place_decoded_cities(&mut game, &map, 0);
        let mut cities = vec![];
        for (save_id, cid) in placed {
            let y = game.city_yields_model(cid);
            let l = game.city_yield_ledger(cid);
            let worked = l.tiles.iter().fold((0.0, 0.0), |a, (_, t)| (a.0 + t.food, a.1 + t.production));
            let c = &game.cities[&cid];
            let (x, yy) = civvis::hex::axial_to_offset(c.pos.0, c.pos.1);
            cities.push(json!({"save_id": save_id, "name": c.name, "x": x, "y": yy, "pop": c.pop,
                "total": {"food": y.food, "production": y.production, "science": y.science,
                          "culture": y.culture, "gold": y.gold, "faith": y.faith},
                "city_level_food": y.food - l.center.food - worked.0,
                "city_level_production": y.production - l.center.production - worked.1,
                "ledger": ledger_json(&game, cid)}));
        }
        println!("{}", json!({"cities": cities}));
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
    let mut want_civic: Option<String> = None;
    while game.turn <= turns {
        let t = game.turn;
        let ts = script.turns.get(&t).unwrap_or(&empty);
        let mut events: Vec<Value> = vec![];
        let start = snapshot(&game);
        // Foundings: any settler of ours, moved to the logged plot.
        for &(x, y) in &ts.found {
            let settler = game
                .units
                .iter()
                .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "settler")
                .map(|(id, _)| *id);
            let Some(unit) = settler else {
                events.push(json!({"found": [x, y], "error": "no settler"}));
                continue;
            };
            teleport_unit(&mut game, unit, x, y);
            let r = game.apply(0, &Action::FoundCity { unit });
            events.push(json!({"found": [x, y], "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        if let Some(belief) = &ts.pantheon {
            let r = game.apply(0, &Action::ChoosePantheon { belief: Name::new(&short(belief, "BELIEF_")) });
            events.push(json!({"pantheon": belief, "ok": r.is_ok()}));
        }
        if let Some(gov) = &ts.government {
            let r = game.apply(0, &Action::Government { government: Name::new(&short(gov, "GOVERNMENT_")) });
            events.push(json!({"government": gov, "ok": r.is_ok()}));
        }
        // The owner's latest research / civic choice stays pending until the
        // engine takes it: CIVVIS refuses a switch while a node is under way
        // (it models per-node research banks only for mirrored games), so the
        // choice lands when the current node completes. An empty slot with no
        // logged choice takes the cheapest available node (the game's first
        // civic, Code of Laws, is never sent as a command).
        for policy in &ts.policies {
            let r = game.apply(0, &Action::SlotPolicy { policy: Name::new(&short(policy, "POLICY_")) });
            events.push(json!({"policy": policy, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        if let Some(tech) = &ts.research {
            want_tech = Some(short(tech, "TECH_"));
        }
        if let Some(civic) = &ts.civic {
            want_civic = Some(short(civic, "CIVIC_"));
        }
        if let Some(tech) = want_tech.clone() {
            if game.players[0].techs.contains(&Name::new(&tech)) {
                want_tech = None;
            } else if game.players[0].research.as_deref() != Some(tech.as_str()) {
                let r = game.apply(0, &Action::Research { tech: Name::new(&tech) });
                events.push(json!({"research": tech, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
            }
        }
        if let Some(civic) = want_civic.clone() {
            if game.players[0].civics.contains(&Name::new(&civic)) {
                want_civic = None;
            } else if game.players[0].civic.as_deref() != Some(civic.as_str()) {
                let r = game.apply(0, &Action::Civic { civic: Name::new(&civic) });
                events.push(json!({"civic": civic, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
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
        for imp in &ts.improve {
            let builder = game
                .units
                .iter()
                .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "builder")
                .map(|(id, _)| *id);
            let Some(unit) = builder else {
                events.push(json!({"improve": [imp.x, imp.y], "error": "no builder"}));
                continue;
            };
            teleport_unit(&mut game, unit, imp.x, imp.y);
            let r = game.apply(
                0,
                &Action::Improve { unit, improvement: Name::new(&short(&imp.improvement, "IMPROVEMENT_")) },
            );
            events.push(json!({"improve": [imp.x, imp.y], "what": imp.improvement, "ok": r.is_ok(),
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
}

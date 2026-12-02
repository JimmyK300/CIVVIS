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
    /// What each city produces this turn (for --state): its per-item
    /// production multiplier is printed (policy cards like Colonization).
    #[serde(default)]
    producing: Vec<Produce>,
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
    /// Trade routes the owner started this turn (origin and destination plots).
    #[serde(default)]
    trade: Vec<Route>,
}

#[derive(Deserialize, Clone)]
struct Route {
    origin: (i32, i32),
    dest: (i32, i32),
}

/// Start a trade route from `origin` to `dest` (both player 0's cities): an
/// idle trader of ours is moved to the origin, or one is put there when the
/// replay has none (its production ran late). Returns (ok, error, supplied).
fn start_route(game: &mut Game, r: &Route) -> (bool, Option<String>, bool) {
    let Some(dest) = city_at(game, r.dest.0, r.dest.1) else {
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
    let res = game.apply(0, &Action::TradeRoute { unit, city: dest });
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
                    let ok = game.complete_item_now(0, cid, &it);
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
        for route in &script.routes {
            let (ok, err, _) = start_route(&mut game, route);
            loaded.push(json!({"route": [route.origin, route.dest], "ok": ok, "err": err}));
        }
        if let Some(gov) = &script.government {
            let r = game.apply(0, &Action::Government { government: Name::new(&short(gov, "GOVERNMENT_")) });
            loaded.push(json!({"government": gov, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
        for policy in &script.policies {
            let r = game.apply(0, &Action::SlotPolicy { policy: Name::new(&short(policy, "POLICY_")) });
            loaded.push(json!({"policy": policy, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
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
                "buildings": c.buildings.iter().map(|b| b.as_str().to_string()).collect::<Vec<_>>(),
                "ledger": ledger_json(&game, cid)}));
        }
        println!("{}", json!({"cities": cities, "loaded": loaded}));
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
    if worked_dir.is_some() {
        eprintln!("decoded worked plots applied on {}/{} city-turns", forced_total.0, forced_total.1);
    }
}

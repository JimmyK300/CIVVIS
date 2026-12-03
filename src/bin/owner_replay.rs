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
    align_owned_plots, apply_decoded_map, clear_production, take_saved_plots, blank_game, force_worked_plots, lock_decoded_plots, place_decoded_cities,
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
    /// How often the log gives each moment in this game: a "first in the
    /// world" moment (and "largest civilization by margin") the replay's
    /// passive rivals hand out is kept only up to this count, and otherwise
    /// becomes the ordinary moment.
    #[serde(default)]
    log_moment_counts: Option<BTreeMap<String, i64>>,
    /// Phase 11: the same counts per turn, moments logged before that turn
    /// only, so a gated moment is held when the log awards it, not at the
    /// replay's own moment (game 6: "largest civilization by margin" logged
    /// at T50, which the passive rivals gave the replay at T14).
    #[serde(default)]
    log_moment_counts_by_turn: Option<BTreeMap<u32, BTreeMap<String, i64>>>,
    /// Phase 12 (`--world-era-from-log`): the turns the world era changed in
    /// the real game (DynamicEmpires.csv), in order. The replay's passive
    /// rivals cannot decide the "half the civilizations" countdown trigger,
    /// so the countdown end is set to the logged turn.
    #[serde(default)]
    world_era_change_turns: Vec<u32>,
    /// The order the saves gained techs and civics in (`TECH_*`, `CIVIC_*`):
    /// the owner's research decisions. When given, each turn researches the
    /// first one the replay does not know yet; the logged command is the
    /// fallback.
    #[serde(default)]
    tech_order: Vec<String>,
    #[serde(default)]
    civic_order: Vec<String>,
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
    /// Amani in a city-state: its roster name, so its city can be placed on
    /// `city` when no trade route has placed it (`--sync` replays).
    #[serde(default)]
    foreign: Option<String>,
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
    /// Trade routes the owner started this turn (origin and destination plots;
    /// `foreign` names a city-state's or another civilization's city).
    #[serde(default)]
    trade: Vec<Route>,
    // ---- Phase 10: the human's decisions as the save at the start of this
    // turn has them (`--sync` replays). Each is the whole set, not a change.
    /// Governors: assignment and promotions. A governor seen for the first
    /// time, or in a new city, counts as assigned on the previous turn and the
    /// engine's establishment rule takes it from there.
    #[serde(default)]
    governors: Option<Vec<SavedGovernor>>,
    /// City-states met and the envoys in them (ours, and the strongest rival's).
    #[serde(default)]
    city_states: Option<Vec<SavedCityState>>,
    /// Dedications chosen at the last era change (from DynamicEmpires.csv).
    #[serde(default)]
    dedications: Option<Vec<String>>,
    /// The age as the log has it; applied only with `--force-age`.
    #[serde(default)]
    age: Option<String>,
    /// Purchases made during this turn, inferred from the saves and logs.
    #[serde(default)]
    purchases: Vec<Purchase>,
    /// Trade-route slots from Great People activated so far.
    #[serde(default)]
    great_person_trade_capacity: Option<i64>,
    /// Eurekas and Inspirations the log shows the owner earning this turn
    /// (Game_Boosts.csv, `TECH_*` / `CIVIC_*`); paid only when the replay has
    /// not paid them already (its passive world cannot meet, explore or kill).
    #[serde(default)]
    boosts: Vec<String>,
    /// Gold and Faith that reached the owner's treasury this turn with no
    /// income behind them in the log (goody huts, rewards): the balance change
    /// minus the turn's yield, when at least 5.
    #[serde(default)]
    lump_gold: f64,
    #[serde(default)]
    lump_faith: f64,
    /// Goody huts the owner entered this turn (DynamicEmpires.csv) that left
    /// no gold or faith lump: each becomes a credit for one boost (inferred:
    /// a hut's Eureka or Inspiration is logged nowhere).
    #[serde(default)]
    goody_huts_unexplained: i64,
    /// Historic moments the log shows this turn that the replay's passive
    /// world cannot produce (goody huts, meetings, natural wonders sighted,
    /// barbarian camps, suzerains, kills, great people): awarded as logged.
    #[serde(default)]
    moments: Vec<String>,
    /// Great People the owner recruited this turn (`--gp-from-log`), CIVVIS
    /// ids (`marcus_licinius_crassus`), from RECRUIT_GREAT_PERSON commands.
    #[serde(default)]
    great_people: Vec<String>,
    /// Techs and civics the next save has that this turn's save lacks
    /// (`TECH_*` / `CIVIC_*`): finished at the end of this turn in the real game.
    #[serde(default)]
    completes: Vec<String>,
    /// Phase 12 (`--save-units`): units the next save has that the owner did
    /// not produce this turn (decoded from the saves by
    /// `phase12/scripts/unitinfer.py`): bought, upgraded or granted.
    #[serde(default)]
    units_new: Vec<NewUnit>,
    /// Units of ours the next save no longer has that the replay does not
    /// consume itself (killed or disbanded): Civ 6 unit types.
    #[serde(default)]
    units_gone: Vec<String>,
    /// Phase 12 (`--gp-effects`): Great People the owner activated this turn
    /// (Game_GreatPeople.csv "Great Person Activated"), CIVVIS id and the
    /// plot (the unit's last plot that turn, from AStar_GC.log or the save).
    #[serde(default)]
    gp_activations: Vec<GpActivation>,
}

#[derive(Deserialize, Clone)]
struct GpActivation {
    id: String,
    at: (i32, i32),
}

/// A unit created during the turn that no production row explains.
#[derive(Deserialize, Clone)]
struct NewUnit {
    /// Civ 6 type, `UNIT_BUILDER`.
    #[serde(rename = "type")]
    kind: String,
    /// "purchase", "upgrade" or "grant".
    how: String,
    /// The owner's city it came from (purchase, grant), offset plot.
    city: (i32, i32),
    /// Where the next save has it.
    #[serde(default)]
    at: Option<(i32, i32)>,
    /// purchase: "gold" or "faith".
    #[serde(default)]
    currency: Option<String>,
    /// upgrade: the Civ 6 type upgraded from.
    #[serde(default)]
    from: Option<String>,
}

/// A purchase made during the turn (inferred from the saves and logs by
/// `phase10/scripts/infer.py`; see its header).
#[derive(Deserialize, Default, Clone)]
struct Purchase {
    /// "building" (bought), "free_building" (granted, no gold), "plot",
    /// "unit_spend" (units bought; the save does not say which).
    kind: String,
    #[serde(default)]
    city: (i32, i32),
    #[serde(default)]
    item: Option<String>,
    #[serde(default)]
    at: Option<(i32, i32)>,
    /// unit_spend: the logged spend of the turn (balance residual against the
    /// maintenance baseline), of which the engine price of the turn's other
    /// purchases is deducted first.
    #[serde(default)]
    logged_spend_total: f64,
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

/// Start a trade route from `origin` (one of player 0's cities) to `dest`: an
/// idle trader of ours is moved to the origin, or one is put there when the
/// replay has none (its production ran late). The destination may be foreign: a city-state's
/// city (its seat from `seats`, by roster name) or a major civilization's
/// (seat 1), placed on `dest` when the board has no city there. Returns
/// (ok, error, supplied).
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

#[derive(Deserialize, Clone)]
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

/// Phase 10 per-turn sync: what the driver keeps between turns.
#[derive(Default)]
struct Sync {
    /// City-state roster name -> its seat (seated once, on first sight).
    cs_seats: BTreeMap<String, usize>,
    /// Count of each injection kind over the whole replay (reported at the end).
    injected: BTreeMap<String, i64>,
    /// Goody huts whose reward is not yet accounted for.
    hut_credit: i64,
    /// Gated moments taken back so far, with the ordinary moment given in
    /// their place (given back when the log reaches them).
    retracted: BTreeMap<String, Vec<Option<String>>>,
}

impl Sync {
    fn count(&mut self, kind: &str) {
        *self.injected.entry(kind.to_string()).or_default() += 1;
    }
}

/// `pid`'s envoys in `seat`, set to `n` (the save's count, not a change).
fn set_envoys(game: &mut Game, pid: usize, seat: usize, n: i64) {
    game.players[pid].envoys.retain(|e| e.0 != seat);
    if n > 0 {
        game.players[pid].envoys.push((seat, n));
        game.players[pid].met.insert(seat);
        game.players[seat].met.insert(pid);
    }
}

/// City-states and envoys as the save at the start of the turn has them.
fn sync_city_states(game: &mut Game, sync: &mut Sync, list: &[SavedCityState], events: &mut Vec<Value>) {
    for cs in list {
        let seat = match sync.cs_seats.get(&cs.name) {
            Some(seat) => *seat,
            None => match game.load_saved_city_state(&cs.name, 0, 0, 1, 0) {
                Ok(seat) => {
                    sync.cs_seats.insert(cs.name.clone(), seat);
                    sync.count("city_state_seated");
                    events.push(json!({"sync": "city_state_seated", "name": cs.name}));
                    seat
                }
                Err(why) => {
                    events.push(json!({"sync": "city_state", "name": cs.name, "error": why}));
                    continue;
                }
            },
        };
        let before = game.players[0].envoys.iter().find(|e| e.0 == seat).map_or(0, |e| e.1);
        set_envoys(game, 0, seat, cs.envoys);
        set_envoys(game, 1, seat, cs.rival_envoys);
        if before != cs.envoys {
            sync.count("envoys_changed");
            events.push(json!({"sync": "envoys", "name": cs.name, "ours": cs.envoys, "was": before,
                               "rival": cs.rival_envoys}));
        }
    }
}

/// Governors as the save at the start of turn `t` has them. A governor
/// seen for the first time, or in another city, is taken as assigned during
/// turn t - 1 and the engine decides when it is established; the save's
/// flag is a check (and wins, tagged, when the save says established and the
/// engine does not).
fn sync_governors(
    game: &mut Game,
    sync: &mut Sync,
    list: &[SavedGovernor],
    t: u32,
    envoys_synced: bool,
    events: &mut Vec<Value>,
) {
    for g in list {
        let pos = civvis::hex::offset_to_axial(g.city.0, g.city.1);
        let mut cid = game.cities.iter().find(|(_, c)| c.pos == pos).map(|(id, _)| *id);
        if cid.is_none() {
            if let Some(seat) = g.foreign.as_ref().and_then(|n| sync.cs_seats.get(n)).copied() {
                cid = Some(game.place_city(seat, pos, None));
                sync.count("city_state_city_placed");
            }
        }
        let Some(cid) = cid else {
            events.push(json!({"sync": "governor", "governor": g.governor, "city": g.city, "error": "no city there"}));
            continue;
        };
        let current = game.players[0].governor_roster.get(&g.governor).map(|s| (s.city, s.assigned_turn, s.promotions.clone()));
        let moved = current.as_ref().is_none_or(|c| c.0 != Some(cid));
        let mut assigned = if moved { t.saturating_sub(1) } else { current.as_ref().unwrap().1 };
        let saved: std::collections::BTreeSet<String> = g.promotions.iter().cloned().collect();
        let promoted = current.as_ref().is_none_or(|c| c.2 != saved);
        if !moved && !promoted && !g.established {
            continue;
        }
        let probe_established = |game: &Game| game.established_governor_city(0, &g.governor) == Some(cid);
        if let Err(why) = game.load_saved_governor_assigned(0, &g.governor, cid, &g.promotions, assigned) {
            events.push(json!({"sync": "governor", "governor": g.governor, "error": why}));
            continue;
        }
        if g.established && !probe_established(game) {
            assigned = 0;
            let _ = game.load_saved_governor_assigned(0, &g.governor, cid, &g.promotions, assigned);
            sync.count("governor_established_by_save");
            events.push(json!({"sync": "governor_established_by_save", "governor": g.governor}));
        }
        if moved {
            sync.count("governor_assigned");
            events.push(json!({"sync": "governor_assigned", "governor": g.governor, "city": g.city}));
        }
        if promoted {
            sync.count("governor_promoted");
            events.push(json!({"sync": "governor_promotions", "governor": g.governor, "promotions": g.promotions}));
        }
    }
    // The save's envoy counts already hold an established Amani's Messenger
    // envoys, which the engine adds again: take them out once (the counts were
    // reset to the save's this turn, so this never accumulates).
    if envoys_synced {
        for g in list.iter().filter(|g| g.governor == "amani" && g.established) {
            let Some(cid) = game.established_governor_city(0, "amani") else { continue };
            let minor = game.cities[&cid].owner;
            if minor == 0 || !game.players[minor].is_minor {
                continue;
            }
            let _ = g;
            let mut extra = game.rules.governors["amani"].effects.get("city_state_envoys").copied().unwrap_or(0.0) as i64;
            for entry in game.players[0].envoys.iter_mut().filter(|e| e.0 == minor) {
                let take = extra.min(entry.1);
                entry.1 -= take;
                extra -= take;
            }
        }
    }
}

/// Purchases of turn `t` (inferred from the saves and logs), applied with
/// the engine's price; when the engine refuses (short of gold, a plot not
/// adjacent in the replay), the item is put in place anyway and the engine's
/// price deducted, tagged. Returns the gold spent.
fn apply_purchases(game: &mut Game, sync: &mut Sync, list: &[Purchase], events: &mut Vec<Value>) -> f64 {
    let mut spent = 0.0;
    for p in list.iter().filter(|p| p.kind != "unit_spend") {
        let Some(cid) = city_at(game, p.city.0, p.city.1) else {
            events.push(json!({"purchase": p.kind, "city": p.city, "error": "no city"}));
            continue;
        };
        match p.kind.as_str() {
            "building" | "free_building" => {
                let name = p.item.clone().unwrap_or_default();
                let it = match item(game, &name, p.at) {
                    Ok(it) => it,
                    Err(why) => {
                        events.push(json!({"purchase": p.kind, "item": name, "error": why}));
                        continue;
                    }
                };
                let has = match &it {
                    Item::Building { building } => game.cities[&cid].buildings.contains(building),
                    _ => false,
                };
                if has {
                    events.push(json!({"purchase": p.kind, "item": name, "skipped": "the replay city already has it"}));
                    continue;
                }
                if p.kind == "free_building" {
                    let ok = game.complete_saved_item(0, cid, &it);
                    sync.count("free_building");
                    events.push(json!({"purchase": "free_building", "item": name, "ok": ok}));
                    continue;
                }
                let Item::Building { building } = &it else { continue };
                let action = Action::BuyBuilding { city: cid, building: *building, currency: "gold".into() };
                let quote = game.purchase_quote(0, &action).unwrap_or(0.0);
                let before = game.players[0].gold;
                match game.apply(0, &action) {
                    Ok(_) => {
                        let paid = before - game.players[0].gold;
                        spent += paid;
                        sync.count("building_bought");
                        events.push(json!({"purchase": "building", "item": name, "ok": true, "paid": paid}));
                    }
                    Err(e) => {
                        let ok = game.complete_saved_item(0, cid, &it);
                        game.players[0].gold -= quote;
                        spent += quote;
                        sync.count("building_bought_forced");
                        events.push(json!({"purchase": "building", "item": name, "forced": ok, "paid": quote,
                                           "engine_refused": format!("{e:?}"), "gold_after": game.players[0].gold}));
                    }
                }
            }
            "plot" => {
                let Some((x, y)) = p.at else { continue };
                let pos = civvis::hex::offset_to_axial(x, y);
                let owner = game.map.tiles.get(&pos).and_then(|t| t.owner_city);
                let city_pos = game.cities[&cid].pos;
                let price = game.tile_purchase_cost(0, 25.0 * game.wdist(city_pos, pos).clamp(1, 3) as f64);
                if owner.is_some() {
                    // The replay's own border already took it (or another of
                    // our cities owns it): the owner still paid for it.
                    game.players[0].gold -= price;
                    spent += price;
                    sync.count("plot_paid_already_owned");
                    events.push(json!({"purchase": "plot", "at": [x, y], "paid": price, "note": "already owned in the replay"}));
                    continue;
                }
                let action = Action::BuyPlot { city: cid, pos, cost: 0.0 };
                let before = game.players[0].gold;
                match game.apply(0, &action) {
                    Ok(_) => {
                        let paid = before - game.players[0].gold;
                        spent += paid;
                        sync.count("plot_bought");
                        events.push(json!({"purchase": "plot", "at": [x, y], "ok": true, "paid": paid}));
                    }
                    Err(e) => {
                        if let Some(tile) = game.map.tiles.get_mut(&pos) {
                            tile.owner_city = Some(cid);
                        }
                        game.cities.get_mut(&cid).unwrap().owned_tiles.push(pos);
                        game.players[0].gold -= price;
                        spent += price;
                        sync.count("plot_bought_forced");
                        events.push(json!({"purchase": "plot", "at": [x, y], "forced": true, "paid": price,
                                           "engine_refused": format!("{e:?}")}));
                    }
                }
            }
            other => events.push(json!({"purchase": other, "error": "unknown kind"})),
        }
    }
    for p in list.iter().filter(|p| p.kind == "unit_spend") {
        let paid = (p.logged_spend_total - spent).max(0.0);
        game.players[0].gold -= paid;
        spent += paid;
        sync.count("unit_spend");
        events.push(json!({"purchase": "unit_spend", "paid": paid, "logged_spend_total": p.logged_spend_total}));
    }
    spent
}

fn civvis_unit(game: &Game, civ6: &str) -> Option<String> {
    civvis::mirror::civvis_node_name(&game.rules.units, civ6, "UNIT_")
}

/// Phase 12 `--save-units`: the units the save shows bought, upgraded or
/// granted during this turn, created with the engine's own rules and price.
/// A purchase goes through `Action::Buy` (the engine's price, its era-score
/// moments); when the engine refuses (short of gold in the replay), the unit
/// is completed as a saved item and the engine's quote is deducted, tagged.
/// An upgrade goes through `Action::UpgradeUnit` on a replay unit of the
/// type upgraded from; strategic material or gold the replay lacks is
/// supplied for the upgrade and tagged. A grant is placed free. Returns
/// (gold spent, units created).
fn apply_new_units(game: &mut Game, sync: &mut Sync, list: &[NewUnit], events: &mut Vec<Value>) -> (f64, usize) {
    let mut spent = 0.0;
    let mut made = 0;
    for nu in list {
        let Some(unit) = civvis_unit(game, &nu.kind) else {
            events.push(json!({"units_new": nu.kind, "error": "unit not in rules"}));
            continue;
        };
        match nu.how.as_str() {
            "purchase" => {
                let Some(cid) = city_at(game, nu.city.0, nu.city.1) else {
                    events.push(json!({"units_new": unit, "how": "purchase", "city": nu.city, "error": "no city"}));
                    continue;
                };
                let currency = nu.currency.clone().unwrap_or_else(|| "gold".into());
                let action = Action::Buy { city: cid, unit: Name::new(&unit), formation: 0, currency: currency.clone() };
                let quote = game.purchase_quote(0, &action).unwrap_or(0.0);
                let (g0, f0) = (game.players[0].gold, game.players[0].faith);
                match game.apply(0, &action) {
                    Ok(_) => {
                        let paid = (g0 - game.players[0].gold) + (f0 - game.players[0].faith);
                        if currency == "gold" {
                            spent += g0 - game.players[0].gold;
                        }
                        made += 1;
                        sync.count("unit_bought");
                        events.push(json!({"units_new": unit, "how": "purchase", "currency": currency, "ok": true, "paid": paid, "quote": quote}));
                    }
                    Err(e) => {
                        // The engine's permission checks refused (a tech or a
                        // land-unit slot the replay lacks): the price is P3.1's
                        // arithmetic on the unit's production cost, 4x (gold)
                        // or 2x (faith), rounded down to a multiple of 5.
                        let it = Item::Unit { unit: Name::new(&unit) };
                        let quote = if quote > 0.0 {
                            quote
                        } else {
                            let base = game.item_cost_for(0, &it) * if currency == "faith" { 2.0 } else { 4.0 };
                            base.trunc() - base.trunc().rem_euclid(5.0)
                        };
                        let ok = game.complete_saved_item(0, cid, &it);
                        if !ok {
                            let (x, y) = nu.city;
                            place_unit(game, &unit, 0, x, y);
                        }
                        if currency == "faith" {
                            game.players[0].faith -= quote;
                        } else {
                            game.players[0].gold -= quote;
                            spent += quote;
                        }
                        made += 1;
                        sync.count("unit_bought_forced");
                        events.push(json!({"units_new": unit, "how": "purchase", "currency": currency, "forced": true,
                                           "completed_as_saved_item": ok, "paid": quote, "engine_refused": format!("{e:?}")}));
                    }
                }
            }
            "upgrade" => {
                let from = nu.from.as_deref().and_then(|f| civvis_unit(game, f)).unwrap_or_default();
                let at = nu.at.unwrap_or(nu.city);
                let apos = civvis::hex::offset_to_axial(at.0, at.1);
                let mut cands: Vec<(i32, u32)> = game
                    .units
                    .iter()
                    .filter(|(_, u)| u.owner == 0 && u.kind.as_str() == from)
                    .map(|(id, u)| (game.wdist(u.pos, apos), *id))
                    .collect();
                cands.sort();
                let (uid, supplied) = match cands.first() {
                    Some(&(_, id)) => (id, false),
                    None => (place_unit(game, &from, 0, at.0, at.1), true),
                };
                teleport_unit(game, uid, at.0, at.1);
                if let Some(u) = game.units.get_mut(&uid) {
                    u.acted = false;
                    if u.moves_left <= 0.0 {
                        u.moves_left = 1.0;
                    }
                }
                let quote = game.unit_gold_upgrade_detail(0, uid);
                let mut supplied_iron = 0.0;
                let mut supplied_gold = 0.0;
                if let Some(res) = game.rules.units.get(unit.as_str()).and_then(|s| s.requires_resource) {
                    let need = game.unit_upgrade_resource_price(0, uid, Name::new(&unit)).unwrap_or(0.0);
                    let held = game.strategic_stockpile(0, res);
                    if held + 1e-9 < need {
                        supplied_iron = need - held;
                        game.players[0].strategic_resources.insert(res, need);
                    }
                }
                let price = game
                    .unit_upgrade_price_in_formation(0, Name::new(&from), Name::new(&unit), 0)
                    .map(|(g, _)| g)
                    .unwrap_or(0.0);
                if game.players[0].gold + 1e-9 < price {
                    supplied_gold = price - game.players[0].gold;
                    game.players[0].gold = price;
                }
                let g0 = game.players[0].gold;
                let r = game.apply(0, &Action::UpgradeUnit { unit: uid });
                let mut paid = g0 - game.players[0].gold;
                game.players[0].gold -= supplied_gold;
                let mut forced = false;
                if r.is_err() {
                    // The replay lacks the successor's tech (or the engine
                    // refuses otherwise): the old unit goes, the new one is
                    // placed on its plot (its era-score moments fire), and
                    // the engine's upgrade price is charged.
                    if supplied_iron > 0.0 {
                        if let Some(res) = game.rules.units.get(unit.as_str()).and_then(|s| s.requires_resource) {
                            let held = game.strategic_stockpile(0, res);
                            game.players[0].strategic_resources.insert(res, (held - supplied_iron).max(0.0));
                        }
                    }
                    let _ = game.apply(0, &Action::DisbandUnit { unit: uid });
                    place_unit(game, &unit, 0, at.0, at.1);
                    game.players[0].gold -= price;
                    paid = price;
                    forced = true;
                }
                spent += paid;
                made += 1;
                sync.count(if r.is_ok() { "unit_upgraded" } else { "unit_upgrade_forced" });
                events.push(json!({"units_new": unit, "how": "upgrade", "from": from, "ok": r.is_ok(), "forced": forced, "paid": paid,
                                   "unit_supplied": supplied, "iron_supplied": supplied_iron, "gold_supplied": supplied_gold,
                                   "detail": format!("{quote:?}"), "err": r.err().map(|e| format!("{e:?}"))}));
            }
            _ => {
                let (x, y) = nu.city;
                place_unit(game, &unit, 0, x, y);
                made += 1;
                sync.count("unit_granted");
                events.push(json!({"units_new": unit, "how": nu.how, "city": nu.city}));
            }
        }
    }
    (spent, made)
}

/// One logged builder action on (x, y). Returns the action back when the
/// engine refused it because the plot is not yet ours: the owner's order was
/// carried out after the turn's border growth (owner game 6, T8: the mine on
/// (20, 30) stands in the T9 save, whose border took that plot at the end of
/// T8), so the driver tries it again at the start of the next turn.
fn do_improve(game: &mut Game, imp: &Improve, events: &mut Vec<Value>) -> Option<Improve> {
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
        None => (place_unit(game, "builder", 0, imp.x, imp.y), true),
    };
    teleport_unit(game, unit, imp.x, imp.y);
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
        return None;
    }
    let r = game.apply(0, &Action::Improve { unit, improvement: Name::new(&what) });
    let pos = civvis::hex::offset_to_axial(imp.x, imp.y);
    let ours = game.map.tiles.get(&pos).and_then(|t| t.owner_city).is_some_and(|c| game.cities.get(&c).is_some_and(|c| c.owner == 0));
    // Any refusal is tried once more at the start of the next turn (phase 10:
    // a plot not yet ours; phase 11: also a tech the owner had by mid-turn
    // that the replay gets at the turn's end, g4b T18's plantation).
    let deferred = r.is_err();
    let _ = ours;
    events.push(json!({"improve": [imp.x, imp.y], "what": what, "ok": r.is_ok(),
                       "builder_supplied_by_log": supplied, "deferred_to_next_turn": deferred,
                       "err": r.err().map(|e| format!("{e:?}"))}));
    if deferred {
        return Some(imp.clone());
    }
    None
}

/// A guess at why the engine refused to produce `it` in `cid` (the engine
/// says only "cannot produce that"): a missing tech or civic, a district plot
/// the city does not own or that is taken, a missing district for a building.
fn refusal_reason(game: &Game, cid: u32, it: &Item) -> String {
    let p = &game.players[0];
    let need = |tech: &Option<Name>, civic: &Option<Name>| -> Option<String> {
        if let Some(t) = tech { if !p.techs.contains(t) { return Some(format!("tech {t} not known")); } }
        if let Some(c) = civic { if !p.civics.contains(c) { return Some(format!("civic {c} not known")); } }
        None
    };
    match it {
        Item::District { district, pos } => {
            let spec = &game.rules.districts[district];
            if let Some(w) = need(&spec.tech, &spec.civic) { return w; }
            let tile = game.map.tiles.get(pos);
            if tile.and_then(|t| t.owner_city) != Some(cid) { return "plot not the city's".into(); }
            if tile.is_some_and(|t| t.district.is_some() || t.wonder.is_some()) { return "plot taken".into(); }
            if game.cities[&cid].districts.contains_key(district) { return "city already has it".into(); }
            let sites = game.district_sites(cid, *district);
            if sites.is_empty() {
                return "no site at all in the city (limit per city / empire, excluded or capacity)".into();
            }
            if !sites.contains(pos) {
                return format!("plot not a legal site ({} other sites)", sites.len());
            }
            "district other".into()
        }
        Item::Building { building } => {
            let spec = &game.rules.buildings[building];
            if let Some(w) = need(&spec.tech, &spec.civic) { return w; }
            if let Some(d) = &spec.district {
                if !game.cities[&cid].districts.contains_key(d) { return format!("no {d} district"); }
            }
            "building other".into()
        }
        Item::Wonder { wonder, pos } => {
            if game.map.tiles.get(pos).and_then(|t| t.owner_city) != Some(cid) { return format!("wonder {wonder}: plot not the city's"); }
            format!("wonder {wonder} other")
        }
        Item::Unit { unit } => {
            let spec = &game.rules.units[unit];
            if let Some(t) = &spec.tech { if !p.techs.contains(t) { return format!("tech {t} not known"); } }
            if let Some(r) = &spec.requires_resource {
                let have = p.strategic_resources.get(r).copied().unwrap_or(0.0);
                return format!("needs {} {r}, stock {have}", spec.resource_cost);
            }
            "unit other".into()
        }
        _ => "other".into(),
    }
}

/// A Civ 6 tech or civic name (`TECH_THE_WHEEL`) as this ruleset's node
/// (`wheel`), through the mirror's vocabulary; the lower-cased tail when the
/// vocabulary has no entry.
fn tree_node(game: &Game, civ6: &str, tech: bool) -> String {
    use civvis::mirror::civvis_node_name;
    let (prefix, found) = if tech {
        ("TECH_", civvis_node_name(&game.rules.techs, civ6, "TECH_"))
    } else {
        ("CIVIC_", civvis_node_name(&game.rules.civics, civ6, "CIVIC_"))
    };
    found.unwrap_or_else(|| short(civ6, prefix))
}

/// The human's decisions as one save has them: city-states and envoys,
/// governors, Great-Person trade slots, government and cards (refused ones
/// stay pending and are retried on every call). `t` is the turn whose start
/// the save shows: a governor first seen there counts as assigned on t - 1.
#[allow(clippy::too_many_arguments)]
fn apply_decisions(
    game: &mut Game,
    sync: &mut Sync,
    ts: &TurnScript,
    t: u32,
    pending_government: &mut Option<String>,
    want_policies: &mut Vec<Name>,
    events: &mut Vec<Value>,
) {
    // Phase 10 sync: the human's decisions from the save at this turn's start.
    let envoys_synced = match &ts.city_states {
        Some(list) => {
            sync_city_states(game, sync, list, events);
            true
        }
        None => false,
    };
    if let Some(list) = &ts.governors {
        sync_governors(game, sync, list, t, envoys_synced, events);
    }
    if let Some(n) = ts.great_person_trade_capacity {
        let slot = game.players[0].counters.entry("great_person_trade_capacity".into()).or_default();
        if *slot != n {
            *slot = n;
            sync.count("great_person_trade_capacity");
            events.push(json!({"sync": "great_person_trade_capacity", "value": n}));
        }
    }
    // Government and cards scheduled for this turn are in force from its
    // start: a change made during turn c is already in the logged
    // start-of-turn stats of turn c + 1, which is where the script puts it.
    // A refused government change (the replay's civic not in yet) stays
    // pending and is tried again each turn.
    if let Some(gov) = &ts.government {
        *pending_government = Some(gov.clone());
    }
    if let Some(gov) = pending_government.clone() {
        let r = game.apply(0, &Action::Government { government: Name::new(&short(&gov, "GOVERNMENT_")) });
        if r.is_ok() || game.players[0].government.as_deref() == Some(short(&gov, "GOVERNMENT_").as_str()) {
            *pending_government = None;
        }
        events.push(json!({"government": gov, "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
    }
    // A turn's `policies` is the whole card set in force from then on:
    // cards no longer listed are unslotted first (a swap such as
    // Colonization for Urban Planning), cards already slotted stay. The
    // set is remembered, and cards refused (no slot yet, the government
    // still pending) are tried again every turn.
    if !ts.policies.is_empty() {
        *want_policies = ts.policies.iter().map(|p| Name::new(&short(p, "POLICY_"))).collect();
        let gone: Vec<Name> = game.players[0].policies.iter().copied().filter(|p| !want_policies.contains(p)).collect();
        for policy in gone {
            let r = game.apply(0, &Action::UnslotPolicy { policy });
            events.push(json!({"unslot": policy.as_str(), "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
        }
    }
    for name in want_policies.clone() {
        if game.players[0].policies.contains(&name) {
            continue;
        }
        let r = game.apply(0, &Action::SlotPolicy { policy: name });
        events.push(json!({"policy": name.as_str(), "ok": r.is_ok(), "err": r.err().map(|e| format!("{e:?}"))}));
    }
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
    if args.iter().any(|a| a == "--gp-from-log") {
        game.players[0].live_great_person_offers = Some(Default::default());
    }
    let empty = TurnScript::default();
    let mut want_tech: Option<String> = None;
    let mut tech_bank: BTreeMap<String, f64> = BTreeMap::new();
    let mut civic_bank: BTreeMap<String, f64> = BTreeMap::new();
    let mut want_civic: Option<String> = None;
    let worked_dir = arg(&args, "--worked");
    let mut forced_total = (0usize, 0usize);
    let mut sync = Sync::default();
    let mut pending_improve: Vec<Improve> = vec![];
    let mut pending_government: Option<String> = None;
    let mut want_policies: Vec<Name> = vec![];
    let force_age = args.iter().any(|a| a == "--force-age");
    let defer_improvements = args.iter().any(|a| a == "--defer-improvements");
    let early_sync = args.iter().any(|a| a == "--early-sync");
    let save_plots = args.iter().any(|a| a == "--save-plots");
    let free_buildings_early = args.iter().any(|a| a == "--free-buildings-early");
    // --gp-from-log: the engine claims no Great Person for the owner on its
    // own (its claim applies a simplified effect at once, e.g. +175 Gold in
    // game 6 at T44 that the log never shows); the owner's recruits are
    // recorded on their logged turn (points, claim count, roster), their
    // moments come from the log and their effects from the log and the saves
    // (Gold and Faith lumps, plots, governors, trade slots).
    let gp_from_log = args.iter().any(|a| a == "--gp-from-log");
    // --save-units (phase 12): units bought, upgraded or granted as the saves
    // show them (`units_new`), units lost (`units_gone`).
    let save_units = args.iter().any(|a| a == "--save-units");
    // --gp-effects (phase 12): activated Great People's effects on their turn and plot.
    let gp_effects = args.iter().any(|a| a == "--gp-effects");
    let save_roads = args.iter().any(|a| a == "--save-roads");
    let world_era_from_log = args.iter().any(|a| a == "--world-era-from-log");
    let route_posts: Vec<(i32, i32, i32, i32, i64, i64)> = arg(&args, "--route-posts")
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).expect("read --route-posts")).expect("parse --route-posts"))
        .unwrap_or_default();
    let mut era_at_last_turn = game.world_era;
    while game.turn <= turns {
        let t = game.turn;
        let ts = script.turns.get(&t).unwrap_or(&empty);
        let mut events: Vec<Value> = vec![];
        let era_at_turn_start = game.world_era;
        // The owner's worked plots for this turn, from the save at its start.
        let mut forced = vec![];
        if let Some(dir) = &worked_dir {
            let path = std::path::Path::new(dir).join(format!("map{t:02}.json"));
            if let Ok(text) = std::fs::read_to_string(&path) {
                let decoded: DecodedMap = serde_json::from_str(&text).expect("parse --worked map");
                if save_roads {
                    // --save-roads (phase 12): every plot's road as the save
                    // at this turn's start has it (route paths follow roads).
                    let mut changed = 0;
                    for plot in &decoded.plots {
                        let pos = civvis::hex::offset_to_axial(plot.x, plot.y);
                        let want = u8::from(plot.route.is_some());
                        if let Some(t) = game.map.tiles.get(&pos) {
                            if (t.road > 0) != (want > 0) {
                                game.map.tiles.get_mut(&pos).unwrap().road = want;
                                changed += 1;
                            }
                        }
                    }
                    if changed > 0 {
                        events.push(json!({"sync": "roads_from_save", "changed": changed}));
                    }
                }
                for d in decoded.cities.iter().filter(|c| c.owner == Some(0)) {
                    if let Some(cid) = city_at(&game, d.x, d.y) {
                        // --save-plots: the city holds the plots the save
                        // shows (the border-choice rule was never read from
                        // the binary); each plot moved is counted.
                        let (taken, released) = if save_plots { take_saved_plots(&mut game, cid, &decoded, d) } else { (0, 0) };
                        for _ in 0..taken {
                            sync.count("plot_from_save_taken");
                        }
                        for _ in 0..released {
                            sync.count("plot_from_save_released");
                        }
                        if taken + released > 0 {
                            events.push(json!({"sync": "plots_from_save", "city": [d.x, d.y], "taken": taken, "released": released}));
                        }
                        let aligned = align_owned_plots(&mut game, cid, &decoded, d);
                        let ok = force_worked_plots(&mut game, cid, d);
                        // Phase 10: a population mismatch no longer hands the
                        // whole city to the governor: the plots it can work
                        // are locked and the governor places the rest.
                        let locked = lock_decoded_plots(&mut game, cid, d, ok);
                        forced_total.1 += 1;
                        forced_total.0 += usize::from(ok);
                        forced.push(json!({"city": [d.x, d.y], "applied": ok, "locked_partial": locked, "borders_aligned": aligned,
                                           "decoded": d.citizen_plots().len(), "pop": game.cities[&cid].pop}));
                    }
                }
            }
        }
        if !forced.is_empty() {
            events.push(json!({"worked": forced}));
        }
        if world_era_from_log {
            // The k-th logged change (k = eras advanced so far) sets the countdown end.
            if let Some(&end) = script.world_era_change_turns.get(game.world_era) {
                if game.world_era_countdown_end != Some(end) {
                    game.world_era_countdown_end = Some(end);
                    sync.count("world_era_countdown_from_log");
                    events.push(json!({"sync": "world_era_countdown_end", "turn": end}));
                }
            }
        }
        // Builder orders refused last turn because the plot was not yet ours.
        for imp in std::mem::take(&mut pending_improve) {
            let _ = do_improve(&mut game, &imp, &mut events);
            sync.count("improvement_deferred");
        }
        // The production this turn's end puts into each item is the
        // start-of-turn yield: with the save's worked plots and last turn's
        // retried or deferred improvements in place.
        game.mark_turn_start_production(0);
        // Moments the passive world hands out that the real game did not.
        let by_turn = script.log_moment_counts_by_turn.as_ref().map(|m| m.get(&t).cloned().unwrap_or_default());
        if let Some(allowed) = by_turn.as_ref().or(script.log_moment_counts.as_ref()) {
            let held: Vec<(String, i64)> = game.players[0]
                .counters
                .iter()
                .filter_map(|(k, v)| k.strip_prefix("historic_moment_awards:").map(|m| (m.to_string(), *v)))
                .filter(|(m, _)| m.ends_with("_IN_WORLD") || m == "MOMENT_CITY_BUILT_BECAME_LARGEST_CIV_BY_MARGIN")
                .collect();
            for (m, n) in held {
                let excess = n - allowed.get(&m).copied().unwrap_or(0);
                for _ in 0..excess.max(0) {
                    let score_before = game.players[0].era_score;
                    if !game.retract_historic_moment(0, &m) {
                        break;
                    }
                    let ordinary = [m.replace("_FIRST_IN_WORLD", "_FIRST"), m.replace("_FIRST_IN_WORLD", ""), m.replace("_IN_WORLD", "")]
                        .into_iter()
                        .find(|o| *o != m && game.rules.historic_moments.contains_key(o.as_str()));
                    if let Some(o) = &ordinary {
                        game.award_logged_historic_moment(0, o);
                    }
                    // Phase 12: a moment the last tick awarded in the era that
                    // tick closed is taken back from that era, not from the
                    // new one (game 6 T31: a world-first found in the T30 tick
                    // took 4 from the Classical score).
                    if game.world_era != era_at_last_turn {
                        game.players[0].era_score = score_before;
                        sync.count("moment_retracted_after_era_change");
                    }
                    sync.count("moment_world_first_retracted");
                    events.push(json!({"sync": "moment_retracted", "moment": m, "replaced_by": ordinary}));
                    sync.retracted.entry(m.clone()).or_default().push(ordinary.clone());
                }
            }
            // A gated moment taken back earlier is given back on the turn the
            // log reaches it.
            let pending: Vec<String> = sync.retracted.keys().cloned().collect();
            for m in pending {
                let held = game.players[0].counters.get(&format!("historic_moment_awards:{m}")).copied().unwrap_or(0);
                let mut want = allowed.get(&m).copied().unwrap_or(0) - held;
                while want > 0 {
                    let Some(ordinary) = sync.retracted.get_mut(&m).and_then(|v| v.pop()) else { break };
                    if let Some(o) = &ordinary {
                        game.retract_historic_moment(0, o);
                    }
                    game.award_logged_historic_moment(0, &m);
                    sync.count("moment_gated_given_back");
                    events.push(json!({"sync": "moment_given_back", "moment": m, "ordinary_taken": ordinary}));
                    want -= 1;
                }
            }
        }
        for m in &ts.moments {
            let ok = game.award_logged_historic_moment(0, m);
            sync.count(if ok { "moment_from_log" } else { "moment_from_log_refused" });
            events.push(json!({"sync": "moment", "moment": m, "ok": ok}));
        }
        if gp_from_log {
            for id in &ts.great_people {
                let Some(spec) = game.rules.great_people.get(id.as_str()).cloned() else {
                    events.push(json!({"sync": "great_person", "id": id, "error": "not in the roster"}));
                    continue;
                };
                let kind = spec.kind.to_string();
                let cost = game.gp_cost(0, &kind);
                let points = game.players[0].gpp.get(&kind).copied().unwrap_or(0.0);
                game.players[0].gpp.insert(kind.clone(), (points - cost).max(0.0));
                *game.players[0].gp_claimed.entry(kind.clone()).or_insert(0) += 1;
                game.players[0].great_people.push(id.clone());
                game.retired_great_people.insert(id.clone());
                sync.count(if points + 1e-9 >= cost { "great_person_recruited" } else { "great_person_recruited_points_short" });
                events.push(json!({"sync": "great_person", "id": id, "kind": kind, "points": points, "cost": cost}));
            }
        }
        // Phase 10 sync: the human's decisions from the save at this turn's start.
        // Phase 11 (--early-sync): the decisions the save at t + 1 shows were
        // made during turn t, so they are applied just before turn t's tick
        // (below) and only the retries of refused cards and governments run here.
        if early_sync && t > 1 {
            apply_decisions(&mut game, &mut sync, &empty, t, &mut pending_government, &mut want_policies, &mut events);
        } else {
            apply_decisions(&mut game, &mut sync, ts, t, &mut pending_government, &mut want_policies, &mut events);
        }
        if let Some(list) = &ts.dedications {
            for d in list {
                if game.players[0].dedications.contains(d.as_str()) {
                    continue;
                }
                let r = game.apply(0, &Action::ChooseDedication { dedication: Name::new(d) });
                if r.is_err() {
                    game.players[0].dedications.insert(d.clone());
                    sync.count("dedication_forced");
                } else {
                    sync.count("dedication_chosen");
                }
                events.push(json!({"sync": "dedication", "dedication": d, "engine_ok": r.is_ok(),
                                   "err": r.err().map(|e| format!("{e:?}")), "age": game.players[0].age}));
            }
        }
        if force_age {
            if let Some(age) = &ts.age {
                if game.players[0].age != *age {
                    game.players[0].age = age.clone();
                    sync.count("age_forced");
                    events.push(json!({"sync": "age_forced", "age": age}));
                }
            }
        }
        // --free-buildings-early (ablation): buildings granted free during
        // this turn (Trajan's Monuments with Early Empire) are put in before
        // the start-of-turn snapshot, to test whether Player_Stats' row
        // already carries them (owner game 6 T16 culture).
        if free_buildings_early {
            let free: Vec<Purchase> = ts.purchases.iter().filter(|p| p.kind == "free_building").cloned().collect();
            if !free.is_empty() {
                apply_purchases(&mut game, &mut sync, &free, &mut events);
            }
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
            want_tech = Some(tree_node(&game, tech, true));
        }
        if let Some(civic) = &ts.civic {
            want_civic = Some(tree_node(&game, civic, false));
        }
        // The saves' order wins over the logged command (a RESEARCH command
        // carries a queued path; its first node is not always the next one
        // the save gains).
        let next_in = |order: &[String], _prefix: &str, known: &std::collections::BTreeSet<Name>, tech: bool, game: &Game| {
            order.iter().map(|n| tree_node(game, n, tech)).find(|n| {
                let ok = if tech { game.rules.techs.contains_key(n.as_str()) } else { game.rules.civics.contains_key(n.as_str()) };
                ok && !known.contains(&Name::new(n))
            })
        };
        if let Some(n) = next_in(&script.tech_order, "TECH_", &game.players[0].techs.iter().copied().collect(), true, &game) {
            want_tech = Some(n);
        }
        if let Some(n) = next_in(&script.civic_order, "CIVIC_", &game.players[0].civics.iter().copied().collect(), false, &game) {
            want_civic = Some(n);
        }
        // A switch away from a node under way keeps that node's progress
        // (Civ 6 banks every node; the engine does so only for mirrored
        // games), so the driver banks it here and restores it on return.
        // A node the real game finishes this turn that the replay cannot, with
        // a goody hut's unexplained reward in hand: the hut's boost (inferred).
        sync.hut_credit += ts.goody_huts_unexplained;
        if sync.hut_credit > 0 {
            let (sci, cul) = game.player_turn_science_and_culture(0);
            for node in &ts.completes {
                let tech = node.starts_with("TECH_");
                let name = tree_node(&game, node, tech);
                let p = &game.players[0];
                let current = if tech { p.research.as_deref() } else { p.civic.as_deref() };
                if current != Some(name.as_str()) || sync.hut_credit == 0 {
                    continue;
                }
                let (progress, cost, y) = if tech {
                    (p.research_progress, game.tech_cost(&name), sci)
                } else {
                    (p.civic_progress, game.civic_cost(&name), cul)
                };
                if progress + y + 1e-9 < cost && game.grant_logged_boost(0, &name, tech) {
                    sync.hut_credit -= 1;
                    sync.count("boost_inferred_goody_hut");
                    events.push(json!({"sync": "boost_inferred_goody_hut", "node": name}));
                }
            }
        }
        // A node this turn's yield finishes is not switched away from: the
        // owner's next pick, logged during the turn the node completes, lands
        // when it has (owner game 6: Early Empire is in the T17 save, while
        // Craftsmanship was picked on T16).
        let (sci_now, cul_now) = game.player_turn_science_and_culture(0);
        let finishing = |game: &Game, tech: bool| {
            let p = &game.players[0];
            match (tech, p.research.as_deref(), p.civic.as_deref()) {
                (true, Some(node), _) => p.research_progress + sci_now >= game.tech_cost(node) - 1e-9,
                (false, _, Some(node)) => p.civic_progress + cul_now >= game.civic_cost(node) - 1e-9,
                _ => false,
            }
        };
        if let Some(tech) = want_tech.clone() {
            if game.players[0].techs.contains(&Name::new(&tech)) {
                want_tech = None;
            } else if finishing(&game, true) && game.players[0].research.as_deref() != Some(tech.as_str()) {
                events.push(json!({"research": tech, "pending": "current node finishes this turn"}));
            } else if game.players[0].research.as_deref() != Some(tech.as_str()) {
                let (ok, err, banked) = switch_node(&mut game, &mut tech_bank, &tech, true);
                events.push(json!({"research": tech, "ok": ok, "err": err, "banked": banked}));
            }
        }
        if let Some(civic) = want_civic.clone() {
            if game.players[0].civics.contains(&Name::new(&civic)) {
                want_civic = None;
            } else if finishing(&game, false) && game.players[0].civic.as_deref() != Some(civic.as_str()) {
                events.push(json!({"civic": civic, "pending": "current node finishes this turn"}));
            } else if game.players[0].civic.as_deref() != Some(civic.as_str()) {
                let (ok, err, banked) = switch_node(&mut game, &mut civic_bank, &civic, false);
                events.push(json!({"civic": civic, "ok": ok, "err": err, "banked": banked}));
            }
        }
        // A node a boost completed mid-turn leaves the slot empty: the saves'
        // order picks the next one before the cheapest-node fallback.
        if game.players[0].research.is_none() {
            if let Some(n) = next_in(&script.tech_order, "TECH_", &game.players[0].techs.iter().copied().collect(), true, &game) {
                let _ = switch_node(&mut game, &mut tech_bank, &n, true);
            }
        }
        if game.players[0].civic.is_none() {
            if let Some(n) = next_in(&script.civic_order, "CIVIC_", &game.players[0].civics.iter().copied().collect(), false, &game) {
                let _ = switch_node(&mut game, &mut civic_bank, &n, false);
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
        // --route-posts FILE (ablation): [[ox, oy, dx, dy, own, foreign], ...]
        // trading posts the real route path crosses, through the engine's
        // observed-route hook (the path itself is not decoded from the saves).
        for (ox, oy, dx, dy, own, foreign) in &route_posts {
            let dpos = civvis::hex::offset_to_axial(*dx, *dy);
            let dest = game.cities.iter().find(|(_, c)| c.pos == dpos).map(|(id, _)| *id);
            if let (Some(o), Some(d)) = (city_at(&game, *ox, *oy), dest) {
                if game.observed_route_posts.get(&(o, d)) != Some(&(*own, *foreign)) {
                    std::sync::Arc::make_mut(&mut game.observed_route_posts).insert((o, d), (*own, *foreign));
                    events.push(json!({"sync": "route_posts", "route": [[ox, oy], [dx, dy]], "own": own, "foreign": foreign}));
                }
            }
        }
        // Boosts first: a Eureka that completes a node mid-turn (engine rule)
        // lands before the builder and production orders it unlocks.
        for b in &ts.boosts {
            let techs = b.starts_with("TECH_");
            let name = tree_node(&game, b, techs);
            let paid = game.grant_logged_boost(0, &name, techs);
            sync.count(if paid { "boost_from_log" } else { "boost_already_paid" });
            events.push(json!({"sync": "boost", "node": name, "paid": paid}));
        }
        for route in &ts.trade {
            let (ok, err, supplied) = start_route_to(&mut game, route, &sync.cs_seats);
            // The new route's origin yields (city yields with and without it).
            if ok {
                if let Some(o) = city_at(&game, route.origin.0, route.origin.1) {
                    let dpos = civvis::hex::offset_to_axial(route.dest.0, route.dest.1);
                    if let Some(k) = game.routes.iter().rposition(|r| r.origin == o && game.cities.get(&r.dest).is_some_and(|c| c.pos == dpos)) {
                        let with = game.city_yields_model(o);
                        let r = game.routes.remove(k);
                        let without = game.city_yields_model(o);
                        game.routes.insert(k, r);
                        let path: Vec<String> = game
                            .route_cities_on_path(game.cities[&o].pos, dpos)
                            .iter()
                            .map(|c| game.cities[c].name.clone())
                            .collect();
                        let probe: Vec<(i32, i32, u8, String)> = [(20, 32), (20, 30), (19, 31), (45, 24), (45, 25)]
                            .iter()
                            .map(|&(x, y)| {
                                let t = &game.map.tiles[&civvis::hex::offset_to_axial(x, y)];
                                (x, y, t.road, t.terrain.as_str().to_string())
                            })
                            .collect();
                        let walk: Vec<(i32, i32)> = game
                            .route_tiles_on_path(game.cities[&o].pos, dpos)
                            .iter()
                            .map(|p| civvis::hex::axial_to_offset(p.0, p.1))
                            .collect();
                        events.push(json!({"route_yields": [route.origin, route.dest], "path_cities": path, "walk": walk, "walk_found": game.route_walk_found(game.cities[&o].pos, dpos),
                            "probe": probe, "food": with.food - without.food,
                            "production": with.production - without.production, "gold": with.gold - without.gold,
                            "science": with.science - without.science, "culture": with.culture - without.culture,
                            "faith": with.faith - without.faith}));
                    }
                }
            }
            events.push(json!({"trade": [route.origin, route.dest], "ok": ok, "err": err,
                               "trader_supplied_by_log": supplied}));
        }
        for imp in &ts.improve {
            // --defer-improvements: an improvement (not a chop, harvest or
            // clearing) is put down at the start of the next turn, after
            // this turn's production (owner game 6, T6: the mine on (19, 29)
            // is missing from T6's 8 production and present in T7's 10).
            let instant = matches!(short(&imp.improvement, "IMPROVEMENT_").as_str(), "remove_feature" | "harvest_resource");
            if defer_improvements && !instant {
                pending_improve.push(imp.clone());
                events.push(json!({"improve": [imp.x, imp.y], "deferred": "start of next turn"}));
                continue;
            }
            if let Some(retry) = do_improve(&mut game, imp, &mut events) {
                pending_improve.push(retry);
            }
        }
        for p in &ts.produce {
            let Some(cid) = city_at(&game, p.city.0, p.city.1) else {
                events.push(json!({"produce": p.item, "city": p.city, "error": "no city"}));
                continue;
            };
            if p.item == "NONE" {
                let had = clear_production(&mut game, cid);
                events.push(json!({"produce": "NONE", "city": p.city, "cleared": had}));
                continue;
            }
            match item(&game, &p.item, p.at) {
                Ok(it) => {
                    let current = game.cities[&cid].queue.first().map(item_key);
                    if current.as_deref() != Some(item_key(&it).as_str()) {
                        let r = game.apply(0, &Action::Produce { city: cid, item: it.clone() });
                        let why = if r.is_err() { refusal_reason(&game, cid, &it) } else { String::new() };
                        events.push(json!({"produce": p.item, "city": p.city, "ok": r.is_ok(),
                                           "err": r.err().map(|e| format!("{e:?}")), "why": why}));
                    }
                }
                Err(why) => events.push(json!({"produce": p.item, "city": p.city, "error": why})),
            }
        }
        if gp_effects {
            for a in &ts.gp_activations {
                let done = game.apply_activated_great_person(0, &a.id, civvis::hex::offset_to_axial(a.at.0, a.at.1));
                sync.count("great_person_activated");
                events.push(json!({"sync": "great_person_activated", "id": a.id, "at": a.at, "applied": done}));
            }
        }
        if save_units && !ts.units_new.is_empty() {
            let (spent, made) = apply_new_units(&mut game, &mut sync, &ts.units_new, &mut events);
            events.push(json!({"units_new_spent": spent, "units_new_made": made, "gold_after": game.players[0].gold}));
        }
        if save_units {
            for civ6 in &ts.units_gone {
                let kind = civvis_unit(&game, civ6).unwrap_or_default();
                let uid = game.units.iter().find(|(_, u)| u.owner == 0 && u.kind.as_str() == kind).map(|(id, _)| *id);
                let ok = uid.is_some_and(|u| game.apply(0, &Action::DisbandUnit { unit: u }).is_ok());
                sync.count(if ok { "unit_gone" } else { "unit_gone_not_found" });
                events.push(json!({"units_gone": kind, "ok": ok}));
            }
        }
        if ts.lump_gold != 0.0 || ts.lump_faith != 0.0 {
            game.players[0].gold += ts.lump_gold;
            game.players[0].faith += ts.lump_faith;
            sync.count("lump");
            events.push(json!({"sync": "lump", "gold": ts.lump_gold, "faith": ts.lump_faith}));
        }
        if !ts.purchases.is_empty() {
            let spent = apply_purchases(&mut game, &mut sync, &ts.purchases, &mut events);
            events.push(json!({"purchases_spent": spent, "gold_after": game.players[0].gold}));
        }
        // What each city produces this turn (after the choices above).
        let before: BTreeMap<u32, (f64, Option<String>, f64)> = game
            .cities
            .iter()
            .filter(|(_, c)| c.owner == 0)
            .map(|(id, c)| (*id, (c.production, c.queue.first().map(item_key), game.city_yields_model(*id).production)))
            .collect();
        // The next save's worked plots: where the citizens stand after this
        // turn's growth (used by the engine only if the population changes).
        if let Some(dir) = &worked_dir {
            let path = std::path::Path::new(dir).join(format!("map{:02}.json", t + 1));
            if let Ok(text) = std::fs::read_to_string(&path) {
                let decoded: DecodedMap = serde_json::from_str(&text).expect("parse --worked map");
                for d in decoded.cities.iter().filter(|c| c.owner == Some(0)) {
                    if let Some(cid) = city_at(&game, d.x, d.y) {
                        let plots = d.citizen_plots();
                        let owned = plots.iter().all(|p| game.map.tiles.get(p).and_then(|t| t.owner_city) == Some(cid));
                        if owned {
                            game.cities.get_mut(&cid).unwrap().worked_after_turn = Some(plots);
                        }
                    }
                }
            }
        }
        if early_sync {
            if let Some(next) = script.turns.get(&(t + 1)) {
                apply_decisions(&mut game, &mut sync, next, t + 1, &mut pending_government, &mut want_policies, &mut events);
            }
        }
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
        era_at_last_turn = era_at_turn_start;
    }
    if worked_dir.is_some() {
        eprintln!("decoded worked plots applied on {}/{} city-turns", forced_total.0, forced_total.1);
    }
    eprintln!("injected: {}", json!(sync.injected));
}

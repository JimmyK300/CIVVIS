//! Phase 12: rules found by reconciling the owner's replayed games with
//! their logs and decoded saves (units now decoded), each pinned with the
//! evidence named in its test. One test per rule.

use civvis::game::{Action, Game, GameOptions};
use civvis::name::Name;

fn game(seed: u64, civs: &[&str]) -> Game {
    let mut options = GameOptions::new(2, 30, 18, seed, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    if !civs.is_empty() {
        options.civs = civs.iter().map(|c| c.to_string()).collect();
    }
    Game::new_with(options)
}

/// Every seat ends its turn once, so the game rolls to the next turn.
fn advance(game: &mut Game) {
    let target = game.turn + 1;
    for _ in 0..game.players.len() * 2 {
        if game.turn >= target && game.current == 0 {
            return;
        }
        let pid = game.current;
        game.apply(pid, &Action::EndTurn).unwrap();
    }
    assert!(game.turn >= target && game.current == 0);
}

/// Seat 0's first city, founded and past its founding tick.
fn capital(g: &mut Game) -> u32 {
    let settler = g
        .units
        .iter()
        .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "settler")
        .map(|(id, _)| *id)
        .unwrap();
    g.apply(0, &Action::FoundCity { unit: settler }).unwrap();
    let cid = *g.cities.iter().find(|(_, c)| c.owner == 0).unwrap().0;
    advance(g);
    advance(g);
    cid
}

/// A strategic resource under a district still accumulates, at the improved
/// rate. The game's accumulation (binary_rules.md P6.3, Release 0x1804ab9d0,
/// FinalRelease 0x180320100) counts a source as improved when it carries a
/// matching unpillaged improvement or an unpillaged district. Owner game 6:
/// Rome's second Horses plot (21,29) lies under its Campus; without it the
/// replay's stock stayed short of Setia's T48 Horseman.
#[test]
fn a_strategic_resource_under_a_district_still_accumulates() {
    let mut g = game(612, &[]);
    let cid = capital(&mut g);
    let centre = g.cities[&cid].pos;
    let owned: Vec<_> = g.cities[&cid].owned_tiles.clone();
    for p in &owned {
        let t = g.map.tiles.get_mut(p).unwrap();
        if t.resource.as_deref() == Some("horses") {
            t.resource = None;
        }
    }
    let plot = *owned.iter().find(|p| **p != centre).unwrap();
    {
        let t = g.map.tiles.get_mut(&plot).unwrap();
        t.terrain = Name::new("grassland");
        t.feature = None;
        t.hills = false;
        t.resource = Some(Name::new("horses"));
        t.improvement = None;
        t.pillaged = false;
        t.district = None;
    }
    g.players[0].techs.insert(Name::new("animal_husbandry"));
    assert_eq!(g.strategic_resource_rate(0, "horses"), 0.0, "an unimproved source gives nothing");
    g.map.tiles.get_mut(&plot).unwrap().district = Some(Name::new("campus"));
    assert_eq!(g.strategic_resource_rate(0, "horses"), 2.0, "a district on the source extracts at 0 + 2");
    g.map.tiles.get_mut(&plot).unwrap().pillaged = true;
    assert_eq!(g.strategic_resource_rate(0, "horses"), 0.0, "a pillaged district does not");
}

/// Upgrading a unit counts as creating the new unit for the era score.
/// Owner game 6 T48: a Warrior vanished and a Legion stood on its plot in the
/// next save, with an upgrade command (UnitCommand eCommand=15) that turn and
/// no Legion produced or bought; DynamicEmpires.csv logs
/// MOMENT_UNIT_CREATED_FIRST_UNIQUE (4) and the first unit requiring a
/// strategic resource on T48. Game 4b T51 shows the same pair.
#[test]
fn an_upgrade_to_a_unique_unit_scores_the_first_unique_unit_moment() {
    let mut g = game(613, &["Rome", "Korea"]);
    let cid = capital(&mut g);
    for t in ["bronze_working", "mining", "iron_working"] {
        g.players[0].techs.insert(Name::new(t));
    }
    g.players[0].gold = 1_000.0;
    g.players[0].strategic_resources.insert(Name::new("iron"), 50.0);
    let pos = g.cities[&cid].pos;
    let warrior = g
        .units
        .iter()
        .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "warrior")
        .map(|(id, _)| *id)
        .unwrap();
    let (x, y) = civvis::hex::axial_to_offset(pos.0, pos.1);
    assert!(civvis::owner_replay::teleport_unit(&mut g, warrior, x, y));
    {
        let u = g.units.get_mut(&warrior).unwrap();
        u.moves_left = 1.0;
        u.acted = false;
    }
    let unique = "historic_moment:unique_unit:legion";
    let strategic = "historic_moment:first_unit_using_resource:iron";
    assert!(!g.players[0].counters.contains_key(unique));
    g.apply(0, &Action::UpgradeUnit { unit: warrior }).unwrap();
    assert_eq!(g.units[&warrior].kind.as_str(), "legion");
    // The first-unique-unit and first-strategic-unit moments are recorded
    // (MOMENT_UNIT_CREATED_FIRST_UNIQUE; the strategic one in its world-first
    // form in a two-seat test world).
    assert!(g.players[0].counters.contains_key(unique), "{:?}", g.players[0].counters);
    assert!(g.players[0].counters.contains_key(strategic), "{:?}", g.players[0].counters);
}

/// A Great Person's instant Gold and Faith are speed-scaled. Owner game 6:
/// Colaeus (`GREATPERSON_FAITH_SMALL`, Amount 100) was activated on T50
/// (Game_GreatPeople.csv) and the Faith balance rose by exactly 50 beyond the
/// turn's yield at Online (Player_Stats rows 50/51).
#[test]
fn a_great_persons_instant_faith_is_speed_scaled() {
    let mut g = game(621, &[]);
    let cid = capital(&mut g);
    let pos = g.cities[&cid].pos;
    let before = g.players[0].faith;
    let done = g.apply_activated_great_person(0, "colaeus", pos);
    assert_eq!(g.players[0].faith - before, 50.0, "{done:?}");
}

/// Imhotep's wonder production is speed-scaled, doubled for an Ancient or
/// Classical wonder and capped at what the wonder still needs (rules
/// database: `GRANT_PRODUCTION_IN_CITY` 350 / 175, KeepOverflow 0). Owner
/// game 6 T54: Setia's wonder gained the 173.6 it still needed, not 175.
#[test]
fn imhotep_fills_the_wonder_on_his_plot_up_to_its_cost() {
    let mut g = game(622, &[]);
    let cid = capital(&mut g);
    let centre = g.cities[&cid].pos;
    let site = *g.cities[&cid].owned_tiles.iter().find(|p| **p != centre).unwrap();
    let item = civvis::game::Item::Wonder { wonder: Name::new("pyramids"), pos: site };
    let cost = g.item_cost_for(0, &item);
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.queue = vec![item.clone()];
        c.production = cost - 100.0;
    }
    g.apply_activated_great_person(0, "imhotep", site);
    assert!((g.cities[&cid].production - cost).abs() < 1e-9, "capped at the cost");
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.production = 0.0;
    }
    g.apply_activated_great_person(0, "imhotep", site);
    // 175 x 2 (an Ancient wonder) x 0.5 (Online), capped at the cost.
    assert_eq!(g.cities[&cid].production, 175.0_f64.min(cost));
}

/// Galileo grants 250 Science per adjacent mountain, not speed-scaled
/// (binary_rules.md P3.9: the adjacent-terrain grant calls GrantYield once per
/// matching plot with no SpeedScale).
#[test]
fn galileo_grants_unscaled_science_per_adjacent_mountain() {
    let mut g = game(623, &[]);
    let cid = capital(&mut g);
    let pos = g.cities[&cid].pos;
    let ring = civvis::hex::neighbors(pos);
    for (i, p) in ring.iter().enumerate() {
        if let Some(t) = g.map.tiles.get_mut(p) {
            t.terrain = Name::new(if i < 2 { "mountain" } else { "grassland" });
        }
    }
    let before = g.players[0].research_progress;
    g.apply_activated_great_person(0, "galileo_galilei", pos);
    assert_eq!(g.players[0].research_progress - before, 500.0);
}

/// Raja Todar Mal's domestic routes pay +1 Gold per specialty district in
/// the destination (`MODIFIER_PLAYER_ADJUST_TRADE_ROUTE_YIELD_PER_SPECIALTY_
/// DISTRICT_FOR_DOMESTIC`, Amount 1); Ibn Fadlan's routes to city-states +2
/// Faith (`MODIFIER_PLAYER_ADJUST_TRADE_ROUTES_CITY_STATE_YIELD`). Both are
/// player modifiers kept after the activation (owner games 6 T58, 4b T48 and
/// T37).
#[test]
fn raja_todar_mal_adds_domestic_route_gold_per_destination_specialty_district() {
    let mut g = game(624, &[]);
    let cid = capital(&mut g);
    let pos = g.cities[&cid].pos;
    let far = *g
        .map
        .tiles
        .keys()
        .filter(|p| g.wdist(**p, pos) == 6 && g.map.tiles[*p].terrain == "grassland")
        .min()
        .expect("a grassland plot six away");
    let other = g.place_city(0, far, None);
    let campus_site = *g.cities[&other].owned_tiles.iter().find(|p| **p != far).unwrap();
    assert!(g.complete_saved_item(0, other, &civvis::game::Item::District { district: Name::new("campus"), pos: campus_site }));
    g.routes.push(civvis::game::TradeRoute { origin: cid, dest: other, owner: 0, ends: 999 });
    let before = g.city_yields(cid).gold;
    g.apply_activated_great_person(0, "raja_todar_mal", pos);
    let after = g.city_yields(cid).gold;
    assert_eq!(after - before, g.city_specialty_district_count(&g.cities[&other]) as f64);
    assert!(after - before >= 1.0);
}

/// A trade route takes a shortest land path, and among the shortest the one
/// on the most roads and cities (FITTED, not read from the binary): on a flat
/// board a route passes a third city of ours on a shortest path joined to the
/// origin by road, where the straight greedy walk does not. Owner game 4b
/// T21: Mediolanum -> Singapore logged 4 Gold = 3 + one Roman post (Rome,
/// reached on the save's road); game 6 T42: Arpinum -> Rome 2 Gold, through
/// Setia.
#[test]
fn a_trade_route_follows_the_road_through_our_city() {
    let mut options = GameOptions::new(2, 40, 30, 631, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    let mut g = civvis::owner_replay::blank_game(options);
    for t in g.map.tiles.values_mut() {
        t.terrain = Name::new("grassland");
        t.feature = None;
        t.hills = false;
        t.resource = None;
        t.road = 0;
    }
    let at = |x: i32, y: i32| civvis::hex::offset_to_axial(x, y);
    let a = g.place_city(0, at(10, 5), None);
    let mid = g.place_city(0, at(13, 10), None);
    let c = g.place_city(0, at(10, 22), None);
    // A road from the origin to the middle city.
    let mut cur = at(10, 5);
    let goal = at(13, 10);
    while cur != goal {
        g.map.tiles.get_mut(&cur).unwrap().road = 1;
        cur = *civvis::hex::neighbors(cur).iter().min_by_key(|n| g.wdist(**n, goal)).unwrap();
    }
    g.map.tiles.get_mut(&goal).unwrap().road = 1;
    let path = g.route_cities_on_path(g.cities[&a].pos, g.cities[&c].pos);
    assert!(path.contains(&mid), "path {path:?} misses the road city {mid}");
    assert_eq!(path.last(), Some(&c));
}

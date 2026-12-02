//! Rules found by the phase-7 residual attribution against the owner's games
//! (turns 31+ of g6 and g4b): the Audience Chamber's reach, BBG's Audience
//! Chamber, Craftsmen and Caravansaries rows (`mods/bbg-7.5.1-min`, from the
//! compiled rules cache), and wonders loaded from a save. One test per rule.

use civvis::game::{Game, GameOptions, Item};
use civvis::name::Name;
use civvis::rules::Rules;
use std::path::PathBuf;
use std::sync::Arc;

fn game(bbg: bool) -> Game {
    let mut options = GameOptions::new(2, 30, 18, 6_161, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    let mut g = Game::new_with(options);
    if bbg {
        let (rules, _) = civvis::mods::load(&[PathBuf::from("mods/bbg-7.5.1-min")]).expect("overlay loads");
        g.rules = Arc::new(rules);
    }
    g.turn = 40;
    g
}

/// Two clear plains sites at least 5 apart, away from units.
fn sites(g: &Game) -> (civvis::Pos, civvis::Pos) {
    let ok = |p: &civvis::Pos| {
        let t = &g.map.tiles[p];
        t.owner_city.is_none() && t.terrain.as_str() == "plains" && !t.hills && t.feature.is_none()
            && !g.units.values().any(|u| u.pos == *p)
    };
    let a = *g.map.tiles.keys().find(|p| ok(p)).expect("site a");
    let b = *g.map.tiles.keys().find(|p| ok(p) && g.wdist(**p, a) >= 6).expect("site b");
    (a, b)
}

/// An owned land plot next to the city centre, cleared to grassland.
fn plot_next_to(g: &mut Game, cid: u32, not: &[civvis::Pos]) -> civvis::Pos {
    let city = &g.cities[&cid];
    let pos = *city
        .owned_tiles
        .iter()
        .find(|p| **p != city.pos && g.nbrs(city.pos).contains(p) && !not.contains(p) && !g.rules.is_water(&g.map.tiles[*p]))
        .unwrap();
    let t = g.map.tiles.get_mut(&pos).unwrap();
    t.terrain = Name::new("grassland");
    t.hills = false;
    t.feature = None;
    t.resource = None;
    t.improvement = None;
    pos
}

/// Rome's city A with a Government Plaza and an Audience Chamber; city B
/// with an established governor (Pingala, whose level-0 rows pay nothing
/// here) and no chamber.
fn chamber_and_governor_city(bbg: bool) -> (Game, u32, u32) {
    let mut g = game(bbg);
    let (a, b) = sites(&g);
    let ca = g.place_city(0, a, None);
    let cb = g.place_city(0, b, None);
    let plaza = plot_next_to(&mut g, ca, &[]);
    assert!(g.complete_saved_item(0, ca, &Item::District { district: Name::new("government_plaza"), pos: plaza }));
    g.load_saved_governor(0, "pingala", cb, &[], true).unwrap();
    (g, ca, cb)
}

/// Base Gathering Storm: the Audience Chamber's Amenity and Housing rows are
/// MODIFIER_PLAYER_CITIES_* with CITY_HAS_GOVERNOR_REQUIREMENTS, so they pay
/// in every city of the owner with an established Governor (GS: +2 Amenities,
/// +4 Housing), not only in the chamber's own city.
#[test]
fn audience_chamber_reaches_every_governor_city() {
    let (mut g, ca, cb) = chamber_and_governor_city(false);
    let housing = g.city_housing(&g.cities[&cb]);
    let amenity = g.city_amenity_surplus(&g.cities[&cb]);
    assert!(g.complete_item_now(0, ca, &Item::Building { building: Name::new("audience_chamber") }));
    assert_eq!(g.city_housing(&g.cities[&cb]), housing + 4.0);
    assert_eq!(g.city_amenity_surplus(&g.cities[&cb]), amenity + 2);
}

/// BBG 7.5.1 (sql/XP1/Buildings_XP1_or_XP2.sql:29-38): cities with a Governor
/// get +3 Food (GOV_TALL_FOOD_BUFF), 3 Housing and 1 Amenity from the
/// Audience Chamber.
#[test]
fn bbg_audience_chamber_feeds_governor_cities() {
    let (mut g, ca, cb) = chamber_and_governor_city(true);
    let food = g.city_yields_model(cb).food;
    let housing = g.city_housing(&g.cities[&cb]);
    let amenity = g.city_amenity_surplus(&g.cities[&cb]);
    assert!(g.complete_item_now(0, ca, &Item::Building { building: Name::new("audience_chamber") }));
    assert!((g.city_yields_model(cb).food - food - 3.0).abs() < 1e-9);
    assert_eq!(g.city_housing(&g.cities[&cb]), housing + 3.0);
    assert_eq!(g.city_amenity_surplus(&g.cities[&cb]), amenity + 1);
}

/// BBG Craftsmen (sql/Base/Policies.sql:409-417): +2 Production in a city
/// with an Industrial Zone (BBG_CRAFTSMEN_FLAT_PROD) and +50% (GS +100%)
/// Industrial Zone adjacency.
#[test]
fn bbg_craftsmen_pays_cities_with_an_industrial_zone() {
    assert_eq!(Rules::shipped().policies["craftsmen"].effects.get("industrial_zone_adjacency_pct"), Some(&100.0));
    let mut g = game(true);
    assert_eq!(g.rules.policies["craftsmen"].effects.get("industrial_zone_adjacency_pct"), Some(&50.0));
    let (a, _) = sites(&g);
    let cid = g.place_city(0, a, None);
    let iz = plot_next_to(&mut g, cid, &[]);
    assert!(g.complete_saved_item(0, cid, &Item::District { district: Name::new("industrial_zone"), pos: iz }));
    let before = g.city_yields_model(cid).production;
    let district_before: f64 = g.city_yield_ledger(cid).districts.iter().map(|d| d.2.production).sum();
    g.players[0].policies.insert(Name::new("craftsmen"));
    let after = g.city_yields_model(cid).production;
    let district_after: f64 = g.city_yield_ledger(cid).districts.iter().map(|d| d.2.production).sum();
    // The flat +2 is city-level: whatever the adjacency change, it is there.
    assert!((after - before - (district_after - district_before) - 2.0).abs() < 1e-9, "{before} -> {after}");
    let mut no_iz = game(true);
    let c2 = no_iz.place_city(0, a, None);
    let b2 = no_iz.city_yields_model(c2).production;
    no_iz.players[0].policies.insert(Name::new("craftsmen"));
    assert_eq!(no_iz.city_yields_model(c2).production, b2, "no Industrial Zone, no flat Production");
}

/// BBG Caravansaries and Triangular Trade: +1 Production on international
/// routes (BBG_CARAVANSARIES_TRADEROUTEPRODUCTION,
/// BBG_TRIANGULAR_TRADE_TRADEROUTEPRODUCTION); base GS has Gold only.
#[test]
fn bbg_caravansaries_pay_production_on_international_routes() {
    let base = Rules::shipped();
    let bbg = game(true).rules.clone();
    for card in ["caravansaries", "triangular_trade"] {
        assert_eq!(base.policies[card].effects.get("international_trade_production"), None);
        assert_eq!(bbg.policies[card].effects.get("international_trade_production"), Some(&1.0));
        assert_eq!(bbg.policies[card].effects.get("trade_gold"), base.policies[card].effects.get("trade_gold"));
    }
}

/// A wonder the save shows is loaded on its plot even when the decoded map
/// already carries it there (the ordinary completion then refuses: the
/// wonder counts as built), and loading it twice changes nothing.
#[test]
fn saved_wonders_stand_on_their_saved_plots() {
    let mut g = game(true);
    let (a, _) = sites(&g);
    let cid = g.place_city(0, a, None);
    let plot = plot_next_to(&mut g, cid, &[]);
    g.map.tiles.get_mut(&plot).unwrap().wonder = Some(Name::new("temple_artemis"));
    let wonder = Item::Wonder { wonder: Name::new("temple_artemis"), pos: plot };
    let mut ordinary = g.clone();
    assert!(!ordinary.complete_item_now(0, cid, &wonder));
    assert!(g.complete_saved_item(0, cid, &wonder));
    assert_eq!(g.cities[&cid].wonders.get(&Name::new("temple_artemis")), Some(&plot));
    assert!(g.complete_saved_item(0, cid, &wonder), "a second load is a no-op");
}

/// Singapore's suzerain bonus (MINOR_CIV_SINGAPORE_PRODUCTION_PER_MAJOR_TRADE_PARTNER)
/// ships as MODIFIER_PLAYER_ADJUST_TRADE_ROUTE_YIELD_FOR_INTERNATIONAL, Amount 2:
/// +2 Production on every international route, a city-state destination
/// included (the owner's g4b trade log: 3 Production at the origin of routes
/// to Singapore, Samarkand and a Maori city under Caravansaries).
#[test]
fn singapore_pays_every_international_route() {
    let route_production = |singapore_ours: bool| {
        let mut g = game(false);
        for civic in ["code_of_laws", "foreign_trade"] {
            g.players[0].civics.insert(Name::new(civic));
        }
        let (a, b) = sites(&g);
        let origin = g.place_city(0, a, None);
        let (ours, rival) = if singapore_ours { (3, 0) } else { (0, 3) };
        g.load_saved_city_state("Singapore", 0, ours, 1, rival).unwrap();
        let samarkand = g.load_saved_city_state("Samarkand", 0, 1, 1, 0).unwrap();
        let dest = g.place_city(samarkand, b, None);
        let (x, y) = civvis::hex::axial_to_offset(a.0, a.1);
        let trader = civvis::owner_replay::place_unit(&mut g, "trader", 0, x, y);
        let before = g.city_yields_model(origin).production;
        g.apply(0, &civvis::game::Action::TradeRoute { unit: trader, city: dest }).expect("route starts");
        g.city_yields_model(origin).production - before
    };
    assert!((route_production(true) - route_production(false) - 2.0).abs() < 1e-9);
}

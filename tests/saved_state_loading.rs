//! Loading a saved game's state (owner_replay --state): governors with their
//! promotions, city-states with envoys, districts on their saved plots, and
//! the BBG 7.5.1 governor rows the owner's games use (`mods/bbg-7.5.1-min`,
//! from the compiled rules cache `GovernorPromotionModifiers`). One test per
//! rule.

use civvis::game::{Action, Game, GameOptions, Item};
use civvis::name::Name;
use std::path::PathBuf;
use std::sync::Arc;

fn bbg_game() -> Game {
    let mut options = GameOptions::new(2, 30, 18, 6_161, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    let mut g = Game::new_with(options);
    let (rules, _) = civvis::mods::load(&[PathBuf::from("mods/bbg-7.5.1-min")]).expect("overlay loads");
    g.rules = Arc::new(rules);
    g.turn = 40;
    g
}

/// A clear plains plot with no unit on it and none of `avoid` within 4.
fn site(g: &Game, avoid: &[civvis::Pos]) -> civvis::Pos {
    *g.map
        .tiles
        .keys()
        .filter(|p| !g.units.values().any(|u| u.pos == **p))
        .filter(|p| avoid.iter().all(|a| g.wdist(**p, *a) > 4))
        .find(|p| {
            let t = &g.map.tiles[*p];
            t.owner_city.is_none() && t.terrain.as_str() == "plains" && !t.hills && t.feature.is_none()
        })
        .expect("a plains plot")
}

/// An owned land plot of the city, not its centre, cleared.
fn owned_plot(g: &mut Game, cid: u32) -> civvis::Pos {
    let city = &g.cities[&cid];
    let pos = *city
        .owned_tiles
        .iter()
        .find(|p| **p != city.pos && !g.rules.is_water(&g.map.tiles[*p]))
        .unwrap();
    let t = g.map.tiles.get_mut(&pos).unwrap();
    t.terrain = Name::new("grassland");
    t.hills = false;
    t.feature = None;
    t.resource = None;
    t.improvement = None;
    pos
}

/// BBG Liang: Agriculture +1 Food and Zoning Commissioner +1 Production on a
/// plot with an improvement and a resource (`BBG_LIANG_AGRICULTURE_FOOD_IMPROVED`,
/// `BBG_LIANG_PROD_RESOURCES_IMPROVED`); nothing until established.
#[test]
fn bbg_liang_pays_on_improved_resource_plots() {
    let mut g = bbg_game();
    let pos = site(&g, &[]);
    let cid = g.place_city(0, pos, None);
    let plot = owned_plot(&mut g, cid);
    {
        let t = g.map.tiles.get_mut(&plot).unwrap();
        t.resource = Some(Name::new("wheat"));
        t.improvement = Some(Name::new("farm"));
    }
    let before = g.modeled_tile_yields(plot);
    g.load_saved_governor(0, "liang", cid, &["agriculture".into()], false).unwrap();
    assert_eq!(g.modeled_tile_yields(plot).food, before.food, "not established yet");
    let unknown = g
        .load_saved_governor(0, "liang", cid, &["agriculture".into(), "zoning_commissioner".into()], true)
        .unwrap();
    assert!(unknown.is_empty());
    let after = g.modeled_tile_yields(plot);
    assert_eq!(after.food, before.food + 1.0);
    assert_eq!(after.production, before.production + 1.0);
}

/// BBG Liang: Reinforced Infrastructure +1 Production on floodplains
/// (`BBG_REINFORCED_INFRASTRUCTURE_FLOODPLAINS_PROD`).
#[test]
fn bbg_liang_reinforced_infrastructure_pays_on_floodplains() {
    let mut g = bbg_game();
    let pos = site(&g, &[]);
    let cid = g.place_city(0, pos, None);
    let plot = owned_plot(&mut g, cid);
    g.map.tiles.get_mut(&plot).unwrap().feature = Some(Name::new("floodplains"));
    let before = g.modeled_tile_yields(plot).production;
    g.load_saved_governor(0, "liang", cid, &["reinforced_infrastructure".into()], true).unwrap();
    assert_eq!(g.modeled_tile_yields(plot).production, before + 1.0);
}

/// BBG Magnus: Expedition gives a domestic route ending in his city +1 Food
/// and +1 Production at its origin (`SURPLUS_LOGISTICS_TRADE_ROUTE_FOOD`,
/// `BBG_MAGNUS_DOMESTIC_TRADE_ROUTE_PROD`).
#[test]
fn bbg_magnus_expedition_pays_domestic_route_origins() {
    let mut g = bbg_game();
    for civic in ["code_of_laws", "foreign_trade"] {
        g.players[0].civics.insert(Name::new(civic));
    }
    let a = site(&g, &[]);
    let origin = g.place_city(0, a, None);
    let b = *g
        .map
        .tiles
        .keys()
        .filter(|p| g.wdist(**p, a) >= 5 && g.wdist(**p, a) <= 7)
        .find(|p| {
            let t = &g.map.tiles[*p];
            t.owner_city.is_none() && !g.rules.is_water(t) && g.rules.is_passable(t) && t.terrain != "mountain"
        })
        .expect("a second site");
    let dest = g.place_city(0, b, None);
    let (x, y) = civvis::hex::axial_to_offset(a.0, a.1);
    let trader = civvis::owner_replay::place_unit(&mut g, "trader", 0, x, y);
    g.apply(0, &Action::TradeRoute { unit: trader, city: dest }).expect("route starts");
    g.load_saved_governor(0, "magnus", dest, &[], true).unwrap();
    let before = g.city_yields_model(origin);
    g.load_saved_governor(0, "magnus", dest, &["expedition".into()], true).unwrap();
    let after = g.city_yields_model(origin);
    assert!((after.food - before.food - 1.0).abs() < 1e-9, "{} -> {}", before.food, after.food);
    assert!((after.production - before.production - 1.0).abs() < 1e-9);
}

/// A city-state seated from a save: the most envoys (at least 3) make the
/// Suzerain, and an Industrial city-state's first envoy pays the capital +1
/// Production while it builds a building (the engine's type bonus).
#[test]
fn saved_city_states_take_their_envoys_and_pay_type_bonuses() {
    let mut g = bbg_game();
    let pos = site(&g, &[]);
    let cid = g.place_city(0, pos, None);
    g.cities.get_mut(&cid).unwrap().queue = vec![Item::Building { building: Name::new("monument") }];
    let before = g.city_yields_model(cid).production;
    let ba = g.load_saved_city_state("Buenos Aires", 0, 1, 1, 0).unwrap();
    assert_eq!(g.suzerain_of(ba), None);
    assert_eq!(g.city_yields_model(cid).production, before + 1.0);
    let s = g.load_saved_city_state("Singapore", 0, 3, 1, 2).unwrap();
    assert_eq!(g.suzerain_of(s), Some(0));
    let k = g.load_saved_city_state("Kabul", 0, 3, 1, 4).unwrap();
    assert_eq!(g.suzerain_of(k), Some(1));
    assert!(g.load_saved_city_state("Atlantis", 0, 1, 1, 0).is_err());
}

/// A district a save shows is placed on its plot even where today's
/// placement model refuses it: a Campus placed on Horses before Animal
/// Husbandry revealed them. The ordinary completion still refuses.
#[test]
fn saved_districts_stand_on_their_saved_plots() {
    let mut g = bbg_game();
    let pos = site(&g, &[]);
    let cid = g.place_city(0, pos, None);
    g.players[0].techs.insert(Name::new("animal_husbandry"));
    let plot = *g.cities[&cid]
        .owned_tiles
        .iter()
        .find(|p| **p != pos && g.nbrs(pos).contains(p) && !g.rules.is_water(&g.map.tiles[*p]))
        .unwrap();
    {
        let t = g.map.tiles.get_mut(&plot).unwrap();
        t.terrain = Name::new("grassland");
        t.hills = false;
        t.feature = None;
        t.improvement = None;
        t.resource = Some(Name::new("horses"));
    }
    let campus = Item::District { district: Name::new("campus"), pos: plot };
    let mut ordinary = g.clone();
    assert!(!ordinary.complete_item_now(0, cid, &campus), "horses visible: the model refuses");
    assert!(g.complete_saved_item(0, cid, &campus));
    assert_eq!(g.cities[&cid].districts.get(Name::new("campus")), Some(&plot));
}

/// The Civ 6 queue names the owner's logs use reach CIVVIS items through the
/// mirror's vocabulary: tier-named plaza buildings, Theater Square (the
/// unique-prefix rule), Roman Legion, Castle, district projects; a building
/// never resolves to a wonder that shares its stem.
#[test]
fn civ6_queue_names_reach_civvis_items() {
    use civvis::mirror::{civvis_node_name, civvis_project_name};
    let r = civvis::rules::Rules::shipped();
    assert_eq!(civvis_node_name(&r.buildings, "BUILDING_GOV_TALL", "BUILDING_").as_deref(), Some("audience_chamber"));
    assert_eq!(civvis_node_name(&r.buildings, "BUILDING_GOV_WIDE", "BUILDING_").as_deref(), Some("ancestral_hall"));
    assert_eq!(civvis_node_name(&r.buildings, "BUILDING_CASTLE", "BUILDING_").as_deref(), Some("medieval_walls"));
    assert_eq!(civvis_node_name(&r.buildings, "BUILDING_TEMPLE", "BUILDING_").as_deref(), Some("temple"));
    assert_eq!(civvis_node_name(&r.districts, "DISTRICT_THEATER", "DISTRICT_").as_deref(), Some("theater_square"));
    assert_eq!(civvis_node_name(&r.districts, "DISTRICT_GOVERNMENT", "DISTRICT_").as_deref(), Some("government_plaza"));
    assert_eq!(civvis_node_name(&r.units, "UNIT_ROMAN_LEGION", "UNIT_").as_deref(), Some("legion"));
    assert_eq!(civvis_project_name(&r, "PROJECT_ENHANCE_DISTRICT_CAMPUS").as_deref(), Some("campus_research_grants"));
}

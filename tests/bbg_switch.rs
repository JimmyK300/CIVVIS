//! The BBG 7.5.1 engine switch (`Rules::engine_rules`), off by default and
//! switched on by loading the overlay `mods/bbg-7.5.1-min` (its `mod.json`
//! carries `engine_rules`). One test per rule, each citing its BBG source.
//!
//! The overlay's rules are attached to one game (`game.rules`), not installed
//! process-wide, so these tests do not change the ruleset other tests see.

use civvis::game::{Action, Game, GameOptions};
use civvis::name::Name;
use civvis::rules::{EngineRules, Rules};
use std::path::PathBuf;
use std::sync::Arc;

fn bbg_rules() -> Rules {
    let (rules, _) = civvis::mods::load(&[PathBuf::from("mods/bbg-7.5.1-min")])
        .expect("the BBG overlay loads and validates");
    rules
}

fn game(speed: &str) -> Game {
    let mut options = GameOptions::new(2, 30, 18, 4_242, 300, 0);
    options.speed = speed.to_string();
    options.barbarians = false;
    Game::new_with(options)
}

fn bbg_game(speed: &str) -> Game {
    let mut g = game(speed);
    g.rules = Arc::new(bbg_rules());
    g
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

/// A clear land plot for a city, away from the starting units.
fn plain_site(g: &mut Game, hills: bool, terrain: &str) -> civvis::Pos {
    let pos = *g
        .map
        .tiles
        .keys()
        .filter(|p| !g.units.values().any(|u| u.pos == **p))
        .find(|p| {
            let t = &g.map.tiles[*p];
            t.owner_city.is_none() && t.terrain.as_str() == "plains" && !t.hills
        })
        .expect("a plains plot");
    let tile = g.map.tiles.get_mut(&pos).unwrap();
    tile.terrain = Name::new(terrain);
    tile.hills = hills;
    tile.feature = None;
    tile.resource = None;
    tile.improvement = None;
    pos
}

#[test]
fn shipped_rules_switch_no_bbg_rule_on() {
    assert_eq!(Rules::shipped().engine_rules, EngineRules::default());
    let mut g = game("online");
    g.world_era = 0;
    // Base GS: a Classical technology in the Ancient era costs 120%.
    let (tech, spec) = g
        .rules
        .techs
        .iter()
        .find(|(_, t)| t.era == 1)
        .map(|(n, t)| (n.clone(), t.clone()))
        .unwrap();
    assert!((g.tech_cost(tech.as_str()) - spec.cost * 0.5 * 1.2).abs() < 1e-9);
    assert_eq!(g.dark_age_base(), 14);
    assert_eq!(g.district_underbuilt_discount_rate("campus"), 0.40);
    assert_eq!(g.district_underbuilt_discount_rate("government_plaza"), 0.25);
}

#[test]
fn the_bbg_overlay_switches_on_its_engine_rules() {
    let rules = bbg_rules();
    let e = &rules.engine_rules;
    assert_eq!(e.tech_cost_pct_after_world_era.as_ref().unwrap().value, 30.0);
    assert_eq!(e.dark_age_threshold_base.as_ref().unwrap().value, 18.0);
    let centre = e.bbcc_city_centre.as_ref().unwrap();
    assert_eq!((centre.flat.food, centre.flat.production), (3.0, 1.0));
    assert_eq!((centre.hills.food, centre.hills.production), (2.0, 2.0));
    assert!(centre.capital_only);
    assert_eq!(e.trajan_free_building_from.as_ref().unwrap().civic, "early_empire");
    let bands = e.amenity_bands.as_ref().unwrap();
    assert_eq!((bands.happy_pct, bands.ecstatic_pct, bands.displeased_floor), (8.0, 16.0, -3));
}

/// BBG `sql/Base/base.sql:314`: TECH_COST_PERCENT_CHANGE_AFTER_GAME_ERA 30.
/// The CIVIC_ parameter is not touched, so civics stay at 120%.
#[test]
fn bbg_prices_technologies_ahead_of_the_world_era_at_130_percent() {
    let mut g = bbg_game("online");
    g.world_era = 0;
    let (tech, spec) = g
        .rules
        .techs
        .iter()
        .find(|(_, t)| t.era == 1)
        .map(|(n, t)| (n.clone(), t.clone()))
        .unwrap();
    assert!((g.tech_cost(tech.as_str()) - spec.cost * 0.5 * 1.3).abs() < 1e-9);
    let (civic, cspec) = g
        .rules
        .civics
        .iter()
        .find(|(_, t)| t.era == 1)
        .map(|(n, t)| (n.clone(), t.clone()))
        .unwrap();
    assert!((g.civic_cost(civic.as_str()) - cspec.cost * 0.5 * 1.2).abs() < 1e-9);
}

/// BBG `sql/XP1/Other_XP1_or_XP2.sql:364`: DARK_AGE_SCORE_BASE_THRESHOLD 18.
/// Online Ancient line: floor(18 × 80%) − 3 = 11 (base GS: 8).
#[test]
fn bbg_dark_age_line_starts_from_18() {
    let g = bbg_game("online");
    assert_eq!(g.dark_age_base(), 18);
    let speed = civvis::setup::GameSpeed::Online;
    assert_eq!(Game::normal_age_threshold_with_base(speed, 18, 0, 0, 0, 0), 11);
    assert_eq!(Game::normal_age_threshold_for_speed(speed, 0, 0, 0, 0), 8);
}

/// The owner's rules cache, `Districts.CostProgressionParam1`: 35 for the
/// specialty districts, 20 for the Government Plaza (base GS 40 / 25).
#[test]
fn bbg_under_built_district_discount_is_35_and_20() {
    let g = bbg_game("online");
    assert_eq!(g.district_underbuilt_discount_rate("campus"), 0.35);
    assert_eq!(g.district_underbuilt_discount_rate("commercial_hub"), 0.35);
    assert_eq!(g.district_underbuilt_discount_rate("government_plaza"), 0.20);
}

/// BBG `sql/Base/base.sql:370-371` and `:384-386` (compiled `Happinesses`):
/// Happy +8%, Ecstatic +16%, Displeased from −3, Unrest −30%.
#[test]
fn bbg_amenity_bands_are_8_and_16_percent() {
    let rules = bbg_rules();
    let bands = rules.engine_rules.amenity_bands.as_ref().unwrap();
    let m = |s| Game::amenity_yield_mult_in(bands, s);
    assert!((m(5) - 1.16).abs() < 1e-9);
    assert!((m(3) - 1.08).abs() < 1e-9);
    assert!((m(2) - 1.0).abs() < 1e-9);
    assert!((m(-3) - 0.90).abs() < 1e-9);
    assert!((m(-4) - 0.70).abs() < 1e-9);
}

/// BBG `scripts/bbg_script.lua` (`OnBCYCityBuiltLegacy`), BBCC setting 1:
/// the original capital's centre is topped up to 3 Food / 1 Production on
/// flat land and 2 / 2 on hills; other cities are not.
#[test]
fn bbg_tops_up_only_the_capitals_centre() {
    let centre = |g: &mut Game, hills: bool, terrain: &str| {
        let pos = plain_site(g, hills, terrain);
        let cid = g.place_city(0, pos, None);
        let c = g.city_yield_ledger(cid).center;
        (g.cities[&cid].is_capital, c.food, c.production)
    };
    // Flat plains (1 / 1 before the floor): base 2 / 1, BBG capital 3 / 1.
    assert_eq!(centre(&mut game("online"), false, "plains"), (true, 2.0, 1.0));
    let mut g = bbg_game("online");
    assert_eq!(centre(&mut g, false, "plains"), (true, 3.0, 1.0));
    // The second city is not the capital: the plain floor only.
    assert_eq!(centre(&mut g, false, "plains"), (false, 2.0, 1.0));
    // Grassland hills (2 / 1 before the floor... hills add 1 production):
    // BBG capital 2 / 2.
    let mut g = bbg_game("online");
    let (capital, food, production) = centre(&mut g, true, "grassland");
    assert!(capital);
    assert_eq!((food, production), (2.0, 2.0));
}

/// BBG `sql/Base/Rome.sql:5` gates TRAIT_ADJUST_NON_CAPITAL_FREE_CHEAPEST_BUILDING
/// on Early Empire; the modifier has no capital exclusion. Base GS grants the
/// Monument at founding.
#[test]
fn bbg_trajan_monument_waits_for_early_empire() {
    let monument = Name::new("monument");
    let mut base = game("online");
    base.players[0].civ = "Rome".to_string();
    let pos = plain_site(&mut base, false, "plains");
    let cid = base.place_city(0, pos, None);
    assert!(base.cities[&cid].buildings.contains(&monument), "base: at founding");

    let mut g = bbg_game("online");
    g.players[0].civ = "Rome".to_string();
    let pos = plain_site(&mut g, false, "plains");
    let cid = g.place_city(0, pos, None);
    assert!(!g.cities[&cid].buildings.contains(&monument), "BBG: not before Early Empire");
    // Complete Early Empire through the turn: its prerequisites known, the
    // civic chosen and its cost already banked.
    let prereqs: Vec<Name> = g.rules.civics["early_empire"].requires.iter().map(|n| Name::new(n.as_str())).collect();
    for p in prereqs {
        g.players[0].civics.insert(p);
    }
    g.apply(0, &Action::Civic { civic: Name::new("early_empire") }).unwrap();
    g.players[0].civic_progress = 1_000.0;
    advance(&mut g);
    assert!(g.players[0].civics.contains(&Name::new("early_empire")));
    assert!(g.cities[&cid].buildings.contains(&monument), "BBG: granted with Early Empire");
    // A city founded afterwards gets it at founding.
    let pos = plain_site(&mut g, false, "plains");
    let later = g.place_city(0, pos, None);
    assert!(g.cities[&later].buildings.contains(&monument));
}

/// BBG `sql/Base/base.sql:132` sets CITY_AMENITIES_FOR_FREE to 1 (base GS
/// `Expansion2_GlobalParameters.xml:46` sets 0): one Amenity a city needs is
/// free, so cities of 1 and 2 need none, 3 and 4 one, 5 two.
#[test]
fn bbg_frees_one_amenity_per_city() {
    let need = |g: &mut Game, pop: i32| {
        let pos = plain_site(g, false, "plains");
        let cid = g.place_city(0, pos, None);
        g.cities.get_mut(&cid).unwrap().pop = pop;
        let city = g.cities[&cid].clone();
        (g.city_amenities_needed(&city), Game::city_amenities_required(&city))
    };
    let mut base = game("online");
    assert_eq!(need(&mut base, 1), (1, 1));
    assert_eq!(need(&mut base, 3), (2, 2));
    let mut g = bbg_game("online");
    assert_eq!(g.rules.engine_rules.amenities_for_free.as_ref().unwrap().value, 1.0);
    let needs: Vec<i64> = (1..=5).map(|pop| need(&mut g, pop).0).collect();
    assert_eq!(needs, vec![0, 0, 1, 1, 2]);
}

/// BBG `sql/Base/base.sql:133`: the Palace gives 1 Amenity (base GS
/// `Expansion2_Buildings.xml:117-119` gives 2). Data in the overlay.
#[test]
fn bbg_palace_gives_one_amenity() {
    assert_eq!(Rules::shipped().buildings["palace"].amenity, 2.0);
    assert_eq!(bbg_rules().buildings["palace"].amenity, 1.0);
}

/// BBG `BBG_PLANTATION_PROD_FLAT_TILE` (ImprovementModifiers of
/// IMPROVEMENT_PLANTATION: +1 Production, subject set BBG_PLOT_IS_FLAT, an
/// inverted REQUIREMENT_PLOT_IS_HILLS). Owner game g4b, one-turn check with
/// the saves' state loaded: Mediolanum logs 5 / 7 / 9 production at T19 / T21
/// / T24 working 1 / 2 / 3 flat plantations, where the engine gave 4 / 5 / 6.
#[test]
fn bbg_plantation_on_flat_land_gives_one_production() {
    let base = Rules::shipped();
    let bbg = bbg_rules();
    let g = game("online");
    let mut t = g.map.tiles.values().next().unwrap().clone();
    t.terrain = Name::new("plains");
    t.feature = None;
    t.resource = Some(Name::new("incense"));
    t.improvement = Some(Name::new("plantation"));
    t.hills = false;
    assert_eq!(bbg.tile_yields(&t).production - base.tile_yields(&t).production, 1.0, "flat plantation");
    t.hills = true;
    assert_eq!(bbg.tile_yields(&t).production, base.tile_yields(&t).production, "hills plantation");
}

//! Base-game rules read from the game's compiled gameplay library
//! (binary_rules.md, kept beside the owner's game logs, not in this repo),
//! each pinned with numbers from that report or from the owner's Online logs.
//! One test per rule. BBG values stay in the overlay and its switch.

use civvis::game::{Game, GameOptions, Item};
use civvis::name::Name;

fn game() -> Game {
    let mut options = GameOptions::new(2, 30, 18, 6_161, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    let mut g = Game::new_with(options);
    g.turn = 40;
    g
}

/// `n` clear land sites at least 5 apart, away from units.
fn sites(g: &Game, n: usize) -> Vec<civvis::Pos> {
    let mut out: Vec<civvis::Pos> = Vec::new();
    let mut keys: Vec<_> = g.map.tiles.keys().copied().collect();
    keys.sort();
    for p in keys {
        let t = &g.map.tiles[&p];
        let clear = t.owner_city.is_none()
            && matches!(t.terrain.as_str(), "plains" | "grassland")
            && t.feature.is_none()
            && !g.units.values().any(|u| u.pos == p);
        if clear && out.iter().all(|q| g.wdist(*q, p) >= 5) {
            out.push(p);
            if out.len() == n {
                break;
            }
        }
    }
    assert_eq!(out.len(), n, "map has room");
    out
}

/// Rule 1a: a city yield's percentage sources are summed and applied once,
/// `base + trunc(base x sum / 100)` at 1/256, the sum held at -100 or above.
#[test]
fn the_percentage_bucket_is_applied_once_and_truncated_to_a_256th() {
    // 5 Production at Happy (BBG +8): 5 + trunc(102.4)/256.
    assert_eq!(Game::apply_yield_percent(5.0, 8.0), 5.0 + 102.0 / 256.0);
    // +8 (amenity) and +15 (a card) add before the one application.
    assert_eq!(Game::apply_yield_percent(10.0, 8.0 + 15.0), 10.0 + 588.0 / 256.0);
    // Negative sums truncate toward zero: 7 at -10 is 7 - 179/256.
    assert_eq!(Game::apply_yield_percent(7.0, -10.0), 7.0 - 179.0 / 256.0);
    // Unrest (-30) on a -100 card cannot go below nothing.
    assert_eq!(Game::apply_yield_percent(9.0, -130.0), 0.0);
}

/// Rule 1b: luxuries are handed out largest reach first, each to `reach`
/// cities ranked by non-luxury Amenities + received - population, the
/// higher key first (key read from the binary; the direction is the one the
/// owner's g6 and g4b logs fit, 87 / 165 and 19 / 163 city rows against 84
/// and 17). A second copy adds nothing.
#[test]
fn luxuries_go_to_the_highest_ranked_cities_by_amenities_less_population() {
    let mut g = game();
    let spots = sites(&g, 5);
    let ids: Vec<u32> = spots.iter().map(|p| g.place_city(0, *p, None)).collect();
    for (cid, pop) in ids.iter().zip([1, 1, 3, 5, 7]) {
        g.cities.get_mut(cid).unwrap().pop = pop;
    }
    // One improved Silk, twice: the second copy reaches nobody new.
    for cid in &ids[..2] {
        let city = &g.cities[cid];
        let pos = *city.owned_tiles.iter().find(|p| **p != city.pos).unwrap();
        let t = g.map.tiles.get_mut(&pos).unwrap();
        t.resource = Some(Name::new("silk"));
        t.improvement = Some(Name::new("plantation"));
        t.feature = None;
    }
    assert_eq!(g.luxury_amenity_reaches(0), vec![(Name::new("silk"), 4)]);
    let local: Vec<i64> = ids.iter().map(|c| g.city_local_amenities(&g.cities[c])).collect();
    let got: Vec<i64> = ids.iter().map(|c| g.city_luxury_amenities(&g.cities[c])).collect();
    // Keys local - pop; the four highest get the luxury, the lowest does not.
    let mut ranked: Vec<(i64, usize)> =
        local.iter().zip([1i64, 1, 3, 5, 7]).enumerate().map(|(i, (l, p))| (-(l - p), i)).collect();
    ranked.sort();
    let mut expected = vec![0; 5];
    for (_, i) in ranked.iter().take(4) {
        expected[*i] = 1;
    }
    assert_eq!(got, expected, "local Amenities {local:?}");
    assert_eq!(got[4], 0, "the population-7 city is ranked last and gets none");
}

fn one_city() -> (Game, u32) {
    let mut g = game();
    let spot = sites(&g, 1)[0];
    let cid = g.place_city(0, spot, None);
    g.cities.get_mut(&cid).unwrap().founded_turn = None;
    (g, cid)
}

/// Rule 2a: overflow lasts one production step and is capped at this turn's
/// production less what the item still needed; it reaches the next item
/// with that item's multiplier. (The owner's log: 190 of 190 testable
/// completions fit the cap, 0 the uncapped reading.)
#[test]
fn overflow_is_capped_by_what_the_item_still_needed_and_lasts_one_turn() {
    let (mut g, cid) = one_city();
    let monument = Item::Building { building: Name::new("monument") };
    let cost = g.item_cost_for_city(0, cid, &monument);
    let p = g.city_yields(cid).production;
    assert!(p >= 2.0, "the fixture city makes some Production ({p})");
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.queue = vec![monument, Item::Building { building: Name::new("granary") }];
        c.production = cost - 1.0;
        c.production_overflow = 0.0;
    }
    g.run_city_turn(0, cid);
    let c = &g.cities[&cid];
    assert!(c.buildings.contains(&Name::new("monument")));
    assert_eq!(c.production, 0.0, "the excess over the cost is not progress");
    assert!((c.production_overflow - (p - 1.0)).abs() < 1e-9, "p - 1 = {}", c.production_overflow);
    let granary = Item::Building { building: Name::new("granary") };
    let m = g.item_prod_mult(0, cid, Some(&granary));
    let p2 = g.city_yields(cid).production;
    g.run_city_turn(0, cid);
    let c = &g.cities[&cid];
    assert!((c.production - (p2 + p - 1.0) * m).abs() < 1e-9);
    assert_eq!(c.production_overflow, 0.0, "spent once, not carried again");
}

/// Rule 2b: an empty queue banks the turn's production as overflow.
#[test]
fn an_empty_queue_banks_the_turn_as_overflow() {
    let (mut g, cid) = one_city();
    g.cities.get_mut(&cid).unwrap().queue.clear();
    let p = g.city_yields(cid).production;
    g.run_city_turn(0, cid);
    assert!((g.cities[&cid].production_overflow - p).abs() < 1e-9);
}

/// Rule 2c: a chop pays `SpeedScale(c + ((c x 1000/100 - c) x P) / 100)`, P
/// the farther tree's whole percent: a Forest at Online with 16 of 61 civics
/// (P = 26) pays 33, as g4b's chops into Settlers logged (33 x 1.5 = 49.5).
/// It lands at once with the held overflow, times the item's multiplier.
#[test]
fn a_chop_pays_by_game_progress_and_lands_at_once_with_the_held_overflow() {
    let (mut g, cid) = one_city();
    assert_eq!(g.rules.civics.len(), 61);
    let civics: Vec<Name> = g.rules.civics.keys().copied().take(16).collect();
    g.players[0].techs.clear();
    g.players[0].civics = civics.into_iter().collect();
    assert_eq!(g.builder_removal_amount(0, cid, 20.0, false), 33.0);
    assert_eq!(g.builder_removal_amount(0, cid, 10.0, false), 16.0, "jungle 10 + 23, halved");
    // A Granary (32 at Online) still needing 22: 4 held + 33 lands at once,
    // the Granary completes this turn, and the next overflow is the lump less
    // what was needed, 33 - 22 = 11 (the held 4 does not carry on).
    let granary = Item::Building { building: Name::new("granary") };
    assert_eq!(g.item_cost_for_city(0, cid, &granary), 32.0);
    assert_eq!(g.item_prod_mult(0, cid, Some(&granary)), 1.0);
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.queue = vec![granary];
        c.production = 10.0;
        c.production_overflow = 4.0;
    }
    g.add_lump_production(0, cid, 33.0);
    let c = &g.cities[&cid];
    assert!(c.buildings.contains(&Name::new("granary")));
    assert!(c.queue.is_empty());
    assert_eq!(c.production, 0.0);
    assert_eq!(c.production_overflow, 11.0);
}

/// Rule 3: science runs before the cities. A technology finished this turn
/// (Apprenticeship: +1 Production on mines, `tree_effects.json`) already
/// counts in the Production the city adds to its item the same turn.
#[test]
fn a_technology_finished_this_turn_counts_in_this_turns_city_production() {
    let (mut g, cid) = one_city();
    let centre = g.cities[&cid].pos;
    let mine = *g.cities[&cid].owned_tiles.iter().find(|p| **p != centre).unwrap();
    {
        let t = g.map.tiles.get_mut(&mine).unwrap();
        t.terrain = Name::new("plains");
        t.hills = true;
        t.feature = None;
        t.resource = None;
        t.improvement = Some(Name::new("mine"));
    }
    std::sync::Arc::make_mut(&mut g.observed_city_worked_tiles).insert(cid, vec![mine]);
    for tech in ["mining", "currency", "horseback_riding", "animal_husbandry", "pottery", "writing", "bronze_working"] {
        g.players[0].techs.insert(Name::new(tech));
    }
    let tech = "apprenticeship";
    let without = g.city_yields(cid).production;
    g.players[0].techs.insert(Name::new(tech));
    let with = g.city_yields(cid).production;
    g.players[0].techs.remove(&Name::new(tech));
    assert!(with > without, "the mine pays one more with Apprenticeship ({without} -> {with})");
    let cost = g.tech_cost(tech);
    g.players[0].research = Some(tech.to_string());
    g.players[0].research_progress = cost - 0.001;
    let warriors = Item::Unit { unit: Name::new("warrior") };
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.queue = vec![warriors.clone()];
        c.production = 0.0;
        c.production_overflow = 0.0;
    }
    let m = g.item_prod_mult(0, cid, Some(&warriors));
    // Wrap the round so player 0's turn begins.
    let last = g.players.len() - 1;
    g.current = last;
    g.apply(last, &civvis::game::Action::EndTurn).unwrap();
    assert!(g.players[0].techs.contains(&Name::new(tech)), "researched this turn");
    let added = g.cities[&cid].production;
    assert!((added - with * m).abs() < 1e-9, "added {added}, with {with}, without {without}");
}

/// Rule 4a: tech and civic costs are base x (100 + era %) x speed in 1/256
/// steps, floored once, at least 1.
#[test]
fn tree_costs_floor_once_after_the_era_and_speed_steps() {
    let g = game();
    assert_eq!(g.tree_node_cost(25.0, 1.3), 16.0, "25 x 1.3 = 32.5, x 0.5 = 16.25");
    assert_eq!(g.tree_node_cost(25.0, 1.2), 15.0);
    assert_eq!(g.tree_node_cost(55.0, 1.0), 27.0, "27.5 floors");
    assert_eq!(g.tree_node_cost(80.0, 0.8), 32.0);
    assert_eq!(g.tree_node_cost(1.0, 0.8), 1.0, "never below 1");
}

/// Rule 4b: a boost is floor(c x floor(256 x floor(p c / 100) / c) / 256),
/// usually one below 40%, capped at what is left; switching keeps progress
/// per technology.
#[test]
fn boosts_round_below_forty_percent_and_switching_keeps_progress() {
    for (cost, boost) in [(25.0, 9.0), (40.0, 15.0), (50.0, 19.0), (80.0, 31.0)] {
        assert_eq!(Game::boost_amount(cost, 0.4), boost, "cost {cost}");
    }
    let mut g = game();
    g.current = 0;
    let open: Vec<String> = g.available_techs(0).into_iter().map(|t| t.to_string()).collect();
    let (a, b) = (open[0].clone(), open[1].clone());
    g.apply(0, &civvis::game::Action::Research { tech: Name::new(&a) }).unwrap();
    g.players[0].research_progress = 7.0;
    g.apply(0, &civvis::game::Action::Research { tech: Name::new(&b) }).unwrap();
    assert_eq!(g.players[0].research.as_deref(), Some(b.as_str()));
    g.apply(0, &civvis::game::Action::Research { tech: Name::new(&a) }).unwrap();
    assert_eq!(g.players[0].research_progress, 7.0, "{a} kept its 7");
    // Civics pay 40% floored: the logs need 8 for Foreign Trade at 20.
    let civic = "foreign_trade";
    g.players[0].civics.insert(Name::new("code_of_laws"));
    g.players[0].boosted_civics.insert(Name::new(civic));
    g.apply(0, &civvis::game::Action::Civic { civic: Name::new(civic) }).unwrap();
    assert_eq!(g.civic_cost(civic), 20.0);
    assert_eq!(g.players[0].civic_progress, 8.0);
}

/// Rule 5: food to grow is floor((15 + 8(p-1) + (p-1)^1.5) x speed), the
/// power kept to 1/256; only a positive surplus is multiplied, by
/// (1 + band % + growth bonuses) x housing factor x loyalty factor, and
/// growth stops only below 4 over housing.
#[test]
fn growth_threshold_floors_once_and_housing_stops_growth_only_below_minus_four() {
    let (mut g, cid) = one_city();
    let needs: Vec<f64> = (1..=5).map(|p| g.growth_cost(p)).collect();
    assert_eq!(needs, vec![7.0, 12.0, 16.0, 22.0, 27.0], "Online: 7.5, 12, 16.9, 22.1, 27.5 floored");
    g.cities.get_mut(&cid).unwrap().pop = 6;
    let pop = 6.0;
    // 4 Food over the 12 the citizens eat, at a Content balance.
    let food = 2.0 * pop + 4.0;
    let roomy = g.city_growth_surplus(0, cid, food, pop + 2.0, 0);
    assert_eq!(g.city_growth_surplus(0, cid, food, pop - 4.0, 0), roomy * 0.25, "exactly -4: quarter growth");
    assert_eq!(g.city_growth_surplus(0, cid, food, pop - 5.0, 0), 0.0, "below -4: none");
    assert_eq!(g.city_growth_surplus(0, cid, food, pop + 1.0, 0), roomy * 0.5);
    // A deficit is never multiplied.
    assert_eq!(g.city_growth_surplus(0, cid, 2.0 * pop - 3.0, pop - 5.0, -8), -3.0);
}

/// Rule 6: age thresholds are fixed at the era start: base x SLIGHT (Online
/// 80%), -3 in the Ancient era, +1 per city BEYOND THE FIRST, +5 / -5 per
/// past golden / dark age, all unscaled (read from the game binary). The
/// owner's Online BBG game (dark base 18) logged 21 age outcomes at the
/// turn 31, 51 and 71 era changes (DynamicEmpires.csv: cumulative score;
/// Player_Stats.csv: cities at that turn); all 21 follow.
#[test]
fn the_owners_twenty_one_age_outcomes_follow_the_read_thresholds() {
    use civvis::setup::GameSpeed;
    let civs: &[(&str, &[(u32, i64, &str, i64)])] = &[
        ("Rome", &[(31, 20, "golden", 3), (51, 55, "golden", 6), (71, 96, "golden", 9)]),
        ("Aztec", &[(31, 33, "golden", 4), (51, 43, "dark", 6), (71, 73, "golden", 8)]),
        ("Sweden", &[(31, 34, "golden", 4), (51, 49, "dark", 5), (71, 85, "golden", 8)]),
        ("Hungary", &[(31, 30, "golden", 3), (51, 52, "normal", 4), (71, 89, "golden", 6)]),
        ("Babylon", &[(31, 38, "golden", 3), (51, 62, "normal", 4), (71, 90, "normal", 6)]),
        ("Germany", &[(31, 25, "golden", 4), (51, 49, "normal", 6), (71, 77, "normal", 8)]),
        ("Nubia", &[(31, 40, "golden", 4), (51, 57, "dark", 5), (71, 89, "golden", 7)]),
    ];
    let speed = GameSpeed::Online;
    assert_eq!(Game::golden_age_threshold_for_speed(speed, 0, 0, 0, 0), 19, "first golden threshold");
    let mut matched = 0;
    for (civ, eras) in civs {
        let (mut golden, mut dark) = (
            Game::golden_age_threshold_for_speed(speed, 0, 0, 0, 0),
            Game::normal_age_threshold_with_base(speed, 18, 0, 0, 0, 0),
        );
        let (mut before, mut past_dark, mut past_golden) = (0, 0, 0);
        for (era, (turn, score, age, cities)) in eras.iter().enumerate() {
            let earned = score - before;
            let predicted = if earned >= golden { "golden" } else if earned < dark { "dark" } else { "normal" };
            assert_eq!(predicted, *age, "{civ} turn {turn}: earned {earned}, golden {golden}, dark {dark}");
            matched += 1;
            match *age {
                "golden" => past_golden += 1,
                "dark" => past_dark += 1,
                _ => {}
            }
            before = *score;
            golden = Game::golden_age_threshold_for_speed(speed, era + 1, *cities, past_dark, past_golden);
            dark = Game::normal_age_threshold_with_base(speed, 18, era + 1, *cities, past_dark, past_golden);
        }
    }
    assert_eq!(matched, 21);
    // One city adds nothing; three add two.
    assert_eq!(Game::golden_age_threshold_for_speed(speed, 1, 1, 0, 0), 22);
    assert_eq!(Game::golden_age_threshold_for_speed(speed, 1, 3, 0, 0), 24);
}

/// Rule 7: cost progressions in whole numbers truncated at each step, speed
/// last (read from the game binary): GAME_PROGRESS `c + ((c x p1/100 - c)
/// x P) / 100`. With 16 of 61 civics (P = 26): 54 at GAME_COST_ESCALATION
/// 1000 is 54 + trunc(486 x 26 / 100) = 180 (the float rule gave 180.36).
/// The log fit with this arithmetic: 2612 / 2630 in the owner's game
/// (unchanged), 1995 / 2053 in g4b's (one more than the float rule).
#[test]
fn cost_progressions_truncate_at_each_step_before_the_speed() {
    let (mut g, cid) = one_city();
    let _ = cid;
    let civics: Vec<Name> = g.rules.civics.keys().copied().take(16).collect();
    g.players[0].techs.clear();
    g.players[0].civics = civics.into_iter().collect();
    assert_eq!(g.game_progress_cost(0, 54.0, 1000.0), 180.0);
    assert_eq!(g.game_progress_cost(0, 25.0, 1500.0), 25.0 + (350 * 26 / 100) as f64);
    g.players[0].civics.clear();
    assert_eq!(g.game_progress_cost(0, 54.0, 1000.0), 54.0, "P = 0");
}

/// Rule 8: a route's yields are recomputed from the destination's current
/// districts every time they are read (a district finished there raises a
/// running route), and capacity is Foreign Trade + 1 per city with a Market
/// or Lighthouse (read from the game binary; BBG's capacity rows are data).
#[test]
fn route_yields_follow_the_destinations_current_districts_and_capacity_counts_markets() {
    let mut g = game();
    let spots = sites(&g, 2);
    let a = g.place_city(0, spots[0], None);
    let b = g.place_city(0, spots[1], None);
    let before = g.trade_route_yields(0, b);
    let pos = *g.cities[&b].owned_tiles.iter().find(|p| **p != g.cities[&b].pos).unwrap();
    assert!(g.complete_saved_item(0, b, &Item::District { district: Name::new("campus"), pos }));
    let after = g.trade_route_yields(0, b);
    assert_eq!(after.food, before.food + 1.0, "a domestic route gains the Campus's Food");
    g.players[0].civics.clear();
    assert_eq!(g.trade_capacity(0), 0);
    g.players[0].civics.insert(Name::new("foreign_trade"));
    assert_eq!(g.trade_capacity(0), 1);
    g.cities.get_mut(&a).unwrap().buildings.push(Name::new("market"));
    let cpos = *g.cities[&a].owned_tiles.iter().find(|p| **p != g.cities[&a].pos).unwrap();
    assert!(g.complete_saved_item(0, a, &Item::District { district: Name::new("commercial_hub"), pos: cpos }));
    assert_eq!(g.trade_capacity(0), 2, "one Market adds one");
}

/// Rule 9: after the four launches, the expedition covers 50 light-years x
/// the speed (Online 25, Quick 33.5) at 1 a turn plus 1 per laser station,
/// increments unscaled, and its arrival turn is the result the free sim
/// optimises.
#[test]
fn the_expedition_arrives_after_25_light_years_at_online_and_records_its_turn() {
    use civvis::setup::GameSpeed;
    let mut g = game();
    assert_eq!(g.exoplanet_destination(), 25.0);
    g.game_speed = GameSpeed::Quick;
    assert_eq!(g.exoplanet_destination(), 33.5);
    g.game_speed = GameSpeed::Online;
    for p in ["launch_earth_satellite", "launch_moon_landing", "launch_mars_colony", "exoplanet_expedition"] {
        g.players[0].science_projects.insert(p.into());
    }
    g.players[0].counters.insert("project:lagrange_laser_station".to_string(), 1);
    assert_eq!(g.exoplanet_speed(0), 2.0, "1 + one laser station");
    g.players[0].exoplanet_distance = 21.0;
    let last = g.players.len() - 1;
    let mut arrived = None;
    for _ in 0..3 {
        g.current = last;
        g.apply(last, &civvis::game::Action::EndTurn).unwrap();
        if let Some(t) = g.science_victory_arrival_turn(0) {
            arrived = Some(t);
            break;
        }
    }
    let t = arrived.expect("21 + 2 + 2 reaches 25 on the second turn");
    assert_eq!(g.players[0].exoplanet_distance, 25.0);
    assert_eq!(t, 42, "turns 41 and 42 each add 2");
}

/// BBG (overlay and switch): with the player's Amani established in a
/// city-state, a city of that player running a trade route to it gains +2
/// Food and +2 Production as a city yield, once per city (BBG
/// `sql/XP2/Governors.sql`, set by `scripts/bbg_script.lua`). g4b's
/// Lugdunum and Antium logged +2 the turn after their routes to Amani's
/// city-state started, outside the trade log. Off in base rules.
#[test]
fn bbg_amani_pays_cities_trading_with_her_city_state() {
    let gain = |bbg: bool, amani: bool| {
        let mut g = game();
        if bbg {
            let (rules, _) = civvis::mods::load(&[std::path::PathBuf::from("mods/bbg-7.5.1-min")]).expect("overlay loads");
            g.rules = std::sync::Arc::new(rules);
        }
        for civic in ["code_of_laws", "foreign_trade"] {
            g.players[0].civics.insert(Name::new(civic));
        }
        let spots = sites(&g, 2);
        let origin = g.place_city(0, spots[0], None);
        let minor = g.load_saved_city_state("Samarkand", 0, 1, 1, 0).unwrap();
        let dest = g.place_city(minor, spots[1], None);
        if amani {
            g.load_saved_governor(0, "amani", dest, &[], true).unwrap();
        }
        let (x, y) = civvis::hex::axial_to_offset(spots[0].0, spots[0].1);
        let trader = civvis::owner_replay::place_unit(&mut g, "trader", 0, x, y);
        g.apply(0, &civvis::game::Action::TradeRoute { unit: trader, city: dest }).expect("route starts");
        let y = g.city_yields_model(origin);
        (y.food, y.production)
    };
    let (f1, p1) = gain(true, true);
    let (f0, p0) = gain(true, false);
    assert_eq!(f1 - f0, 2.0);
    assert!((p1 - p0 - 2.0).abs() < 0.02, "+2 before the city's percentage bucket: {p0} -> {p1}");
    let (bf1, _) = gain(false, true);
    let (bf0, _) = gain(false, false);
    assert_eq!(bf1, bf0, "base rules: no Amani city bonus");
}

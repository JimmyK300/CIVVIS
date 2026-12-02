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

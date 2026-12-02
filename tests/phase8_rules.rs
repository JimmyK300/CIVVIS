//! Base-game rules read from the game's compiled gameplay library
//! (binary_rules.md, kept beside the owner's game logs, not in this repo),
//! each pinned with numbers from that report or from the owner's Online logs.
//! One test per rule. BBG values stay in the overlay and its switch.

use civvis::game::{Game, GameOptions};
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

//! Phase 10: rules found while replaying the owner's games turn by turn,
//! each pinned with the log or binary evidence named in its test. One test
//! per rule.

use civvis::game::{Action, Game, GameOptions, Item};
use civvis::name::Name;

fn game(speed: &str, seed: u64) -> Game {
    let mut options = GameOptions::new(2, 30, 18, seed, 300, 0);
    options.speed = speed.to_string();
    options.barbarians = false;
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

/// StartEras.Gold for an Ancient start is 10, scaled by the speed's cost
/// percentage. The owner's Online game logs 5 gold on turn 1 for every major
/// and every city-state, before any city exists (Player_Stats.csv, session 5).
#[test]
fn an_ancient_start_gives_every_player_ten_gold_scaled_by_speed() {
    let online = game("online", 515);
    for p in online.players.iter().filter(|p| !p.is_barbarian) {
        assert_eq!(p.gold, 5.0, "{} at Online", p.civ);
    }
    let standard = game("standard", 515);
    assert_eq!(standard.players[0].gold, 10.0);
}

/// Each city runs production before growth (binary_rules.md P2.2). A Settler
/// finished this turn takes its citizen first and the store is judged against
/// the smaller city's threshold: owner game 6, Rome finished its Settler on
/// T10 (42/40) and still had 2 citizens on T11, where growth-first leaves 1.
#[test]
fn a_settler_finished_this_turn_takes_its_citizen_before_the_city_grows() {
    let mut g = game("online", 515);
    let settler = g
        .units
        .iter()
        .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "settler")
        .map(|(id, _)| *id)
        .unwrap();
    g.apply(0, &Action::FoundCity { unit: settler }).unwrap();
    let cid = *g.cities.iter().find(|(_, c)| c.owner == 0).unwrap().0;
    advance(&mut g);
    advance(&mut g);
    let item = Item::Unit { unit: Name::new("settler") };
    let cost = g.item_cost_for_city(0, cid, &item);
    let need1 = g.growth_cost(1);
    let need2 = g.growth_cost(2);
    assert!(need2 - need1 >= 4.0, "thresholds {need1} {need2}");
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.pop = 2;
        // One citizen's store already: enough for size 1 -> 2 whatever this
        // turn's surplus, short of size 2 -> 3 unless the surplus covers the gap.
        c.food = need1;
        c.queue = vec![item.clone()];
        c.production = cost - 0.5;
    }
    let surplus = {
        let ys = g.city_yields(cid);
        let c = &g.cities[&cid];
        g.city_growth_surplus(0, cid, ys.food, g.city_housing(c), g.city_amenity_surplus(c))
    };
    assert!(need1 + surplus < need2, "surplus {surplus} would grow the size-2 city anyway");
    let settlers_before = g.units.values().filter(|u| u.owner == 0 && u.kind.as_str() == "settler").count();
    advance(&mut g);
    let settlers_after = g.units.values().filter(|u| u.owner == 0 && u.kind.as_str() == "settler").count();
    assert_eq!(settlers_after, settlers_before + 1, "the Settler is finished");
    assert_eq!(g.cities[&cid].pop, 2, "settler takes the citizen, then the city grows back to 2");
}

/// `n` clear land sites at least 6 apart, away from units.
fn sites(g: &Game, n: usize) -> Vec<civvis::Pos> {
    let mut out: Vec<civvis::Pos> = Vec::new();
    let mut keys: Vec<_> = g.map.tiles.keys().copied().collect();
    keys.sort();
    for p in keys {
        let t = &g.map.tiles[&p];
        let clear = t.owner_city.is_none()
            && matches!(t.terrain.as_str(), "plains" | "grassland")
            && t.feature.is_none()
            && !g.units.values().any(|u| u.pos == p)
            && g.cities.values().all(|c| g.wdist(c.pos, p) >= 6);
        if clear && out.iter().all(|q| g.wdist(*q, p) >= 6) {
            out.push(p);
            if out.len() == n {
                break;
            }
        }
    }
    assert_eq!(out.len(), n, "map has room");
    out
}

/// binary_rules.md P5.2: "near floodable river" and "near volcano" are
/// once-only moments, and the once-only test searches the game's whole
/// moment list (no era clears it). The owner's logs never repeat either for
/// one player; the engine gave one per city (g6's replay: 2 volcano and 4
/// river moments against 0 and 1 logged).
#[test]
fn a_city_near_a_volcano_scores_the_moment_once_per_game() {
    let mut g = game("online", 6_161);
    let spots = sites(&g, 2);
    for spot in &spots {
        let near = g.nbrs(*spot)[0];
        g.map.tiles.get_mut(&near).unwrap().feature = Some(Name::new("volcano"));
        g.place_city(0, *spot, None);
    }
    let held = g.players[0].counters.get("historic_moment_awards:MOMENT_CITY_BUILT_NEAR_VOLCANO").copied();
    assert_eq!(held, Some(1), "two cities by volcanoes, one moment");
}

/// binary_rules.md P5.2: `ObsoleteEra` is compared with an era from the game
/// configuration, not the world era; the tier-1 government moment (obsolete
/// from the Medieval era in the data) is logged in the Medieval world era in
/// sessions 1, 4 and 5. In an Ancient start it is never retired.
#[test]
fn the_tier_one_government_moment_is_not_retired_by_the_world_era() {
    let mut g = game("online", 515);
    g.world_era = 2;
    g.players[0].civics.insert(Name::new("political_philosophy"));
    g.apply(0, &Action::Government { government: Name::new("classical_republic") }).unwrap();
    let c = &g.players[0].counters;
    let got = c.get("historic_moment_awards:MOMENT_GOVERNMENT_ENACTED_TIER_1_FIRST").copied().unwrap_or(0)
        + c.get("historic_moment_awards:MOMENT_GOVERNMENT_ENACTED_TIER_1_FIRST_IN_WORLD").copied().unwrap_or(0);
    assert_eq!(got, 1, "tier-1 government moment in a Medieval world era");
}

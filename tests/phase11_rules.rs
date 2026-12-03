//! Phase 11: rules found by reconciling the owner's replayed games with
//! their logs turn by turn, each pinned with the evidence named in its test.
//! One test per rule.

use civvis::game::{Action, Game, GameOptions, Item};
use civvis::name::Name;
use std::sync::Arc;

fn game(seed: u64) -> Game {
    let mut options = GameOptions::new(2, 30, 18, seed, 300, 0);
    options.speed = "online".to_string();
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

/// The end-of-turn production step puts the production the city had when
/// the turn began into its item, not what a change made during the turn
/// gives. Owner's Online games: in every single-city build-queue step where
/// the start-of-turn production of two consecutive Player_Stats rows differs,
/// the item gains row t's production (14 of 14, games 2, 3, 4, 6, 4b;
/// `phase11/scripts/prodrow.py`), e.g. g6 T6: Urban Planning slotted and a
/// mine built that turn, the Scout gains 8 (row 6), not 10.
#[test]
fn production_put_into_the_item_is_the_start_of_turn_yield() {
    let mut g = game(515);
    let cid = capital(&mut g);
    let item = Item::Unit { unit: Name::new("warrior") };
    let centre = g.cities[&cid].pos;
    let mut ring: Vec<_> = g.cities[&cid].owned_tiles.iter().copied().filter(|p| *p != centre).collect();
    ring.sort();
    let a = ring[0];
    {
        let t = g.map.tiles.get_mut(&a).unwrap();
        t.terrain = Name::new("grassland");
        t.feature = None;
        t.resource = None;
        t.improvement = None;
        t.hills = false;
    }
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.pop = 1;
        c.queue = vec![item.clone()];
        c.production = 0.0;
        c.production_overflow = 0.0;
    }
    Arc::make_mut(&mut g.observed_city_worked_tiles).insert(cid, vec![a]);
    g.mark_turn_start_production(0);
    let p0 = g.city_yields(cid).production;
    // A change during the turn: the worked plot gets a forest.
    g.map.tiles.get_mut(&a).unwrap().feature = Some(Name::new("forest"));
    let p1 = g.city_yields(cid).production;
    assert!(p1 > p0, "the mid-turn change must raise production ({p0} -> {p1})");
    let mult = g.item_prod_mult(0, cid, Some(&item));
    advance(&mut g);
    let got = g.cities[&cid].production;
    assert!((got - p0 * mult).abs() < 1e-6, "item gained {got}, start-of-turn {p0} x {mult}, mid-turn {p1}");
}

/// Gold and Faith reach the treasury after the city's production, growth and
/// border steps, from the yields as they then stand. Owner's Online games:
/// where two consecutive Player_Stats rows differ in Gold or Faith, the
/// balance change over turn t carries row t+1's yield (31 Gold and 32 Faith
/// turns) and row t's only on 5 (`phase11/scripts/paidrow.py`).
#[test]
fn gold_is_paid_from_the_yields_after_the_city_has_grown() {
    let mut g = game(515);
    let cid = capital(&mut g);
    let centre = g.cities[&cid].pos;
    let mut ring: Vec<_> = g.cities[&cid].owned_tiles.iter().copied().filter(|p| *p != centre).collect();
    ring.sort();
    let (a, b) = (ring[0], ring[1]);
    for p in [a, b] {
        let t = g.map.tiles.get_mut(&p).unwrap();
        t.feature = None;
        t.resource = None;
        t.improvement = None;
    }
    g.map.tiles.get_mut(&a).unwrap().terrain = Name::new("grassland");
    // Coast: the plot the new citizen takes carries Gold.
    g.map.tiles.get_mut(&b).unwrap().terrain = Name::new("coast");
    let need = g_need(&g, 1);
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.pop = 1;
        c.queue = vec![Item::Unit { unit: Name::new("warrior") }];
        c.food = need;
        c.worked_after_turn = Some(vec![a, b]);
    }
    Arc::make_mut(&mut g.observed_city_worked_tiles).insert(cid, vec![a]);
    let before_gold = g.city_yields(cid).gold;
    let balance = g.players[0].gold;
    advance(&mut g);
    assert_eq!(g.cities[&cid].pop, 2, "the city grew");
    let after_gold = g.city_yields(cid).gold;
    assert!(after_gold > before_gold, "the new citizen's coast adds Gold ({before_gold} -> {after_gold})");
    let paid = g.players[0].gold - balance + g.infrastructure_gold_maintenance(0) + g.unit_gold_maintenance(0);
    assert!((paid - after_gold).abs() < 1e-6, "paid {paid}, yields before {before_gold}, after {after_gold}");
}

fn g_need(g: &Game, pop: i32) -> f64 {
    g.growth_cost(pop)
}

/// A city whose citizens were placed by observation (a save, a mirror) keeps
/// them where they are when it grows during the turn; the new citizen takes
/// the governor's pick. Owner game g4b, T12 and T17: the save after each
/// growth keeps every plot of the save before and adds one. Before, the stale
/// observation left the new citizen unemployed (a phantom +0.5 Gold).
#[test]
fn a_city_that_grows_keeps_its_observed_citizens_and_places_the_new_one() {
    let mut g = game(515);
    let cid = capital(&mut g);
    let centre = g.cities[&cid].pos;
    let mut ring: Vec<_> = g.cities[&cid].owned_tiles.iter().copied().filter(|p| *p != centre).collect();
    ring.sort();
    // Observe the citizen on the plot the governor likes least.
    let fresh = g.city_citizen_plan(cid).worked_tiles;
    let odd = *ring.iter().rev().find(|p| !fresh.contains(p)).unwrap();
    let need = g_need(&g, 1);
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.pop = 1;
        c.food = need;
    }
    Arc::make_mut(&mut g.observed_city_worked_tiles).insert(cid, vec![odd]);
    advance(&mut g);
    assert_eq!(g.cities[&cid].pop, 2, "the city grew");
    let plan = g.city_citizen_plan(cid);
    assert_eq!(plan.worked_tiles.len(), 2, "both citizens placed: {:?}", plan.worked_tiles);
    assert!(plan.worked_tiles.contains(&odd), "the observed citizen stays: {:?}", plan.worked_tiles);
}

/// A boost goes through the same add-progress step as a turn's Science
/// (binary_rules.md P2.3), which completes the node when progress reaches its
/// cost: a Eureka that fills the research under way completes it at once,
/// mid-turn. Owner game g4b T18: the plantation the owner built that turn
/// needs the Irrigation its goody-hut Eureka finished.
#[test]
fn a_boost_that_fills_the_research_under_way_completes_it_at_once() {
    let mut g = game(515);
    let _ = capital(&mut g);
    g.players[0].techs.insert(Name::new("pottery"));
    g.apply(0, &Action::Research { tech: Name::new("irrigation") }).unwrap();
    let cost = g.tech_cost("irrigation");
    g.players[0].research_progress = cost - 1.0;
    assert!(g.grant_logged_boost(0, "irrigation", true));
    assert!(g.players[0].techs.contains(&Name::new("irrigation")), "Irrigation known mid-turn");
    assert!(g.players[0].research.is_none());
}

/// The item multiplier of the end-of-turn production step is taken with the
/// cards in force when the turn began, like the production itself. Owner game
/// 6, Rome T25 (City_BuildQueue): the Settler gains 20 = (13 + 7 overflow)
/// x 1.0 on the turn the cards changed, then 19.5 = 13 x 1.5 on T26.
#[test]
fn a_card_slotted_during_the_turn_does_not_multiply_that_turns_production() {
    let mut g = game(515);
    let cid = capital(&mut g);
    let item = Item::Unit { unit: Name::new("settler") };
    {
        let c = g.cities.get_mut(&cid).unwrap();
        c.pop = 2;
        c.queue = vec![item.clone()];
        c.production = 0.0;
        c.production_overflow = 0.0;
    }
    g.mark_turn_start_production(0);
    let p0 = g.city_yields(cid).production;
    let m0 = g.item_prod_mult(0, cid, Some(&item));
    g.players[0].policies.insert(Name::new("colonization"));
    let m1 = g.item_prod_mult(0, cid, Some(&item));
    assert!(m1 > m0, "Colonization must raise the Settler multiplier ({m0} -> {m1})");
    advance(&mut g);
    let got = g.cities[&cid].production;
    assert!((got - p0 * m0).abs() < 1e-6, "Settler gained {got}: start-of-turn {p0} x {m0}, not x {m1}");
}

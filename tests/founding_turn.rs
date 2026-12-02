//! A city adds nothing to its food or production stores on the turn it is
//! founded (evidence: a real BBG Online game, 2026-12-02 — every new city's
//! first City_BuildQueue row is one tick of production, Rome T2 5/5, Antium
//! T16 4/4, Ravenna T19 4/4, Puteoli T29 5.4/5.4, and the capital's growth
//! to size 2 on turn 5 at +3, +3, +2 food rules out a founding-turn food tick
//! against the 7.5-food Online threshold).

use civvis::game::{Action, Game, GameOptions, Item};
use civvis::name::Name;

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

#[test]
fn a_city_founded_by_a_unit_stores_nothing_on_its_founding_turn() {
    let mut options = GameOptions::new(2, 30, 18, 515, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    let mut game = Game::new_with(options);
    let settler = game
        .units
        .iter()
        .find(|(_, u)| u.owner == 0 && u.kind.as_str() == "settler")
        .map(|(id, _)| *id)
        .expect("player 0 starts with a settler");
    game.apply(0, &Action::FoundCity { unit: settler }).unwrap();
    let (cid, _) = game
        .cities
        .iter()
        .find(|(_, c)| c.owner == 0)
        .map(|(id, c)| (*id, c.pos))
        .unwrap();
    assert_eq!(game.cities[&cid].founded_turn, Some(game.turn));
    game.apply(0, &Action::Produce { city: cid, item: Item::Unit { unit: Name::new("scout") } })
        .unwrap();
    advance(&mut game);
    let city = &game.cities[&cid];
    assert_eq!(city.production, 0.0, "no production on the founding turn");
    assert_eq!(city.food, 0.0, "no food on the founding turn");
    advance(&mut game);
    let city = &game.cities[&cid];
    assert!(city.production > 0.0, "production from the next turn on");
    assert!(city.food > 0.0, "food from the next turn on");
}

#[test]
fn a_placed_city_processes_from_its_first_turn() {
    // Mirrors and scenarios place cities with `place_city`; those are not
    // new foundings and must process normally on the turn they appear.
    let mut options = GameOptions::new(2, 30, 18, 515, 300, 0);
    options.barbarians = false;
    let mut game = Game::new_with(options);
    let pos = game
        .units
        .values()
        .find(|u| u.owner == 0 && u.kind.as_str() == "settler")
        .map(|u| u.pos)
        .unwrap();
    let cid = game.place_city(0, pos, None);
    assert_eq!(game.cities[&cid].founded_turn, None);
    game.apply(0, &Action::Produce { city: cid, item: Item::Unit { unit: Name::new("scout") } })
        .unwrap();
    advance(&mut game);
    assert!(game.cities[&cid].production > 0.0);
}

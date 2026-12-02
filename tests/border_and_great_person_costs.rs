//! Two base-rule prices measured on real Online games (2026-12-02), neither
//! changed by BBG:
//! - the culture cost of a city's next plot, read off the per-city border
//!   bank in 100 autosaves (35 plot acquisitions in 12 cities);
//! - a Great Person's price when it joins the timeline, read off all 173
//!   "Added to Present Timeline" rows of `Game_GreatPeople.csv`.

use civvis::game::{Action, Game, GameOptions};
use civvis::name::Name;
use civvis::setup::GameSpeed;

fn online_game() -> Game {
    let mut options = GameOptions::new(2, 30, 18, 7_007, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    Game::new_with(options)
}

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

/// floor((10 + (6n)^1.3) × speed%): the measured Online costs of a city's
/// 1st..7th culture plot are 5, 10, 17, 26, 36, 46, ~57.
#[test]
fn a_culture_plot_costs_the_measured_online_curve() {
    let online: Vec<f64> = (0..7).map(|n| Game::border_plot_culture_cost(GameSpeed::Online, n)).collect();
    assert_eq!(online, vec![5.0, 10.0, 17.0, 26.0, 36.0, 46.0, 57.0]);
    let standard: Vec<f64> = (0..4).map(|n| Game::border_plot_culture_cost(GameSpeed::Standard, n)).collect();
    assert_eq!(standard, vec![10.0, 20.0, 35.0, 52.0]);
}

/// Plots a city did not take with Culture (bought, handed over) do not raise
/// the next culture plot's price: Rome in a real game bought three plots and
/// its next culture plot still cost the n = 4 price. The engine used to count
/// every owned plot past the first seven.
#[test]
fn a_placed_city_falls_back_to_its_owned_plots() {
    // Mirrored and loaded cities are placed: their culture-plot count is
    // unknown, so the price uses the owned plots beyond the first seven.
    let mut g = online_game();
    let pos = *g.map.tiles.keys().find(|p| g.map.tiles[*p].terrain.as_str() == "plains" && !g.units.values().any(|u| u.pos == **p)).unwrap();
    let cid = g.place_city(0, pos, None);
    assert_eq!(g.cities[&cid].culture_plots, None);
}

#[test]
fn bought_plots_do_not_raise_the_next_culture_plot() {
    let mut g = online_game();
    let pos = *g
        .map
        .tiles
        .keys()
        .find(|p| {
            let t = &g.map.tiles[*p];
            t.terrain.as_str() == "plains" && !g.units.values().any(|u| u.pos == **p)
        })
        .unwrap();
    // Founded by a settler: a real founding counts its culture plots from 0.
    let (x, y) = civvis::hex::axial_to_offset(pos.0, pos.1);
    let settler = civvis::owner_replay::place_unit(&mut g, "settler", 0, x, y);
    g.apply(0, &Action::FoundCity { unit: settler }).unwrap();
    let cid = *g.cities.iter().find(|(_, c)| c.pos == pos).map(|(id, _)| id).unwrap();
    assert_eq!(g.cities[&cid].culture_plots, Some(0));
    // Hand the city five more plots, as purchases would.
    let extra: Vec<civvis::Pos> = g
        .map
        .tiles
        .keys()
        .copied()
        .filter(|p| g.map.tiles[p].owner_city.is_none() && g.wdist(*p, pos) == 2)
        .take(5)
        .collect();
    for p in &extra {
        g.map.tiles.get_mut(p).unwrap().owner_city = Some(cid);
        g.cities.get_mut(&cid).unwrap().owned_tiles.push(*p);
    }
    let owned = g.cities[&cid].owned_tiles.len();
    assert_eq!(owned, 12);
    // Five Culture banked buys the first culture plot (cost 5 at Online);
    // under the old count (n = 5) it would have cost far more.
    g.cities.get_mut(&cid).unwrap().border_culture = 5.0;
    advance(&mut g);
    assert_eq!(g.cities[&cid].owned_tiles.len(), owned + 1);
    assert_eq!(g.cities[&cid].culture_plots, Some(1));
}

fn retire_era(g: &mut Game, kind: &str, era: usize) {
    let ids: Vec<String> = g
        .rules
        .great_people
        .iter()
        .filter(|(_, spec)| spec.kind == kind && spec.era == era)
        .map(|(id, _)| id.to_string())
        .collect();
    g.retired_great_people.extend(ids);
}

/// EraBase × (1 + 0.3d)^d × speed, floored to 5, d = eras ahead of
/// max(world era, Classical). Writers are surcharged (Murasaki 75 in a
/// Classical world, Online).
#[test]
fn a_great_person_ahead_of_the_world_era_costs_the_logged_surcharge() {
    let mut g = online_game();
    g.turn = 37;
    g.world_era = 1; // Classical
    g.great_person_offer_costs.clear();
    retire_era(&mut g, "scientist", 1);
    retire_era(&mut g, "writer", 1);
    // Medieval (era 2) people one era ahead: 120 × 1.3 × 50% = 78 -> 75.
    assert_eq!(g.gp_cost(0, "scientist"), 75.0);
    assert_eq!(g.gp_cost(0, "writer"), 75.0);
    // Two eras ahead (a Renaissance scientist): 240 × 1.6² × 50% = 307.2 -> 305.
    let mut g2 = online_game();
    g2.turn = 45;
    g2.world_era = 1;
    g2.great_person_offer_costs.clear();
    retire_era(&mut g2, "scientist", 1);
    retire_era(&mut g2, "scientist", 2);
    assert_eq!(g2.gp_cost(0, "scientist"), 305.0);
}

/// The Ancient era prices Classical people at base, and the people on the
/// timeline at game start carry no surcharge at all (T1: a Medieval engineer
/// at 60 in the Ancient era).
#[test]
fn ancient_era_and_game_start_offers_carry_no_surcharge() {
    let mut g = online_game();
    g.turn = 20;
    g.world_era = 0;
    g.great_person_offer_costs.clear();
    assert_eq!(g.gp_cost(0, "scientist"), 30.0);
    let start = online_game();
    assert_eq!(start.turn, 1);
    let engineer_era = start.current_great_person("engineer").map(|(_, spec)| spec.era).unwrap();
    assert!(engineer_era >= 2, "the first engineer is Medieval or later");
    assert_eq!(start.gp_cost(0, "engineer"), start.rules.great_people[start.current_great_person("engineer").unwrap().0].cost * 0.5);
    let _ = Name::new("engineer");
}

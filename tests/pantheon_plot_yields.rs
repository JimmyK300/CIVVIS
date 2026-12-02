//! Per-improvement pantheons are plot yields
//! (`MODIFIER_CITY_PLOT_YIELDS_ADJUST_PLOT_YIELD` on a plot requirement), so a
//! city collects them only from plots its citizens work. Evidence: a real BBG
//! Online game (2026-12-02) whose capital owned camps but worked none. With
//! Goddess of the Hunt paid on owned camps, the capital's production is 2 above
//! the logged value on every turn from T21; paid on worked plots only, it matches.

use civvis::game::{Game, GameOptions};
use civvis::name::Name;
use std::path::PathBuf;
use std::sync::Arc;

fn capital_with_a_camp(bbg: bool) -> (Game, u32, civvis::Pos, civvis::Pos) {
    let mut options = GameOptions::new(2, 30, 18, 3_131, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    let mut g = Game::new_with(options);
    if bbg {
        let (rules, _) = civvis::mods::load(&[PathBuf::from("mods/bbg-7.5.1-min")]).unwrap();
        g.rules = Arc::new(rules);
    }
    let pos = *g
        .map
        .tiles
        .keys()
        .find(|p| {
            let t = &g.map.tiles[*p];
            t.terrain.as_str() == "plains" && !g.units.values().any(|u| u.pos == **p)
        })
        .unwrap();
    let cid = g.place_city(0, pos, None);
    let ring: Vec<civvis::Pos> = g.cities[&cid].owned_tiles.iter().copied().filter(|p| *p != pos).collect();
    let (camp, other) = (ring[0], ring[1]);
    for p in [camp, other] {
        let t = g.map.tiles.get_mut(&p).unwrap();
        t.terrain = Name::new("plains");
        t.hills = false;
        t.feature = None;
        t.resource = None;
        t.improvement = None;
    }
    g.map.tiles.get_mut(&camp).unwrap().improvement = Some(Name::new("camp"));
    (g, cid, camp, other)
}

fn work(g: &mut Game, cid: u32, plot: civvis::Pos) {
    Arc::make_mut(&mut g.observed_city_worked_tiles).insert(cid, vec![plot]);
}

#[test]
fn goddess_of_the_hunt_pays_only_on_a_worked_camp() {
    let (mut g, cid, camp, other) = capital_with_a_camp(false);
    work(&mut g, cid, other);
    let bare = g.city_yields(cid);
    g.players[0].pantheon = Some("goddess_of_the_hunt".to_string());
    let owned_only = g.city_yields(cid);
    assert_eq!((owned_only.food, owned_only.production), (bare.food, bare.production), "an unworked camp pays nothing");
    work(&mut g, cid, camp);
    g.players[0].pantheon = None;
    let camp_bare = g.city_yields(cid);
    g.players[0].pantheon = Some("goddess_of_the_hunt".to_string());
    let worked = g.city_yields(cid);
    // Base GS: +1 Food and +1 Production on the worked camp.
    assert_eq!(worked.food - camp_bare.food, 1.0);
    assert_eq!(worked.production - camp_bare.production, 1.0);
}

/// BBG 7.5.1 deletes GODDESS_OF_THE_HUNT_CAMP_PRODUCTION
/// (`sql/Base/Beliefs.sql:334`): the worked camp pays +1 Food only.
#[test]
fn bbg_goddess_of_the_hunt_pays_food_but_no_production() {
    let (mut g, cid, camp, _) = capital_with_a_camp(true);
    work(&mut g, cid, camp);
    let bare = g.city_yields(cid);
    g.players[0].pantheon = Some("goddess_of_the_hunt".to_string());
    let paid = g.city_yields(cid);
    assert_eq!(paid.food - bare.food, 1.0);
    assert_eq!(paid.production - bare.production, 0.0);
}

//! Production costs against the owner's real Online-speed game (2026-12-02).
//!
//! `data/fixtures/owner_rome_20261202/production_costs.json` holds every
//! "Production Needed" that game's `City_BuildQueue.csv` logged for an item
//! whose cost row is identical in base Gathering Storm and in the game's own
//! compiled (BBG 7.5.1) ruleset, with the tech/civic counts the owner of the
//! city had when it was priced. For those rows the real game is base-rules
//! evidence, so the simulator must reproduce every one exactly.
//!
//! Regenerate with `tools/civ6_log_rules_check.py --fixture` (see its
//! docstring). That tool also shows the same formula reproducing 2612 of
//! the 2630 logged costs when it is given the game's own compiled ruleset.

use civvis::game::{Game, GameOptions, Item};
use civvis::name::Name;
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Row {
    turn: u32,
    civ: String,
    item: String,
    kind: String,
    name: String,
    techs: usize,
    civics: usize,
    copies: i64,
    under_average: bool,
    logged: f64,
}

fn online_game() -> (Game, u32) {
    let mut options = GameOptions::new(2, 30, 18, 20261202, 300, 0);
    options.speed = "online".to_string();
    let mut game = Game::new_with(options);
    let settler = game
        .player_unit_ids(0)
        .into_iter()
        .find(|unit| game.units[unit].kind == "settler")
        .expect("player 0 starts with a settler");
    let city = game.place_city(0, game.units[&settler].pos, None);
    (game, city)
}

fn set_progress(game: &mut Game, techs: usize, civics: usize, copies: Option<(&str, i64)>) {
    let tech_names: Vec<Name> = game.rules.techs.keys().take(techs).cloned().collect();
    let civic_names: Vec<Name> = game.rules.civics.keys().take(civics).cloned().collect();
    let player = &mut game.players[0];
    player.techs.clear();
    player.civics.clear();
    player.techs.extend(tech_names);
    player.civics.extend(civic_names);
    for key in ["trained:settler", "trained:builder", "trained:spy", "trained:trader"] {
        player.counters.remove(key);
    }
    if let Some((unit, copies)) = copies {
        player.counters.insert(format!("trained:{unit}"), copies);
    }
}

#[test]
fn the_tree_sizes_match_the_shipped_game() {
    // Progress is techs / 77 and civics / 61; every progression formula
    // below depends on these two totals.
    let (game, _) = online_game();
    assert_eq!(game.rules.techs.len(), 77);
    assert_eq!(game.rules.civics.len(), 61);
}

#[test]
fn every_base_rules_cost_logged_in_the_owners_online_game_is_reproduced() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/fixtures/owner_rome_20261202/production_costs.json"
    ))
    .expect("fixture");
    let fixture: Fixture = serde_json::from_str(&text).expect("fixture parses");
    let (mut game, city) = online_game();
    let site = game.cities[&city]
        .owned_tiles
        .iter()
        .copied()
        .find(|pos| *pos != game.cities[&city].pos)
        .expect("a tile next to the city");
    let mut misses = Vec::new();
    let mut checked = 0;
    for row in &fixture.rows {
        if row.under_average {
            // Needs the owner's district counts, which the logs do not carry.
            continue;
        }
        let name = Name::new(&row.name);
        let copies = (row.copies > 0).then_some((row.name.as_str(), row.copies));
        set_progress(&mut game, row.techs, row.civics, copies);
        let sim = match row.kind.as_str() {
            "unit" => game.item_cost_for(0, &Item::Unit { unit: name }),
            "building" => {
                game.item_cost_for_city(0, city, &Item::Building { building: name })
            }
            "wonder" => game.item_cost_for(
                0,
                &Item::Wonder {
                    wonder: name,
                    pos: site,
                },
            ),
            "project" => game.item_cost_for(0, &Item::Project { project: name }),
            "district" => game.item_cost_for_city(
                0,
                city,
                &Item::District {
                    district: name,
                    pos: site,
                },
            ),
            other => panic!("unknown kind {other}"),
        };
        checked += 1;
        if sim != row.logged {
            misses.push(format!(
                "T{:<3} {:<24} {:<40} techs {:>2} civics {:>2} copies {:>2}: logged {:>5} sim {:>7}",
                row.turn,
                row.civ.trim_start_matches("CIVILIZATION_"),
                row.item,
                row.techs,
                row.civics,
                row.copies,
                row.logged,
                sim
            ));
        }
    }
    assert!(checked > 400, "only {checked} rows checked");
    assert!(
        misses.is_empty(),
        "{} of {checked} logged costs differ:\n{}",
        misses.len(),
        misses.iter().take(60).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn online_costs_truncate_to_whole_production() {
    // Granary 65 -> 32 (185 logged rows), Slinger 35 -> 17 (also in the
    // base-rules Online capture data/fixtures/player_transfer/...).
    let (mut game, city) = online_game();
    set_progress(&mut game, 0, 0, None);
    let granary = Item::Building {
        building: Name::new("granary"),
    };
    let slinger = Item::Unit {
        unit: Name::new("slinger"),
    };
    assert_eq!(game.item_cost_for_city(0, city, &granary), 32.0);
    assert_eq!(game.item_cost_for(0, &slinger), 17.0);
}

#[test]
fn traders_scale_with_game_progress_in_base_rules() {
    // Base Units.xml: UNIT_TRADER Cost 40, COST_PROGRESSION_GAME_PROGRESS 400.
    // The owner's log: 21 at 2 techs / 2 civics (3% of 61 civics), 44 at
    // 32 techs (41% of 77): trunc(40 x (1 + 3 x 0.41) / 2) = 44.
    let (mut game, _) = online_game();
    let trader = Item::Unit {
        unit: Name::new("trader"),
    };
    set_progress(&mut game, 2, 2, None);
    assert_eq!(game.item_cost_for(0, &trader), 21.0);
    set_progress(&mut game, 32, 25, None);
    assert_eq!(game.item_cost_for(0, &trader), 44.0);
    set_progress(&mut game, 77, 61, None);
    assert_eq!(game.item_cost_for(0, &trader), 80.0);
}

#[test]
fn spies_escalate_by_previous_copies_in_base_rules() {
    // Base `Units.xml`: UNIT_SPY Cost 225, COST_PROGRESSION_PREVIOUS_COPIES 75.
    // Shipped data only: the owner's game ran BBG, which replaces this with
    // 120 and GAME_PROGRESS 500.
    let (mut game, _) = online_game();
    let spy = Item::Unit {
        unit: Name::new("spy"),
    };
    for (copies, online) in [(0, 112.0), (1, 150.0), (2, 187.0), (3, 225.0)] {
        set_progress(&mut game, 0, 0, Some(("spy", copies)));
        assert_eq!(game.item_cost_for(0, &spy), online, "{copies} earlier spies");
    }
}

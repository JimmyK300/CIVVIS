//! Phase 9: rules read from the game's compiled gameplay library
//! (binary_rules.md passes 3-5, kept beside the owner's game logs, not in
//! this repo), each pinned with numbers from that report or from the owner's
//! Online logs. One test per rule. BBG values stay in the overlay and switch.

use civvis::game::{Game, GameOptions, Item};
use civvis::name::Name;

fn game(bbg: bool) -> Game {
    let mut options = GameOptions::new(2, 30, 18, 6_161, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    let mut g = Game::new_with(options);
    if bbg {
        let (rules, _) = civvis::mods::load(&[std::path::PathBuf::from("mods/bbg-7.5.1-min")])
            .expect("overlay loads");
        g.rules = std::sync::Arc::new(rules);
    }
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

/// A Campus two tiles from a fresh city with `mountains` of its other
/// neighbours turned to mountains, and the given cards in force: the
/// Campus's Science and the city's Science.
fn campus_with(bbg: bool, mountains: usize, cards: &[&str]) -> (f64, f64) {
    let mut g = game(bbg);
    let spot = sites(&g, 1)[0];
    let cid = g.place_city(0, spot, None);
    let center = g.cities[&cid].pos;
    let pos = *g.cities[&cid]
        .owned_tiles
        .iter()
        .filter(|p| **p != center && g.wdist(**p, center) == 1)
        .min()
        .unwrap();
    let mut turned = 0;
    for n in g.nbrs(pos) {
        if n == center {
            continue;
        }
        if let Some(t) = g.map.tiles.get_mut(&n) {
            // Every other neighbour plain grassland: nothing else pays.
            t.terrain = Name::new(if turned < mountains { "mountain" } else { "grassland" });
            t.feature = None;
            t.resource = None;
            t.improvement = None;
            t.wonder = None;
            if turned < mountains {
                turned += 1;
            }
        }
    }
    assert_eq!(turned, mountains);
    for c in cards {
        g.players[0].policies.insert(Name::new(c));
    }
    assert!(g.complete_saved_item(0, cid, &Item::District { district: Name::new("campus"), pos }));
    (g.district_yields(Name::new("campus"), pos).science, g.city_yields_model(cid).science)
}

/// Rule 2b (P3.3, FR P5.1): adjacency rows are floored one by one (already so),
/// then an adjacency card is a per-district percentage on that district's
/// adjacency + flat yield of the card's yield, truncated to a whole number,
/// before the city's shared bucket. BBG 7.5.1 Natural Philosophy is +50 %
/// (`NATURALPHILOSOPHY_DISTRICTSCIENCE` Amount 50) plus +1 Science in every
/// city with a Campus (`BBG_NATURAL_PHILOSOPHY_FLAT_SCIENCE`); the report's
/// examples: +3 gives trunc(4.5) = 4, +5 gives trunc(7.5) = 7.
#[test]
fn adjacency_cards_are_a_truncated_percentage_per_district() {
    // Mountains + the city centre next door (a district: 0.5, floored alone).
    let (plain3, city3) = campus_with(true, 3, &[]);
    assert_eq!(plain3, 3.0, "3 mountains, the centre's half point floored away");
    let (np3, np_city3) = campus_with(true, 3, &["natural_philosophy"]);
    assert_eq!(np3, 4.0, "BBG +50 %: trunc(1.5 x 3)");
    assert!((np_city3 - city3 - 2.0).abs() < 0.05, "+1 Campus adjacency, +1 flat city Science: {city3} -> {np_city3}");
    let (np5, _) = campus_with(true, 5, &["natural_philosophy"]);
    assert_eq!(np5, 7.0, "trunc(1.5 x 5)");
    // Base rules keep the doubling card and no flat row.
    let (base3, base_city3) = campus_with(false, 3, &[]);
    let (base_np3, base_np_city3) = campus_with(false, 3, &["natural_philosophy"]);
    assert_eq!(base_np3, 2.0 * base3);
    assert!((base_np_city3 - base_city3 - base3).abs() < 0.05);
}

/// Rule 2i (P5.4): AI handicap = Value + Extra x (index - 2), Warlord the
/// compiled base; Deity (index 7) is +40 % Science/Culture/Faith, +100 %
/// Production/Gold (city bucket, never Food), +4 combat, +50 % XP, 5 + 5
/// boosts per new era. The owner's logs: every Deity AI's pop-1 capital
/// logs 10 Gold at T2 against the human's bare Palace 5 (+80 % would give 9).
#[test]
fn deity_ai_bonuses_follow_the_warlord_based_ladder() {
    let mut options = GameOptions::new(2, 30, 18, 6_161, 300, 0);
    options.speed = "online".to_string();
    options.barbarians = false;
    options.difficulty = "deity".to_string();
    let mut g = Game::new_with(options);
    let d = &g.rules.difficulties["deity"];
    assert_eq!((d.ai_yield_pct.science, d.ai_yield_pct.culture, d.ai_yield_pct.faith), (40.0, 40.0, 40.0));
    assert_eq!((d.ai_yield_pct.production, d.ai_yield_pct.gold, d.ai_yield_pct.food), (100.0, 100.0, 0.0));
    assert_eq!((d.ai_combat_strength, d.ai_xp_pct, d.ai_era_boosts), (4.0, 50.0, 5));
    // An AI capital at population 1: its Gold doubles against the same city
    // at Prince (no yield handicap in the data), Science x 1.4.
    let capital = |difficulty: &str| {
        let mut options = GameOptions::new(2, 30, 18, 6_161, 300, 0);
        options.speed = "online".to_string();
        options.barbarians = false;
        options.difficulty = difficulty.to_string();
        let mut g = Game::new_with(options);
        let spot = sites(&g, 1)[0];
        let cid = g.place_city(1, spot, None);
        assert!(!g.is_human_seat(1));
        g.city_yields_model(cid)
    };
    let (prince, deity) = (capital("prince"), capital("deity"));
    assert!(prince.gold >= 5.0);
    assert!((deity.gold - 2.0 * prince.gold).abs() < 0.01, "Gold {} -> {}", prince.gold, deity.gold);
    assert!((deity.science - prince.science * 1.4).abs() < 0.02, "Science {} -> {}", prince.science, deity.science);
    let _ = &mut g;
}

/// Rule 2c (P3.2, FR P5.1): unit upkeep per unit is max(0, Maintenance x
/// formation, rounded half up - flat discount); corps x1.5, army x2.
#[test]
fn corps_upkeep_rounds_half_up_before_the_flat_discount() {
    let mut g = game(false);
    let spot = sites(&g, 1)[0];
    g.place_city(0, spot, None);
    let (x, y) = civvis::hex::axial_to_offset(spot.0, spot.1);
    let id = civvis::owner_replay::place_unit(&mut g, "swordsman", 0, x, y);
    let base = g.rules.units["swordsman"].maintenance;
    assert_eq!(base, 2.0, "Swordsman upkeep in the shipped rules");
    let one = g.unit_gold_maintenance(0);
    g.units.get_mut(&id).unwrap().formation = 1;
    let corps = g.unit_gold_maintenance(0);
    assert_eq!(corps - one, 1.0, "2 x 1.5 = 3");
    let id2 = civvis::owner_replay::place_unit(&mut g, "archer", 0, x, y);
    assert_eq!(g.rules.units["archer"].maintenance, 1.0);
    let with_archer = g.unit_gold_maintenance(0);
    g.units.get_mut(&id2).unwrap().formation = 1;
    let with_archer_corps = g.unit_gold_maintenance(0);
    assert_eq!(with_archer_corps - with_archer, 1.0, "1 x 1.5 = 1.5 rounds half up to 2");
}

/// Rule 2f (P3.8): turns to establish = GOVERNOR_BASE_TURNS_TO_ESTABLISH 5 x
/// 100 / TransitionStrength, not scaled by speed. BBG 7.5.1 strengths: Amani
/// 100 (5 turns), Liang/Magnus/Moksha/Pingala/Reyna 125 (4), Victor 150 (3).
/// The owner's Online log: 13 Ambassadors in 5, 25 strength-125 in 4.
#[test]
fn governors_establish_in_500_over_strength_turns_at_every_speed() {
    use civvis::setup::GameSpeed;
    for speed in [GameSpeed::Online, GameSpeed::Epic] {
        for (bbg, turns) in [(true, 4u32), (false, 5u32)] {
            let mut g = game(bbg);
            g.game_speed = speed;
            let spot = sites(&g, 1)[0];
            let cid = g.place_city(0, spot, None);
            g.load_saved_governor(0, "magnus", cid, &[], false).unwrap();
            let now = g.turn;
            g.players[0].governor_roster.get_mut("magnus").unwrap().assigned_turn = now - turns + 1;
            assert_eq!(g.established_governor_city(0, "magnus"), None, "{speed:?} bbg {bbg}: one turn short");
            g.players[0].governor_roster.get_mut("magnus").unwrap().assigned_turn = now - turns;
            assert_eq!(g.established_governor_city(0, "magnus"), Some(cid), "{speed:?} bbg {bbg}: {turns} turns");
        }
    }
}

/// Rule 2j (P5.6): a scheduled World Congress is called once the world era
/// is Medieval or later and ScaleByType(30, SCALING_HALF) turns (Online 20)
/// have passed since the last scheduled one (a counter from the game start).
/// The owner's log: T51 at the Medieval start, then T71.
#[test]
fn world_congress_meets_at_the_medieval_start_then_every_twenty_turns_online() {
    let mut g = game(false);
    let last = g.players.len() - 1;
    g.world_era = 2;
    g.turn = 50;
    g.world_era_since = 50;
    g.world_era_countdown_end = None;
    let mut convened = vec![];
    for _ in 0..22 {
        g.current = last;
        g.apply(last, &civvis::game::Action::EndTurn).unwrap();
        if g.congress.is_some() {
            convened.push(g.turn);
            g.congress = None; // resolve at once; only the schedule is under test
        }
    }
    assert_eq!(g.congress_last_regular, 71);
    assert_eq!(convened, vec![51, 71], "Online: the Medieval start, then 20 turns later");
}

/// Rule 2g (P5.3): improvement housing is pooled over every unpillaged
/// improved plot of the city within 3 tiles (worked or not) and divided once
/// by TilesRequired 2, floored: 3 farms give 1, 4 give 2. Water: 2, coast 3,
/// fresh 5; an Aqueduct makes it max(water + 2, 6).
#[test]
fn improvement_housing_halves_pool_once_and_floor() {
    let farms = |n: usize| {
        let mut g = game(false);
        let spot = sites(&g, 1)[0];
        let cid = g.place_city(0, spot, None);
        let center = g.cities[&cid].pos;
        let mut plots: Vec<_> = g.cities[&cid].owned_tiles.iter().copied().filter(|p| *p != center).collect();
        plots.sort();
        for p in plots.into_iter().take(n) {
            let t = g.map.tiles.get_mut(&p).unwrap();
            t.terrain = Name::new("grassland");
            t.feature = None;
            t.resource = None;
            t.improvement = Some(Name::new("farm"));
        }
        g.city_housing_sources(&g.cities[&cid]).improvements
    };
    assert_eq!(farms(1), 0.0);
    assert_eq!(farms(3), 1.0, "1.5 floors to 1");
    assert_eq!(farms(4), 2.0);
    assert_eq!(farms(5), 2.0);
}

/// Rule 2e (P3.4, corrected in P5.8 for both builds): the player's Great
/// Person percentage is applied through a ratio floored to 1/256:
/// +15 % is 38/256 (14.84 %), so 10 points become 10 + floor(2560 x 38 / 256)/256.
#[test]
fn great_person_player_percentage_is_a_256th_ratio() {
    let mut g = game(false);
    let spot = sites(&g, 1)[0];
    let cid = g.place_city(0, spot, None);
    let pos = *g.cities[&cid].owned_tiles.iter().find(|p| **p != g.cities[&cid].pos).unwrap();
    assert!(g.complete_saved_item(0, cid, &Item::District { district: Name::new("campus"), pos }));
    let before = g.great_person_points_per_turn(0).get("scientist").copied().unwrap_or(0.0);
    assert!(before > 0.0);
    // Classical Republic: GOVERNMENTBONUS_GREAT_PEOPLE +15 %.
    assert_eq!(g.rules.governments["classical_republic"].effects.great_people_pct, 15.0);
    g.players[0].government = Some("classical_republic".to_string());
    let after = g.great_person_points_per_turn(0)["scientist"];
    let fixed = (before * 256.0).floor();
    let want = (fixed + (fixed * 38.0 / 256.0).floor()) / 256.0;
    assert_eq!(after, want, "{before} at +15 %: ratio 38/256, not 1.15");
    assert!(after < before * 1.15);
}

/// Rule 2d (P3.1, FR P5.1): purchases in whole numbers. Plot: 25 x distance,
/// GAME_PROGRESS 500 with P, SpeedScale, down to a multiple of 5 (the owner's
/// Rome paid 30 at P = 7 and 35 at P = 10, distance 2, Online). Unit: 4 x the
/// production cost for Gold, down to a multiple of 5 (Rome's T15 Scout: 60).
#[test]
fn purchases_price_in_whole_numbers_and_round_down_to_five() {
    let mut g = game(false);
    let spot = sites(&g, 1)[0];
    let cid = g.place_city(0, spot, None);
    let techs: Vec<Name> = g.rules.techs.keys().cloned().collect();
    let civics: Vec<Name> = g.rules.civics.keys().cloned().collect();
    g.players[0].techs.clear();
    g.players[0].civics.clear();
    g.players[0].techs.extend(techs.iter().take(6).cloned());
    g.players[0].civics.extend(civics.iter().take(4).cloned());
    // P = max(floor(600/77), floor(400/61)) = 7: 50 + 200 x 7 / 100 = 64 -> 32 -> 30.
    assert_eq!(g.tile_purchase_cost(0, 50.0), 30.0);
    g.players[0].techs.extend(techs.iter().skip(6).take(2).cloned());
    // P = 10: 70 -> 35 -> 35.
    assert_eq!(g.tile_purchase_cost(0, 50.0), 35.0);
    // Distance 1 is 25 x 1, not ring two's 50.
    assert_eq!(g.tile_purchase_cost(0, 25.0), 15.0, "25 + 100 x 10 / 100 = 35 -> 17 -> 15");
    // Scout: 30 Production at Standard, 15 at Online; Gold 4 x 15 = 60.
    assert_eq!(g.unit_purchase_cost(0, cid, "scout", "gold"), Some(60.0));
}

/// Not a rule: prints the shipped ruleset fingerprint so the lib test that
/// pins it (`shipped_ruleset_fingerprint_tracks_the_audited_firaxis_rows`)
/// can be re-pinned without running the lib harness. Run with --nocapture.
#[test]
fn print_the_shipped_ruleset_fingerprint() {
    let fp = civvis::rules::Rules::shipped().source_fingerprint().to_string();
    eprintln!("RULESET_FINGERPRINT {fp}");
    assert!(fp.starts_with("fnv1a64:"));
}

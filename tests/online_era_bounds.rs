use civvis::game::{Action, Game, GameOptions};
use civvis::setup::GameSpeed;

fn advance_to_turn(game: &mut Game, target_turn: u32) {
    assert!(target_turn > game.turn);
    game.turn = target_turn - 1;
    // Wrap out of the last player's turn so `Game` increments `self.turn` to
    // `target_turn` and runs `process_eras()`.
    let last_pid = game.players.len() - 1;
    game.current = last_pid;
    game.apply(last_pid, &Action::EndTurn).unwrap();
    assert_eq!(game.turn, target_turn);
}

#[test]
fn era_bounds_scale_40_and_60_by_the_speed_cost_multiplier() {
    // NEXT_ERA_TURN_COUNTDOWN (10) is not scaled by speed (read from the game
    // binary, binary_rules.md pass 1 section 4).
    // Fresh Online game begins on turn 1 with `world_era_since == 1` (not 0),
    // so an untriggered Ancient era arms the 10-turn countdown on turn 21 for
    // turn 31, stays Ancient on turn 30, and enters Classical on turn 31.
    let mut opts = GameOptions::new(2, 30, 18, 515, 300, 0);
    opts.speed = "online".to_string();
    let mut max_game = Game::new_with(opts);
    assert_eq!(max_game.turn, 1);
    assert_eq!(max_game.world_era_since, 1);
    advance_to_turn(&mut max_game, 20);
    assert_eq!(max_game.world_era_countdown_end, None, "turn 20 is before max - 10");
    advance_to_turn(&mut max_game, 21);
    assert_eq!(max_game.world_era_countdown_end, Some(31));
    advance_to_turn(&mut max_game, 30);
    assert_eq!(max_game.world_era, 0, "29 turns into Online era is too early");
    advance_to_turn(&mut max_game, 31);
    assert_eq!(max_game.world_era, 1, "30 turns into Online era hits maximum");
    assert_eq!(max_game.world_era_since, 31);

    // Online minimum = 20: with the field median ahead, eras started at turn 31
    // and 51 hold open on turns 50 and 70 and turn over on turns 51 and 71.
    for pid in 0..2 {
        max_game.players[pid]
            .techs
            .insert("telecommunications".into());
    }
    // The check runs on every played turn; land on min - 10 = 41.
    advance_to_turn(&mut max_game, 41);
    assert_eq!(max_game.world_era_countdown_end, Some(51));
    advance_to_turn(&mut max_game, 50);
    assert_eq!(max_game.world_era, 1, "19 turns into Online era is too early");
    advance_to_turn(&mut max_game, 51);
    assert_eq!(max_game.world_era, 2, "20 turns into Online era hits minimum");
    assert_eq!(max_game.world_era_since, 51);

    advance_to_turn(&mut max_game, 61);
    assert_eq!(max_game.world_era_countdown_end, Some(71));
    advance_to_turn(&mut max_game, 70);
    assert_eq!(max_game.world_era, 2);
    advance_to_turn(&mut max_game, 71);
    assert_eq!(max_game.world_era, 3);
    assert_eq!(max_game.world_era_since, 71);

    // Every speed scales 40 / 60 by its cost multiplier, as Online does.
    for (speed, min_turns, max_turns) in [
        // 40 / 60 x GameSpeeds.CostMultiplier (67, 100, 150, 300), truncated.
        // Quick 26-40 matches a 2018 livestream observation; Epic and
        // Marathon are inferred from the same rule.
        (GameSpeed::Quick, 26, 40),
        (GameSpeed::Standard, 40, 60),
        (GameSpeed::Epic, 60, 90),
        (GameSpeed::Marathon, 120, 180),
    ] {
        let mut g_min = Game::new_full(2, 30, 18, 515, 300, 0, false);
        g_min.game_speed = speed;
        g_min.world_era = 1;
        g_min.world_era_since = 10;
        for pid in 0..2 {
            g_min.players[pid].techs.insert("telecommunications".into());
        }
        let countdown = 10;
        advance_to_turn(&mut g_min, 10 + min_turns - countdown);
        assert_eq!(g_min.world_era_countdown_end, Some(10 + min_turns));
        advance_to_turn(&mut g_min, 10 + min_turns - 1);
        assert_eq!(g_min.world_era, 1, "{speed:?} min-1 should stay in era 1");
        advance_to_turn(&mut g_min, 10 + min_turns);
        assert_eq!(g_min.world_era, 2, "{speed:?} min should enter era 2");

        let mut g_max = Game::new_full(2, 30, 18, 515, 300, 0, false);
        g_max.game_speed = speed;
        g_max.world_era = 0;
        g_max.world_era_since = 0;
        advance_to_turn(&mut g_max, max_turns - countdown);
        assert_eq!(g_max.world_era_countdown_end, Some(max_turns));
        advance_to_turn(&mut g_max, max_turns - 1);
        assert_eq!(g_max.world_era, 0, "{speed:?} max-1 should stay in era 0");
        advance_to_turn(&mut g_max, max_turns);
        assert_eq!(g_max.world_era, 1, "{speed:?} max should enter era 1");
    }
}

#[test]
fn age_thresholds_scale_by_speed_slight_multiplier_and_lock_at_era_start() {
    // Pin the two live Gathering Storm fixtures (0 cities at Turn 1):
    // - data/fixtures/player_transfer/isolated_movement_20260910.jsonl (Online): 8 / 19
    // - data/fixtures/capital_frost/snow_start_20261104T054226Z.jsonl (Standard): 11 / 25
    let mut online_opts = GameOptions::new(2, 30, 18, 515, 300, 0);
    online_opts.speed = "online".to_string();
    let mut online = Game::new_with(online_opts);
    assert_eq!(online.players[0].normal_age_threshold, 8);
    assert_eq!(online.players[0].golden_age_threshold, 19);

    let mut std_opts = GameOptions::new(2, 30, 18, 515, 300, 0);
    std_opts.speed = "standard".to_string();
    let standard = Game::new_with(std_opts);
    assert_eq!(standard.players[0].normal_age_threshold, 11);
    assert_eq!(standard.players[0].golden_age_threshold, 25);

    // Pin all five speeds' slight-scaled Ancient bases (0 cities, floored before -3).
    assert_eq!(Game::normal_age_threshold_for_speed(GameSpeed::Online, 0, 0, 0, 0), 8);
    assert_eq!(Game::golden_age_threshold_for_speed(GameSpeed::Online, 0, 0, 0, 0), 19);
    assert_eq!(Game::normal_age_threshold_for_speed(GameSpeed::Quick, 0, 0, 0, 0), 9);
    assert_eq!(Game::golden_age_threshold_for_speed(GameSpeed::Quick, 0, 0, 0, 0), 22);
    assert_eq!(Game::normal_age_threshold_for_speed(GameSpeed::Standard, 0, 0, 0, 0), 11);
    assert_eq!(Game::golden_age_threshold_for_speed(GameSpeed::Standard, 0, 0, 0, 0), 25);
    assert_eq!(Game::normal_age_threshold_for_speed(GameSpeed::Epic, 0, 0, 0, 0), 12);
    assert_eq!(Game::golden_age_threshold_for_speed(GameSpeed::Epic, 0, 0, 0, 0), 27);
    assert_eq!(Game::normal_age_threshold_for_speed(GameSpeed::Marathon, 0, 0, 0, 0), 13);
    assert_eq!(Game::golden_age_threshold_for_speed(GameSpeed::Marathon, 0, 0, 0, 0), 30);

    // Founding the capital on Turn 1 must NOT change the locked Ancient thresholds,
    // and scoring 19 at Online yields a Classical Golden Age, locking the Classical
    // thresholds from the era-start city count (cities beyond the first, so 1
    // city adds nothing, + 1 past Golden Age: 11+0+5=16, 22+0+5=27).
    online.current = 0;
    let settler = online
        .player_unit_ids(0)
        .into_iter()
        .find(|uid| online.units[uid].kind == "settler")
        .unwrap();
    online.apply(0, &Action::FoundCity { unit: settler }).unwrap();
    assert_eq!(online.players[0].normal_age_threshold, 8);
    assert_eq!(online.players[0].golden_age_threshold, 19);

    online.players[0].era_score = 19;
    advance_to_turn(&mut online, 21);
    advance_to_turn(&mut online, 31);
    assert_eq!(online.world_era, 1);
    assert_eq!(online.players[0].age, "golden");
    assert_eq!(online.players[0].normal_age_threshold, 16);
    assert_eq!(online.players[0].golden_age_threshold, 27);
}

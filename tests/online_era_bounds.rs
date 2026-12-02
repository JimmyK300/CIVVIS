use civvis::game::{Action, Game};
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
fn online_speed_era_bounds_are_20_and_30_while_other_speeds_stay_unchanged() {
    // NEXT_ERA_COUNTDOWN_TURNS (10) remains on GameSpeed::scale_turns -> 8 on Online.
    assert_eq!(GameSpeed::Online.scale_turns(10), 8);

    // Online maximum = 30: starting at turn 1 with no techs unlocked arms the
    // 8-turn countdown on turn 23 for turn 31, stays Ancient on turn 30, and
    // enters Classical on turn 31 (1 + 30).
    let mut max_game = Game::new_full(2, 30, 18, 515, 300, 0, false);
    max_game.game_speed = GameSpeed::Online;
    max_game.world_era = 0;
    max_game.world_era_since = 1;
    advance_to_turn(&mut max_game, 23);
    assert_eq!(max_game.world_era_countdown_end, Some(31));
    advance_to_turn(&mut max_game, 30);
    assert_eq!(max_game.world_era, 0, "29 turns into Online era is too early");
    advance_to_turn(&mut max_game, 31);
    assert_eq!(max_game.world_era, 1, "30 turns into Online era hits maximum");
    assert_eq!(max_game.world_era_since, 31);

    // Online minimum = 20: with the field median ahead, an era started at turn
    // 31 arms the countdown for turn 51, stays Classical on turn 50, and enters
    // Medieval on turn 51 (31 + 20).
    let mut min_game = Game::new_full(2, 30, 18, 515, 300, 0, false);
    min_game.game_speed = GameSpeed::Online;
    min_game.world_era = 1;
    min_game.world_era_since = 31;
    for pid in 0..2 {
        min_game.players[pid]
            .techs
            .insert("telecommunications".into());
    }
    advance_to_turn(&mut min_game, 43);
    assert_eq!(min_game.world_era_countdown_end, Some(51));
    advance_to_turn(&mut min_game, 50);
    assert_eq!(min_game.world_era, 1, "19 turns into Online era is too early");
    advance_to_turn(&mut min_game, 51);
    assert_eq!(min_game.world_era, 2, "20 turns into Online era hits minimum");
    assert_eq!(min_game.world_era_since, 51);

    // All other speeds stay unchanged on GameSpeed::scale_turns(40) / (60).
    for (speed, min_turns, max_turns) in [
        (GameSpeed::Quick, 35, 50),
        (GameSpeed::Standard, 40, 60),
        (GameSpeed::Epic, 50, 80),
        (GameSpeed::Marathon, 80, 120),
    ] {
        let mut g_min = Game::new_full(2, 30, 18, 515, 300, 0, false);
        g_min.game_speed = speed;
        g_min.world_era = 1;
        g_min.world_era_since = 10;
        for pid in 0..2 {
            g_min.players[pid].techs.insert("telecommunications".into());
        }
        let countdown = speed.scale_turns(10);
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

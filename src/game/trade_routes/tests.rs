use super::*;

fn distant_route() -> (Game, u32, u32) {
    let mut game = Game::new_full(2, 64, 16, 3, 250, 0, false);
    let sites = game
        .map
        .tiles
        .iter()
        .filter(|(_, tile)| !game.rules.is_water(tile) && game.rules.is_passable(tile))
        .map(|(pos, _)| *pos)
        .collect::<Vec<_>>();
    let origin = sites[0];
    let destination = sites
        .into_iter()
        .find(|pos| game.wdist(origin, *pos) > 15)
        .unwrap();
    let origin = game.place_city(0, origin, None);
    let destination = game.place_city(1, destination, None);
    game.record_contact(0, 1);
    game.players[0].civics.insert(crate::name!("foreign_trade"));
    (game, origin, destination)
}

#[test]
fn a_current_native_offer_allows_a_distant_trader_to_start() {
    let (mut game, origin, destination) = distant_route();
    let trader = game.spawn_unit("trader", 0, game.cities[&origin].pos);
    assert!(game.do_trade_route(0, trader, destination).is_err());
    Arc::make_mut(&mut game.observed_route_options)
        .insert((origin, destination), crate::rules::Yields::default());
    game.do_trade_route(0, trader, destination).unwrap();
    assert_eq!(game.routes.len(), 1);
    assert_eq!(game.routes[0].dest, destination);
    assert!(!game.units.contains_key(&trader));
    assert!(!game.can_establish_trade_route(0, origin, destination));
}

#[test]
fn native_range_evidence_is_pair_specific_and_expires() {
    let (mut game, origin, destination) = distant_route();
    Arc::make_mut(&mut game.observed_route_options)
        .insert((destination, origin), crate::rules::Yields::default());
    assert!(!game.can_establish_trade_route(0, origin, destination));
    Arc::make_mut(&mut game.observed_route_options)
        .insert((origin, destination), crate::rules::Yields::default());
    assert!(game.can_establish_trade_route(0, origin, destination));
    Arc::make_mut(&mut game.observed_route_options).clear();
    assert!(!game.can_establish_trade_route(0, origin, destination));
}

#[test]
fn native_range_evidence_preserves_refusal_war_and_capacity_checks() {
    let (mut game, origin, destination) = distant_route();
    Arc::make_mut(&mut game.observed_route_options)
        .insert((origin, destination), crate::rules::Yields::default());
    let pair = (game.cities[&origin].pos, game.cities[&destination].pos);
    Arc::make_mut(&mut game.blocked_trade_routes).insert(pair);
    assert!(!game.can_establish_trade_route(0, origin, destination));
    Arc::make_mut(&mut game.blocked_trade_routes).clear();
    let trader = game.spawn_unit("trader", 0, pair.0);
    Arc::make_mut(&mut game.observed_trade_capacity).insert(0, 0);
    assert!(game.do_trade_route(0, trader, destination).is_err());
    Arc::make_mut(&mut game.observed_trade_capacity).insert(0, 1);
    assert!(game.can_establish_trade_route(0, origin, destination));
    game.do_declare_war(0, 1).unwrap();
    assert!(!game.can_establish_trade_route(0, origin, destination));
}

#[test]
fn multiple_origins_may_trade_into_the_same_capital_while_duplicate_pair_is_rejected() {
    let mut game = Game::new_full(2, 44, 26, 11, 250, 0, false);
    assert!(game.allow_multi_origin_trade_routes);
    // Find four passable land tiles within trade range (<= 15) of the capital.
    let land: Vec<Pos> = game
        .map
        .tiles
        .iter()
        .filter(|(_, tile)| !game.rules.is_water(tile) && game.rules.is_passable(tile))
        .map(|(pos, _)| *pos)
        .collect();
    let cap_pos = land[0];
    let mut nearby = Vec::new();
    for pos in land.into_iter().skip(1) {
        if game.wdist(cap_pos, pos) >= 4
            && game.wdist(cap_pos, pos) <= 12
            && nearby.iter().all(|&p| game.wdist(p, pos) >= 4)
        {
            nearby.push(pos);
            if nearby.len() == 3 {
                break;
            }
        }
    }
    assert_eq!(nearby.len(), 3, "need 3 nearby land sites for test cities");

    let capital = game.place_city(0, cap_pos, None);
    let city_a = game.place_city(0, nearby[0], None);
    let city_b = game.place_city(0, nearby[1], None);
    let rival_city = game.place_city(1, nearby[2], None);
    game.record_contact(0, 1);

    // Grant enough trade capacity for player 0 (3 routes) and player 1 (1 route).
    game.players[0].civics.insert(crate::name!("foreign_trade"));
    game.players[1].civics.insert(crate::name!("foreign_trade"));
    Arc::make_mut(&mut game.observed_trade_capacity).insert(0, 4);
    Arc::make_mut(&mut game.observed_trade_capacity).insert(1, 2);

    // 1. A -> Capital succeeds.
    let t1 = game.spawn_unit("trader", 0, game.cities[&city_a].pos);
    game.do_trade_route(0, t1, capital)
        .expect("first route A -> Capital must succeed");

    // 2. B -> Capital succeeds (distinct origin into the same capital).
    let t2 = game.spawn_unit("trader", 0, game.cities[&city_b].pos);
    game.do_trade_route(0, t2, capital)
        .expect("second route B -> Capital from distinct origin must succeed");

    // 3. Second A -> Capital from the same origin is rejected.
    let t3 = game.spawn_unit("trader", 0, game.cities[&city_a].pos);
    let err = game
        .do_trade_route(0, t3, capital)
        .expect_err("duplicate (owner, origin, dest) A -> Capital must be rejected");
    assert_eq!(err, "route already active");

    // 4. Another player's route into the same capital succeeds.
    let t_rival = game.spawn_unit("trader", 1, game.cities[&rival_city].pos);
    game.do_trade_route(1, t_rival, capital)
        .expect("another player's route into the same capital must succeed");
    assert_eq!(game.routes.len(), 3);
}

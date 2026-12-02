//! Civ 6 offset neighbours and the CIVVIS axial frame agree (the decoded
//! save's river and cliff masks depend on it).

use civvis::owner_replay::civ6_neighbour;

#[test]
fn civ6_neighbours_follow_odd_rows_shifted_east() {
    // Even row: NE is straight up, NW one column west.
    assert_eq!(civ6_neighbour(10, 10, 0, 96, 60), Some((10, 11)));
    assert_eq!(civ6_neighbour(10, 10, 5, 96, 60), Some((9, 11)));
    // Odd row: NE one column east, NW straight up.
    assert_eq!(civ6_neighbour(10, 11, 0, 96, 60), Some((11, 12)));
    assert_eq!(civ6_neighbour(10, 11, 5, 96, 60), Some((10, 12)));
    // East-west wrap and the poles.
    assert_eq!(civ6_neighbour(95, 4, 1, 96, 60), Some((0, 4)));
    assert_eq!(civ6_neighbour(3, 59, 0, 96, 60), None);
}

#[test]
fn civ6_and_civvis_directions_agree() {
    // Civ 6 direction d is CIVVIS DIRS[(d + 5) % 6] for every plot parity.
    for (x, y) in [(10, 10), (10, 11)] {
        for d in 0..6 {
            let (nx, ny) = civ6_neighbour(x, y, d, 96, 60).unwrap();
            let a = civvis::hex::offset_to_axial(x, y);
            let b = civvis::hex::offset_to_axial(nx, ny);
            let k = (d + 5) % 6;
            assert_eq!((a.0 + civvis::hex::DIRS[k].0, a.1 + civvis::hex::DIRS[k].1), b);
        }
    }
}

/// A decoded city's worked plots become the city's citizen assignment when
/// their count is its population, and are left to the governor otherwise.
#[test]
fn decoded_worked_plots_drive_the_citizens_when_they_fit() {
    use civvis::game::{Game, GameOptions};
    use civvis::owner_replay::{force_worked_plots, DecodedCity};
    let mut options = GameOptions::new(2, 30, 18, 5_151, 300, 0);
    options.barbarians = false;
    let mut g = Game::new_with(options);
    let pos = *g
        .map
        .tiles
        .keys()
        .find(|p| g.map.tiles[*p].terrain.as_str() == "plains" && !g.units.values().any(|u| u.pos == **p))
        .unwrap();
    let cid = g.place_city(0, pos, None);
    let other = *g.cities[&cid].owned_tiles.iter().find(|p| **p != pos).unwrap();
    let (x, y) = civvis::hex::axial_to_offset(pos.0, pos.1);
    let (ox, oy) = civvis::hex::axial_to_offset(other.0, other.1);
    let decoded: DecodedCity = serde_json::from_value(serde_json::json!({
        "id": 65536, "x": x, "y": y, "population": 1, "owner": 0,
        "worked": [[x, y], [ox, oy]], "locked": [], "border_culture": 2.5
    }))
    .unwrap();
    assert_eq!(decoded.citizen_plots(), vec![other]);
    assert!(force_worked_plots(&mut g, cid, &decoded));
    assert_eq!(g.city_citizen_plan(cid).worked_tiles, vec![other]);
    // Population 2 with one decoded plot: the governor keeps the city.
    g.cities.get_mut(&cid).unwrap().pop = 2;
    assert!(!force_worked_plots(&mut g, cid, &decoded));
    assert!(!g.observed_city_worked_tiles.contains_key(&cid));
}

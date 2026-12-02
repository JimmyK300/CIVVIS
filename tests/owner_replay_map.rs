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

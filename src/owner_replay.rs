//! A real Civilization VI game's board, laid onto a CIVVIS `Game` from a
//! decoded save (`tools/civ6_save_map.py --out`), for open-loop replays.
//!
//! The mirror (`crate::mirror`) rebuilds a board from what ONE seat has seen,
//! and on purpose hides the rest (unknown terrain, resources the seat cannot
//! see, no cliffs: the host exports none). A save holds the whole map, so this
//! loader writes every plot as it is: terrain, hills, feature, resource
//! (whatever the player's techs), goody huts, continents, rivers and cliffs.
//!
//! Coordinates: the save is in Civ 6 offset coordinates (y grows north, odd
//! rows shifted half a hex east); CIVVIS stores axial ones, converted with
//! [`crate::hex::offset_to_axial`] exactly as the mirror does. Edge masks are
//! in Civ 6's `DirectionTypes` order (0 NE, 1 E, 2 SE, 3 SW, 4 W, 5 NW); in
//! CIVVIS's frame [`crate::hex::DIRS`] reads E, SE, SW, W, NW, NE, so Civ 6
//! direction `d` is CIVVIS index `(d + 5) % 6`.

use crate::game::{Game, GameOptions};
use crate::mirror::{Resolved, Vocabulary};
use crate::name::Name;
use crate::Pos;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Deserialize)]
pub struct DecodedPlot {
    pub x: i32,
    pub y: i32,
    pub terrain: Option<String>,
    #[serde(default)]
    pub feature: Option<String>,
    #[serde(default)]
    pub continent: Option<String>,
    #[serde(default)]
    pub resource: Option<String>,
    #[serde(default)]
    pub improvement: Option<String>,
    #[serde(default)]
    pub river_mask: u8,
    #[serde(default)]
    pub cliff_mask: u8,
    #[serde(default)]
    pub lake: bool,
    #[serde(default)]
    pub route: Option<u8>,
    /// Owner player and owning city id (the save's own ids), on owned plots.
    #[serde(default)]
    pub owner: Option<usize>,
    #[serde(default)]
    pub city: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecodedCity {
    pub id: u64,
    pub x: i32,
    pub y: i32,
    pub population: i32,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub owner: Option<usize>,
    /// Plots the city works, the centre included (`city_worked_plots`).
    #[serde(default)]
    pub worked: Vec<(i32, i32)>,
    /// Plots worked through a locked citizen (also worked).
    #[serde(default)]
    pub locked: Vec<(i32, i32)>,
    /// The city's border-culture bank as the save holds it.
    #[serde(default)]
    pub border_culture: Option<f64>,
}

impl DecodedCity {
    /// Every plot a citizen works (worked and locked), the centre excluded,
    /// in CIVVIS axial coordinates.
    pub fn citizen_plots(&self) -> Vec<Pos> {
        let mut out: Vec<Pos> = Vec::new();
        for &(x, y) in self.worked.iter().chain(self.locked.iter()) {
            if (x, y) == (self.x, self.y) {
                continue;
            }
            let pos = crate::hex::offset_to_axial(x, y);
            if !out.contains(&pos) {
                out.push(pos);
            }
        }
        out
    }
}

/// Make city `cid` work exactly the decoded citizen plots (the engine's
/// observed-assignment path, as the live mirror uses), when the decoded
/// count fits the city's population; otherwise leave the citizen governor
/// in charge. Returns whether the decoded plots were applied.
pub fn force_worked_plots(game: &mut Game, cid: u32, city: &DecodedCity) -> bool {
    let plots = city.citizen_plots();
    let pop = game.cities.get(&cid).map_or(-1, |c| c.pop);
    let owned_ok = plots.iter().all(|p| {
        game.map.tiles.get(p).and_then(|t| t.owner_city) == Some(cid)
    });
    let observed = std::sync::Arc::make_mut(&mut game.observed_city_worked_tiles);
    if plots.len() as i32 == pop && owned_ok {
        observed.insert(cid, plots);
        true
    } else {
        observed.remove(&cid);
        false
    }
}

/// When the decoded plots cannot be applied whole (the replay city's
/// population differs from the save's, or a plot is not the city's in the
/// replay), lock the decoded plots the city can work, the save's locked
/// plots first, up to its population; the citizen governor places the rest.
/// With `full` true (the whole assignment applied) the locks are cleared.
/// Returns how many plots were locked.
pub fn lock_decoded_plots(game: &mut Game, cid: u32, city: &DecodedCity, full: bool) -> usize {
    let Some(c) = game.cities.get(&cid) else { return 0 };
    let owner = c.owner;
    let pop = c.pop.max(0) as usize;
    if full {
        game.players[owner].citizen_locks.remove(&cid);
        return 0;
    }
    let mut order: Vec<Pos> = Vec::new();
    for &(x, y) in city.locked.iter().chain(city.worked.iter()) {
        if (x, y) == (city.x, city.y) {
            continue;
        }
        let pos = crate::hex::offset_to_axial(x, y);
        let workable = game.map.tiles.get(&pos).is_some_and(|t| {
            t.owner_city == Some(cid) && t.district.is_none() && t.wonder.is_none()
        });
        if workable && !order.contains(&pos) {
            order.push(pos);
        }
    }
    order.truncate(pop);
    let n = order.len();
    if n == 0 {
        game.players[owner].citizen_locks.remove(&cid);
    } else {
        game.players[owner].citizen_locks.insert(cid, order.into_iter().collect());
    }
    n
}

/// When city `cid` owns as many plots as the save says its decoded city
/// owns but not the same ones (the border grew onto a different plot), give
/// it the save's plots: the choice of plot is aligned, the count (the border
/// rule under test) is not touched. Plots another city owns are left alone.
/// Returns whether anything moved.
pub fn align_owned_plots(game: &mut Game, cid: u32, map: &DecodedMap, city: &DecodedCity) -> bool {
    let owner = city.owner.unwrap_or(0);
    let saved: Vec<Pos> = map
        .plots
        .iter()
        .filter(|p| p.owner == Some(owner) && p.city == Some(city.id))
        .map(|p| crate::hex::offset_to_axial(p.x, p.y))
        .collect();
    let Some(current) = game.cities.get(&cid).map(|c| c.owned_tiles.clone()) else {
        return false;
    };
    if saved.len() != current.len() || saved.iter().all(|p| current.contains(p)) {
        return false;
    }
    if saved
        .iter()
        .any(|p| game.map.tiles.get(p).is_none_or(|t| t.owner_city.is_some_and(|o| o != cid)))
    {
        return false;
    }
    for p in &current {
        if !saved.contains(p) {
            if let Some(t) = game.map.tiles.get_mut(p) {
                t.owner_city = None;
            }
        }
    }
    for p in &saved {
        if let Some(t) = game.map.tiles.get_mut(p) {
            t.owner_city = Some(cid);
        }
    }
    game.cities.get_mut(&cid).unwrap().owned_tiles = saved;
    true
}

/// Give city `cid` exactly the plots the save shows its decoded city owning
/// (owner replays, `--save-plots`): a plot the save gives it that is free in
/// the replay, or held by another city of the same owner, is taken; a plot it
/// holds that the save gives to nobody or to another city of the same owner is
/// released. Plots a different owner holds in the replay are left alone. The
/// city's border bank and its count of culture-taken plots are not touched:
/// when the border grows stays the engine's, which plot it takes comes from the
/// save. Returns (taken, released).
pub fn take_saved_plots(game: &mut Game, cid: u32, map: &DecodedMap, city: &DecodedCity) -> (usize, usize) {
    let owner = city.owner.unwrap_or(0);
    let saved: Vec<Pos> = map
        .plots
        .iter()
        .filter(|p| p.owner == Some(owner) && p.city == Some(city.id))
        .map(|p| crate::hex::offset_to_axial(p.x, p.y))
        .collect();
    let save_owner: BTreeMap<Pos, Option<usize>> = map
        .plots
        .iter()
        .map(|p| (crate::hex::offset_to_axial(p.x, p.y), p.owner))
        .collect();
    let Some(current) = game.cities.get(&cid).map(|c| c.owned_tiles.clone()) else {
        return (0, 0);
    };
    let centre = game.cities[&cid].pos;
    let mut taken = 0;
    for p in &saved {
        if current.contains(p) {
            continue;
        }
        let holder = game.map.tiles.get(p).and_then(|t| t.owner_city);
        let free = match holder {
            None => true,
            Some(other) => game.cities.get(&other).is_some_and(|c| c.owner == owner && c.pos != *p),
        };
        if !free || game.map.tiles.get(p).is_none() {
            continue;
        }
        if let Some(other) = holder {
            if let Some(c) = game.cities.get_mut(&other) {
                c.owned_tiles.retain(|q| q != p);
            }
        }
        game.map.tiles.get_mut(p).unwrap().owner_city = Some(cid);
        game.cities.get_mut(&cid).unwrap().owned_tiles.push(*p);
        taken += 1;
    }
    let mut released = 0;
    for p in &current {
        if saved.contains(p) || *p == centre {
            continue;
        }
        // Released only where the save shows the plot unowned or ours.
        let so = save_owner.get(p).copied().flatten();
        if so.is_some_and(|o| o != owner) {
            continue;
        }
        if game.map.tiles.get(p).is_some_and(|t| t.district.is_some() || t.wonder.is_some() || t.district_foundation.is_some()) {
            continue;
        }
        game.map.tiles.get_mut(p).unwrap().owner_city = None;
        game.cities.get_mut(&cid).unwrap().owned_tiles.retain(|q| q != p);
        released += 1;
    }
    (taken, released)
}

/// Leave city `cid` with nothing in production this turn (owner replays: a
/// turn with no City_BuildQueue row between two rows of the city). The item
/// under way keeps its progress in the city's bank; the turn's production goes
/// to the unassigned pool, which the next item receives (owner game 6, Rome
/// T27: no row, then the Government Plaza at 26 = 2 x 13 on T28). Returns
/// whether anything was in production.
pub fn clear_production(game: &mut Game, cid: u32) -> bool {
    let Some(city) = game.cities.get_mut(&cid) else { return false };
    let Some(item) = city.queue.first().cloned() else { return false };
    let key = Game::item_progress_key(&item);
    let progress = std::mem::take(&mut city.production);
    city.production_progress.insert(key, progress);
    city.queue.clear();
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecodedMap {
    pub width: i32,
    pub height: i32,
    pub plots: Vec<DecodedPlot>,
    #[serde(default)]
    pub cities: Vec<DecodedCity>,
}

/// Names the vocabulary could not place, by Civ 6 name and count. A silent
/// `None` would look like a rules divergence later, so the caller reports it.
#[derive(Debug, Default, Clone)]
pub struct LoadReport {
    pub misses: BTreeMap<String, usize>,
    pub rivers_written: usize,
    pub cliffs_written: usize,
    pub cliffs_refused: usize,
}

/// Civ 6 neighbour of an offset plot across edge `d` (Civ 6 order), wrapping
/// east-west like the game's cylinder maps.
pub fn civ6_neighbour(x: i32, y: i32, d: usize, width: i32, height: i32) -> Option<(i32, i32)> {
    let (dx, dy) = match d {
        1 => (1, 0),
        4 => (-1, 0),
        _ => {
            let dy = if d == 0 || d == 5 { 1 } else { -1 };
            let west = d == 5 || d == 3;
            let dx = if y & 1 == 1 {
                if west {
                    0
                } else {
                    1
                }
            } else if west {
                -1
            } else {
                0
            };
            (dx, dy)
        }
    };
    let ny = y + dy;
    if !(0..height).contains(&ny) {
        return None;
    }
    Some(((x + dx).rem_euclid(width), ny))
}

/// A blank game sized for the save: `players` majors, no city-states, no
/// barbarians, every unit removed. The caller places what it needs.
pub fn blank_game(options: GameOptions) -> Game {
    let mut game = Game::new_with(options);
    let ids: Vec<u32> = game.units.keys().copied().collect();
    for id in ids {
        game.remove_unit(id);
    }
    game
}

/// Write every decoded plot onto `game.map`.
pub fn apply_decoded_map(game: &mut Game, map: &DecodedMap) -> LoadReport {
    let vocab = Vocabulary::embedded();
    let mut report = LoadReport::default();
    let improvements: std::collections::BTreeSet<String> = game
        .rules
        .improvements
        .keys()
        .map(|n| n.as_str().to_string())
        .collect();
    let mut continents: Vec<&str> = map
        .plots
        .iter()
        .filter_map(|p| p.continent.as_deref())
        .collect();
    continents.sort_unstable();
    continents.dedup();
    let miss = |report: &mut LoadReport, name: &str| {
        *report.misses.entry(name.to_string()).or_default() += 1;
    };
    game.map.clear_rivers();
    for plot in &map.plots {
        let pos = crate::hex::offset_to_axial(plot.x, plot.y);
        let Some(tile) = game.map.tiles.get_mut(&pos) else {
            miss(&mut report, "<plot outside the CIVVIS map>");
            continue;
        };
        let (terrain, hills) = match plot.terrain.as_deref().map(|t| vocab.terrain(t)) {
            Some(Resolved::Known(value)) => value,
            other => {
                miss(&mut report, plot.terrain.as_deref().unwrap_or("<no terrain>"));
                let _ = other;
                (Name::new("unknown"), false)
            }
        };
        tile.terrain = if plot.lake && matches!(terrain.as_str(), "coast" | "ocean") {
            crate::name!("lake")
        } else {
            terrain
        };
        tile.hills = hills;
        tile.feature = match plot.feature.as_deref() {
            None => None,
            Some(name) => match vocab.feature(name) {
                Resolved::Known(value) => Some(value),
                _ => {
                    miss(&mut report, name);
                    None
                }
            },
        };
        tile.resource = match plot.resource.as_deref() {
            None => None,
            Some(name) => match vocab.resource(name) {
                Resolved::Known(value) => Some(value),
                _ => {
                    miss(&mut report, name);
                    None
                }
            },
        };
        tile.improvement = plot.improvement.as_deref().and_then(|name| {
            let short = name.strip_prefix("IMPROVEMENT_").unwrap_or(name).to_ascii_lowercase();
            if improvements.contains(&short) {
                Some(Name::new(&short))
            } else {
                *report.misses.entry(name.to_string()).or_default() += 1;
                None
            }
        });
        tile.improvement_owner = None;
        tile.pillaged = false;
        tile.district = None;
        tile.district_foundation = None;
        tile.wonder = None;
        tile.owner_city = None;
        tile.road = u8::from(plot.route.is_some());
        tile.continent = plot
            .continent
            .as_deref()
            .and_then(|c| continents.iter().position(|n| *n == c));
        tile.cliff_edges = [false; 6];
        tile.coastal_lowland = 0;
        tile.flooded = false;
        tile.submerged = false;
        tile.drought = false;
        tile.storm = None;
        tile.fallout_until = 0;
        tile.disaster_faith = 0.0;
        tile.disaster_food = 0.0;
        tile.disaster_production = 0.0;
    }
    // Edges after every terrain is down (cliffs need the water side).
    for plot in &map.plots {
        let pos = crate::hex::offset_to_axial(plot.x, plot.y);
        for d in 0..6 {
            let Some((nx, ny)) = civ6_neighbour(plot.x, plot.y, d, map.width, map.height) else {
                continue;
            };
            let other = crate::hex::offset_to_axial(nx, ny);
            if plot.river_mask >> d & 1 == 1 && game.map.set_river_edge(pos, other, true) {
                report.rivers_written += 1;
            }
            if plot.cliff_mask >> d & 1 == 1 {
                if game.map.set_cliff_edge(pos, other, true) {
                    report.cliffs_written += 1;
                } else {
                    report.cliffs_refused += 1;
                }
            }
        }
    }
    let camps: Vec<Pos> = game
        .map
        .tiles
        .iter()
        .filter(|(_, t)| t.improvement.as_deref() == Some("barbarian_camp"))
        .map(|(p, _)| *p)
        .collect();
    game.barb_camps.clear();
    for camp in camps {
        game.barb_camps.insert(camp, game.turn);
    }
    report
}

/// Put `owner`'s cities from the save on the board as they stand: the plot,
/// the population and exactly the plots the save says each city owns.
/// Returns (save city id, CIVVIS city id) pairs.
pub fn place_decoded_cities(game: &mut Game, map: &DecodedMap, owner: usize) -> Vec<(u64, u32)> {
    let mut out = vec![];
    for c in map.cities.iter().filter(|c| c.owner == Some(owner)) {
        let pos = crate::hex::offset_to_axial(c.x, c.y);
        let cid = game.place_city(owner, pos, c.name.clone());
        out.push((c.id, cid));
    }
    for &(save_id, cid) in &out {
        let previous = std::mem::take(&mut game.cities.get_mut(&cid).unwrap().owned_tiles);
        for p in previous {
            if let Some(t) = game.map.tiles.get_mut(&p) {
                if t.owner_city == Some(cid) {
                    t.owner_city = None;
                }
            }
        }
        let mut owned = vec![];
        for plot in map.plots.iter().filter(|p| p.owner == Some(owner) && p.city == Some(save_id)) {
            let pos = crate::hex::offset_to_axial(plot.x, plot.y);
            if let Some(t) = game.map.tiles.get_mut(&pos) {
                t.owner_city = Some(cid);
                owned.push(pos);
            }
        }
        let pop = map.cities.iter().find(|c| c.id == save_id && c.owner == Some(owner)).map(|c| c.population);
        let decoded = map.cities.iter().find(|c| c.id == save_id && c.owner == Some(owner)).cloned();
        let city = game.cities.get_mut(&cid).unwrap();
        city.owned_tiles = owned;
        if let Some(pop) = pop {
            city.pop = pop;
        }
        if let Some(decoded) = decoded {
            if let Some(bank) = decoded.border_culture {
                game.cities.get_mut(&cid).unwrap().border_culture = bank;
            }
            if !decoded.worked.is_empty() {
                force_worked_plots(game, cid, &decoded);
            }
        }
    }
    out
}

/// Place a unit of `kind` for `owner` at a Civ 6 offset plot.
pub fn place_unit(game: &mut Game, kind: &str, owner: usize, x: i32, y: i32) -> u32 {
    game.spawn_unit(kind, owner, crate::hex::offset_to_axial(x, y))
}

/// Move a unit to a Civ 6 offset plot without spending movement (an
/// open-loop replay follows the logged positions; paths are not the target).
pub fn teleport_unit(game: &mut Game, unit: u32, x: i32, y: i32) -> bool {
    let pos = crate::hex::offset_to_axial(x, y);
    if !game.units.contains_key(&unit) {
        return false;
    }
    // Through the engine, so the occupancy index follows the unit.
    game.relocate(unit, pos);
    true
}

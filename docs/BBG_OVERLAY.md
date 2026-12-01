# Better Balanced Game (BBG) Mod Overlay (`mods/bbg`)

`mods/bbg/` is a JSON ruleset overlay for CIVVIS implementing high-impact competitive balance changes from Civilization VI's **Better Balanced Game (BBG 5.x/6.x)** mod within CIVVIS's 30-file deep-merge mod schema ([`src/mods.rs`](../src/mods.rs)).

Only changes that map cleanly onto existing CIVVIS JSON schemas and active Rust engine handlers are encoded here; mechanics that require engine-side Rust support are catalogued separately below.

---

## 1. How to Activate

### CLI (`--mods`)

Pass `mods/bbg` to `--mods` (comma-separated when stacking multiple overlays; later mods override earlier ones):

```bash
civvis --mods mods/bbg
```

For example, combining BBG with the shipped Modified Future Era overlay:

```bash
civvis --mods mods/bbg,mods/modified-future-era
```

### Rust API (`mods::activate` / `mods::load`)

`src/main.rs` parses `--mods` via `civvis::mods::parse_arg` and calls `civvis::mods::activate(&paths)` before creating any `Game` instance:

```rust
let paths = civvis::mods::parse_arg("mods/bbg");
let loaded = civvis::mods::activate(&paths)?;
```

At activation time, `mods::apply` merges each JSON file over `Rules::shipped_values()` (`null` deletes a key, objects deep-merge field-by-field, scalars/arrays replace), builds `Rules::from_values`, and enforces `crate::validate::validate`.

---

## 2. Included BBG Changes (by File & Key)

### Manifest — [`mods/bbg/mod.json`](../mods/bbg/mod.json)
- `name`: `"Better Balanced Game (BBG)"`
- `description`: Competitive Civ 6 BBG 5.x/6.x overlay summary.

### Governors — [`mods/bbg/governors.json`](../mods/bbg/governors.json)
All existing promotion IDs (`connoisseur`, `researcher`, `grants`, etc.) are preserved so `src/ai/advanced/policies.rs` (`governor_promotion_priority`) and `src/mirror.rs` remain compatible.

- **Pingala** (`pingala`):
  - `establish_turns`: `5` → `4`
  - `effects.culture_pct`: removed (`null`; Culture shifted to Moksha; retains `science_pct: 15`)
  - `promotions.connoisseur.effects`: removes `culture_per_pop` and `theater_square_building_production_pct` (`null`); adds BBG *Eureka* campus building yields via CIVVIS's `building_yield:` selector (`building_yield:library:science: 3`, `building_yield:university:science: 5`, `building_yield:research_lab:science: 7`)
  - `promotions.curator.effects.great_work_tourism_pct`: removed (`null`; moved to Moksha)
- **Magnus** (`magnus`):
  - `establish_turns`: `5` → `4`
  - `effects.harvest_pct`: `50` → `40` (BBG *Groundbreaker*)
  - `promotions.surplus_logistics.effects.incoming_trade_food`: `2` → `1`
  - `promotions.provision.effects.industrial_zone_building_production_pct`: `20` → `25`
  - `promotions.industrialist.effects`: `power_per_resource_bonus` `1` → `2`, `power_plant_production` `2` → `4`
  - `promotions.black_marketeer.effects`: adds `building_yield:workshop:production: 2`, `building_yield:factory:production: 4`, `building_yield:coal_power_plant:production: 7`, `building_yield:oil_power_plant:production: 7`, `building_yield:nuclear_power_plant:production: 7`
- **Liang** (`liang`):
  - `establish_turns`: `5` → `4`
  - `promotions.zoning_commissioner.effects.district_production_pct`: `20` → `25`
  - `promotions.water_works.effects`: `neighborhood_aqueduct_housing` `2` → `3`, `canal_dam_amenity` `1` → `2`
- **Moksha** (`moksha`):
  - `establish_turns`: `5` → `4`
  - `effects.culture_pct`: `15` added (BBG *Bishop* Culture boost)
  - `promotions.grand_inquisitor.effects.culture_per_pop`: `1` added (BBG *Connoisseur* Culture per citizen)
  - `promotions.patron_saint.effects.great_work_tourism_pct`: `100` added (BBG *Curator* Great Work Tourism)
  - `promotions.divine_architect.effects.holy_site_building_production_pct`: `20` → `25`
- **Victor** (`victor`):
  - `establish_turns`: remains `3`
  - `promotions.arms_race_proponent.effects.nuclear_armament_production_pct`: `30` → `50`
- **Reyna** (`reyna`):
  - `establish_turns`: `5` → `4`
  - `effects.incoming_foreign_trade_gold`: `3` → `4` (BBG *Land Acquisition*)
- **Amani** (`amani`):
  - `promotions.affluence.effects.strategic_resource_accumulation`: `2` added alongside `luxury_resources: 1`

### Pantheons & Beliefs — [`mods/bbg/beliefs.json`](../mods/bbg/beliefs.json)
- **Pantheons** (`pantheon`):
  - `fertility_rites`: removes `free_builder` (`null`); `effects.growth_pct` `10` → `15`
  - `god_of_the_forge`: `effects.early_military_production_pct` `25` → `30`
  - `religious_settlements`: removes `free_settler` (`null`); `effects.border_growth_pct` `15` → `50`
  - `city_patron_goddess`: `effects.first_district_production_pct` `25` → `50`
  - `monument_to_the_gods`: `effects.ancient_classical_wonder_production_pct` `15` → `20`
  - (`dance_of_the_aurora`, `desert_folklore`, and `earth_goddess` remain at `1` in JSON; see Section 4 for terrain-hill and Appeal-threshold engine caveats.)
- **Founder Beliefs** (`founder`):
  - `tithe`: `effects.gold_per_city` `3` → `2`
  - `world_church`: `effects.culture_per_followers` `0.25` → `0.3333334` (+1 Culture per 3 followers via `floor` in `src/game/religion.rs`)
  - `cross_cultural_dialogue`: `effects.science_per_foreign_followers` `0.25` → `0.3333334` (+1 Science per 3 foreign followers)
  - `pilgrimage`: `effects.faith_per_city` `2` → `3`
- **Follower Beliefs** (`follower`):
  - `work_ethic`: removes `holy_site_production_from_adjacency` (`null`); adds `building_yield:shrine:production: 2` and `building_yield:temple:production: 4` (evaluated via `Game::building_modifier_yields`, which also covers unique replacements such as `stave_church` and `prasat`)
  - `feed_the_world`: `shrine_food` `3` → `2`, `temple_food` `3` → `4`, `shrine_housing` `2` → `1`, `temple_housing` `2` → `1`
  - `choral_music`: removes `holy_building_culture` (`null`); adds `building_yield:shrine:culture: 2` and `building_yield:temple:culture: 4`
- **Enhancer Beliefs** (`enhancer`):
  - `just_war` (Crusade): `effects.foreign_city_combat_strength` `10` → `5`
  - `defender_of_the_faith`: `effects.friendly_city_combat_strength` `5` → `3`

### Policy Cards — [`mods/bbg/policies.json`](../mods/bbg/policies.json)
- `god_king`: `effects.capital_faith` `1` → `2` (keeps `capital_gold: 1`)
- `bastions`: removes `effects.city_ranged` (`null`); keeps `city_defense: 6`
- `limes`: `civic` `"defensive_tactics"` → `"games_recreation"`, `effects.wall_production_pct` `100` → `50`
- `natural_philosophy`: `effects.campus_adjacency_pct` `100` → `50`
- `simultaneum`: `effects.holy_site_building_faith_pct` `100` → `200` (+100% / +100% split by `src/game/city/yield_sources.rs`)
- `free_market`: `effects.commercial_building_gold_pct` `100` → `200` (+100% / +100% split)
- `grand_opera`: `effects.theater_building_culture_pct` `100` → `200` (+100% / +100% split)

### Units — [`mods/bbg/units.json`](../mods/bbg/units.json)
All costs are Standard-speed base values (scaled by `speeds.json` `cost_pct`, e.g., `50%` on Online); strategic `resource_cost: 14` scales to `7` on Online speed (`50%` factor).
- `swordsman`: `strength` `35` → `36`, `resource_cost` `20` → `14`
- `horseman`: `strength` `36` → `35`, `maintenance` `2` → `1`, `resource_cost` `20` → `14`
- `catapult`: `strength` `25` → `23`, `bombard_strength` `35` → `45`
- `knight`: `cost` `220` → `200`, `strength` `50` → `48`, `resource_cost` `20` → `14`
- `man_at_arms`: `cost` `160` → `200`, `tech` `"apprenticeship"` → `"military_tactics"`, `resource_cost` `20` → `14`
- `trebuchet`: `cost` `200` → `160`
- `musketman`: `cost` `240` → `220`, `resource_cost` `20` → `14`
- `galley`: `strength` `30` → `25`
- `quadrireme`: `strength` `20` → `25`, `ranged_strength` `25` → `30`
- `privateer`: `cost` `280` → `240`
- `saka_horse_archer`: `ranged_strength` `25` → `30`

### Districts — [`mods/bbg/districts.json`](../mods/bbg/districts.json)
- `canal`: `tech` `"steam_power"` → `"buttress"`
- `lavra`: `great_person_points.prophet` `2` → `1`

### Buildings — [`mods/bbg/buildings.json`](../mods/bbg/buildings.json)
- `coal_power_plant`: `cost` `300` → `330`
- `arena`: `effects.tourism_after_conservation` `1` → `3`
- `ferris_wheel`: `effects.tourism` `2` → `6`
- `shopping_mall`: `effects.tourism` `4` → `20`

### Wonders — [`mods/bbg/wonders.json`](../mods/bbg/wonders.json)
- `etemenanki`: `effects.empire_marsh_science` `2` → `1`
- `temple_artemis`: `cost` `180` → `220`, `yields.food` `4` → `3`, `housing` `3` → `2`
- `colosseum`: `yields.culture` `2` → `1`
- `kilwa_kisiwani`: `cost` `710` → `800`

### Speeds & Eras (`data/speeds.json`, `data/eras.json`)
`data/speeds.json` already ships `"online": {"name": "Online", "order": 0, "cost_pct": 50, "turns": 250}`, and `data/eras.json` already matches base era progression tables, so no override files were added for `speeds.json` or `eras.json`.

---

## 3. Validation

Because `cargo build` / `cargo test` were intentionally not run during an active GPU training job, the overlay was validated in Python against `src/mods.rs` merge semantics and `src/validate.rs` cross-reference checks:
- Verified `mod.json` schema and confirmed all 7 overlay filenames belong to `Rules::DATA_FILES`.
- Verified every modified top-level ID (`governors`, `beliefs`, `policies`, `units`, `districts`, `buildings`, `wonders`) and governor promotion ID exists in `data/*.json`.
- Applied deep-merge (`null` deletes, dicts recurse, scalars/lists replace) over `data/*.json` and verified all `tech`, `civic`, `requires_resource`, `upgrade_to`, `great_person_points`, `slot`, governor `requires`, non-empty policy `effects`, non-zero costs, and `building_yield:<building>:<yield>` selectors.
- Run `civvis --mods mods/bbg` (or `cargo test -p civvis`) once the machine is idle for full Rust `Rules::load` + `validate::validate` confirmation.

---

## 4. BBG / BBM Mechanics Not Expressible in JSON (Rust-Side Gaps)

The following Better Balanced Game (BBG) and Better Balanced Maps (BBM) rules cannot currently be expressed through JSON overlays alone and would require Rust changes in `src/`:

1. **Custom Civilization & Leader Abilities (`src/validate.rs`, `src/game/`)**:
   - `CIV_EFFECTS` in `src/validate.rs` enforces a fixed whitelist of 37 civ effect keys, and many signature abilities (e.g., Egypt's *Iteru*, Nubia's *Ta-Seti*, Scythia's *Killer of Cyrus*, China's *Dynastic Cycle*, Greece's *Surrounded by Glory*) are matched by `has_ability` in Rust rather than generic data primitives.
   - Reworking BBG leader kits (e.g., Babylon eureka percentages, Khmer/Russia/Byzantium/Australia conditional triggers, alternate personas) requires Rust handler support.
2. **8th Governor — Ibrahim (Ottomans)**:
   - CIVVIS's `governors.json` roster has the 7 universal governors (`amani`, `liang`, `magnus`, `moksha`, `pingala`, `reyna`, `victor`). Ibrahim's unique assignment rules (able to establish in foreign capitals) and unit-production/combat bonuses require engine support in `src/game.rs` (`established_governor_at`) and AI governor selection (`src/ai/advanced/policies.rs`).
3. **Governor Effects Not Yet Wired in `src/game/`**:
   - **Pingala** *Shared Knowledge* (+3 Science from domestic trade routes to Pingala's city; `src/game/city/yield_sources.rs` only reads `incoming_trade_food`).
   - **Magnus** *Surplus Logistics* (+1 Food / +1 Production to incoming trade routes and +20% unit/building/district production), and **Black Marketeer** flat +4 Power on power plants.
   - **Moksha** *Patron Saint* (+20% of city Faith as Science & Culture) and *Divine Architect* (10% Faith district discount).
   - **Victor** *Garrison Commander* (+3 Combat Strength in city territory — `city_unit_defense` currently grants +5) and *Defense Logistics* (+25% military unit production in city).
   - **Amani** *Local Informants* (+4 Loyalty within 9 tiles — `src/game/loyalty.rs` checks `nearby_city_loyalty` only for `"victor"`) and city-state trade route food/production (+2/+2).
   - **Liang** *Housing Boom* (+1 Housing & +1 Amenity per district/wonder) and Floodplain/Volcanic Soil/resource tile bonuses.
4. **Pantheon & Belief Thresholds Hardcoded in Rust**:
   - **Religious Settlements**: +20% Settler production (`src/game.rs` does not check `pantheon_effect` for `settler_production_pct`) and 2 free starting tiles on newly founded cities.
   - **Fertility Rites**: +1 Food on Cattle/Rice/Wheat and +2 Housing for cities off fresh water.
   - **Dance of the Aurora / Desert Folklore**: `src/game/city/districts.rs` counts all Tundra/Desert tiles rather than flat-only tiles (`!tile.hills`).
   - **Earth Goddess**: `src/game/city.rs` hardcodes `tile_appeal(pos) >= 4` (Breathtaking) for `breathtaking_appeal_faith`, whereas BBG uses Charming (`>= 2`).
   - **Stone Circles**: `src/game/city.rs` reads `quarry_faith` only, not `quarry_production`.
   - **Work Ethic**: +1% Production per religious follower in the city (BBG 7.x) is not modeled; the JSON overlay encodes the core +2/+4 Shrine/Temple Production rework.
   - **Tithe**: +1 extra Gold after Theology Civic.
5. **Policy Card Thresholds Hardcoded in Rust (`src/game/city/yield_sources.rs`)**:
   - `rationalism`, `free_market`, `grand_opera`, and `simultaneum` split their single effect value by 2 against hardcoded `city.pop >= 15` and `adjacency >= 4.0`, so BBG's lowered thresholds (`13` Pop / `+3` adjacency) require a Rust edit (or new JSON threshold fields on `PolicySpec`).
   - `raj` city-state trade route Food/Production (+1/+1) and `natural_philosophy` +1 Science per Campus district (distinct from Library) are not wired.
6. **Dedications (`src/game/actions.rs`)**:
   - `dedications.json` carries text and era-score triggers only; Golden Age effects such as **Monumentality** (`30.0` → `10.0`% Faith purchase discount on Builders/Settlers) are hardcoded in Rust (`src/game/actions.rs`).
7. **Great General / Great Admiral Map Units & Combat Rules**:
   - CIVVIS abstracts Great People recruitment/activation rather than moving physical Great General/Admiral units with +5/+1 era-locked combat auras on the map.
   - Multiplayer turn timing rules (interleaved/simultaneous combat resolution, turn timers, first-move protection) live in the simulation/server loop rather than JSON data.
8. **Better Balanced Maps (BBM) / Better Balanced Starts (BBS)**:
   - Map generation, minimum distance between major spawns, balanced strategic/luxury resource seeding, natural wonder spacing, and coastal/tundra/desert start normalization are implemented in Rust worldgen (`src/world/` / `src/mapgen/`), outside the 30 ruleset JSON files.

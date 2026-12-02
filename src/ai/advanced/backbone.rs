//! Scripted "backbone" competitive-sim teacher bot configuration and hooks.
//!
//! Built on top of [`AdvancedAi`] (`Chassis::Deployment` + curated economy
//! genes) with every owner-specified and owner-unspecified choice exposed as a
//! named parameter on [`BackboneConfig`] so parameters can be retuned without
//! rewriting decision code.
//!
//! When [`AdvancedAi::backbone`] is `None`, every hook in this module is an
//! exact no-op and all existing roster strategies (`moonshot`, `jack`, `stock`,
//! etc.) play byte-identically.

use super::*;
use crate::shared_sort::SharedSort;

/// How Golden/Heroic Age dedications are keyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DedicationKeyMode {
    /// Keyed by world era: Classical (era 1) -> `first_golden_dedication`
    /// (`pen_brush_and_voice`), Medieval (era 2) -> `second_golden_dedication`
    /// (`free_inquiry`).
    EraKeyed,
    /// Keyed by cumulative count of Golden/Heroic ages experienced so far.
    CountKeyed,
}

/// One ordered step in the governor title sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GovernorStep {
    /// Governor identifier in `data/governors.json` (e.g. `"magnus"`, `"moksha"`).
    pub governor: &'static str,
    /// Promotions to take for this governor before moving to the next step.
    pub promotions: Vec<&'static str>,
    /// Whether this governor should be seated in (and kept in) the original capital.
    pub prefer_capital: bool,
}

/// Named parameters for the scripted `backbone` competitive-sim bot.
///
/// Defaults implement the owner's standard free-sim opening and mid-game
/// snowball curve; unknown choices (tier-1 and tier-2 governments) are
/// explicit parameters with documented defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct BackboneConfig {
    /// Move the starting Settler on turn 1 only if a 1-turn reachable adjacent
    /// site improves city-center + ring-1 best yield (+ fresh water) by at
    /// least this threshold.
    pub start_move_yield_threshold: f64,
    /// Opening Scouts built first in the capital.
    pub opening_scouts: usize,
    /// Opening Settlers built immediately after the opening Scouts.
    pub opening_settlers: usize,
    /// Whether the capital queues a Trader immediately after the opening Settlers
    /// (once trade capacity is open).
    pub opening_trader_after_settlers: bool,
    /// Preferred tier-1 promotion for recon units (`"alpine"` = hills).
    pub recon_first_promotion: &'static str,
    /// Ordered tech beeline; once all listed techs are owned, falls back to
    /// default `AdvancedAi` research.
    pub tech_beeline: Vec<&'static str>,
    /// Ordered civic beeline; once all listed civics are owned, falls back to
    /// default `AdvancedAi` civics.
    pub civic_beeline: Vec<&'static str>,
    /// Tier-1 government adopted at Political Philosophy.
    pub tier1_gov: &'static str,
    /// Tier-2 government adopted when unlocked (parameterized; owner has not
    /// fixed tier-1/tier-2 governments yet).
    pub tier2_gov: &'static str,
    /// Opening policy cards prioritized as soon as Code of Laws unlocks.
    pub opening_policies: Vec<&'static str>,
    /// Ordered governor appointments and promotions.
    pub governor_plan: Vec<GovernorStep>,
    /// How Golden/Heroic Age dedications are keyed (`EraKeyed` default vs `CountKeyed`).
    pub dedication_key_mode: DedicationKeyMode,
    /// Preferred Dedication in the first Golden/Heroic Age (or Classical era when `EraKeyed`).
    pub first_golden_dedication: &'static str,
    /// Preferred Dedication in the second Golden/Heroic Age (or Medieval era when `EraKeyed`).
    pub second_golden_dedication: &'static str,
    /// Government Plaza tier-1 building prioritized in the capital.
    pub plaza_building: &'static str,
    /// Turn after which no new Settlers are produced or bought.
    pub stop_settlers_turn: u32,
    /// Empire city target (founded cities + in-flight/queued Settlers).
    pub max_cities: usize,
    /// Interleave Settlers ahead of Market/Trader in pop 2+ cities and ahead of
    /// capital's Plaza while expanding, capping early CH-first to `max_early_ch_cities`
    /// until `early_ch_cap_until_turn` (B2).
    pub interleave_settlers: bool,
    /// Maximum cities allowed to queue Commercial Hub ahead of Settlers before
    /// `early_ch_cap_until_turn` when `interleave_settlers` is enabled.
    pub max_early_ch_cities: usize,
    /// Turn until which `max_early_ch_cities` applies.
    pub early_ch_cap_until_turn: u32,
    /// Turn around which Markets, 2-3 Builders, and early Wonders ramp up.
    pub mid_economy_turn: u32,
    /// Turn before which Campuses and Theater Squares are suppressed so early
    /// production stays on Scouts, Settlers, Commercial Hubs, and Plaza.
    pub suppress_science_until_turn: u32,
    /// Require a non-capital city's Commercial Hub + Market before prioritizing its Campus.
    pub campus_after_commercial_hub: bool,
    /// Require the capital's Commercial Hub + Market before prioritizing its Campus (B6).
    pub capital_campus_after_ch: bool,
    /// Ancient era-score push (B4): allow one cheap Ancient wonder early, prefer
    /// CH sites with gold adjacency >= 4 (+3 Superb District era score), slot
    /// `god_king` for early pantheon, and prefer `monumentality` in Normal Classical age.
    pub ancient_era_score_push: bool,
    /// Maximum Theater Squares across the whole empire (owner: 2-3).
    pub max_theater_squares: usize,
    /// Maximum Industrial Zones across the whole empire (owner: large cities only).
    pub max_industrial_zones: usize,
    /// Minimum city population for non-capital Industrial Zones.
    pub industrial_zone_min_pop: i32,
    /// Build a Bank only in the capital (owner: stop at Market elsewhere).
    pub bank_only_in_capital: bool,
    /// Route Traders to the capital (internal trade hub) whenever legal, else
    /// prefer other domestic cities.
    pub traders_to_capital: bool,
    /// Direct gold purchases (Traders, Markets, Builders, Monuments, Libraries)
    /// to the lowest-production eligible city first.
    pub gold_to_low_prod_cities: bool,
    /// Aggressively train/buy Builders once Feudalism (+ Serfdom) is unlocked.
    pub feudalism_builder_push: bool,
    /// Target active + queued Builders before Feudalism (from `mid_economy_turn`).
    pub mid_target_builders: usize,
    /// Target active + queued Builders during the Feudalism wave.
    pub feudalism_target_builders: usize,
    /// Affordable Wonders prioritized from `mid_economy_turn` onward.
    pub target_wonders: Vec<&'static str>,
    /// Suppress peacetime Walls and surplus military units when unthreatened.
    pub greedy_peace_no_walls: bool,
}

impl BackboneConfig {
    /// Base Gathering Storm governor plan (B3): Magnus (`surplus_logistics`) in
    /// capital, then Pingala (`connoisseur`, `researcher`) for Culture/Science,
    /// then Liang (builder charge). Omits Moksha, who grants Faith only in base GS.
    pub fn base_governor_plan() -> Vec<GovernorStep> {
        vec![
            GovernorStep {
                governor: "magnus",
                promotions: vec!["surplus_logistics"],
                prefer_capital: true,
            },
            GovernorStep {
                governor: "pingala",
                promotions: vec!["connoisseur", "researcher"],
                prefer_capital: false,
            },
            GovernorStep {
                governor: "liang",
                promotions: vec![],
                prefer_capital: false,
            },
        ]
    }

    /// BBG governor plan: Magnus (`surplus_logistics`), then Moksha (2 titles;
    /// gives Culture in BBG), then Liang, then Pingala.
    pub fn bbg_governor_plan() -> Vec<GovernorStep> {
        vec![
            GovernorStep {
                governor: "magnus",
                promotions: vec!["surplus_logistics"],
                prefer_capital: true,
            },
            GovernorStep {
                governor: "moksha",
                promotions: vec!["grand_inquisitor"],
                prefer_capital: false,
            },
            GovernorStep {
                governor: "liang",
                promotions: vec![],
                prefer_capital: false,
            },
            GovernorStep {
                governor: "pingala",
                promotions: vec!["connoisseur", "researcher"],
                prefer_capital: false,
            },
        ]
    }

    /// Config tuned for BBG rules (keeps Moksha at titles 3-4).
    pub fn for_bbg() -> Self {
        Self {
            governor_plan: Self::bbg_governor_plan(),
            ..Self::default()
        }
    }
}

impl Default for BackboneConfig {
    fn default() -> Self {
        Self {
            start_move_yield_threshold: 3.0,
            opening_scouts: 2,
            opening_settlers: 2,
            opening_trader_after_settlers: true,
            recon_first_promotion: "alpine",
            tech_beeline: vec![
                "pottery",
                "writing",
                "currency",
                "mining",
                "masonry",
                "apprenticeship",
                "education",
            ],
            civic_beeline: vec![
                "code_of_laws",
                "early_empire",
                "political_philosophy",
                "feudalism",
                "divine_right",
            ],
            tier1_gov: "classical_republic",
            tier2_gov: "monarchy",
            opening_policies: vec!["urban_planning", "survey"],
            governor_plan: Self::base_governor_plan(),
            dedication_key_mode: DedicationKeyMode::EraKeyed,
            first_golden_dedication: "pen_brush_and_voice",
            second_golden_dedication: "free_inquiry",
            plaza_building: "audience_chamber",
            stop_settlers_turn: 58,
            max_cities: 11,
            interleave_settlers: false,
            max_early_ch_cities: 2,
            early_ch_cap_until_turn: 40,
            mid_economy_turn: 30,
            suppress_science_until_turn: 26,
            campus_after_commercial_hub: true,
            capital_campus_after_ch: false,
            ancient_era_score_push: false,
            max_theater_squares: 2,
            max_industrial_zones: 3,
            industrial_zone_min_pop: 6,
            bank_only_in_capital: true,
            traders_to_capital: true,
            gold_to_low_prod_cities: true,
            feudalism_builder_push: true,
            mid_target_builders: 3,
            feudalism_target_builders: 6,
            target_wonders: vec![
                "temple_artemis",
                "pyramids",
                "oracle",
                "colosseum",
                "hanging_gardens",
                "mausoleum_at_halicarnassus",
                "kilwa_kisiwani",
                "great_library",
                "oxford_university",
            ],
            greedy_peace_no_walls: true,
        }
    }
}

/// Curated gene tags paired with [`BackboneConfig`] on the `backbone` roster entry.
pub const BACKBONE_GENES: &[&str] = &[
    "scout-first-opening",
    "commercial-hub-and-traders",
    "commercial-hub-in-the-strategic-queue",
    "trade-route-network",
    "early-route-feeds-production",
    "trader-fills-the-idle-route",
    "chop-for-expansion",
    "chop-feeds-the-long-build",
    "builder-supply-floor",
    "strategic-wonders",
    "cheapest-wonder-first",
    "government-ladder-3",
    "plaza-in-the-district-list",
    "gold-buys-the-settler",
    "gold-buys-the-production-tile",
    "gold-buys-the-backlog-builder",
    "trade-district-before-the-library",
    "capital-keeps-its-governor",
];

/// Per-game runtime bookkeeping for the `backbone` hooks.
#[derive(Clone, Debug, Default)]
pub(super) struct BackboneState {
    pub opening_scouts_started: usize,
    pub opening_settlers_started: usize,
    pub opening_trader_started: bool,
    pub golden_ages_dedicated: usize,
    pub last_golden_dedication_era: Option<usize>,
    pub warrior_dir: Option<(i32, i32)>,
    pub scout_sectors: BTreeMap<u32, (i32, i32)>,
}

impl AdvancedAi {
    /// Enable the scripted `backbone` competitive-sim hooks with `config`.
    pub fn enable_backbone(&mut self, config: BackboneConfig) {
        self.backbone = Some(config);
        self.backbone_state = BackboneState::default();
    }

    /// Construct a standalone `backbone` agent with a custom [`BackboneConfig`].
    pub fn with_backbone(config: BackboneConfig) -> AdvancedAi {
        let mut ai = AdvancedAi::targeting(VictoryTarget::Science);
        ai.enable_native_deployment();
        for tag in BACKBONE_GENES {
            if let Some(gene) = crate::ai::gene(tag) {
                (gene.enable)(&mut ai);
            }
        }
        ai.enable_backbone(config);
        ai
    }

    /// Hook 1 (Tech): first unowned tech in `cfg.tech_beeline`.
    pub(super) fn backbone_tech_goal(&self, g: &Game, pid: usize) -> Option<&'static str> {
        let cfg = self.backbone.as_ref()?;
        cfg.tech_beeline
            .iter()
            .copied()
            .find(|tech| !g.players[pid].techs.contains(&Name::new(tech)))
    }

    /// Hook 2 (Civic): first unowned civic in `cfg.civic_beeline`.
    pub(super) fn backbone_civic_goal(&self, g: &Game, pid: usize) -> Option<&'static str> {
        let cfg = self.backbone.as_ref()?;
        cfg.civic_beeline
            .iter()
            .copied()
            .find(|civic| !g.players[pid].civics.contains(&Name::new(civic)))
    }

    /// Hook 3 (Government): prefer `tier2_gov` when unlocked (unless a strictly
    /// higher-slot Tier 3+ government is unlocked), else `tier1_gov` when unlocked.
    pub(super) fn backbone_government_choice(
        &self,
        g: &Game,
        pid: usize,
        default_choice: Option<String>,
    ) -> Option<String> {
        let Some(cfg) = self.backbone.as_ref() else {
            return default_choice;
        };
        let unlocked = |gov: &str| {
            g.rules.governments.get(gov).is_some_and(|spec| {
                spec.civic
                    .as_ref()
                    .is_none_or(|civic| g.players[pid].civics.contains(civic))
            })
        };
        let capacity = |gov: &str| {
            g.rules.governments.get(gov).map_or(0, |spec| {
                spec.slots.military
                    + spec.slots.economic
                    + spec.slots.diplomatic
                    + spec.slots.wildcard
            })
        };
        // If a Tier 3+ government with strictly more slots than tier2_gov is
        // already chosen by default logic, allow the upgrade.
        if let Some(ref def) = default_choice {
            if capacity(def) > capacity(cfg.tier2_gov).max(capacity(cfg.tier1_gov)) {
                return default_choice;
            }
        }
        if unlocked(cfg.tier2_gov) {
            return Some(cfg.tier2_gov.to_string());
        }
        if unlocked(cfg.tier1_gov) {
            return Some(cfg.tier1_gov.to_string());
        }
        default_choice
    }

    /// Hook 4 (Governors): follow `cfg.governor_plan` in strict order, then
    /// return `false` once all planned titles are spent so normal governor
    /// promotion/appointment handles any remaining titles.
    pub(super) fn backbone_strategic_governors(
        &self,
        g: &mut Game,
        pid: usize,
        plan: &StrategicPlan,
    ) {
        let Some(cfg) = self.backbone.as_ref() else {
            return;
        };
        let capital_id = g
            .player_city_ids(pid)
            .into_iter()
            .find(|cid| g.cities[cid].is_capital);
        while g.governor_titles_available(pid) > 0 {
            let mut acted = false;
            for step in &cfg.governor_plan {
                let gov_name = Name::new(step.governor);
                if !g.players[pid].governor_roster.contains_key(&gov_name) {
                    let occupied: BTreeSet<u32> = g.players[pid]
                        .governor_roster
                        .values()
                        .filter_map(|state| state.city)
                        .collect();
                    let target_city = if step.prefer_capital {
                        capital_id
                            .filter(|cid| !occupied.contains(cid))
                            .or_else(|| self.best_governor_city(g, pid, step.governor, plan))
                    } else {
                        self.best_governor_city(g, pid, step.governor, plan)
                    };
                    if let Some(city) = target_city {
                        if g.apply(
                            pid,
                            &Action::AppointGovernor {
                                governor: gov_name,
                                city,
                            },
                        )
                        .is_ok()
                        {
                            acted = true;
                            break;
                        }
                    }
                    // Cannot seat yet (e.g. only 1 city exists); wait rather
                    // than spending the title out of order, unless we already
                    // have all promotions on earlier governors and >1 title.
                    return;
                }
                let available = g.available_governor_promotions(pid, step.governor);
                if let Some(promo) = step
                    .promotions
                    .iter()
                    .copied()
                    .find(|p| available.iter().any(|cand| cand == *p))
                {
                    if g.apply(
                        pid,
                        &Action::PromoteGovernor {
                            governor: gov_name,
                            promotion: Name::new(promo),
                        },
                    )
                    .is_ok()
                    {
                        acted = true;
                        break;
                    }
                }
            }
            if !acted {
                break;
            }
        }
    }

    /// Keep any `prefer_capital` governor pinned in the original capital.
    pub(super) fn backbone_pins_governor_in_capital(&self, governor: &str) -> bool {
        self.backbone.as_ref().is_some_and(|cfg| {
            cfg.governor_plan
                .iter()
                .any(|step| step.prefer_capital && step.governor == governor)
        })
    }

    /// Hook 5 (Dedications): in Golden/Heroic ages pick `first_golden_dedication`
    /// (`pen_brush_and_voice`) for Classical / 1st golden age and
    /// `second_golden_dedication` (`free_inquiry`) for Medieval / 2nd+ golden age,
    /// controlled by `cfg.dedication_key_mode` (B1). When `ancient_era_score_push`
    /// is enabled (B4), Normal Classical ages prefer `monumentality` (+1 era score
    /// per district) so the bot earns a Medieval Golden Age.
    pub(super) fn backbone_choose_dedications(&mut self, g: &mut Game, pid: usize) -> bool {
        let Some(cfg) = self.backbone.clone() else {
            return false;
        };
        let is_golden = matches!(g.players[pid].age.as_str(), "golden" | "heroic");
        if !is_golden {
            if cfg.ancient_era_score_push && g.world_era == 1 {
                if g.available_dedications(pid).is_empty() {
                    return true;
                }
                let order = [
                    "monumentality",
                    "pen_brush_and_voice",
                    "free_inquiry",
                    "exodus_of_the_evangelists",
                ];
                let place = |name: &Name| {
                    order
                        .iter()
                        .position(|pref| *pref == name.as_str())
                        .unwrap_or(order.len())
                };
                loop {
                    let mut offered = g.available_dedications(pid);
                    if offered.is_empty() {
                        break;
                    }
                    offered.sort_by_shared(|l, r| place(l).cmp(&place(r)).then(l.cmp(r)));
                    let mut progressed = false;
                    for dedication in offered {
                        if g.apply(pid, &Action::ChooseDedication { dedication })
                            .is_ok()
                        {
                            progressed = true;
                            break;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
                return true;
            }
            return false;
        }
        if g.available_dedications(pid).is_empty() {
            return true;
        }
        let use_first = match cfg.dedication_key_mode {
            DedicationKeyMode::EraKeyed => g.world_era <= 1,
            DedicationKeyMode::CountKeyed => {
                let first = if self.backbone_state.last_golden_dedication_era == Some(g.world_era) {
                    self.backbone_state.golden_ages_dedicated <= 1
                } else {
                    self.backbone_state.golden_ages_dedicated == 0
                };
                if self.backbone_state.last_golden_dedication_era != Some(g.world_era) {
                    self.backbone_state.last_golden_dedication_era = Some(g.world_era);
                    self.backbone_state.golden_ages_dedicated += 1;
                }
                first
            }
        };
        let order: [&str; 6] = if use_first {
            [
                cfg.first_golden_dedication,
                cfg.second_golden_dedication,
                "monumentality",
                "reform_the_coinage",
                "heartbeat_of_steam",
                "hic_sunt_dracones",
            ]
        } else if g.world_era <= 2 || cfg.dedication_key_mode == DedicationKeyMode::CountKeyed {
            [
                cfg.second_golden_dedication,
                cfg.first_golden_dedication,
                "monumentality",
                "reform_the_coinage",
                "heartbeat_of_steam",
                "hic_sunt_dracones",
            ]
        } else {
            [
                "heartbeat_of_steam",
                "reform_the_coinage",
                "monumentality",
                "hic_sunt_dracones",
                cfg.second_golden_dedication,
                cfg.first_golden_dedication,
            ]
        };
        let place = |name: &Name| {
            order
                .iter()
                .position(|pref| *pref == name.as_str())
                .unwrap_or(order.len())
        };
        loop {
            let mut offered = g.available_dedications(pid);
            if offered.is_empty() {
                break;
            }
            offered.sort_by_shared(|l, r| place(l).cmp(&place(r)).then(l.cmp(r)));
            let mut progressed = false;
            for dedication in offered {
                if g.apply(pid, &Action::ChooseDedication { dedication })
                    .is_ok()
                {
                    progressed = true;
                    break;
                }
            }
            if !progressed {
                break;
            }
        }
        true
    }

    /// Hook 6 (Policies): prepend backbone economic/recon/science cards to
    /// `strategic_policies`'s preference list.
    pub(super) fn backbone_prepend_policies(
        &self,
        g: &Game,
        pid: usize,
        desired: &mut Vec<&'static str>,
    ) {
        let Some(cfg) = self.backbone.as_ref() else {
            return;
        };
        let cities = g.player_city_ids(pid);
        let walkers = g
            .player_unit_ids(pid)
            .into_iter()
            .filter(|uid| g.units[uid].kind == "settler")
            .count();
        let queued_settlers = cities
            .iter()
            .filter(|cid| {
                matches!(
                    g.cities[cid].queue.first(),
                    Some(Item::Unit { unit }) if unit == "settler"
                )
            })
            .count();
        let expanding =
            g.turn < cfg.stop_settlers_turn && cities.len() + walkers + queued_settlers < cfg.max_cities;
        let has_feudalism = g.players[pid].civics.contains(&crate::name!("feudalism"));
        let has_campuses = cities.iter().any(|cid| {
            g.city_has_district_family(&g.cities[cid], crate::name!("campus"))
        });
        let free_inquiry_active = g.players[pid].dedications.contains("free_inquiry")
            && matches!(g.players[pid].age.as_str(), "golden" | "heroic");
        let has_scouts = g
            .player_unit_ids(pid)
            .into_iter()
            .any(|uid| g.rules.units[g.units[&uid].kind].promotion_class == "recon");

        let mut front: Vec<&'static str> = Vec::new();
        // Science & Free Inquiry multipliers first when they actually pay.
        if has_campuses {
            front.push("rationalism");
            front.push("natural_philosophy");
        }
        if free_inquiry_active {
            front.push("economic_union");
            front.push("town_charters");
        }
        // Feudalism wave: Serfdom (+2 builder charges) is defining.
        if has_feudalism && cfg.feudalism_builder_push {
            front.push("public_works");
            front.push("serfdom");
        }
        // Expansion wave: Colonization (+50% settler prod).
        if expanding {
            front.push("expropriation");
            front.push("colonization");
        }
        // Opening cards: God King (B4 early pantheon until founded), Urban Planning, Survey.
        if cfg.ancient_era_score_push && g.players[pid].pantheon.is_none() && g.turn <= 30 {
            front.push("god_king");
        }
        for card in &cfg.opening_policies {
            if *card == "survey" && !has_scouts {
                continue;
            }
            front.push(*card);
        }
        front.push("triangular_trade");
        front.push("caravansaries");
        front.push("civil_prestige");
        front.push("charismatic_leader");

        for card in front.into_iter().rev() {
            if !g.rules.policies.contains_key(card) {
                continue;
            }
            desired.retain(|c| *c != card);
            desired.insert(0, card);
        }
    }

    /// Hook 7a (City target): adjust `desired_cities` in `assess()`.
    pub(super) fn backbone_desired_cities(
        &self,
        g: &Game,
        pid: usize,
        default_desired: usize,
    ) -> usize {
        let Some(cfg) = self.backbone.as_ref() else {
            return default_desired;
        };
        let current_cities = g.player_city_ids(pid).len();
        if g.turn >= cfg.stop_settlers_turn {
            current_cities
        } else {
            cfg.max_cities.max(current_cities)
        }
    }

    /// Hook 7b (Settler fund): override `settler_fund_open` cap and end turn.
    pub(super) fn backbone_settler_fund_limits(&self) -> Option<(u32, usize)> {
        self.backbone
            .as_ref()
            .map(|cfg| (cfg.stop_settlers_turn, cfg.max_cities))
    }

    /// Hook 7c (Unit promotions): recon units prefer `cfg.recon_first_promotion` (`"alpine"`).
    pub(super) fn backbone_unit_promotion(
        &self,
        g: &Game,
        uid: u32,
        promotions: &[Name],
    ) -> Option<Name> {
        let cfg = self.backbone.as_ref()?;
        let unit = g.units.get(&uid)?;
        if g.rules.units[unit.kind].promotion_class == "recon" {
            let want = Name::new(cfg.recon_first_promotion);
            if promotions.contains(&want) {
                return Some(want);
            }
        }
        None
    }

    /// Hook 8 (Trade routes): strongly prefer routing to the capital (internal
    /// trade hub) when legal, else prefer other domestic cities for food+prod.
    pub(super) fn backbone_trade_route_bonus(
        &self,
        g: &Game,
        pid: usize,
        dest: &crate::game::City,
        yields: Yields,
    ) -> f64 {
        let Some(cfg) = self.backbone.as_ref() else {
            return 0.0;
        };
        if !cfg.traders_to_capital {
            return 0.0;
        }
        if dest.owner == pid {
            if dest.is_capital {
                600.0 + yields.food * 20.0 + yields.production * 25.0
            } else {
                // Note: CIVVIS enforces one active route per destination empire-wide
                // (`validate_trade_route_destination`), so once the capital already
                // has an incoming route, subsequent domestic routes feed from/to
                // other high-district domestic cities.
                220.0 + yields.food * 20.0 + yields.production * 25.0
            }
        } else {
            let _ = g;
            0.0
        }
    }

    /// Prefer originating domestic routes in lower-production developing cities
    /// so internal food+production accelerates developing cities.
    pub(super) fn backbone_trade_origin_adjustment(&self, g: &Game, origin: u32) -> f64 {
        let Some(cfg) = self.backbone.as_ref() else {
            return 0.0;
        };
        if !cfg.traders_to_capital {
            return 0.0;
        }
        let city = &g.cities[&origin];
        let prod = g.city_yields(origin).production;
        if city.is_capital {
            -40.0
        } else {
            (30.0 - prod).clamp(0.0, 30.0) * 1.5
        }
    }

    /// Helper: tile city-center + best ring-1 yield score for turn-1 start check.
    fn start_tile_score(g: &Game, pos: Pos) -> f64 {
        let Some(tile) = g.map.get(pos) else {
            return -100.0;
        };
        let base = g.modeled_tile_yields(pos);
        // City center floors to at least 2 food, 1 production.
        let cc_food = base.food.max(2.0);
        let cc_prod = base.production.max(1.0);
        let mut ring_scores: Vec<f64> = g
            .map
            .neighbors(pos)
            .into_iter()
            .map(|n| {
                let y = g.modeled_tile_yields(n);
                y.food + y.production + 0.25 * y.gold + 0.5 * (y.science + y.culture)
            })
            .collect();
        ring_scores.sort_by(|a: &f64, b: &f64| b.total_cmp(a));
        let top_two: f64 = ring_scores.into_iter().take(2).sum();
        let fresh = if tile.has_river() { 2.5 } else { 0.0 };
        let hills = if tile.hills { 1.0 } else { 0.0 };
        cc_food + cc_prod + 0.5 * top_two + fresh + hills
    }

    /// Hook 9 (Turn-1 starting Settler): settle in place unless an immediately
    /// reachable 1-turn adjacent site gains >= `start_move_yield_threshold`.
    pub(super) fn backbone_starting_settler_step(
        &mut self,
        g: &mut Game,
        pid: usize,
        uid: u32,
    ) -> bool {
        let Some(cfg) = self.backbone.as_ref() else {
            return false;
        };
        if !g.player_city_ids(pid).is_empty() {
            return false;
        }
        let upos = g.units[&uid].pos;
        let can_here = g.can_found_city(uid);
        if g.turn >= 2 && can_here {
            return g.apply(pid, &Action::FoundCity { unit: uid }).is_ok();
        }
        let here_score = if can_here {
            Self::start_tile_score(g, upos)
        } else {
            -100.0
        };
        let best_neighbor = g
            .map
            .neighbors(upos)
            .into_iter()
            .filter(|&n| self.base.valid_settle_site(g, pid, n) && g.can_move(uid, n))
            .map(|n| (Self::start_tile_score(g, n), n))
            .max_by(|a, b| a.0.total_cmp(&b.0));

        if let Some((best_score, target)) = best_neighbor {
            if !can_here || best_score >= here_score + cfg.start_move_yield_threshold {
                if g.apply(pid, &Action::Move { unit: uid, to: target })
                    .is_ok()
                {
                    if g.units.get(&uid).is_some_and(|u| u.moves_left > 0.0)
                        && g.can_found_city(uid)
                    {
                        let _ = g.apply(pid, &Action::FoundCity { unit: uid });
                    }
                    return true;
                }
            }
        }
        if can_here {
            return g.apply(pid, &Action::FoundCity { unit: uid }).is_ok();
        }
        false
    }

    /// Hook 10 (Opening Warrior & Scout radial exploration):
    /// - Warrior walks outward along rivers to scout the 2nd city site (turns 1..=14).
    /// - First scout goes opposite the warrior; second scout explores an
    ///   unexplored orthogonal direction; once the 6-tile ring around the
    ///   capital has no adjacent unseen tiles (or after turn 14), yields to
    ///   `advanced_units`'s full-map explorer so scouts uncover city-states,
    ///   continents, natural wonders, and tribal villages for Classical Era Score.
    pub(super) fn backbone_opening_explore(&mut self, g: &mut Game, pid: usize) {
        if self.backbone.is_none() || g.turn > 14 {
            return;
        }
        let at_war = g.players.iter().any(|p| {
            p.id != pid && p.alive && !p.is_minor && !p.is_barbarian && g.is_at_war(pid, p.id)
        });
        if at_war {
            return;
        }
        let Some(cap_id) = g
            .player_city_ids(pid)
            .into_iter()
            .find(|cid| g.cities[cid].is_capital)
        else {
            return;
        };
        let cap_pos = g.cities[&cap_id].pos;

        // First move the starting warrior outward (preferring river & unseen tiles).
        let units: Vec<u32> = g.player_unit_ids(pid);
        for uid in &units {
            let Some(u) = g.units.get(uid) else { continue };
            if u.moves_left <= 0.0 || u.kind != "warrior" {
                continue;
            }
            let hostile_near = g.units.values().any(|other| {
                other.owner != pid
                    && g.is_at_war(pid, other.owner)
                    && g.wdist(other.pos, u.pos) <= 4
            });
            if hostile_near {
                continue;
            }
            for _ in 0..3 {
                let Some(u) = g.units.get(uid) else { break };
                if u.moves_left <= 0.0 {
                    break;
                }
                let cur = u.pos;
                let dir_pref = self.backbone_state.warrior_dir;
                let best = g
                    .map
                    .neighbors(cur)
                    .into_iter()
                    .filter(|&n| g.can_move(*uid, n))
                    .map(|n| {
                        let unseen_around = g
                            .map
                            .neighbors(n)
                            .into_iter()
                            .filter(|t| !g.players[pid].explored.contains(t))
                            .count() as f64;
                        let river = if g.map.get(n).is_some_and(|t| t.has_river()) {
                            3.0
                        } else {
                            0.0
                        };
                        let out_dist = g.wdist(cap_pos, n) as f64;
                        let radius_bonus = if out_dist <= 7.0 {
                            out_dist * 1.2
                        } else {
                            8.4 - (out_dist - 7.0) * 0.5
                        };
                        let dir_bonus = dir_pref.map_or(0.0, |(dx, dy)| {
                            let vx = n.0 - cap_pos.0;
                            let vy = n.1 - cap_pos.1;
                            if vx * dx + vy * dy > 0 { 2.0 } else { -1.0 }
                        });
                        (unseen_around * 2.5 + river + radius_bonus + dir_bonus, n)
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                let Some((_, next)) = best else { break };
                if self.backbone_state.warrior_dir.is_none() && next != cap_pos {
                    self.backbone_state.warrior_dir =
                        Some((next.0 - cap_pos.0, next.1 - cap_pos.1));
                }
                if g.apply(pid, &Action::Move { unit: *uid, to: next }).is_err() {
                    break;
                }
            }
        }

        // Guide opening scouts into distinct sectors while revealing the <=6 ring;
        // once a scout sees no nearby unseen tiles (or leaves radius 7), let
        // `advanced_units` drive long-range exploration for huts/CS/continents.
        let wdir = self.backbone_state.warrior_dir.unwrap_or((1, 0));
        let sector_candidates: [(i32, i32); 4] = [
            (-wdir.0, -wdir.1),
            (-wdir.1, wdir.0),
            (wdir.1, -wdir.0),
            (wdir.0, wdir.1),
        ];
        for uid in &units {
            let Some(u) = g.units.get(uid) else { continue };
            if u.moves_left <= 0.0 || g.rules.units[u.kind].promotion_class != "recon" {
                continue;
            }
            if g.wdist(cap_pos, u.pos) > 6 {
                continue;
            }
            let used = self.backbone_state.scout_sectors.len();
            let sector = *self
                .backbone_state
                .scout_sectors
                .entry(*uid)
                .or_insert_with(|| sector_candidates[used % sector_candidates.len()]);
            for _ in 0..4 {
                let Some(u) = g.units.get(uid) else { break };
                if u.moves_left <= 0.0 || g.wdist(cap_pos, u.pos) > 6 {
                    break;
                }
                let cur = u.pos;
                let best = g
                    .map
                    .neighbors(cur)
                    .into_iter()
                    .filter(|&n| g.can_move(*uid, n))
                    .filter_map(|n| {
                        let unseen_near = g
                            .map
                            .neighbors(n)
                            .into_iter()
                            .filter(|t| !g.players[pid].explored.contains(t) && g.wdist(cap_pos, *t) <= 7)
                            .count() as f64;
                        let goody = if g
                            .map
                            .get(n)
                            .is_some_and(|t| t.improvement.as_deref() == Some("goody_hut"))
                        {
                            25.0
                        } else {
                            0.0
                        };
                        if unseen_near <= 0.0 && goody <= 0.0 {
                            return None;
                        }
                        let hills = if g.map.get(n).is_some_and(|t| t.hills) { 1.2 } else { 0.0 };
                        let vx = n.0 - cap_pos.0;
                        let vy = n.1 - cap_pos.1;
                        let dot = (vx * sector.0 + vy * sector.1) as f64;
                        Some((unseen_near * 3.5 + hills + dot.signum() * 2.5 + goody, n))
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                let Some((_, next)) = best else { break };
                if g.apply(pid, &Action::Move { unit: *uid, to: next }).is_err() {
                    break;
                }
            }
        }
    }

    /// Count built + currently queued instances of a district family empire-wide.
    fn backbone_district_count(g: &Game, pid: usize, family: &str) -> usize {
        let fam = Name::new(family);
        g.player_city_ids(pid)
            .into_iter()
            .filter(|cid| {
                let c = &g.cities[cid];
                g.city_has_district_family(c, fam)
                    || matches!(
                        c.queue.first(),
                        Some(Item::District { district, .. }) if g.district_family(*district) == fam
                    )
            })
            .count()
    }

    /// Best legal district placement for `family` in `cid` by adjacency yield.
    fn backbone_best_district_item(
        &self,
        g: &Game,
        pid: usize,
        cid: u32,
        family: &str,
    ) -> Option<Item> {
        let fam = Name::new(family);
        let push_ch4 = family == "commercial_hub"
            && self
                .backbone
                .as_ref()
                .is_some_and(|c| c.ancient_era_score_push);
        let items = g.producible_items(pid, cid);
        items
            .into_iter()
            .filter(|item| {
                matches!(item, Item::District { district, .. } if g.district_family(*district) == fam)
            })
            .max_by(|a, b| {
                let adj = |it: &Item| match it {
                    Item::District { district, pos } => {
                        let y = g.district_yields(*district, *pos);
                        let mut score = y.science * 4.0
                            + y.production * 3.5
                            + y.culture * 3.5
                            + y.gold * 2.5
                            + y.faith * 1.5
                            + y.food * 2.0;
                        // B4: +4 gold adjacency CH earns +3 Superb District Era Score.
                        if push_ch4 {
                            let base_gold = g.rules.districts[*district].yields.gold;
                            if (y.gold - base_gold) >= 4.0 {
                                score += 60.0;
                            }
                        }
                        score
                    }
                    _ => 0.0,
                };
                adj(a)
                    .total_cmp(&adj(b))
                    .then_with(|| format!("{b:?}").cmp(&format!("{a:?}")))
            })
    }

    /// Helper: find a producible cheap Ancient wonder for B4 era-score push.
    fn backbone_ancient_wonder_item(
        &self,
        g: &Game,
        pid: usize,
        cid: u32,
        max_turns: f64,
    ) -> Option<Item> {
        let items = g.producible_items(pid, cid);
        for want in [
            "temple_artemis",
            "pyramids",
            "hanging_gardens",
            "oracle",
            "etemenanki",
            "stonehenge",
            "great_bath",
        ] {
            let want_name = Name::new(want);
            if let Some(item) = items
                .iter()
                .find(|it| matches!(it, Item::Wonder { wonder, .. } if *wonder == want_name))
            {
                let turns = self.production_build_turns(g, pid, cid, item);
                if turns <= max_turns {
                    return Some(item.clone());
                }
            }
        }
        None
    }

    /// Helper: find a producible wonder from `cfg.target_wonders` finishable within `max_turns`.
    fn backbone_best_wonder_item(
        &self,
        g: &Game,
        pid: usize,
        cid: u32,
        max_turns: f64,
    ) -> Option<Item> {
        let cfg = self.backbone.as_ref()?;
        let items = g.producible_items(pid, cid);
        for want in &cfg.target_wonders {
            let want_name = Name::new(want);
            if let Some(item) = items
                .iter()
                .find(|it| matches!(it, Item::Wonder { wonder, .. } if *wonder == want_name))
            {
                let turns = self.production_build_turns(g, pid, cid, item);
                if turns <= max_turns {
                    return Some(item.clone());
                }
            }
        }
        None
    }

    fn backbone_try_buy_unit(g: &mut Game, pid: usize, cid: u32, unit: &str) -> bool {
        let Some(cost) = g.unit_purchase_cost(pid, cid, unit, "gold") else {
            return false;
        };
        if g.players[pid].gold + f64::EPSILON < cost {
            return false;
        }
        g.apply(
            pid,
            &Action::Buy {
                city: cid,
                unit: Name::new(unit),
                formation: 0,
                currency: "gold".to_string(),
            },
        )
        .is_ok()
    }

    fn backbone_try_buy_building(g: &mut Game, pid: usize, cid: u32, building: &str) -> bool {
        g.apply(
            pid,
            &Action::BuyBuilding {
                city: cid,
                building: Name::new(building),
                currency: "gold".to_string(),
            },
        )
        .is_ok()
    }

    /// Hook 11 (Gold Snowball): direct gold to low-production developing cities
    /// to buy Traders, Markets, Builders (especially Feudalism wave), Monuments,
    /// Campus buildings, and expansion Settlers.
    pub(super) fn backbone_gold_spending(
        &self,
        g: &mut Game,
        pid: usize,
        plan: &StrategicPlan,
    ) -> bool {
        let Some(cfg) = self.backbone.as_ref() else {
            return false;
        };
        let at_war = g.players.iter().any(|p| {
            p.id != pid && p.alive && !p.is_minor && !p.is_barbarian && g.is_at_war(pid, p.id)
        });
        if at_war || plan.threatened_city.is_some() {
            return false;
        }
        let mut city_ids = g.player_city_ids(pid);
        if city_ids.is_empty() {
            return false;
        }
        if cfg.gold_to_low_prod_cities {
            city_ids.sort_by_shared(|a, b| {
                g.city_yields(*a)
                    .production
                    .total_cmp(&g.city_yields(*b).production)
                    .then_with(|| a.cmp(b))
            });
        }
        let mut bought_any = false;
        for _ in 0..4 {
            let mut bought_this_round = false;
            let counts = self.counts(g, pid);
            let cap_routes = g.trade_capacity(pid);
            let active_routes = g.active_routes(pid);
            let open_trade_slot = (active_routes + counts.traders as i64) < cap_routes
                && self.trade_route_opportunity_count(g, pid) > 0;
            let has_feudalism = g.players[pid].civics.contains(&crate::name!("feudalism"));
            let has_currency = g.players[pid].techs.contains(&crate::name!("currency"));

            // 1. Buy a Trader for an open route slot in the lowest-production
            // developing city so it grows and affords its Market.
            if open_trade_slot {
                for &cid in &city_ids {
                    if Self::backbone_try_buy_unit(g, pid, cid, "trader") {
                        bought_this_round = true;
                        bought_any = true;
                        break;
                    }
                }
                if bought_this_round {
                    continue;
                }
            }

            // 1b (B2): When interleaving settlers, buy an expansion Settler right
            // after an open-slot Trader (ahead of Market/Builder/Monument/Library)
            // while inside the expansion window and under max_cities.
            if cfg.interleave_settlers {
                let total_cities_and_settlers = city_ids.len() + counts.settlers;
                if g.turn < cfg.stop_settlers_turn && total_cities_and_settlers < cfg.max_cities {
                    let mut scities = city_ids.clone();
                    scities.sort_by_shared(|a, b| {
                        g.cities[b].pop.cmp(&g.cities[a].pop).then_with(|| a.cmp(b))
                    });
                    for cid in scities {
                        if g.cities[&cid].pop >= 2
                            && Self::backbone_try_buy_unit(g, pid, cid, "settler")
                        {
                            bought_this_round = true;
                            bought_any = true;
                            break;
                        }
                    }
                    if bought_this_round {
                        continue;
                    }
                }
            }

            // 2. Buy a Market in the lowest-production city with a completed CH
            // (immediately adds +1 Trade Route capacity!).
            if has_currency {
                for &cid in &city_ids {
                    if Self::backbone_try_buy_building(g, pid, cid, "market") {
                        bought_this_round = true;
                        bought_any = true;
                        break;
                    }
                }
                if bought_this_round {
                    continue;
                }
            }

            // 3. Buy a Builder during Feudalism wave (preferring Liang's city
            // or lowest-prod city with unimproved tiles) or when mid-game builder
            // count is short.
            let target_builders = if has_feudalism && cfg.feudalism_builder_push {
                cfg.feudalism_target_builders
            } else if g.turn >= cfg.mid_economy_turn {
                cfg.mid_target_builders
            } else {
                0
            };
            if counts.builders < target_builders && BasicAi::has_builder_work(g, pid) {
                let liang_city = g.players[pid]
                    .governor_roster
                    .get(&crate::name!("liang"))
                    .and_then(|s| s.city);
                let mut builder_cities = city_ids.clone();
                if let Some(lc) = liang_city {
                    builder_cities.retain(|c| *c != lc);
                    builder_cities.insert(0, lc);
                }
                for cid in builder_cities {
                    if Self::backbone_try_buy_unit(g, pid, cid, "builder") {
                        bought_this_round = true;
                        bought_any = true;
                        break;
                    }
                }
                if bought_this_round {
                    continue;
                }
            }

            // 4. Buy a Monument in the lowest-production city that lacks one
            // (accelerates Political Philosophy and Feudalism T45 target).
            for &cid in &city_ids {
                if !g.cities[&cid].buildings.contains(&crate::name!("monument"))
                    && Self::backbone_try_buy_building(g, pid, cid, "monument")
                {
                    bought_this_round = true;
                    bought_any = true;
                    break;
                }
            }
            if bought_this_round {
                continue;
            }

            // 5. After science suppression lifts, buy Library / University in
            // the lowest-production Campus city.
            if g.turn >= cfg.suppress_science_until_turn {
                for bldg in ["library", "university", "research_lab"] {
                    for &cid in &city_ids {
                        if Self::backbone_try_buy_building(g, pid, cid, bldg) {
                            bought_this_round = true;
                            bought_any = true;
                            break;
                        }
                    }
                    if bought_this_round {
                        break;
                    }
                }
                if bought_this_round {
                    continue;
                }
            }

            // 6. Buy an expansion Settler if within window & cap and no Market/Trader
            // is immediately waiting on gold.
            let total_cities_and_settlers = city_ids.len() + counts.settlers;
            if g.turn < cfg.stop_settlers_turn && total_cities_and_settlers < cfg.max_cities {
                let mut scities = city_ids.clone();
                scities.sort_by_shared(|a, b| {
                    g.cities[b].pop.cmp(&g.cities[a].pop).then_with(|| a.cmp(b))
                });
                for cid in scities {
                    if g.cities[&cid].pop >= 2
                        && Self::backbone_try_buy_unit(g, pid, cid, "settler")
                    {
                        bought_this_round = true;
                        bought_any = true;
                        break;
                    }
                }
                if bought_this_round {
                    continue;
                }
            }

            // 7. Granary in a housing-bound low-prod city.
            for &cid in &city_ids {
                let city = &g.cities[&cid];
                if !city.buildings.contains(&crate::name!("granary"))
                    && city.pop as f64 + 1.0 >= g.city_housing(city)
                    && Self::backbone_try_buy_building(g, pid, cid, "granary")
                {
                    bought_this_round = true;
                    bought_any = true;
                    break;
                }
            }

            if !bought_this_round {
                break;
            }
        }
        bought_any
    }

    /// Hook 12 (Production): fill empty queues according to the owner's
    /// backbone build order. Never churns an already-committed queue.
    pub(super) fn backbone_production(
        &mut self,
        g: &mut Game,
        pid: usize,
        plan: &StrategicPlan,
    ) {
        let Some(cfg) = self.backbone.clone() else {
            return;
        };
        // Once backbone owns production, mark BasicAi's 4-build opening book
        // complete so its Warrior/Slinger book never overrides our opener.
        self.base.book_pos = 4;

        let at_war = g.players.iter().any(|p| {
            p.id != pid && p.alive && !p.is_minor && !p.is_barbarian && g.is_at_war(pid, p.id)
        });
        let city_ids = g.player_city_ids(pid);
        let mut counts = self.counts(g, pid);
        let has_feudalism = g.players[pid].civics.contains(&crate::name!("feudalism"));
        let has_currency = g.players[pid].techs.contains(&crate::name!("currency"));

        for &cid in &city_ids {
            if !g.cities[&cid].queue.is_empty() {
                continue;
            }
            // Yield to normal defense logic if at war or threatened by barbarians.
            let barb_alarm = self.base.barbarian_tactics_enabled()
                && self.base.barbarian_defense_gap(g, pid, cid) > 0;
            if at_war || plan.threatened_city == Some(cid) || barb_alarm {
                continue;
            }

            let is_capital = g.cities[&cid].is_capital;
            let city_pop = g.cities[&cid].pop;
            let total_cities_and_settlers = city_ids.len() + counts.settlers;
            let want_more_cities =
                g.turn < cfg.stop_settlers_turn && total_cities_and_settlers < cfg.max_cities;
            let open_trade_slot = (g.active_routes(pid) + counts.traders as i64) < g.trade_capacity(pid)
                && self.trade_route_opportunity_count(g, pid) > 0;
            let has_ch = g.city_has_district_family(&g.cities[&cid], crate::name!("commercial_hub"));
            let has_market = g.cities[&cid].buildings.contains(&crate::name!("market"));
            let has_campus = g.city_has_district_family(&g.cities[&cid], crate::name!("campus"));
            let has_plaza_here =
                g.city_has_district_family(&g.cities[&cid], crate::name!("government_plaza"));
            let empire_has_plaza = Self::backbone_district_count(g, pid, "government_plaza") > 0;
            let empire_ch = Self::backbone_district_count(g, pid, "commercial_hub");
            let empire_iz = Self::backbone_district_count(g, pid, "industrial_zone");
            let empire_ts = Self::backbone_district_count(g, pid, "theater_square");
            let empire_wonders: usize = city_ids
                .iter()
                .map(|c| {
                    g.cities[c].wonders.len()
                        + usize::from(matches!(g.cities[c].queue.first(), Some(Item::Wonder { .. })))
                })
                .sum();
            let has_monument = g.cities[&cid].buildings.contains(&crate::name!("monument"));
            let has_granary = g.cities[&cid].buildings.contains(&crate::name!("granary"));
            let housing_bound = city_pop as f64 + 1.0 >= g.city_housing(&g.cities[&cid]);

            let mut pick: Option<Item> = None;

            if is_capital {
                // --- CAPITAL OPENER: scout -> scout -> settler -> settler -> trader ---
                if self.backbone_state.opening_scouts_started < cfg.opening_scouts {
                    let scout = Item::Unit {
                        unit: crate::name!("scout"),
                    };
                    if g.can_produce(pid, cid, &scout) {
                        self.backbone_state.opening_scouts_started += 1;
                        pick = Some(scout);
                    }
                } else if self.backbone_state.opening_settlers_started < cfg.opening_settlers {
                    let settler = Item::Unit {
                        unit: crate::name!("settler"),
                    };
                    if g.can_produce(pid, cid, &settler) {
                        self.backbone_state.opening_settlers_started += 1;
                        pick = Some(settler);
                    } else if !has_monument {
                        let mon = Item::Building {
                            building: crate::name!("monument"),
                        };
                        if g.can_produce(pid, cid, &mon) {
                            pick = Some(mon);
                        }
                    }
                } else if cfg.opening_trader_after_settlers
                    && !self.backbone_state.opening_trader_started
                    && open_trade_slot
                {
                    let trader = Item::Unit {
                        unit: crate::name!("trader"),
                    };
                    if g.can_produce(pid, cid, &trader) {
                        self.backbone_state.opening_trader_started = true;
                        pick = Some(trader);
                    }
                }

                // --- CAPITAL POST-OPENER ---
                if pick.is_none() && !has_monument && !has_feudalism {
                    let mon = Item::Building {
                        building: crate::name!("monument"),
                    };
                    if g.can_produce(pid, cid, &mon) {
                        pick = Some(mon);
                    }
                }
                // B4: Allow one cheap Ancient wonder in the capital before the Classical
                // era closes to secure +4 Era Score for a Classical Golden Age.
                if pick.is_none()
                    && cfg.ancient_era_score_push
                    && g.world_era == 0
                    && g.turn >= 16
                    && city_ids.len() >= 2
                    && empire_wonders == 0
                {
                    pick = self.backbone_ancient_wonder_item(g, pid, cid, 12.0);
                }
                // B2: Interleaved settlers in capital come ahead of Plaza, Market, and Trader.
                if pick.is_none() && cfg.interleave_settlers && want_more_cities && counts.settlers < 4
                {
                    let settler = Item::Unit {
                        unit: crate::name!("settler"),
                    };
                    if g.can_produce(pid, cid, &settler) {
                        pick = Some(settler);
                    }
                }
                // B6: When capital campus is not gated on CH+Market, allow early
                // capital Campus + Library once suppression lifts.
                if pick.is_none()
                    && !cfg.capital_campus_after_ch
                    && g.turn >= cfg.suppress_science_until_turn
                {
                    if !has_campus {
                        pick = self.backbone_best_district_item(g, pid, cid, "campus");
                    } else if !g.cities[&cid].buildings.contains(&crate::name!("library")) {
                        let lib = Item::Building {
                            building: crate::name!("library"),
                        };
                        if g.can_produce(pid, cid, &lib) {
                            pick = Some(lib);
                        }
                    }
                }
                if pick.is_none() {
                    // 1. Commercial Hub -> Market immediately as soon as Currency is in.
                    if !has_ch {
                        pick = self.backbone_best_district_item(g, pid, cid, "commercial_hub");
                    } else if !has_market {
                        let market = Item::Building {
                            building: crate::name!("market"),
                        };
                        if g.can_produce(pid, cid, &market) {
                            pick = Some(market);
                        }
                    }
                }
                if pick.is_none() {
                    // 2. Government Plaza -> Audience Chamber in capital.
                    if !empire_has_plaza {
                        pick = self.backbone_best_district_item(g, pid, cid, "government_plaza");
                    } else if has_plaza_here {
                        let bldg = Item::Building {
                            building: Name::new(cfg.plaza_building),
                        };
                        if g.can_produce(pid, cid, &bldg) {
                            pick = Some(bldg);
                        }
                    }
                }
                if pick.is_none() && open_trade_slot {
                    let trader = Item::Unit {
                        unit: crate::name!("trader"),
                    };
                    if g.can_produce(pid, cid, &trader) {
                        pick = Some(trader);
                    }
                }
                // 3. Capital expansion Settlers (non-interleaved order).
                if pick.is_none() && want_more_cities && counts.settlers < 4 {
                    let settler = Item::Unit {
                        unit: crate::name!("settler"),
                    };
                    if g.can_produce(pid, cid, &settler) {
                        pick = Some(settler);
                    }
                }
                // 5. Feudalism builder wave or mid-economy builder floor.
                if pick.is_none() {
                    let target_b = if has_feudalism && cfg.feudalism_builder_push {
                        cfg.feudalism_target_builders
                    } else if g.turn >= cfg.mid_economy_turn {
                        cfg.mid_target_builders
                    } else {
                        0
                    };
                    if counts.builders < target_b && BasicAi::has_builder_work(g, pid) {
                        let builder = Item::Unit {
                            unit: crate::name!("builder"),
                        };
                        if g.can_produce(pid, cid, &builder) {
                            pick = Some(builder);
                        }
                    }
                }
                // 6. Campus -> Library -> University -> Research Lab after CH+Market & suppression turn.
                if pick.is_none()
                    && g.turn >= cfg.suppress_science_until_turn
                    && (!cfg.capital_campus_after_ch || (has_ch && has_market))
                {
                    if !has_campus {
                        pick = self.backbone_best_district_item(g, pid, cid, "campus");
                    } else {
                        for bldg in ["library", "university", "research_lab"] {
                            let item = Item::Building {
                                building: Name::new(bldg),
                            };
                            if g.can_produce(pid, cid, &item) {
                                pick = Some(item);
                                break;
                            }
                        }
                    }
                }
                // 7. Capital Industrial Zone -> Workshop -> Factory (after Apprenticeship).
                if pick.is_none() {
                    let has_iz = g.city_has_district_family(&g.cities[&cid], crate::name!("industrial_zone"));
                    if !has_iz && empire_iz < cfg.max_industrial_zones {
                        pick = self.backbone_best_district_item(g, pid, cid, "industrial_zone");
                    } else if has_iz {
                        for bldg in ["workshop", "factory", "coal_power_plant"] {
                            let item = Item::Building {
                                building: Name::new(bldg),
                            };
                            if g.can_produce(pid, cid, &item) {
                                pick = Some(item);
                                break;
                            }
                        }
                    }
                }
                // 8. Capital Bank (allowed in capital only).
                if pick.is_none() && has_market {
                    let bank = Item::Building {
                        building: crate::name!("bank"),
                    };
                    if g.can_produce(pid, cid, &bank) {
                        pick = Some(bank);
                    }
                }
                // 9. Granary when housing-bound.
                if pick.is_none() && !has_granary && housing_bound {
                    let granary = Item::Building {
                        building: crate::name!("granary"),
                    };
                    if g.can_produce(pid, cid, &granary) {
                        pick = Some(granary);
                    }
                }
                // 10. Affordable target wonders (from mid_economy_turn onward).
                if pick.is_none() && g.turn >= cfg.mid_economy_turn {
                    pick = self.backbone_best_wonder_item(g, pid, cid, 12.0);
                }
                // 11. Capital Theater Square (capital builds every district it can).
                if pick.is_none() && g.turn >= cfg.suppress_science_until_turn {
                    let has_ts = g.city_has_district_family(&g.cities[&cid], crate::name!("theater_square"));
                    if !has_ts && empire_ts < cfg.max_theater_squares {
                        pick = self.backbone_best_district_item(g, pid, cid, "theater_square");
                    } else if has_ts {
                        for bldg in ["amphitheater", "archaeological_museum", "art_museum", "broadcast_center"] {
                            let item = Item::Building {
                                building: Name::new(bldg),
                            };
                            if g.can_produce(pid, cid, &item) {
                                pick = Some(item);
                                break;
                            }
                        }
                    }
                }
            } else {
                // --- NON-CAPITAL CITIES ---
                // 1. Monument first before Feudalism in cities lacking one (30 prod = +2 cul/t;
                //    critical for non-Rome civs to hit PP & Feudalism by T45-48!).
                if !has_monument && !has_feudalism {
                    let mon = Item::Building {
                        building: crate::name!("monument"),
                    };
                    if g.can_produce(pid, cid, &mon) {
                        pick = Some(mon);
                    }
                }
                // 2. Before Currency: 2nd/3rd city builds Builder (if none) or Settler.
                if pick.is_none() && !has_currency {
                    if counts.builders == 0 && BasicAi::has_builder_work(g, pid) {
                        let builder = Item::Unit {
                            unit: crate::name!("builder"),
                        };
                        if g.can_produce(pid, cid, &builder) {
                            pick = Some(builder);
                        }
                    }
                    if pick.is_none() && want_more_cities && counts.settlers < 3 {
                        let settler = Item::Unit {
                            unit: crate::name!("settler"),
                        };
                        if g.can_produce(pid, cid, &settler) {
                            pick = Some(settler);
                        }
                    }
                }

                // 3. Commercial Hub (under B2, cap CH-first to `max_early_ch_cities`
                //    until `early_ch_cap_until_turn`, and put Settlers ahead of Market/Trader).
                let early_ch_capped = cfg.interleave_settlers
                    && want_more_cities
                    && g.turn < cfg.early_ch_cap_until_turn
                    && empire_ch >= cfg.max_early_ch_cities;
                if pick.is_none() && !has_ch && !early_ch_capped {
                    pick = self.backbone_best_district_item(g, pid, cid, "commercial_hub");
                }
                // 3b (B2): Interleaved expansion Settlers ahead of Market, Trader, and
                //          (when early_ch_capped) extra Commercial Hubs in pop>=2 cities.
                if pick.is_none()
                    && cfg.interleave_settlers
                    && want_more_cities
                    && city_pop >= 2
                    && counts.settlers < 4
                {
                    let settler = Item::Unit {
                        unit: crate::name!("settler"),
                    };
                    if g.can_produce(pid, cid, &settler) {
                        pick = Some(settler);
                    }
                }
                if pick.is_none() && !has_ch {
                    pick = self.backbone_best_district_item(g, pid, cid, "commercial_hub");
                }
                // 4. Market once CH stands.
                if pick.is_none() && has_ch && !has_market {
                    let market = Item::Building {
                        building: crate::name!("market"),
                    };
                    if g.can_produce(pid, cid, &market) {
                        pick = Some(market);
                    }
                }
                // 5. Trader for any open trade route slot.
                if pick.is_none() && open_trade_slot {
                    let trader = Item::Unit {
                        unit: crate::name!("trader"),
                    };
                    if g.can_produce(pid, cid, &trader) {
                        pick = Some(trader);
                    }
                }
                // 6. Expansion Settlers in pop>=2 cities before stop_settlers_turn
                //    so empire reaches 10-11 cities by T55-60.
                if pick.is_none() && want_more_cities && city_pop >= 2 && counts.settlers < 4 {
                    let settler = Item::Unit {
                        unit: crate::name!("settler"),
                    };
                    if g.can_produce(pid, cid, &settler) {
                        pick = Some(settler);
                    }
                }
                // 7. Feudalism builder wave (spam builders & chop/mine everything!)
                //    or mid-economy builder target (2-3 builders from ~T30).
                if pick.is_none() {
                    let target_b = if has_feudalism && cfg.feudalism_builder_push {
                        cfg.feudalism_target_builders
                    } else if g.turn >= cfg.mid_economy_turn {
                        cfg.mid_target_builders
                    } else {
                        1
                    };
                    if counts.builders < target_b && BasicAi::has_builder_work(g, pid) {
                        let builder = Item::Unit {
                            unit: crate::name!("builder"),
                        };
                        if g.can_produce(pid, cid, &builder) {
                            pick = Some(builder);
                        }
                    }
                }
                // 8. Campus -> Library -> University -> Research Lab (high priority
                //    in every city after CH + Market).
                if pick.is_none()
                    && g.turn >= cfg.suppress_science_until_turn
                    && (!cfg.campus_after_commercial_hub || (has_ch && has_market))
                {
                    if !has_campus {
                        pick = self.backbone_best_district_item(g, pid, cid, "campus");
                    } else {
                        for bldg in ["library", "university", "research_lab"] {
                            let item = Item::Building {
                                building: Name::new(bldg),
                            };
                            if g.can_produce(pid, cid, &item) {
                                pick = Some(item);
                                break;
                            }
                        }
                    }
                }
                // 9. Monument & Granary (housing-bound).
                if pick.is_none() && !has_monument {
                    let mon = Item::Building {
                        building: crate::name!("monument"),
                    };
                    if g.can_produce(pid, cid, &mon) {
                        pick = Some(mon);
                    }
                }
                if pick.is_none() && !has_granary && housing_bound {
                    let granary = Item::Building {
                        building: crate::name!("granary"),
                    };
                    if g.can_produce(pid, cid, &granary) {
                        pick = Some(granary);
                    }
                }
                // 10. Industrial Zone in large cities (capped at max_industrial_zones).
                if pick.is_none() {
                    let has_iz = g.city_has_district_family(&g.cities[&cid], crate::name!("industrial_zone"));
                    if !has_iz
                        && city_pop >= cfg.industrial_zone_min_pop
                        && empire_iz < cfg.max_industrial_zones
                    {
                        pick = self.backbone_best_district_item(g, pid, cid, "industrial_zone");
                    } else if has_iz {
                        for bldg in ["workshop", "factory", "coal_power_plant"] {
                            let item = Item::Building {
                                building: Name::new(bldg),
                            };
                            if g.can_produce(pid, cid, &item) {
                                pick = Some(item);
                                break;
                            }
                        }
                    }
                }
                // 11. Theater Square (capped at max_theater_squares empire-wide).
                if pick.is_none() && g.turn >= cfg.suppress_science_until_turn {
                    let has_ts = g.city_has_district_family(&g.cities[&cid], crate::name!("theater_square"));
                    if !has_ts && empire_ts < cfg.max_theater_squares {
                        pick = self.backbone_best_district_item(g, pid, cid, "theater_square");
                    } else if has_ts {
                        for bldg in ["amphitheater", "archaeological_museum", "art_museum", "broadcast_center"] {
                            let item = Item::Building {
                                building: Name::new(bldg),
                            };
                            if g.can_produce(pid, cid, &item) {
                                pick = Some(item);
                                break;
                            }
                        }
                    }
                }
                // 12. Affordable target wonders (from mid_economy_turn onward).
                if pick.is_none() && g.turn >= cfg.mid_economy_turn {
                    pick = self.backbone_best_wonder_item(g, pid, cid, 10.0);
                }
                // 13. Clean peacetime fallback: Campus Research Grants or Water Mill
                //     so idle backbone cities don't fall through to Banks or Walls.
                if pick.is_none() {
                    for item in [
                        Item::Building {
                            building: crate::name!("water_mill"),
                        },
                        Item::Project {
                            project: crate::name!("campus_research_grants"),
                        },
                        Item::Project {
                            project: crate::name!("commercial_hub_investment"),
                        },
                    ] {
                        if g.can_produce(pid, cid, &item) {
                            pick = Some(item);
                            break;
                        }
                    }
                }
            }

            if let Some(item) = pick {
                if g.apply(
                    pid,
                    &Action::Produce {
                        city: cid,
                        item: item.clone(),
                    },
                )
                .is_ok()
                {
                    counts.add_item(g, &item);
                    self.clear_idle_production_streak(cid);
                }
            }
        }
    }

    /// Hook 13 (Production scorer vetoes): enforces district caps, bank-only-in-capital,
    /// early campus suppression, settler stop-turn, and peacetime no-walls for
    /// any city that falls through to `advanced_production`.
    pub(super) fn backbone_vetoes_item(
        &self,
        g: &Game,
        pid: usize,
        cid: u32,
        item: &Item,
        counts: &EmpireCounts,
        active_major_war: bool,
        threatened: bool,
    ) -> bool {
        let Some(cfg) = self.backbone.as_ref() else {
            return false;
        };
        let city = &g.cities[&cid];
        let n_cities = g.player_city_ids(pid).len();
        match item {
            Item::Unit { unit } if unit == "settler" => {
                g.turn >= cfg.stop_settlers_turn || n_cities + counts.settlers >= cfg.max_cities
            }
            Item::District { district, .. } => {
                let fam = g.district_family(*district);
                if g.turn < cfg.suppress_science_until_turn
                    && (fam == "campus" || fam == "theater_square")
                {
                    return true;
                }
                if fam == "theater_square"
                    && Self::backbone_district_count(g, pid, "theater_square")
                        >= cfg.max_theater_squares
                {
                    return true;
                }
                if fam == "industrial_zone"
                    && (Self::backbone_district_count(g, pid, "industrial_zone")
                        >= cfg.max_industrial_zones
                        || (!city.is_capital && city.pop < cfg.industrial_zone_min_pop))
                {
                    return true;
                }
                false
            }
            Item::Building { building } => {
                if cfg.bank_only_in_capital && !city.is_capital && building == "bank" {
                    return true;
                }
                if cfg.greedy_peace_no_walls
                    && !active_major_war
                    && !threatened
                    && matches!(
                        building.as_str(),
                        "walls" | "medieval_walls" | "renaissance_walls"
                    )
                {
                    return true;
                }
                false
            }
            Item::Unit { unit }
                if cfg.greedy_peace_no_walls
                    && !active_major_war
                    && !threatened
                    && g.rules.units[*unit].class == "military"
                    && g.rules.units[*unit].promotion_class != "recon"
                    && counts.military >= 1 =>
            {
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Game, GameOptions};

    fn test_game(seed: u64) -> Game {
        let mut opts = GameOptions::new(2, 44, 26, seed, 120, 2);
        opts.barbarians = false;
        opts.speed = "online".to_string();
        Game::new_with(opts)
    }

    #[test]
    fn backbone_research_and_civic_beelines_follow_config() {
        let mut g = test_game(101);
        let mut ai = AdvancedAi::with_backbone(BackboneConfig::default());
        assert_eq!(ai.backbone_tech_goal(&g, 0), Some("pottery"));
        assert_eq!(ai.backbone_civic_goal(&g, 0), Some("code_of_laws"));

        g.players[0].techs.insert(crate::name!("pottery"));
        assert_eq!(ai.backbone_tech_goal(&g, 0), Some("writing"));
        g.players[0].techs.insert(crate::name!("writing"));
        assert_eq!(ai.backbone_tech_goal(&g, 0), Some("currency"));

        g.players[0].civics.insert(crate::name!("code_of_laws"));
        assert_eq!(ai.backbone_civic_goal(&g, 0), Some("early_empire"));

        // Run a turn and verify it selects pottery and code_of_laws on fresh start.
        let mut g2 = test_game(102);
        ai.take_turn(&mut g2, 0);
        assert_eq!(g2.players[0].research.as_deref(), Some("pottery"));
        assert_eq!(g2.players[0].civic.as_deref(), Some("code_of_laws"));
    }

    #[test]
    fn backbone_government_and_governor_plan_follow_config() {
        let mut g = test_game(103);
        let mut ai = AdvancedAi::with_backbone(BackboneConfig::default());
        ai.take_turn(&mut g, 0);
        assert_eq!(g.player_city_ids(0).len(), 1);
        let cap = g.player_city_ids(0)[0];

        // Unlock Political Philosophy -> Classical Republic.
        g.players[0].civics.insert(crate::name!("political_philosophy"));
        let gov = ai.backbone_government_choice(&g, 0, Some("oligarchy".to_string()));
        assert_eq!(gov.as_deref(), Some("classical_republic"));

        // Unlock Divine Right -> Monarchy.
        g.players[0].civics.insert(crate::name!("divine_right"));
        let gov2 = ai.backbone_government_choice(&g, 0, Some("classical_republic".to_string()));
        assert_eq!(gov2.as_deref(), Some("monarchy"));

        // Unlock Early Empire + State Workforce -> 2 governor titles -> Magnus in capital with surplus_logistics.
        g.current = 0;
        g.players[0].civics.insert(crate::name!("early_empire"));
        g.players[0].civics.insert(crate::name!("state_workforce"));
        let plan = ai.assess(&g, 0);
        ai.backbone_strategic_governors(&mut g, 0, &plan);
        let magnus = g.players[0]
            .governor_roster
            .get(&crate::name!("magnus"))
            .expect("magnus appointed first");
        assert_eq!(magnus.city, Some(cap));
        assert!(
            magnus.promotions.contains("surplus_logistics"),
            "surplus_logistics taken first"
        );
    }

    #[test]
    fn backbone_dedications_prefer_pen_brush_then_free_inquiry() {
        let mut g = test_game(104);
        let mut ai = AdvancedAi::with_backbone(BackboneConfig::default());
        ai.take_turn(&mut g, 0);
        g.current = 0;

        // First Golden Age (Classical era = 1): pen_brush_and_voice.
        g.world_era = 1;
        g.players[0].age = "golden".to_string();
        g.players[0].dedication_choices = 1;
        g.players[0].dedications.clear();
        assert!(ai.backbone_choose_dedications(&mut g, 0));
        assert!(g.players[0].dedications.contains("pen_brush_and_voice"));

        // Second Golden Age (Medieval era = 2): free_inquiry.
        g.world_era = 2;
        g.players[0].age = "golden".to_string();
        g.players[0].dedication_choices = 1;
        g.players[0].dedications.clear();
        assert!(ai.backbone_choose_dedications(&mut g, 0));
        assert!(g.players[0].dedications.contains("free_inquiry"));
    }

    #[test]
    fn backbone_b1_normal_classical_then_golden_medieval_picks_free_inquiry() {
        // EraKeyed (default): Normal Classical -> Golden Medieval picks free_inquiry.
        let mut g = test_game(106);
        let mut ai = AdvancedAi::with_backbone(BackboneConfig::default());
        ai.take_turn(&mut g, 0);
        g.current = 0;

        g.world_era = 1;
        g.players[0].age = "normal".to_string();
        g.players[0].dedication_choices = 1;
        g.players[0].dedications.clear();
        assert!(!ai.backbone_choose_dedications(&mut g, 0));

        g.world_era = 2;
        g.players[0].age = "golden".to_string();
        g.players[0].dedication_choices = 1;
        g.players[0].dedications.clear();
        assert!(ai.backbone_choose_dedications(&mut g, 0));
        assert!(
            g.players[0].dedications.contains("free_inquiry"),
            "EraKeyed must pick free_inquiry in a Medieval golden age after Normal Classical"
        );

        // CountKeyed: Normal Classical -> Golden Medieval treats it as first golden age.
        let mut cfg_count = BackboneConfig::default();
        cfg_count.dedication_key_mode = DedicationKeyMode::CountKeyed;
        let mut g2 = test_game(106);
        let mut ai2 = AdvancedAi::with_backbone(cfg_count);
        ai2.take_turn(&mut g2, 0);
        g2.current = 0;

        g2.world_era = 2;
        g2.players[0].age = "golden".to_string();
        g2.players[0].dedication_choices = 1;
        g2.players[0].dedications.clear();
        assert!(ai2.backbone_choose_dedications(&mut g2, 0));
        assert!(g2.players[0].dedications.contains("pen_brush_and_voice"));
    }

    #[test]
    fn backbone_b3_default_base_config_has_no_moksha_and_bbg_keeps_moksha() {
        let base = BackboneConfig::default();
        assert!(
            !base.governor_plan.iter().any(|s| s.governor == "moksha"),
            "base GS governor plan must not spend titles 3-4 on Moksha"
        );
        assert_eq!(base.governor_plan[0].governor, "magnus");
        assert_eq!(base.governor_plan[1].governor, "pingala");
        assert_eq!(base.governor_plan[2].governor, "liang");

        let bbg = BackboneConfig::for_bbg();
        assert_eq!(bbg.governor_plan[1].governor, "moksha");

        // Verify defaults match best measured ablation (B1+B3+B6, B2 off, B4 off).
        assert_eq!(base.dedication_key_mode, DedicationKeyMode::EraKeyed);
        assert!(!base.interleave_settlers);
        assert!(!base.capital_campus_after_ch);
        assert_eq!(base.suppress_science_until_turn, 26);
        assert!(!base.ancient_era_score_push);
    }

    #[test]
    fn backbone_capital_opener_starts_scout_and_respects_vetoes() {
        let mut g = test_game(105);
        let mut ai = AdvancedAi::with_backbone(BackboneConfig::default());
        // Turn 1 founds the capital during unit movement; Turn 2 queues the opening Scout.
        ai.take_turn(&mut g, 0);
        while g.current != 0 {
            let cur = g.current;
            let _ = g.apply(cur, &Action::EndTurn);
        }
        ai.take_turn(&mut g, 0);
        let cap = g.player_city_ids(0)[0];
        assert_eq!(
            g.cities[&cap].queue.first(),
            Some(&Item::Unit {
                unit: crate::name!("scout")
            }),
            "capital starts with a scout"
        );

        let counts = ai.counts(&g, 0);
        let cfg = BackboneConfig::default();
        // Settler vetoed at/after stop_settlers_turn.
        g.turn = cfg.stop_settlers_turn;
        assert!(ai.backbone_vetoes_item(
            &g,
            0,
            cap,
            &Item::Unit {
                unit: crate::name!("settler")
            },
            &counts,
            false,
            false
        ));
        // Campus vetoed before suppress_science_until_turn.
        g.turn = cfg.suppress_science_until_turn.saturating_sub(10);
        let campus_pos = g.cities[&cap].pos;
        assert!(ai.backbone_vetoes_item(
            &g,
            0,
            cap,
            &Item::District {
                district: crate::name!("campus"),
                pos: campus_pos
            },
            &counts,
            false,
            false
        ));
    }
}

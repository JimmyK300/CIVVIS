"""Generate a minimal BBG data overlay (a CIVVIS mod folder) from the game's own compiled rules.

The owner's games run Better Balanced Game 7.5.1 on Gathering Storm. The game
compiles its rules, mods included, into ``DebugGameplay.sqlite``; this tool
compares a COPY of that database with base Gathering Storm (the install's
Base + Expansion1 + Expansion2 data XML) and writes, as CIVVIS JSON overlay
rows, only what (a) BBG changed and (b) CIVVIS models as data:

  units / buildings / wonders / districts / projects   production cost and
                                                        cost progression
  resources                                             food / production yields

Rows that BBG changed but CIVVIS has no entry for are listed in mod.json
(``unmapped``) rather than dropped silently. Engine-level BBG rules that are
not data in CIVVIS (district under-built discount 35%/20%, techs ahead of the
world era +30%, Dark-age base 18, BBCC city-centre yields, Trajan's free
monument gated on Early Empire) are listed in mod.json (``engine_rules``) for
the engine's BBG switch; they are not in these files.

Base rules stay the default: the folder is only used when passed with --mods.

With --logs it also re-runs the production-cost fit of
``civ6_log_rules_check.py`` with the formula over base data + this overlay, so
the overlay can be checked against the formula over the full cache.

  python tools/civ6_bbg_overlay.py --cache COPY_OF_DebugGameplay.sqlite \
      --install CIV6_DIR --out mods/bbg-7.5.1-min [--logs GAME_LOGS]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import civ6_log_rules_check as costs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
YIELDS = {"YIELD_FOOD": "food", "YIELD_PRODUCTION": "production"}
ENGINE_RULES = {
    "district_underbuilt_discount_pct": {"specialty": 35, "government_plaza": 20,
                                         "source": "cache Districts.CostProgressionParam1"},
    "tech_cost_pct_after_world_era": {"value": 30, "source": "BBG sql/Base/base.sql:314"},
    "dark_age_threshold_base": {"value": 18, "source": "BBG sql/XP1/Other_XP1_or_XP2.sql:364"},
    "bbcc_city_centre": {"capital_only": True,
                         "mode": "capital only (BBCC_SETTING 1), yields maximum (BBCC_SETTING_YIELD 2, the "
                                 "OnBCYCityBuiltLegacy hook): the owner's lobby setting, confirmed by the owner",
                         "flat": {"food": 3, "production": 1}, "hills": {"food": 2, "production": 2},
                         "source": "BBG scripts/bbg_script.lua OnBCYCityBuiltLegacy; sql/bbcc/bbcc_configvalues.sql"},
    "trajan_free_building_from": {"civic": "early_empire", "source": "BBG sql/Base/Rome.sql:5"},
    "amenity_bands": {"happy_pct": 8, "ecstatic_pct": 16, "happy_growth_pct": 8, "ecstatic_growth_pct": 16,
                      "displeased_floor": -3, "unrest_pct": -30,
                      "source": "BBG sql/Base/base.sql:370-371, 384-386; cache Happinesses"},
    "amenities_for_free": {"value": 1, "source": "BBG sql/Base/base.sql:132 (CITY_AMENITIES_FOR_FREE; "
                                                 "base GS Expansion2_GlobalParameters.xml:46 sets 0)"},
    "amani_trade_city_yields": {"food": 2, "production": 2,
                                "source": "BBG sql/XP2/Governors.sql (CS_AMANI_GIVES_2_FOOD/PROD_MODIFIER_BBG); "
                                          "scripts/bbg_script.lua Amani_RecalculateCity"},
}


def install_resource_yields(root: Path) -> dict[str, dict[str, int]]:
    """Base GS Resource_YieldChanges (food/production) from the install XML."""
    out: dict[str, dict[str, int]] = {}
    row = re.compile(r'<Row\s+ResourceType="([A-Z_]+)"\s+YieldType="([A-Z_]+)"\s+YieldChange="(-?\d+)"')
    for folder in (root / "Base/Assets/Gameplay/Data", root / "DLC/Expansion1/Data", root / "DLC/Expansion2/Data"):
        for xml in sorted(folder.glob("*.xml")):
            for res, yld, amount in row.findall(xml.read_text(errors="replace")):
                if yld in YIELDS:
                    out.setdefault(res, {})[YIELDS[yld]] = int(amount)
    return out


def cache_resource_yields(cache: Path) -> dict[str, dict[str, int]]:
    con = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    out: dict[str, dict[str, int]] = {}
    for res, yld, amount in con.execute("select ResourceType, YieldType, YieldChange from Resource_YieldChanges"):
        if yld in YIELDS:
            out.setdefault(res, {})[YIELDS[yld]] = int(amount)
    return out


def cost_row(kind: str, spec: tuple[float, str, float]) -> dict:
    cost, model, param = spec
    row: dict = {"cost": int(cost) if float(cost).is_integer() else cost}
    if kind == "unit":
        if model == "COST_PROGRESSION_PREVIOUS_COPIES":
            row.update({"cost_progression_per_copy": int(param), "cost_progression_max_pct": None})
        elif model == "COST_PROGRESSION_GAME_PROGRESS":
            row.update({"cost_progression_max_pct": int(param), "cost_progression_per_copy": None})
    return row


def _norm(spec: tuple[float, str, float]) -> tuple[float, str, float]:
    """The install XML's default model is NO_COST_PROGRESSION, the compiled
    database spells the same default NO_PROGRESSION_MODEL."""
    cost, model, param = spec
    return (cost, "NO_COST_PROGRESSION" if model in ("NO_PROGRESSION_MODEL", "") else model, param)


def generate(cache: Path, install: Path) -> tuple[dict[str, dict], dict]:
    base = costs.ruleset_from_install(install)
    bbg = costs.ruleset_from_cache(cache)
    base.items = {k: _norm(v) for k, v in base.items.items()}
    bbg.items = {k: _norm(v) for k, v in bbg.items.items()}
    files: dict[str, dict] = {k: {} for k in ("units", "buildings", "wonders", "districts", "projects", "resources")}
    applied: dict[str, tuple] = {}
    unmapped, engine_only = [], []
    for game_type in sorted(set(base.items) & set(bbg.items)):
        if base.items[game_type] == bbg.items[game_type]:
            continue
        b, n = base.items[game_type], bbg.items[game_type]
        if game_type.startswith("DISTRICT_") and b[0] == n[0] and b[1] == n[1]:
            engine_only.append(game_type)  # only the under-built discount changed: engine rule
            continue
        mapped = costs.civvis_item(game_type, ROOT / "data")
        if mapped is None:
            unmapped.append(game_type)
            continue
        kind, key = mapped
        files[{"unit": "units", "building": "buildings", "wonder": "wonders",
               "district": "districts", "project": "projects"}[kind]][key] = cost_row(kind, n)
        applied[game_type] = n
    base_y, bbg_y = install_resource_yields(install), cache_resource_yields(cache)
    engine_resources = json.loads((ROOT / "data/resources.json").read_text(encoding="utf-8"))
    not_in_base_parse = []
    for res in sorted(set(base_y) | set(bbg_y)):
        if base_y.get(res, {}) == bbg_y.get(res, {}):
            continue
        key = res.replace("RESOURCE_", "").lower()
        if key not in engine_resources:
            unmapped.append(res)
            continue
        engine_y = {y: v for y, v in engine_resources[key].get("yields", {}).items() if y in YIELDS.values()}
        if res not in base_y:
            # Only Base + Expansion1 + Expansion2 are parsed; a DLC resource is
            # not a BBG change unless the engine's value differs from the cache.
            if engine_y == bbg_y.get(res, {}):
                continue
            not_in_base_parse.append(res)
        yields = dict(engine_resources[key].get("yields", {}))
        for y in YIELDS.values():
            if y in bbg_y.get(res, {}):
                yields[y] = bbg_y[res][y]
            else:
                yields.pop(y, None)
        files["resources"][key] = {"yields": yields}
    # Technology costs and eras (BBG sql/Base/base.sql: The Wheel to Classical
    # at 120, Advanced Ballistics an era earlier at 1370, every tech after
    # the Classical era x1.05): the cache's Technologies against data/techs.json.
    con = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    era_index = {e: i - 1 for e, i in con.execute("select EraType, ChronologyIndex from Eras")}
    engine_techs = json.loads((ROOT / "data/techs.json").read_text(encoding="utf-8"))
    tech_alias = {"the_wheel": "wheel"}
    files["techs"] = {}
    for tech, cost, era in con.execute("select TechnologyType, Cost, EraType from Technologies"):
        key = tech.split("_", 1)[1].lower()
        key = tech_alias.get(key, key)
        spec = engine_techs.get(key)
        if spec is None:
            unmapped.append(tech)
            continue
        if era == "ERA_FUTURE":
            # Future techs carry randomized cost columns the validator ties to
            # the base cost; no replay reaches them.
            continue
        row = {}
        if spec.get("cost") != cost:
            row["cost"] = cost
        if spec.get("era") != era_index[era]:
            row["era"] = era_index[era]
        if row:
            files["techs"][key] = row
    # Pantheons the owner's games took, checked by hand against the cache's
    # BeliefModifiers (food/production only; BBG's gold rows are not modelled):
    # BBG deletes GODDESS_OF_THE_HUNT_CAMP_PRODUCTION (sql/Base/Beliefs.sql:334).
    files["beliefs"] = {"pantheon": {"goddess_of_the_hunt": {
        "note": "BBG: +1 Food from Camps (the +1 Production row is deleted; +2 Gold not modelled)",
        "effects": {"camp_production": None}}}}
    # BBG sql/Base/base.sql:133 ("Free amenity on new city", with
    # CITY_AMENITIES_FOR_FREE): the Palace gives 1 Amenity (base GS
    # Expansion2_Buildings.xml:117-119 raises it to 2).
    files.setdefault("buildings", {}).setdefault("palace", {})["amenity"] = 1
    # BBG sql/XP1/Buildings_XP1_or_XP2.sql:29-38: the Audience Chamber gives
    # cities with a Governor 1 Amenity (GS 2), 3 Housing (GS 4) and +3 Food
    # (GOV_TALL_FOOD_BUFF, new); cache BuildingModifiers for BUILDING_GOV_TALL.
    files["buildings"]["audience_chamber"] = {"effects": {
        "governor_city_amenity": 1, "governor_city_housing": 3, "governor_city_food": 3}}
    # Policy rows the owner's games slot (cache PolicyModifiers, BBG
    # sql/Base/Policies.sql): Caravansaries and Triangular Trade add +1
    # Production to international routes (BBG_CARAVANSARIES_TRADEROUTEPRODUCTION,
    # BBG_TRIANGULAR_TRADE_TRADEROUTEPRODUCTION); Craftsmen is +50% (GS 100%)
    # Industrial Zone adjacency and +2 Production in cities with an Industrial
    # Zone (Policies.sql:409-417, BBG_CRAFTSMEN_FLAT_PROD).
    files["policies"] = {
        "caravansaries": {"effects": {"international_trade_production": 1}},
        "triangular_trade": {"effects": {"international_trade_production": 1}},
        "craftsmen": {"effects": {"industrial_zone_adjacency_pct": 50, "industrial_zone_city_production": 2}},
    }
    # Governor promotions the owner's games took (decoded from the saves), food
    # and production only, checked by hand against the cache's
    # GovernorPromotionModifiers. Promotion keys are the Civ 6 type without
    # GOVERNOR_PROMOTION_ and the governor prefix; BBG_AGRICULTURE_PROMOTION
    # is "agriculture".
    files["governors"] = {
        "magnus": {
            "effects": {"harvest_pct": 40},
            "note": "BBG: Groundbreaker (the level-0 promotion) GROUNDBREAKER_BONUS_HARVEST_YIELDS 40",
            "promotions": {
                "expedition": {"tier": 1, "effects": {"growth_pct": 20, "incoming_trade_food": 1,
                                                      "incoming_trade_production": 1},
                               "note": "BBG: SURPLUS_LOGISTICS_EXTRA_GROWTH 20, SURPLUS_LOGISTICS_TRADE_ROUTE_FOOD 1, "
                                       "BBG_MAGNUS_DOMESTIC_TRADE_ROUTE_PROD 1 (domestic routes ending here)"},
                "surplus_logistics": {"tier": 2, "effects": {"growth_pct": None, "incoming_trade_food": None},
                                      "note": "BBG: +20% production toward units, buildings and districts here "
                                              "(BBG_MAGNUS_ADJUST_*_PRODUCTION): not modelled"}}},
        "liang": {
            "promotions": {
                "agriculture": {"tier": 1, "effects": {"improved_resource_food": 1},
                                "note": "BBG: BBG_LIANG_AGRICULTURE_FOOD_IMPROVED / _CITYCENTER"},
                "zoning_commissioner": {"tier": 2, "effects": {"district_production_pct": None,
                                                               "improved_resource_production": 1},
                                        "note": "BBG: BBG_LIANG_PROD_RESOURCES_IMPROVED / _CITYCENTER"},
                "reinforced_infrastructure": {"tier": 1, "effects": {"floodplain_volcanic_production": 1,
                                                                     "disaster_immunity": 1},
                                              "note": "BBG: BBG_REINFORCED_INFRASTRUCTURE_FLOODPLAINS_PROD / "
                                                      "_VOLCANO_PROD"}}},
    }
    # Improvement yields that hold only on flat plots (BBG_PLANTATION_PROD_FLAT_TILE:
    # MODIFIER_SINGLE_PLOT_ADJUST_PLOT_YIELDS with the subject set BBG_PLOT_IS_FLAT, an
    # inverted REQUIREMENT_PLOT_IS_HILLS), from the cache's ImprovementModifiers.
    flat = con.execute(
        "select im.ImprovementType, ma.Value, mb.Value from ImprovementModifiers im"
        " join Modifiers m on m.ModifierId = im.ModifierId"
        " join ModifierArguments ma on ma.ModifierId = m.ModifierId and ma.Name = 'YieldType'"
        " join ModifierArguments mb on mb.ModifierId = m.ModifierId and mb.Name = 'Amount'"
        " where m.ModifierType = 'MODIFIER_SINGLE_PLOT_ADJUST_PLOT_YIELDS' and m.SubjectRequirementSetId = 'BBG_PLOT_IS_FLAT'"
    ).fetchall()
    for imp, ytype, amount in flat:
        key = imp.replace("IMPROVEMENT_", "").lower()
        y = YIELDS.get(ytype, ytype.replace("YIELD_", "").lower())
        files.setdefault("improvements", {}).setdefault(key, {"flat_yields": {}})["flat_yields"][y] = float(amount)
    meta = {"name": "BBG 7.5.1 minimal (owner replays)",
            "description": "Generated by tools/civ6_bbg_overlay.py from the game's compiled rules: only BBG "
                           "rows the owner's replays need that CIVVIS holds as data. Off unless passed with --mods.",
            "engine_rules": ENGINE_RULES, "unmapped": unmapped, "district_discount_only": engine_only,
            "resources_not_in_base_parse": not_in_base_parse}
    return {k: v for k, v in files.items() if v} | {"mod": meta}, applied


def fit(logs: Path, cache: Path, install: Path, applied: dict[str, tuple]) -> None:
    owners = costs.city_owner_map(cache)
    base = costs.ruleset_from_install(install)
    over = costs.Ruleset("install + overlay + engine discount")
    over.items = dict(base.items)
    over.items.update(applied)
    bbg = costs.ruleset_from_cache(cache)
    bbg.items = {k: _norm(v) for k, v in bbg.items.items()}
    over.items = {k: _norm(v) for k, v in over.items.items()}
    for k, v in bbg.items.items():  # the discount is an engine rule: take Param1 for districts
        if k.startswith("DISTRICT_") and k in over.items and over.items[k][1] == v[1]:
            over.items[k] = (over.items[k][0], v[1], v[2])
    over.techs, over.civics = base.techs, base.civics
    for rules in (bbg, over, base):
        results = costs.check(logs, rules, owners, 50, None)
        print(f"{rules.name}: {sum(r['match'] for r in results)}/{len(results)} logged costs reproduced")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--install", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args(argv)
    files, applied = generate(args.cache, args.install)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (args.out / f"{name}.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print({k: len(v) for k, v in files.items() if k != "mod"}, "unmapped:", files["mod"]["unmapped"])
    if args.logs:
        fit(args.logs, args.cache, args.install, applied)
    return 0


if __name__ == "__main__":
    sys.exit(main())

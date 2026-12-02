"""Check production-cost rules against a real Civilization VI game's own logs.

Reads a copied ``Logs/`` folder (``City_BuildQueue.csv``, ``Player_Stats.csv``)
and one or two rulesets, and asks for every "Production Needed" the game logged:
does a cost formula over this ruleset reproduce it exactly?

Rulesets:
  --cache   a copy of the game's compiled ``DebugGameplay.sqlite`` (whatever mods
            were active when it was written, e.g. BBG), or
  --install the game's install directory; Base + Expansion1 + Expansion2 XML is
            read for the base Gathering Storm values (no mods).

The formula is the one the simulator implements (``Game::item_cost_for`` and
``district_cost_for_placement``), written out here so the two can be compared
row by row:

  NO_COST_PROGRESSION          trunc(Cost * speed%)
  COST_PROGRESSION_PREVIOUS_COPIES  trunc((Cost + Param1 * copies) * speed%)
  COST_PROGRESSION_GAME_PROGRESS    trunc(Cost * (1 + (Param1/100 - 1) * p) * speed%)
  COST_PROGRESSION_NUM_UNDER_AVG_PLUS_TECH
                               trunc(trunc(Cost * (1 + 9 p)) * (1 - d) * speed%)
                               d = Param1/100 when the civ has fewer districts than
                               the average, else 0

with p = max(techs / all techs, civics / all civics) truncated to a whole percent.
``copies`` is not in the logs; it is solved for and checked to be a whole number
that never decreases for the same civilization.

A district's cost is fixed when it is placed, so only the first turn of each
city's run on a district is fitted against that turn's progress.

The logs contain abandoned branches when a save was reloaded (a turn number
that goes backwards). Every CSV is cut to the branch that survived.

Usage:
  python tools/civ6_log_rules_check.py --logs DIR --cache DebugGameplay.sqlite \
      [--install CIV6_DIR] [--speed-pct 50] [--player CIVILIZATION_ROME] [--json OUT]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import sqlite3
import sys
from pathlib import Path


def surviving_rows(path: Path) -> list[list[str]]:
    """Rows of a per-turn CSV with abandoned (reloaded-over) branches removed.

    When the turn goes backwards at row i to turn t, every earlier row whose
    turn is >= t belongs to the branch the player abandoned.
    """
    with path.open(newline="", errors="replace") as handle:
        rows = [[cell.strip() for cell in row] for row in csv.reader(handle)]
    header, body = rows[0], [row for row in rows[1:] if row]
    kept: list[tuple[int, list[str]]] = []
    for row in body:
        try:
            turn = int(row[0])
        except ValueError:
            continue
        if kept and turn < kept[-1][0]:
            kept = [(t, r) for t, r in kept if t < turn]
        kept.append((turn, row))
    return [header] + [row for _, row in kept]


class Ruleset:
    def __init__(self, name: str):
        self.name = name
        self.items: dict[str, tuple[float, str, float]] = {}
        self.techs = 0
        self.civics = 0

    def cost(self, item: str) -> tuple[float, str, float] | None:
        return self.items.get(item)


def ruleset_from_cache(path: Path) -> Ruleset:
    rules = Ruleset(f"cache:{path.name}")
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    for table, key in (("Units", "UnitType"), ("Districts", "DistrictType"),
                       ("Projects", "ProjectType")):
        for row in con.execute(
                f"select {key}, Cost, CostProgressionModel, CostProgressionParam1 from {table}"):
            rules.items[row[0]] = (float(row[1]), row[2] or "NO_COST_PROGRESSION", float(row[3] or 0))
    for name, cost in con.execute("select BuildingType, Cost from Buildings"):
        rules.items[name] = (float(cost), "NO_COST_PROGRESSION", 0.0)
    rules.techs = con.execute("select count(*) from Technologies").fetchone()[0]
    rules.civics = con.execute("select count(*) from Civics").fetchone()[0]
    return rules


ROW = re.compile(r"<Row\s([^>]*?)/?>", re.S)
ATTR = re.compile(r'(\w+)="([^"]*)"')
# <Update><Where .../><Set .../></Update>, or <Set><Cost>180</Cost></Set>
# (Expansion2_Units.xml prices the Pikeman that way).
UPDATE = re.compile(
    r"<Update>\s*<Where\s([^>]*?)/>\s*<Set(?:\s([^>]*?)/>|\s*>(.*?)</Set>)\s*</Update>", re.S)
CHILD = re.compile(r"<(\w+)>([^<]*)</\1>")


def ruleset_from_install(root: Path) -> Ruleset:
    """Base Gathering Storm: Base, then Expansion1, then Expansion2 data XML.

    Only <Row> inserts and <Update><Where/><Set/> rows (attribute or child
    element form) on the cost columns are applied, which is all these tables
    use for costs.
    """
    rules = Ruleset("install:base+xp1+xp2")
    keys = {"UnitType", "DistrictType", "ProjectType", "BuildingType"}
    folders = [root / "Base/Assets/Gameplay/Data", root / "DLC/Expansion1/Data",
               root / "DLC/Expansion2/Data"]
    techs: set[str] = set()
    civics: set[str] = set()
    removed_techs: set[str] = set()
    for folder in folders:
        for xml in sorted(folder.glob("*.xml")):
            text = xml.read_text(errors="replace")
            for match in ROW.finditer(text):
                attrs = dict(ATTR.findall(match.group(1)))
                key = next((k for k in keys if k in attrs), None)
                if key and "Cost" in attrs and "Name" in attrs:
                    rules.items[attrs[key]] = (
                        float(attrs["Cost"]),
                        attrs.get("CostProgressionModel", "NO_COST_PROGRESSION"),
                        float(attrs.get("CostProgressionParam1", 0) or 0),
                    )
                if "TechnologyType" in attrs and "Cost" in attrs and "EraType" in attrs:
                    techs.add(attrs["TechnologyType"])
                if "CivicType" in attrs and "Cost" in attrs and "EraType" in attrs:
                    civics.add(attrs["CivicType"])
            for where, assign, children in UPDATE.findall(text):
                w = dict(ATTR.findall(where))
                s = dict(ATTR.findall(assign)) | dict(CHILD.findall(children))
                key = next((k for k in keys if k in w), None)
                if key and w[key] in rules.items:
                    cost, model, param = rules.items[w[key]]
                    rules.items[w[key]] = (
                        float(s.get("Cost", cost)),
                        s.get("CostProgressionModel", model),
                        float(s.get("CostProgressionParam1", param)),
                    )
    rules.techs = len(techs - removed_techs)
    rules.civics = len(civics)
    return rules


# The progression arithmetic read from the game binary; --fitted keeps the
# earlier fitted float formula for comparison.
BINARY_ARITHMETIC = True


def progress(techs: int, civics: int, rules: Ruleset) -> float:
    ratio = max(techs / rules.techs, civics / rules.civics)
    return math.floor(100 * ratio + 1e-9) / 100


def expected(rules: Ruleset, item: str, speed_pct: int, techs: int, civics: int,
             copies: int = 0, under_average: bool = False) -> float | None:
    spec = rules.cost(item)
    if spec is None:
        return None
    cost, model, param = spec
    p = progress(techs, civics, rules)
    if BINARY_ARITHMETIC:
        # Read from the game binary (binary_rules.md pass 1 section 7): whole
        # numbers truncated at each step, P a whole percent, speed last.
        c, p1, pct = int(round(cost)), int(round(param)), int(round(100 * p))
        if model == "COST_PROGRESSION_PREVIOUS_COPIES":
            c = c + p1 * copies
        elif model == "COST_PROGRESSION_GAME_PROGRESS":
            c = c + ((c * p1 // 100 - c) * pct) // 100
        elif model == "COST_PROGRESSION_NUM_UNDER_AVG_PLUS_TECH":
            if under_average:
                c = (100 - p1) * c // 100
            c = c + ((c * 1000 // 100 - c) * pct) // 100
        return c * speed_pct // 100
    if model == "COST_PROGRESSION_PREVIOUS_COPIES":
        standard = cost + param * copies
    elif model == "COST_PROGRESSION_GAME_PROGRESS":
        standard = cost * (1 + (param / 100 - 1) * p)
    elif model == "COST_PROGRESSION_NUM_UNDER_AVG_PLUS_TECH":
        standard = math.floor(cost * (1 + 9 * p) + 1e-9)
        if under_average:
            standard = math.floor(standard * (1 - param / 100) + 1e-9)
    else:
        standard = cost
    return math.floor(standard * speed_pct / 100 + 1e-9)


def load(logs: Path, rules: Ruleset):
    stats = surviving_rows(logs / "Player_Stats.csv")
    header = stats[0]
    col = {name: i for i, name in enumerate(header)}
    counts: dict[tuple[str, int], tuple[int, int]] = {}
    for row in stats[1:]:
        counts[(row[1], int(row[0]))] = (int(row[col["Techs"]]), int(row[col["Civics"]]))
    queue = surviving_rows(logs / "City_BuildQueue.csv")[1:]
    return counts, queue


def city_owner_map(cache: Path) -> dict[str, str]:
    con = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    owners: dict[str, str] = {}
    for civ, name in con.execute("select CivilizationType, CityName from CityNames"):
        owners.setdefault(name, civ)
    return owners


def check(logs: Path, rules: Ruleset, owners: dict[str, str], speed_pct: int,
          only_player: str | None, lag: int = 0):
    counts, queue = load(logs, rules)
    results = []
    copies_seen: dict[tuple[str, str], int] = {}
    previous_item: dict[str, str] = {}
    for row in queue:
        turn, city, item, need = int(row[0]), row[1], row[3], float(row[5])
        owner = owners.get(city)
        started = previous_item.get(city) != item
        previous_item[city] = item
        if owner is None or (only_player and owner != only_player):
            continue
        if (owner, turn) not in counts:
            continue  # city-states and other players without a Player_Stats row
        spec = rules.cost(item)
        if spec is None or item.startswith("PROJECT_REPAIR"):
            continue
        # A queue row and the Player_Stats row of the same turn are written in
        # the same end-of-turn pass, so a live-priced item (projects, Trader,
        # Spy) pairs with the same turn (measured: every such row reproduces
        # at lag 0, a third fail at lag 1). A district is priced once, when it
        # is placed during its first turn in the queue, with the counts the
        # player started that turn with: the previous turn's row.
        model = spec[1]
        placed = item.startswith("DISTRICT_")
        techs, civics = counts.get((owner, turn - lag - (1 if placed else 0)), (0, 0))
        entry = {"turn": turn, "city": city, "owner": owner, "item": item,
                 "logged": need, "model": model, "techs": techs, "civics": civics}
        if model == "COST_PROGRESSION_PREVIOUS_COPIES":
            standard = need * 100 / speed_pct
            solved = None
            for copies in range(0, 60):
                if expected(rules, item, speed_pct, techs, civics, copies) == need:
                    solved = copies
                    break
            key = (owner, item)
            entry["copies"] = solved
            ok = solved is not None and solved >= copies_seen.get(key, 0)
            if solved is not None:
                copies_seen[key] = max(copies_seen.get(key, 0), solved)
            entry["expected"] = need if ok else expected(rules, item, speed_pct, techs, civics,
                                                         copies_seen.get(key, 0))
            entry["match"] = ok
        elif model == "COST_PROGRESSION_NUM_UNDER_AVG_PLUS_TECH":
            if not started:
                continue  # cost locked at placement
            full = expected(rules, item, speed_pct, techs, civics)
            cut = expected(rules, item, speed_pct, techs, civics, under_average=True)
            entry["expected"] = full
            entry["expected_under_average"] = cut
            entry["match"] = need in (full, cut)
            entry["under_average"] = need == cut and need != full
        elif model == "COST_PROGRESSION_GAME_PROGRESS" and item.startswith("DISTRICT_"):
            if not started:
                continue
            entry["expected"] = expected(rules, item, speed_pct, techs, civics)
            entry["match"] = entry["expected"] == need
        else:
            entry["expected"] = expected(rules, item, speed_pct, techs, civics)
            entry["match"] = entry["expected"] == need
        results.append(entry)
    return results


def summarize(results, label: str) -> dict:
    by_item = collections.defaultdict(lambda: [0, 0, []])
    for entry in results:
        slot = by_item[entry["item"]]
        slot[0] += 1
        if entry["match"]:
            slot[1] += 1
        elif len(slot[2]) < 4:
            slot[2].append((entry["turn"], entry["owner"].replace("CIVILIZATION_", ""),
                            entry["logged"], entry.get("expected"),
                            entry.get("expected_under_average")))
    total = sum(v[0] for v in by_item.values())
    matched = sum(v[1] for v in by_item.values())
    print(f"\n== {label}: {matched}/{total} logged costs reproduced")
    for item in sorted(by_item):
        n, ok, bad = by_item[item]
        flag = "" if n == ok else "  MISMATCH e.g. (turn, civ, logged, expected[, under-avg]) " + str(bad)
        print(f"  {item:45s} {ok:4d}/{n:<4d}{flag}")
    return {"label": label, "total": total, "matched": matched,
            "items": {k: {"rows": v[0], "matched": v[1], "examples": v[2]}
                      for k, v in by_item.items()}}


def civvis_item(game_type: str, data_dir: Path, cache: dict = {}) -> tuple[str, str] | None:
    """(kind, CIVVIS key) for a game type, using the fidelity audit's aliases."""
    if not cache:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import civ6_fidelity  # noqa: E402  (tools/ is not a package)
        cache["fidelity"] = civ6_fidelity
        for kind in ("units", "buildings", "wonders", "districts", "projects"):
            cache[kind] = set(json.loads((data_dir / f"{kind}.json").read_text(encoding="utf-8")))
    fidelity = cache["fidelity"]
    prefixes = {"UNIT_": ["units"], "BUILDING_": ["buildings", "wonders"],
                "DISTRICT_": ["districts"], "PROJECT_": ["projects"]}
    for prefix, kinds in prefixes.items():
        if not game_type.startswith(prefix):
            continue
        name = fidelity.slug(game_type, prefix)
        candidates = [name, fidelity.BUILDING_ALIASES.get(name, name)]
        if prefix == "UNIT_" and "_" in name:
            candidates.append(name.split("_", 1)[1])
        for kind in kinds:
            for candidate in candidates:
                if candidate in cache[kind]:
                    return kind[:-1] if kind != "buildings" else "building", candidate
    return None


def write_fixture(path: Path, logs: Path, base: Ruleset, cache_rules: Ruleset,
                  base_results: list[dict], data_dir: Path, source: str) -> None:
    """Rows a base-rules simulator must reproduce: the item's cost row is the
    same in base Gathering Storm and in the game's (modded) cache, and the
    formula over that data reproduced the logged cost."""
    rows, skipped = [], collections.Counter()
    for entry in base_results:
        item = entry["item"]
        if base.items.get(item) != cache_rules.items.get(item):
            skipped["differs_under_mods"] += 1
            continue
        if not entry["match"]:
            skipped["formula_miss"] += 1
            continue
        mapped = civvis_item(item, data_dir)
        if mapped is None:
            skipped["unmapped:" + item] += 1
            continue
        flat = entry["model"] == "NO_COST_PROGRESSION"
        rows.append({
            "turn": entry["turn"], "civ": entry["owner"], "item": item,
            "kind": mapped[0], "name": mapped[1], "techs": 0 if flat else entry["techs"],
            "civics": 0 if flat else entry["civics"], "copies": entry.get("copies") or 0,
            "under_average": bool(entry.get("under_average")),
            "logged": entry["logged"],
        })
    # One row per distinct pricing input; keep the first turn and civ seen.
    distinct: dict[tuple, dict] = {}
    for row in rows:
        key = (row["kind"], row["name"], row["techs"], row["civics"], row["copies"],
               row["under_average"], row["logged"])
        if key not in distinct:
            distinct[key] = dict(row, observations=0)
        distinct[key]["observations"] += 1
    unique = [distinct[key] for key in sorted(distinct)]
    header = {
        "source": source,
        "speed": "online",
        "note": ("City_BuildQueue 'Production Needed' rows whose cost data is identical in "
                 "base Gathering Storm and the game's compiled ruleset, one per distinct "
                 "pricing input (first turn and civ kept). techs/civics are the counts the "
                 "item was priced with; copies is solved from the cost."),
        "skipped": dict(sorted(skipped.items())),
    }
    lines = ",\n".join("  " + json.dumps(row, sort_keys=True) for row in unique)
    head = json.dumps(header, indent=1)[:-2]
    path.write_text(head + ',\n "rows": [\n' + lines + "\n ]\n}\n", encoding="utf-8")
    print(f"\nwrote {len(unique)} distinct rows ({len(rows)} observations) to {path}; "
          f"skipped {dict(skipped)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True,
                        help="copy of DebugGameplay.sqlite (also used for city names)")
    parser.add_argument("--install", type=Path)
    parser.add_argument("--speed-pct", type=int, default=50)
    parser.add_argument("--player")
    parser.add_argument("--lag", type=int, default=0,
                        help="pair a queue row at turn t with Player_Stats at t - lag")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--fixture", type=Path,
                        help="write the base-rules rows a simulator must reproduce (needs --install)")
    parser.add_argument("--source", default="", help="provenance text stored in the fixture")
    parser.add_argument("--fitted", action="store_true",
                        help="use the earlier fitted float progression instead of the binary's")
    args = parser.parse_args(argv)
    global BINARY_ARITHMETIC
    BINARY_ARITHMETIC = not args.fitted
    owners = city_owner_map(args.cache)
    report = []
    cache_rules = ruleset_from_cache(args.cache)
    results = check(args.logs, cache_rules, owners, args.speed_pct, args.player, args.lag)
    report.append(summarize(results, f"log vs formula over {cache_rules.name}"))
    if args.install:
        base = ruleset_from_install(args.install)
        base_results = check(args.logs, base, owners, args.speed_pct, args.player, args.lag)
        report.append(summarize(base_results, f"log vs formula over {base.name}"))
        diffs = sorted(k for k in set(base.items) & set(cache_rules.items)
                       if base.items[k] != cache_rules.items[k])
        print(f"\n== {len(diffs)} cost rows differ between {base.name} and {cache_rules.name}")
        report.append({"cost_rows_differing": {k: [base.items[k], cache_rules.items[k]] for k in diffs}})
        if args.fixture:
            data_dir = Path(__file__).resolve().parent.parent / "data"
            write_fixture(args.fixture, args.logs, base, cache_rules, base_results, data_dir,
                          args.source)
    if args.json:
        args.json.write_text(json.dumps({"report": report, "rows": results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

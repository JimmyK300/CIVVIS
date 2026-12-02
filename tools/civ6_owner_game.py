"""Turn a real Civilization VI game's own logs (and autosaves) into replay data.

Subcommands:

  actions   per-turn action list of the human player (player 0) from
            ``net_message_debug.log`` + ``AStar_GC.log`` + ``City_BuildQueue.csv``,
            on the surviving branch only (reloads and restarts cut).
  builders  per-turn table of chops, harvests and improvements with plots.
  validate  check a decoded turn-1 map (``civ6_save_map.py --out``) against
            the actions: improvement and founding plots legal, rivers against
            floodplains / founded cities' fresh water / the game's floodable
            river count, the capital's tile yields.
  state     check every autosave's decoded cities against Player_Stats.csv and
            improvements against the builder orders (differential oracle).

Reloads: every per-turn log of a session holds every branch it played. A turn
lower than the previous one is a reload (drop the kept rows from that turn
on); turn 1 after a later turn is a new game (drop everything kept).

Example (the owner's second game):
  python tools/civ6_owner_game.py actions --logs <logs> --out actions.json
  python tools/civ6_owner_game.py validate --logs <logs> --map map01.json \
      --actions actions.json --cache DebugGameplay.sqlite
  python tools/civ6_owner_game.py state --logs <logs> --saves <dir> --cache DebugGameplay.sqlite

Never point --out inside the game's own folders.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import civ6_save_map as save_map  # noqa: E402

HUMAN = 0
# Which game of a multi-game session to keep: None = the last one, else the
# 0-based index of the game (a game starts at the top of a file or where turn 1
# follows a later turn). Set by --game.
GAME_INDEX: int | None = None


# --------------------------------------------------------------------------- logs

def surviving(rows, turn_of, game: int | None = None):
    """The surviving branch of one game (GAME_INDEX unless ``game`` is given)."""
    game = GAME_INDEX if game is None else game
    games, out, last = [], [], 0
    for row in rows:
        turn = turn_of(row)
        if turn is None:
            continue
        if turn < last:
            # City_BuildQueue.csv has no turn-1 rows, so a game starts at
            # turn 1 or 2; a drop to a later turn is a reload.
            if not (turn <= 2 and last >= 4):
                out = [r for r in out if turn_of(r) < turn]
            else:
                games.append(out)
                out = []
        last = turn
        out.append(row)
    games.append(out)
    if game is None:
        return games[-1]
    return games[game] if game < len(games) else []


def read_csv(logs: Path, name: str):
    with open(logs / name, newline="", encoding="utf-8", errors="replace") as handle:
        rows = list(csv.reader(handle))
    header = [h.strip() for h in rows[0]]
    body = [[c.strip() for c in r] for r in rows[1:] if r]

    def turn(row):
        try:
            return int(row[0])
        except ValueError:
            return None
    return header, surviving(body, turn)


def player_stats(logs: Path) -> dict[int, dict[str, dict]]:
    """turn -> civ -> stats (the last row per turn and civ)."""
    header, rows = read_csv(logs, "Player_Stats.csv")
    keys = ["turn", "civ", "cities", "population", "techs", "civics", "land_units", "corps", "armies",
            "naval_units", "tiles_owned", "tiles_improved", "gold_balance", "faith_balance",
            "science", "culture", "gold", "faith", "production", "food"]
    out: dict[int, dict[str, dict]] = collections.defaultdict(dict)
    for row in rows:
        entry = dict(zip(keys, row))
        for key in keys[2:]:
            entry[key] = float(entry[key])
        out[int(row[0])][row[1]] = entry
    return out


def build_queue(logs: Path) -> list[dict]:
    _, rows = read_csv(logs, "City_BuildQueue.csv")
    return [{"turn": int(r[0]), "city": r[1], "added": float(r[2]), "item": r[3],
             "progress": float(r[4]), "needed": float(r[5]), "overflow": float(r[6])} for r in rows]


STAMP = re.compile(r"^\[[^\]]*\]\s*")
UNIT_OP = re.compile(r"UnitOperation: Unit=(\d+), Owner=(\d+).*?eOperation: (UNITOPERATION_[A-Z_]+)")
DEST = re.compile(r"dest: (-?\d+), (-?\d+)")
IMPROVEMENT = re.compile(r"improvement type: -?\d+ \((IMPROVEMENT_[A-Z_]+)\)")
ROUTE = re.compile(r"start: (-?\d+), (-?\d+), end: (-?\d+), (-?\d+)")
PLAYER_OP = re.compile(r"PlayerOperation: ePlayer=(\d+), InsertMode=\d+, ([A-Z_]+)(?:, (.*))?$")
CITY_OP = re.compile(r"City(Operation|Command): ePlayer=(\d+), eCity=(\d+), (?:eOperation|eCommand)=(\S+)")
CIVICS_CMD = re.compile(r"CivicsCommand: ePlayer=(\d+), eCivicCommandType=([A-Z_]+)")


def net_commands(logs: Path) -> list[dict]:
    """The human player's sent commands on the surviving branch, in order."""
    commands: list[dict] = []
    games: list[list[dict]] = []
    turn = last = 0
    seq = 0
    for raw in open(logs / "net_message_debug.log", encoding="utf-8", errors="replace"):
        line = STAMP.sub("", raw.rstrip("\n"))
        if line.startswith("Game Turn:"):
            turn = int(line.split(":")[1])
            if turn == 1 and last > 1:
                # A new game: keep the finished one for --game.
                games.append(commands)
                commands = []
            elif turn <= last:
                # A turn marker repeated or lower is a reload of that turn's
                # autosave (turn 1: a restart): its earlier commands are void.
                commands = [c for c in commands if c["turn"] < turn]
            last = turn
            continue
        if not line.startswith("GameCore SEND:"):
            continue
        body = line[len("GameCore SEND: "):]
        seq += 1
        command = None
        if m := UNIT_OP.search(body):
            if int(m.group(2)) != HUMAN:
                continue
            op = m.group(3).replace("UNITOPERATION_", "")
            command = {"kind": "unit", "op": op, "unit": int(m.group(1))}
            if d := DEST.search(body):
                command["dest"] = [int(d.group(1)), int(d.group(2))]
            if i := IMPROVEMENT.search(body):
                command["improvement"] = i.group(1)
            if r := ROUTE.search(body):
                command["start"] = [int(r.group(1)), int(r.group(2))]
                command["end"] = [int(r.group(3)), int(r.group(4))]
        elif m := PLAYER_OP.search(body):
            if int(m.group(1)) != HUMAN or m.group(2) == "EXECUTE_SCRIPT":
                continue
            args = [a.strip() for a in (m.group(3) or "").split(",") if a.strip()]
            command = {"kind": "player", "op": m.group(2), "args": args}
        elif m := CITY_OP.search(body):
            if int(m.group(2)) != HUMAN:
                continue
            command = {"kind": "city_" + m.group(1).lower(), "city": int(m.group(3)), "code": m.group(4)}
        elif m := CIVICS_CMD.search(body):
            if int(m.group(1)) != HUMAN:
                continue
            command = {"kind": "civics", "op": m.group(2)}
        elif body.startswith("UnitCommand"):
            command = {"kind": "unit_command", "text": body}
        if command is not None:
            command["turn"] = turn
            command["seq"] = seq
            commands.append(command)
    games.append(commands)
    if GAME_INDEX is not None:
        commands = games[GAME_INDEX] if GAME_INDEX < len(games) else []
    # The game sends some commands twice (SEND then a repeat with the same
    # payload, e.g. FOUND_CITY); drop exact back-to-back repeats.
    out = []
    for c in commands:
        key = {k: v for k, v in c.items() if k != "seq"}
        if out and {k: v for k, v in out[-1].items() if k != "seq"} == key:
            continue
        out.append(c)
    return out


ASTAR = re.compile(r"^(\d+), ([^,]+), ([A-Z_0-9]+) \((\d+)\), (-?\d+), (-?\d+), (-?\d+), (-?\d+)")


def astar_positions(logs: Path, civ: str = "CIVILIZATION_ROME") -> list[dict]:
    """Human-player unit path queries: turn, unit id/type, from and to."""
    rows = []
    for raw in open(logs / "AStar_GC.log", encoding="utf-8", errors="replace"):
        m = ASTAR.match(raw.strip())
        if not m:
            continue
        rows.append({"turn": int(m.group(1)), "player": m.group(2), "type": m.group(3),
                     "unit": int(m.group(4)), "from": [int(m.group(5)), int(m.group(6))],
                     "to": [int(m.group(7)), int(m.group(8))]})
    human = "LOC_" + civ + "_NAME"
    rows = surviving([r for r in rows if r["player"] == human], lambda r: r["turn"])
    # A restarted game also starts at turn 1, so the turn does not drop: a
    # human unit seen at turn 1 more than two plots from where it was last
    # seen marks a new game; keep only the last one.
    start, last = 0, {}
    for i, r in enumerate(rows):
        if r["turn"] == 1 and r["unit"] in last:
            px, py = last[r["unit"]]
            if abs(px - r["from"][0]) + abs(py - r["from"][1]) > 2:
                start, last = i, {}
        last[r["unit"]] = r["to"] if r["to"][0] != -9999 else r["from"]
    return rows[start:]


def unit_positions(commands: list[dict], astar: list[dict]) -> dict:
    """Best estimate of each human unit's plot when each command was sent.

    Per unit and turn: the first AStar 'from' that turn is where the unit
    stood when the turn's first order was given; a MOVE_TO earlier in the same
    turn moves it to the destination when a later AStar row of that unit in
    the same turn starts there (else the position is marked uncertain).
    """
    by_unit_turn = collections.defaultdict(list)
    for row in astar:
        by_unit_turn[(row["unit"], row["turn"])].append(row)
    types = {row["unit"]: row["type"] for row in astar}
    last_known: dict[int, list[int]] = {}
    for row in astar:
        last_known.setdefault(row["unit"], row["from"])
    positions = {}
    current: dict[int, tuple[list[int], bool]] = {}
    turn_seen: dict[int, int] = {}
    for c in commands:
        if c["kind"] != "unit":
            continue
        unit, turn = c["unit"], c["turn"]
        if turn_seen.get(unit) != turn:
            turn_seen[unit] = turn
            rows = by_unit_turn.get((unit, turn))
            if rows:
                current[unit] = (rows[0]["from"], True)
            else:
                prior = [r for (u, t), rs in by_unit_turn.items() if u == unit and t < turn for r in rs]
                if prior:
                    last = max(prior, key=lambda r: r["turn"])
                    current[unit] = (last["to"] if last["to"][0] != -9999 else last["from"], False)
                elif unit in current:
                    current[unit] = (current[unit][0], False)
        positions[c["seq"]] = current.get(unit, (None, False))
        if c["op"] == "MOVE_TO" and "dest" in c:
            rows = by_unit_turn.get((unit, turn), [])
            reached = any(r["from"] == c["dest"] for r in rows)
            current[unit] = (c["dest"], reached)
    return {"positions": positions, "types": types}


def actions(logs: Path) -> dict:
    commands = net_commands(logs)
    stats = player_stats(logs)
    human_civ = next((civ for civ in stats.get(2, {}) if civ != "CIVILIZATION_FREE_CITIES"), None)
    astar = astar_positions(logs, human_civ)
    located = unit_positions(commands, astar)
    queue = build_queue(logs)
    turns: dict[int, list] = collections.defaultdict(list)
    for c in commands:
        entry = dict(c)
        if c["kind"] == "unit":
            pos, sure = located["positions"].get(c["seq"], (None, False))
            entry["at"] = pos
            entry["at_certain"] = sure
            entry["unit_type"] = located["types"].get(c["unit"])
        turns[c["turn"]].append(entry)
    cities_of_human = sorted({q["city"] for q in queue if q["city"] in human_cities(queue, stats)})
    production = collections.defaultdict(list)
    for q in queue:
        if q["city"] in cities_of_human:
            production[q["turn"]].append(q)
    return {"human_civ": human_civ, "turns": {t: turns[t] for t in sorted(turns)},
            "production": {t: production[t] for t in sorted(production)},
            "human_cities": cities_of_human}


# Rome's full city-name list (the game's CityNames rows for CIVILIZATION_ROME)
# plus two older guesses kept for compatibility.
ROME_NAMES = ("ROME", "OSTIA", "ANTIUM", "CUMAE", "AQUILEIA", "RAVENNA", "PUTEOLI", "ARRETIUM",
              "MEDIOLANUM", "LUGDUNUM", "ARPINUM", "SETIA", "VELITRAE", "DUROCORTORUM", "BRUNDISIUM",
              "CAESARAUGUSTA", "PALMYRA", "HISPALIS", "CAESAREA", "ARTAXATA", "PAPHOS", "SALONAE",
              "EBURACUM", "LAURIACUM", "VERONA", "COLONIA_AGRIPPINA", "NARBO", "TINGI", "SARMIZEGETUSA",
              "SIRMIUM", "POMPEII", "CAPUA", "TARENTUM")


def human_cities(queue: list[dict], stats) -> set[str]:
    """Rome's city names in the build queue (the queue has no owner column)."""
    return {q["city"] for q in queue if q["city"].replace("LOC_CITY_NAME_", "") in ROME_NAMES}


# --------------------------------------------------------------------------- builders

def builder_table(data: dict) -> list[dict]:
    rows = []
    for turn, cmds in data["turns"].items():
        for c in cmds:
            if c["kind"] == "unit" and c["op"] in ("BUILD_IMPROVEMENT", "REMOVE_FEATURE", "HARVEST_RESOURCE", "REPAIR"):
                rows.append({"turn": int(turn), "op": c["op"], "improvement": c.get("improvement"),
                             "unit": c["unit"], "at": c.get("at"), "at_certain": c.get("at_certain")})
    return rows


# --------------------------------------------------------------------------- validation

FRESH_FEATURES = ("FEATURE_OASIS",)
LEGAL_IMPROVEMENT = {
    "IMPROVEMENT_MINE": lambda p: (p["terrain"] or "").endswith("_HILLS") or (p["resource"] or "") in (
        "RESOURCE_COPPER", "RESOURCE_IRON", "RESOURCE_NITER", "RESOURCE_COAL", "RESOURCE_ALUMINUM",
        "RESOURCE_URANIUM", "RESOURCE_DIAMONDS", "RESOURCE_JADE", "RESOURCE_MERCURY", "RESOURCE_SALT",
        "RESOURCE_SILVER", "RESOURCE_AMBER", "RESOURCE_GYPSUM"),
    "IMPROVEMENT_PASTURE": lambda p: p["resource"] in ("RESOURCE_CATTLE", "RESOURCE_SHEEP", "RESOURCE_HORSES"),
    "IMPROVEMENT_CAMP": lambda p: p["resource"] in ("RESOURCE_DEER", "RESOURCE_FURS", "RESOURCE_IVORY",
                                                    "RESOURCE_TRUFFLES"),
    "IMPROVEMENT_PLANTATION": lambda p: p["resource"] in (
        "RESOURCE_BANANAS", "RESOURCE_CITRUS", "RESOURCE_COCOA", "RESOURCE_COFFEE", "RESOURCE_COTTON",
        "RESOURCE_DYES", "RESOURCE_SILK", "RESOURCE_SPICES", "RESOURCE_SUGAR", "RESOURCE_TEA",
        "RESOURCE_TOBACCO", "RESOURCE_WINE", "RESOURCE_OLIVES", "RESOURCE_INCENSE"),
    "IMPROVEMENT_FARM": lambda p: not (p["terrain"] or "").endswith(("_MOUNTAIN",)) and p["feature"] not in (
        "FEATURE_FOREST", "FEATURE_JUNGLE", "FEATURE_MARSH"),
    "IMPROVEMENT_QUARRY": lambda p: p["resource"] in ("RESOURCE_STONE", "RESOURCE_MARBLE", "RESOURCE_GYPSUM"),
    "IMPROVEMENT_FISHING_BOATS": lambda p: save_map.is_water(p) and p["resource"] is not None,
    "IMPROVEMENT_LUMBER_MILL": lambda p: p["feature"] in ("FEATURE_FOREST", "FEATURE_JUNGLE"),
}
CHOPPABLE = ("FEATURE_FOREST", "FEATURE_JUNGLE", "FEATURE_MARSH")
BONUS = ("RESOURCE_BANANAS", "RESOURCE_CATTLE", "RESOURCE_COPPER", "RESOURCE_CRABS", "RESOURCE_DEER",
         "RESOURCE_FISH", "RESOURCE_MAIZE", "RESOURCE_RICE", "RESOURCE_SHEEP", "RESOURCE_STONE",
         "RESOURCE_WHEAT")


def load_map(path: Path) -> tuple[dict, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, {(p["x"], p["y"]): p for p in data["plots"]}


def river_sides(plot: dict) -> int:
    return bin(plot["river_mask"]).count("1")


def fresh_water(plots: dict, x: int, y: int, width: int, height: int) -> bool:
    p = plots[(x, y)]
    if p["river_mask"]:
        return True
    for d in range(6):
        pos = save_map.neighbour(x, y, d, width, height)
        if pos and (plots[pos]["lake"] or plots[pos]["feature"] in FRESH_FEATURES):
            return True
    return False


def validate(logs: Path, map_path: Path, data: dict, cache: Path | None) -> dict:
    mapdata, plots = load_map(map_path)
    width, height = mapdata["width"], mapdata["height"]
    report: dict = {}
    # 1. builder targets.
    checks = []
    for row in builder_table(data):
        at = tuple(row["at"]) if row["at"] else None
        plot = plots.get(at) if at else None
        if plot is None:
            checks.append({**row, "ok": None, "why": "no position"})
            continue
        if row["op"] == "REMOVE_FEATURE":
            ok = plot["feature"] in CHOPPABLE
        elif row["op"] == "HARVEST_RESOURCE":
            ok = plot["resource"] in BONUS
        elif row["op"] == "BUILD_IMPROVEMENT":
            rule = LEGAL_IMPROVEMENT.get(row["improvement"])
            ok = rule(plot) if rule else None
        else:
            ok = None
        checks.append({**row, "ok": ok, "terrain": plot["terrain"], "feature": plot["feature"],
                       "resource": plot["resource"]})
    report["builder_targets"] = checks
    # 2. city foundings.
    founds = []
    for turn, cmds in data["turns"].items():
        for c in cmds:
            if c["kind"] == "unit" and c["op"] == "FOUND_CITY" and c.get("at"):
                p = plots[tuple(c["at"])]
                legal = not save_map.is_water(p) and not p["impassable"]
                founds.append({"turn": int(turn), "at": c["at"], "legal_land": legal, "terrain": p["terrain"],
                               "feature": p["feature"], "fresh_water": fresh_water(plots, *c["at"], width, height),
                               "river_sides": river_sides(p)})
    report["foundings"] = founds
    # 3. rivers.
    flood = [p for p in plots.values() if (p["feature"] or "").startswith("FEATURE_FLOODPLAINS")]
    on_river = sum(1 for p in flood if p["river_mask"])
    edges = sum(river_sides(p) for p in plots.values()) // 2
    report["rivers"] = {
        "river_plots": sum(1 for p in plots.values() if p["river_mask"]),
        "river_edges": edges,
        "floodplains": len(flood), "floodplains_on_river": on_river,
        "symmetric_edges": symmetric(plots, width, height, "river_mask"),
        "symmetric_cliffs": symmetric(plots, width, height, "cliff_mask"),
        "floodable_rivers_logged": floodable(logs),
        "river_systems": river_systems(plots, width, height),
    }
    return report


def symmetric(plots, width, height, field) -> list[int]:
    ok = bad = 0
    for (x, y), p in plots.items():
        for d in range(6):
            if p[field] >> d & 1:
                pos = save_map.neighbour(x, y, d, width, height)
                if pos is None:
                    continue
                if plots[pos][field] >> ((d + 3) % 6) & 1:
                    ok += 1
                else:
                    bad += 1
    return [ok, bad]


def river_systems(plots, width, height) -> dict:
    """Connected river networks (edges sharing a vertex), and how many carry floodplains."""
    # Union plots that share a river edge or touch through river edges; a
    # cheap proxy: connected components of river plots over adjacency.
    seen, systems = set(), []
    for pos, p in plots.items():
        if not p["river_mask"] or pos in seen:
            continue
        comp, stack = [], [pos]
        seen.add(pos)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for d in range(6):
                if plots[cur]["river_mask"] >> d & 1:
                    nxt = save_map.neighbour(*cur, d, width, height)
                    # walk along the edge: both plots sharing a river edge, and
                    # the plots at its two ends.
                    for cand in filter(None, (nxt, save_map.neighbour(*cur, (d + 1) % 6, width, height),
                                              save_map.neighbour(*cur, (d + 5) % 6, width, height))):
                        if cand not in seen and plots[cand]["river_mask"]:
                            seen.add(cand)
                            stack.append(cand)
        flood = sum(1 for c in comp if (plots[c]["feature"] or "").startswith("FEATURE_FLOODPLAINS"))
        systems.append((len(comp), flood))
    systems.sort(reverse=True)
    return {"count": len(systems), "with_floodplains": sum(1 for s in systems if s[1]),
            "largest": systems[:15]}


def floodable(logs: Path):
    try:
        _, rows = read_csv(logs, "Game_RandomEvents.csv")
    except FileNotFoundError:
        return None
    values = collections.Counter()
    for r in rows:
        if len(r) >= 14 and r[1].isdigit():
            values[int(r[13])] += 1
    return dict(values)


# --------------------------------------------------------------------------- per-save state

PLAYER_CIVS = None


def state_check(logs: Path, saves: Path, cache: Path, data: dict, last_turn: int) -> dict:
    names = save_map.type_names(cache)
    stats = player_stats(logs)
    out = {"turns": [], "improvements": []}
    seat_civ: dict[int, str] = {}
    previous = None
    orders = collections.defaultdict(list)
    for row in builder_table(data):
        orders[row["turn"]].append(row)
    for turn in range(1, last_turn + 1):
        path = saves / f"AutoSave_{turn:04d}.Civ6Save"
        if not path.exists():
            continue
        blob = save_map.game_state(path.read_bytes())
        tiles = save_map.plots(blob, names)
        towns = save_map.cities(blob, tiles)
        per = collections.defaultdict(lambda: [0, 0])
        for c in towns:
            per[c["owner"]][0] += 1
            per[c["owner"]][1] += c["population"]
        # Name players from their cities' civ in the stats (one-time).
        logged = stats.get(turn, {})
        row = {"turn": turn, "players": {}, "match_cities": 0, "match_pop": 0, "compared": 0}
        for seat, civ in seat_names(towns, logged, cache).items():
            seat_civ.setdefault(seat, civ)
        for seat, (n, pop) in sorted(per.items(), key=lambda kv: (kv[0] is None, kv[0])):
            civ = seat_civ.get(seat)
            want = logged.get(civ)
            row["players"][str(seat)] = {"civ": civ, "cities": n, "population": pop,
                                          "logged": [want["cities"], want["population"]] if want else None}
            if want:
                row["compared"] += 1
                row["match_cities"] += int(want["cities"] == n)
                row["match_pop"] += int(want["population"] == pop)
        # Players with cities in the log but none decoded.
        for civ, want in logged.items():
            if want["cities"] > 0 and civ not in {seat_civ.get(s) for s in per}:
                row["compared"] += 1
        # Human improved tiles vs the log.
        human_tiles = [t for t in tiles if t["owner"] == HUMAN]
        improved = sum(1 for t in human_tiles if t["improvement"] and t["improvement"] != "IMPROVEMENT_GOODY_HUT")
        owned = len(human_tiles)
        want = logged.get(seat_civ.get(HUMAN, ""), None)
        row["human_owned_tiles"] = [owned, want["tiles_owned"] if want else None]
        row["human_improved_tiles"] = [improved, want["tiles_improved"] if want else None]
        row["human_cities"] = [{k: c[k] for k in ("name", "x", "y", "population")} for c in towns
                               if c["owner"] == HUMAN]
        out["turns"].append(row)
        if previous is not None:
            for a, b in zip(previous, tiles):
                if a["improvement"] != b["improvement"] and b["owner"] == HUMAN:
                    out["improvements"].append({"appeared_in_save": turn, "at": [b["x"], b["y"]],
                                                "was": a["improvement"], "now": b["improvement"]})
                if a["feature"] != b["feature"] and (a["owner"] == HUMAN or b["owner"] == HUMAN):
                    out["improvements"].append({"appeared_in_save": turn, "at": [b["x"], b["y"]],
                                                "feature_was": a["feature"], "feature_now": b["feature"]})
        previous = tiles
    return out


def seat_names(towns: list[dict], logged: dict, cache: Path) -> dict[int, str]:
    """Seat -> civ, from each seat's city names and the cache's CityNames table."""
    con = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    civ_of_name = {}
    for civ, name in con.execute("select CivilizationType, CityName from CityNames"):
        civ_of_name.setdefault(name, civ)
    out = {}
    for c in towns:
        civ = civ_of_name.get(c["name"])
        if civ is None and c["name"]:
            stem = c["name"].replace("LOC_CITY_NAME_", "")
            civ = "CIVILIZATION_" + stem if "CIVILIZATION_" + stem in logged else None
        if civ and c["owner"] is not None:
            out.setdefault(c["owner"], civ)
    return out


# --------------------------------------------------------------------------- replay script

CIVVIS_CIV = {"OTTOMAN": "Ottomans"}


def districts_from_saves(saves: Path, cache: Path, last_turn: int, human: int = HUMAN) -> list[dict]:
    """Each human district's plot and the first save it appears in.

    The plot block's (uint16 n, uint16 n + 1) pair at offset 8 is a per-player
    district id: city centres carry one too, so a district is an id seen on a
    plot that is not a city's own plot.
    """
    names = save_map.type_names(cache)
    seen: dict[int, dict] = {}
    wonder_plots: set[tuple[int, int]] = set()
    import struct
    for turn in range(1, last_turn + 1):
        path = saves / f"AutoSave_{turn:04d}.Civ6Save"
        if not path.exists():
            continue
        blob = save_map.game_state(path.read_bytes())
        raw = save_map.raw_plots(blob, names, 96, 60)
        tiles = save_map.plots(blob, names)
        centres = {(c["x"], c["y"]) for c in save_map.cities(blob, tiles)}
        # A wonder's plot carries a district id too (verified: game 3's Temple
        # of Artemis plot was handed to the Government Plaza): not a district.
        wonder_plots |= {(i % 96, i // 96) for i, t in enumerate(tiles) if t.get("wonder")}
        for index, (_, rec) in enumerate(raw):
            n = save_map.u32(rec, 51)
            tail = rec[(55 if n == 0 else 59 + 20 * n):]
            if len(tail) != 17 or tail[12] != human:
                continue
            a, b = struct.unpack("<HH", tail[8:12])
            if b != a + 1:
                continue
            pos = (index % 96, index // 96)
            if a not in seen:
                seen[a] = {"id": a, "x": pos[0], "y": pos[1], "first_save": turn,
                           "city": save_map.u32(tail, 0), "centre": pos in centres}
    return sorted((d for d in seen.values() if (d["x"], d["y"]) not in wonder_plots), key=lambda d: d["id"])


GOVERNOR_NAMES = {"GOVERNOR_THE_DEFENDER": "victor", "GOVERNOR_THE_AMBASSADOR": "amani",
                  "GOVERNOR_THE_CARDINAL": "moksha", "GOVERNOR_THE_RESOURCE_MANAGER": "magnus",
                  "GOVERNOR_THE_BUILDER": "liang", "GOVERNOR_THE_EDUCATOR": "pingala",
                  "GOVERNOR_THE_MERCHANT": "reyna"}
PROMOTION_PREFIXES = ("RESOURCE_MANAGER_", "BUILDER_", "CARDINAL_", "EDUCATOR_", "MERCHANT_", "AMBASSADOR_")


def civvis_promotion(civ6: str) -> str:
    """GOVERNOR_PROMOTION_RESOURCE_MANAGER_EXPEDITION -> expedition (the overlay's keys)."""
    if civ6 == "BBG_AGRICULTURE_PROMOTION":
        return "agriculture"
    name = civ6.removeprefix("BBG_").removeprefix("GOVERNOR_PROMOTION_")
    for prefix in PROMOTION_PREFIXES:
        name = name.removeprefix(prefix)
    return name.lower()


def script_governors(saved: list[dict], cities: list[dict], human: int = HUMAN) -> list[dict]:
    """A decoded save's governors (`civ6_save_map.governors`) as owner_replay
    --state entries: the human's governors assigned to the human's cities,
    and Amani in a city-state's city (seated there when a route to that
    city-state places its city; BBG pays her route bonus from it)."""
    plot = {c["id"]: (c["x"], c["y"]) for c in cities if c["owner"] == human}
    foreign = {(c["owner"], c["id"]): (c["x"], c["y"]) for c in cities if c["owner"] != human}
    out = []
    for g in saved:
        if g["owner"] != human:
            continue
        if g["city_owner"] != human:
            at = foreign.get((g["city_owner"], g["city_id"]))
            if g["governor"] == "GOVERNOR_THE_AMBASSADOR" and at and g["governor"] in GOVERNOR_NAMES:
                out.append({"governor": GOVERNOR_NAMES[g["governor"]], "city": list(at),
                            "established": g["established"],
                            "promotions": [civvis_promotion(p) for p in g["promotions"]]})
            continue
        if g["city_id"] not in plot:
            continue
        if g["governor"] not in GOVERNOR_NAMES:
            continue
        out.append({"governor": GOVERNOR_NAMES[g["governor"]], "city": list(plot[g["city_id"]]),
                    "established": g["established"],
                    "promotions": [civvis_promotion(p) for p in g["promotions"]]})
    return out


def script_city_states(envoys: dict, turn: int, saved_governors: list[dict], human: int = HUMAN) -> list[dict]:
    """City-states for owner_replay --state at the start of `turn`, from the
    envoy table of Game_Influence.csv (its "Total Tokens Given" is the
    giver's count with that city-state after the token) as
    {"turns": {t: {cs: {giver: n}}}, "names": {cs: roster name}}.

    The human's count and the largest rival count (on seat 1, which stands
    for every rival) decide the suzerain in the engine. Amani's two
    Messenger envoys are inside the logged totals only from the human's
    next token on; between her establishment and that token they are added
    here. Envoys a player got free (a first meeting, a quest) show only as
    a jump at that player's next token: before it they are missing."""
    names = envoys["names"]
    now = envoys["turns"].get(str(turn), {})
    amani = {g["city_owner"] for g in saved_governors
             if g["owner"] == human and g["governor"] == "GOVERNOR_THE_AMBASSADOR" and g["established"]}
    later = [v for t, v in sorted(envoys["turns"].items(), key=lambda kv: int(kv[0])) if int(t) > turn]
    out = []
    for cs, givers in now.items():
        if cs not in names:
            continue
        mine = givers.get(str(human), 0)
        if int(cs) in amani:
            nxt = next((v[cs][str(human)] for v in later if cs in v and v[cs].get(str(human), 0) != mine), None)
            if nxt is None or nxt - mine >= 3:
                mine += 2
        rival = max([n for p, n in givers.items() if p != str(human)] or [0])
        out.append({"name": names[cs], "envoys": mine, "rival_envoys": rival})
    return out


def script(data: dict, saves: Path, cache: Path, last_turn: int, logs: Path) -> dict:
    stats = player_stats(logs)
    # Seats -> civs from the last save that has every major's cities.
    names = save_map.type_names(cache)
    probe = saves / f"AutoSave_{last_turn:04d}.Civ6Save"
    blob = save_map.game_state(probe.read_bytes())
    tiles = save_map.plots(blob, names)
    towns = save_map.cities(blob, tiles)
    seats = seat_names(towns, stats.get(last_turn - 1, {}), cache)
    majors = [seats[s] for s in sorted(seats) if s is not None and s < 7]
    players = [CIVVIS_CIV.get(c.replace("CIVILIZATION_", ""), c.replace("CIVILIZATION_", "").title())
               for c in majors]
    city_plot = {c["name"]: (c["x"], c["y"]) for c in towns if c["owner"] == HUMAN}
    districts = [d for d in districts_from_saves(saves, cache, last_turn) if not d["centre"]]
    # City id -> plot (ids in the plot block are city ids).
    id_plot = {c["id"]: (c["x"], c["y"]) for c in towns if c["owner"] == HUMAN}
    turns: dict[int, dict] = collections.defaultdict(lambda: collections.defaultdict(list))
    for turn, cmds in data["turns"].items():
        t = int(turn)
        for c in cmds:
            if c["kind"] == "unit" and c["op"] == "FOUND_CITY" and c.get("at"):
                turns[t]["found"].append(c["at"])
            elif c["kind"] == "unit" and c["op"] == "BUILD_IMPROVEMENT" and c.get("at"):
                turns[t]["improve"].append({"x": c["at"][0], "y": c["at"][1], "improvement": c["improvement"]})
            elif c["kind"] == "unit" and c["op"] in ("REMOVE_FEATURE", "HARVEST_RESOURCE") and c.get("at"):
                # owner_replay turns remove_feature into the chop or clear the plot's feature takes.
                turns[t]["improve"].append({"x": c["at"][0], "y": c["at"][1],
                                            "improvement": c["op"].lower()})
            elif c["kind"] == "player" and c["op"] == "RESEARCH" and c["args"]:
                turns[t]["research"] = c["args"][0]
            elif c["kind"] == "player" and c["op"] == "PROGRESS_CIVIC" and c["args"]:
                turns[t]["civic"] = c["args"][0]
            elif c["kind"] == "player" and c["op"] == "FOUND_PANTHEON" and c["args"]:
                turns[t]["pantheon"] = c["args"][0]
    # Production per city per turn; districts get the plot the saves show.
    unplaced = {}
    for d in districts:
        unplaced.setdefault(id_plot.get(d["city"]), []).append(d)
    placed: dict[tuple, dict] = {}
    for t, rows in data["production"].items():
        for q in rows:
            plot = city_plot.get(q["city"])
            if plot is None:
                continue
            entry = {"city": plot, "item": q["item"]}
            if q["item"].startswith("DISTRICT_"):
                key = (plot, q["item"])
                if key not in placed and unplaced.get(plot):
                    placed[key] = unplaced[plot].pop(0)
                if key in placed:
                    entry["at"] = [placed[key]["x"], placed[key]["y"]]
            turns[int(t)]["produce"].append(entry)
    astar = astar_positions(logs, data["human_civ"])
    start, seen_units = [], set()
    for row in astar:
        if row["turn"] != 1 or row["unit"] in seen_units:
            continue
        seen_units.add(row["unit"])
        start.append({"kind": row["type"].replace("UNIT_", "").lower(), "x": row["from"][0], "y": row["from"][1]})
    return {"players": players, "start_units": start,
            "districts": districts, "turns": {t: dict(v) for t, v in sorted(turns.items())}}


# --------------------------------------------------------------------------- compare a replay

SERIES = ("cities", "population", "techs", "civics", "tiles_owned", "food", "production", "science",
          "culture", "gold", "faith")


def compare(logs: Path, replay: Path, civ: str = "CIVILIZATION_ROME") -> dict:
    """Per-turn sim vs log for the human player, and per-city production."""
    stats = player_stats(logs)
    queue = build_queue(logs)
    lines = [json.loads(l) for l in replay.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, first = [], {}
    for line in lines:
        t = line["turn"]
        start = line["start"]
        want = stats.get(t, {}).get(civ)
        if not want:
            continue
        sim = {k: start[k] for k in ("cities", "population", "techs", "civics", "tiles_owned")}
        for k in ("food", "production", "science", "culture", "gold", "faith"):
            sim[k] = start["yields"][k]
        row = {"turn": t}
        for k in SERIES:
            row[k] = [sim[k], want[k]]
            if k not in first and abs(sim[k] - want[k]) > 0.5:
                first[k] = t
        rows.append(row)
    # Per-city production added at the end of each turn.
    logged = {(q["turn"], q["city"].replace("LOC_CITY_NAME_", "")): q for q in queue}
    city_rows, city_first = [], {}
    for line in lines:
        t = line["turn"]
        for c in line["end_of_turn"]:
            name = c["name"].upper().replace(" ", "_")
            q = logged.get((t, name))
            sim_added = c["production_yield"]
            entry = {"turn": t, "city": name, "sim_producing": c["producing"], "sim_yield": sim_added,
                     "log_item": q["item"] if q else None,
                     "log_added": q["added"] if q else None, "log_overflow": q["overflow"] if q else None}
            city_rows.append(entry)
            if q and name not in city_first and abs(sim_added - (q["added"])) > 0.5:
                city_first[name] = t
    return {"turns": rows, "first_divergence": first, "cities": city_rows,
            "city_first_divergence": city_first,
            "events": [{"turn": l["turn"], "events": l["events"]} for l in lines if l["events"]]}


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("actions")
    a.add_argument("--logs", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("builders")
    b.add_argument("--actions", type=Path, required=True)
    v = sub.add_parser("validate")
    v.add_argument("--logs", type=Path, required=True)
    v.add_argument("--map", type=Path, required=True)
    v.add_argument("--actions", type=Path, required=True)
    v.add_argument("--cache", type=Path)
    v.add_argument("--out", type=Path)
    s = sub.add_parser("state")
    s.add_argument("--logs", type=Path, required=True)
    s.add_argument("--saves", type=Path, required=True)
    s.add_argument("--cache", type=Path, required=True)
    s.add_argument("--actions", type=Path, required=True)
    s.add_argument("--last-turn", type=int, default=30)
    s.add_argument("--out", type=Path)
    c = sub.add_parser("script")
    c.add_argument("--logs", type=Path, required=True)
    c.add_argument("--saves", type=Path, required=True)
    c.add_argument("--cache", type=Path, required=True)
    c.add_argument("--actions", type=Path, required=True)
    c.add_argument("--last-turn", type=int, default=30)
    c.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("compare")
    r.add_argument("--logs", type=Path, required=True)
    r.add_argument("--replay", type=Path, required=True)
    r.add_argument("--out", type=Path)
    for sp in (a, v, s, c, r):
        sp.add_argument("--game", type=int, default=None,
                        help="0-based game index within a multi-game session's logs (default: the last game)")
    args = parser.parse_args(argv)
    global GAME_INDEX
    GAME_INDEX = getattr(args, "game", None)
    if args.cmd == "compare":
        out = compare(args.logs, args.replay)
        if args.out:
            args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("turn " + " ".join(f"{k[:6]:>11}" for k in SERIES))
        for row in out["turns"]:
            print(f"{row['turn']:>4} " + " ".join(f"{row[k][0]:>5.0f}/{row[k][1]:<5.0f}" for k in SERIES))
        print("first divergence (sim vs log, > 0.5):", out["first_divergence"])
        print("per-city production first divergence:", out["city_first_divergence"])
        return 0
    if args.cmd == "script":
        data = json.loads(args.actions.read_text(encoding="utf-8"))
        out = script(data, args.saves, args.cache, args.last_turn, args.logs)
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps({k: out[k] for k in ("players", "start_units", "districts")}))
        return 0
    if args.cmd == "actions":
        data = actions(args.logs)
        args.out.write_text(json.dumps(data, indent=1), encoding="utf-8")
        counts = collections.Counter()
        for cmds in data["turns"].values():
            for c in cmds:
                counts[c.get("op") or c["kind"]] += 1
        print(f"{data['human_civ']}: {len(data['turns'])} turns with commands; {dict(counts)}")
        return 0
    if args.cmd == "builders":
        data = json.loads(args.actions.read_text(encoding="utf-8"))
        for row in builder_table(data):
            print(f"T{row['turn']:>3} {row['op']:<18} {row['improvement'] or '':<26} at {row['at']}"
                  f"{'' if row['at_certain'] else ' (approx.)'}")
        return 0
    data = json.loads(args.actions.read_text(encoding="utf-8"))
    if args.cmd == "validate":
        report = validate(args.logs, args.map, data, args.cache)
    else:
        report = state_check(args.logs, args.saves, args.cache, data, args.last_turn)
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Read the map and the cities out of a Civilization VI ``.Civ6Save`` without the game.

A save is a ``CIV6`` header followed by zlib streams. The game state is one
stream split into 64 KiB chunks, each preceded by a 4-byte little-endian
length (65536 for every chunk but the last). Inside it, the plots are a count
(width x height, uint32) followed by one variable-length record per plot in
row-major order (index = y * width + x; y grows north, odd rows are shifted
half a hex east, as in the game's own ``Map.GetPlot``).

Plot record (offsets from the record start; "verified" means checked on the
owner's second game, 30 consecutive autosaves, 2026-12-02):

  12  terrain hash                         verified (unit positions, below)
  16  feature hash (0xFFFFFFFF none)       verified (city founding clears woods)
  22  continent hash
  27  resource hash      31  resource count
  33  improvement hash   37  pillaged?     verified (mines/pastures appear on
                                           the turn after the builder order)
  38  route type (255 none)                roads appear along trade routes
  40  appeal (signed byte)
  42-44  river flow on the plot's E, SE, SW edges (255 none)
  45  number of river edges
  46  river edge mask, bit i = direction i in the game's DirectionTypes
      order (0 NE, 1 E, 2 SE, 3 SW, 4 W, 5 NW)   verified: 100% of the 1,376
      river edges on the T1 map are mirrored by the neighbour across them
  47  cliff edge mask, same bit order          verified: 110/110 mirrored,
      every one between hills and coast
  48  bits 5/6/7: the river edges this plot owns (SW/E/SE); bit 2 a route
  49  bit 5 impassable (mountains, ice, some wonders), bit 6 owned
  51  uint32 n; if n > 0 another uint32 n and n 20-byte entries follow
  then, on owned plots, a 17-byte block: uint32 owning city id, uint32 city
      id, two uint16, uint8 owner player, uint32 wonder/building hash
                                           verified: per-player city counts
                                           and populations from the city
                                           records match Player_Stats.csv

City record: ``0x33 | id | x | y | 12 bytes | 0xFFFFFFFF | id | population``
(uint32 each) followed within 3 KB by the city's ``LOC_CITY_NAME_*`` key.
After the name: ``uint32 37`` then 37 int32 (A), ``uint32 37`` then 37 int32
(B): one entry per plot within three rings of the city. A marks the plots the
city works (index 0, the centre, is always 1); B marks further worked plots,
very likely the ones a citizen is locked to (inferred: B changed 11 times for
the human, 10 of them the turn after a city command of any kind). Plot order:
index 0 is the centre; ring k starts k steps north-east of it and walks
clockwise (SE, SW, W, NW, NE, E edges).
Checked on 100 consecutive autosaves of three games (2026-12-02), every seat:
13,217 of 13,217 marked plots are owned by their city; |A| + |B| = population
+ 1 in 3,077 of 3,135 city-turns (the rest are AI cities of one game, not
inspected); with the marked plots the capital's logged food and production are
reproduced on every turn before other rules enter (see ``city_worked_plots``).
Verified: all 22 players' city count and total population at turn 29 equal
the game's own Player_Stats.csv; see ``tools/civ6_owner_game.py state``.

Hashes are the ``Types.Hash`` values of the game's compiled database, so a
copy of ``DebugGameplay.sqlite`` turns them into names.

Usage:
  python tools/civ6_save_map.py SAVE.Civ6Save --cache DebugGameplay.sqlite \
      [--out map.json] [--tiles-chunk tiles.json] [--turn N]

``--tiles-chunk`` writes the map in the CIVVIS mirror's ``tiles`` export
format (every plot revealed), which ``src/mirror`` turns into a playable board.

Never run it on a file inside the game's own folders: copy the save first.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
import struct
import sys
import zlib
from pathlib import Path

NONE = 0xFFFFFFFF
# Civ 6 DirectionTypes order.
DIRECTIONS = ("NE", "E", "SE", "SW", "W", "NW")


def game_state(data: bytes) -> bytes:
    """The largest chunked zlib stream in the save (the game state)."""
    best = b""
    for match in re.finditer(rb"\x78\x9c", data):
        start = match.start()
        if start < 4 or struct.unpack("<I", data[start - 4:start])[0] != 65536:
            continue
        position, inflater, out = start - 4, zlib.decompressobj(), []
        try:
            while position + 4 <= len(data):
                length = struct.unpack("<I", data[position:position + 4])[0]
                position += 4
                out.append(inflater.decompress(data[position:position + length]))
                position += length
                if inflater.eof or length != 65536:
                    break
        except zlib.error:
            continue
        blob = b"".join(out)
        if len(blob) > len(best):
            best = blob
    return best


def type_names(cache: Path) -> dict[int, tuple[str, str]]:
    con = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    return {h & 0xFFFFFFFF: (t, k) for t, h, k in con.execute("select Type, Hash, Kind from Types")}


def slotted_policies(blob: bytes, names: dict[int, tuple[str, str]]) -> list[str]:
    """Player 0's slotted policy cards (the card set is verified on the owner's Online games).

    The set is checked against the cards inferred from logged yields in three
    games (Urban Planning from the first change, Colonization for it in one
    game) and against each government's slot count. The exact layout is
    inferred: the bytes read as an int32 count followed by count (int32,
    policy hash) pairs, and are equally consistent with [count][count] then
    (hash, slot index) pairs; either way the hashes are the same. Player 0's
    list is the first one within 100 kB after the first POLICY_GOD_KING hash
    (its policy-unlock blocks). Untested: a government with an empty slot (an
    empty entry may make this return []).
    """
    policy = {h: t for h, (t, k) in names.items() if k == "KIND_POLICY"}
    god_king = next((h for h, t in policy.items() if t == "POLICY_GOD_KING"), None)
    if god_king is None:
        return []
    anchor = blob.find(struct.pack("<I", god_king))
    if anchor < 0:
        return []
    window = blob[anchor:anchor + 100_000]
    for at in range(0, len(window) - 12):
        n = struct.unpack_from("<i", window, at)[0]
        if not 1 <= n <= 12 or at + 4 + 8 * n > len(window):
            continue
        pairs = [struct.unpack_from("<iI", window, at + 4 + 8 * i) for i in range(n)]
        if all(0 <= s < 16 and h in policy for s, h in pairs):
            return [policy[h] for s, h in sorted(pairs)]
    return []


def governors(blob: bytes, names: dict[int, tuple[str, str]]) -> list[dict]:
    """Every player's governors: owner, assigned city, established flag, promotions.

    Verified on the owner's Online games against Governors.csv (who is
    assigned where and when each is established) and against logged yields
    (Magnus's Expedition shows the turn after PROMOTE_GOVERNOR). Layout
    (inferred from those checks): the governor's type hash, an int32 length
    and its LOC_..._NAME text; then int16 city owner, int16, int32 city id,
    int32 governor owner, ... int32 established (1/0) at +36; then, within
    200 bytes, an int32 count and count x (promotion hash, flag byte), the
    flag 1 for a promotion the governor holds. The game keeps one block per
    governor a player has appointed.
    """
    governor = {h: t for h, (t, k) in names.items() if k == "KIND_GOVERNOR"}
    out = []
    for h, gtype in governor.items():
        key = struct.pack("<I", h)
        label = f"LOC_{gtype}_NAME".encode()
        at = blob.find(key)
        while at >= 0:
            n = struct.unpack_from("<i", blob, at + 4)[0] if at + 8 <= len(blob) else -1
            end = at + 8 + n
            if n == len(label) and blob[at + 8:end] == label and end + 40 <= len(blob):
                city_owner = struct.unpack_from("<H", blob, end)[0]
                city_id, owner = struct.unpack_from("<ii", blob, end + 4)
                established = struct.unpack_from("<i", blob, end + 36)[0]
                promotions = None
                for k in range(end, min(end + 200, len(blob) - 13)):
                    count = struct.unpack_from("<i", blob, k)[0]
                    if 30 <= count <= 80 and k + 4 + 5 * count <= len(blob):
                        first, second = (struct.unpack_from("<I", blob, k + 4 + 5 * e)[0] for e in (0, 1))
                        if first in names and second in names:
                            promotions = [names[struct.unpack_from("<I", blob, k + 4 + 5 * e)[0]][0]
                                          for e in range(count) if blob[k + 8 + 5 * e] == 1
                                          and struct.unpack_from("<I", blob, k + 4 + 5 * e)[0] in names]
                            break
                if promotions is not None:
                    out.append({"governor": gtype, "owner": owner, "city_owner": city_owner,
                                "city_id": city_id, "established": established == 1,
                                "promotions": promotions})
            at = blob.find(key, at + 1)
    return sorted(out, key=lambda g: (g["owner"], g["governor"]))


def u32(blob: bytes, offset: int) -> int:
    return struct.unpack("<I", blob[offset:offset + 4])[0]


def neighbour(x: int, y: int, direction: int, width: int, height: int) -> tuple[int, int] | None:
    """The plot across edge ``direction`` (Civ 6 order), wrapping east-west."""
    if direction == 1:
        return (x + 1) % width, y
    if direction == 4:
        return (x - 1) % width, y
    dy = 1 if direction in (0, 5) else -1
    if y % 2:
        dx = 0 if direction in (5, 3) else 1
    else:
        dx = -1 if direction in (5, 3) else 0
    ny = y + dy
    if not 0 <= ny < height:
        return None
    return (x + dx) % width, ny


def _record_length(blob: bytes, offset: int, kind) -> int | None:
    """Length of the plot record at ``offset``, from its own count fields."""
    n = u32(blob, offset + 51)
    length = 55 if n == 0 else 59 + 20 * n
    for candidate in (length, length + 17):
        terrain = u32(blob, offset + candidate + 12)
        feature = u32(blob, offset + candidate + 16)
        if kind(terrain) == "KIND_TERRAIN" and (feature == NONE or kind(feature) == "KIND_FEATURE"):
            return candidate
    return None


def raw_plots(blob: bytes, names: dict[int, tuple[str, str]], width: int, height: int):
    """(offset, record bytes) for every plot, in index order."""
    count = width * height
    kind = lambda value: names.get(value, (None, None))[1]  # noqa: E731
    start = None
    for match in re.finditer(re.escape(struct.pack("<I", count)), blob):
        candidate = match.start() + 4
        if kind(u32(blob, candidate + 12)) == "KIND_TERRAIN":
            start = candidate
            break
    if start is None:
        raise ValueError(f"no {count}-plot array found")
    out, offset = [], start
    for index in range(count):
        if index == count - 1:
            n = u32(blob, offset + 51)
            length = 55 if n == 0 else 59 + 20 * n
            owned = blob[offset + 49] & 0x40
            length += 17 if owned else 0
        else:
            length = _record_length(blob, offset, kind)
            if length is None:
                raise ValueError(f"cannot find the record after plot {index} at {offset}")
        out.append((offset, blob[offset:offset + length]))
        offset += length
    return out


def plots(blob: bytes, names: dict[int, tuple[str, str]], width: int = 96, height: int = 60) -> list[dict]:
    def name(value: int):
        return None if value == NONE else names.get(value, (hex(value),))[0]

    out = []
    for index, (_, rec) in enumerate(raw_plots(blob, names, width, height)):
        n = u32(rec, 51)
        tail = rec[(55 if n == 0 else 59 + 20 * n):]
        owner = city = wonder = None
        if len(tail) == 17:
            city = u32(tail, 0)
            owner = tail[12]
            hashed = u32(tail, 13)
            wonder = None if hashed == NONE else name(hashed)
        out.append({
            "x": index % width, "y": index // width,
            "terrain": name(u32(rec, 12)),
            "feature": name(u32(rec, 16)),
            "continent": name(u32(rec, 22)),
            "resource": name(u32(rec, 27)),
            "resource_count": rec[31],
            "improvement": name(u32(rec, 33)),
            "route": None if rec[38] == 255 else rec[38],
            "appeal": struct.unpack("<b", rec[40:41])[0],
            "river_mask": rec[46],
            "cliff_mask": rec[47],
            "impassable": bool(rec[49] & 0x20),
            "owner": owner,
            "city": city,
            "wonder": wonder,
            "record_bytes": len(rec),
        })
    mark_lakes(out, width, height)
    return out


def is_water(plot: dict) -> bool:
    return plot["terrain"] in ("TERRAIN_COAST", "TERRAIN_OCEAN")


def mark_lakes(tiles: list[dict], width: int, height: int) -> None:
    """A lake is a connected body of water with no ocean tile in it."""
    seen = set()
    for start, plot in enumerate(tiles):
        plot.setdefault("lake", False)
        if start in seen or not is_water(plot):
            continue
        body, stack = [], [start]
        seen.add(start)
        while stack:
            index = stack.pop()
            body.append(index)
            x, y = index % width, index // width
            for direction in range(6):
                pos = neighbour(x, y, direction, width, height)
                if pos is None:
                    continue
                other = pos[1] * width + pos[0]
                if other not in seen and is_water(tiles[other]):
                    seen.add(other)
                    stack.append(other)
        if not any(tiles[i]["terrain"] == "TERRAIN_OCEAN" for i in body):
            for i in body:
                tiles[i]["lake"] = True


CITY = re.compile(rb"\x33\x00\x00\x00(....)(....)(....).{12}\xff\xff\xff\xff\1(....)", re.S)
CITY_NAME = re.compile(rb"LOC_CITY_NAME_[A-Z0-9_]+")


def cities(blob: bytes, tiles: list[dict] | None = None, width: int = 96, height: int = 60) -> list[dict]:
    """Every city: id, position, population, name and (given the plots) owner."""
    out = []
    for match in CITY.finditer(blob):
        cid = struct.unpack("<I", match.group(1))[0]
        x, y = struct.unpack("<ii", match.group(2) + match.group(3))
        population = struct.unpack("<I", match.group(4))[0]
        if not (0 <= x < width and 0 <= y < height) or cid >> 16 == 0 or population > 100:
            continue
        found = CITY_NAME.search(blob, match.end(), match.end() + 3000)
        city = {"id": cid, "x": x, "y": y, "population": population,
                "name": found.group().decode() if found else None}
        if tiles is not None:
            city["owner"] = tiles[y * width + x]["owner"]
        out.append(city)
    return out


def city_buildings(blob: bytes, names: dict[int, tuple[str, str]], towns: list[dict],
                   width: int = 96, height: int = 60) -> dict[tuple[int, int], list[tuple[int, int, str]]]:
    """City plot -> [(x, y, BUILDING_*)] for every building standing in the city, purchases included.

    Within ~20 KB after a city record there are several tables with one
    6-byte entry per building type (uint32 hash, int16 value), 138 entries in
    GS + BBG. The second such table holds the plot index (y * width + x) the
    building stands on, -1 when not built. Verified on g6 (2026-12-02): every
    City_BuildQueue completion appears in the next save on its district's
    plot, and the extras are gold purchases (Setia's Market at save 36,
    Arpinum's at 51, never in the queue log). The first table looks like the
    item under way (in-progress plots); the third and fourth hold counts."""
    kinds = {h for h, (_, k) in names.items() if k == "KIND_BUILDING"}
    wanted = {(c["id"], c["x"], c["y"]) for c in towns}
    starts = sorted((m.start(), struct.unpack("<I", m.group(1))[0], struct.unpack("<ii", m.group(2) + m.group(3)))
                    for m in CITY.finditer(blob))
    out: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for i, (s, cid, (x, y)) in enumerate(starts):
        if (cid, x, y) not in wanted or (x, y) in out:
            continue
        end = min(starts[i + 1][0] if i + 1 < len(starts) else s + 30000, s + 30000)
        tables, off = [], s
        while off < end and len(tables) < 2:
            n = 0
            while off + 6 * n + 6 <= len(blob) and struct.unpack_from("<I", blob, off + 6 * n)[0] in kinds:
                n += 1
            if n >= 100:
                tables.append(off)
                off += 6 * n
            else:
                off += 1
        if len(tables) < 2:
            continue
        off, rows = tables[1], []
        while off + 6 <= len(blob) and struct.unpack_from("<I", blob, off)[0] in kinds:
            plot = struct.unpack_from("<h", blob, off + 4)[0]
            if plot != -1:
                rows.append((plot % width, plot // width, names[struct.unpack_from("<I", blob, off)[0]][0]))
            off += 6
        out[(x, y)] = rows
    return out


def known_types(blob: bytes, names: dict[int, tuple[str, str]], kind: str = "KIND_TECH") -> list[list[str]]:
    """Per player (in seat order, player 0 first), the techs (KIND_TECH) or civics
    (KIND_CIVIC) known: a uint32 count of every type then (uint32 hash, uint8
    known) entries. Verified: player 0's counts in save T+1 equal
    Player_Stats' turn-T counts on every turn of six games but two."""
    hashes = {h for h, (_, k) in names.items() if k == kind}
    pattern, count, out, i = struct.pack("<I", len(hashes)), len(hashes), [], 0
    while (i := blob.find(pattern, i)) >= 0:
        if i + 4 + 5 * count <= len(blob) and all(
                struct.unpack_from("<I", blob, i + 4 + 5 * k)[0] in hashes for k in range(count)):
            out.append([names[struct.unpack_from("<I", blob, i + 4 + 5 * k)[0]][0]
                        for k in range(count) if blob[i + 8 + 5 * k] == 1])
            i += 4 + 5 * count
        else:
            i += 1
    return out


def city_ring_plots(x: int, y: int, width: int = 96, height: int = 60) -> list[tuple[int, int] | None]:
    """The 37 plots of a city's work area in the save's own index order."""
    out: list[tuple[int, int] | None] = [(x, y)]
    for k in (1, 2, 3):
        pos: tuple[int, int] | None = (x, y)
        for _ in range(k):
            pos = neighbour(*pos, 0, width, height) if pos else None
        for d in (2, 3, 4, 5, 0, 1):
            for _ in range(k):
                out.append(pos)
                pos = neighbour(*pos, d, width, height) if pos else None
    return out


def city_worked_plots(blob: bytes, towns: list[dict], width: int = 96, height: int = 60) -> dict[tuple[int, int], dict]:
    """City plot (x, y) -> {"worked": [(x, y)...], "locked": [(x, y)...]} from
    the two 37-entry arrays after the city's name (worked includes the centre).

    City ids are per player (every seat's first city has the same id), so a
    record is matched to its city by id and plot together."""
    out: dict[tuple[int, int], dict] = {}
    wanted = {(c["id"], c["x"], c["y"]) for c in towns}
    for match in CITY.finditer(blob):
        cid = struct.unpack("<I", match.group(1))[0]
        x, y = struct.unpack("<ii", match.group(2) + match.group(3))
        if (cid, x, y) not in wanted or (x, y) in out:
            continue
        start = match.start()
        name = blob.find(b"LOC_CITY_NAME_", start, start + 3000)
        at = blob.find(b"\x25\x00\x00\x00", name, name + 200) if name >= 0 else -1
        if at < 0 or u32(blob, at + 152) != 37:
            continue
        a = struct.unpack_from("<37i", blob, at + 4)
        b = struct.unpack_from("<37i", blob, at + 156)
        ring = city_ring_plots(x, y, width, height)
        out[(x, y)] = {"worked": [ring[i] for i, v in enumerate(a) if v],
                       "locked": [ring[i] for i, v in enumerate(b) if v],
                       # The city's border-culture bank, 1/256ths: rises by
                       # the city's culture each turn and drops by a plot's
                       # cost when the border grows (checked on 35 plot
                       # acquisitions in three Online games).
                       "border_culture": struct.unpack_from("<i", blob, at + 385)[0] / 256}
    return out


def units(blob: bytes, names: dict[int, tuple[str, str]]) -> list[list[dict]]:
    """Every player's units, in seat order (player 0 first): one list per player.

    Unit record (offsets from the record start): int32 slot, int32 28, uint32
    unit id (= creation serial << 16 | slot; the id AStar_GC.log prints),
    uint32 unit-type hash, int32 (class-like value), int32 -1, int32 x2, y2
    (-9999 when none), int32 x, int32 y; byte +93 is the builder's charges
    left. A player's records are contiguous (about 8.4 KB each); a new
    player's block starts where the slot does not rise.
    Verified on the owner's six games (2026-12-03): the human's position in
    save t equals the first AStar_GC.log "from" plot of turn t for 1,704 of
    1,707 unit-turns (the other three are one plot off); every creation
    serial 1..N of the human appears in a save or the AStar log; builder
    charges never rise from one save to the next (charge byte: inferred from
    single-builder save diffs, g6 T46-51)."""
    kinds = {h: t for h, (t, k) in names.items() if k == "KIND_UNIT"}
    sig = struct.pack("<i", 28)
    found, i = [], 0
    while (i := blob.find(sig, i)) >= 0:
        o = i + 4
        if i >= 4 and o + 32 <= len(blob):
            slot = struct.unpack_from("<i", blob, i - 4)[0]
            uid, h = struct.unpack_from("<II", blob, o)
            if h in kinds and 0 <= slot < 65536 and uid & 0xFFFF == slot and uid >> 16:
                x, y = struct.unpack_from("<ii", blob, o + 24)
                if 0 <= x < 256 and 0 <= y < 256:
                    found.append({"offset": i - 4, "id": uid, "type": kinds[h], "x": x, "y": y,
                                  "charges": blob[i - 4 + 93] if i - 4 + 93 < len(blob) else None})
        i += 1
    blocks: list[list[dict]] = []
    for r in found:
        if blocks and r["offset"] - blocks[-1][-1]["offset"] <= 40000 and                 (r["id"] & 0xFFFF) > (blocks[-1][-1]["id"] & 0xFFFF):
            blocks[-1].append(r)
        else:
            blocks.append([r])
    return blocks


def river_rv(mask: int) -> int:
    """Civ 6 edge mask (bit 0 = NE) -> the CIVVIS mirror's ``rv`` (bit 0 = E)."""
    return ((mask >> 1) | ((mask & 1) << 5)) & 0x3F


def tiles_chunk(tiles: list[dict], width: int, height: int, turn: int) -> dict:
    """The map in the CIVVIS mirror's ``tiles`` export format, all revealed."""
    out = []
    for plot in tiles:
        water = is_water(plot)
        entry = {"x": plot["x"], "y": plot["y"], "t": plot["terrain"], "w": water,
                 "rv": river_rv(plot["river_mask"]), "ri": plot["river_mask"] != 0}
        if water:
            entry["lk"] = plot["lake"]
        for key, field in (("f", "feature"), ("r", "resource"), ("im", "improvement"), ("ct", "continent")):
            if plot[field]:
                entry[key] = plot[field]
        if plot["route"] is not None:
            entry["rt"] = "ROUTE_ANCIENT_ROAD"
        if plot["owner"] is not None:
            entry["o"] = plot["owner"]
        out.append(entry)
    return {"kind": "tiles", "turn": turn, "width": width, "height": height, "chunk": 0, "plots": out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("save", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=60)
    parser.add_argument("--turn", type=int, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tiles-chunk", type=Path)
    args = parser.parse_args(argv)
    blob = game_state(args.save.read_bytes())
    names = type_names(args.cache)
    tiles = plots(blob, names, args.width, args.height)
    towns = cities(blob, tiles, args.width, args.height)
    worked = city_worked_plots(blob, towns, args.width, args.height)
    for c in towns:
        if (c["x"], c["y"]) in worked:
            w = worked[(c["x"], c["y"])]
            c["worked"], c["locked"], c["border_culture"] = w["worked"], w["locked"], w["border_culture"]
    terrain = collections.Counter(t["terrain"] for t in tiles)
    print(f"{len(tiles)} plots, {len(towns)} cities; state stream {len(blob)} bytes")
    for name, n in terrain.most_common():
        print(f"  {name:28s} {n}")
    print(f"  river plots {sum(1 for t in tiles if t['river_mask'])}, cliff plots "
          f"{sum(1 for t in tiles if t['cliff_mask'])}, lake plots {sum(1 for t in tiles if t['lake'])}")
    if args.out:
        args.out.write_text(json.dumps({"width": args.width, "height": args.height,
                                        "plots": tiles, "cities": towns,
                                        "policies": slotted_policies(blob, names),
                                        "governors": governors(blob, names)}), encoding="utf-8")
    if args.tiles_chunk:
        args.tiles_chunk.write_text(json.dumps(tiles_chunk(tiles, args.width, args.height, args.turn)),
                                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

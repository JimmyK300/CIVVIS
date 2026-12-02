"""Read the map out of a Civilization VI ``.Civ6Save`` without the game.

A save is a ``CIV6`` header followed by zlib streams. The game state is one
stream split into 64 KiB chunks, each preceded by a 4-byte little-endian
length (65536 for every chunk but the last). Inside it, the plots are a count
(width x height, uint32) followed by one variable-length record per plot in
row-major order (index = y * width + x).

Record fields decoded so far (offsets from the record start):

  12  terrain type hash      16  feature hash (0xFFFFFFFF = none)
  22  continent hash         27  resource hash   31  resource count (byte)
  33  improvement hash       42-44  probable river edges (255 = none)

Hashes are the ``Types.Hash`` values of the game's compiled database, so a
copy of ``DebugGameplay.sqlite`` turns them into names. Records are 55 bytes
plus optional blocks (79, 99, ... bytes); the next record is found by the
next terrain hash, which is how all 5760 plots of a Large map parse.

Validated (2026-12-02) on the owner's second game, ``AutoSave_0001``: of
11486 land-unit positions logged in that game's ``AStar_GC.log``, 98% fall on
passable land at ``y * 96 + x`` (50% with column-major order). Rivers,
cliffs and the flag bytes 45-51 are not confirmed. Units, cities and players
are in the same stream and not decoded.

Usage:
  python tools/civ6_save_map.py SAVE.Civ6Save --cache DebugGameplay.sqlite \
      [--width 96 --height 60] [--out map.json]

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


def u32(blob: bytes, offset: int) -> int:
    return struct.unpack("<I", blob[offset:offset + 4])[0]


def plots(blob: bytes, names: dict[int, tuple[str, str]], width: int, height: int) -> list[dict]:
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
        length = None
        if index == count - 1:
            length = 55
        else:
            for trial in range(55, 400):
                terrain = u32(blob, offset + trial + 12)
                feature = u32(blob, offset + trial + 16)
                if kind(terrain) == "KIND_TERRAIN" and (
                        feature == NONE or kind(feature) == "KIND_FEATURE"):
                    length = trial
                    break
        if length is None:
            raise ValueError(f"cannot find the record after plot {index} at {offset}")
        name = lambda value: None if value == NONE else names.get(value, (hex(value),))[0]  # noqa: E731
        out.append({
            "x": index % width, "y": index // width,
            "terrain": name(u32(blob, offset + 12)),
            "feature": name(u32(blob, offset + 16)),
            "continent": name(u32(blob, offset + 22)),
            "resource": name(u32(blob, offset + 27)),
            "resource_count": blob[offset + 31],
            "improvement": name(u32(blob, offset + 33)),
            "river_edges_probable": [b for b in blob[offset + 42:offset + 45] if b != 255],
            "flags_45_51": list(blob[offset + 45:offset + 52]),
            "record_bytes": length,
        })
        offset += length
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("save", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=60)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    blob = game_state(args.save.read_bytes())
    tiles = plots(blob, type_names(args.cache), args.width, args.height)
    terrain = collections.Counter(t["terrain"] for t in tiles)
    print(f"{len(tiles)} plots; state stream {len(blob)} bytes")
    for name, n in terrain.most_common():
        print(f"  {name:28s} {n}")
    if args.out:
        args.out.write_text(json.dumps({"width": args.width, "height": args.height,
                                        "plots": tiles}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

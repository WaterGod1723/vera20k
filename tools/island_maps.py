#!/usr/bin/env python3
"""Generate five 10-player naval island maps for VERA20k (TEMPERATE theater).

Each map is an original skirmish/multiplayer layout built from retail
temperate theater tiles read from the player's own Yuri's Revenge install:
rolling grass islands with real Sand Shoreline pieces, varied open water,
ore on every home island, contested gem/oil islands, and low wood bridges
connecting part of the islands.  The map is a normal `.map` file: put the
output files into VERA20k's `Maps` folder.

Usage (from the checkout root, Python 3.11+):
    python -m tools.island_maps --out "%LOCALAPPDATA%/VERA20k/Maps"
    python -m tools.island_maps --out build/maps --game-dir "F:/.../ra2"
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import random
import struct
import sys
from pathlib import Path

from tools.mix_reader import MixArchive, mix_id
from tools.render_depth_fixture import pack_lcw, pack_lzo

CLEAR = 0
GREEN = 493  # temperate sand base (kept for optional beach accents)
WATER_BASE = 314
SHORE_BASE = 89
ORE_OVERLAYS = list(range(102, 122))   # TIB01..TIB20
GEM_OVERLAYS = list(range(27, 39))     # GEM01..GEM12

# Shore tiling tables, from src/map/rmg/phases/shore.rs (theater-independent).
PIECE_ORIENT = [4, 4, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0,
                7, 7, 6, 6, 6, 6, 6, 6, 5, 5, 3, 3, 1, 1, 7, 7, 5, 5, 4, 4]
PIECE_ANCHOR = [(0, -1), (0, -1), (0, -1), (0, -1), (0, -2), (-1, -2), (-1, -1),
                (-1, -1), (-1, 0), (-1, 0), (-1, 0), (-1, 0), (-2, -1), (-2, 0),
                (-1, 0), (-1, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-1, 0),
                (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, -1), (0, 0),
                (0, -1), (0, -1), (-1, -1), (-1, -1), (-1, 0), (-1, 0), (0, 0),
                (0, 0), (0, -1), (0, -1), (0, 0), (0, 0)]
BIT_N, BIT_NE, BIT_E, BIT_SE, BIT_S, BIT_SW, BIT_W, BIT_NW = (
    0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40)


HOMES = 10


def _cache_dir() -> Path:
    import tempfile
    return Path(tempfile.gettempdir()) / 'vera20k-island-maps'


def _game_dir(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    for base in [Path.cwd(), Path(__file__).resolve().parents[1]]:
        ini = base / 'VERA.INI'
        if ini.is_file():
            for line in ini.read_text(encoding='utf-8', errors='replace').splitlines():
                if line.strip().lower().startswith('gamedir='):
                    return Path(line.split('=', 1)[1].strip().strip('"'))
    profile = Path.home() / 'AppData/Local/VERA20k/VERA.INI'
    if profile.is_file():
        for line in profile.read_text(encoding='utf-8', errors='replace').splitlines():
            if line.strip().lower().startswith('gamedir='):
                return Path(line.split('=', 1)[1].strip().strip('"'))
    for root in ('F:/', 'C:/', 'D:/', 'E:/'):
        base = Path(root)
        if not base.exists():
            continue
        for p in base.iterdir():
            if p.is_dir():
                for cand in (p, p / 'ra2'):
                    if (cand / 'ra2md.mix').is_file():
                        return cand
    raise SystemExit('cannot find the retail game; pass --game-dir pointing at the ra2 folder')


def _read_temperate_mix(game: Path) -> dict[int, bytes]:
    cache = _cache_dir() / 'isotemp.json'
    if cache.is_file():
        raw = json.loads(cache.read_text())
        return {int(k) & 0xffffffff: bytes.fromhex(v) for k, v in raw.items()}
    data = None
    for arc in ('ra2.mix', 'ra2md.mix'):
        p = game / arc
        if not p.is_file():
            continue
        a = MixArchive(p)
        for e in a.entries:
            if e.id == mix_id('isotemp.mix'):
                data = a.read(e)
                break
        a.close()
        if data:
            break
    if not data:
        raise SystemExit('isotemp.mix not found in the retail game')
    out = _cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / 'isotemp.mix'
    tmp.write_bytes(data)
    a = MixArchive(tmp)
    files = {e.id & 0xffffffff: a.read(e) for e in a.entries}
    a.close()
    cache.write_text(json.dumps({str(k): v.hex() for k, v in files.items()}))
    return files


def load_tmp_blocks(game: Path) -> dict[int, tuple[int, int, list]]:
    """Tile id -> (width, height, subtile list of (height, terrain, slope)|None)."""
    cache = _cache_dir() / 'temperate_blocks.json'
    if cache.is_file():
        raw = json.loads(cache.read_text())
        return {int(k): (v[0], v[1], [tuple(x) if x else None for x in v[2]])
                for k, v in raw.items()}
    files = _read_temperate_mix(game)
    blocks = {}

    def add(name: str, tile: int) -> None:
        data = files.get(mix_id(name) & 0xffffffff)
        if data is None:
            return
        w, h, _, _ = struct.unpack_from('<4I', data, 0)
        offs = struct.unpack_from('<%dI' % (w * h), data, 16)
        subs = []
        for o in offs:
            if o == 0:
                subs.append(None)
            else:
                b = data[o:o + 52]
                subs.append((b[40], b[41], b[42]))
        blocks[tile] = (w, h, subs)

    for i in range(42):
        add(f'shore{i + 1:02d}.tem', SHORE_BASE + i)
    for i in range(14):
        add(f'water{i + 1:02d}.tem', WATER_BASE + i)
    cache.write_text(json.dumps({str(k): list(v) for k, v in blocks.items()}))
    return blocks


class IslandMap:
    def __init__(self, size: int, seed: int) -> None:
        self.N = size
        self.rng = random.Random(seed)
        self.cells: dict[tuple[int, int], list[int]] = {}
        self.overlay: dict[tuple[int, int], tuple[int, int]] = {}
        self.terrain_objs: dict[tuple[int, int], str] = {}
        self.structures: list[tuple[str, str, int, int]] = []
        self.waypoints: list[tuple[int, int]] = []
        self.bridges: list[tuple[str, int, int, int]] = []
        self.islands: list[dict] = []
        self.reserved: set[tuple[int, int]] = set()
        self.pending_huts: list[tuple[int, int]] = []

    # ---- geometry -------------------------------------------------------
    def in_diamond(self, x: int, y: int) -> bool:
        n = self.N
        return n < x + y <= 3 * n and abs(x - y) < n

    def tile(self, x: int, y: int) -> int:
        c = self.cells.get((x, y))
        return c[0] if c else -1

    def to_cell(self, u: float, t: float) -> tuple[int, int]:
        w = self.N + 2 * t
        x = int(round((w + u) / 2))
        y = int(round((w - u) / 2))
        x += (x + y - self.N) & 1
        return x, y

    def init_water(self) -> None:
        n = self.N
        for x in range(0, 2 * n + 1):
            for y in range(0, 2 * n + 1):
                if self.in_diamond(x, y):
                    self.cells[(x, y)] = [WATER_BASE, 0, 0]

    def island_mask(self, spec: dict) -> set[tuple[int, int]]:
        u0, t0, ru, rt = spec['u'], spec['t'], spec['ru'], spec['rt']
        seed = spec.get('seed', 1)
        ph = [((seed * 37 + k * 53) % 360) * math.pi / 180 for k in range(4)]
        amp = spec.get('rough', 0.10)
        pad = spec.get('pad', 0.0)
        out = set()
        n = self.N
        for (x, y) in self.cells:
            u = x - y
            t = (x + y - n) / 2.0
            du = (u - u0) / ru
            dt = (t - t0) / rt
            d = math.hypot(du, dt)
            if d > 1.6:
                continue
            ang = math.atan2(dt, du)
            rad = 1.0 + amp * (0.55 * math.sin(3 * ang + ph[0]) +
                               0.30 * math.sin(5 * ang + ph[1]) +
                               0.25 * math.sin(7 * ang + ph[2]) +
                               0.15 * math.sin(2 * ang + ph[3]))
            if d < rad or d < pad:
                out.add((x, y))
        return out

    def add_island(self, spec: dict) -> set[tuple[int, int]]:
        cells = self.island_mask(spec)
        for x, y in cells:
            self.cells[(x, y)] = [CLEAR, 0, 0]
        spec = dict(spec)
        spec['cells'] = cells
        self.islands.append(spec)
        return cells

    # ---- shore tiling (port of src/map/rmg/phases/shore.rs) -------------
    @staticmethod
    def is_water(tile: int) -> bool:
        return WATER_BASE <= tile < WATER_BASE + 14

    @staticmethod
    def is_shore(tile: int) -> bool:
        return SHORE_BASE <= tile < SHORE_BASE + 42

    @staticmethod
    def is_clear(tile: int) -> bool:
        return tile == 0 or tile == 65535

    def compute_mask(self, x: int, y: int, mode: int) -> int:
        c = self.cells.get((x, y))
        if c is None or not self.in_diamond(x, y):
            return 0
        t = c[0]
        self_water = self.is_water(t)
        if mode == 0 and not self.is_clear(t):
            return 0
        if mode == 1 and self_water:
            return 0
        mask = 0
        for dx, dy, bit in ((0, -1, BIT_N), (1, -1, BIT_NE), (1, 0, BIT_E),
                            (1, 1, BIT_SE), (0, 1, BIT_S), (-1, 1, BIT_SW),
                            (-1, 0, BIT_W), (-1, -1, BIT_NW)):
            nb = self.cells.get((x + dx, y + dy))
            wet = self_water if nb is None else self.is_water(nb[0])
            if wet:
                mask |= bit
        return mask

    def run_length(self, x: int, y: int, walk_dir: int, water_dir: int) -> int:
        steps = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
        ax, ay = x + steps[walk_dir][0], y + steps[walk_dir][1]
        bx, by = ax + steps[water_dir][0], ay + steps[water_dir][1]
        length = 1
        while True:
            a_water = self.is_water(self.tile(ax, ay))
            b_water = self.is_water(self.tile(bx, by))
            if a_water or not b_water:
                break
            length += 1
            ax += steps[walk_dir][0]
            ay += steps[walk_dir][1]
            bx += steps[walk_dir][0]
            by += steps[walk_dir][1]
        return length

    def place_block(self, tile: int, origin: tuple[int, int], level: int,
                    window: tuple[int, int], blocks: dict) -> bool:
        block = blocks.get(tile)
        if not block:
            return False
        w, h, subs = block
        ox, oy = origin
        for j in range(h):
            for i in range(w):
                tx, ty = ox + i, oy + j
                if not self.in_diamond(tx, ty):
                    continue
                sub = subs[j * w + i]
                if sub is None:
                    continue
                target = self.tile(tx, ty)
                if target == -1:
                    continue
                if self.is_clear(target) or (window[0] <= target <= window[1]):
                    self.cells[(tx, ty)] = [tile, j * w + i, (level + sub[0]) & 0xFF]
                else:
                    return False
        return True

    def place_shore_piece(self, x: int, y: int, piece: int, window: tuple[int, int],
                          blocks: dict) -> None:
        tile = SHORE_BASE + piece - 1
        adx, ady = PIECE_ANCHOR[piece - 1]
        level = self.cells[(x, y)][2]
        self.place_block(tile, (x + adx, y + ady), level, window, blocks)

    def shore_pass(self, blocks: dict) -> None:
        """Select and stamp shore pieces; smooth coastline shape guaranteed."""
        coords = [xy for xy in sorted(self.cells) if self.in_diamond(*xy)]
        for variant in (1, 2):
            for x, y in coords:
                r = self.rng.randrange(5)
                m = self.compute_mask(x, y, 1 if variant == 2 else 0)
                if m == 0:
                    continue
                if variant == 2:
                    if (m & (BIT_N | BIT_W)) == (BIT_N | BIT_W):
                        if (m & (BIT_NE | BIT_SW)) == (BIT_NE | BIT_SW):
                            piece = (r & 1) + 0x17
                        elif m & BIT_NE:
                            piece = 0x15
                        else:
                            piece = 0x1E
                    elif (m & (BIT_N | BIT_E)) == (BIT_N | BIT_E):
                        if (m & (BIT_NW | BIT_SE)) == (BIT_NW | BIT_SE):
                            piece = (r & 1) + 0x0F
                        elif m & BIT_SE:
                            piece = 0x0E
                        else:
                            piece = 0x16
                    elif (m & (BIT_S | BIT_E)) == (BIT_S | BIT_E):
                        if (m & (BIT_NE | BIT_SW)) == (BIT_NE | BIT_SW):
                            piece = (r & 1) + 7
                        elif m & BIT_NE:
                            piece = 0x0D
                        else:
                            piece = 6
                    elif (m & (BIT_S | BIT_W)) == (BIT_S | BIT_W):
                        if (m & (BIT_NW | BIT_SE)) == (BIT_NW | BIT_SE):
                            piece = (r & 1) + 0x1F
                        elif m & BIT_SE:
                            piece = 5
                        else:
                            piece = 0x1D
                    else:
                        continue
                    window = (SHORE_BASE, SHORE_BASE + 0x29)
                else:
                    if m & BIT_E:
                        length = self.run_length(x, y, 4, 2)
                        if ((length & 1) == 1 and (m & BIT_N) == 0) or (m & BIT_SE) == 0 or (m & (BIT_S | BIT_SW)) != 0:
                            piece = 0x0C
                        else:
                            piece = r % 3 + 9
                    elif m & BIT_W:
                        length = self.run_length(x, y, 4, 6)
                        if ((length & 1) == 1 and (m & BIT_N) == 0) or (m & BIT_SW) == 0 or (m & (BIT_S | BIT_SE)) != 0:
                            piece = 0x1C
                        else:
                            piece = r % 3 + 0x19
                    elif m & BIT_S:
                        length = self.run_length(x, y, 2, 4)
                        if (length & 1) == 1 or (m & BIT_SE) == 0 or (m & (BIT_NE | BIT_E)) != 0:
                            piece = 4
                        else:
                            piece = r % 3 + 1
                    elif m & BIT_N:
                        length = self.run_length(x, y, 2, 0)
                        if (length & 1) == 1 or (m & BIT_NE) == 0 or (m & (BIT_E | BIT_SE)) != 0:
                            piece = 0x14
                        else:
                            piece = r % 3 + 0x11
                    elif m & BIT_NE:
                        piece = (r & 1) + 0x23
                    elif m & BIT_SE:
                        piece = (r & 1) + 0x21
                    elif m & BIT_SW:
                        piece = (r & 1) + 0x27
                    elif m & BIT_NW:
                        piece = (r & 1) + 0x25
                    else:
                        continue
                    window = (0, 0)
                self.place_shore_piece(x, y, piece, window, blocks)

    def finalize_water(self, blocks: dict) -> None:
        coords = [xy for xy in sorted(self.cells) if self.in_diamond(*xy)]
        for x, y in coords:
            c = self.cells.get((x, y))
            if not c or c[0] != WATER_BASE or c[1] != 0:
                continue
            cluster = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
            ok = all(q in self.cells and self.in_diamond(*q)
                     and self.cells[q][0] == WATER_BASE and self.cells[q][1] == 0
                     for q in cluster)
            if ok and self.rng.randrange(10) != 0:
                variant = self.rng.randrange(6)
                w, h, _ = blocks[WATER_BASE + variant]
                for j in range(h):
                    for i in range(w):
                        self.cells[(x + i, y + j)] = [WATER_BASE + variant, j * w + i, 0]
            else:
                band = self.rng.randrange(6)
                self.cells[(x, y)] = [WATER_BASE + 8 + band, 0, 0]

    # ---- placement helpers ---------------------------------------------
    def near_waypoint(self, x: int, y: int, dist: int) -> bool:
        for wx, wy in self.waypoints:
            u = (x - y) - (wx - wy)
            t = ((x + y) - (wx + wy)) / 2.0
            if math.hypot(u, t) < dist:
                return True
        return False

    def add_ore(self, cells, pool=ORE_OVERLAYS) -> int:
        added = 0
        for x, y in cells:
            if (x, y) in self.overlay or (x, y) in self.reserved:
                continue
            if self.tile(x, y) != CLEAR:
                continue
            self.overlay[(x, y)] = (self.rng.choice(pool), self.rng.randint(3, 11))
            added += 1
        return added

    def field_cells(self, cx: int, cy: int, radius: int, avoid_waypoint: int = 0):
        cells = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius + self.rng.uniform(-0.8, 0.8) * radius:
                    x, y = cx + dx, cy + dy
                    if self.tile(x, y) != CLEAR:
                        continue
                    if (x, y) in self.overlay or (x, y) in self.terrain_objs:
                        continue
                    if (x, y) in self.reserved:
                        continue
                    if avoid_waypoint and self.near_waypoint(x, y, avoid_waypoint):
                        continue
                    cells.append((x, y))
        return cells

    def ore_field(self, cx: int, cy: int, radius: int, pool=ORE_OVERLAYS,
                  avoid_waypoint: int = 0) -> int:
        cells = self.field_cells(cx, cy, radius, avoid_waypoint)
        return self.add_ore(cells, pool)

    def home_ore(self, spec: dict, r: int) -> None:
        cx, cy = self.to_cell(spec['u'], spec['t'])
        # two fields symmetric about the island, toward its seaward flanks
        placed = 0
        for ang_deg in (35, 145, 215, 325, 90, 270, 0, 180):
            if placed >= 2:
                break
            a = math.radians(ang_deg + spec.get('seed', 0) * 17) % (2 * math.pi)
            fu = spec['u'] + math.cos(a) * spec['ru'] * 0.58
            ft = spec['t'] + math.sin(a) * spec['rt'] * 0.58
            fx, fy = self.to_cell(fu, ft)
            cells = self.field_cells(fx, fy, 3, avoid_waypoint=int(spec['ru'] * 0.42))
            if len(cells) >= 10:
                self.add_ore(cells, ORE_OVERLAYS)
                placed += 1
        # If noise left fewer than two fields, fall back to a small patch.
        if placed < 2:
            for dx, dy in ((8, 0), (-8, 0), (0, 8), (0, -8)):
                if placed >= 2:
                    break
                x, y = cx + dx, cy + dy
                if self.tile(x, y) == CLEAR:
                    cells = self.field_cells(x, y, 3, avoid_waypoint=int(spec['ru'] * 0.42))
                    if len(cells) >= 8:
                        self.add_ore(cells, ORE_OVERLAYS)
                        placed += 1

    def tree_grove(self, cells: set[tuple[int, int]], count: int,
                   clear_radius: int = 0) -> None:
        cand = [xy for xy in cells
                if self.tile(*xy) == CLEAR and xy not in self.overlay
                and xy not in self.terrain_objs and xy not in self.reserved
                and not (clear_radius and self.near_waypoint(*xy, clear_radius))]
        self.rng.shuffle(cand)
        for x, y in cand[:count]:
            self.terrain_objs[(x, y)] = f'TREE{self.rng.randint(1, 20):02d}'

    def add_structure(self, kind: str, x: int, y: int, owner: str = 'Neutral') -> bool:
        if self.tile(x, y) != CLEAR or (x, y) in self.overlay or (x, y) in self.terrain_objs:
            return False
        self.structures.append((owner, kind, x, y))
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                self.reserved.add((x + dx, y + dy))
        return True

    # ---- bridges (low wood deck overlays + repair huts) -----------------
    def low_bridge_ew(self, ca: tuple[int, int], cb: tuple[int, int]) -> bool:
        ax, ay = ca
        bx, by = cb
        if bx < ax:
            ax, bx = bx, ax
        my = (ay + by) // 2
        midx = (ax + bx) // 2
        # find a water gap around midx on row my
        run = self._water_run_x(my, midx, ax - 4, bx + 4)
        if not run:
            nearest = None
            for off in range(1, 9):
                for cand in (midx - off, midx + off):
                    r = self._water_run_x(my, cand, ax - 4, bx + 4)
                    if r:
                        nearest = r
                        break
                if nearest:
                    break
            run = nearest or (midx - 2, midx + 2)
        y0 = my - 1
        x0, x1 = run
        if x1 - x0 > 9:
            c = (x0 + x1) // 2
            x0, x1 = c - 3, c + 3
        if x1 - x0 < 2:
            x0, x1 = midx - 2, midx + 2
        for y in range(y0, y0 + 3):
            r = self._water_run_x(y, midx, ax - 2, bx + 2)
            if r:
                x0 = min(x0, r[0])
                x1 = max(x1, r[1])
        # Normalise the channel: the deck spans water x0..x1, banks are land.
        for y in range(y0, y0 + 3):
            for x in range(x0 - 1, x1 + 2):
                if not self.in_diamond(x, y):
                    continue
                if x0 <= x <= x1:
                    self.cells[(x, y)] = [WATER_BASE, 0, 0]
                elif self.tile(x, y) != CLEAR:
                    self.cells[(x, y)] = [CLEAR, 0, 0]
        for yy in range(y0, y0 + 3):
            for xx in range(x0, x1 + 1):
                if not self.is_water(self.tile(xx, yy)):
                    return False
                if xx == x0:
                    oid = 0x5E
                elif xx == x1:
                    oid = 0x5C
                else:
                    oid = 0x4A + (xx % 4)
                self.overlay[(xx, yy)] = (oid, yy - y0)
        self.bridges.append(('EW', x0, x1, y0))
        # reserve bridge banks against trees/ore, then place one CABHUT each end
        for yy in range(y0 - 1, y0 + 4):
            for xx in list(range(x0 - 3, x0)) + list(range(x1 + 1, x1 + 4)):
                self.reserved.add((xx, yy))
        self.pending_huts.append((x0 - 2, y0 + 1))
        self.pending_huts.append((x1 + 2, y0 + 1))
        return True

    def low_bridge_ns(self, ca: tuple[int, int], cb: tuple[int, int]) -> bool:
        ax, ay = ca
        bx, by = cb
        if by < ay:
            ay, by = by, ay
        mx = (ax + bx) // 2
        midy = (ay + by) // 2
        run = self._water_run_y(mx, midy, ay - 4, by + 4)
        if not run:
            nearest = None
            for off in range(1, 9):
                for cand in (midy - off, midy + off):
                    r = self._water_run_y(mx, cand, ay - 4, by + 4)
                    if r:
                        nearest = r
                        break
                if nearest:
                    break
            run = nearest or (midy - 2, midy + 2)
        x0 = mx - 1
        y0, y1 = run
        if y1 - y0 > 9:
            c = (y0 + y1) // 2
            y0, y1 = c - 3, c + 3
        if y1 - y0 < 2:
            y0, y1 = midy - 2, midy + 2
        for x in range(x0, x0 + 3):
            r = self._water_run_y(x, midy, ay - 2, by + 2)
            if r:
                y0 = min(y0, r[0])
                y1 = max(y1, r[1])
        for x in range(x0, x0 + 3):
            for y in range(y0 - 1, y1 + 2):
                if not self.in_diamond(x, y):
                    continue
                if y0 <= y <= y1:
                    self.cells[(x, y)] = [WATER_BASE, 0, 0]
                elif self.tile(x, y) != CLEAR:
                    self.cells[(x, y)] = [CLEAR, 0, 0]
        for xx in range(x0, x0 + 3):
            for yy in range(y0, y1 + 1):
                if not self.is_water(self.tile(xx, yy)):
                    return False
                if yy == y0:
                    oid = 0x60
                elif yy == y1:
                    oid = 0x62
                else:
                    oid = 0x53 + (yy % 4)
                self.overlay[(xx, yy)] = (oid, xx - x0)
        self.bridges.append(('NS', x0, x0 + 2, y0, y1))
        for xx in range(x0 - 1, x0 + 4):
            for yy in list(range(y0 - 3, y0)) + list(range(y1 + 1, y1 + 4)):
                self.reserved.add((xx, yy))
        self.pending_huts.append((x0 + 1, y0 - 2))
        self.pending_huts.append((x0 + 1, y1 + 2))
        return True

    def _water_run_x(self, y: int, x: int, lo: int, hi: int):
        if not self.is_water(self.tile(x, y)):
            return None
        x0 = x
        while x0 - 1 >= lo and self.is_water(self.tile(x0 - 1, y)):
            x0 -= 1
        x1 = x
        while x1 + 1 <= hi and self.is_water(self.tile(x1 + 1, y)):
            x1 += 1
        return x0, x1

    def _water_run_y(self, x: int, y: int, lo: int, hi: int):
        if not self.is_water(self.tile(x, y)):
            return None
        y0 = y
        while y0 - 1 >= lo and self.is_water(self.tile(x, y0 - 1)):
            y0 -= 1
        y1 = y
        while y1 + 1 <= hi and self.is_water(self.tile(x, y1 + 1)):
            y1 += 1
        return y0, y1

    def place_pending_huts(self) -> None:
        for hx, hy in self.pending_huts:
            for r in range(0, 4):
                done = False
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        if max(abs(dx), abs(dy)) != r:
                            continue
                        x, y = hx + dx, hy + dy
                        if self.tile(x, y) == CLEAR and (x, y) not in self.overlay and (x, y) not in self.terrain_objs:
                            self.add_structure('CABHUT', x, y)
                            done = True
                            break
                    if done:
                        break
                if done:
                    break

    # ---- preview --------------------------------------------------------
    def preview_rgb(self, width: int = 240, height: int = 150) -> bytes:
        n = self.N
        px = bytearray(width * height * 3)
        wp = {p: i for i, p in enumerate(self.waypoints)}
        for py in range(height):
            for pxi in range(width):
                u = (pxi + 0.75) / width * 2 * n - n
                t = (py + 0.5) / height * n
                w = n + 2 * t
                x = int((w + u) / 2)
                y = int((w - u) / 2)
                r, g, b = 10, 14, 22
                if self.in_diamond(x, y):
                    c = self.cells.get((x, y))
                    if c is None:
                        pass
                    elif self.is_water(c[0]):
                        r, g, b = (28, 64, 108)
                    elif self.is_shore(c[0]):
                        r, g, b = (212, 192, 142)
                    else:
                        r, g, b = (83, 124, 63)
                    if (x, y) in self.overlay:
                        oid, _ = self.overlay[(x, y)]
                        if 74 <= oid <= 101:
                            r, g, b = (158, 116, 64)
                        elif oid in GEM_OVERLAYS:
                            r, g, b = (178, 94, 214)
                        else:
                            r, g, b = (226, 180, 62)
                    if (x, y) in self.terrain_objs:
                        r, g, b = (38, 82, 44)
                    if (x, y) in self.structures:
                        r, g, b = (180, 180, 190)
                    if (x, y) in wp:
                        idx = wp[(x, y)]
                        r, g, b = (240, 64, 64) if idx % 2 == 0 else (250, 224, 90)
                o = (py * width + pxi) * 3
                px[o], px[o + 1], px[o + 2] = r, g, b
        return bytes(px)

    # ---- writing --------------------------------------------------------
    def to_text(self, name: str, briefing: str, author: str = 'VERA20k',
                category: str = 'Naval') -> str:
        n = self.N
        raw = bytearray()
        for y in range(0, 2 * n + 1):
            for x in range(0, 2 * n + 1):
                c = self.cells.get((x, y))
                if c is None:
                    continue
                raw += struct.pack('<hHiBBB', x, y, c[0], c[1], c[2], 0)
        width = 512 if 2 * n <= 512 else 1024
        overlay = bytearray(b'\xff' * (width * width))
        overlay_data = bytearray(width * width)
        for (x, y), (oid, dens) in self.overlay.items():
            if x < width and y < width:
                overlay[y * width + x] = oid
                overlay_data[y * width + x] = dens
        wps = '\n'.join(f'{i}={ry * 1000 + rx}' for i, (rx, ry) in enumerate(self.waypoints))
        terrain = '\n'.join(f'{ry * 1000 + rx}={nm}' for (rx, ry), nm in
                            sorted(self.terrain_objs.items(), key=lambda kv: (kv[0][1], kv[0][0])))
        structures = ''
        if self.structures:
            lines = []
            for i, (owner, stype, sx, sy) in enumerate(self.structures):
                lines.append(f'{i}={owner},{stype},256,{sx},{sy},0,None,0,0,1,0,0,None,None,None,0,0')
            structures = '[Structures]\n' + '\n'.join(lines) + '\n\n'
        pw, ph = 240, 150
        rgb = self.preview_rgb(pw, ph)
        header_points = []
        for idx, (wx, wy) in enumerate(self.waypoints, 1):
            hu = wx - wy
            hv = wx + wy - n
            header_points.append(f'Waypoint{idx}={2 * hu},{hv}')
        header = ('[Header]\n'
                  f'StartX={-2 * n}\nStartY=0\nWidth={4 * n}\nHeight={2 * n}\n'
                  f'NumberStartingPoints={len(self.waypoints)}\n'
                  + '\n'.join(header_points) + '\n')
        return f'''[Basic]
Name={name}
Author={author}
Briefing={briefing}
Theme=No theme
Percent=0
GameMode=standard, meatgrind, navalwar, nukewar, airwar, megawealth, duel, cooperative, teamgame
InitTime=10000
Official=no
EndOfGame=no
FreeRadar=no
MaxPlayer=10
MinPlayer=2
SkipScore=no
MaxPlayers=10
MinPlayers=2
SkipMapSelect=no
TrainCrate=no
TruckCrate=no
OneTimeOnly=no
CarryOverCap=0
NewINIFormat=4
MultiplayerOnly=1
TiberiumGrowthEnabled=yes
VeinGrowthEnabled=no
IceGrowthEnabled=no
TiberiumDeathToVisceroid=no
IgnoreGlobalAITriggers=yes

{header}
[Map]
Theater=TEMPERATE
Size=0,0,{n},{n}
LocalSize=2,4,{n - 4},{n - 6}

[Houses]
0=Americans
1=Alliance
2=French
3=Germans
4=British
5=Africans
6=Arabs
7=Confederation
8=Russians
9=GDI
10=Nod
11=Neutral
12=Special

[Lighting]
Ambient=1.0
Red=1.0
Green=1.0
Blue=1.0
Ground=0.0
Level=0.032

[Preview]
Size=0,0,{pw},{ph}

[PreviewPack]
{pack_lzo(rgb)}

[Waypoints]
{wps}

[Terrain]
{terrain}

{structures}[OverlayPack]
{pack_lcw(bytes(overlay))}

[OverlayDataPack]
{pack_lcw(bytes(overlay_data))}

[IsoMapPack5]
{pack_lzo(bytes(raw))}
'''


# ---------------------------------------------------------------------------
# Map layouts

def _nearest_clear(m: IslandMap, cells, u: float, t: float):
    cx, cy = m.to_cell(u, t)
    best = None
    for (x, y) in cells:
        d = (x - cx) ** 2 + (y - cy) ** 2
        if best is None or d < best[0]:
            best = (d, (x, y))
    return best[1]


class Layout:
    def __init__(self, name: str, briefing: str, size: int, seed: int):
        self.name = name
        self.briefing = briefing
        self.m = IslandMap(size, seed)
        self.m.init_water()
        self.homes: list[dict] = []
        self.extras: list[dict] = []
        self.pairs: list[tuple[dict, dict, str]] = []

    def pair(self, u: float, t: float, kind: str, r: float, seed: int,
             gap: float = 5.5) -> None:
        d = round(1.789 * r + gap)
        du = d if kind == 'EW' else -d
        a = dict(u=u, t=t, ru=r, rt=r, seed=seed, pad=0.50, rough=0.08)
        b = dict(u=u + du, t=t + d / 2.0, ru=r, rt=r, seed=seed + 113,
                 pad=0.50, rough=0.08)
        ca = self.m.add_island(a)
        cb = self.m.add_island(b)
        a['cells'] = ca
        b['cells'] = cb
        a['centroid'] = (u, t)
        b['centroid'] = (u + du, t + d / 2.0)
        self.homes.extend([a, b])
        self.pairs.append((a, b, kind))

    def extra(self, u: float, t: float, r: float, seed: int, *,
              gems: bool = False, oil: bool = False,
              trees: int = 20, rough: float = 0.12) -> None:
        spec = dict(u=u, t=t, ru=r, rt=r, seed=seed, pad=0.0, rough=rough,
                    gems=gems, oil=oil, trees=trees)
        spec['cells'] = self.m.add_island(spec)
        self.extras.append(spec)

    def finish(self) -> IslandMap:
        m = self.m
        # 1. Player starts at the centre of each home island, in declared order.
        m.waypoints = [_nearest_clear(m, h['cells'], h['u'], h['t']) for h in self.homes]
        # 2. Bridges normalise their channels and stamp low wood deck overlays.
        for a, b, kind in self.pairs:
            ca = m.to_cell(a['u'], a['t'])
            cb = m.to_cell(b['u'], b['t'])
            ok = m.low_bridge_ew(ca, cb) if kind == 'EW' else m.low_bridge_ns(ca, cb)
            if not ok:
                raise RuntimeError(f'{self.name}: bridge failed near {ca} {cb}')
        # 3. Shore pieces, water variation, then bridge repair huts on dry land.
        m.shore_pass(self.blocks)
        m.finalize_water(self.blocks)
        m.place_pending_huts()
        # 4. Objective islands: oil derrik at the centre, gems around it.
        for spec in self.extras:
            cx, cy = m.to_cell(spec['u'], spec['t'])
            if spec.get('oil'):
                for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                    if m.tile(cx + dx, cy + dy) == CLEAR:
                        m.add_structure('CAOILD', cx + dx, cy + dy)
                        break
            if spec.get('gems'):
                rad = max(2, min(5, int(spec['ru'] * 0.45)))
                m.ore_field(cx, cy, rad, GEM_OVERLAYS)
            if spec.get('trees'):
                m.tree_grove(spec['cells'], spec['trees'])
        # 5. Ore on every home island, keeping the spawn pad clear.
        for h in self.homes:
            m.home_ore(h, h['ru'])
            m.tree_grove(h['cells'], 16, clear_radius=9)
        # Keep bridges and structures free of trees.
        for xy in list(m.terrain_objs):
            if xy in m.reserved:
                del m.terrain_objs[xy]
        return m


def build_twin_atolls(game_blocks) -> tuple[str, str, IslandMap]:
    L = Layout('Twin Atolls',
               'Ten islands form five bridge-linked pairs around a central gem island. '
               'Hold your paired neighbour, contest the middle with a fleet, and break the outer sea lanes.',
               170, 20261)
    L.pair(-126, 42, 'EW', 18, 3)
    L.pair(90, 42, 'NS', 18, 17)
    L.pair(-128, 88, 'EW', 18, 29)
    L.pair(128, 88, 'NS', 18, 41)
    L.pair(-22, 112, 'EW', 18, 53)
    L.extra(0, 78, 12, 61, gems=True, oil=True, trees=26)
    L.extra(-55, 125, 9, 67, trees=18)
    L.extra(58, 125, 9, 71, gems=True, trees=18)
    L.blocks = game_blocks
    return L.name, L.briefing, L.finish()


def build_coral_crown(game_blocks) -> tuple[str, str, IslandMap]:
    L = Layout('Coral Crown',
               'Five bridged pairs ring a hidden central atoll like a crown. '
               'The inner lagoon is rich in gems and oil; outer channels decide who can reinforce the ring.',
               180, 30341)
    L.pair(-17, 30.5, 'EW', 17, 5)     # top pair
    L.pair(-100, 75, 'NS', 17, 13)
    L.pair(-62, 132, 'EW', 17, 23)
    L.pair(62, 132, 'NS', 17, 31)
    L.pair(100, 75, 'EW', 17, 43)
    L.extra(0, 92, 13, 59, gems=True, oil=True, trees=24)
    L.extra(-45, 70, 8, 61, trees=18)
    L.extra(48, 102, 8, 67, gems=True, trees=18)
    L.blocks = game_blocks
    return L.name, L.briefing, L.finish()


def build_crossroads_straits(game_blocks) -> tuple[str, str, IslandMap]:
    L = Layout('Crossroads Straits',
               'Four island clusters sit in the corners of two wide crossing sea channels. '
               'Each cluster is tied together by bridges; the centre islets are the crossroads everyone must fight for.',
               180, 40451)
    # NW cluster: three islands chained by an EW then a NS bridge.
    d = round(1.789 * 15 + 5.5)
    A = dict(u=-115, t=45, ru=15, rt=15, seed=7, pad=0.50, rough=0.08)
    B = dict(u=-115 + d, t=45 + d / 2, ru=15, rt=15, seed=7 + 113, pad=0.50, rough=0.08)
    C = dict(u=B['u'] - d, t=B['t'] + d / 2, ru=15, rt=15, seed=7 + 227, pad=0.50, rough=0.08)
    for spec in (A, B, C):
        spec['cells'] = L.m.add_island(spec)
        L.homes.append(spec)
    L.pairs.extend([(A, B, 'EW'), (B, C, 'NS')])
    # NE cluster: mirror of NW
    A2 = dict(u=115, t=45, ru=15, rt=15, seed=19, pad=0.50, rough=0.08)
    B2 = dict(u=115 - d, t=45 + d / 2, ru=15, rt=15, seed=19 + 113, pad=0.50, rough=0.08)
    C2 = dict(u=B2['u'] + d, t=B2['t'] + d / 2, ru=15, rt=15, seed=19 + 227, pad=0.50, rough=0.08)
    for spec in (A2, B2, C2):
        spec['cells'] = L.m.add_island(spec)
        L.homes.append(spec)
    L.pairs.extend([(A2, B2, 'NS'), (B2, C2, 'EW')])
    # SW and SE pairs
    L.pair(-95, 120, 'EW', 15, 31)
    L.pair(95, 120, 'NS', 15, 43)
    # central islets
    L.extra(0, 90, 12, 59, gems=True, oil=True, trees=22)
    L.extra(-36, 128, 7, 61, trees=14)
    L.extra(36, 48, 7, 67, gems=True, trees=14)
    L.extra(0, 52, 7, 71, trees=12)
    L.blocks = game_blocks
    return L.name, L.briefing, L.finish()


def build_serpents_spine(game_blocks) -> tuple[str, str, IslandMap]:
    L = Layout("Serpent's Spine",
               'A sinuous spine of five bridge-linked pairs winds across the sea. '
               'Cut the narrow passages between pairs with destroyers and submarines, then land on the gem pockets.',
               190, 50541)
    L.pair(-125, 55, 'EW', 15, 5)
    L.pair(-65, 92, 'NS', 15, 13)
    L.pair(0, 60, 'EW', 15, 21)
    L.pair(65, 105, 'NS', 15, 31)
    L.pair(125, 72, 'EW', 15, 43)
    L.extra(0, 125, 12, 59, gems=True, oil=True, trees=24)
    L.extra(-80, 140, 9, 61, gems=True, trees=18)
    L.extra(85, 142, 9, 67, trees=16)
    L.extra(-15, 27, 7, 71, trees=12)
    L.extra(145, 118, 8, 73, trees=14)
    L.blocks = game_blocks
    return L.name, L.briefing, L.finish()


def build_sunken_temples(game_blocks) -> tuple[str, str, IslandMap]:
    L = Layout('Sunken Temples',
               'Two five-island chains face each other across a wide temple sea. '
               'Three bridges hold each chain together; the central temple islets and flanking shoals are the only way to break the stalemate.',
               190, 60641)
    d = round(1.789 * 15 + 5.5)
    # west chain: 3 long EW + 2 lower EW
    L.pair(-150, 55, 'EW', 15, 3)
    w1 = L.homes[-2]
    w2 = L.homes[-1]
    W3 = dict(u=w2['u'] + d, t=w2['t'] + d / 2, ru=15, rt=15, seed=3 + 227, pad=0.50, rough=0.08)
    W3['cells'] = L.m.add_island(W3)
    L.homes.append(W3)
    L.pairs.append((w2, W3, 'EW'))
    L.pair(-150, 125, 'EW', 15, 17)
    # east chain: mirror NS 3 + lower NS 2
    L.pair(150, 55, 'NS', 15, 29)
    e1 = L.homes[-2]
    e2 = L.homes[-1]
    E3 = dict(u=e2['u'] - d, t=e2['t'] + d / 2, ru=15, rt=15, seed=29 + 227, pad=0.50, rough=0.08)
    E3['cells'] = L.m.add_island(E3)
    L.homes.append(E3)
    L.pairs.append((e2, E3, 'NS'))
    L.pair(150, 125, 'NS', 15, 41)
    L.extra(0, 95, 14, 59, gems=True, oil=True, trees=26)
    L.extra(-38, 55, 8, 61, gems=True, trees=16)
    L.extra(38, 55, 8, 67, trees=16)
    L.extra(0, 150, 9, 71, gems=True, trees=16)
    L.blocks = game_blocks
    return L.name, L.briefing, L.finish()


MAPS = [build_twin_atolls, build_coral_crown, build_crossroads_straits,
        build_serpents_spine, build_sunken_temples]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=None, help='output folder (default: VERA20k profile Maps)')
    parser.add_argument('--game-dir', type=Path, default=None, help='retail YR ra2 folder')
    parser.add_argument('--only', type=str, default=None, help='comma-separated map name substrings')
    args = parser.parse_args(argv)
    game = _game_dir(args.game_dir)
    blocks = load_tmp_blocks(game)
    out = args.out
    if out is None:
        out = Path.home() / 'AppData/Local/VERA20k/Maps'
    out.mkdir(parents=True, exist_ok=True)
    for builder in MAPS:
        name, briefing, m = builder(blocks)
        if args.only and not any(part.strip().lower() in name.lower() for part in args.only.split(',')):
            continue
        fn = name.replace(' ', '_').replace("'", '') + '.map'
        path = out / fn
        text = m.to_text(name, briefing)
        path.write_text(text, encoding='latin-1')
        print(f'{name}: {path} ({path.stat().st_size // 1024} KiB, {len(m.waypoints)} starts, {len(m.bridges)} bridges)')
    return 0


if __name__ == '__main__':
    sys.exit(main())

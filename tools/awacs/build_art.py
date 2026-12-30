"""Build the AWACS Command Helicopter mod art with Blender 5.3 headless.

Run:
    blender.exe -b --factory-startup --python tools/awacs/build_art.py -- --out data/Mods/AWACS

Outputs (all original, procedurally generated; no external images or fonts):
    AWACS.glb          binary glTF 2.0 model: nodes body/shadow plus the body's
                       rotor_main, rotor_tail and radar_dome children, and the
                       body clip that spins the rotors and sweeps the radome,
                       with an embedded 512x512 atlas
    AWACS.mask.png     512x512 RGBA house-colour (red) / unlit (green) mask
    AWACSICON.png      120x96 RGBA opaque cameo (2x the 60x48 game canvas)

Blender axes while modelling: forward/nose = -Y, port +X, up +Z, metres. The
glTF exporter with +Y up maps Blender (x, y, z) to glTF (x, z, -y), so the
model's forward axis is glTF +Z and its height is glTF +Y. The nose is at
Y=-8.0 m and the tail fin trailing edge at Y=+8.0 m, a 16 m body drawn at
ModelSize=580 leptons (36.25 leptons per metre).

Animation clip: 64 keys, one per Foot body frame (IdleRate=1, WalkRate=1);
every channel makes a whole number of turns per loop, so the clip loops
seamlessly:
    rotor_main   2 turns per loop (11.25 degrees a frame, four blades)
    rotor_tail   4 turns per loop (22.50 degrees a frame)
    radar_dome   1 turn  per loop ( 5.625 degrees a frame, a slow sweep)
"""

import argparse
import json
import math
import os
import struct
import sys
import zlib

import bpy
import numpy as np
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import validate as validator  # noqa: E402

# ---------------------------------------------------------------------------
# Design constants (keep in sync with awacs-rules.ini / awacs-art.ini and
# tools/awacs/validate.py)
# ---------------------------------------------------------------------------
ATLAS_SIZE = 512
MODEL_SIZE_LEPTONS = 580
BODY_LENGTH_M = 16.0
BODY_WIDTH_M = 15.0      # main rotor diameter (blade radius 7.5 m)
BODY_HEIGHT_M = 4.86     # landing wheels to tail-rotor tip
LEPTONS_PER_M = MODEL_SIZE_LEPTONS / BODY_LENGTH_M

CLIP_KEYS = 64
ANIMATION_CHANNELS = (
    # node name, rotation axis in glTF node space, turns per clip loop
    ("rotor_main", "Y", 2),
    ("rotor_tail", "X", 4),
    ("radar_dome", "Y", 1),
)

ROTOR_HUB = (0.0, 0.50, 4.08)       # Blender world: (x, y, z)
TAIL_ROTOR_HUB = (0.20, 7.00, 3.95)
RADOME_CENTER = (0.0, -2.55, 3.62)
RADOME_RADIUS = 2.15
RADOME_THICKNESS = 0.30

# Tiny 5x7 bitmap font (letters the cameo label needs).
FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
}


def png_bytes(rgba):
    """Encode an HxWx4 uint8 array as PNG deterministically (zlib level 9)."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def draw_text(img, text, x, y, scale, color, shadow=None, spacing=1):
    """Draw text with the 5x7 font into an HxWx4 uint8 image (top-left origin)."""
    cursor = x
    for ch in text:
        glyph = FONT[ch]
        for row, line in enumerate(glyph):
            for col, bit in enumerate(line):
                if bit != "1":
                    continue
                px0 = cursor + col * scale
                py0 = y + row * scale
                if shadow is not None:
                    sx0, sy0 = px0 + scale, py0 + scale
                    if 0 <= sx0 and sx0 + scale <= img.shape[1] and 0 <= sy0 and sy0 + scale <= img.shape[0]:
                        img[sy0:sy0 + scale, sx0:sx0 + scale, :3] = shadow
                img[py0:py0 + scale, px0:px0 + scale, :3] = color
                img[py0:py0 + scale, px0:px0 + scale, 3] = 255
        cursor += (5 + spacing) * scale


# ---------------------------------------------------------------------------
# Atlas tiles (pixel coordinates, top-left origin, half-open rectangles)
# ---------------------------------------------------------------------------
TILES = {
    "hull": (4, 4, 252, 148),
    "wing": (260, 4, 508, 148),
    "glass": (4, 156, 252, 260),
    "metal": (260, 156, 400, 266),
    "dark": (404, 156, 508, 266),
    "rotor": (4, 272, 252, 356),
    "radome": (260, 272, 508, 356),
    "radome_band": (4, 368, 252, 440),
    "red": (260, 368, 380, 452),
    "grille": (384, 368, 508, 440),
    "lamp": (4, 456, 128, 508),
    "lampred": (132, 456, 252, 508),
    "shadow": (260, 456, 380, 508),
}


def _fill(img, rect, color):
    x0, y0, x1, y1 = rect
    img[y0:y1, x0:x1, 0] = color[0]
    img[y0:y1, x0:x1, 1] = color[1]
    img[y0:y1, x0:x1, 2] = color[2]


def _plate_texture(img, rect, base, seed, streaks=0.06, noise=3.0, seam_x=32, seam_y=64, seam_alpha=0.22):
    rng = np.random.RandomState(seed)
    x0, y0, x1, y1 = rect
    h, w = y1 - y0, x1 - x0
    canvas = np.empty((h, w, 3), dtype=np.float32)
    canvas[:] = base
    if streaks:
        col = rng.normal(0.0, streaks, w)
        col = np.convolve(np.pad(col, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        canvas *= (1.0 + col)[None, :, None]
    canvas += rng.normal(0.0, noise, (h, w, 1))
    if seam_x:
        for sx in range(0, w, seam_x):
            canvas[:, sx:sx + 1, :] *= (1.0 - seam_alpha)
            if sx + 1 < w:
                canvas[:, sx + 1:sx + 2, :] *= 1.0 + seam_alpha * 0.4
    if seam_y:
        for sy in range(0, h, seam_y):
            canvas[sy:sy + 1, :, :] *= (1.0 - seam_alpha)
            if sy + 1 < h:
                canvas[sy + 1:sy + 2, :, :] *= 1.0 + seam_alpha * 0.4
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    img[y0:y1, x0:x1, :3] = canvas


def make_atlas():
    atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    mask = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), dtype=np.uint8)
    mask[..., 3] = 255
    RED = (255, 0, 0)
    GREEN = (0, 255, 0)

    # Modern naval grey-blue hull with subtle panel seams and rivet lines.
    _plate_texture(atlas, TILES["hull"], (92, 105, 119), 211, streaks=0.05, noise=2.4, seam_x=40, seam_y=44, seam_alpha=0.17)
    # Slightly darker slate wings and stabilisers.
    _plate_texture(atlas, TILES["wing"], (74, 87, 101), 212, streaks=0.04, noise=2.2, seam_x=44, seam_y=52, seam_alpha=0.16)
    # Wide cockpit glass: dark teal panes with frame strips and pale glints.
    gx0, gy0, gx1, gy1 = TILES["glass"]
    atlas[gy0:gy1, gx0:gx1, :3] = (20, 36, 46)
    _fill(atlas, (gx0, gy0, gx1, gy0 + 4), (58, 70, 78))
    _fill(atlas, (gx0, gy1 - 4, gx1, gy1), (58, 70, 78))
    for mx in range(gx0 + 26, gx1 - 8, 30):
        _fill(atlas, (mx, gy0, mx + 4, gy1), (58, 70, 78))
    for band in range(gy0 + 8, gy1 - 6, 12):
        atlas[band:band + 2, gx0 + 4:gx1 - 4, :3] = (34, 56, 68)
    for bx in range(gx0 + 8, gx1 - 14, 26):
        for step in range(30):
            yy = gy1 - 8 - step
            xx = bx + step // 2
            if gy0 + 5 <= yy < gy1 - 5 and gx0 + 4 <= xx < gx1 - 4:
                atlas[yy, xx:xx + 5, :3] = (58, 92, 108)
    # Brushed metal and dark trim.
    _plate_texture(atlas, TILES["metal"], (150, 158, 170), 214, streaks=0.03, noise=1.8, seam_x=0, seam_y=0)
    _plate_texture(atlas, TILES["dark"], (34, 40, 48), 215, streaks=0.02, noise=1.8, seam_x=0, seam_y=0)
    # Rotor blades: dark composite with a pale leading-edge strip.
    _plate_texture(atlas, TILES["rotor"], (42, 47, 55), 216, streaks=0.10, noise=1.6, seam_x=0, seam_y=0)
    rx0, ry0, rx1, ry1 = TILES["rotor"]
    _fill(atlas, (rx0, ry0 + (ry1 - ry0) // 2 - 2, rx1, ry0 + (ry1 - ry0) // 2 + 2), (104, 112, 124))
    # Radome: pale ceramic white with fine panel lines.
    _plate_texture(atlas, TILES["radome"], (206, 210, 214), 217, streaks=0.02, noise=1.4, seam_x=52, seam_y=40, seam_alpha=0.10)
    # Rotating radar band: deep blue-black composite.
    _plate_texture(atlas, TILES["radome_band"], (30, 42, 58), 218, streaks=0.04, noise=1.6, seam_x=0, seam_y=0)
    # Intake grille: dark mouth with metal slats.
    gx0, gy0, gx1, gy1 = TILES["grille"]
    atlas[gy0:gy1, gx0:gx1, :3] = (18, 20, 24)
    for yy in range(gy0 + 4, gy1 - 2, 7):
        atlas[yy:yy + 2, gx0 + 4:gx1 - 4, :3] = (94, 102, 112)
    # Flat shadow tile.
    _fill(atlas, TILES["shadow"], (16, 18, 20))
    # House-colour painted panels (white so the remap table colours them).
    _plate_texture(atlas, TILES["red"], (214, 218, 222), 220, streaks=0.02, noise=1.6, seam_x=0, seam_y=0)
    rx0, ry0, rx1, ry1 = TILES["red"]
    mask[ry0:ry1, rx0:rx1, :3] = RED
    # Unlit navigation and beacon lamps.
    for name, color in (("lamp", (255, 240, 190)), ("lampred", (255, 96, 72))):
        lx0, ly0, lx1, ly1 = TILES[name]
        atlas[ly0:ly1, lx0:lx1, :3] = color
        mask[ly0:ly1, lx0:lx1, :3] = GREEN
    return atlas, mask


# ---------------------------------------------------------------------------
# Geometry builder
# ---------------------------------------------------------------------------
class Part:
    """Accumulates world-space polygons with per-corner UVs."""

    def __init__(self, name):
        self.name = name
        self.verts = []
        self.faces = []
        self.uvs = []
        self.smooth = []

    def add_indexed_face(self, indices, uv, smooth):
        self.faces.append(tuple(indices))
        self.uvs.append(list(uv))
        self.smooth.append(smooth)

    def add_face(self, pts, tile, hint=None, uvs=None, smooth=False):
        pts = [np.array(p, dtype=float) for p in pts]
        if len(pts) < 3:
            return
        n = np.zeros(3)
        for i in range(len(pts)):
            a = pts[i]
            b = pts[(i + 1) % len(pts)]
            n[0] += (a[1] - b[1]) * (a[2] + b[2])
            n[1] += (a[2] - b[2]) * (a[0] + b[0])
            n[2] += (a[0] - b[0]) * (a[1] + b[1])
        if float(np.dot(n, n)) < 1e-12:
            return
        if hint is not None and float(np.dot(n, np.array(hint, dtype=float))) < 0.0:
            pts = list(reversed(pts))
            n = -n
            if uvs is not None:
                uvs = list(reversed(uvs))
        if uvs is None:
            ax = np.abs(n)
            if ax[2] >= ax[0] and ax[2] >= ax[1]:
                ia, ib = 0, 1
            elif ax[0] >= ax[1]:
                ia, ib = 1, 2
            else:
                ia, ib = 0, 2
            x0, y0, x1, y1 = tile
            a0 = min(p[ia] for p in pts)
            a1 = max(p[ia] for p in pts)
            b0 = min(p[ib] for p in pts)
            b1 = max(p[ib] for p in pts)
            if a1 - a0 < 1e-9:
                a1 = a0 + 1.0
            if b1 - b0 < 1e-9:
                b1 = b0 + 1.0
            uvs = []
            for p in pts:
                s = (p[ia] - a0) / (a1 - a0)
                t = (p[ib] - b0) / (b1 - b0)
                uvs.append((x0 + s * (x1 - x0), y0 + t * (y1 - y0)))
        base = len(self.verts)
        self.verts.extend(tuple(float(c) for c in p) for p in pts)
        self.faces.append(tuple(range(base, base + len(pts))))
        self.uvs.append([(px / float(ATLAS_SIZE), 1.0 - py / float(ATLAS_SIZE)) for px, py in uvs])
        self.smooth.append(smooth)

    def add_norm_face(self, pts, tile, hint, uvs=None, smooth=False):
        if uvs is not None:
            x0, y0, x1, y1 = tile
            uvs = [(x0 + s * (x1 - x0), y0 + t * (y1 - y0)) for s, t in uvs]
        self.add_face(pts, tile, hint=hint, uvs=uvs, smooth=smooth)


def add_box(part, x0, x1, y0, y1, z0, z1, tile, top_tile=None, bottom=False):
    add_face = part.add_face
    add_face([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], tile, hint=(-1, 0, 0))
    add_face([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], tile, hint=(1, 0, 0))
    add_face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], tile, hint=(0, -1, 0))
    add_face([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], tile, hint=(0, 1, 0))
    add_face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
             top_tile if top_tile is not None else tile, hint=(0, 0, 1))
    if bottom:
        add_face([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], tile, hint=(0, 0, -1))


def add_cylinder(part, p0, p1, r0, r1, sides, tile, smooth=True, caps=True, phase=0.0):
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return
    d = axis / length
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    x0, y0, x1, y1 = tile

    def ring(p, r):
        out = []
        for i in range(sides):
            ang = phase + 2.0 * math.pi * i / sides
            out.append(p + r * (math.cos(ang) * u + math.sin(ang) * v))
        return out

    ra = ring(p0, r0)
    rb = ring(p1, r1)
    if smooth:
        base = len(part.verts)
        part.verts.extend(tuple(float(c) for c in p) for p in ra)
        part.verts.extend(tuple(float(c) for c in p) for p in rb)
        for i in range(sides):
            j = (i + 1) % sides
            s_a = i / float(sides)
            s_b = (i + 1) / float(sides)
            corners = [base + i, base + j, base + sides + j, base + sides + i]
            uv = [
                ((x0 + s_a * (x1 - x0)) / ATLAS_SIZE, 1.0 - y0 / ATLAS_SIZE),
                ((x0 + s_b * (x1 - x0)) / ATLAS_SIZE, 1.0 - y0 / ATLAS_SIZE),
                ((x0 + s_b * (x1 - x0)) / ATLAS_SIZE, 1.0 - y1 / ATLAS_SIZE),
                ((x0 + s_a * (x1 - x0)) / ATLAS_SIZE, 1.0 - y1 / ATLAS_SIZE),
            ]
            if np.dot(np.cross(ra[j] - ra[i], rb[i] - ra[i]), ra[i] - p0) < 0:
                corners = list(reversed(corners))
                uv = list(reversed(uv))
            part.add_indexed_face(corners, uv, True)
    else:
        for i in range(sides):
            j = (i + 1) % sides
            pts = [ra[i], ra[j], rb[j], rb[i]]
            hint = (ra[i] + ra[j]) * 0.5 - p0
            part.add_face(pts, tile, hint=hint)
    if caps:
        for ring_pts, sign, center in ((ra, -1.0, p0), (rb, 1.0, p1)):
            hint = tuple(d * sign)
            for i in range(sides):
                j = (i + 1) % sides
                part.add_face([center, ring_pts[i], ring_pts[j]], tile, hint=hint)


def add_sphere(part, center, r, seg, rings, tile, sx=1.0, sy=1.0, sz=1.0, tile_fn=None):
    center = np.array(center, dtype=float)
    x0, y0, x1, y1 = tile
    grid = []
    for ri in range(rings + 1):
        lat = math.pi * ri / rings
        row = []
        for si in range(seg):
            lon = 2.0 * math.pi * si / seg
            p = np.array([
                math.sin(lat) * math.cos(lon) * sx,
                math.sin(lat) * math.sin(lon) * sy,
                math.cos(lat) * sz,
            ]) * r + center
            row.append(p)
        grid.append(row)
    base = len(part.verts)
    for row in grid:
        part.verts.extend(tuple(float(c) for c in p) for p in row)

    def uv_of(ri, si):
        s = (si % seg) / float(seg)
        t = ri / float(rings)
        return ((x0 + s * (x1 - x0)) / ATLAS_SIZE, 1.0 - (y0 + t * (y1 - y0)) / ATLAS_SIZE)

    for ri in range(rings):
        for si in range(seg):
            sj = (si + 1) % seg
            a = base + ri * seg + si
            b = base + ri * seg + sj
            c = base + (ri + 1) * seg + sj
            d = base + (ri + 1) * seg + si
            uvs = [uv_of(ri, si), uv_of(ri, si + 1), uv_of(ri + 1, si + 1), uv_of(ri + 1, si)]
            idx = [a, b, c, d]
            if ri == 0:
                idx = [a, c, d]
                uvs = [uvs[0], uvs[2], uvs[3]]
            elif ri == rings - 1:
                idx = [a, b, d]
                uvs = [uvs[0], uvs[1], uvs[3]]
            pa, pb, pc = part.verts[idx[0]], part.verts[idx[1]], part.verts[idx[2]]
            nrm = np.cross(np.array(pb) - np.array(pa), np.array(pc) - np.array(pa))
            if np.dot(nrm, np.array(pa) - center) < 0:
                idx = list(reversed(idx))
                uvs = list(reversed(uvs))
            part.add_indexed_face(idx, uvs, True)


def add_loft(part, stations, shape, tile, cap_front=True, cap_back=True):
    """Loft rings along Y. Each station is (y, half_width, z_bottom, z_top)."""
    rings = []
    for y, hw, zb, zt in stations:
        rings.append([
            (sx * hw, y, zb + sz * (zt - zb))
            for sx, sz in shape
        ])
    count = len(shape)
    for a, b, (ya, hwa, zba, zta), (yb, hwb, zbb, ztb) in zip(rings, rings[1:], stations, stations[1:]):
        zc_a = (zba + zta) * 0.5
        zc_b = (zbb + ztb) * 0.5
        for i in range(count):
            j = (i + 1) % count
            p0, p1, p2, p3 = a[i], a[j], b[j], b[i]
            pts = [p0, p1, p2, p3]
            if len({tuple(round(c, 6) for c in p) for p in pts}) < 3:
                continue
            center = np.array([
                (ya + yb) * 0.5,
                0.0,
                (zc_a + zc_b) * 0.5,
            ])
            mid = (np.array(p0) + np.array(p1) + np.array(p2) + np.array(p3)) * 0.25
            nx = mid[0]
            nz = mid[2] - center[2]
            hint = (nx, 0.0, nz)
            part.add_face(pts, tile, hint=hint)
    if cap_front:
        ring = rings[0]
        center = (0.0, stations[0][0], (stations[0][2] + stations[0][3]) * 0.5)
        for i in range(count):
            j = (i + 1) % count
            part.add_face([center, ring[i], ring[j]], tile, hint=(0, -1, 0))
    if cap_back:
        ring = rings[-1]
        center = (0.0, stations[-1][0], (stations[-1][2] + stations[-1][3]) * 0.5)
        for i in range(count):
            j = (i + 1) % count
            part.add_face([center, ring[i], ring[j]], tile, hint=(0, 1, 0))


# ---------------------------------------------------------------------------
# AWACS helicopter geometry (Blender: forward -Y, up +Z, metres; nose Y=-8.0,
# tail Y=+8.0, main rotor span X +-7.5, wheels bottom Z=0).
# ---------------------------------------------------------------------------
HULL_SHAPE = [
    (-0.95, 0.20), (-0.62, 0.02), (-0.30, 0.00), (0.30, 0.00), (0.62, 0.02),
    (0.95, 0.20), (1.00, 0.50), (0.95, 0.78), (0.62, 0.97), (0.30, 1.00),
    (-0.30, 1.00), (-0.62, 0.97), (-0.95, 0.78), (-1.00, 0.50),
]
CANOPY_SHAPE = [
    (-1.00, 0.00), (-0.74, 0.66), (-0.36, 0.96), (0.36, 0.96),
    (0.74, 0.66), (1.00, 0.00),
]


def build_fuselage(body):
    stations = [
        (-8.00, 0.05, 1.94, 2.06),
        (-7.60, 0.36, 1.60, 2.32),
        (-7.00, 0.62, 1.34, 2.58),
        (-6.20, 0.86, 1.14, 2.86),
        (-5.00, 1.02, 1.02, 3.02),
        (-3.20, 1.10, 0.98, 3.12),
        (-1.00, 1.10, 1.00, 3.16),
        (1.20, 1.08, 1.04, 3.14),
        (3.00, 0.92, 1.18, 3.04),
        (4.20, 0.68, 1.38, 2.92),
        (5.40, 0.44, 1.66, 2.80),
        (6.60, 0.27, 1.96, 2.72),
        (7.40, 0.14, 2.20, 2.68),
        (8.00, 0.05, 2.34, 2.58),
    ]
    add_loft(body, stations, HULL_SHAPE, TILES["hull"])

    # Wide flight-deck canopy over the forward fuselage.
    canopy = [
        (-7.50, 0.20, 2.26, 2.40),
        (-7.05, 0.50, 2.42, 2.88),
        (-6.35, 0.68, 2.62, 3.16),
        (-5.30, 0.74, 2.78, 3.28),
        (-4.45, 0.66, 2.86, 3.20),
        (-4.05, 0.50, 2.90, 3.04),
    ]
    add_loft(body, canopy, CANOPY_SHAPE, TILES["glass"])
    # Canopy frame sill and roof spine.
    for side in (1.0, -1.0):
        x = side * 0.74
        add_box(body, min(x, side * 0.80), max(x, side * 0.80),
                -6.35, -4.45, 2.72, 2.79, TILES["dark"])
    add_box(body, -0.04, 0.04, -6.35, -4.45, 3.20, 3.265, TILES["dark"])
    # Forward window pillar on each side of the canopy.
    for side in (1.0, -1.0):
        x = side * 0.745
        add_box(body, min(x, side * 0.785), max(x, side * 0.785),
                -5.42, -5.32, 2.74, 3.22, TILES["dark"])

    # Nose weather-radar cone and chin electro-optical turret.
    add_cylinder(body, (0.0, -8.00, 2.00), (0.0, -7.52, 2.00), 0.035, 0.20, 12, TILES["dark"], smooth=True)
    add_sphere(body, (0.0, -7.22, 1.16), 0.30, 12, 7, TILES["dark"], sx=1.0, sy=1.25, sz=0.92)
    add_cylinder(body, (0.0, -7.64, 1.16), (0.0, -7.44, 1.16), 0.15, 0.21, 12, TILES["glass"])
    # Pitot probes either side of the nose.
    for side in (1.0, -1.0):
        add_cylinder(body, (side * 0.34, -7.62, 1.86), (side * 0.34, -7.97, 1.86), 0.022, 0.012, 6, TILES["metal"])

    # Dorsal avionics fairing behind the canopy, carrying the radome pylon.
    add_box(body, -0.34, 0.34, -3.25, -1.85, 3.06, 3.28, TILES["hull"], top_tile=TILES["metal"])
    add_box(body, -0.24, 0.24, -3.05, -2.05, 3.26, 3.40, TILES["metal"])

    # Ventral keel antenna and belly blade aerials.
    for y in (-4.6, -1.2, 1.8):
        add_box(body, -0.03, 0.03, y - 0.16, y + 0.16, 0.90, 1.02, TILES["dark"])
    # Dorsal blade antennas behind the mast and ahead of the fin.
    for y in (3.4, 4.9):
        add_box(body, -0.03, 0.03, y - 0.05, y + 0.12, 3.12, 3.62, TILES["dark"])
    # Side pintle windows / sensor ports along the cabin.
    for side in (1.0, -1.0):
        for y in (-2.2, -1.1):
            x = side * 1.107
            add_box(body, min(x, side * 1.135), max(x, side * 1.135),
                    y - 0.22, y + 0.22, 2.24, 2.56, TILES["dark"])


def build_engines(body):
    for side in (1.0, -1.0):
        sx = side
        # Twin turboshaft nacelles flanking the rotor mast.
        add_cylinder(body, (sx * 0.87, 0.15, 2.80), (sx * 0.95, 3.25, 2.86),
                     0.44, 0.36, 14, TILES["hull"], smooth=True, caps=True)
        # Front intake mouth with slats.
        add_cylinder(body, (sx * 0.87, 0.12, 2.80), (sx * 0.87, 0.32, 2.80),
                     0.35, 0.35, 14, TILES["grille"], smooth=False, caps=True)
        # Rear exhaust stub.
        add_cylinder(body, (sx * 0.95, 3.18, 2.86), (sx * 0.99, 3.85, 2.95),
                     0.29, 0.22, 12, TILES["dark"], smooth=True, caps=True)
        # House-colour band around each nacelle.
        add_cylinder(body, (sx * 0.93, 2.50, 2.85), (sx * 0.935, 2.78, 2.852),
                     0.40, 0.39, 14, TILES["red"], smooth=True, caps=False)


def build_rotor_mast(body):
    """Static mast and hub fairing; the blades live in the rotor_main node."""
    add_cylinder(body, (0.0, 0.50, 3.10), (0.0, 0.50, 3.86), 0.22, 0.15, 12, TILES["dark"])
    add_cylinder(body, (0.0, 0.50, 3.82), (0.0, 0.50, 4.04), 0.36, 0.31, 16, TILES["metal"])
    add_cylinder(body, (0.0, 0.50, 4.04), (0.0, 0.50, 4.10), 0.17, 0.10, 12, TILES["dark"])


def build_main_rotor():
    """Four main blades in rotor_main's hub-centred local space."""
    rotor = Part("rotor_main")
    hub = (0.0, 0.0)
    for dx, dy in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        add_blade(rotor, hub, dx, dy, 7.50, 0.34, 0.62, -0.045, 0.045,
                  TILES["rotor"], TILES["red"])
    return rotor


def build_tail_rotor():
    """Two crossed tail blades (four-bladed visually) in hub-local space."""
    rotor = Part("rotor_tail")
    add_box(rotor, -0.04, 0.04, -0.05, 0.05, -0.86, 0.86, TILES["rotor"])
    add_box(rotor, -0.04, 0.04, -0.86, 0.86, -0.05, 0.05, TILES["rotor"])
    add_box(rotor, -0.045, 0.045, -0.05, 0.05, 0.74, 0.86, TILES["red"])
    add_box(rotor, -0.045, 0.045, -0.86, -0.74, -0.05, 0.05, TILES["red"])
    return rotor


def add_blade(part, hub, dx, dy, length, chord_root, chord_tip, z0, z1, tile, tip_tile):
    """One tapered rotor blade along an axis direction, with a coloured tip."""
    px, py = -dy, dx  # chord direction
    stations = [(0.30, chord_root, tile), (length - 0.46, chord_tip, tile), (length, chord_tip, tip_tile)]
    rings = []
    for s, chord, _tile in stations:
        cx = hub[0] + dx * s
        cy = hub[1] + dy * s
        half = chord * 0.5
        corners = [
            (cx - px * half, cy - py * half, z0),
            (cx + px * half, cy + py * half, z0),
            (cx + px * half, cy + py * half, z1),
            (cx - px * half, cy - py * half, z1),
        ]
        rings.append(corners)
    for index, (a, b) in enumerate(zip(rings, rings[1:])):
        t = stations[index][2]
        for i in range(4):
            j = (i + 1) % 4
            pts = [a[i], a[j], b[j], b[i]]
            mid = np.mean(np.array(pts, dtype=float), axis=0)
            hub3 = np.array([hub[0] + dx * (stations[index][0] + stations[index + 1][0]) * 0.5,
                             hub[1] + dy * (stations[index][0] + stations[index + 1][0]) * 0.5,
                             (z0 + z1) * 0.5])
            hint = tuple(mid - hub3)
            if abs(hint[2]) < 0.2:
                hint = (hint[0], hint[1], hint[2] + 1.0) if mid[2] > (z0 + z1) * 0.5 else (hint[0], hint[1], -1.0)
            part.add_face(pts, t, hint=hint)
    root_center = (hub[0] + dx * stations[0][0], hub[1] + dy * stations[0][0], (z0 + z1) * 0.5)
    tip_center = (hub[0] + dx * stations[-1][0], hub[1] + dy * stations[-1][0], (z0 + z1) * 0.5)
    for i in range(4):
        j = (i + 1) % 4
        part.add_face([root_center, rings[0][i], rings[0][j]], TILES["rotor"], hint=(-dx, -dy, 0))
        part.add_face([tip_center, rings[-1][i], rings[-1][j]], tip_tile, hint=(dx, dy, 0))


def build_wings_and_sensors(body):
    for side in (1.0, -1.0):
        xr, xt = side * 1.00, side * 2.92
        root = [(xr, -1.55, 2.02), (xr, 0.35, 2.02), (xr, 0.35, 2.28), (xr, -1.55, 2.28)]
        tip = [(xt, -1.25, 2.08), (xt, 0.18, 2.08), (xt, 0.18, 2.22), (xt, -1.25, 2.22)]
        faces = [
            ([root[3], root[2], tip[2], tip[3]], TILES["wing"], (0, 0, 1)),
            ([root[0], root[1], tip[1], tip[0]], TILES["wing"], (0, 0, -1)),
            ([root[0], tip[0], tip[3], root[3]], TILES["hull"], (0, -1, 0)),
            ([root[1], root[2], tip[2], tip[1]], TILES["hull"], (0, 1, 0)),
            ([tip[0], tip[1], tip[2], tip[3]], TILES["metal"], (side, 0, 0)),
        ]
        for pts, tile, hint in faces:
            body.add_face(pts, tile, hint=hint)
        # House-colour stripe along the upper wing surface.
        stripe = [
            (side * 2.10, -1.47, 2.285), (side * 2.83, -1.27, 2.225),
            (side * 2.83, 0.15, 2.225), (side * 2.10, 0.28, 2.285),
        ]
        body.add_norm_face(stripe, TILES["red"], (0, 0, 1))

        # Under-wing electronic-warfare / communications pods.
        for offset, radius, length in ((1.70, 0.16, 1.70), (2.38, 0.13, 1.35)):
            cx = side * offset
            y_front, y_back = -1.42, -1.42 + length
            add_cylinder(body, (cx, y_back, 1.82), (cx, y_front, 1.82), radius, radius,
                         10, TILES["metal"], smooth=True, caps=True)
            add_cylinder(body, (cx, y_front, 1.82), (cx, y_front - 0.18, 1.82),
                         radius * 0.45, radius * 0.45, 8, TILES["dark"], smooth=True, caps=True)
            # Dark band segment around each pod.
            add_cylinder(body, (cx, y_front + 0.55, 1.82), (cx, y_front + 0.80, 1.82),
                         radius + 0.008, radius + 0.008, 10, TILES["dark"], smooth=True, caps=False)
            # Pylon linking the pod to the wing.
            add_box(body, cx - 0.07, cx + 0.07, y_front + 0.35, y_front + 0.75, 1.88, 2.08, TILES["dark"])

        # Wingtip navigation lamp (green to port, red to starboard by house
        # convention; the lamp tile is unlit).
        lx0, lx1 = sorted((side * 2.84, side * 2.92))
        add_box(body, lx0, lx1, -0.02, 0.16, 2.10, 2.19, TILES["lamp"] if side > 0 else TILES["lampred"])
        # Wingtip antenna blade.
        add_box(body, lx0 + 0.02, lx1 - 0.02, 0.20, 0.28, 2.08, 2.55, TILES["dark"])


def build_tail(body):
    # Swept vertical fin: root y 6.45..8.00 at z=2.45, tip y 7.15..8.00 at z=4.55.
    zb, zt = 2.42, 4.55
    yb0, yb1, yt0, yt1 = 6.35, 8.00, 7.15, 8.00
    hb, ht = 0.115, 0.060
    v = {
        "bf_l": (-hb, yb0, zb), "bf_r": (hb, yb0, zb),
        "br_l": (-hb, yb1, zb), "br_r": (hb, yb1, zb),
        "tf_l": (-ht, yt0, zt), "tf_r": (ht, yt0, zt),
        "tr_l": (-ht, yt1, zt), "tr_r": (ht, yt1, zt),
    }
    quads = [
        (["bf_l", "br_l", "tr_l", "tf_l"], TILES["hull"], (-1, 0, 0)),
        (["bf_r", "br_r", "tr_r", "tf_r"], TILES["hull"], (1, 0, 0)),
        (["bf_l", "tf_l", "tf_r", "bf_r"], TILES["hull"], (0, -1, 0)),
        (["br_l", "br_r", "tr_r", "tr_l"], TILES["hull"], (0, 1, 0)),
        (["tf_l", "tr_l", "tr_r", "tf_r"], TILES["hull"], (0, 0, 1)),
        (["bf_l", "bf_r", "br_r", "br_l"], TILES["hull"], (0, 0, -1)),
    ]
    for names, tile, hint in quads:
        body.add_face([v[n] for n in names], tile, hint=hint)
    # House-colour fin band on both sides.
    for side in (1.0, -1.0):
        x = side * 0.119
        pts = [(x, 7.12, 3.15), (x, 7.90, 3.15), (x, 7.86, 3.92), (x, 7.24, 3.92)]
        body.add_norm_face(pts, TILES["red"], (side, 0, 0))
    # Tail beacon and fin-tip static wick.
    add_box(body, -0.06, 0.06, 7.72, 7.92, 4.53, 4.64, TILES["lampred"])
    add_cylinder(body, (0.0, 7.93, 4.53), (0.0, 7.976, 4.82), 0.03, 0.012, 6, TILES["metal"])

    # Horizontal stabiliser with house-colour tips.
    add_box(body, -1.55, 1.55, 6.85, 7.72, 2.42, 2.54, TILES["hull"], top_tile=TILES["wing"], bottom=True)
    for side in (1.0, -1.0):
        x0, x1 = sorted((side * 1.33, side * 1.55))
        add_box(body, x0, x1, 6.85, 7.72, 2.415, 2.545, TILES["red"], top_tile=TILES["red"], bottom=True)

    # Tail-rotor gearbox housing on the port side of the fin.
    add_cylinder(body, (0.10, 7.00, 3.95), (0.28, 7.00, 3.95), 0.15, 0.13,
                 12, TILES["dark"], smooth=True, caps=True)
    add_cylinder(body, (0.24, 7.00, 3.95), (0.36, 7.00, 3.95), 0.08, 0.05,
                 10, TILES["metal"], smooth=True, caps=True)


def build_gear(body):
    # Nose gear.
    add_cylinder(body, (0.0, -6.10, 1.30), (0.0, -6.10, 0.42), 0.055, 0.045, 8, TILES["metal"])
    add_cylinder(body, (-0.14, -6.10, 0.36), (0.14, -6.10, 0.36), 0.36, 0.36, 14, TILES["dark"], smooth=True, caps=True)
    add_cylinder(body, (-0.15, -6.10, 0.36), (0.15, -6.10, 0.36), 0.16, 0.16, 10, TILES["metal"], smooth=True, caps=True)
    # Main gear legs and wheels.
    for side in (1.0, -1.0):
        add_cylinder(body, (side * 0.78, 1.70, 1.18), (side * 1.16, 1.86, 0.48), 0.065, 0.05, 8, TILES["metal"])
        add_cylinder(body, (side * 1.28, 1.86, 0.42), (side * 1.02, 1.86, 0.42), 0.42, 0.42,
                     16, TILES["dark"], smooth=True, caps=True)
        add_cylinder(body, (side * 1.29, 1.86, 0.42), (side * 1.01, 1.86, 0.42), 0.18, 0.18,
                     10, TILES["metal"], smooth=True, caps=True)
        add_box(body, min(side * 1.20, side * 1.34), max(side * 1.20, side * 1.34),
                1.60, 2.12, 0.80, 0.92, TILES["hull"])


def build_radar_dome():
    """Rotating radar rotodome in its pivot-centred local space (Z up).

    Built around the origin; the node is placed at RADOME_CENTER. The
    asymmetric top stripe and rim beacon make the sweep readable.
    """
    dome = Part("radar_dome")
    rx = RADOME_RADIUS
    rz = RADOME_THICKNESS
    # Main oblate dome.
    add_sphere(dome, (0.0, 0.0, 0.0), rx, 28, 12, TILES["radome"], sx=1.0, sy=1.0, sz=rz / rx)
    # Dark equatorial radar band, slightly proud of the shell.
    add_cylinder(dome, (0.0, 0.0, -0.10), (0.0, 0.0, 0.10), rx + 0.012, rx + 0.012,
                 28, TILES["radome_band"], smooth=True, caps=False)
    # House-colour sweep stripe conforming to the upper shell (+X side).
    def shell_z(x, y):
        t = max(0.0, 1.0 - (x / rx) ** 2 - (y / rx) ** 2)
        return rz * math.sqrt(t) + 0.015

    segments = 14
    for i in range(segments):
        x0 = 0.30 + (rx - 0.38) * i / segments
        x1 = 0.30 + (rx - 0.38) * (i + 1) / segments
        hw = 0.24
        pts = [
            (x0, -hw, shell_z(x0, -hw)), (x1, -hw, shell_z(x1, -hw)),
            (x1, hw, shell_z(x1, hw)), (x0, hw, shell_z(x0, hw)),
        ]
        dome.add_face(pts, TILES["red"], hint=(0, 0, 1))
    # Dark phase-array patch on the opposite upper quadrant (-X side).
    for i in range(6):
        x0 = -(0.55 + i * 0.22)
        x1 = x0 - 0.22
        hw = 0.55
        pts = [
            (x1, -hw, shell_z(x1, -hw)), (x0, -hw, shell_z(x0, -hw)),
            (x0, hw, shell_z(x0, hw)), (x1, hw, shell_z(x1, hw)),
        ]
        dome.add_face(pts, TILES["radome_band"], hint=(0, 0, 1))
    # Beacon on the rim (asymmetric rotation marker) and a small top cap.
    add_box(dome, rx - 0.05, rx + 0.06, -0.09, 0.09, -0.05, 0.10, TILES["lampred"])
    add_cylinder(dome, (0.0, 0.0, rz - 0.01), (0.0, 0.0, rz + 0.05), 0.16, 0.10,
                 12, TILES["metal"], smooth=True, caps=True)
    return dome


def build_body():
    body = Part("body")
    build_fuselage(body)
    build_engines(body)
    build_rotor_mast(body)
    build_wings_and_sensors(body)
    build_tail(body)
    build_gear(body)
    # Fixed radome pylon under the rotating dome.
    add_cylinder(body, (0.0, -2.55, 3.20), (0.0, -2.55, 3.40), 0.26, 0.22,
                 10, TILES["metal"], smooth=True, caps=True)
    return body


def build_shadow():
    """Flat fuselage, wing and main-rotor planform at Z=0.04."""
    shadow = Part("shadow")
    z = 0.04
    rects = [
        (-1.10, 1.10, -8.00, 8.00),      # fuselage and tail
        (-2.92, 2.92, -1.55, 0.35),      # stub wings
        (-7.45, 7.45, 0.27, 0.73),       # main rotor left/right band
        (-0.23, 0.23, -7.00, 8.00),      # main rotor fore/aft band
        (-1.55, 1.55, 6.85, 7.72),       # tailplane
    ]
    for x0, x1, y0, y1 in rects:
        shadow.add_face([(x0, y0, z), (x1, y0, z), (x1, y1, z)], TILES["shadow"], hint=(0, 0, 1))
        shadow.add_face([(x0, y0, z), (x1, y1, z), (x0, y1, z)], TILES["shadow"], hint=(0, 0, 1))
    return shadow


# ---------------------------------------------------------------------------
# Blender scene, material, export
# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    return scene


def make_material(atlas):
    image = bpy.data.images.new("AWACSAtlas", width=ATLAS_SIZE, height=ATLAS_SIZE, alpha=True, float_buffer=False)
    image.colorspace_settings.name = "sRGB"
    flipped = np.flipud(atlas).astype(np.float32) / 255.0
    image.pixels.foreach_set(np.ascontiguousarray(flipped).reshape(-1))
    image.update()
    image.file_format = "PNG"
    image.pack()

    mat = bpy.data.materials.new("AWACSAtlas")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Linear"
    tex.location = (-360, 260)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.64
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.38
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat, image


def part_to_object(part, material):
    mesh = bpy.data.meshes.new(part.name)
    mesh.from_pydata(part.verts, [], part.faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly_index, poly in enumerate(mesh.polygons):
        poly.use_smooth = bool(part.smooth[poly_index])
        face_uvs = part.uvs[poly_index]
        for corner, uv in zip(poly.loop_indices, face_uvs):
            uv_layer.data[corner].uv = uv
    mesh.materials.append(material)
    obj = bpy.data.objects.new(part.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    return obj


def export_glb(path, objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    wanted = dict(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_animations=False,
        export_skins=False,
        export_morph=False,
        export_cameras=False,
        export_lights=False,
        export_extras=False,
        export_draco_mesh_compression_enable=False,
        export_image_format="AUTO",
        export_materials="EXPORT",
        export_normals=True,
        export_texcoords=True,
        export_tangents=False,
        export_vertex_color="NONE",
    )
    rna = {p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
    kwargs = {}
    dropped = []
    for key, value in wanted.items():
        if key in rna:
            kwargs[key] = value
        else:
            dropped.append(key)
    if dropped:
        print("AWACS export: dropped unsupported glTF kwargs:", ", ".join(dropped))
    bpy.ops.export_scene.gltf(**kwargs)


def read_glb(path):
    data = open(path, "rb").read()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2 and length == len(data)
    pos = 12
    chunks = {}
    while pos + 8 <= len(data):
        clen, ctype = struct.unpack_from("<I4s", data, pos)
        payload = data[pos + 8:pos + 8 + clen]
        chunks[ctype] = payload
        pos += 8 + clen
    return json.loads(chunks[b"JSON"].decode("utf-8")), chunks.get(b"BIN\x00", b"")


def write_glb(path, gltf, bin_chunk):
    json_bytes = json.dumps(gltf, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, 0)
    out += struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    padded = bytes(bin_chunk) + b"\x00" * ((4 - len(bin_chunk) % 4) % 4)
    out += struct.pack("<I4s", len(padded), b"BIN\x00") + padded
    struct.pack_into("<I", out, 8, len(out))
    with open(path, "wb") as handle:
        handle.write(bytes(out))


def canonicalize_glb(path):
    gltf, bin_chunk = read_glb(path)
    write_glb(path, gltf, bin_chunk)


def inject_animation(path, specs):
    """Append one ``body`` clip with a rotation channel per animated node.

    ``specs`` is ``(node_name, axis, keys, turns)``: each channel rotates by
    ``turns`` whole revolutions over ``keys`` steps, so frame ``k`` (the Foot
    body counter modulo the key count) keeps the sweep seamless.
    """
    gltf, bin_chunk = read_glb(path)
    bin_out = bytearray(bin_chunk)
    nodes = gltf.get("nodes", [])
    by_name = {node.get("name"): index for index, node in enumerate(nodes)}

    def add_view(raw):
        while len(bin_out) % 4:
            bin_out.append(0)
        offset = len(bin_out)
        bin_out.extend(raw)
        index = len(gltf.setdefault("bufferViews", []))
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        return index

    def add_accessor(view, count, kind, bounds=None):
        accessor = {
            "bufferView": view,
            "componentType": 5126,
            "count": count,
            "type": kind,
        }
        if bounds is not None:
            accessor["min"], accessor["max"] = bounds
        index = len(gltf.setdefault("accessors", []))
        gltf["accessors"].append(accessor)
        return index

    max_keys = max(spec[2] for spec in specs)
    times = [float(index) for index in range(max_keys)]
    time_accessor = add_accessor(
        add_view(struct.pack("<%df" % len(times), *times)),
        len(times), "SCALAR", ([times[0]], [times[-1]])
    )
    channels = []
    samplers = []
    for node_name, axis, keys, turns in specs:
        if node_name not in by_name:
            raise SystemExit("missing animated node: %s" % node_name)
        angle_step = 2.0 * math.pi * float(turns) / float(keys)
        quats = []
        for key in range(keys):
            half = key * angle_step * 0.5
            sine, cosine = math.sin(half), math.cos(half)
            if axis == "X":
                quats.extend((sine, 0.0, 0.0, cosine))
            elif axis == "Y":
                quats.extend((0.0, sine, 0.0, cosine))
            else:
                quats.extend((0.0, 0.0, sine, cosine))
        out_accessor = add_accessor(
            add_view(struct.pack("<%df" % len(quats), *quats)), keys, "VEC4"
        )
        samplers.append({"input": time_accessor, "interpolation": "LINEAR", "output": out_accessor})
        channels.append({
            "sampler": len(samplers) - 1,
            "target": {"node": by_name[node_name], "path": "rotation"},
        })
    gltf["animations"] = [{"name": "body", "channels": channels, "samplers": samplers}]
    gltf.setdefault("buffers", [{"byteLength": 0}])[0]["byteLength"] = len(bin_out)
    write_glb(path, gltf, bin_out)


# ---------------------------------------------------------------------------
# Cameo / preview render (Workbench, deterministically composited)
# ---------------------------------------------------------------------------
def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_vehicle(scene, out_dir, width, height, preview=False, view=None):
    """Render the model over transparent film; return rgba uint8 HxWx4."""
    cam_data = bpy.data.cameras.new("AWACSCameoCam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("AWACSCameoCam", cam_data)
    scene.collection.objects.link(cam)
    target = Vector((0.0, 0.0, 2.10))
    cam.location = Vector((15.0, -18.0, 10.8))
    if view == "top":
        target = Vector((0.0, 0.0, 0.0))
        cam.location = Vector((0.0, 0.0, 40.0))
        cam_data.ortho_scale = 18.0
    elif preview:
        cam_data.ortho_scale = 17.8
        cam.location = Vector((15.2, -18.4, 11.0))
    else:
        cam_data.ortho_scale = 17.2
    look_at(cam, target)
    cam_data.clip_start = 0.5
    cam_data.clip_end = 2000.0
    scene.camera = cam

    render = scene.render
    render.engine = "BLENDER_WORKBENCH"
    render.resolution_x = width
    render.resolution_y = height
    render.resolution_percentage = 100
    render.film_transparent = True
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.color_depth = "8"
    render.image_settings.compression = 15
    scene.view_settings.view_transform = "Standard"
    try:
        scene.view_settings.look = "None"
    except Exception:
        pass
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "TEXTURE"
    shading.show_shadows = False
    shading.shadow_intensity = 0.25
    try:
        scene.display.light_direction = (-0.35, -0.65, 0.67)
    except Exception:
        pass
    shading.show_cavity = True
    shading.cavity_type = "WORLD"
    shading.cavity_ridge_factor = 1.2
    shading.cavity_valley_factor = 1.1
    shading.show_specular_highlight = True
    shading.show_object_outline = False
    scene.display.render_aa = "16"
    try:
        shading.studio_light = "paint.sl"
    except Exception:
        pass

    temp_png = os.path.join(out_dir, "_cameo_render_tmp.png")
    render.filepath = temp_png
    bpy.ops.render.render(write_still=True)
    with open(temp_png, "rb") as handle:
        raw = handle.read()
    os.remove(temp_png)
    png = validator.decode_png(raw)
    rgba = np.frombuffer(png["data"], dtype=np.uint8).reshape(png["height"], png["width"], 4).copy()
    bpy.data.objects.remove(cam, do_unlink=True)
    return rgba


def composite_scene(render_rgba, width, height):
    """Composite the transparent render over a painted sky/land backdrop."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    horizon = float(height) * 0.46
    sky_t = np.clip(yy / horizon, 0.0, 1.0)
    sky_top = np.array([96.0, 134.0, 176.0])
    sky_bot = np.array([198.0, 214.0, 226.0])
    sky = sky_top[None, None, :] + (sky_bot - sky_top)[None, None, :] * sky_t[..., None]
    ground_t = np.clip((yy - horizon) / (height - horizon), 0.0, 1.0)
    ground_top = np.array([118.0, 128.0, 92.0])
    ground_bot = np.array([58.0, 70.0, 52.0])
    ground = ground_top[None, None, :] + (ground_bot - ground_top)[None, None, :] * ground_t[..., None]
    bands = (np.sin(xx * 0.05 + yy * 0.13) * 0.5 + np.sin(xx * 0.11 - yy * 0.07) * 0.5)
    ground += bands[..., None] * np.array([8.0, 10.0, 6.0]) * (0.3 + 0.7 * ground_t[..., None])
    haze = np.exp(-((yy - horizon) / (height * 0.05)) ** 2)
    sky = sky * (1.0 - haze[..., None] * 0.35) + np.array([228.0, 232.0, 226.0]) * (haze[..., None] * 0.35)
    is_sky = (yy < horizon)[..., None]
    img = np.where(is_sky, sky, ground)
    img = np.clip(img, 0, 255)

    fg = render_rgba.astype(np.float32)
    alpha = fg[..., 3:4] / 255.0
    composite = fg[..., :3] * alpha + img * (1.0 - alpha)
    composite = np.clip((composite - 112.0) * 1.07 + 116.0, 0, 255)
    return composite


def finalize_cameo(composite_240):
    h, w, _ = composite_240.shape
    small = composite_240.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    out = np.zeros((h // 2, w // 2, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(small), 0, 255).astype(np.uint8)
    out[..., 3] = 255
    # Crisp "AWACS" label at bottom-right in the validator's label colour.
    draw_text(out, "AWACS", 120 - 4 - 58, 96 - 4 - 14, 2, (255, 236, 150), shadow=(14, 22, 34), spacing=1)
    return out


def inspect_cameo(cameo):
    alpha = cameo[..., 3]
    rgb = cameo[..., :3].astype(np.float32)
    return {
        "size": (int(cameo.shape[1]), int(cameo.shape[0])),
        "opaque_pixels": int((alpha == 255).sum()),
        "mean_luma": round(float(rgb.mean()), 2),
        "std_luma": round(float(rgb.std()), 2),
    }


def main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output folder (e.g. data/Mods/AWACS)")
    parser.add_argument("--preview", default=None, help="optional path for a larger inspection render")
    args = parser.parse_args(argv)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    atlas, mask = make_atlas()
    scene = reset_scene()
    material, _image = make_material(atlas)

    parts = [build_body(), build_shadow(), build_main_rotor(), build_tail_rotor(), build_radar_dome()]
    objects = {}
    for part in parts:
        objects[part.name] = part_to_object(part, material)
    # Animated parts are body children placed at their pivots; mesh vertices
    # are pivot-local so the body clip rotates them in place.
    objects["rotor_main"].parent = objects["body"]
    objects["rotor_main"].location = ROTOR_HUB
    objects["rotor_tail"].parent = objects["body"]
    objects["rotor_tail"].location = TAIL_ROTOR_HUB
    objects["radar_dome"].parent = objects["body"]
    objects["radar_dome"].location = RADOME_CENTER
    tri_total = sum(max(1, len(p.vertices) - 2) for o in objects.values() for p in o.data.polygons)
    vert_total = sum(len(o.data.vertices) for o in objects.values())
    print("AWACS parts: %d triangles, %d source vertices" % (tri_total, vert_total))

    with open(os.path.join(out_dir, "AWACS.mask.png"), "wb") as handle:
        handle.write(png_bytes(mask))

    glb_path = os.path.join(out_dir, "AWACS.glb")
    export_glb(glb_path, [
        objects["body"], objects["shadow"],
        objects["rotor_main"], objects["rotor_tail"], objects["radar_dome"],
    ])
    inject_animation(glb_path, [
        (name, axis, CLIP_KEYS, turns) for name, axis, turns in ANIMATION_CHANNELS
    ])
    canonicalize_glb(glb_path)

    # Cameo render: hide the flat shadow planform from the beauty render.
    objects["shadow"].hide_render = True
    render_rgba = render_vehicle(scene, out_dir, 240, 192, preview=False)
    composite = composite_scene(render_rgba, 240, 192)
    cameo = finalize_cameo(composite)
    with open(os.path.join(out_dir, "AWACSICON.png"), "wb") as handle:
        handle.write(png_bytes(cameo))

    if args.preview:
        preview_dir = os.path.dirname(os.path.abspath(args.preview))
        os.makedirs(preview_dir, exist_ok=True)
        prev_rgba = render_vehicle(scene, preview_dir, 960, 720, preview=True)
        prev_comp = composite_scene(prev_rgba, 960, 720)
        prev_out = np.zeros((720, 960, 4), dtype=np.uint8)
        prev_out[..., :3] = np.clip(np.rint(prev_comp), 0, 255).astype(np.uint8)
        prev_out[..., 3] = 255
        with open(args.preview, "wb") as handle:
            handle.write(png_bytes(prev_out))
        top_rgba = render_vehicle(scene, preview_dir, 960, 720, preview=True, view="top")
        top_comp = composite_scene(top_rgba, 960, 720)
        top_out = np.zeros((720, 960, 4), dtype=np.uint8)
        top_out[..., :3] = np.clip(np.rint(top_comp), 0, 255).astype(np.uint8)
        top_out[..., 3] = 255
        root, ext = os.path.splitext(args.preview)
        with open(root + "-top" + ext, "wb") as handle:
            handle.write(png_bytes(top_out))

    bounds = validator.glb_bounds(glb_path)
    report = validator.glb_checks(glb_path)
    print("AWACS bounds (glTF):", json.dumps(bounds, sort_keys=True))
    print("AWACS GLB:", json.dumps(report, sort_keys=True))
    print("AWACS cameo:", json.dumps(inspect_cameo(cameo), sort_keys=True))
    for name in ("AWACS.glb", "AWACS.mask.png", "AWACSICON.png"):
        path = os.path.join(out_dir, name)
        print("AWACS wrote %s (%d bytes)" % (name, os.path.getsize(path)))


if __name__ == "__main__":
    main()

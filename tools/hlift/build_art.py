"""Build the HLIFT Heavy Lift Helicopter mod art with Blender 5.3 headless.

Run:
    blender.exe -b --factory-startup --python tools/hlift/build_art.py -- --out data/Mods/HLIFT

Outputs (all original, procedurally generated; no external images or fonts):
    HLIFT.glb             binary glTF 2.0 model, nodes body/shadow plus the
                          body's rotor_front/rotor_rear children and the body
                          clip that spins them, embedded 512x512 atlas
    HLIFT.mask.png        512x512 RGBA house-colour (red) / unlit (green) mask
    HLIFTICON.png         120x96 RGBA opaque cameo (2x the 60x48 game canvas)

Blender axes used while modelling: forward/nose = -Y, port +X, up +Z, metres.
The glTF exporter with +Y up maps Blender (x, y, z) to glTF (x, z, -y), so
the model's forward axis is glTF +Z and its height is glTF +Y.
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
import validate as validator  # noqa: E402  (same-folder stdlib validator)

# ---------------------------------------------------------------------------
# Design constants (keep in sync with hlift-rules.ini / hlift-art.ini and
# tools/hlift/validate.py)
# ---------------------------------------------------------------------------
ATLAS_SIZE = 512
MODEL_SIZE_LEPTONS = 760
BODY_LENGTH_M = 20.89
BODY_WIDTH_M = 12.8
BODY_HEIGHT_M = 5.68
LEPTONS_PER_M = MODEL_SIZE_LEPTONS / BODY_LENGTH_M

# Muzzle positions in Blender coordinates (right = -X, forward = -Y, up = +Z).
PRIMARY_MUZZLE = (-1.88, -4.98, 2.05)    # starboard forward cabin door gun


def expected_flh(muzzle):
    x, y, z = muzzle
    forward = int(round(-y * LEPTONS_PER_M))
    lateral = int(round(-x * LEPTONS_PER_M))
    height = int(round(z * LEPTONS_PER_M))
    return forward, lateral, height


PRIMARY_FLH = expected_flh(PRIMARY_MUZZLE)      # (181, 68, 75)

# Tiny 5x7 bitmap font (letters the cameo label needs).
FONT = {
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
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
    "cargo": (260, 272, 508, 356),
    "grille": (4, 368, 128, 440),
    "hazard": (132, 368, 252, 440),
    "shadow": (260, 368, 380, 452),
    "red": (388, 368, 508, 452),
    "lamp": (4, 456, 128, 508),
    "lampred": (132, 456, 252, 508),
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

    # Olive-drab painted heavy-lift hull with panel seams.
    _plate_texture(atlas, TILES["hull"], (82, 94, 78), 161, streaks=0.05, noise=2.6, seam_x=42, seam_y=48, seam_alpha=0.16)
    # Slightly darker rotor pylon / tail panels.
    _plate_texture(atlas, TILES["wing"], (66, 78, 68), 162, streaks=0.04, noise=2.4, seam_x=48, seam_y=56, seam_alpha=0.16)
    # Cockpit glass: dark blue-green with framed panes and pale reflections.
    gx0, gy0, gx1, gy1 = TILES["glass"]
    atlas[gy0:gy1, gx0:gx1, :3] = (22, 38, 46)
    _fill(atlas, (gx0, gy0, gx1, gy0 + 4), (66, 78, 82))
    _fill(atlas, (gx0, gy1 - 4, gx1, gy1), (66, 78, 82))
    for mx in range(gx0 + 18, gx1 - 8, 22):
        _fill(atlas, (mx, gy0, mx + 3, gy1), (66, 78, 82))
    for band in range(gy0 + 8, gy1 - 6, 10):
        atlas[band:band + 2, gx0 + 4:gx1 - 4, :3] = (36, 58, 68)
    for bx in range(gx0 + 8, gx1 - 12, 22):
        for step in range(26):
            yy = gy1 - 8 - step
            xx = bx + step // 2
            if gy0 + 5 <= yy < gy1 - 5 and gx0 + 4 <= xx < gx1 - 4:
                atlas[yy, xx:xx + 4, :3] = (54, 82, 94)
    # Metals and dark trim.
    _plate_texture(atlas, TILES["metal"], (140, 148, 150), 164, streaks=0.03, noise=2.0, seam_x=0, seam_y=0)
    _plate_texture(atlas, TILES["dark"], (36, 40, 44), 165, streaks=0.02, noise=2.0, seam_x=0, seam_y=0)
    # Main/tail rotor blades: dark composite with longitudinal streaks.
    _plate_texture(atlas, TILES["rotor"], (46, 50, 54), 166, streaks=0.10, noise=1.8, seam_x=0, seam_y=0)
    rx0, ry0, rx1, ry1 = TILES["rotor"]
    _fill(atlas, (rx0, ry0 + (ry1 - ry0) // 2 - 2, rx1, ry0 + (ry1 - ry0) // 2 + 2), (72, 76, 80))
    # Cargo ramp / cabin door panels: dark olive with horizontal ribs.
    _plate_texture(atlas, TILES["cargo"], (52, 60, 50), 167, streaks=0.04, noise=2.2, seam_x=0, seam_y=26, seam_alpha=0.28)
    cx0, cy0, cx1, cy1 = TILES["cargo"]
    for yy in range(cy0 + 8, cy1 - 2, 14):
        _fill(atlas, (cx0 + 3, yy, cx1 - 3, yy + 2), (36, 42, 36))
    # Engine intake grille: dark mouth with metal slats.
    gx0, gy0, gx1, gy1 = TILES["grille"]
    atlas[gy0:gy1, gx0:gx1, :3] = (20, 22, 24)
    for yy in range(gy0 + 4, gy1 - 2, 7):
        atlas[yy:yy + 2, gx0 + 4:gx1 - 4, :3] = (92, 100, 102)
    # Rear ramp hazard band: yellow with black diagonal stripes.
    hx0, hy0, hx1, hy1 = TILES["hazard"]
    atlas[hy0:hy1, hx0:hx1, :3] = (198, 166, 58)
    for yy in range(hy0, hy1):
        for xx in range(hx0, hx1):
            if ((xx + yy) // 7) % 2 == 0:
                atlas[yy, xx, :3] = (34, 32, 26)
    # Flat shadow tile.
    _fill(atlas, TILES["shadow"], (16, 18, 20))
    # House-colour painted panels: tail band, engine bands, rotor tips, wing stripes.
    _plate_texture(atlas, TILES["red"], (214, 218, 220), 168, streaks=0.02, noise=1.8, seam_x=0, seam_y=0)
    rx0, ry0, rx1, ry1 = TILES["red"]
    mask[ry0:ry1, rx0:rx1, :3] = RED
    # Unlit lamps: warm white navigation lights and red beacon.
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


def add_sphere(part, center, r, seg, rings, tile, sx=1.0, sy=1.0, sz=1.0):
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
            avg_x = (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25
            avg_z = (p0[2] + p1[2] + p2[2] + p3[2]) * 0.25
            hint = (avg_x, 0.0, avg_z - (zc_a + zc_b) * 0.5)
            if abs(hint[0]) < 1e-6 and abs(hint[2]) < 1e-6:
                hint = (0.0, 0.0, 1.0)
            part.add_face([p0, p1, p2, p3], tile, hint=hint)
    if cap_front:
        first = stations[0]
        center = (0.0, first[0], (first[2] + first[3]) * 0.5)
        for i in range(count):
            j = (i + 1) % count
            part.add_face([center, rings[0][i], rings[0][j]], tile, hint=(0, -1, 0))
    if cap_back:
        last = stations[-1]
        center = (0.0, last[0], (last[2] + last[3]) * 0.5)
        for i in range(count):
            j = (i + 1) % count
            part.add_face([center, rings[-1][i], rings[-1][j]], tile, hint=(0, 1, 0))


# ---------------------------------------------------------------------------
# Heavy tandem-lift helicopter geometry (Blender: forward -Y, up +Z, metres;
# nose Y=-8.5, tailcone Y=+8.5, front rotor hub Y=-4.8, rear hub Y=+4.8,
# rotor radius 6.4, rear hub top Z=5.68, wheels Z=0).
# ---------------------------------------------------------------------------
HULL_SHAPE = [
    (-0.92, 0.06), (-0.76, 0.00), (0.76, 0.00), (0.92, 0.06),
    (1.00, 0.26), (1.00, 0.74), (0.92, 0.94), (0.74, 1.00),
    (-0.74, 1.00), (-0.92, 0.94), (-1.00, 0.74), (-1.00, 0.26),
]
CANOPY_SHAPE = [
    (-1.00, 0.00), (-0.82, 0.60), (-0.42, 0.94), (0.42, 0.94),
    (0.82, 0.60), (1.00, 0.00),
]


def build_fuselage(body):
    stations = [
        (-8.50, 0.32, 1.45, 2.02),
        (-8.15, 0.68, 1.30, 2.25),
        (-7.55, 0.98, 1.22, 2.62),
        (-6.60, 1.25, 1.16, 3.10),
        (-5.40, 1.60, 1.08, 3.60),
        (-4.60, 1.72, 1.04, 3.72),
        (-1.00, 1.72, 1.00, 3.74),
        (2.60, 1.72, 1.02, 3.74),
        (5.30, 1.72, 1.04, 3.72),
        (5.62, 1.50, 1.20, 3.56),
        (5.98, 1.02, 1.58, 3.14),
        (6.55, 0.74, 2.06, 2.92),
        (7.60, 0.54, 2.26, 2.80),
        (8.50, 0.38, 2.38, 2.62),
    ]
    add_loft(body, stations, HULL_SHAPE, TILES["hull"])

    # Raised cockpit greenhouse over the forward fuselage.
    canopy = [
        (-7.90, 0.18, 2.12, 2.92),
        (-7.55, 0.62, 2.24, 3.14),
        (-6.95, 0.96, 2.42, 3.42),
        (-6.20, 1.10, 2.58, 3.76),
        (-5.60, 1.08, 2.75, 4.06),
        (-5.20, 0.90, 2.86, 4.12),
    ]
    add_loft(body, canopy, CANOPY_SHAPE, TILES["glass"])

    # Nose weather radar dome and chin sensor ball.
    add_sphere(body, (0.0, -7.95, 2.06), 0.22, 12, 7, TILES["metal"], sx=1.0, sy=1.1, sz=0.8)
    add_sphere(body, (0.0, -7.15, 1.34), 0.25, 12, 7, TILES["dark"], sx=1.0, sy=1.25, sz=0.92)
    add_cylinder(body, (0.0, -7.47, 1.34), (0.0, -7.28, 1.34), 0.12, 0.16, 12, TILES["glass"])

    # Row of square cabin windows; the forward starboard pane is the door.
    window_centers = (-4.00, -2.65, -1.35, -0.05, 1.25, 2.45)
    for side in (1.0, -1.0):
        xa, xb = sorted((side * 1.725, side * 1.755))
        for yc in window_centers:
            if side < 0.0 and yc < -3.0:
                continue
            add_box(body, xa, xb, yc - 0.24, yc + 0.24, 2.62, 3.02, TILES["glass"])
        # House-colour cheatline above the cabin windows.
        xa, xb = sorted((side * 1.72, side * 1.752))
        add_box(body, xa, xb, -4.50, 2.50, 3.14, 3.36, TILES["red"])

    # Starboard forward sliding cabin door and its defensive door gun.
    add_box(body, -1.77, -1.725, -4.55, -3.35, 1.18, 2.92, TILES["dark"])
    add_box(body, -1.80, -1.77, -4.48, -3.42, 1.26, 2.84, TILES["cargo"])
    add_cylinder(body, (-1.86, -4.08, 2.05), (-1.88, -4.98, 2.05), 0.045, 0.045,
                 8, TILES["dark"], smooth=True, caps=True)
    add_cylinder(body, (-1.86, -3.88, 2.05), (-1.86, -4.08, 2.05), 0.085, 0.075,
                 8, TILES["metal"], smooth=True, caps=True)
    add_box(body, -1.98, -1.78, -4.12, -3.82, 1.88, 2.18, TILES["dark"], top_tile=TILES["metal"])
    add_box(body, -1.97, -1.83, -4.08, -3.86, 1.70, 1.88, TILES["cargo"])
    add_cylinder(body, (-1.72, -3.98, 1.96), (-1.88, -3.98, 2.03), 0.05, 0.05,
                 8, TILES["metal"], smooth=True, caps=True)

    # Rear loading ramp with hazard edge and house-colour header.
    add_box(body, -1.02, 1.02, 5.62, 5.96, 1.48, 3.20, TILES["dark"], top_tile=TILES["cargo"])
    add_box(body, -1.04, 1.04, 5.955, 5.995, 1.48, 1.66, TILES["hazard"])
    add_box(body, -1.04, 1.04, 5.955, 5.995, 3.02, 3.20, TILES["red"])


def build_engines(body):
    for side in (1.0, -1.0):
        sx = side
        # Painted turboshaft nacelle on each rear shoulder of the cabin roof.
        add_cylinder(body, (sx * 1.22, 1.40, 3.84), (sx * 1.27, 4.55, 3.94),
                     0.44, 0.38, 14, TILES["hull"], smooth=True, caps=True)
        # Front intake mouth.
        add_cylinder(body, (sx * 1.22, 1.40, 3.84), (sx * 1.22, 1.58, 3.84),
                     0.39, 0.39, 14, TILES["grille"], smooth=False, caps=True)
        # Rear exhaust stub angled up toward the rear pylon.
        add_cylinder(body, (sx * 1.27, 4.48, 3.94), (sx * 1.36, 5.10, 4.10),
                     0.29, 0.22, 12, TILES["dark"], smooth=True, caps=True)
        # House-colour band around each nacelle.
        add_cylinder(body, (sx * 1.245, 2.82, 3.88), (sx * 1.252, 3.08, 3.89),
                     0.415, 0.405, 14, TILES["red"], smooth=True, caps=False)


def build_rotors(body):
    """Rear gearbox pylon and both three-blade tandem rotors."""
    # Rear pylon: broad at the cabin roof, tapering to the aft gearbox.
    bx, by0, by1 = 0.86, 4.10, 5.98
    tx, ty0, ty1 = 0.42, 4.48, 5.52
    zb, zt = 3.64, 5.16
    v = {
        "bf_l": (-bx, by0, zb), "bf_r": (bx, by0, zb),
        "br_l": (-bx, by1, zb), "br_r": (bx, by1, zb),
        "tf_l": (-tx, ty0, zt), "tf_r": (tx, ty0, zt),
        "tr_l": (-tx, ty1, zt), "tr_r": (tx, ty1, zt),
    }
    quads = [
        (["bf_l", "br_l", "tr_l", "tf_l"], TILES["hull"], (-1, 0, 0)),
        (["bf_r", "br_r", "tr_r", "tf_r"], TILES["hull"], (1, 0, 0)),
        (["bf_l", "tf_l", "tf_r", "bf_r"], TILES["wing"], (0, -1, 0)),
        (["br_l", "br_r", "tr_r", "tr_l"], TILES["wing"], (0, 1, 0)),
        (["tf_l", "tr_l", "tr_r", "tf_r"], TILES["wing"], (0, 0, 1)),
        (["bf_l", "bf_r", "br_r", "br_l"], TILES["hull"], (0, 0, -1)),
    ]
    for names, tile, hint in quads:
        body.add_face([v[n] for n in names], tile, hint=hint)
    # House-colour band wrapped around both sloped sides of the pylon.
    for side in (1.0, -1.0):
        for t0, t1 in ((0.52, 0.66),):
            def edge(t):
                hw = bx + t * (tx - bx)
                y0 = by0 + t * (ty0 - by0)
                y1 = by1 + t * (ty1 - by1)
                return hw, y0, y1, zb + t * (zt - zb)
            hw0, y00, y10, z0 = edge(t0)
            hw1, y01, y11, z1 = edge(t1)
            pts = [
                (side * (hw0 + 0.012), y00, z0),
                (side * (hw0 + 0.012), y10, z0),
                (side * (hw1 + 0.012), y11, z1),
                (side * (hw1 + 0.012), y01, z1),
            ]
            body.add_face(pts, TILES["red"], hint=(side, 0, 0))

    # Front rotor mast over the forward cabin.
    add_cylinder(body, (0.0, -4.80, 3.66), (0.0, -4.80, 3.94), 0.44, 0.34,
                 14, TILES["metal"], smooth=True, caps=True)
    add_cylinder(body, (0.0, -4.80, 3.94), (0.0, -4.80, 4.48), 0.19, 0.13,
                 12, TILES["dark"], smooth=True, caps=True)
    add_cylinder(body, (0.0, -4.80, 4.44), (0.0, -4.80, 4.56), 0.42, 0.38,
                 16, TILES["metal"], smooth=True, caps=True)
    add_cylinder(body, (0.0, -4.80, 4.56), (0.0, -4.80, 4.62), 0.16, 0.10,
                 12, TILES["dark"], smooth=True, caps=True)

    # Rear rotor gearbox on the pylon top and its mast/hub.
    add_cylinder(body, (0.0, 4.80, 5.12), (0.0, 4.80, 5.34), 0.46, 0.40,
                 16, TILES["metal"], smooth=True, caps=True)
    add_cylinder(body, (0.0, 4.80, 5.34), (0.0, 4.80, 5.56), 0.21, 0.15,
                 12, TILES["dark"], smooth=True, caps=True)
    add_cylinder(body, (0.0, 4.80, 5.50), (0.0, 4.80, 5.62), 0.42, 0.38,
                 16, TILES["metal"], smooth=True, caps=True)
    add_cylinder(body, (0.0, 4.80, 5.62), (0.0, 4.80, 5.68), 0.16, 0.10,
                 12, TILES["dark"], smooth=True, caps=True)

def build_front_rotor():
    """Front three-blade rotor in rotor_front's hub-centred local space."""
    rotor = Part("rotor_front")
    for deg in (0.0, 120.0, 240.0):
        rad = math.radians(deg)
        add_blade(rotor, (0.0, 0.0), math.cos(rad), math.sin(rad), 6.40, 0.52, 0.40,
                  -0.05, 0.05, TILES["rotor"], TILES["red"])
    return rotor


def build_rear_rotor():
    """Rear three-blade rotor in rotor_rear's hub-centred local space."""
    rotor = Part("rotor_rear")
    for deg in (180.0, 60.0, 300.0):
        rad = math.radians(deg)
        add_blade(rotor, (0.0, 0.0), math.cos(rad), math.sin(rad), 6.40, 0.52, 0.40,
                  -0.05, 0.05, TILES["rotor"], TILES["red"])
    return rotor


def add_blade(part, hub, dx, dy, length, chord_root, chord_tip, z0, z1, tile, tip_tile):
    """One tapered rotor blade along an axis direction, with a coloured tip."""
    px, py = -dy, dx  # chord direction
    stations = [(0.30, chord_root, tile), (length - 0.42, chord_tip, tile), (length, chord_tip, tip_tile)]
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
    # Root and tip caps.
    root_center = (hub[0] + dx * stations[0][0], hub[1] + dy * stations[0][0], (z0 + z1) * 0.5)
    tip_center = (hub[0] + dx * stations[-1][0], hub[1] + dy * stations[-1][0], (z0 + z1) * 0.5)
    for i in range(4):
        j = (i + 1) % 4
        part.add_face([root_center, rings[0][i], rings[0][j]], TILES["rotor"], hint=(-dx, -dy, 0))
        part.add_face([tip_center, rings[-1][i], rings[-1][j]], tip_tile, hint=(dx, dy, 0))


def build_tail(body):
    # Swept vertical fin with a house-colour band and beacon.
    yb0, yb1, yt0, yt1 = 7.05, 8.30, 7.62, 8.32
    zb, zt = 2.78, 4.14
    hb, ht = 0.10, 0.055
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
    for side in (1.0, -1.0):
        t0, t1 = 0.42, 0.72
        h0 = hb + t0 * (ht - hb)
        h1 = hb + t1 * (ht - hb)
        z0 = zb + t0 * (zt - zb)
        z1 = zb + t1 * (zt - zb)
        yl0 = yb0 + t0 * (yt0 - yb0)
        yr0 = yb1 + t0 * (yt1 - yb1)
        yl1 = yb0 + t1 * (yt0 - yb0)
        yr1 = yb1 + t1 * (yt1 - yb1)
        pts = [
            (side * (h0 + 0.010), yl0, z0),
            (side * (h0 + 0.010), yr0, z0),
            (side * (h1 + 0.010), yr1, z1),
            (side * (h1 + 0.010), yl1, z1),
        ]
        body.add_face(pts, TILES["red"], hint=(side, 0, 0))
    # Tail beacon.
    add_box(body, -0.055, 0.055, 7.92, 8.08, 4.14, 4.24, TILES["lampred"])

    # Horizontal stabiliser with house-colour tips.
    add_box(body, -2.15, 2.15, 7.30, 8.20, 2.66, 2.80, TILES["hull"], top_tile=TILES["wing"], bottom=True)
    for side in (1.0, -1.0):
        x0, x1 = sorted((side * 1.90, side * 2.15))
        add_box(body, x0, x1, 7.30, 8.20, 2.658, 2.802, TILES["red"], top_tile=TILES["red"], bottom=True)


def build_gear(body):
    for side in (1.0, -1.0):
        # Side fuel/gear sponson with house-colour stripes.
        x0, x1 = sorted((side * 1.48, side * 2.10))
        add_box(body, x0, x1, -1.85, 2.10, 0.92, 1.52, TILES["hull"], top_tile=TILES["wing"], bottom=True)
        sx0, sx1 = sorted((side * 1.55, side * 2.04))
        add_box(body, sx0, sx1, -1.40, 1.70, 1.522, 1.535, TILES["red"])
        ox0, ox1 = sorted((side * 2.10, side * 2.115))
        add_box(body, ox0, ox1, -1.30, 1.50, 1.12, 1.30, TILES["red"])
        # Navigation lamp on the sponson nose.
        lx0, lx1 = sorted((side * 1.86, side * 2.04))
        add_box(body, lx0, lx1, -1.90, -1.85, 1.34, 1.44,
                TILES["lamp"] if side > 0.0 else TILES["lampred"])
        # Two wheels per sponson, ground contact at Z=0.
        for wy in (-0.85, 1.55):
            add_cylinder(body, (side * 1.88 - 0.13, wy, 0.34), (side * 1.88 + 0.13, wy, 0.34),
                         0.34, 0.34, 14, TILES["dark"], smooth=True, caps=True)
            hx = side * (1.88 + 0.13)
            add_cylinder(body, (hx, wy, 0.34), (hx + side * 0.025, wy, 0.34),
                         0.15, 0.15, 12, TILES["metal"], smooth=True, caps=True)
            add_cylinder(body, (side * 1.86, wy, 0.55), (side * 1.86, wy, 0.95),
                         0.06, 0.07, 8, TILES["dark"], smooth=True, caps=True)

    # Tail wheel under the rear fuselage; ground contact at Z=0.
    add_cylinder(body, (-0.10, 7.40, 0.27), (0.10, 7.40, 0.27), 0.27, 0.27,
                 12, TILES["dark"], smooth=True, caps=True)
    add_cylinder(body, (0.0, 7.40, 0.27), (0.0, 7.40, 2.35), 0.06, 0.07,
                 8, TILES["dark"], smooth=True, caps=True)


def build_body():
    body = Part("body")
    build_fuselage(body)
    build_engines(body)
    build_rotors(body)
    build_tail(body)
    build_gear(body)
    return body


def build_shadow():
    """Flat fuselage, sponson and two tandem rotor discs at Z=0.04."""
    shadow = Part("shadow")
    z = 0.04

    def rect(x0, x1, y0, y1):
        shadow.add_face([(x0, y0, z), (x1, y0, z), (x1, y1, z)], TILES["shadow"], hint=(0, 0, 1))
        shadow.add_face([(x0, y0, z), (x1, y1, z), (x0, y1, z)], TILES["shadow"], hint=(0, 0, 1))

    rect(-1.75, 1.75, -8.40, 8.40)
    rect(-2.05, 2.05, -1.80, 2.05)
    for hub_y in (-4.80, 4.80):
        rx, ry, sides = 6.35, 5.45, 16
        center = (0.0, hub_y, z)
        rim = [
            (rx * math.cos(2.0 * math.pi * i / sides),
             hub_y + ry * math.sin(2.0 * math.pi * i / sides), z)
            for i in range(sides)
        ]
        for i in range(sides):
            shadow.add_face([center, rim[i], rim[(i + 1) % sides]],
                            TILES["shadow"], hint=(0, 0, 1))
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
    image = bpy.data.images.new("HLIFTAtlas", width=ATLAS_SIZE, height=ATLAS_SIZE, alpha=True, float_buffer=False)
    image.colorspace_settings.name = "sRGB"
    flipped = np.flipud(atlas).astype(np.float32) / 255.0
    image.pixels.foreach_set(np.ascontiguousarray(flipped).reshape(-1))
    image.update()
    image.file_format = "PNG"
    image.pack()

    mat = bpy.data.materials.new("HLIFTAtlas")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Linear"
    tex.location = (-360, 260)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.66
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.35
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
        print("HLIFT export: dropped unsupported glTF kwargs:", ", ".join(dropped))
    bpy.ops.export_scene.gltf(**kwargs)


def canonicalize_glb(path):
    """Rewrite a GLB with sorted JSON keys and 4-byte aligned chunks."""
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
    gltf = json.loads(chunks[b"JSON"].decode("utf-8"))
    bin_chunk = chunks.get(b"BIN\x00", b"")
    json_bytes = json.dumps(gltf, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, 0)
    out += struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    if bin_chunk:
        padded = bin_chunk + b"\x00" * ((4 - len(bin_chunk) % 4) % 4)
        out += struct.pack("<I4s", len(padded), b"BIN\x00") + padded
    struct.pack_into("<I", out, 8, len(out))
    with open(path, "wb") as handle:
        handle.write(bytes(out))



def inject_rotor_animation(path, specs):
    """Append one ``body`` clip with a rotation channel per rotor node.

    ``specs`` is ``(node_name, axis, keys, symmetry_blades)``. Keys cover one
    blade-symmetry period so frame ``k`` (the HVA body counter modulo the key
    count) steps the rotor evenly around its axis, matching the engine's
    node-animation playback.
    """
    data = open(path, "rb").read()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2 and length == len(data)
    pos = 12
    chunks = {}
    while pos + 8 <= len(data):
        clen, ctype = struct.unpack_from("<I4s", data, pos)
        chunks[ctype] = data[pos + 8:pos + 8 + clen]
        pos += 8 + clen
    gltf = json.loads(chunks[b"JSON"].decode("utf-8"))
    bin_out = bytearray(chunks.get(b"BIN\x00", b""))
    nodes = gltf.get("nodes", [])
    by_name = {node.get("name"): index for index, node in enumerate(nodes)}

    def add_view(raw):
        while len(bin_out) % 4:
            bin_out.append(0)
        offset = len(bin_out)
        bin_out.extend(raw)
        index = len(gltf.setdefault("bufferViews", []))
        gltf["bufferViews"].append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        })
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
    for node_name, axis, keys, symmetry in specs:
        if node_name not in by_name:
            continue
        angle_step = 2.0 * math.pi / (float(symmetry) * float(keys))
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
        samplers.append({
            "input": time_accessor,
            "interpolation": "LINEAR",
            "output": out_accessor,
        })
        channels.append({
            "sampler": len(samplers) - 1,
            "target": {"node": by_name[node_name], "path": "rotation"},
        })
    gltf["animations"] = [{
        "name": "body",
        "channels": channels,
        "samplers": samplers,
    }]
    gltf.setdefault("buffers", [{"byteLength": 0}])[0]["byteLength"] = len(bin_out)
    json_bytes = json.dumps(gltf, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, 0)
    out += struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    padded = bytes(bin_out) + b"\x00" * ((4 - len(bin_out) % 4) % 4)
    out += struct.pack("<I4s", len(padded), b"BIN\x00") + padded
    struct.pack_into("<I", out, 8, len(out))
    with open(path, "wb") as handle:
        handle.write(bytes(out))


# ---------------------------------------------------------------------------
# Cameo / preview render (Workbench, deterministically composited)
# ---------------------------------------------------------------------------
def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_vehicle(scene, out_dir, width, height, preview=False, view=None):
    """Render the model over transparent film; return (rgba uint8 HxWx4, info)."""
    cam_data = bpy.data.cameras.new("HLIFTCameoCam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("HLIFTCameoCam", cam_data)
    scene.collection.objects.link(cam)
    target = Vector((0.0, 0.0, 2.45))
    cam.location = Vector((-19.0, -24.0, 13.5))
    if view == "top":
        target = Vector((0.0, 0.0, 0.0))
        cam.location = Vector((0.0, 0.0, 44.0))
        cam_data.ortho_scale = 30.0
    elif preview:
        cam_data.ortho_scale = 25.5
        cam.location = Vector((-20.5, -25.5, 14.2))
    else:
        cam_data.ortho_scale = 25.5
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
    horizon = float(height) * 0.44
    sky_t = np.clip(yy / horizon, 0.0, 1.0)
    sky_top = np.array([118.0, 152.0, 190.0])
    sky_bot = np.array([198.0, 214.0, 226.0])
    sky = sky_top[None, None, :] + (sky_bot - sky_top)[None, None, :] * sky_t[..., None]
    ground_t = np.clip((yy - horizon) / (height - horizon), 0.0, 1.0)
    ground_top = np.array([122.0, 132.0, 92.0])
    ground_bot = np.array([64.0, 76.0, 54.0])
    ground = ground_top[None, None, :] + (ground_bot - ground_top)[None, None, :] * ground_t[..., None]
    bands = (np.sin(xx * 0.05 + yy * 0.13) * 0.5 + np.sin(xx * 0.11 - yy * 0.07) * 0.5)
    ground += bands[..., None] * np.array([8.0, 10.0, 6.0]) * (0.3 + 0.7 * ground_t[..., None])
    haze = np.exp(-((yy - horizon) / (height * 0.045)) ** 2)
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
    # Crisp "LFT" label at bottom-right in the validator's label colour.
    draw_text(out, "LFT", 120 - 4 - 34, 96 - 4 - 14, 2, (255, 236, 150), shadow=(14, 22, 34), spacing=1)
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
    parser.add_argument("--out", required=True, help="output folder (e.g. data/Mods/HLIFT)")
    parser.add_argument("--preview", default=None, help="optional path for a larger inspection render")
    args = parser.parse_args(argv)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    atlas, mask = make_atlas()
    scene = reset_scene()
    material, _image = make_material(atlas)

    parts = [build_body(), build_shadow(), build_front_rotor(), build_rear_rotor()]
    objects = {}
    for part in parts:
        objects[part.name] = part_to_object(part, material)
    # Rotor parts are body children placed at their hub origins; their mesh
    # vertices are hub-local so the body clip spins them about the mast.
    objects["rotor_front"].parent = objects["body"]
    objects["rotor_front"].location = (0.0, -4.80, 4.51)
    objects["rotor_rear"].parent = objects["body"]
    objects["rotor_rear"].location = (0.0, 4.80, 5.59)
    tri_total = sum(max(1, len(p.vertices) - 2) for o in objects.values() for p in o.data.polygons)
    vert_total = sum(len(o.data.vertices) for o in objects.values())
    print("HLIFT parts: %d triangles, %d source vertices" % (tri_total, vert_total))
    print("HLIFT FLH: primary=%s" % (PRIMARY_FLH,))

    with open(os.path.join(out_dir, "HLIFT.mask.png"), "wb") as handle:
        handle.write(png_bytes(mask))

    glb_path = os.path.join(out_dir, "HLIFT.glb")
    export_glb(glb_path, [
        objects["body"], objects["shadow"],
        objects["rotor_front"], objects["rotor_rear"],
    ])
    inject_rotor_animation(glb_path, [
        ("rotor_front", "Y", 8, 3),
        ("rotor_rear", "Y", 8, 3),
    ])
    canonicalize_glb(glb_path)

    # Cameo render: hide the flat shadow planform from the beauty render.
    objects["shadow"].hide_render = True
    render_rgba = render_vehicle(scene, out_dir, 240, 192, preview=False)
    composite = composite_scene(render_rgba, 240, 192)
    cameo = finalize_cameo(composite)
    with open(os.path.join(out_dir, "HLIFTICON.png"), "wb") as handle:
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
        half = np.zeros((48, 60, 4), dtype=np.uint8)
        for cy in range(48):
            for cx in range(60):
                block = cameo[cy * 2:cy * 2 + 2, cx * 2:cx * 2 + 2, :3].astype(np.float32).mean(axis=(0, 1))
                half[cy, cx, :3] = np.clip(np.rint(block), 0, 255).astype(np.uint8)
                half[cy, cx, 3] = 255
        with open(root + "-60" + ext, "wb") as handle:
            handle.write(png_bytes(half))

    bounds = validator.glb_bounds(glb_path)
    report = validator.glb_checks(glb_path)
    print("HLIFT bounds (glTF):", json.dumps(bounds, sort_keys=True))
    print("HLIFT GLB:", json.dumps(report, sort_keys=True))
    print("HLIFT cameo:", json.dumps(inspect_cameo(cameo), sort_keys=True))
    for name in ("HLIFT.glb", "HLIFT.mask.png", "HLIFTICON.png"):
        path = os.path.join(out_dir, name)
        print("HLIFT wrote %s (%d bytes)" % (name, os.path.getsize(path)))


if __name__ == "__main__":
    main()

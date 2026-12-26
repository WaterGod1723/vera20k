"""Build the ASCT Pathfinder Auto-Scout mod art with Blender 5.3 headless.

Run:
    blender.exe -b --factory-startup --python tools/asct/build_art.py -- --out data/Mods/ASCT

Outputs (all original, procedurally generated; no external images or fonts):
    ASCT.glb       binary glTF 2.0 model, nodes body/shadow, embedded
                   512x512 base-colour atlas
    ASCT.mask.png  512x512 RGBA house-colour (red) / unlit (green) mask
    ASCTICON.png   120x96 RGBA opaque cameo (2x the 60x48 game canvas)

Blender axes used while modelling: forward/bow = -Y, port +X, up +Z, metres.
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
# Design constants (keep in sync with asct-rules.ini / asct-art.ini and
# tools/asct/validate.py)
# ---------------------------------------------------------------------------
ATLAS_SIZE = 512
MODEL_SIZE_LEPTONS = 210
BODY_LENGTH_M = 6.2
BODY_WIDTH_M = 2.45
BODY_HEIGHT_M = 2.75

# Tiny 5x7 bitmap font (letters and digits the art needs).
FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "N": ["10001", "11001", "10101", "10101", "10011", "10001", "10001"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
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


def draw_text(img, text, x, y, scale, color, mask=None, mask_color=None, spacing=1, shadow=None):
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
                if mask is not None and mask_color is not None:
                    mask[py0:py0 + scale, px0:px0 + scale, :3] = mask_color
        cursor += (5 + spacing) * scale


# ---------------------------------------------------------------------------
# Atlas tiles (pixel coordinates, top-left origin, half-open rectangles)
# ---------------------------------------------------------------------------
TILES = {
    "shell": (4, 4, 252, 148),
    "roof": (260, 4, 508, 148),
    "lower": (4, 156, 252, 260),
    "tire": (260, 156, 508, 266),
    "metal": (4, 272, 128, 390),
    "dark": (132, 272, 252, 390),
    "window": (4, 400, 128, 472),
    "grille": (132, 400, 252, 472),
    "shadow": (260, 272, 380, 390),
    "red": (4, 480, 128, 508),
    "lamp": (132, 480, 188, 508),
    "lampred": (196, 480, 252, 508),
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

    # Olive-drab painted scout hull with panel seams.
    _plate_texture(atlas, TILES["shell"], (86, 100, 68), 61, streaks=0.05, noise=2.4, seam_x=44, seam_y=52, seam_alpha=0.15)
    # Lighter roof panel with longitudinal ribs.
    _plate_texture(atlas, TILES["roof"], (104, 118, 82), 62, streaks=0.04, noise=2.2, seam_x=64, seam_y=0, seam_alpha=0.12)
    rx0, ry0, rx1, ry1 = TILES["roof"]
    for gy in range(ry0 + 12, ry1 - 6, 18):
        atlas[gy:gy + 2, rx0 + 5:rx1 - 5, :3] = (88, 102, 70)
        atlas[gy + 2:gy + 3, rx0 + 5:rx1 - 5, :3] = (120, 134, 96)
    # Lower sill cladding, slightly darker.
    _plate_texture(atlas, TILES["lower"], (64, 76, 52), 63, streaks=0.04, noise=2.4, seam_x=32, seam_y=0, seam_alpha=0.18)
    # Tires: dark rubber with chunky tread blocks.
    x0, y0, x1, y1 = TILES["tire"]
    _plate_texture(atlas, TILES["tire"], (30, 30, 32), 64, streaks=0.02, noise=2.0, seam_x=0, seam_y=0)
    for ty in range(y0 + 4, y1 - 2, 10):
        atlas[ty:ty + 5, x0 + 2:x1 - 2, :3] = (42, 42, 46)
        atlas[ty + 5:ty + 7, x0 + 2:x1 - 2, :3] = (20, 20, 22)
    # Metals and dark trim.
    _plate_texture(atlas, TILES["metal"], (132, 140, 128), 65, streaks=0.03, noise=2.2, seam_x=0, seam_y=0)
    _plate_texture(atlas, TILES["dark"], (38, 42, 36), 66, streaks=0.02, noise=2.0, seam_x=0, seam_y=0)

    # Windows: dark teal glass with frame bars and a faint sky reflection.
    wx0, wy0, wx1, wy1 = TILES["window"]
    atlas[wy0:wy1, wx0:wx1, :3] = (24, 42, 46)
    _fill(atlas, (wx0, wy0, wx1, wy0 + 4), (74, 86, 82))
    _fill(atlas, (wx0, wy1 - 4, wx1, wy1), (74, 86, 82))
    for mx in range(wx0 + 18, wx1 - 8, 22):
        _fill(atlas, (mx, wy0, mx + 3, wy1), (74, 86, 82))
    for band in range(wy0 + 8, wy1 - 6, 9):
        atlas[band:band + 2, wx0 + 4:wx1 - 4, :3] = (38, 62, 68)
    # A pale diagonal reflection stripe across each pane.
    for bx in range(wx0 + 8, wx1 - 12, 22):
        for step in range(26):
            yy = wy1 - 8 - step
            xx = bx + step // 2
            if wy0 + 5 <= yy < wy1 - 5 and wx0 + 4 <= xx < wx1 - 4:
                atlas[yy, xx:xx + 4, :3] = (50, 78, 84)

    # Front grille: dark slats.
    gx0, gy0, gx1, gy1 = TILES["grille"]
    atlas[gy0:gy1, gx0:gx1, :3] = (24, 26, 28)
    for yy in range(gy0 + 3, gy1 - 2, 6):
        atlas[yy:yy + 3, gx0 + 3:gx1 - 3, :3] = (84, 92, 98)

    # Flat shadow tile.
    _fill(atlas, TILES["shadow"], (16, 18, 20))

    # House-colour (red mask) painted panels: side stripe, roof bands, bumpers.
    px0, py0, px1, py1 = TILES["red"]
    _plate_texture(atlas, TILES["red"], (214, 218, 220), 68, streaks=0.02, noise=1.8, seam_x=0, seam_y=0)
    mask[py0:py1, px0:px1, :3] = RED

    # Unlit lamps: warm white headlights and red taillights (green mask).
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

    def add_face(self, pts, tile, hint=None, uv_range=None, uvs=None, smooth=False):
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
            if uv_range is not None:
                a0, a1, b0, b1 = uv_range
            else:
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


def add_box(part, x0, x1, y0, y1, z0, z1, tile, top_tile=None, bottom=False, top_uv=None):
    add_face = part.add_face
    add_face([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)], tile, hint=(-1, 0, 0))
    add_face([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], tile, hint=(1, 0, 0))
    add_face([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], tile, hint=(0, -1, 0))
    add_face([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], tile, hint=(0, 1, 0))
    if top_tile is None:
        add_face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], tile, hint=(0, 0, 1))
    elif top_uv is not None:
        part.add_norm_face(
            [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            top_tile,
            (0, 0, 1),
            uvs=top_uv,
        )
    else:
        add_face([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], top_tile, hint=(0, 0, 1))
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


# ---------------------------------------------------------------------------
# Vehicle geometry (Blender: forward -Y, up +Z, metres; body Y -3.1..+3.1,
# X +-1.225, Z 0..2.75). A 6.2 m four-wheel recon car with a rear sensor mast.
# ---------------------------------------------------------------------------
DECK_Z = 1.05
CABIN_Z = 1.20
ROOF_Z = 2.08
WHEEL_R = 0.50
WHEEL_Y = (-1.85, 1.90)
HALF_LEN = 3.1
HALF_WIDTH = 1.225
MAST_X = 0.16
MAST_Y = 1.45


def cabin_half_width(z):
    return 1.10 - 0.16 * (z - CABIN_Z) / (ROOF_Z - CABIN_Z)


def cabin_front_y(z):
    return -1.62 + 0.52 * (z - CABIN_Z) / (ROOF_Z - CABIN_Z)


def cabin_rear_y(z):
    return 0.82 - 0.14 * (z - CABIN_Z) / (ROOF_Z - CABIN_Z)


def build_running_gear(body):
    # Underbody spine, axles and four chunky wheels.
    add_box(body, -0.92, 0.92, -2.95, 2.95, 0.32, 0.60, TILES["dark"], top_tile=TILES["dark"])
    for y in WHEEL_Y:
        add_cylinder(body, (-0.86, y, WHEEL_R), (0.86, y, WHEEL_R), 0.09, 0.09, 12,
                     TILES["dark"], smooth=True, caps=True)
        for side in (1.0, -1.0):
            add_cylinder(body, (side * 0.82, y, WHEEL_R), (side * 1.16, y, WHEEL_R),
                         WHEEL_R, WHEEL_R, 24, TILES["tire"], smooth=True, caps=True)
            add_cylinder(body, (side * 1.10, y, WHEEL_R), (side * HALF_WIDTH, y, WHEEL_R),
                         0.24, 0.24, 16, TILES["metal"], smooth=True, caps=True)
    # Side sill steps.
    for side in (1.0, -1.0):
        x0, x1 = sorted((side * 1.04, side * 1.12))
        add_box(body, x0, x1, -1.45, 1.50, 0.30, 0.44, TILES["dark"], top_tile=TILES["metal"])


def build_hull_and_windows(body):
    # Main lower hull, forward hood and rear equipment deck.
    add_box(body, -1.10, 1.10, -3.05, 3.05, 0.45, DECK_Z, TILES["shell"], top_tile=TILES["shell"])
    add_box(body, -1.04, 1.04, -3.08, -1.66, DECK_Z, 1.26, TILES["shell"], top_tile=TILES["shell"])
    add_box(body, -0.98, 0.98, 0.86, 3.00, DECK_Z, 1.42, TILES["roof"], top_tile=TILES["roof"])
    for side in (1.0, -1.0):
        # Sill cladding, house-colour side stripe, door seams and handle.
        x0, x1 = sorted((side * 1.06, side * 1.115))
        add_box(body, x0, x1, -2.95, 2.95, 0.48, 0.64, TILES["lower"], top_tile=TILES["lower"])
        x = side * 1.118
        pts = [(x, -2.90, 0.68), (x, 2.90, 0.68), (x, 2.90, 0.86), (x, -2.90, 0.86)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)] if side > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
        body.add_norm_face(pts, TILES["red"], (side, 0, 0), uvs=uvs)
        xs0, xs1 = sorted((side * 1.095, side * 1.12))
        add_box(body, xs0, xs1, -1.58, -1.55, 0.64, CABIN_Z, TILES["dark"])
        add_box(body, xs0, xs1, 0.56, 0.59, 0.64, CABIN_Z, TILES["dark"])
        hx0, hx1 = sorted((side * 1.10, side * 1.125))
        add_box(body, hx0, hx1, -1.32, -1.08, 1.36, 1.44, TILES["dark"])

    # Upper cabin: tapered sides, sloped windshield and rear.
    xb, xt = cabin_half_width(CABIN_Z), cabin_half_width(ROOF_Z)
    yf0, yf1 = cabin_front_y(CABIN_Z), cabin_front_y(ROOF_Z)
    yr0, yr1 = cabin_rear_y(CABIN_Z), cabin_rear_y(ROOF_Z)
    for side in (1.0, -1.0):
        body.add_face(
            [(side * xb, yf0, CABIN_Z), (side * xb, yr0, CABIN_Z),
             (side * xt, yr1, ROOF_Z), (side * xt, yf1, ROOF_Z)],
            TILES["shell"], hint=(side, 0, 0))
    body.add_face(
        [(-xb, yf0, CABIN_Z), (xb, yf0, CABIN_Z), (xt, yf1, ROOF_Z), (-xt, yf1, ROOF_Z)],
        TILES["shell"], hint=(0, -1, 0.4))
    body.add_face(
        [(-xb, yr0, CABIN_Z), (xb, yr0, CABIN_Z), (xt, yr1, ROOF_Z), (-xt, yr1, ROOF_Z)],
        TILES["shell"], hint=(0, 1, 0.2))
    body.add_norm_face(
        [(-xt, yf1, ROOF_Z), (xt, yf1, ROOF_Z), (xt, yr1, ROOF_Z), (-xt, yr1, ROOF_Z)],
        TILES["roof"], (0, 0, 1), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])

    # Windshield glass proud of the sloped nose.
    wz0, wz1 = 1.32, 1.96
    body.add_norm_face(
        [(-0.92, cabin_front_y(wz0) - 0.02, wz0), (0.92, cabin_front_y(wz0) - 0.02, wz0),
         (0.86, cabin_front_y(wz1) - 0.02, wz1), (-0.86, cabin_front_y(wz1) - 0.02, wz1)],
        TILES["window"], (0, -1, 0.4), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])

    def side_window(side, y0, y1, z0, z1):
        x0 = side * (cabin_half_width(z0) + 0.012)
        x1 = side * (cabin_half_width(z1) + 0.012)
        pts = [(x0, y0, z0), (x0, y1, z0), (x1, y1, z1), (x1, y0, z1)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)] if side > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
        body.add_norm_face(pts, TILES["window"], (side, 0, 0), uvs=uvs)

    for side in (1.0, -1.0):
        side_window(side, -1.42, -0.52, 1.36, 1.96)
        side_window(side, -0.34, 0.58, 1.36, 1.96)
        # Mirror arm and head.
        mx0, mx1 = sorted((side * 1.10, side * 1.17))
        add_box(body, mx0, mx1, -1.62, -1.56, 1.46, 1.52, TILES["dark"])
        hx0, hx1 = sorted((side * 1.12, side * HALF_WIDTH))
        add_box(body, hx0, hx1, -1.66, -1.50, 1.34, 1.62, TILES["dark"], top_tile=TILES["metal"])

    # Rear upper glass on the sloped back.
    rz0, rz1 = 1.34, 1.92
    body.add_norm_face(
        [(-0.84, cabin_rear_y(rz0) + 0.02, rz0), (0.84, cabin_rear_y(rz0) + 0.02, rz0),
         (0.80, cabin_rear_y(rz1) + 0.02, rz1), (-0.80, cabin_rear_y(rz1) + 0.02, rz1)],
        TILES["window"], (0, 1, 0.2), uvs=[(1, 1), (0, 1), (0, 0), (1, 0)])


def build_front_and_rear(body):
    # Front grille, headlights, house-colour band and bumper.
    body.add_norm_face(
        [(-0.50, -3.085, 0.72), (0.50, -3.085, 0.72), (0.50, -3.085, 1.08), (-0.50, -3.085, 1.08)],
        TILES["grille"], (0, -1, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    for side in (1.0, -1.0):
        cx = side * 0.80
        add_box(body, cx - 0.16, cx + 0.16, -3.095, -3.075, 0.92, 1.14, TILES["lamp"])
    body.add_norm_face(
        [(-1.04, -3.085, 1.16), (1.04, -3.085, 1.16), (1.04, -3.085, 1.26), (-1.04, -3.085, 1.26)],
        TILES["red"], (0, -1, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    add_box(body, -1.16, 1.16, -3.10, -3.04, 0.42, 0.70, TILES["metal"], top_tile=TILES["dark"])

    # Rear tailgate, taillights, house band and bumper.
    add_box(body, -0.96, 0.96, 3.05, 3.075, 0.66, 1.36, TILES["shell"], top_tile=TILES["shell"])
    add_box(body, -0.02, 0.02, 3.075, 3.09, 0.66, 1.36, TILES["dark"])
    for side in (1.0, -1.0):
        tx0, tx1 = sorted((side * 0.66, side * 0.86))
        add_box(body, tx0, tx1, 3.07, 3.095, 0.74, 0.96, TILES["lampred"])
    body.add_norm_face(
        [(-0.98, 3.078, 1.10), (0.98, 3.078, 1.10), (0.98, 3.078, 1.24), (-0.98, 3.078, 1.24)],
        TILES["red"], (0, 1, 0), uvs=[(1, 1), (0, 1), (0, 0), (1, 0)])
    add_box(body, -1.16, 1.16, 3.04, 3.10, 0.42, 0.70, TILES["metal"], top_tile=TILES["dark"])


def build_roof_and_mast(body):
    # Roof rails, roof bands and the roof electronics pod.
    for side in (1.0, -1.0):
        x0, x1 = sorted((side * 0.80, side * 0.86))
        add_box(body, x0, x1, -1.04, 0.62, ROOF_Z, ROOF_Z + 0.05, TILES["metal"], top_tile=TILES["metal"])
    for y0, y1 in ((-0.98, -0.58), (0.10, 0.56)):
        body.add_norm_face(
            [(-0.76, y0, ROOF_Z + 0.007), (0.76, y0, ROOF_Z + 0.007),
             (0.76, y1, ROOF_Z + 0.007), (-0.76, y1, ROOF_Z + 0.007)],
            TILES["red"], (0, 0, 1), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    add_box(body, -0.46, 0.46, -0.48, 0.24, ROOF_Z, ROOF_Z + 0.16, TILES["dark"], top_tile=TILES["metal"])
    add_box(body, -0.20, 0.20, -0.34, -0.08, ROOF_Z + 0.16, ROOF_Z + 0.22, TILES["lamp"])

    # Rear deck house-colour panel and the sensor mast base.
    body.add_norm_face(
        [(-0.72, 0.94, 1.427), (0.72, 0.94, 1.427), (0.72, 2.92, 1.427), (-0.72, 2.92, 1.427)],
        TILES["red"], (0, 0, 1), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    add_cylinder(body, (MAST_X, MAST_Y, 1.42), (MAST_X, MAST_Y, 1.62), 0.22, 0.16, 16,
                 TILES["dark"], smooth=True, caps=True)
    # Sensor mast, forward-facing dish and whip antenna (top at BODY_HEIGHT_M).
    add_cylinder(body, (MAST_X, MAST_Y, 1.62), (MAST_X, MAST_Y, 2.44), 0.08, 0.055, 12,
                 TILES["metal"], smooth=True, caps=True)
    add_cylinder(body, (MAST_X, MAST_Y - 0.06, 2.34), (MAST_X, MAST_Y, 2.34), 0.28, 0.10, 20,
                 TILES["metal"], smooth=True, caps=True)
    add_cylinder(body, (MAST_X, MAST_Y + 0.10, 2.44), (MAST_X, MAST_Y + 0.12, BODY_HEIGHT_M),
                 0.03, 0.012, 8, TILES["dark"], smooth=True, caps=True)
    # Rear marker lamp.
    add_box(body, -0.32, 0.32, 2.975, 3.00, 1.34, 1.40, TILES["lampred"])


def build_body():
    body = Part("body")
    build_running_gear(body)
    build_hull_and_windows(body)
    build_front_and_rear(body)
    build_roof_and_mast(body)
    return body


def build_shadow():
    """Flat planform silhouette at Z=0.05 matching the 6.2 x 2.45 m footprint."""
    shadow = Part("shadow")
    z = 0.05
    x, y0, y1 = HALF_WIDTH, -HALF_LEN, HALF_LEN
    shadow.add_face([(-x, y0, z), (x, y0, z), (x, y1, z)], TILES["shadow"], hint=(0, 0, 1))
    shadow.add_face([(-x, y0, z), (x, y1, z), (-x, y1, z)], TILES["shadow"], hint=(0, 0, 1))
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
    image = bpy.data.images.new("ASCTAtlas", width=ATLAS_SIZE, height=ATLAS_SIZE, alpha=True, float_buffer=False)
    image.colorspace_settings.name = "sRGB"
    flipped = np.flipud(atlas).astype(np.float32) / 255.0
    image.pixels.foreach_set(np.ascontiguousarray(flipped).reshape(-1))
    image.update()
    image.file_format = "PNG"
    image.pack()

    mat = bpy.data.materials.new("ASCTAtlas")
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
        print("ASCT export: dropped unsupported glTF kwargs:", ", ".join(dropped))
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


# ---------------------------------------------------------------------------
# Cameo / preview render (Workbench CPU, deterministically composited)
# ---------------------------------------------------------------------------
def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_vehicle(scene, out_dir, width, height, preview=False, view=None):
    """Render the model over transparent film; return (rgba uint8 HxWx4, info)."""
    cam_data = bpy.data.cameras.new("ASCTCameoCam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("ASCTCameoCam", cam_data)
    scene.collection.objects.link(cam)
    target = Vector((0.0, 0.0, 1.32))
    cam.location = Vector((9.6, -12.3, 6.9))
    if view == "top":
        target = Vector((0.0, 0.0, 0.0))
        cam.location = Vector((0.0, 0.0, 30.0))
        cam_data.ortho_scale = 11.0
    elif preview:
        cam_data.ortho_scale = 10.0
        cam.location = Vector((10.8, -13.8, 7.8))
    else:
        cam_data.ortho_scale = 8.7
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
    horizon = float(height) * 0.40
    sky_t = np.clip(yy / horizon, 0.0, 1.0)
    sky_top = np.array([132.0, 162.0, 196.0])
    sky_bot = np.array([204.0, 216.0, 224.0])
    sky = sky_top[None, None, :] + (sky_bot - sky_top)[None, None, :] * sky_t[..., None]
    ground_t = np.clip((yy - horizon) / (height - horizon), 0.0, 1.0)
    ground_top = np.array([124.0, 132.0, 88.0])
    ground_bot = np.array([68.0, 78.0, 52.0])
    ground = ground_top[None, None, :] + (ground_bot - ground_top)[None, None, :] * ground_t[..., None]
    # Stylised terraces / sparse grass bands on the ground.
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
    composite = np.clip((composite - 116.0) * 1.06 + 118.0, 0, 255)
    return composite


def finalize_cameo(composite_240):
    h, w, _ = composite_240.shape
    small = composite_240.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    out = np.zeros((h // 2, w // 2, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(small), 0, 255).astype(np.uint8)
    out[..., 3] = 255
    # Crisp "ASCT" label at bottom-right in the validator's label colour.
    draw_text(out, "ASCT", 120 - 4 - 46, 96 - 4 - 14, 2, (255, 236, 150), shadow=(14, 22, 34), spacing=1)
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
    parser.add_argument("--out", required=True, help="output folder (e.g. data/Mods/ASCT)")
    parser.add_argument("--preview", default=None, help="optional path for a larger inspection render")
    args = parser.parse_args(argv)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    atlas, mask = make_atlas()
    scene = reset_scene()
    material, _image = make_material(atlas)

    parts = [build_body(), build_shadow()]
    objects = {}
    for part in parts:
        objects[part.name] = part_to_object(part, material)
    tri_total = sum(max(1, len(p.vertices) - 2) for o in objects.values() for p in o.data.polygons)
    vert_total = sum(len(o.data.vertices) for o in objects.values())
    print("ASCT parts: %d triangles, %d source vertices" % (tri_total, vert_total))

    with open(os.path.join(out_dir, "ASCT.mask.png"), "wb") as handle:
        handle.write(png_bytes(mask))

    glb_path = os.path.join(out_dir, "ASCT.glb")
    export_glb(glb_path, [objects["body"], objects["shadow"]])
    canonicalize_glb(glb_path)

    # Cameo render: hide the flat shadow planform from the beauty render.
    objects["shadow"].hide_render = True
    render_rgba = render_vehicle(scene, out_dir, 240, 192, preview=False)
    composite = composite_scene(render_rgba, 240, 192)
    cameo = finalize_cameo(composite)
    with open(os.path.join(out_dir, "ASCTICON.png"), "wb") as handle:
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
    print("ASCT bounds (glTF):", json.dumps(bounds, sort_keys=True))
    print("ASCT GLB:", json.dumps(report, sort_keys=True))
    print("ASCT cameo:", json.dumps(inspect_cameo(cameo), sort_keys=True))
    for name in ("ASCT.glb", "ASCT.mask.png", "ASCTICON.png"):
        path = os.path.join(out_dir, name)
        print("ASCT wrote %s (%d bytes)" % (name, os.path.getsize(path)))


if __name__ == "__main__":
    main()

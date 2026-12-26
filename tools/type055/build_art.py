"""Build the Type 055 destroyer mod art with Blender 5.3 headless.

Run:
    blender.exe -b --factory-startup --python tools/type055/build_art.py -- --out data/Mods/Type055

Outputs (all original, procedurally generated; no external images or fonts):
    T055.glb      binary glTF 2.0 model, nodes body/turret/barrel/shadow,
                  embedded 512x512 base-colour atlas
    T055.mask.png 512x512 RGBA house-colour (red) / unlit (green) mask
    T055ICON.png  120x96 RGBA cameo (2x the 60x48 game canvas)

Blender axes used while modelling: bow -Y, port +X, up +Z, metres.
The glTF exporter with +Y up maps Blender (x, y, z) to glTF (x, z, -y).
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
# Design constants (keep in sync with t055-data.ini / t055-graphics.ini and
# tools/type055/validate.py; validate.py recomputes the INI coupling from them)
# ---------------------------------------------------------------------------
ATLAS_SIZE = 512
MODEL_SIZE_LEPTONS = 820
TURRET_OFFSET_LEPTONS = 164
HULL_LENGTH = 180.0
HULL_BEAM = 20.0
TURRET_Y = -36.0            # 164 leptons / (820 / 180) = 36.0 m forward of centre
TURRET_BASE_Z = 11.90
TRUNNION_Z = 13.35
BARREL_TIP_Y = -8.0
PRIMARY_FLH = (36, 0, 61)
SECONDARY_FLH = (98, 17, 54)

# ---------------------------------------------------------------------------
# Tiny 5x7 bitmap font (digits and the letters the art needs)
# ---------------------------------------------------------------------------
FONT = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
}


def find_png_chunk(data, kind):
    """Return the payload of the first PNG chunk of `kind`."""
    pos = 8
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        if ctype == kind:
            return payload
        pos += 12 + length
    raise ValueError("PNG chunk not found: %r" % (kind,))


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
    "hull": (4, 4, 252, 252),
    "deck": (260, 4, 508, 124),
    "flight": (260, 128, 508, 252),
    "super": (4, 260, 128, 508),
    "radar": (132, 260, 252, 324),
    "window": (132, 332, 252, 348),
    "hazard": (132, 356, 252, 380),
    "vent": (132, 388, 252, 412),
    "dark": (132, 420, 252, 444),
    "lightgrey": (132, 452, 252, 476),
    "number": (260, 260, 324, 292),
    "red": (332, 260, 396, 292),
    "boot": (404, 260, 468, 292),
    "band": (476, 260, 508, 292),
    "lamp": (260, 300, 276, 316),
    "lampred": (284, 300, 300, 316),
    "metal": (308, 300, 372, 332),
    "turret": (380, 300, 444, 332),
    "barrel": (452, 300, 508, 332),
    "vls8": (260, 384, 388, 512),
    "vls6": (260, 384, 388, 480),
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
    # Vertical weathering streaks, smoothed across a few columns.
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
    rng = np.random.RandomState(5502)
    atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    mask = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), dtype=np.uint8)
    mask[..., 3] = 255
    RED = (255, 0, 0)
    GREEN = (0, 255, 0)

    # -- Hull side quadrant (0..256, 0..256) --------------------------------
    _plate_texture(atlas, (0, 0, 256, 256), (107, 116, 128), 11, streaks=0.07, noise=3.2, seam_x=32, seam_y=64)
    # Scuppers and a few darker water streaks under the deck edge.
    for sx in range(10, 250, 21):
        atlas[6:26, sx:sx + 2, :3] = (72, 80, 92)
        atlas[26:70, sx:sx + 1, :3] = (atlas[26:70, sx:sx + 1, :3] * 0.9).astype(np.uint8)
    _fill(atlas, (0, 0, 256, 4), (74, 82, 94))
    _fill(atlas, (0, 252, 256, 256), (66, 74, 86))

    # -- Deck quadrant (256..512, 0..256) -----------------------------------
    _plate_texture(atlas, (256, 0, 512, 256), (61, 67, 73), 12, streaks=0.02, noise=5.0, seam_x=24, seam_y=24, seam_alpha=0.16)

    # Flight deck sub-tile (260..508, 128..252): 248 x 124 px.
    fx0, fy0, fx1, fy1 = TILES["flight"]
    fdeck = np.empty((fy1 - fy0, fx1 - fx0, 3), dtype=np.float32)
    fdeck[:] = (52, 58, 64)
    fdeck += rng.normal(0.0, 3.5, (fy1 - fy0, fx1 - fx0, 1))
    fdeck = np.clip(fdeck, 0, 255).astype(np.uint8)
    atlas[fy0:fy1, fx0:fx1, :3] = fdeck
    fw, fh = fx1 - fx0, fy1 - fy0
    cx, cy = fx0 + fw // 2, fy0 + int(fh * 0.62)
    # Yellow deck edge lines and centreline.
    yellow = (214, 176, 46)
    white = (232, 236, 240)
    atlas[fy0 + 4:fy0 + 7, fx0 + 6:fx1 - 6, :3] = yellow
    atlas[fy1 - 7:fy1 - 4, fx0 + 6:fx1 - 6, :3] = yellow
    atlas[fy0 + 8:fy1 - 8, fx0 + 5:fx0 + 8, :3] = yellow
    atlas[fy0 + 8:fy1 - 8, fx1 - 8:fx1 - 5, :3] = yellow
    # Dashed approach line on the ship centreline.
    for yy in range(fy0 + 10, cy - 34, 12):
        atlas[yy:yy + 6, cx - 1:cx + 2, :3] = yellow
    # Helipad circle (house-colour ring: mask red) and the white H.
    yy, xx = np.mgrid[0:ATLAS_SIZE, 0:ATLAS_SIZE]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (dist >= 24.0) & (dist <= 29.5) & (xx >= fx0 + 4) & (xx < fx1 - 4) & (yy >= fy0 + 4) & (yy < fy1 - 4)
    atlas[ring, :3] = (224, 228, 232)
    mask[ring, :3] = RED
    # Stern house-colour stripe (inside the flight deck sub-tile).
    stripe = (slice(fy1 - 16, fy1 - 10), slice(fx0 + 10, fx1 - 10))
    atlas[stripe][..., :3] = (220, 224, 228)
    mask[stripe][..., :3] = RED
    # "H" glyph, bold 5x7 scaled 3 -> 15x21 px.
    hx = cx - (5 * 3) // 2
    hy = cy - (7 * 3) // 2
    draw_text(atlas, "H", hx, hy, 3, white)

    # -- Superstructure quadrant (0..256, 256..512) -------------------------
    _plate_texture(atlas, (0, 256, 256, 512), (124, 135, 148), 13, streaks=0.04, noise=2.8, seam_x=32, seam_y=48, seam_alpha=0.20)
    _fill(atlas, (0, 256, 256, 260), (98, 108, 120))

    # AESA radar panel tile (132..252, 260..324): dark slate with sub-arrays.
    rx0, ry0, rx1, ry1 = TILES["radar"]
    atlas[ry0:ry1, rx0:rx1, :3] = (28, 38, 50)
    atlas[ry0:ry0 + 2, rx0:rx1, :3] = (86, 100, 116)
    atlas[ry1 - 2:ry1, rx0:rx1, :3] = (70, 84, 100)
    atlas[ry0:ry1, rx0:rx0 + 2, :3] = (86, 100, 116)
    atlas[ry0:ry1, rx1 - 2:rx1, :3] = (70, 84, 100)
    for gy in range(4):
        for gx in range(8):
            ax = rx0 + 5 + gx * 14
            ay = ry0 + 5 + gy * 14
            shade = 34 + int(rng.randint(0, 10))
            atlas[ay:ay + 11, ax:ax + 11, :3] = (shade, shade + 12, shade + 24)
            atlas[ay:ay + 1, ax:ax + 11, :3] = (58, 74, 92)
            atlas[ay:ay + 11, ax:ax + 1, :3] = (52, 68, 86)
            atlas[ay + 5:ay + 6, ax + 2:ax + 9, :3] = (20, 28, 38)

    # Bridge window band tile (132..252, 332..348): dark glass panes, mask green.
    wx0, wy0, wx1, wy1 = TILES["window"]
    atlas[wy0:wy1, wx0:wx1, :3] = (48, 56, 66)
    for px in range(wx0 + 2, wx1 - 2, 12):
        atlas[wy0 + 2:wy1 - 2, px:px + 9, :3] = (22, 36, 52)
        atlas[wy0 + 3:wy0 + 5, px:px + 9, :3] = (58, 86, 112)
        mask[wy0 + 2:wy1 - 2, px:px + 9, :3] = GREEN

    # Hazard stripes (132..252, 356..380) for hangar door frames / launcher doors.
    hx0, hy0, hx1, hy1 = TILES["hazard"]
    atlas[hy0:hy1, hx0:hx1, :3] = (26, 26, 28)
    for yy in range(hy0, hy1):
        for xx in range(hx0, hx1):
            if ((xx + yy) // 7) % 2 == 0:
                atlas[yy, xx, :3] = (208, 168, 36)

    # Vent / louvre top tile (132..252, 388..412).
    vx0, vy0, vx1, vy1 = TILES["vent"]
    atlas[vy0:vy1, vx0:vx1, :3] = (30, 34, 40)
    for yy in range(vy0 + 2, vy1 - 2, 4):
        atlas[yy:yy + 2, vx0 + 2:vx1 - 2, :3] = (58, 64, 72)
    for xx in range(vx0, vx1, 20):
        atlas[vy0:vy1, xx:xx + 1, :3] = (20, 22, 26)

    # Dark metal (doors, alcoves, grilles): 132..252, 420..444.
    dx0, dy0, dx1, dy1 = TILES["dark"]
    atlas[dy0:dy1, dx0:dx1, :3] = (38, 44, 52)
    atlas[dy0:dy0 + 2, dx0:dx1, :3] = (58, 66, 76)
    for yy in range(dy0 + 4, dy1, 6):
        atlas[yy:yy + 1, dx0 + 2:dx1 - 2, :3] = (28, 32, 38)

    # Light grey (boats, domes, small fittings): 132..252, 452..476.
    lx0, ly0, lx1, ly1 = TILES["lightgrey"]
    atlas[ly0:ly1, lx0:lx1, :3] = (160, 168, 178)
    atlas[ly0:ly1:8, lx0:lx1, :3] = (138, 146, 156)

    # -- Details quadrants (256..512, 256..512) -----------------------------
    # Hull number "101" on neutral hull grey; glyph pixels are house colour.
    nx0, ny0, nx1, ny1 = TILES["number"]
    _plate_texture(atlas, (nx0, ny0, nx1, ny1), (107, 116, 128), 21, streaks=0.02, noise=2.0, seam_x=0, seam_y=0)
    draw_text(atlas, "101", nx0 + 5, ny0 + 5, 3, (236, 239, 243), mask=mask, mask_color=RED, spacing=1)

    # Anti-fouling red hull bottom and boot stripe.
    _plate_texture(atlas, TILES["red"], (122, 43, 39), 22, streaks=0.05, noise=3.0, seam_x=0, seam_y=0)
    _plate_texture(atlas, TILES["boot"], (27, 34, 43), 23, streaks=0.03, noise=2.0, seam_x=0, seam_y=0)

    # House-colour recognition band (funnels/mast): neutral light grey, mask red.
    bx0, by0, bx1, by1 = TILES["band"]
    atlas[by0:by1, bx0:bx1, :3] = (222, 226, 230)
    for xx in range(bx0, bx1, 8):
        atlas[by0:by1, xx:xx + 3, :3] = (196, 202, 210)
    mask[by0:by1, bx0:bx1, :3] = RED

    # Unlit lamps: warm white and red, mask green.
    for name, color in (("lamp", (255, 240, 190)), ("lampred", (255, 96, 72))):
        x0, y0, x1, y1 = TILES[name]
        atlas[y0:y1, x0:x1, :3] = color
        mask[y0:y1, x0:x1, :3] = GREEN

    # Plain metals: deck fittings, turret cupola, barrel.
    for name, base, seed in (
        ("metal", (84, 94, 106), 24),
        ("turret", (112, 124, 138), 25),
        ("barrel", (64, 72, 82), 26),
    ):
        _plate_texture(atlas, TILES[name], base, seed, streaks=0.03, noise=2.4, seam_x=0, seam_y=0)

    # VLS cell grid tile (8x8 cells of 16 px; 8x6 uses the top six rows).
    vx0, vy0, vx1, vy1 = TILES["vls8"]
    atlas[vy0:vy1, vx0:vx1, :3] = (72, 82, 94)
    for cyi in range(8):
        for cxi in range(8):
            x = vx0 + cxi * 16
            y = vy0 + cyi * 16
            atlas[y:y + 16, x:x + 16, :3] = (78, 88, 100)
            atlas[y + 1:y + 15, x + 1:x + 15, :3] = (24, 28, 34)
            atlas[y + 2:y + 4, x + 2:x + 14, :3] = (46, 54, 64)
            atlas[y + 8:y + 9, x + 2:x + 14, :3] = (58, 66, 76)
            variance = int((cxi * 7 + cyi * 13) % 9)
            if variance > 5:
                atlas[y + 4:y + 7, x + 4:x + 12, :3] = (32, 38, 46)
            # Unlit hazard dot at the cell's upper-left corner.
            atlas[y + 2:y + 4, x + 2:x + 4, :3] = (228, 184, 44)
            mask[y + 2:y + 4, x + 2:x + 4, :3] = GREEN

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
        """Like add_face but UVs (if given) are tile-normalised (s, t) with t down."""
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


def chamfer_ring(y0, y1, hw, c):
    return [
        (hw - c, y0), (hw, y0 + c), (hw, y1 - c), (hw - c, y1),
        (-(hw - c), y1), (-hw, y1 - c), (-hw, y0 + c), (-(hw - c), y0),
    ]


def add_loft(part, levels, tile, top_tile=None, bottom=False, top_uv=None):
    """Loft convex rings. levels: [(z, ring2d), ...] from bottom to top."""
    for li in range(len(levels) - 1):
        z0, r0 = levels[li]
        z1, r1 = levels[li + 1]
        c0 = np.mean(np.array(r0), axis=0)
        c1 = np.mean(np.array(r1), axis=0)
        n = len(r0)
        for i in range(n):
            j = (i + 1) % n
            pts = [(r0[i][0], r0[i][1], z0), (r0[j][0], r0[j][1], z0),
                   (r1[j][0], r1[j][1], z1), (r1[i][0], r1[i][1], z1)]
            mid = np.mean(np.array(pts), axis=0)
            center = np.array([(c0[0] + c1[0]) * 0.5, (c0[1] + c1[1]) * 0.5, (z0 + z1) * 0.5])
            hint = (mid[0] - center[0], mid[1] - center[1], 0.05)
            part.add_face(pts, tile, hint=hint)
    zt, rt = levels[-1]
    ct = np.mean(np.array(rt), axis=0)
    for i in range(len(rt)):
        j = (i + 1) % len(rt)
        tri = [(rt[i][0], rt[i][1], zt), (rt[j][0], rt[j][1], zt), (ct[0], ct[1], zt)]
        if top_uv is not None:
            part.add_norm_face(tri, top_tile or tile, (0, 0, 1), uvs=top_uv)
        else:
            part.add_face(tri, top_tile or tile, hint=(0, 0, 1))
    if bottom:
        zb, rb = levels[0]
        cb = np.mean(np.array(rb), axis=0)
        for i in range(len(rb)):
            j = (i + 1) % len(rb)
            part.add_face([(rb[i][0], rb[i][1], zb), (rb[j][0], rb[j][1], zb), (cb[0], cb[1], zb)], tile, hint=(0, 0, -1))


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
            # UV: wrap around u, axis along v.
            uv = [
                ((x0 + s_a * (x1 - x0)) / ATLAS_SIZE, 1.0 - (y0 + 0.0 * (y1 - y0)) / ATLAS_SIZE),
                ((x0 + s_b * (x1 - x0)) / ATLAS_SIZE, 1.0 - (y0 + 0.0 * (y1 - y0)) / ATLAS_SIZE),
                ((x0 + s_b * (x1 - x0)) / ATLAS_SIZE, 1.0 - (y1) / ATLAS_SIZE),
                ((x0 + s_a * (x1 - x0)) / ATLAS_SIZE, 1.0 - (y1) / ATLAS_SIZE),
            ]
            # Orient outward (axis from p0 to p1; ring is CCW around d).
            if np.dot(np.cross(ra[j] - ra[i], rb[i] - ra[i]), ra[i] - p0) < 0:
                corners = list(reversed(corners))
                uv = list(reversed(uv))
            part.add_indexed_face(corners, uv, True)
    else:
        for i in range(sides):
            j = (i + 1) % sides
            pts = [ra[i], ra[j], rb[j], rb[i]]
            hint = (ra[i] + ra[j]) * 0.5 - p0 - d * 0.0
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
    # Vertices: top pole, latitude rows, bottom pole.
    grid = []
    for ri in range(rings + 1):
        lat = math.pi * ri / rings  # 0 = top (+Z), pi = bottom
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
            # Winding: check outward against the sphere center.
            pa, pb, pc = part.verts[idx[0]], part.verts[idx[1]], part.verts[idx[2]]
            nrm = np.cross(np.array(pb) - np.array(pa), np.array(pc) - np.array(pa))
            if np.dot(nrm, np.array(pa) - center) < 0:
                idx = list(reversed(idx))
                uvs = list(reversed(uvs))
            part.add_indexed_face(idx, uvs, True)


def add_wall(part, a, b, z_bot, z_top_a, z_top_b, thickness, tile):
    """Thin flat wall from plan point a to b, top height varying per end."""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    d = b - a
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]]) * (thickness * 0.5)
    a0, a1 = a - n, a + n
    b0, b1 = b - n, b + n
    p = lambda q, z: (q[0], q[1], z)
    part.add_face([p(a0, z_bot), p(b0, z_bot), p(b0, z_top_b), p(a0, z_top_a)], tile, hint=(-d[1], d[0], 0))
    part.add_face([p(a1, z_bot), p(b1, z_bot), p(b1, z_top_b), p(a1, z_top_a)], tile, hint=(d[1], -d[0], 0))
    part.add_face([p(a0, z_top_a), p(b0, z_top_b), p(b1, z_top_b), p(a1, z_top_a)], tile, hint=(0, 0, 1))
    part.add_face([p(a0, z_bot), p(b0, z_bot), p(b1, z_bot), p(a1, z_bot)], tile, hint=(0, 0, -1))
    part.add_face([p(a0, z_bot), p(a1, z_bot), p(a1, z_top_a), p(a0, z_top_a)], tile, hint=(-d[0], -d[1], 0))
    part.add_face([p(b0, z_bot), p(b1, z_bot), p(b1, z_top_b), p(b0, z_top_b)], tile, hint=(d[0], d[1], 0))


# ---------------------------------------------------------------------------
# Hull stations (Blender: bow -Y, stern +Y)
# ---------------------------------------------------------------------------
# (y, half_beam_at_waterline, keel_z, deck_z, deck_beam_ratio)
STATIONS = [
    (-90.0, 0.20, 2.45, 13.40, 0.92),
    (-87.0, 1.15, 2.00, 13.35, 0.92),
    (-84.5, 1.85, 1.78, 13.29, 0.92),
    (-82.0, 2.60, 1.55, 13.22, 0.92),
    (-78.5, 3.40, 1.35, 13.14, 0.92),
    (-75.0, 4.20, 1.15, 13.05, 0.92),
    (-70.5, 4.95, 0.95, 12.95, 0.92),
    (-66.0, 5.70, 0.80, 12.85, 0.92),
    (-61.5, 6.35, 0.67, 12.74, 0.92),
    (-57.0, 7.00, 0.55, 12.62, 0.92),
    (-52.5, 7.55, 0.45, 12.49, 0.92),
    (-48.0, 8.10, 0.35, 12.36, 0.92),
    (-44.0, 8.55, 0.25, 12.21, 0.92),
    (-40.0, 8.95, 0.18, 12.05, 0.92),
    (-36.0, 9.25, 0.12, 11.94, 0.92),
    (-32.0, 9.50, 0.08, 11.80, 0.92),
    (-26.0, 9.72, 0.04, 11.59, 0.92),
    (-22.0, 9.85, 0.02, 11.45, 0.92),
    (-17.0, 9.94, 0.01, 11.31, 0.92),
    (-12.0, 10.00, 0.00, 11.18, 0.92),
    (-5.0, 10.00, 0.00, 11.07, 0.92),
    (0.0, 10.00, 0.00, 11.00, 0.92),
    (10.0, 10.00, 0.00, 11.00, 0.92),
    (20.0, 10.00, 0.00, 11.00, 0.92),
    (30.0, 10.00, 0.00, 11.00, 0.92),
    (40.0, 10.00, 0.00, 11.00, 0.92),
    (48.0, 9.96, 0.00, 11.00, 0.94),
    (55.0, 9.90, 0.00, 11.00, 0.95),
    (61.0, 9.82, 0.02, 10.99, 0.96),
    (66.0, 9.70, 0.05, 10.98, 0.97),
    (71.0, 9.48, 0.18, 10.92, 0.97),
    (76.0, 9.20, 0.35, 10.85, 0.97),
    (80.0, 8.98, 0.58, 10.76, 0.97),
    (84.0, 8.75, 0.85, 10.65, 0.97),
    (87.0, 8.55, 1.08, 10.54, 0.97),
    (89.0, 8.40, 1.25, 10.45, 0.97),
    (89.98, 8.30, 1.35, 10.40, 0.97),
]

WATERLINE_Z = 5.5
BOOT_TOP_Z = 6.1


def station_at(y):
    """Interpolate the station record at plan position y."""
    if y <= STATIONS[0][0]:
        return STATIONS[0]
    if y >= STATIONS[-1][0]:
        return STATIONS[-1]
    for i in range(len(STATIONS) - 1):
        a, b = STATIONS[i], STATIONS[i + 1]
        if a[0] <= y <= b[0]:
            f = (y - a[0]) / (b[0] - a[0])
            return tuple(a[k] + (b[k] - a[k]) * f for k in range(5))
    return STATIONS[-1]


def deck_z(y):
    return station_at(y)[3]


def side_points(y):
    """Half-section points (x, z) from keel centre to deck edge at station y."""
    _, hb, keel, deck, ratio = station_at(y)
    mid_z = 0.5 * (BOOT_TOP_Z + deck)
    return [
        (0.0, keel),
        (0.55 * hb, keel + 0.40 * (WATERLINE_Z - keel)),
        (hb, WATERLINE_Z),
        (0.96 * hb, BOOT_TOP_Z),
        (0.93 * hb, mid_z),
        (ratio * hb, deck),
    ]


def side_x(y, z):
    pts = side_points(y)
    if z <= pts[0][1]:
        return pts[0][0]
    for i in range(len(pts) - 1):
        x0, z0 = pts[i]
        x1, z1 = pts[i + 1]
        if z0 <= z <= z1:
            f = (z - z0) / (z1 - z0) if z1 > z0 else 0.0
            return x0 + (x1 - x0) * f
    return pts[-1][0]


# ---------------------------------------------------------------------------
# Model parts
# ---------------------------------------------------------------------------
def build_hull_and_deck(body):
    for i in range(len(STATIONS) - 1):
        y0 = STATIONS[i][0]
        y1 = STATIONS[i + 1][0]
        p0 = side_points(y0)
        p1 = side_points(y1)
        for side in (1.0, -1.0):
            # Bands: red bottom (0-1, 1-2), boot (2-3), hull side (3-4, 4-5).
            for a, b, tile in ((0, 1, "red"), (1, 2, "red"), (2, 3, "boot"), (3, 4, "hull"), (4, 5, "hull")):
                xa0, za0 = p0[a]
                xb0, zb0 = p0[b]
                xa1, za1 = p1[a]
                xb1, zb1 = p1[b]
                pts = [
                    (side * xa0, y0, za0), (side * xa1, y1, za1),
                    (side * xb1, y1, zb1), (side * xb0, y0, zb0),
                ]
                if tile == "hull":
                    hint = (side * 1.0, 0.0, 0.25)
                    body.add_face(pts, TILES[tile], hint=hint, uv_range=(-90.0, 90.0, BOOT_TOP_Z, 13.5))
                elif tile == "boot":
                    hint = (side * 1.0, 0.0, 0.0)
                    body.add_face(pts, TILES[tile], hint=hint, uv_range=(-90.0, 90.0, WATERLINE_Z, BOOT_TOP_Z))
                else:
                    hint = (side * 0.5, 0.0, -0.8) if a < 2 else (side * 1.0, 0.0, 0.0)
                    body.add_face(pts, TILES[tile], hint=hint, uv_range=(-90.0, 90.0, 0.0, WATERLINE_Z))
        # Keel bottom slab.
        body.add_face(
            [(0.0, y0, p0[0][1]), (0.0, y1, p1[0][1]), (0.02, y1, p1[0][1]), (0.02, y0, p0[0][1])],
            TILES["red"], hint=(1, 0, -1),
        )
        body.add_face(
            [(0.0, y0, p0[0][1]), (-0.02, y0, p0[0][1]), (-0.02, y1, p1[0][1]), (0.0, y1, p1[0][1])],
            TILES["red"], hint=(-1, 0, -1),
        )
        # Main deck quad between the two deck edges.
        dx0 = p0[5][0] * 2.0
        dx1 = p1[5][0] * 2.0
        body.add_face(
            [(-p0[5][0], y0, p0[5][1]), (p0[5][0], y0, p0[5][1]),
             (p1[5][0], y1, p1[5][1]), (-p1[5][0], y1, p1[5][1])],
            TILES["deck"], hint=(0, 0, 1), uv_range=(-HULL_BEAM * 0.5, HULL_BEAM * 0.5, -90.0, 90.0),
        )
        # Deck edge thickness strip (subtle silhouette break).
        for side in (1.0, -1.0):
            x0 = side * p0[5][0]
            x1 = side * p1[5][0]
            z0 = p0[5][1]
            z1 = p1[5][1]
            body.add_face(
                [(x0, y0, z0), (x1, y1, z1), (x1, y1, z1 + 0.28), (x0, y0, z0 + 0.28)],
                TILES["hull"], hint=(side * 1.0, 0.0, 0.2),
                uv_range=(-90.0, 90.0, 9.0, 14.5),
            )
            body.add_face(
                [(x0, y0, z0 + 0.28), (x1, y1, z1 + 0.28), (x1 - side * 0.18, y1, z1 + 0.28), (x0 - side * 0.18, y0, z0 + 0.28)],
                TILES["dark"], hint=(0, 0, 1),
            )

    # Bow stem plate.
    y = STATIONS[0][0]
    p = side_points(y)
    ring = [(side * x, y, z) for side, pts in ((1.0, p), (-1.0, p)) for x, z in pts]
    center = np.mean(np.array(ring), axis=0)
    for i in range(len(ring)):
        a = ring[i]
        b = ring[(i + 1) % len(ring)]
        body.add_face([center, a, b], TILES["hull"], hint=(0, -1, 0), uv_range=(-0.5, 0.5, 2.0, 13.5))

    # Stern transom: hull outline + towed-array door at Y = 90.0.
    y_plane = 89.98
    p = side_points(y_plane)
    ring = [(side * x, y_plane, z) for side, pts in ((1.0, p), (-1.0, p)) for x, z in pts]
    center = np.mean(np.array(ring), axis=0)
    for i in range(len(ring)):
        a = ring[i]
        b = ring[(i + 1) % len(ring)]
        body.add_face([center, a, b], TILES["hull"], hint=(0, 1, 0), uv_range=(-8.5, 8.5, 1.0, 11.0))
    body.add_norm_face(
        [(-1.6, 90.0, 4.1), (-1.6, 90.0, 6.4), (1.6, 90.0, 6.4), (1.6, 90.0, 4.1)],
        TILES["dark"], (0, 1, 0), uvs=[(0, 0), (0, 1), (1, 1), (1, 0)],
    )
    body.add_norm_face(
        [(-1.3, 90.0, 6.9), (-1.3, 90.0, 7.35), (1.3, 90.0, 7.35), (1.3, 90.0, 6.9)],
        TILES["hazard"], (0, 1, 0), uvs=[(0, 0), (0, 1), (1, 1), (1, 0)],
    )

    # Hull number 101 decals on both bow flanks (Y -62..-52, Z 8.7..10.2).
    for side in (1.0, -1.0):
        ya, yb = -62.0, -52.0
        za, zb = 8.65, 10.25
        corners = []
        for yy, zz, s, t in ((yb, zb, 0, 0), (ya, zb, 1, 0), (ya, za, 1, 1), (yb, za, 0, 1)):
            xx = side * (side_x(yy, zz) + 0.07)
            corners.append(((xx, yy, zz), (s, t)))
        # Starboard (+X): left is bow (ya); port (-X): left is stern (yb).
        if side > 0:
            order = [(ya, zb, 0, 0), (yb, zb, 1, 0), (yb, za, 1, 1), (ya, za, 0, 1)]
        else:
            order = [(yb, zb, 0, 0), (ya, zb, 1, 0), (ya, za, 1, 1), (yb, za, 0, 1)]
        pts = [(side * (side_x(yy, zz) + 0.07), yy, zz) for yy, zz, _, _ in order]
        body.add_norm_face(pts, TILES["number"], (side, 0, 0), uvs=[(s, t) for _, _, s, t in order])

    # Anchor recesses near the bow and deck windlasses.
    for side in (1.0, -1.0):
        ya, yb = -84.5, -82.0
        za, zb = 9.3, 10.6
        pts = [(side * (side_x(yy, zz) + 0.05), yy, zz)
               for yy, zz in ((ya + (yb - ya), zb), (ya, zb), (ya, za), (ya + (yb - ya), za))]
        body.add_norm_face(pts, TILES["dark"], (side, 0, 0), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    for side in (1.0, -1.0):
        add_box(body, side * 1.2 - 0.55, side * 1.2 + 0.55, -78.4, -77.2, deck_z(-77.8) + 0.25,
                deck_z(-77.8) + 1.05, TILES["metal"], top_tile=TILES["dark"])
        # Chain run forward to the hawse pipe.
        body.add_face(
            [(side * 1.2 - 0.18, -80.4, deck_z(-80.4) + 0.33), (side * 1.2 + 0.18, -80.4, deck_z(-80.4) + 0.33),
             (side * 1.2 + 0.18, -77.4, deck_z(-77.4) + 0.33), (side * 1.2 - 0.18, -77.4, deck_z(-77.4) + 0.33)],
            TILES["dark"], hint=(0, 0, 1),
        )

    # Forecastle breakwater coaming before the gun turret.
    for side in (1.0, -1.0):
        a = (0.0, -48.8)
        b = (side * 4.0, -45.6)
        add_wall(body, a, b, deck_z(-47.0) + 0.25, deck_z(-48.8) + 0.85, deck_z(-45.6) + 0.80, 0.22, TILES["metal"])


def build_vls(body):
    # Forward 64-cell block (8x8, 1.15 m pitch): centre Y = -21.5.
    x_half = 4.60
    y0, y1 = -26.1, -16.9
    z0 = deck_z(-21.5) - 0.25
    zt = deck_z(-21.5) + 0.42
    add_box(body, -x_half, x_half, y0, y1, z0, zt, TILES["metal"], top_tile=TILES["metal"])
    # Inner hatch grid, slightly proud of the coaming.
    body.add_norm_face(
        [(-4.25, -25.75, zt + 0.035), (4.25, -25.75, zt + 0.035), (4.25, -17.25, zt + 0.035), (-4.25, -17.25, zt + 0.035)],
        TILES["vls8"], (0, 0, 1), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)],
    )
    # Coaming rim lip around the grid.
    for (ax, ay, bx, by) in ((-4.25, -25.75, 4.25, -25.55), (-4.25, -17.45, 4.25, -17.25),
                             (-4.25, -25.75, -4.05, -17.25), (4.05, -25.75, 4.25, -17.25)):
        body.add_norm_face([(ax, ay, zt + 0.06), (bx, ay, zt + 0.06), (bx, by, zt + 0.06), (ax, by, zt + 0.06)],
                           TILES["metal"], (0, 0, 1))

    # Amidships 48-cell block (8x6) between the deckhouse and the hangar.
    y0, y1 = 44.6, 51.4
    z0 = deck_z(48.0) - 0.25
    zt = deck_z(48.0) + 0.42
    add_box(body, -x_half, x_half, y0, y1, z0, zt, TILES["metal"], top_tile=TILES["metal"])
    body.add_norm_face(
        [(-4.25, 44.95, zt + 0.035), (4.25, 44.95, zt + 0.035), (4.25, 51.05, zt + 0.035), (-4.25, 51.05, zt + 0.035)],
        TILES["vls6"], (0, 0, 1), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)],
    )


SUPER_LEVELS = [
    (10.92, -10.2, 42.2, 7.80, 1.7),
    (14.5, -8.6, 41.0, 7.35, 1.9),
    (18.0, -6.6, 39.6, 6.75, 2.1),
    (21.9, -4.6, 37.6, 5.95, 2.3),
]


def super_front_y(z):
    """Front face line y(z) of the deckhouse."""
    for i in range(len(SUPER_LEVELS) - 1):
        z0, y0 = SUPER_LEVELS[i][0], SUPER_LEVELS[i][1]
        z1, y1 = SUPER_LEVELS[i + 1][0], SUPER_LEVELS[i + 1][1]
        if z0 <= z <= z1:
            return y0 + (y1 - y0) * (z - z0) / (z1 - z0)
    return SUPER_LEVELS[-1][1] if z > SUPER_LEVELS[-1][0] else SUPER_LEVELS[0][1]


def super_half_width(z):
    for i in range(len(SUPER_LEVELS) - 1):
        z0, _, _, h0, _ = SUPER_LEVELS[i]
        z1, _, _, h1, _ = SUPER_LEVELS[i + 1]
        if z0 <= z <= z1:
            return h0 + (h1 - h0) * (z - z0) / (z1 - z0)
    return SUPER_LEVELS[-1][3] if z > SUPER_LEVELS[-1][0] else SUPER_LEVELS[0][3]


def build_deckhouse(body):
    levels = [(z, chamfer_ring(y0, y1, hw, c)) for z, y0, y1, hw, c in SUPER_LEVELS]
    add_loft(body, levels, TILES["super"], top_tile=TILES["super"])

    # Four large AESA panels: two on the forward slope, one on each side.
    for xa, xb in ((-3.85, -0.45), (0.45, 3.85)):
        za, zb = 13.2, 17.7
        pts = [(xa, super_front_y(za) - 0.07, za), (xb, super_front_y(za) - 0.07, za),
               (xb, super_front_y(zb) - 0.07, zb), (xa, super_front_y(zb) - 0.07, zb)]
        body.add_norm_face(pts, TILES["radar"], (0, -1, 0.4), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    for side in (1.0, -1.0):
        ya, yb = 0.6, 5.4
        za, zb = 14.3, 18.5
        pts = [(side * (super_half_width(za) + 0.07), ya, za),
               (side * (super_half_width(za) + 0.07), yb, za),
               (side * (super_half_width(zb) + 0.07), yb, zb),
               (side * (super_half_width(zb) + 0.07), ya, zb)]
        if side > 0:
            uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
        else:
            uvs = [(1, 1), (0, 1), (0, 0), (1, 0)]
        body.add_norm_face(pts, TILES["radar"], (side, 0, 0.15), uvs=uvs)

    # Bridge window band (Z 19.2..20.35): front + both sides.
    za, zb = 19.2, 20.35
    xf = 3.15
    pts = [(-xf, super_front_y(za) - 0.08, za), (xf, super_front_y(za) - 0.08, za),
           (xf, super_front_y(zb) - 0.08, zb), (-xf, super_front_y(zb) - 0.08, zb)]
    body.add_norm_face(pts, TILES["window"], (0, -1, 0.4), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    for side in (1.0, -1.0):
        ya, yb = -3.6, 1.4
        pts = [(side * (super_half_width(za) + 0.08), ya, za),
               (side * (super_half_width(za) + 0.08), yb, za),
               (side * (super_half_width(zb) + 0.08), yb, zb),
               (side * (super_half_width(zb) + 0.08), ya, zb)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)] if side > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
        body.add_norm_face(pts, TILES["window"], (side, 0, 0.1), uvs=uvs)

    # Side doors, alcoves, RHIB boats and torpedo-launcher doors.
    for side in (1.0, -1.0):
        # Two dark side doors.
        for yd, wd in ((9.0, 1.5), (31.0, 1.6)):
            za, zb = 11.35, 13.75
            pts = [(side * (super_half_width(za) + 0.06), yd, za),
                   (side * (super_half_width(za) + 0.06), yd + wd, za),
                   (side * (super_half_width(zb) + 0.06), yd + wd, zb),
                   (side * (super_half_width(zb) + 0.06), yd, zb)]
            uvs = [(0, 1), (1, 1), (1, 0), (0, 0)] if side > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
            body.add_norm_face(pts, TILES["dark"], (side, 0, 0), uvs=uvs)
        # RHIB alcove recess at Y 22.5..28.0.
        za, zb, ya, yb = 12.7, 14.7, 22.4, 28.2
        pts = [(side * (super_half_width(za) + 0.05), ya, za),
               (side * (super_half_width(za) + 0.05), yb, za),
               (side * (super_half_width(zb) + 0.05), yb, zb),
               (side * (super_half_width(zb) + 0.05), ya, zb)]
        body.add_norm_face(pts, TILES["dark"], (side, 0, 0), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
        # RHIB boat: smooth hull prism along Y outside the alcove.
        bx = side * (super_half_width(14.1) + 0.42)
        add_cylinder(body, (bx, 23.0, 14.05), (bx, 27.6, 14.05), 0.42, 0.42, 8, TILES["lightgrey"], smooth=True, caps=True)
        # Davit posts.
        for yy in (23.6, 27.0):
            add_box(body, bx - 0.08, bx + 0.08, yy - 0.08, yy + 0.08, 14.2, 15.5, TILES["metal"])
        # Torpedo launcher doors near Y 36..39.5.
        za, zb, ya, yb = 11.55, 13.25, 35.6, 39.4
        pts = [(side * (super_half_width(za) + 0.06), ya, za),
               (side * (super_half_width(za) + 0.06), yb, za),
               (side * (super_half_width(zb) + 0.06), yb, zb),
               (side * (super_half_width(zb) + 0.06), ya, zb)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)] if side > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
        body.add_norm_face(pts, TILES["dark"], (side, 0, 0), uvs=uvs)
        body.add_norm_face(
            [(side * (super_half_width(13.25) + 0.07), ya, 13.25), (side * (super_half_width(13.25) + 0.07), yb, 13.25),
             (side * (super_half_width(13.25) + 0.07), yb, 13.6), (side * (super_half_width(13.25) + 0.07), ya, 13.6)],
            TILES["hazard"], (side, 0, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
        # Life-raft canisters high on the deckhouse side.
        for yy in (15.0, 17.2, 19.4):
            cx = side * (super_half_width(14.6) + 0.3)
            add_cylinder(body, (cx, yy, 14.6), (cx, yy + 1.5, 14.6), 0.26, 0.26, 6, TILES["lightgrey"], smooth=True, caps=True)

    # Aft face door of the deckhouse (mostly hidden by the VLS block).
    za, zb = 11.3, 14.2
    body.add_norm_face(
        [(-2.2, 41.6, za), (2.2, 41.6, za), (2.2, 41.2, zb), (-2.2, 41.2, zb)],
        TILES["dark"], (0, 1, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])


MAST_LEVELS = [
    (21.2, 8.5, 20.5, 3.30, 0.90),
    (25.5, 9.2, 19.8, 2.95, 0.90),
    (30.0, 10.0, 19.0, 2.45, 0.80),
    (33.2, 11.4, 17.6, 1.55, 0.50),
    (35.8, 12.8, 16.2, 0.55, 0.20),
]


def mast_interp(z, index):
    for i in range(len(MAST_LEVELS) - 1):
        z0 = MAST_LEVELS[i][0]
        z1 = MAST_LEVELS[i + 1][0]
        if z0 <= z <= z1:
            f = (z - z0) / (z1 - z0)
            return MAST_LEVELS[i][index] + (MAST_LEVELS[i + 1][index] - MAST_LEVELS[i][index]) * f
    if z < MAST_LEVELS[0][0]:
        return MAST_LEVELS[0][index]
    return MAST_LEVELS[-1][index]


def build_mast(body):
    levels = [(z, chamfer_ring(y0, y1, hw, c)) for z, y0, y1, hw, c in MAST_LEVELS]
    add_loft(body, levels, TILES["super"], top_tile=TILES["metal"])

    # Four radar faces on the mast trunk (two forward, one per side).
    za, zb = 23.2, 29.0
    half = 1.95
    for xa, xb in ((-half, -0.22), (0.22, half)):
        pts = [(xa, mast_interp(za, 1) - 0.07, za), (xb, mast_interp(za, 1) - 0.07, za),
               (xb, mast_interp(zb, 1) - 0.07, zb), (xa, mast_interp(zb, 1) - 0.07, zb)]
        body.add_norm_face(pts, TILES["radar"], (0, -1, 0.2), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    for side in (1.0, -1.0):
        ya, yb = 11.2, 18.0
        pts = [(side * (mast_interp(za, 3) + 0.07), ya, za),
               (side * (mast_interp(za, 3) + 0.07), yb, za),
               (side * (mast_interp(zb, 3) + 0.07), yb, zb),
               (side * (mast_interp(zb, 3) + 0.07), ya, zb)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)] if side > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
        body.add_norm_face(pts, TILES["radar"], (side, 0, 0.1), uvs=uvs)

    # House-colour recognition band around the mast at Z 21.8..22.6.
    band_z0, band_z1 = 21.9, 22.7
    for (xa, ya, xb, yb, hint) in (
        (-2.0, 8.42, 2.0, 8.42, (0, -1, 0)), (-2.0, 20.58, 2.0, 20.58, (0, 1, 0)),
        (3.36, 9.6, 3.36, 19.4, (1, 0, 0)), (-3.36, 9.6, -3.36, 19.4, (-1, 0, 0)),
    ):
        body.add_norm_face([(xa, ya, band_z0), (xb, yb, band_z0), (xb, yb, band_z1), (xa, ya, band_z1)],
                           TILES["band"], hint, uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])

    # Satcom dome (r = 1.1 m) on the mast taper.
    add_sphere(body, (0.0, 14.8, 31.2), 1.1, 12, 8, TILES["lightgrey"])

    # Yardarm, navigation radar bar and whip antennas.
    add_box(body, -4.2, 4.2, 14.25, 14.85, 34.45, 34.80, TILES["metal"])
    add_box(body, -1.7, 1.7, 14.15, 14.95, 35.80, 36.15, TILES["lightgrey"], top_tile=TILES["dark"])
    for side in (1.0, -1.0):
        add_cylinder(body, (side * 3.75, 14.55, 34.80), (side * 3.75, 14.55, 38.25), 0.075, 0.025, 5,
                     TILES["dark"], smooth=False, caps=True)
        # Yardarm navigation lamps (unlit mask).
        add_box(body, side * 4.20 - 0.08, side * 4.20 + 0.08, 14.42, 14.68, 34.80, 35.10,
                TILES["lamp"] if side > 0 else TILES["lampred"])
    # Small mast platform and radome behind the mast on the deckhouse roof.
    add_box(body, -1.4, 1.4, 22.4, 25.2, 21.85, 22.35, TILES["super"])
    add_sphere(body, (0.0, 23.8, 22.95), 0.85, 10, 6, TILES["lightgrey"])


def build_funnels(body):
    for cx, cy in ((-4.1, 27.0), (4.1, 34.3)):
        levels = []
        for z, hx, hy in ((21.75, 1.55, 1.75), (24.35, 1.30, 1.45)):
            ring = [(cx + hx - 0.4, cy - hy), (cx + hx, cy - hy + 0.4),
                    (cx + hx, cy + hy - 0.4), (cx + hx - 0.4, cy + hy),
                    (cx - hx + 0.4, cy + hy), (cx - hx, cy + hy - 0.4),
                    (cx - hx, cy - hy + 0.4), (cx - hx + 0.4, cy - hy)]
            levels.append((z, ring))
        add_loft(body, levels, TILES["super"], top_tile=TILES["vent"])
        # House-colour band near the stack top, slightly proud of the faces.
        z0, z1 = 23.55, 24.15
        hx, hy = 1.37, 1.53
        for (ax, ay, bx, by, hint) in (
            (cx - hx, cy - hy, cx + hx, cy - hy, (0, -1, 0)),
            (cx - hx, cy + hy, cx + hx, cy + hy, (0, 1, 0)),
            (cx - hx, cy - hy, cx - hx, cy + hy, (-1, 0, 0)),
            (cx + hx, cy - hy, cx + hx, cy + hy, (1, 0, 0)),
        ):
            body.add_norm_face([(ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)],
                               TILES["band"], hint, uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
        # Exhaust pipes recessed into the louvre top.
        add_box(body, cx - 0.7, cx + 0.7, cy - 0.4, cy + 0.4, 24.35, 24.55, TILES["dark"])


def build_ciws(body, cx, cy, base_z, aim=(0.0, -1.0, 0.10)):
    """H/PJ-11 style 11-barrel CIWS mount, static geometry in the body node."""
    add_cylinder(body, (cx, cy, base_z - 0.15), (cx, cy, base_z + 0.85), 0.62, 0.52, 10,
                 TILES["metal"], smooth=True, caps=True)
    # Angular shielded mount.
    add_box(body, cx - 0.62, cx + 0.62, cy - 0.72, cy + 0.70, base_z + 0.80, base_z + 1.46,
            TILES["turret"], top_tile=TILES["metal"])
    # Faceted cheeks.
    for side in (1.0, -1.0):
        body.add_face(
            [(cx + side * 0.62, cy - 0.72, base_z + 0.85), (cx + side * 0.80, cy - 0.20, base_z + 1.05),
             (cx + side * 0.80, cy + 0.35, base_z + 1.05), (cx + side * 0.62, cy + 0.70, base_z + 0.85),
             (cx + side * 0.62, cy + 0.70, base_z + 1.46), (cx + side * 0.80, cy + 0.35, base_z + 1.44),
             (cx + side * 0.80, cy - 0.20, base_z + 1.44), (cx + side * 0.62, cy - 0.72, base_z + 1.46)],
            TILES["turret"], hint=(side, 0, 0.05),
        )
    aim_v = np.array(aim, dtype=float)
    aim_v /= np.linalg.norm(aim_v)
    cluster = np.array([cx, cy - 0.65, base_z + 1.16])
    # 11-barrel Gatling cluster on a ring, plus the central shaft.
    add_cylinder(body, cluster - aim_v * 0.25, cluster + aim_v * 1.55, 0.11, 0.11, 6, TILES["barrel"], smooth=True, caps=True)
    helper = np.array([0.0, 0.0, 1.0])
    u = np.cross(aim_v, helper)
    u /= np.linalg.norm(u)
    v = np.cross(aim_v, u)
    for k in range(11):
        ang = 2.0 * math.pi * k / 11.0
        off = 0.18 * (math.cos(ang) * u + math.sin(ang) * v)
        add_cylinder(body, cluster + off - aim_v * 0.15, cluster + off + aim_v * 2.05,
                     0.046, 0.046, 5, TILES["barrel"], smooth=True, caps=False)
    # EO tracking ball and radar dome on the mount sides/top.
    add_sphere(body, (cx - 0.70, cy - 0.10, base_z + 1.42), 0.24, 8, 5, TILES["dark"])
    add_sphere(body, (cx + 0.70, cy + 0.05, base_z + 1.62), 0.30, 8, 5, TILES["lightgrey"])
    add_box(body, cx - 0.28, cx + 0.28, cy + 0.18, cy + 0.55, base_z + 1.46, base_z + 1.86,
            TILES["lightgrey"], top_tile=TILES["radar"])


HANGAR_LEVELS = [
    (10.90, 51.8, 66.2, 6.30, 1.6),
    (14.8, 52.4, 66.0, 6.00, 1.7),
    (17.4, 53.4, 65.4, 5.50, 1.8),
]


def hangar_back_y(z):
    for i in range(len(HANGAR_LEVELS) - 1):
        z0, _, y0 = HANGAR_LEVELS[i][0], HANGAR_LEVELS[i][1], HANGAR_LEVELS[i][2]
        z1, _, y1 = HANGAR_LEVELS[i + 1][0], HANGAR_LEVELS[i + 1][1], HANGAR_LEVELS[i + 1][2]
        if z0 <= z <= z1:
            return y0 + (y1 - y0) * (z - z0) / (z1 - z0)
    return HANGAR_LEVELS[-1][2] if z > HANGAR_LEVELS[-1][0] else HANGAR_LEVELS[0][2]


def build_hangar(body):
    levels = [(z, chamfer_ring(y0, y1, hw, c)) for z, y0, y1, hw, c in HANGAR_LEVELS]
    add_loft(body, levels, TILES["super"], top_tile=TILES["deck"])

    # Aft hangar door with hazard-striped frame and unlit strip lights.
    za, zb = 11.25, 14.65
    xd = 3.15
    ya, yb = hangar_back_y(za) + 0.07, hangar_back_y(zb) + 0.07
    body.add_norm_face([(-xd, ya, za), (xd, ya, za), (xd, yb, zb), (-xd, yb, zb)],
                       TILES["dark"], (0, 1, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    # Hazard frame: top lintel and two jambs.
    yt = yb + 0.03
    yt0 = hangar_back_y(zb + 0.45) + 0.08
    body.add_norm_face([(-xd - 0.35, yt + 0.02, zb), (xd + 0.35, yt + 0.02, zb),
                        (xd + 0.35, yt0, zb + 0.45), (-xd - 0.35, yt0, zb + 0.45)],
                       TILES["hazard"], (0, 1, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    for side in (1.0, -1.0):
        xj = side * (xd + 0.35)
        body.add_norm_face([(xj, ya + 0.02, za), (xj, yb + 0.02, zb), (xj, hangar_back_y(zb + 0.45) + 0.09, zb + 0.45),
                            (xj, hangar_back_y(za) + 0.09, za)],
                           TILES["hazard"], (0, 1, 0), uvs=[(0, 1), (0, 0), (1, 0), (1, 1)])
        # Vertical unlit strip lights beside the door.
        xs = side * (xd + 0.22)
        body.add_norm_face([(xs - 0.07, ya + 0.06, za + 0.3), (xs + 0.07, ya + 0.06, za + 0.3),
                            (xs + 0.07, yb + 0.06, zb - 0.3), (xs - 0.07, yb + 0.06, zb - 0.3)],
                           TILES["lamp"], (0, 1, 0), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])

    # Deck control booth on the hangar roof (port side).
    add_box(body, -5.3, -3.3, 56.2, 60.6, 17.4, 19.35, TILES["super"], top_tile=TILES["metal"])
    body.add_norm_face([(-5.15, 56.12, 18.25), (-3.45, 56.12, 18.25), (-3.45, 56.12, 19.0), (-5.15, 56.12, 19.0)],
                       TILES["window"], (0, -1, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    for side in (1.0, -1.0):
        xw = -4.3 + side * 1.02
        body.add_norm_face([(xw, 56.6, 18.25), (xw, 60.2, 18.25), (xw, 60.2, 19.0), (xw, 56.6, 19.0)]
                           if side > 0 else
                           [(xw, 60.2, 18.25), (xw, 56.6, 18.25), (xw, 56.6, 19.0), (xw, 60.2, 19.0)],
                           TILES["window"], (side, 0, 0), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])

    # Flight deck overlay (Y 66.3..89.3), marked with helipad circle, H and stripe.
    xf, xa = 8.85, 7.95
    zf = deck_z(66.3) + 0.07
    za_ = deck_z(89.25) + 0.07
    body.add_norm_face(
        [(-xf, 66.3, zf), (xf, 66.3, zf), (xa, 89.25, za_), (-xa, 89.25, za_)],
        TILES["flight"], (0, 0, 1), uvs=[(0, 0), (1, 0), (1, 1), (0, 1)],
    )
    # Safety-net edge strips along the flight deck.
    for side in (1.0, -1.0):
        body.add_face(
            [(side * xf, 66.3, zf), (side * (xf + 0.30), 66.3, zf - 0.02),
             (side * (xa + 0.30), 89.25, za_ - 0.02), (side * xa, 89.25, za_)],
            TILES["dark"], hint=(0, 0, 1),
        )
        body.add_face(
            [(side * (xf + 0.30), 66.3, zf - 0.02), (side * (xf + 0.30), 66.3, zf - 0.22),
             (side * (xa + 0.30), 89.25, za_ - 0.22), (side * (xa + 0.30), 89.25, za_ - 0.02)],
            TILES["dark"], hint=(side, 0, 0),
        )
    # Deck hatches between superstructure and hangar.
    for (hx, hy, hw, hh) in ((3.2, 43.1, 0.9, 0.9), (-3.2, 43.1, 0.9, 0.9), (0.0, 67.0, 1.2, 0.5)):
        zz = deck_z(hy) + 0.05
        body.add_face([(hx - hw, hy - hh, zz), (hx + hw, hy - hh, zz), (hx + hw, hy + hh, zz), (hx - hw, hy + hh, zz)],
                      TILES["dark"], hint=(0, 0, 1))


def build_fittings(body):
    """Small deck and roof fittings: bollards, capstans, HHQ-10 mounts, aerials."""
    # Mooring bollards along the forecastle and the stern deck edges.
    for yy in (-81.0, -72.0, -63.0, -54.0, -46.0):
        for side in (1.0, -1.0):
            bx = side * (side_x(yy, deck_z(yy)) - 0.75)
            z0 = deck_z(yy)
            for dy in (-0.28, 0.28):
                add_cylinder(body, (bx, yy + dy, z0), (bx, yy + dy, z0 + 0.42), 0.12, 0.11, 6,
                             TILES["dark"], smooth=True, caps=True)
    for yy in (67.5, 76.0, 85.0):
        for side in (1.0, -1.0):
            bx = side * (side_x(yy, deck_z(yy)) - 0.7)
            z0 = deck_z(yy)
            for dy in (-0.25, 0.25):
                add_cylinder(body, (bx, yy + dy, z0), (bx, yy + dy, z0 + 0.36), 0.11, 0.1, 6,
                             TILES["dark"], smooth=True, caps=True)
    # Anchor capstans on the forecastle.
    for side in (1.0, -1.0):
        yy = -78.6
        add_cylinder(body, (side * 2.9, yy, deck_z(yy) + 0.25), (side * 2.9, yy, deck_z(yy) + 0.95),
                     0.36, 0.30, 8, TILES["metal"], smooth=True, caps=True)
    # Two HHQ-10 short-range SAM launcher boxes (static): roof starboard
    # forward, and hangar roof port aft.
    for (cx, cy, z0, yaw) in ((-3.65, 3.0, 21.9, 1.0), (-4.05, 58.0, 17.4, 1.0)):
        add_box(body, cx - 0.72, cx + 0.72, cy - 0.95, cy + 0.95, z0, z0 + 0.95, TILES["turret"],
                top_tile=TILES["metal"])
        # Launcher face tilted toward the bow, with an 18-cell dark grid.
        pts = [(cx - 0.62, cy - 0.98, z0 + 0.22), (cx + 0.62, cy - 0.98, z0 + 0.22),
               (cx + 0.62, cy - 0.80, z0 + 0.90), (cx - 0.62, cy - 0.80, z0 + 0.90)]
        body.add_norm_face(pts, TILES["vls6"], (0, -1, 0.4), uvs=[(0.08, 0.08), (0.92, 0.08), (0.92, 0.42), (0.08, 0.42)])
    # Extra satellite domes and roof vents on the deckhouse.
    add_sphere(body, (-3.55, 22.6, 22.38), 0.68, 10, 6, TILES["lightgrey"])
    add_sphere(body, (0.6, 30.8, 22.32), 0.55, 10, 6, TILES["lightgrey"])
    for xx in (-4.6, 4.6):
        add_box(body, xx - 0.55, xx + 0.55, 30.2, 31.6, 21.9, 22.38, TILES["metal"], top_tile=TILES["vent"])
    # Whip aerials on the deckhouse and hangar roof corners.
    for (xx, yy, z0, z1) in ((5.15, 37.0, 21.9, 27.2), (-5.15, 36.6, 21.9, 26.6),
                              (-5.05, 64.4, 17.4, 22.4), (5.05, 64.6, 17.4, 22.9)):
        add_cylinder(body, (xx, yy, z0), (xx, yy, z1), 0.055, 0.02, 4, TILES["dark"], smooth=False, caps=True)
    # Side vent grilles on the deckhouse.
    for side in (1.0, -1.0):
        za, zb, ya, yb = 15.3, 16.5, 24.0, 25.6
        pts = [(side * (super_half_width(za) + 0.06), ya, za),
               (side * (super_half_width(za) + 0.06), yb, za),
               (side * (super_half_width(zb) + 0.06), yb, zb),
               (side * (super_half_width(zb) + 0.06), ya, zb)]
        uvs = [(0, 1), (1, 1), (1, 0), (0, 0)] if side > 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
        body.add_norm_face(pts, TILES["vent"], (side, 0, 0), uvs=uvs)
    # Boat-bay davit booms on the hangar cheeks.
    for side in (1.0, -1.0):
        add_box(body, side * 6.3 - 0.12, side * 6.3 + 0.12, 55.0, 55.3, 12.6, 14.9, TILES["metal"])


def build_body():
    body = Part("body")
    build_hull_and_deck(body)
    build_vls(body)
    build_deckhouse(body)
    build_mast(body)
    build_funnels(body)
    build_hangar(body)
    build_fittings(body)
    # Forward CIWS on the deckhouse roof, port side, ahead of the mast;
    # aft CIWS on the hangar roof, starboard side.
    build_ciws(body, 3.95, 2.9, 21.9, aim=(-0.25, -1.0, 0.12))
    build_ciws(body, 4.35, 58.4, 17.4, aim=(0.35, -1.0, 0.14))
    return body


def build_turret():
    """130 mm H/PJ-45 cupola at the world origin (Blender X=0, Y=0)."""
    turret = Part("turret")
    # Faceted stealth cupola: bottom z=11.90 (sits on the forecastle deck at
    # TurretOffset) to roof z=14.35, plan 5.2 m (Y) x 4.4 m (X).
    levels = [
        (11.90, chamfer_ring(-2.72, 2.78, 2.25, 0.85)),
        (12.85, chamfer_ring(-2.60, 2.68, 2.15, 0.80)),
        (14.30, chamfer_ring(-1.65, 2.15, 1.55, 0.65)),
    ]
    add_loft(turret, levels, TILES["turret"], top_tile=TILES["turret"], bottom=True)
    # Sloped mantlet around the barrel root on the front face.
    add_box(turret, -0.75, 0.75, -2.92, -2.05, 12.55, 14.10, TILES["metal"], top_tile=TILES["turret"])
    # Roof hatch and gunner's sight / radar dome toward the rear.
    add_box(turret, -0.75, 0.75, 0.10, 1.35, 14.30, 14.46, TILES["metal"])
    add_sphere(turret, (-0.85, 1.35, 14.75), 0.48, 10, 6, TILES["lightgrey"])
    add_sphere(turret, (0.85, 1.35, 14.62), 0.36, 8, 5, TILES["radar"])
    # Side smoke-grenade launcher banks.
    for side in (1.0, -1.0):
        add_box(turret, side * 1.55 - 0.22, side * 1.55 + 0.22, 0.45, 1.35, 13.55, 13.95, TILES["dark"])
    return turret


def build_barrel():
    """130 mm gun barrel modelled on the origin axis at trunnion height."""
    barrel = Part("barrel")
    # 12-sided tube from the mantlet (Y=-1.3) to the muzzle (Y=-8.0), r=0.19 m.
    add_cylinder(barrel, (0.0, -1.35, TRUNNION_Z), (0.0, -8.0, TRUNNION_Z), 0.19, 0.16, 12,
                 TILES["barrel"], smooth=True, caps=True, phase=math.pi / 12.0)
    # Bore evacuator sleeve r=0.28 over Y -3.6..-2.0.
    add_cylinder(barrel, (0.0, -2.0, TRUNNION_Z), (0.0, -3.6, TRUNNION_Z), 0.28, 0.28, 12,
                 TILES["metal"], smooth=True, caps=True, phase=math.pi / 12.0)
    # Muzzle brake block at the tip (Y -8.15..-7.75), slightly wider than the tube.
    add_box(barrel, -0.27, 0.27, -8.15, -7.70, TRUNNION_Z - 0.27, TRUNNION_Z + 0.27, TILES["dark"])
    return barrel


def build_shadow():
    """Flat planform silhouette at Z=0.05: hull outline + deckhouse + hangar."""
    shadow = Part("shadow")
    z = 0.05
    # Hull outline as a triangle fan.
    outline = []
    for y, hb, keel, deck, ratio in STATIONS:
        outline.append((ratio * hb, y))
    poly = [(x, y) for x, y in outline] + [(-x, y) for x, y in reversed(outline)]
    cy = 0.0
    cx = 0.0
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        shadow.add_face([(cx, cy, z), (a[0], a[1], z), (b[0], b[1], z)], TILES["dark"], hint=(0, 0, 1))
    for (x0, x1, y0, y1) in ((-7.8, 7.8, -10.2, 42.2), (-6.3, 6.3, 51.8, 66.2), (-3.3, 3.3, 8.5, 20.5)):
        shadow.add_face([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], TILES["dark"], hint=(0, 0, 1))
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
    image = bpy.data.images.new("T055Atlas", width=ATLAS_SIZE, height=ATLAS_SIZE, alpha=True, float_buffer=False)
    image.colorspace_settings.name = "sRGB"
    # Blender image pixels are bottom-up RGBA floats (0..1). Set the
    # colourspace before writing pixels: changing it later clears a generated
    # image's buffer.
    flipped = np.flipud(atlas).astype(np.float32) / 255.0
    image.pixels.foreach_set(np.ascontiguousarray(flipped).reshape(-1))
    image.update()
    image.file_format = "PNG"
    image.pack()

    mat = bpy.data.materials.new("T055Atlas")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Linear"
    tex.location = (-360, 260)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.62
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
        print("T055 export: dropped unsupported glTF kwargs:", ", ".join(dropped))
    bpy.ops.export_scene.gltf(**kwargs)


def canonicalize_glb(path):
    """Rewrite a GLB with sorted JSON keys and 4-byte aligned chunks.

    Blender's exporter is deterministic in practice, but sorting the JSON keys
    and fixing padding removes any dependence on internal dict iteration order.
    """
    data = open(path, "rb").read()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2 and length == len(data)
    pos = 12
    chunks = {}
    order = []
    while pos + 8 <= len(data):
        clen, ctype = struct.unpack_from("<I4s", data, pos)
        payload = data[pos + 8:pos + 8 + clen]
        chunks[ctype] = payload
        order.append(ctype)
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
# Cameo render (Cycles CPU at 240x192, composited and downsampled with numpy)
# ---------------------------------------------------------------------------
def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_ship(scene, out_dir, width, height, preview=False, view=None):
    """Render the model over transparent film; return (rgba float array HxWx4, bow/ship pixel info)."""
    # The exported turret and barrel sit on the world origin axis; the game
    # moves them to TurretOffset=. Pose them on the forecastle for the render.
    turret = bpy.data.objects.get("turret")
    barrel = bpy.data.objects.get("barrel")
    for obj in (turret, barrel):
        if obj is not None:
            obj.location = (0.0, TURRET_Y, 0.0)
    cam_data = bpy.data.cameras.new("T055CameoCam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("T055CameoCam", cam_data)
    scene.collection.objects.link(cam)
    # Port bow quarter view: camera at +X (port), -Y (bow), above.
    target = Vector((0.0, -1.0, 10.5))
    cam.location = Vector((122.0, -156.0, 98.0))
    if view == "top":
        target = Vector((0.0, 0.0, 10.0))
        cam.location = Vector((0.0, 50.0, 300.0))
        cam_data.ortho_scale = 252.0
    elif preview:
        target = Vector((0.0, 0.0, 12.0))
        cam.location = Vector((150.0, -186.0, 142.0))
        cam_data.ortho_scale = 164.0
    else:
        cam_data.ortho_scale = 136.0
    look_at(cam, target)
    cam_data.clip_start = 0.5
    cam_data.clip_end = 2000.0
    scene.camera = cam

    # Workbench studio render: deterministic on CPU, crisp atlas texture, no
    # scene lamps to keep the result identical across machines.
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
    png = validator.decode_png(raw)  # 8-bit RGBA, rows top-down
    rgba = np.frombuffer(png["data"], dtype=np.uint8).reshape(png["height"], png["width"], 4).copy()

    # Project key world points to pixels for compositing wake and framing.
    from bpy_extras.object_utils import world_to_camera_view

    def project(point):
        co = world_to_camera_view(scene, cam, Vector(point))
        return (co.x * width, (1.0 - co.y) * height)

    points = {
        "bow": project((0.0, -90.0, 6.0)),
        "stern": project((0.0, 90.0, 6.0)),
        "center": project((0.0, 0.0, 8.0)),
    }

    # Restore the exported origin-axis pose and remove the render camera.
    for obj in (turret, barrel):
        if obj is not None:
            obj.location = (0.0, 0.0, 0.0)
    bpy.data.objects.remove(cam, do_unlink=True)
    return rgba, points


def composite_cameo(render_rgba, points, width=240, height=192):
    """Composite the transparent render over a painted sky/sea and add wake."""
    rng = np.random.RandomState(5503)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    horizon = float(height) * 0.215
    img = np.zeros((height, width, 3), dtype=np.float32)
    # Sky: cool grey-blue gradient down to the horizon.
    sky_t = np.clip(yy / horizon, 0.0, 1.0)
    sky_top = np.array([118.0, 150.0, 186.0])
    sky_bot = np.array([196.0, 212.0, 226.0])
    sky = sky_top[None, None, :] + (sky_bot - sky_top)[None, None, :] * sky_t[..., None]
    # Sea: deep blue with a brighter reflection band near the horizon.
    sea_t = np.clip((yy - horizon) / (height - horizon), 0.0, 1.0)
    sea_top = np.array([38.0, 86.0, 140.0])
    sea_bot = np.array([10.0, 34.0, 78.0])
    sea = sea_top[None, None, :] + (sea_bot - sea_top)[None, None, :] * sea_t[..., None]
    # Gentle stylised wave bands.
    phase = xx * 0.11 + yy * 0.37
    waves = (np.sin(phase) * 0.5 + np.sin(phase * 2.3 + 1.7) * 0.3 + np.sin(yy * 0.9 + xx * 0.05) * 0.2)
    sea += waves[..., None] * np.array([4.0, 8.0, 12.0]) * (0.35 + 0.65 * sea_t[..., None])
    # Horizon haze.
    haze = np.exp(-((yy - horizon) / 9.0) ** 2)
    sky = sky * (1.0 - haze[..., None] * 0.35) + np.array([226.0, 234.0, 240.0]) * (haze[..., None] * 0.35)
    is_sky = (yy < horizon)[..., None]
    img = np.where(is_sky, sky, sea)

    # Wake: diverging white streaks trailing aft of the stern on screen.
    bow = np.array(points["bow"], dtype=np.float32)
    stern = np.array(points["stern"], dtype=np.float32)
    direction = stern - bow
    if np.linalg.norm(direction) < 1e-3:
        direction = np.array([1.0, 0.2], dtype=np.float32)
    direction = direction / np.linalg.norm(direction)
    side_dir = np.array([-direction[1], direction[0]], dtype=np.float32)
    # Foam halo around the hull waterline.
    center = np.array(points["center"], dtype=np.float32)
    ship_axis = np.array(points["bow"], dtype=np.float32) - np.array(points["stern"], dtype=np.float32)
    ship_len = np.linalg.norm(ship_axis)
    ship_dir = ship_axis / max(ship_len, 1e-3)
    ship_side = np.array([-ship_dir[1], ship_dir[0]], dtype=np.float32)
    rel = np.stack([xx - center[0], yy - center[1]], axis=-1)
    along = rel[..., 0] * ship_dir[0] + rel[..., 1] * ship_dir[1]
    across = rel[..., 0] * ship_side[0] + rel[..., 1] * ship_side[1]
    halo_r = np.sqrt((across / (ship_len * 0.055 + 8.0)) ** 2 + (along / (ship_len * 0.56)) ** 2)
    halo = np.clip(1.0 - (halo_r - 0.72) / 0.42, 0.0, 1.0) * (yy >= horizon - 2)
    img = img * (1.0 - halo[..., None] * 0.55) + np.array([214.0, 232.0, 244.0]) * (halo[..., None] * 0.55)

    sea_mask = np.where(yy > horizon + 1.0, 1.0, 0.0)
    for k in range(2):
        sgn = 1.0 if k == 0 else -1.0
        for step in range(26):
            t = step / 25.0
            base = stern + direction * (4.0 + t * 44.0) + side_dir * (sgn * (t ** 1.25) * 22.0) * (ship_len / 150.0)
            width_px = 3.4 - 1.8 * t
            alpha = (1.0 - t) ** 1.4 * 0.72
            blob = np.clip(1.0 - np.sqrt((xx - base[0]) ** 2 + (yy - base[1]) ** 2) / (width_px + 1.2), 0.0, 1.0) * sea_mask
            img = img * (1.0 - (blob * alpha)[..., None]) + np.array([226.0, 240.0, 248.0]) * ((blob * alpha)[..., None])
    # Churned wake right behind the stern.
    for step in range(16):
        t = step / 15.0
        base = stern + direction * (2.0 + t * 14.0)
        r = (8.0 - 4.5 * t) * (ship_len / 150.0)
        blob = np.clip(1.0 - np.sqrt((xx - base[0]) ** 2 + ((yy - base[1]) * 1.5) ** 2) / r, 0.0, 1.0)
        img = img * (1.0 - (blob * 0.28)[..., None]) + np.array([232.0, 242.0, 248.0]) * ((blob * 0.28)[..., None])

    # Bow spray.
    spray = np.clip(1.0 - np.sqrt((xx - bow[0] + direction[0] * 3.0) ** 2 + (yy - bow[1] + direction[1] * 3.0) ** 2) / 7.0, 0.0, 1.0)
    img = img * (1.0 - (spray * 0.6)[..., None]) + np.array([236.0, 244.0, 250.0]) * ((spray * 0.6)[..., None])

    img = np.clip(img, 0, 255)

    # Composite the ship over the painted background (straight-alpha "over").
    fg = render_rgba.astype(np.float32)
    alpha = fg[..., 3:4] / 255.0
    composite = fg[..., :3] * alpha + img * (1.0 - alpha)
    # Gentle contrast/saturation lift so the grey hull reads against the sea.
    composite = np.clip((composite - 118.0) * 1.06 + 120.0, 0, 255)
    return composite


def finalize_cameo(composite_240):
    # 2x2 box downsample to 120x96.
    h, w, _ = composite_240.shape
    small = composite_240.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    out = np.zeros((h // 2, w // 2, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(small), 0, 255).astype(np.uint8)
    out[..., 3] = 255
    # Small "055" label at bottom-right in a crisp 2 px bitmap font.
    draw_text(out, "055", 120 - 5 - 34, 96 - 5 - 14, 2, (255, 236, 150), shadow=(14, 22, 34), spacing=1)
    return out


def inspect_cameo(cameo):
    """Report basic legibility statistics (non-blank, text region present)."""
    alpha = cameo[..., 3]
    rgb = cameo[..., :3].astype(np.float32)
    return {
        "size": (int(cameo.shape[1]), int(cameo.shape[0])),
        "opaque_pixels": int((alpha == 255).sum()),
        "mean_luma": round(float(rgb.mean()), 2),
        "std_luma": round(float(rgb.std()), 2),
    }


# ---------------------------------------------------------------------------
def main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output folder (e.g. data/Mods/Type055)")
    parser.add_argument("--preview", default=None, help="optional path for a larger inspection render")
    args = parser.parse_args(argv)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    atlas, mask = make_atlas()
    scene = reset_scene()
    material, _image = make_material(atlas)

    parts = [build_body(), build_turret(), build_barrel(), build_shadow()]
    objects = {}
    for part in parts:
        objects[part.name] = part_to_object(part, material)
    body_verts = objects["body"].data
    tri_total = sum(max(1, len(p.vertices) - 2) for o in objects.values() for p in o.data.polygons)
    vert_total = sum(len(o.data.vertices) for o in objects.values())
    print("T055 parts: %d triangles, %d source vertices" % (tri_total, vert_total))

    # Mask sidecar (deterministic PNG).
    with open(os.path.join(out_dir, "T055.mask.png"), "wb") as handle:
        handle.write(png_bytes(mask))

    # Export GLB, including all four nodes, then canonicalise and self-check.
    glb_path = os.path.join(out_dir, "T055.glb")
    export_glb(glb_path, [objects["body"], objects["turret"], objects["barrel"], objects["shadow"]])
    canonicalize_glb(glb_path)

    # Cameo render: hide the flat shadow planform from the beauty render.
    objects["shadow"].hide_render = True
    render_rgba, points = render_ship(scene, out_dir, 240, 192, preview=False)
    composite = composite_cameo(render_rgba, points, 240, 192)
    cameo = finalize_cameo(composite)
    with open(os.path.join(out_dir, "T055ICON.png"), "wb") as handle:
        handle.write(png_bytes(cameo))

    # Optional large preview for manual inspection (not part of the mod).
    if args.preview:
        preview_dir = os.path.dirname(os.path.abspath(args.preview))
        os.makedirs(preview_dir, exist_ok=True)
        prev_rgba, prev_points = render_ship(scene, preview_dir, 960, 720, preview=True)
        prev_comp = composite_cameo(prev_rgba, prev_points, 960, 720)
        prev_out = np.zeros((720, 960, 4), dtype=np.uint8)
        prev_out[..., :3] = np.clip(np.rint(prev_comp), 0, 255).astype(np.uint8)
        prev_out[..., 3] = 255
        with open(args.preview, "wb") as handle:
            handle.write(png_bytes(prev_out))
        # Top-down deck inspection render and a 60x48 legibility check.
        top_rgba, top_points = render_ship(scene, preview_dir, 960, 720, preview=True, view="top")
        top_comp = composite_cameo(top_rgba, top_points, 960, 720)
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

    # Report summary and run the same structural checks as validate.py.
    bounds = validator.glb_bounds(glb_path)
    report = validator.glb_checks(glb_path)
    print("T055 bounds (glTF):", json.dumps(bounds, sort_keys=True))
    print("T055 GLB:", json.dumps(report, sort_keys=True))
    print("T055 cameo:", json.dumps(inspect_cameo(cameo), sort_keys=True))
    for name in ("T055.glb", "T055.mask.png", "T055ICON.png"):
        path = os.path.join(out_dir, name)
        print("T055 wrote %s (%d bytes)" % (name, os.path.getsize(path)))


if __name__ == "__main__":
    main()

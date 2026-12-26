"""Generate the Type 055 VLS launch effects as original APNG pictures.

Run:
    python tools/type055/build_fx.py --out data/Mods/Type055

Outputs (pure stdlib, deterministic, no external images or fonts):
    T055VLSFlash.png  96x96 RGBA APNG, 8 frames, PictureSize=48,48
                      (2x art): white-hot/cyan deck flash with orange embers
                      and climbing grey exhaust smoke.
    T055VLSSmoke.png  56x56 RGBA APNG, 6 frames, PictureSize=28,28
                      (2x art): hot exhaust puff turning into rising grey
                      smoke; used as the cold-launch projectile trailer.

Both pictures are whole-canvas APNG frames (dispose background, source
blend), matching docs/en/picture-model-art.md and the engine's FrameStream.
"""

import argparse
import hashlib
import os
import struct
import zlib

FLASH_FILE = "T055VLSFlash.png"
SMOKE_FILE = "T055VLSSmoke.png"

# 16 integer unit directions (x, y) scaled by 100; screen y grows downward.
DIRS = [
    (100, 0), (92, 38), (71, 71), (38, 92),
    (0, 100), (-38, 92), (-71, 71), (-92, 38),
    (-100, 0), (-92, -38), (-71, -71), (-38, -92),
    (0, -100), (38, -92), (71, -71), (92, -38),
]


def hash16(x, y, seed):
    n = (x * 374761393 + y * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def new_canvas(w, h):
    return [[0.0, 0.0, 0.0, 0.0] for _ in range(w * h)]


def over(canvas, w, h, x, y, r, g, b, a):
    if x < 0 or y < 0 or x >= w or y >= h or a <= 0.0:
        return
    px = canvas[y * w + x]
    da = px[3]
    oa = a + da * (1.0 - a)
    if oa <= 0.0:
        return
    inv = da * (1.0 - a)
    px[0] = (r * a + px[0] * inv) / oa
    px[1] = (g * a + px[1] * inv) / oa
    px[2] = (b * a + px[2] * inv) / oa
    px[3] = oa


def glow(canvas, w, h, cx, cy, r_in, r_out, color, alpha, seed, noise=0.12):
    if r_out <= 0.0 or alpha <= 0.0:
        return
    x0 = max(0, int(cx - r_out))
    x1 = min(w - 1, int(cx + r_out) + 1)
    y0 = max(0, int(cy - r_out))
    y1 = min(h - 1, int(cy + r_out) + 1)
    r, g, b = color
    span = max(r_out - r_in, 0.001)
    for y in range(y0, y1 + 1):
        dy = y - cy
        for x in range(x0, x1 + 1):
            dx = x - cx
            d = (dx * dx + dy * dy) ** 0.5
            if d >= r_out:
                continue
            if d <= r_in:
                t = 1.0
            else:
                t = 1.0 - (d - r_in) / span
                t = t * t * (3.0 - 2.0 * t)
            n = 1.0 - noise + 2.0 * noise * hash16(x, y, seed)
            over(canvas, w, h, x, y, r, g, b, alpha * t * n)


def smoke_puff(canvas, w, h, cx, cy, radius, color, alpha, seed):
    if radius <= 0.0 or alpha <= 0.0:
        return
    # Three overlapping lobes give a lumpy smoke silhouette.
    lobes = [
        (0, 0, 1.0),
        (-0.42, 0.18, 0.72),
        (0.38, 0.12, 0.70),
        (0.04, -0.34, 0.66),
    ]
    r, g, b = color
    for li, (ox, oy, scale) in enumerate(lobes):
        lx = cx + ox * radius
        ly = cy + oy * radius
        lr = radius * scale
        x0 = max(0, int(lx - lr))
        x1 = min(w - 1, int(lx + lr) + 1)
        y0 = max(0, int(ly - lr))
        y1 = min(h - 1, int(ly + lr) + 1)
        for y in range(y0, y1 + 1):
            dy = y - ly
            for x in range(x0, x1 + 1):
                dx = x - lx
                d2 = dx * dx + dy * dy
                if d2 >= lr * lr:
                    continue
                d = d2 ** 0.5
                edge = 1.0 - d / lr
                a = alpha * edge * edge * (3.0 - 2.0 * edge)
                n = 0.72 + 0.28 * hash16(x, y, seed + li * 17)
                shade = 0.82 + 0.18 * (1.0 - (y - (ly - lr)) / (2.0 * lr))
                # Lit top-left, cooler shaded underside.
                cr = r * shade
                cg = g * shade
                cb = b * shade + (1.0 - shade) * 18.0
                over(canvas, w, h, x, y, cr, cg, cb, a * n)


def spark(canvas, w, h, cx, cy, r, color, alpha, glow_r):
    if alpha <= 0.0 or r <= 0.0:
        return
    glow(canvas, w, h, cx, cy, 0.0, r * 2.4, color, alpha * 0.35, 0, 0.0)
    x0 = max(0, int(cx - glow_r))
    x1 = min(w - 1, int(cx + glow_r) + 1)
    y0 = max(0, int(cy - glow_r))
    y1 = min(h - 1, int(cy + glow_r) + 1)
    cr, cg, cb = color
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            dx = x - cx
            dy = y - cy
            d = (dx * dx + dy * dy) ** 0.5
            if d >= r:
                continue
            edge = 1.0 - d / r
            over(canvas, w, h, x, y, cr, cg, cb, alpha * edge)


def flash_frame(w, h, frame):
    c = new_canvas(w, h)
    cx, cy = w / 2.0, h / 2.0 + 1.0
    scale = w / 96.0  # frames are designed at 96x96 (2x 48x48 game pixels)
    t = frame

    # Climbing grey exhaust/smoke from frame 2 on, behind the bright flash.
    smoke_alpha = [0.0, 0.0, 0.30, 0.55, 0.66, 0.60, 0.40, 0.18][t]
    if smoke_alpha > 0.0:
        age = t - 2
        puffs = 4 + min(age, 4)
        for i in range(puffs):
            u = (i + 0.5) / puffs
            dir_idx = (i * 5 + 3) % 16
            dxu, dyu = DIRS[dir_idx]
            spread = (5.0 + age * 5.0) * scale
            drift = age * 2.6 * scale
            jitter_x = (hash16(i, t, 31) - 0.5) * 5.0 * scale
            jitter_y = (hash16(i, t, 47) - 0.5) * 4.0 * scale
            px = cx + dxu * 0.01 * spread * (0.45 + 0.5 * u) + jitter_x
            py = cy + dyu * 0.01 * spread * 0.55 - drift * (0.5 + u) + jitter_y
            radius = (7.5 + age * 2.1 + 2.5 * u) * scale
            warmth = max(0.0, 1.0 - age * 0.55)
            color = (
                118.0 + 82.0 * warmth,
                112.0 + 48.0 * warmth,
                108.0 - 20.0 * warmth,
            )
            smoke_puff(c, w, h, px, py, radius, color, smoke_alpha * (0.85 + 0.15 * u), 100 + i * 23 + t * 7)

    # Deck glow / blast bloom: cyan halo with white-hot core.
    halo_r = [40.0, 43.0, 39.0, 31.0, 22.0, 0.0, 0.0, 0.0][t] * scale
    halo_a = [0.92, 0.85, 0.62, 0.40, 0.20, 0.0, 0.0, 0.0][t]
    if halo_r > 0.0:
        glow(c, w, h, cx, cy, 0.0, halo_r, (36.0, 186.0, 255.0), halo_a, 11 + t, 0.14)
        glow(c, w, h, cx, cy, 0.0, halo_r * 0.62, (120.0, 232.0, 255.0), halo_a * 0.9, 13 + t, 0.10)
    core_r = [17.0, 15.0, 10.0, 5.5, 0.0, 0.0, 0.0, 0.0][t] * scale
    core_a = [1.0, 0.96, 0.82, 0.55, 0.0, 0.0, 0.0, 0.0][t]
    if core_r > 0.0:
        glow(c, w, h, cx, cy, 0.0, core_r, (255.0, 255.0, 255.0), core_a, 17 + t, 0.06)
        glow(c, w, h, cx, cy, 0.0, core_r * 0.70, (255.0, 242.0, 190.0), core_a * 0.85, 19 + t, 0.05)
        glow(c, w, h, cx, cy + 1.5 * scale, 0.0, core_r * 2.4, (255.0, 168.0, 64.0), core_a * 0.38, 21 + t, 0.10)

    # Orange/white embers thrown out of the cell, drifting up and fading.
    spark_count = [26, 23, 19, 15, 11, 7, 4, 0][t]
    for i in range(spark_count):
        dir_idx = (i * 7 + int(hash16(i, 1, 5) * 16) + 2) % 16
        dxu, dyu = DIRS[dir_idx]
        speed = (3.4 + 4.2 * hash16(i, 2, t + 9)) * scale * (1.0 + t * 0.55)
        sx = cx + dxu * 0.01 * speed * (1.0 + t)
        sy = cy + dyu * 0.01 * speed * (1.0 + t) - (t * t * 0.55 * scale)
        if hash16(i, 3, t + 21) < 0.32:
            sx = cx + (hash16(i, 4, t) - 0.5) * 2.0 * speed * 0.75
            sy = cy - (0.6 + hash16(i, 6, t)) * t * 4.2 * scale
        life = max(0.0, 1.0 - t / 7.5)
        alpha = max(0.0, min(1.0, 0.35 + 0.65 * life)) * [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.0][t]
        hot = hash16(i, 8, 3)
        color = (255.0, 206.0 + 40.0 * hot, 120.0 + 90.0 * hot) if hot > 0.35 else (255.0, 255.0, 236.0)
        radius = (1.5 + 1.2 * hot) * scale
        spark(c, w, h, sx, sy, radius, color, alpha, 5.0 * scale)
    return c


def smoke_frame(w, h, frame):
    c = new_canvas(w, h)
    cx = w / 2.0
    scale = w / 56.0  # designed at 56x56 (2x 28x28 game pixels)
    t = frame
    # Rise in canvas (screen y down) as the puff ages.
    cy = (40.0 - t * 4.2) * scale
    radius = (6.0 + t * 1.75) * scale
    alpha = [0.58, 0.78, 0.80, 0.68, 0.44, 0.18][t]
    # Cooling grey smoke behind the hot core.
    for i in range(3):
        ox = (i - 1) * 2.4 * scale + (hash16(i, t, 71) - 0.5) * 2.0 * scale
        oy = (i == 1) * 1.6 * scale + (hash16(i, t, 73) - 0.5) * 2.0 * scale
        heat = max(0.0, 1.0 - t * 0.45)
        color = (128.0 + 56.0 * heat, 126.0 + 34.0 * heat, 124.0 - 12.0 * heat)
        smoke_puff(
            c, w, h, cx + ox, cy + oy, radius * (0.82 + 0.10 * i),
            color, alpha * (0.86 + 0.08 * i), 200 + i * 31 + t * 11,
        )
    # White-hot/cyan exhaust core at the missile cell, quick to cool.
    core_r = [4.8, 3.8, 2.7, 1.5, 0.0, 0.0][t] * scale
    core_a = [0.98, 0.82, 0.50, 0.22, 0.0, 0.0][t]
    if core_r > 0.0:
        core_y = cy + 1.2 * scale
        glow(c, w, h, cx, core_y, 0.0, core_r * 2.1, (48.0, 190.0, 255.0), core_a * 0.85, 300 + t, 0.08)
        glow(c, w, h, cx, core_y, 0.0, core_r, (255.0, 252.0, 232.0), core_a, 310 + t, 0.05)
        glow(c, w, h, cx, core_y + 1.0 * scale, 0.0, core_r * 1.6, (255.0, 176.0, 78.0), core_a * 0.45, 320 + t, 0.08)
    return c


def rgba_bytes(canvas):
    out = bytearray()
    for r, g, b, a in canvas:
        out.extend((
            max(0, min(255, int(round(r)))),
            max(0, min(255, int(round(g)))),
            max(0, min(255, int(round(b)))),
            max(0, min(255, int(round(a * 255.0)))),
        ))
    return bytes(out)


def chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_apng(w, h, frames, delay_num, delay_den):
    """Whole-canvas RGBA APNG: frame 0 is IDAT, later frames are fdAT."""
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    out += chunk(b"acTL", struct.pack(">II", len(frames), 0))
    seq = 0
    for index, frame in enumerate(frames):
        raw = bytearray()
        stride = w * 4
        for y in range(h):
            raw.append(0)
            raw += frame[y * stride:(y + 1) * stride]
        data = zlib.compress(bytes(raw), 9)
        fctl = struct.pack(
            ">IIIIIHHBB", seq, w, h, 0, 0, delay_num, delay_den, 1, 0,
        )
        out += chunk(b"fcTL", fctl)
        seq += 1
        if index == 0:
            out += chunk(b"IDAT", data)
        else:
            out += chunk(b"fdAT", struct.pack(">I", seq) + data)
            seq += 1
    out += chunk(b"IEND", b"")
    return bytes(out)


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    flash_frames = [rgba_bytes(flash_frame(96, 96, f)) for f in range(8)]
    smoke_frames = [rgba_bytes(smoke_frame(56, 56, f)) for f in range(6)]
    flash = encode_apng(96, 96, flash_frames, 100, 1000)   # 3 logic ticks at Rate=300
    smoke = encode_apng(56, 56, smoke_frames, 166, 1000)   # 5 logic ticks at Rate=180
    written = []
    for name, data in ((FLASH_FILE, flash), (SMOKE_FILE, smoke)):
        path = os.path.join(out_dir, name)
        with open(path, "wb") as handle:
            handle.write(data)
        written.append((name, len(data), hashlib.sha256(data).hexdigest()))
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join("data", "Mods", "Type055"))
    args = parser.parse_args()
    for name, size, digest in build(args.out):
        print("%s %d bytes sha256 %s" % (name, size, digest))


if __name__ == "__main__":
    main()

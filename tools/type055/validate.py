"""Pure-stdlib validator for the Type 055 destroyer mod.

Usage:
    python tools/type055/validate.py data/Mods/Type055
    python tools/type055/validate.py .agents/type055/scratch/art-b --compare data/Mods/Type055

With --compare the folder may hold only the generated art files; it validates
them and reports whether T055.glb, T055.mask.png and T055ICON.png are
byte-identical to the reference folder (deterministic regeneration check).
"""

import argparse
from hashlib import sha256
import json
import os
import struct
import sys
import zlib

RUNTIME_FILES = [
    "mod.ini",
    "t055-rules.ini",
    "t055-data.ini",
    "t055-art.ini",
    "t055-graphics.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "T055.glb",
    "T055.mask.png",
    "T055ICON.png",
    "T055VLSMissile.glb",
    "T055VLSMissile.mask.png",
    "T055VLSFlash.png",
    "T055VLSSmoke.png",
]
ART_FILES = ["T055.glb", "T055.mask.png", "T055ICON.png"]
FX_FILES = ["T055VLSFlash.png", "T055VLSSmoke.png"]

MOD_INI_LIMIT = 64 * 1024
GLB_BUDGET = 1536 * 1024          # 1.5 MiB design budget
GLB_ENGINE_CAP = 64 * 1024 * 1024
MODEL_SIZE_LEPTONS = 820
HULL_LENGTH_M = 180.0
TURRET_LENGTH_M = 36.0            # TurretOffset=164 leptons -> 36.0 m at 820/180
PRIMARY_MUZZLE_M = 8.0
TRUNNION_HEIGHT_M = 13.35
# Hull-fixed VLS launch cell: forward 98 leptons (~21.5 m) centres the
# SecondaryFireFLH on the forward 8x8 VLS block (16.9-26.1 m forward),
# lateral 17 leptons is its outer cell column (burst parity alternates +-17),
# height 54 leptons (~11.9 m) is the hatch top.
VLS_CELL_FORWARD_M = 21.5
VLS_CELL_LATERAL_LEPTONS = 17
VLS_CELL_HEIGHT_M = 11.86
MISSILE_MODEL_SIZE_LEPTONS = 144
MISSILE_BODY_LENGTH_M = 5.28
VLS_FLASH_PICTURE = [48, 48]
VLS_FLASH_FRAMES = 8
VLS_SMOKE_PICTURE = [28, 28]
VLS_SMOKE_FRAMES = 6
FORBIDDEN_EXTENSIONS = (
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_texture_basisu",
)


class ValidationError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ValidationError(message)


# ---------------------------------------------------------------------------
# PNG
# ---------------------------------------------------------------------------
def png_header(data):
    require(data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG signature")
    pos = 8
    ihdr = None
    chunks = 0
    while pos + 12 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        require(pos + 12 + length <= len(data), "truncated PNG chunk %r" % (ctype,))
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        require((zlib.crc32(ctype + payload) & 0xFFFFFFFF) == crc, "bad PNG CRC in %r" % (ctype,))
        if ctype == b"IHDR":
            require(ihdr is None, "duplicate IHDR")
            ihdr = struct.unpack(">IIBBBBB", payload)
        chunks += 1
        pos += 12 + length
        if ctype == b"IEND":
            break
    require(ihdr is not None, "PNG has no IHDR")
    w, h, depth, color_type, comp, filt, interlace = ihdr
    return {
        "width": w, "height": h, "bit_depth": depth, "color_type": color_type,
        "compression": comp, "filter": filt, "interlace": interlace, "chunks": chunks,
    }


def decode_png(data):
    """Decode an 8-bit RGBA non-interlaced PNG; returns header fields + row bytes."""
    header = png_header(data)
    require(header["bit_depth"] == 8, "PNG bit depth must be 8")
    require(header["color_type"] == 6, "PNG colour type must be 6 (RGBA)")
    require(header["compression"] == 0 and header["filter"] == 0, "unsupported PNG compression/filter")
    require(header["interlace"] == 0, "interlaced PNG not supported")
    pos = 8
    idat = bytearray()
    while pos + 12 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        if ctype == b"IDAT":
            idat.extend(payload)
        pos += 12 + length
        if ctype == b"IEND":
            break
    w, h = header["width"], header["height"]
    raw = zlib.decompress(bytes(idat))
    stride = w * 4
    require(len(raw) == (stride + 1) * h, "PNG data length mismatch")
    rows = []
    prev = bytearray(stride)
    off = 0
    for _ in range(h):
        ftype = raw[off]
        off += 1
        line = bytearray(raw[off:off + stride])
        off += stride
        if ftype == 1:
            for i in range(4, stride):
                line[i] = (line[i] + line[i - 4]) & 255
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ftype == 3:
            for i in range(stride):
                a = line[i - 4] if i >= 4 else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 255
        elif ftype == 4:
            for i in range(stride):
                a = line[i - 4] if i >= 4 else 0
                b = prev[i]
                c = prev[i - 4] if i >= 4 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        elif ftype != 0:
            raise ValidationError("unknown PNG filter %d" % ftype)
        rows.append(bytes(line))
        prev = line
    header["data"] = b"".join(rows)
    return header


# ---------------------------------------------------------------------------
# APNG (VLS launch effects)
# ---------------------------------------------------------------------------
def decode_apng(data):
    """Decode whole-canvas RGBA APNG frames; returns header facts and frames."""
    header = png_header(data)
    require(header["bit_depth"] == 8, "APNG bit depth must be 8")
    require(header["color_type"] == 6, "APNG colour type must be 6 (RGBA)")
    require(header["compression"] == 0 and header["filter"] == 0, "unsupported PNG compression/filter")
    require(header["interlace"] == 0, "interlaced APNG not supported")
    chunks = []
    pos = 8
    while pos + 12 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        chunks.append((ctype, payload))
        pos += 12 + length
        if ctype == b"IEND":
            break
    actl = [payload for ctype, payload in chunks if ctype == b"acTL"]
    require(len(actl) == 1, "APNG must have exactly one acTL chunk")
    num_frames, num_plays = struct.unpack(">II", actl[0])
    require(num_plays == 0, "APNG must loop forever-flag 0 (one-shot via LoopCount)")
    frames = []
    sequence = 0
    for ctype, payload in chunks:
        if ctype == b"fcTL":
            seq, w, h, x, y, delay_num, delay_den, dispose, blend = struct.unpack(">IIIIIHHBB", payload)
            require(seq == sequence, "APNG fcTL sequence mismatch")
            sequence += 1
            require((x, y) == (0, 0), "APNG frames must be whole-canvas")
            require((w, h) == (header["width"], header["height"]), "APNG frame size mismatch")
            require(dispose in (0, 1), "APNG frame dispose must be none/background")
            require(blend == 0, "APNG frame blend must be source")
            require(delay_den > 0 and delay_num > 0, "APNG frame delay must be positive")
            frames.append(bytearray())
        elif ctype == b"IDAT":
            require(len(frames) == 1, "APNG IDAT must belong to frame 0")
            frames[0].extend(payload)
        elif ctype == b"fdAT":
            require(len(frames) >= 2, "APNG fdAT must follow a later fcTL")
            (seq,) = struct.unpack_from(">I", payload, 0)
            require(seq == sequence, "APNG fdAT sequence mismatch")
            sequence += 1
            frames[-1].extend(payload[4:])
    require(len(frames) == num_frames, "APNG acTL frame count disagrees with fcTL count")
    w, h = header["width"], header["height"]
    decoded = []
    for index, compressed in enumerate(frames):
        require(len(compressed) > 0, "APNG frame %d has no image data" % index)
        raw = zlib.decompress(bytes(compressed))
        stride = w * 4
        require(len(raw) == (stride + 1) * h, "APNG frame %d data length mismatch" % index)
        pixels = bytearray()
        for y in range(h):
            off = y * (stride + 1)
            require(raw[off] == 0, "APNG frame %d must use filter 0" % index)
            pixels.extend(raw[off + 1:off + 1 + stride])
        decoded.append(bytes(pixels))
    return {
        "width": w, "height": h, "frames": decoded,
        "num_frames": num_frames,
    }


def apng_effect_checks(path, picture_size, expected_frames, min_pixels, min_alpha, label):
    data = open(path, "rb").read()
    info = decode_apng(data)
    require(info["num_frames"] == expected_frames,
            "%s must have %d APNG frames, got %d" % (label, expected_frames, info["num_frames"]))
    require(
        (info["width"], info["height"]) == (picture_size[0] * 2, picture_size[1] * 2),
        "%s must be 2x PictureSize %dx%d, got %dx%d" % (
            label, picture_size[0], picture_size[1], info["width"], info["height"]),
    )
    seen = set()
    coverage = []
    for index, pixels in enumerate(info["frames"]):
        alphas = pixels[3::4]
        nonzero = sum(1 for a in alphas if a > 0)
        peak = max(alphas)
        require(nonzero >= min_pixels,
                "%s frame %d is blank (%d visible pixels)" % (label, index, nonzero))
        require(peak >= min_alpha,
                "%s frame %d too faint (max alpha %d)" % (label, index, peak))
        digest = sha256(pixels).hexdigest()
        require(digest not in seen, "%s frame %d duplicates an earlier frame" % (label, index))
        seen.add(digest)
        coverage.append(nonzero)
    # The last frame must leave no opaque core behind: a launch effect fades.
    tail_peak = max(info["frames"][-1][3::4])
    require(tail_peak <= 200, "%s must fade out by its last frame (max alpha %d)" % (label, tail_peak))
    return {"bytes": len(data), "frames": info["num_frames"], "coverage": coverage}


# ---------------------------------------------------------------------------
# GLB / glTF
# ---------------------------------------------------------------------------
def parse_glb(path):
    data = open(path, "rb").read()
    require(len(data) >= 20, "GLB too small")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    require(magic == b"glTF", "bad GLB magic")
    require(version == 2, "GLB version must be 2")
    require(length == len(data), "GLB declared length %d != file length %d" % (length, len(data)))
    pos = 12
    chunks = []
    while pos + 8 <= len(data):
        clen, ctype = struct.unpack_from("<I4s", data, pos)
        require(pos + 8 + clen <= len(data), "truncated GLB chunk")
        chunks.append((ctype, data[pos + 8:pos + 8 + clen]))
        pos += 8 + clen
    require(len(chunks) >= 1 and chunks[0][0] == b"JSON", "JSON chunk must come first")
    require(len(chunks) <= 2, "unexpected extra GLB chunks")
    if len(chunks) == 2:
        require(chunks[1][0] == b"BIN\x00", "second GLB chunk must be BIN")
        bin_chunk = chunks[1][1]
    else:
        bin_chunk = b""
    try:
        gltf = json.loads(chunks[0][1].decode("utf-8"))
    except Exception as error:
        raise ValidationError("GLB JSON does not parse: %s" % (error,))
    return gltf, bin_chunk, data


def mat4_mul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def node_local_matrix(node):
    if "matrix" in node:
        m = node["matrix"]
        return [[m[c * 4 + r] for c in range(4)] for r in range(4)]
    m = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    if "scale" in node:
        for i in range(3):
            m[i][i] = float(node["scale"][i])
    if "rotation" in node:
        x, y, z, w = [float(v) for v in node["rotation"]]
        r = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        rot = [[r[0][0], r[0][1], r[0][2], 0.0], [r[1][0], r[1][1], r[1][2], 0.0],
               [r[2][0], r[2][1], r[2][2], 0.0], [0.0, 0.0, 0.0, 1.0]]
        m = mat4_mul(m, rot)
    if "translation" in node:
        t = [float(v) for v in node["translation"]]
        trans = [[1, 0, 0, t[0]], [0, 1, 0, t[1]], [0, 0, 1, t[2]], [0, 0, 0, 1]]
        m = mat4_mul(trans, m)
    return m


def glb_structure(path):
    """Parse and return node/mesh metadata used by the checks and bounds."""
    gltf, bin_chunk, raw = parse_glb(path)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    accessors = gltf.get("accessors", [])
    parents = {}
    for index, node in enumerate(nodes):
        for child in node.get("children", []):
            parents[child] = index
    world = {}

    def world_matrix(index):
        if index in world:
            return world[index]
        local = node_local_matrix(nodes[index])
        if index in parents:
            local = mat4_mul(world_matrix(parents[index]), local)
        world[index] = local
        return local

    def subtree(index):
        out = [index]
        for child in nodes[index].get("children", []):
            out.extend(subtree(child))
        return out

    info = {
        "gltf": gltf, "bin": bin_chunk, "raw": raw, "nodes": nodes, "meshes": meshes,
        "accessors": accessors, "parents": parents, "subtree": subtree, "world": world_matrix,
    }
    return info


def _node_bounds(info, index, want_normals=True):
    gltf = info["gltf"]
    accessors = info["accessors"]
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    prim_count = 0
    triangles = 0
    vertices = 0
    for node_index in info["subtree"](index):
        node = info["nodes"][node_index]
        if "mesh" not in node:
            continue
        matrix = info["world"](node_index)
        mesh = info["meshes"][node["mesh"]]
        for prim in mesh.get("primitives", []):
            prim_count += 1
            require(prim.get("mode", 4) == 4, "mesh primitive is not a triangle list (mode 4)")
            require(not prim.get("targets"), "morph targets are not allowed")
            attrs = prim.get("attributes", {})
            require("POSITION" in attrs, "primitive lacks POSITION")
            if want_normals:
                require("NORMAL" in attrs, "primitive lacks NORMAL")
                require("TEXCOORD_0" in attrs, "primitive lacks TEXCOORD_0")
            acc = accessors[attrs["POSITION"]]
            vertices += int(acc["count"])
            if "indices" in prim:
                idx = accessors[prim["indices"]]
                require(idx.get("type") == "SCALAR", "indices accessor must be SCALAR")
                triangles += int(idx["count"]) // 3
            else:
                triangles += int(acc["count"]) // 3
            require("min" in acc and "max" in acc, "POSITION accessor needs min/max")
            amin, amax = acc["min"], acc["max"]
            for cx in (amin[0], amax[0]):
                for cy in (amin[1], amax[1]):
                    for cz in (amin[2], amax[2]):
                        p = [cx, cy, cz, 1.0]
                        w = [sum(matrix[r][k] * p[k] for k in range(4)) for r in range(4)]
                        for i in range(3):
                            lo[i] = min(lo[i], w[i])
                            hi[i] = max(hi[i], w[i])
    return {
        "min": lo, "max": hi,
        "size": [hi[i] - lo[i] for i in range(3)],
        "center": [(hi[i] + lo[i]) * 0.5 for i in range(3)],
        "primitives": prim_count, "triangles": triangles, "vertices": vertices,
    }


def glb_bounds(path):
    info = glb_structure(path)
    nodes = info["nodes"]
    by_name = {}
    for index, node in enumerate(nodes):
        name = node.get("name", "")
        by_name.setdefault(name.lower(), []).append(index)
    out = {}
    for key in ("body", "turret", "barrel", "shadow"):
        indices = by_name.get(key, [])
        if indices:
            out[key] = _node_bounds(info, indices[0])
    return out


def glb_checks(path):
    size = os.path.getsize(path)
    require(size <= GLB_ENGINE_CAP, "GLB exceeds the 64 MiB engine cap")
    require(size <= GLB_BUDGET, "GLB exceeds the 1.5 MiB design budget (%d bytes)" % size)
    info = glb_structure(path)
    gltf, bin_chunk, nodes = info["gltf"], info["bin"], info["nodes"]

    require(gltf.get("asset", {}).get("version") == "2.0", "asset.version must be 2.0")
    required = gltf.get("extensionsRequired", [])
    require(not required, "extensionsRequired must be empty, found %r" % (required,))
    used = gltf.get("extensionsUsed", [])
    for ext in FORBIDDEN_EXTENSIONS:
        require(ext not in used, "forbidden extension in use: %s" % ext)
    require(not gltf.get("skins"), "skins are not allowed")
    require(not gltf.get("animations"), "v1 model ships no animations")
    require(len(nodes) <= 1024, "too many nodes")

    by_name = {}
    lower_names = {}
    for index, node in enumerate(nodes):
        name = node.get("name", "")
        require(".001" not in name, "unexpected duplicate suffix in node name %r" % name)
        lower_names.setdefault(name.lower(), []).append(index)
        by_name[name] = index
    for key in ("body", "turret", "barrel", "shadow"):
        found = lower_names.get(key, [])
        require(len(found) == 1, "expected exactly one node named %r, found %d" % (key, len(found)))
        require(nodes[found[0]].get("name") == key, "node %r must be spelled exactly %r" % (key, key))
    top = [lower_names[key][0] for key in ("body", "turret", "barrel", "shadow")]
    for parent, node in enumerate(nodes):
        for child in node.get("children", []):
            require(child not in top, "node %r must not be a child of another node" % nodes[child].get("name"))
    for key in ("body", "turret", "barrel"):
        node = nodes[lower_names[key][0]]
        require("mesh" in node, "node %r has no mesh" % key)

    # Materials and the embedded atlas image.
    materials = gltf.get("materials", [])
    require(len(materials) == 1, "expected one material, found %d" % len(materials))
    pbr = materials[0].get("pbrMetallicRoughness", {})
    require("baseColorTexture" in pbr, "material has no baseColorTexture")
    images = gltf.get("images", [])
    require(len(images) == 1, "expected one embedded image, found %d" % len(images))
    image = images[0]
    require(image.get("mimeType") == "image/png", "embedded atlas must be PNG")
    require("bufferView" in image, "atlas image must be embedded in the GLB")
    view = gltf["bufferViews"][image["bufferView"]]
    start = int(view.get("byteOffset", 0))
    png_bytes = bin_chunk[start:start + int(view["byteLength"])]
    png = png_header(png_bytes)
    require(png["width"] == 512 and png["height"] == 512, "atlas must be 512x512, found %dx%d" % (png["width"], png["height"]))
    require(png["width"] <= 4096 and png["height"] <= 4096, "atlas side exceeds 4096")
    require(png["width"] * png["height"] <= 32 * 1024 * 1024, "atlas exceeds 32M decoded pixels")

    # Mesh totals and engine limits.
    total_vertices = 0
    total_indices = 0
    total_triangles = 0
    seen_accessors = set()
    for mesh in info["meshes"]:
        for prim in mesh.get("primitives", []):
            require(prim.get("mode", 4) == 4, "primitive mode must be 4 (triangle list)")
            attrs = prim.get("attributes", {})
            for needed in ("POSITION", "NORMAL", "TEXCOORD_0"):
                require(needed in attrs, "primitive lacks %s" % needed)
            idx_count = 0
            if "indices" in prim:
                idx_count = int(info["accessors"][prim["indices"]]["count"])
                total_indices += idx_count
                total_triangles += idx_count // 3
            else:
                idx_count = int(info["accessors"][attrs["POSITION"]]["count"])
                total_indices += idx_count
                total_triangles += idx_count // 3
            if prim.get("indices") is not None:
                seen_accessors.add(prim["indices"])
    for accessor_index in seen_accessors:
        total_vertices += 0  # indices do not add vertices
    for mesh in info["meshes"]:
        for prim in mesh.get("primitives", []):
            total_vertices += int(info["accessors"][prim["attributes"]["POSITION"]]["count"])
    require(total_vertices <= 1048576, "vertex count exceeds engine cap")
    require(total_indices <= 3145728, "index count exceeds engine cap")
    require(3000 <= total_triangles <= 12000, "triangle count %d outside budget 3000..12000" % total_triangles)
    require(total_vertices <= 15000, "vertex count %d exceeds 15000 budget" % total_vertices)

    # Node transforms must be identity (geometry is modelled in world space).
    for key in ("body", "turret", "barrel", "shadow"):
        node = nodes[lower_names[key][0]]
        for field in ("translation", "rotation", "scale", "matrix"):
            require(field not in node, "node %r must keep identity transform (has %s)" % (key, field))

    body = _node_bounds(info, lower_names["body"][0])
    turret = _node_bounds(info, lower_names["turret"][0])
    barrel = _node_bounds(info, lower_names["barrel"][0])
    shadow = _node_bounds(info, lower_names["shadow"][0])
    # glTF: +Y up, +Z forward (bow), +X left. Body length along Z = 180 m.
    require(abs(body["size"][2] - HULL_LENGTH_M) <= 0.1,
            "body length along +Z is %.3f, expected %.1f" % (body["size"][2], HULL_LENGTH_M))
    require(abs(body["size"][0] - 20.0) <= 0.2, "body width along X is %.3f, expected 20.0" % body["size"][0])
    require(abs(body["min"][1]) <= 0.2, "body min Y is %.3f, expected ~0" % body["min"][1])
    require(37.5 <= body["max"][1] <= 39.0, "body max Y is %.3f, expected ~38.5" % body["max"][1])
    require(abs(body["max"][2] - 90.0) <= 0.1 and abs(body["min"][2] + 90.0) <= 0.1,
            "body must span glTF Z -90..+90 (bow at +Z), got %.2f..%.2f" % (body["min"][2], body["max"][2]))
    require(abs(turret["center"][0]) <= 0.2 and abs(turret["center"][2]) <= 0.2,
            "turret must sit on the glTF X/Z origin axis, centre %r" % (turret["center"],))
    require(turret["min"][1] > 0.0 and turret["max"][1] > turret["min"][1], "turret must have positive height")
    require(barrel["min"][1] > 0.0 and barrel["max"][1] > barrel["min"][1], "barrel must have positive height")
    require(barrel["max"][2] >= 7.5 and -0.5 <= barrel["min"][2] <= 2.5,
            "barrel must extend toward +Z from near the origin, got %.2f..%.2f" % (barrel["min"][2], barrel["max"][2]))
    require(abs(barrel["center"][0]) <= 0.2, "barrel must be on the centreline")
    require(shadow["max"][1] - shadow["min"][1] <= 0.2, "shadow planform must be flat")

    return {
        "bytes": size,
        "triangles": total_triangles,
        "vertices": total_vertices,
        "nodes": [n.get("name") for n in nodes],
        "body_size": [round(v, 2) for v in body["size"]],
        "body_y": [round(body["min"][1], 2), round(body["max"][1], 2)],
        "turret_y": [round(turret["min"][1], 2), round(turret["max"][1], 2)],
        "barrel_z": [round(barrel["min"][2], 2), round(barrel["max"][2], 2)],
        "atlas": [png["width"], png["height"]],
    }


# ---------------------------------------------------------------------------
# INI
# ---------------------------------------------------------------------------
def parse_ini_text(text, name, forbid_semicolon=False):
    """Strict small INI reader: sections in order, keys, duplicate detection."""
    sections = []
    by_name = {}
    current = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("["):
            require(line.endswith("]"), "%s:%d: malformed section header" % (name, lineno))
            header = line[1:-1].strip()
            require(header != "", "%s:%d: empty section name" % (name, lineno))
            key = header.lower()
            require(key not in by_name, "%s:%d: duplicate section [%s]" % (name, lineno, header))
            current = {"name": header, "keys": {}, "order": [], "lineno": lineno}
            sections.append(current)
            by_name[key] = current
            continue
        require(current is not None, "%s:%d: key outside a section" % (name, lineno))
        require("=" in line, "%s:%d: expected Key=value" % (name, lineno))
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        require(k != "", "%s:%d: empty key" % (name, lineno))
        if forbid_semicolon:
            require(";" not in v, "%s:%d: ';' inside value of %s" % (name, lineno, k))
        require(k.lower() not in [x.lower() for x in current["keys"]],
                "%s:%d: duplicate key %s in [%s]" % (name, lineno, k, current["name"]))
        current["keys"][k.lower()] = v
        current["order"].append(k)
    return sections


def ini_sections(path, name=None):
    name = name or os.path.basename(path)
    data = open(path, "rb").read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValidationError("%s is not valid UTF-8: %s" % (name, error))
    # mod.ini strips everything after ';' on every line (mod_definition.rs);
    # other INIs and strings.ini only treat a leading ';' as a comment.
    sections = parse_ini_text(text, name, forbid_semicolon=name.lower() == "mod.ini")
    return {s["name"].lower(): s for s in sections}, sections


def require_key(section, key, expected, label):
    actual = section["keys"].get(key.lower())
    require(actual == expected, "%s: %s=%r, expected %r" % (label, key, actual, expected))


def parse_verses(text):
    tokens = [t.strip() for t in text.split(",")]
    require(len(tokens) == 11, "Verses must have 11 entries, got %d" % len(tokens))
    out = []
    for token in tokens:
        require(token.endswith("%"), "Verses token %r must be a percentage" % token)
        out.append(int(token[:-1]))
    return out


EXPECTED_T055 = {
    "UIName": "NAME:T055",
    "Name": "Type 055 Destroyer",
    "Prerequisite": "GAYARD,GATECH",
    "Prerequisite.Lists": "2",
    "Prerequisite.List1": "NAYARD,NATECH",
    "Prerequisite.List2": "YAYARD,YATECH",
    "Owner": "British,French,Germans,Americans,Alliance,Russians,Confederation,Africans,Arabs,YuriCountry",
    "Category": "Support",
    "Strength": "1200",
    "Armor": "heavy",
    "TechLevel": "9",
    "Sight": "8",
    "SensorsSight": "8",
    "Speed": "5",
    # SpeedType=Water does not exist in the native enum (it parses to
    # Invalid/-1); Float is the ships' water speed type and MovementZone=Water
    # keeps the unit on water cells.
    "SpeedType": "Float",
    "Naval": "yes",
    # The installed Ship locomotor CLSID (src/rules/locomotor_type.rs). The
    # design's {2BEA74E1-7A8A-11D1-B709-00A024DDAFD1} is not a known CLSID
    # and would fall back to Teleport.
    "Locomotor": "{2BEA74E1-7CCA-11D3-BE14-00104B62A16C}",
    "MovementZone": "Water",
    "ROT": "2",
    "Cost": "2200",
    "Soylent": "1100",
    "Points": "50",
    "Turret": "yes",
    "TurretSpins": "no",
    "Primary": "T055Gun",
    "Secondary": "T055VLS",
    "ElitePrimary": "T055GunE",
    "EliteSecondary": "T055VLSE",
    "NavalTargeting": "1",
    "LandTargeting": "0",
    "SecondaryTargets": "naval,submerged,aircraft,vehicles,buildings",
    "Trainable": "yes",
    "VeteranAbilities": "STRONGER,FIREPOWER,ROF,SIGHT",
    "EliteAbilities": "SELF_HEAL,FIREPOWER,FASTER,STRONGER",
    "BurstDelay0": "30",
    "Crusher": "no",
    "CrateGoodie": "no",
    "AllowedToStartInMultiplayer": "no",
    "IsSelectableCombatant": "yes",
    "ThreatPosed": "25",
    "Size": "6",
    "Explosion": "TWLT070,S_BANG48,S_BRNL58,S_CLSN58,S_TUMU60",
    "MaxDebris": "6",
    "MinDebris": "3",
    "DamageParticleSystems": "SparkSys,SmallGreySSys",
    "VoiceSelect": "GenAllVehicleSelect",
    "VoiceMove": "GenAllVehicleMove",
    "DieSound": "GenVehicleDie",
}
EXPECTED_WEAPONS = {
    "T055Gun": {"Damage": "125", "ROF": "45", "Range": "9", "Projectile": "T055Shell", "Speed": "100", "Warhead": "T055HE", "Anim": "GUNFIRE"},
    "T055GunE": {"Damage": "150", "ROF": "36", "Range": "9", "Projectile": "T055Shell", "Speed": "100", "Warhead": "T055HE", "Anim": "GUNFIRE"},
    "T055VLS": {"Damage": "200", "Burst": "2", "ROF": "150", "Range": "11", "Projectile": "T055VLSMissile", "Speed": "80", "Warhead": "T055VLSWH", "Anim": "T055VLSFlash"},
    "T055VLSE": {"Damage": "250", "Burst": "2", "ROF": "120", "Range": "11", "Projectile": "T055VLSMissile", "Speed": "80", "Warhead": "T055VLSWH", "Anim": "T055VLSFlash"},
}
EXPECTED_PROJECTILES = {
    "T055Shell": {"Image": "120MM", "Arcing": "yes", "AA": "no", "AG": "yes", "Shadow": "no", "Inviso": "no",
                  "SubjectToCliffs": "yes", "SubjectToElevation": "yes", "SubjectToWalls": "yes"},
    "T055VLSMissile": {"Image": "T055VLSArt", "AA": "yes", "AG": "yes", "Arm": "2", "Proximity": "no", "ROT": "20",
                       "ColdLaunch": "yes", "ColdLaunchSpeed": "14", "ColdLaunchFrames": "30",
                       "CourseLockDuration": "15", "Acceleration": "2",
                       "Ranged": "yes", "Shadow": "no", "SubjectToCliffs": "no", "SubjectToElevation": "no",
                       "SubjectToWalls": "no"},
}
EXPECTED_WARHEADS = {
    "T055HE": {"Wall": "yes", "Wood": "yes", "CellSpread": "0.5", "PercentAtMax": "0.5",
               "Verses": [25, 25, 40, 75, 85, 100, 80, 70, 80, 100, 100]},
    "T055VLSWH": {"CellSpread": "1", "PercentAtMax": "0.25",
                  "Verses": [100, 100, 100, 100, 85, 75, 50, 50, 50, 100, 100]},
}
EXPECTED_STRINGS = {
    "strings.ini": {
        "NAME:T055": "Type 055 Destroyer",
        "STT:T055": "Large guided-missile destroyer. 130 mm main gun engages surface and shore targets; cold-launched VLS battery strikes surface ships, land targets, aircraft and submarines.",
    },
    "strings.zh-CN.ini": {
        "NAME:T055": "055型驱逐舰",
        "STT:T055": "大型多用途导弹驱逐舰。130毫米主炮打击水面与岸上目标；冷发射垂直发射系统攻击水面舰艇、陆上目标、飞机与潜艇。",
    },
}
EXPECTED_GRAPHICS = {
    "Voxel": "yes",
    "Remapable": "yes",
    "TurretOffset": "164",
    "Model": "T055.glb",
    "ModelSize": "820",
    "PrimaryFireFLH": "36,0,61",
    "SecondaryFireFLH": "98,17,54",
    "CameoPicture": "T055ICON.png",
}
EXPECTED_MISSILE_GRAPHICS = {
    "Voxel": "yes",
    "Model": "T055VLSMissile.glb",
    "ModelSize": str(MISSILE_MODEL_SIZE_LEPTONS),
    "UseLineTrail": "yes",
    "LineTrailColor": "60,208,255",
    "LineTrailColorDecrement": "16",
    "Trailer": "T055VLSSmoke",
    "SpawnDelay": "1",
}
EXPECTED_ANIMATIONS = {
    "T055VLSFlash": "T055VLSFlash",
    "T055VLSSmoke": "T055VLSSmoke",
}
EXPECTED_FX_GRAPHICS = {
    "T055VLSFlash": {
        "Picture": "T055VLSFlash.png",
        "PictureSize": "%d,%d" % tuple(VLS_FLASH_PICTURE),
        "Start": "0", "LoopStart": "0",
        "LoopEnd": str(VLS_FLASH_FRAMES), "End": str(VLS_FLASH_FRAMES),
        "LoopCount": "1", "Rate": "300",
    },
    "T055VLSSmoke": {
        "Picture": "T055VLSSmoke.png",
        "PictureSize": "%d,%d" % tuple(VLS_SMOKE_PICTURE),
        "Start": "0", "LoopStart": "0",
        "LoopEnd": str(VLS_SMOKE_FRAMES), "End": str(VLS_SMOKE_FRAMES),
        "LoopCount": "1", "Rate": "180",
    },
}
OWNER_COUNTRIES = ["British", "French", "Germans", "Americans", "Alliance", "Russians",
                   "Confederation", "Africans", "Arabs", "YuriCountry"]


def validate_ini(mod_dir):
    mod_path = os.path.join(mod_dir, "mod.ini")
    require(os.path.getsize(mod_path) <= MOD_INI_LIMIT, "mod.ini exceeds 64 KiB")
    mod, _ = ini_sections(mod_path)
    require_key(mod["mod"], "Name", "Type 055 Destroyer", "mod.ini [Mod]")
    require_key(mod["mod"], "Version", "1.0", "mod.ini [Mod]")
    require_key(mod["mod"], "Author", "VERA20K contributors", "mod.ini [Mod]")
    require(mod["mod"]["keys"].get("about"), "mod.ini [Mod] About missing")
    require_key(mod["files"], "Rules", "t055-rules.ini", "mod.ini [Files]")
    require_key(mod["files"], "Art", "t055-art.ini", "mod.ini [Files]")
    require_key(mod["extensions"], "Ares", "yes", "mod.ini [Extensions]")
    for name in ("Rules", "Art"):
        target = mod["files"]["keys"][name.lower()]
        require(os.path.isfile(os.path.join(mod_dir, target)), "mod.ini [Files] %s=%s does not exist" % (name, target))

    rules_root, _ = ini_sections(os.path.join(mod_dir, "t055-rules.ini"))
    require("$include" in rules_root, "t055-rules.ini needs a [$Include] section")
    inc = rules_root["$include"]
    require([inc["keys"].get("1"), inc["keys"].get("2")] == ["rulesmd.ini", "t055-data.ini"],
            "t055-rules.ini must include rulesmd.ini then t055-data.ini")
    require(inc["order"] == ["1", "2"], "t055-rules.ini include order must be 1 then 2")
    art_root, _ = ini_sections(os.path.join(mod_dir, "t055-art.ini"))
    require("$include" in art_root, "t055-art.ini needs a [$Include] section")
    ainc = art_root["$include"]
    require([ainc["keys"].get("1"), ainc["keys"].get("2")] == ["artmd.ini", "t055-graphics.ini"],
            "t055-art.ini must include artmd.ini then t055-graphics.ini")
    require(ainc["order"] == ["1", "2"], "t055-art.ini include order must be 1 then 2")

    data, _ = ini_sections(os.path.join(mod_dir, "t055-data.ini"))
    require("vehicletypes" in data, "t055-data.ini lacks [VehicleTypes]")
    require(data["vehicletypes"]["keys"].get("type055") == "T055", "[VehicleTypes] must register Type055=T055")
    require("warheads" in data, "t055-data.ini lacks [Warheads]")
    for wh in ("T055HE", "T055VLSWH"):
        require(any(v.upper() == wh for v in data["warheads"]["keys"].values()),
                "[Warheads] must register %s" % wh)
    require("animations" in data, "t055-data.ini lacks [Animations]")
    for key, expected in EXPECTED_ANIMATIONS.items():
        require_key(data["animations"], key, expected, "t055-data.ini [Animations]")

    require("t055" in data, "t055-data.ini lacks [T055]")
    unit = data["t055"]
    for key, expected in EXPECTED_T055.items():
        require_key(unit, key, expected, "[T055]")
    # TurretCount>0 switches TechnoType to indexed gunner turrets: Primary/
    # Secondary are then ignored (only Weapon1/Weapon2 are read) and weapon
    # selection is target-independent (slot 0 always). A single rotating gun
    # with Primary/Secondary must therefore leave TurretCount unset/zero.
    require("turretcount" not in unit["keys"], "[T055] must not set TurretCount (it would disable Primary/Secondary selection)")
    owners = [o.strip() for o in unit["keys"]["owner"].split(",") if o.strip()]
    for country in OWNER_COUNTRIES:
        require(country in owners, "[T055] Owner is missing %s" % country)
    require(len(owners) == len(OWNER_COUNTRIES), "[T055] Owner should list exactly the 10 skirmish countries")

    weapon_names = [unit["keys"][k.lower()] for k in ("Primary", "Secondary", "ElitePrimary", "EliteSecondary")]
    for weapon_name in weapon_names:
        require(weapon_name.lower() in data, "weapon section [%s] is missing" % weapon_name)
    for weapon_name, expected in EXPECTED_WEAPONS.items():
        section = data[weapon_name.lower()]
        for key, value in expected.items():
            require_key(section, key, value, "[%s]" % weapon_name)
        projectile = section["keys"]["projectile"].lower()
        warhead = section["keys"]["warhead"].lower()
        require(projectile in data, "[%s] Projectile=%s is not defined" % (weapon_name, projectile))
        require(warhead in data, "[%s] Warhead=%s is not defined" % (weapon_name, warhead))

    for projectile_name, expected in EXPECTED_PROJECTILES.items():
        section = data[projectile_name.lower()]
        for key, value in expected.items():
            require_key(section, key, value, "[%s]" % projectile_name)
    for warhead_name, expected in EXPECTED_WARHEADS.items():
        section = data[warhead_name.lower()]
        for key, value in expected.items():
            if key == "Verses":
                actual = parse_verses(section["keys"]["verses"])
                require(actual == value, "[%s] Verses=%r, expected %r" % (warhead_name, actual, value))
            else:
                require_key(section, key, value, "[%s]" % warhead_name)
    # Weapon slot references are complete; unused TC-style keys are absent.
    for forbidden in ("ammo", "spawns", "dock", "unitreload", "buildlimit", "deathweapon",
                      "primaryfireflh", "secondaryfireflh"):
        require(forbidden not in unit["keys"], "[T055] should not set %s" % forbidden)

    graphics, _ = ini_sections(os.path.join(mod_dir, "t055-graphics.ini"))
    require("t055" in graphics, "t055-graphics.ini lacks [T055]")
    art = graphics["t055"]
    for key, expected in EXPECTED_GRAPHICS.items():
        require_key(art, key, expected, "t055-graphics.ini [T055]")
    for key in ("Model", "CameoPicture"):
        require(os.path.isfile(os.path.join(mod_dir, art["keys"][key.lower()])),
                "t055-graphics.ini references missing file %s" % art["keys"][key.lower()])
    require("t055vlsart" in graphics, "t055-graphics.ini lacks [T055VLSArt]")
    missile_art = graphics["t055vlsart"]
    for key, expected in EXPECTED_MISSILE_GRAPHICS.items():
        require_key(missile_art, key, expected, "t055-graphics.ini [T055VLSArt]")
    require(os.path.isfile(os.path.join(mod_dir, missile_art["keys"]["model"])),
            "t055-graphics.ini references missing file %s" % missile_art["keys"]["model"])
    for effect_name, expected in EXPECTED_FX_GRAPHICS.items():
        require(effect_name.lower() in graphics, "t055-graphics.ini lacks [%s]" % effect_name)
        section = graphics[effect_name.lower()]
        require(
            set(section["keys"]) == {key.lower() for key in expected},
            "t055-graphics.ini [%s] keys %s, expected exactly %s" % (
                effect_name, sorted(section["keys"]), sorted(key.lower() for key in expected)),
        )
        for key, value in expected.items():
            require_key(section, key, value, "t055-graphics.ini [%s]" % effect_name)
        picture = section["keys"]["picture"]
        require(os.path.isfile(os.path.join(mod_dir, picture)),
                "t055-graphics.ini references missing file %s" % picture)

    for filename, expected in EXPECTED_STRINGS.items():
        sections, _ = ini_sections(os.path.join(mod_dir, filename))
        require("strings" in sections, "%s lacks [Strings]" % filename)
        strings = sections["strings"]["keys"]
        for label, value in expected.items():
            require(strings.get(label.lower()) == value, "%s: %s mismatch" % (filename, label))
        if filename.endswith("zh-CN.ini"):
            require(any(u"\u4e00" <= ch <= u"\u9fff" for ch in strings["name:t055"]),
                    "%s NAME:T055 must contain CJK characters" % filename)
    return art, unit


def validate_scaling(art, unit, bounds):
    ratio = MODEL_SIZE_LEPTONS / HULL_LENGTH_M  # leptons per metre
    model_size = float(art["keys"]["modelsize"])
    require(abs(model_size - MODEL_SIZE_LEPTONS) <= 0.001, "ModelSize must be %d" % MODEL_SIZE_LEPTONS)
    leptons_per_m = model_size / bounds["body"]["size"][2]
    offset = float(art["keys"]["turretoffset"])
    offset_m = offset / leptons_per_m
    require(abs(offset_m - TURRET_LENGTH_M) <= 0.05,
            "TurretOffset=%s is %.3f m at ModelSize, expected %.2f m" % (offset, offset_m, TURRET_LENGTH_M))
    p = [float(x) for x in art["keys"]["primaryfireflh"].split(",")]
    s = [float(x) for x in art["keys"]["secondaryfireflh"].split(",")]
    require(len(p) == 3 and len(s) == 3, "FLH keys must have 3 components")
    require(abs(p[0] / leptons_per_m - PRIMARY_MUZZLE_M) <= 0.25,
            "PrimaryFireFLH forward is %.2f m, expected ~%.2f m" % (p[0] / leptons_per_m, PRIMARY_MUZZLE_M))
    require(abs(p[2] / leptons_per_m - TRUNNION_HEIGHT_M) <= 0.3,
            "PrimaryFireFLH height is %.2f m, expected ~%.2f m" % (p[2] / leptons_per_m, TRUNNION_HEIGHT_M))
    require(abs(s[0] / leptons_per_m - VLS_CELL_FORWARD_M) <= 0.25,
            "SecondaryFireFLH forward is %.2f m, expected ~%.2f m (VLS block centre)" % (
                s[0] / leptons_per_m, VLS_CELL_FORWARD_M))
    require(s[0] > 0, "SecondaryFireFLH must launch forward on the hull, not aft")
    require(abs(s[1] - VLS_CELL_LATERAL_LEPTONS) <= 0.001,
            "SecondaryFireFLH lateral is %.2f leptons, expected %d (outer VLS cell column)" % (
                s[1], VLS_CELL_LATERAL_LEPTONS))
    require(abs(s[2] / leptons_per_m - VLS_CELL_HEIGHT_M) <= 0.3,
            "SecondaryFireFLH height is %.2f m, expected ~%.2f m (hatch top)" % (
                s[2] / leptons_per_m, VLS_CELL_HEIGHT_M))
    # Hull stations / turret station agreement (body bounds only; design value).
    require(abs(offset_m - 36.0) <= 0.05, "TurretOffset should place the turret at Y=-36 m")
    require(ratio > 0, "bad ratio")


def validate_launch_geometry(art, launch_keys, missile_bounds):
    """The launch cell, slowed cold launch and smaller missile fit together."""
    hatch_z = float(art["keys"]["secondaryfireflh"].split(",")[2])
    speed = float(launch_keys.get("coldlaunchspeed", "0"))
    frames = float(launch_keys.get("coldlaunchframes", "0"))
    require(speed > 0 and frames > 0, "cold launch needs positive speed and frames")
    model_size = float(launch_keys["modelsize"])
    require(abs(model_size - MISSILE_MODEL_SIZE_LEPTONS) <= 0.001,
            "missile ModelSize must be %d" % MISSILE_MODEL_SIZE_LEPTONS)
    body = missile_bounds["body"]
    length = body["size"][2]
    require(abs(length - MISSILE_BODY_LENGTH_M) <= 0.05, "missile body length changed")
    scale = model_size / length
    # The missile model's origin sits inside the body: its nozzle is the
    # negative-Z end, `rear` leptons behind the projectile coordinate.
    rear = max(0.0, -body["min"][2]) * scale
    require(hatch_z - rear < 0.0,
            "missile nozzle starts %.1f leptons above the waterline; it should hide in the hull" % (
                hatch_z - rear))
    # Origin must rise `rear` leptons from the hatch so the nozzle clears it.
    clear_ticks = int(rear / speed) + (1 if rear % speed else 0)
    require(0 < clear_ticks <= frames,
            "missile nozzle clears the hatch after %d ticks, outside ColdLaunchFrames=%d" % (
                clear_ticks, int(frames)))
    rise = speed * frames
    leptons_per_m = MODEL_SIZE_LEPTONS / HULL_LENGTH_M
    return {
        "hatch_z": hatch_z,
        "speed": speed,
        "frames": frames,
        "rear_leptons": round(rear, 2),
        "clear_ticks": clear_ticks,
        "rise_leptons": rise,
        "rise_m": round(rise / leptons_per_m, 1),
    }


def validate_fx_dir(folder):
    for name in FX_FILES:
        path = os.path.join(folder, name)
        require(os.path.isfile(path) and not os.path.islink(path), "missing effect file %s" % name)
    flash = apng_effect_checks(
        os.path.join(folder, "T055VLSFlash.png"), VLS_FLASH_PICTURE,
        VLS_FLASH_FRAMES, min_pixels=800, min_alpha=120, label="T055VLSFlash.png")
    smoke = apng_effect_checks(
        os.path.join(folder, "T055VLSSmoke.png"), VLS_SMOKE_PICTURE,
        VLS_SMOKE_FRAMES, min_pixels=100, min_alpha=120, label="T055VLSSmoke.png")
    return {"T055VLSFlash.png": flash, "T055VLSSmoke.png": smoke}


# ---------------------------------------------------------------------------
# Art folder checks
# ---------------------------------------------------------------------------
def check_mask(path):
    data = open(path, "rb").read()
    png = decode_png(data)
    require((png["width"], png["height"]) == (512, 512),
            "T055.mask.png must be 512x512, got %dx%d" % (png["width"], png["height"]))
    raw = png["data"]
    red = green = none = 0
    for i in range(0, len(raw), 4):
        r, g, b, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
        require(a == 255, "mask alpha must be 255")
        require(b == 0, "mask blue must be 0")
        if (r, g) == (255, 0):
            red += 1
        elif (r, g) == (0, 255):
            green += 1
        elif (r, g) == (0, 0):
            none += 1
        else:
            raise ValidationError("mask pixel (%d,%d,%d) is not red/green/clear" % (r, g, b))
    require(red >= 200, "mask has too few house-colour pixels (%d)" % red)
    require(green >= 50, "mask has too few unlit pixels (%d)" % green)
    return {"red": red, "green": green, "clear": none, "bytes": len(data)}


def check_cameo(path):
    data = open(path, "rb").read()
    png = decode_png(data)
    require((png["width"], png["height"]) == (120, 96),
            "T055ICON.png must be 120x96 (2x 60x48), got %dx%d" % (png["width"], png["height"]))
    raw = png["data"]
    opaque = 0
    total = 120 * 96
    luma_sum = 0.0
    luma_sq = 0.0
    label_pixels = 0
    for i in range(0, len(raw), 4):
        r, g, b, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
        if a == 255:
            opaque += 1
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        luma_sum += luma
        luma_sq += luma * luma
        if (r, g, b) == (255, 236, 150):
            label_pixels += 1
    require(opaque == total, "cameo canvas must be fully opaque (%d/%d)" % (opaque, total))
    mean = luma_sum / total
    std = (luma_sq / total - mean * mean) ** 0.5
    require(std >= 18.0, "cameo looks blank/flat (luma std %.1f)" % std)
    require(label_pixels >= 60, "cameo is missing the 055 label pixels (%d)" % label_pixels)
    return {"bytes": len(data), "luma_std": round(std, 2), "label_pixels": label_pixels}


def missile_glb_checks(path):
    size = os.path.getsize(path)
    require(size <= GLB_BUDGET, "T055VLSMissile.glb exceeds the 1.5 MiB design budget")
    gltf, bin_chunk, _raw = parse_glb(path)
    require(gltf.get("asset", {}).get("version") == "2.0", "missile asset.version must be 2.0")
    require(not gltf.get("extensionsRequired"), "missile GLB must not require extensions")
    for ext in FORBIDDEN_EXTENSIONS:
        require(ext not in gltf.get("extensionsUsed", []), "forbidden extension in missile GLB: %s" % ext)
    nodes = gltf.get("nodes", [])
    require(len(nodes) == 1 and nodes[0].get("name") == "body",
            "missile GLB must contain only the body node")
    for field in ("translation", "rotation", "scale", "matrix"):
        require(field not in nodes[0], "missile body must keep identity transform")
    require(len(gltf.get("materials", [])) == 1, "missile GLB must have one material")
    pbr = gltf["materials"][0].get("pbrMetallicRoughness", {})
    require("baseColorTexture" in pbr, "missile material has no baseColorTexture")
    images = gltf.get("images", [])
    require(len(images) == 1 and images[0].get("mimeType") == "image/png",
            "missile GLB must embed one PNG atlas")
    view = gltf["bufferViews"][images[0]["bufferView"]]
    start = int(view.get("byteOffset", 0))
    png = png_header(bin_chunk[start:start + int(view["byteLength"])])
    require((png["width"], png["height"]) == (128, 128),
            "missile atlas must be 128x128, found %dx%d" % (png["width"], png["height"]))
    triangles = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            require(prim.get("mode", 4) == 4, "missile primitive must be triangles")
            attrs = prim.get("attributes", {})
            for needed in ("POSITION", "NORMAL", "TEXCOORD_0"):
                require(needed in attrs, "missile primitive lacks %s" % needed)
            triangles += int(gltf["accessors"][prim["indices"]]["count"]) // 3
    require(100 <= triangles <= 10000, "missile triangle count %d outside 100..10000" % triangles)
    bounds = glb_bounds(path)
    require("body" in bounds, "missile GLB lacks body bounds")
    body = bounds["body"]
    require(abs(body["size"][2] - 5.28) <= 0.05,
            "missile body length %.3f m, expected 5.28 m" % body["size"][2])
    require(abs(body["size"][0] - 1.38) <= 0.05 and abs(body["size"][1] - 1.38) <= 0.05,
            "missile fin span %.3f x %.3f m, expected 1.38 x 1.38 m" % (body["size"][0], body["size"][1]))
    return {"bytes": size, "triangles": triangles, "length_m": round(body["size"][2], 3)}


def missile_mask_checks(path):
    data = open(path, "rb").read()
    png = decode_png(data)
    require((png["width"], png["height"]) == (128, 128),
            "T055VLSMissile.mask.png must be 128x128, got %dx%d" % (png["width"], png["height"]))
    raw = png["data"]
    unlit = lit = 0
    for i in range(0, len(raw), 4):
        r, g, b, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
        require(a == 255 and r == 0 and b == 0, "missile mask must be RGBA with red/blue zero")
        if g == 255:
            unlit += 1
        elif g == 0:
            lit += 1
        else:
            raise ValidationError("missile mask green must be 0 or 255")
    require(unlit >= 1000 and lit >= 1000, "missile mask lacks lit/unlit tile pixels")
    return {"bytes": len(data), "unlit": unlit, "lit": lit}


def validate_art_dir(folder):
    for name in ART_FILES:
        path = os.path.join(folder, name)
        require(os.path.isfile(path) and not os.path.islink(path), "missing art file %s" % name)
    glb = glb_checks(os.path.join(folder, "T055.glb"))
    mask = check_mask(os.path.join(folder, "T055.mask.png"))
    cameo = check_cameo(os.path.join(folder, "T055ICON.png"))
    fx = validate_fx_dir(folder)
    return glb, mask, cameo, fx


def file_sha256(path):
    return sha256(open(path, "rb").read()).hexdigest()


def validate_mod(folder, compare=None):
    if compare:
        glb, mask, cameo, fx = validate_art_dir(folder)
        print("GLB: %s" % json.dumps(glb, sort_keys=True))
        print("mask: %s" % json.dumps(mask, sort_keys=True))
        print("cameo: %s" % json.dumps(cameo, sort_keys=True))
        print("fx: %s" % json.dumps(fx, sort_keys=True))
        for name in ART_FILES + FX_FILES:
            a = file_sha256(os.path.join(folder, name))
            b = file_sha256(os.path.join(compare, name))
            print("sha256 %s %s %s" % (name, a, "MATCH" if a == b else "DIFFERENT from %s" % b))
            require(a == b, "%s differs between %s and %s (non-deterministic build)" % (name, folder, compare))
        print("OK: regenerated art is byte-identical to %s" % compare)
        return

    for name in RUNTIME_FILES:
        path = os.path.join(folder, name)
        require(os.path.isfile(path) and not os.path.islink(path), "missing runtime file %s" % name)
    require(os.path.getsize(os.path.join(folder, "T055.glb")) <= GLB_BUDGET, "GLB exceeds 1.5 MiB")
    art, unit = validate_ini(folder)
    bounds = glb_bounds(os.path.join(folder, "T055.glb"))
    validate_scaling(art, unit, bounds)
    glb, mask, cameo, fx = validate_art_dir(folder)
    missile = missile_glb_checks(os.path.join(folder, "T055VLSMissile.glb"))
    missile_mask = missile_mask_checks(os.path.join(folder, "T055VLSMissile.mask.png"))
    graphics, _ = ini_sections(os.path.join(folder, "t055-graphics.ini"))
    missile_art = graphics["t055vlsart"]
    projectile_section = ini_sections(os.path.join(folder, "t055-data.ini"))[0]["t055vlsmissile"]["keys"]
    launch_art = dict(missile_art["keys"])
    launch_art.update({k: v for k, v in projectile_section.items()
                       if k in ("coldlaunchspeed", "coldlaunchframes")})
    launch = validate_launch_geometry(art, launch_art, glb_bounds(os.path.join(folder, "T055VLSMissile.glb")))
    print("INI: [T055], weapon/projectile/warhead and custom [Animations] sections resolve")
    print("scaling: ModelSize=820 TurretOffset=164 FLH=36,0,61 / 98,17,54 consistent with 180.0 m body")
    print("GLB: %s" % json.dumps(glb, sort_keys=True))
    print("mask: %s" % json.dumps(mask, sort_keys=True))
    print("cameo: %s" % json.dumps(cameo, sort_keys=True))
    print("missile GLB: %s" % json.dumps(missile, sort_keys=True))
    print("missile mask: %s" % json.dumps(missile_mask, sort_keys=True))
    print("fx: %s" % json.dumps(fx, sort_keys=True))
    print("launch: %s" % json.dumps(launch, sort_keys=True))
    for name in RUNTIME_FILES:
        path = os.path.join(folder, name)
        print("  %-20s %8d bytes  sha256 %s" % (name, os.path.getsize(path), file_sha256(path)[:16]))
    print("OK: %s passed all static checks" % folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="mod folder (or art-only folder with --compare)")
    parser.add_argument("--compare", metavar="REFERENCE", help="reference folder for deterministic art comparison")
    args = parser.parse_args(argv)
    try:
        validate_mod(os.path.abspath(args.folder), os.path.abspath(args.compare) if args.compare else None)
    except ValidationError as error:
        print("FAIL: %s" % error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

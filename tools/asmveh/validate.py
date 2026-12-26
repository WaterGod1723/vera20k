"""Pure-stdlib validator for the ASMVEH anti-ship missile vehicle mod.

Usage:
    python tools/asmveh/validate.py data/Mods/ASMVEH
    python tools/asmveh/validate.py .agents/type055/scratch/asmveh-art-b --compare data/Mods/ASMVEH

With --compare the folder may hold only the generated art files; it validates
them and reports whether ASMVEH.glb, ASMVEH.mask.png and ASMVEHICON.png are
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
    "rules.ini",
    "art.ini",
    "asm-rules.ini",
    "asm-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "ASMVEH.glb",
    "ASMVEH.mask.png",
    "ASMVEHICON.png",
    "ASMMissile.glb",
    "ASMMissile.mask.png",
]
ART_FILES = ["ASMVEH.glb", "ASMVEH.mask.png", "ASMVEHICON.png"]

MOD_INI_LIMIT = 64 * 1024
GLB_BUDGET = 1536 * 1024          # 1.5 MiB design budget
GLB_ENGINE_CAP = 64 * 1024 * 1024
MODEL_SIZE_LEPTONS = 380
BODY_LENGTH_M = 12.0
BODY_WIDTH_M = 2.9
BODY_HEIGHT_M = 5.6
PRIMARY_FLH = (35, 0, 165)
FORWARD_OFFSET_M = 1.1            # 35 leptons / (380 / 12) = 1.105 m
MUZZLE_HEIGHT_M = 5.2             # 165 leptons / (380 / 12) = 5.21 m
TRI_MIN, TRI_MAX = 2500, 5000
VERT_BUDGET = 15000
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

    return {
        "gltf": gltf, "bin": bin_chunk, "raw": raw, "nodes": nodes, "meshes": meshes,
        "accessors": accessors, "parents": parents, "subtree": subtree, "world": world_matrix,
    }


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
    for key in ("body", "shadow"):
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
    require(not gltf.get("animations"), "model ships no animations")
    require(len(nodes) <= 1024, "too many nodes")

    lower_names = {}
    for index, node in enumerate(nodes):
        name = node.get("name", "")
        require(".001" not in name, "unexpected duplicate suffix in node name %r" % name)
        lower_names.setdefault(name.lower(), []).append(index)
    for key in ("body", "shadow"):
        found = lower_names.get(key, [])
        require(len(found) == 1, "expected exactly one node named %r, found %d" % (key, len(found)))
        require(nodes[found[0]].get("name") == key, "node %r must be spelled exactly %r" % (key, key))
    for absent in ("turret", "barrel"):
        require(not lower_names.get(absent), "Turret=no model must not carry a %r node" % absent)
    require(len(nodes) == 2, "expected exactly the body and shadow nodes, found %d" % len(nodes))
    top = [lower_names[key][0] for key in ("body", "shadow")]
    for parent, node in enumerate(nodes):
        for child in node.get("children", []):
            require(child not in top, "node %r must not be a child of another node" % nodes[child].get("name"))
    for key in ("body", "shadow"):
        require("mesh" in nodes[lower_names[key][0]], "node %r has no mesh" % key)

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
    png_bytes_data = bin_chunk[start:start + int(view["byteLength"])]
    png = png_header(png_bytes_data)
    require(png["width"] == 512 and png["height"] == 512,
            "atlas must be 512x512, found %dx%d" % (png["width"], png["height"]))
    require(png["width"] <= 4096 and png["height"] <= 4096, "atlas side exceeds 4096")
    require(png["width"] * png["height"] <= 32 * 1024 * 1024, "atlas exceeds 32M decoded pixels")

    total_vertices = 0
    total_indices = 0
    total_triangles = 0
    for mesh in info["meshes"]:
        for prim in mesh.get("primitives", []):
            require(prim.get("mode", 4) == 4, "primitive mode must be 4 (triangle list)")
            attrs = prim.get("attributes", {})
            for needed in ("POSITION", "NORMAL", "TEXCOORD_0"):
                require(needed in attrs, "primitive lacks %s" % needed)
            if "indices" in prim:
                idx_count = int(info["accessors"][prim["indices"]]["count"])
                total_indices += idx_count
                total_triangles += idx_count // 3
            else:
                idx_count = int(info["accessors"][attrs["POSITION"]]["count"])
                total_indices += idx_count
                total_triangles += idx_count // 3
            total_vertices += int(info["accessors"][attrs["POSITION"]]["count"])
    require(total_vertices <= 1048576, "vertex count exceeds engine cap")
    require(total_indices <= 3145728, "index count exceeds engine cap")
    require(TRI_MIN <= total_triangles <= TRI_MAX,
            "triangle count %d outside budget %d..%d" % (total_triangles, TRI_MIN, TRI_MAX))
    require(total_vertices <= VERT_BUDGET,
            "vertex count %d exceeds %d budget" % (total_vertices, VERT_BUDGET))

    for key in ("body", "shadow"):
        node = nodes[lower_names[key][0]]
        for field in ("translation", "rotation", "scale", "matrix"):
            require(field not in node, "node %r must keep identity transform (has %s)" % (key, field))

    body = _node_bounds(info, lower_names["body"][0])
    shadow = _node_bounds(info, lower_names["shadow"][0])
    # glTF: +Y up, +Z forward. Body length along Z = 12.0 m, width X = 2.9 m.
    require(abs(body["size"][2] - BODY_LENGTH_M) <= 0.15,
            "body length along +Z is %.3f, expected %.1f" % (body["size"][2], BODY_LENGTH_M))
    require(abs(body["size"][0] - BODY_WIDTH_M) <= 0.10,
            "body width along X is %.3f, expected %.1f" % (body["size"][0], BODY_WIDTH_M))
    require(abs(body["min"][1]) <= 0.10, "body min Y is %.3f, expected ~0" % body["min"][1])
    require(BODY_HEIGHT_M - 0.25 <= body["max"][1] <= BODY_HEIGHT_M + 0.20,
            "body max Y is %.3f, expected ~%.1f" % (body["max"][1], BODY_HEIGHT_M))
    require(abs(body["max"][2] - BODY_LENGTH_M / 2.0) <= 0.15
            and abs(body["min"][2] + BODY_LENGTH_M / 2.0) <= 0.15,
            "body must span glTF Z -6..+6 (forward at +Z), got %.2f..%.2f"
            % (body["min"][2], body["max"][2]))
    require(abs(body["center"][0]) <= 0.05, "body must be centred on X=0")
    require(shadow["max"][1] - shadow["min"][1] <= 0.2, "shadow planform must be flat")
    require(shadow["size"][0] <= BODY_WIDTH_M + 0.1 and shadow["size"][2] <= BODY_LENGTH_M + 0.2,
            "shadow planform exceeds the body footprint")
    require(shadow["min"][1] >= -0.05, "shadow must sit at or above ground")

    return {
        "bytes": size,
        "triangles": total_triangles,
        "vertices": total_vertices,
        "nodes": [n.get("name") for n in nodes],
        "body_size": [round(v, 2) for v in body["size"]],
        "body_y": [round(body["min"][1], 2), round(body["max"][1], 2)],
        "atlas": [png["width"], png["height"]],
    }


# ---------------------------------------------------------------------------
# INI
# ---------------------------------------------------------------------------
def parse_ini_text(text, name, forbid_semicolon=False):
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
    require(not data.startswith(b"\xef\xbb\xbf"), "%s must be UTF-8 without BOM" % name)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValidationError("%s is not valid UTF-8: %s" % (name, error))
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


EXPECTED_UNIT = {
    "UIName": "NAME:ASMVEH",
    "Name": "Coastal Anti-Ship Missile Vehicle",
    "Prerequisite": "GAWEAP,GATECH",
    "Prerequisite.Lists": "2",
    "Prerequisite.List1": "NAWEAP,NATECH",
    "Prerequisite.List2": "YAWEAP,YATECH",
    "Owner": "British,French,Germans,Americans,Alliance,Russians,Confederation,Africans,Arabs,YuriCountry",
    "Category": "AFV",
    "Strength": "320",
    "Armor": "light",
    "TechLevel": "8",
    "Sight": "8",
    "Speed": "6",
    "SpeedType": "Wheel",
    "Locomotor": "{4A582741-9839-11d1-B709-00A024DDAFD1}",
    "MovementZone": "Normal",
    "ROT": "5",
    "Cost": "1400",
    "Soylent": "700",
    "Points": "40",
    "Turret": "no",
    "Primary": "ASMLauncher",
    "ElitePrimary": "ASMLauncherE",
    "PrimaryFireFLH": "35,0,165",
    "Trainable": "yes",
    "VeteranAbilities": "STRONGER,FIREPOWER,ROF,SIGHT",
    "EliteAbilities": "SELF_HEAL,FIREPOWER,FASTER,STRONGER",
    "Crusher": "yes",
    "Bunkerable": "no",
    "CrateGoodie": "no",
    "AllowedToStartInMultiplayer": "no",
    "IsSelectableCombatant": "yes",
    "ThreatPosed": "35",
    "Size": "3",
    "Explosion": "TWLT070,S_BANG48,S_BRNL58,S_CLSN58,S_TUMU60",
    "MaxDebris": "6",
    "MinDebris": "3",
    "DamageParticleSystems": "SparkSys,SmallGreySSys",
    "VoiceSelect": "GenAllVehicleSelect",
    "VoiceMove": "GenAllVehicleMove",
    "DieSound": "GenVehicleDie",
}
EXPECTED_WEAPONS = {
    "ASMLauncher": {"Damage": "300", "ROF": "180", "Range": "13", "Projectile": "ASMMissile",
                    "Speed": "70", "Warhead": "ASMWH", "Anim": "GUNFIRE"},
    "ASMLauncherE": {"Damage": "400", "ROF": "150", "Range": "13", "Projectile": "ASMMissile",
                     "Speed": "70", "Warhead": "ASMWH", "Anim": "GUNFIRE"},
}
EXPECTED_PROJECTILES = {
    "ASMMissile": {"Image": "ASMMissileArt", "AA": "no", "AG": "yes", "Arm": "2", "Proximity": "no",
                   "ROT": "20", "Ranged": "yes", "Shadow": "no", "ColdLaunch": "yes",
                   "ColdLaunchSpeed": "32", "ColdLaunchFrames": "36", "CourseLockDuration": "20",
                   "Acceleration": "2", "SubjectToCliffs": "no",
                   "SubjectToElevation": "no", "SubjectToWalls": "no"},
}
EXPECTED_WARHEADS = {
    "ASMWH": {"Wall": "yes", "Wood": "yes", "CellSpread": "1", "PercentAtMax": "0.25",
              "Verses": [5, 15, 30, 60, 85, 110, 85, 75, 65, 100, 100]},
}
TOOLTIP_EN = (
    "Road-mobile land-based anti-ship missile launcher. Cold-launched missiles outrange "
    "surface ships and hit land targets hard, but it has light armour and no anti-air or close defence."
)
TOOLTIP_ZH = (
    "轮式路基反舰导弹发射车。冷发射反舰导弹射程超过水面舰艇，对陆上目标威力强大，"
    "但装甲薄弱，缺乏对空与近战自卫火力。"
)
EXPECTED_STRINGS = {
    "strings.ini": {
        "NAME:ASMVEH": "Coastal Anti-Ship Missile Vehicle",
        "STT:ASMVEH": TOOLTIP_EN,
    },
    "strings.zh-CN.ini": {
        "NAME:ASMVEH": "路基反舰导弹车",
        "STT:ASMVEH": TOOLTIP_ZH,
    },
}
EXPECTED_MOD_NAME = "Coastal Anti-Ship Missile Vehicle"
EXPECTED_GRAPHICS = {
    "Voxel": "yes",
    "Remapable": "yes",
    "Model": "ASMVEH.glb",
    "ModelSize": "380",
    "PrimaryFireFLH": "35,0,165",
    "CameoPicture": "ASMVEHICON.png",
}
EXPECTED_MISSILE_GRAPHICS = {
    "Voxel": "yes",
    "Model": "ASMMissile.glb",
    "ModelSize": "240",
    "UseLineTrail": "yes",
    "LineTrailColor": "255,128,24",
    "LineTrailColorDecrement": "18",
    "Trailer": "DURASMOKE",
    "SpawnDelay": "2",
}
OWNER_COUNTRIES = ["British", "French", "Germans", "Americans", "Alliance", "Russians",
                   "Confederation", "Africans", "Arabs", "YuriCountry"]
FORBIDDEN_UNIT_KEYS = (
    "secondary", "elitesecondary", "sensorssight", "secondarytargets", "turretcount",
    "turretspins", "naval", "underwater", "ammo", "spawns", "dock", "unitreload",
    "buildlimit", "deathweapon",
)


def validate_ini(mod_dir):
    mod_path = os.path.join(mod_dir, "mod.ini")
    require(os.path.getsize(mod_path) <= MOD_INI_LIMIT, "mod.ini exceeds 64 KiB")
    mod, _ = ini_sections(mod_path)
    require_key(mod["mod"], "Name", EXPECTED_MOD_NAME, "mod.ini [Mod]")
    require_key(mod["mod"], "Version", "1.0", "mod.ini [Mod]")
    require_key(mod["mod"], "Author", "VERA20K contributors", "mod.ini [Mod]")
    about = mod["mod"]["keys"].get("about")
    require(about and "anti-ship" in about.lower() and "Ares" not in about,
            "mod.ini [Mod] About missing or off-topic")
    require_key(mod["files"], "Rules", "rules.ini", "mod.ini [Files]")
    require_key(mod["files"], "Art", "art.ini", "mod.ini [Files]")
    require_key(mod["extensions"], "Ares", "yes", "mod.ini [Extensions]")
    require("Kratos" not in mod["extensions"]["keys"] and "Phobos" not in mod["extensions"]["keys"],
            "mod.ini should only require Ares")
    for name in ("Rules", "Art"):
        target = mod["files"]["keys"][name.lower()]
        require(os.path.isfile(os.path.join(mod_dir, target)),
                "mod.ini [Files] %s=%s does not exist" % (name, target))

    rules_root, _ = ini_sections(os.path.join(mod_dir, "rules.ini"))
    require("$include" in rules_root, "rules.ini needs a [$Include] section")
    inc = rules_root["$include"]
    require([inc["keys"].get("1"), inc["keys"].get("2")] == ["rulesmd.ini", "asm-rules.ini"],
            "rules.ini must include rulesmd.ini then asm-rules.ini")
    require(inc["order"] == ["1", "2"], "rules.ini include order must be 1 then 2")
    art_root, _ = ini_sections(os.path.join(mod_dir, "art.ini"))
    require("$include" in art_root, "art.ini needs a [$Include] section")
    ainc = art_root["$include"]
    require([ainc["keys"].get("1"), ainc["keys"].get("2")] == ["artmd.ini", "asm-art.ini"],
            "art.ini must include artmd.ini then asm-art.ini")
    require(ainc["order"] == ["1", "2"], "art.ini include order must be 1 then 2")

    data, _ = ini_sections(os.path.join(mod_dir, "asm-rules.ini"))
    require("vehicletypes" in data, "asm-rules.ini lacks [VehicleTypes]")
    require(data["vehicletypes"]["keys"].get("asmveh") == "ASMVEH",
            "[VehicleTypes] must register ASMVEH=ASMVEH")
    require("warheads" in data, "asm-rules.ini lacks [Warheads]")
    require(any(v.upper() == "ASMWH" for v in data["warheads"]["keys"].values()),
            "[Warheads] must register ASMWH")
    # The retail format resolves projectiles by section reference, so a
    # [ProjectileTypes] registry is not required; if present it must be valid.
    if "projectiletypes" in data:
        require(any(v.upper() == "ASMMISSILE" for v in data["projectiletypes"]["keys"].values()),
                "[ProjectileTypes], when present, must register ASMMissile")

    require("asmveh" in data, "asm-rules.ini lacks [ASMVEH]")
    unit = data["asmveh"]
    for key, expected in EXPECTED_UNIT.items():
        if key == "Locomotor":
            actual = unit["keys"].get("locomotor", "")
            require(actual.lower() == expected.lower(),
                    "[ASMVEH] Locomotor=%r, expected %r" % (actual, expected))
        else:
            require_key(unit, key, expected, "[ASMVEH]")
    for forbidden in FORBIDDEN_UNIT_KEYS:
        require(forbidden not in unit["keys"],
                "[ASMVEH] must not set %s (land-only single-weapon design)" % forbidden)
    require("burstdelay0" not in unit["keys"],
            "[ASMVEH] must not set BurstDelay0 (Burst=1 makes it dead data)")
    owners = [o.strip() for o in unit["keys"]["owner"].split(",") if o.strip()]
    for country in OWNER_COUNTRIES:
        require(country in owners, "[ASMVEH] Owner is missing %s" % country)
    require(len(owners) == len(OWNER_COUNTRIES),
            "[ASMVEH] Owner should list exactly the 10 skirmish countries")

    for weapon_name in ("ASMLauncher", "ASMLauncherE"):
        require(weapon_name.lower() in data, "weapon section [%s] is missing" % weapon_name)
    for weapon_name, expected in EXPECTED_WEAPONS.items():
        section = data[weapon_name.lower()]
        for key, value in expected.items():
            require_key(section, key, value, "[%s]" % weapon_name)
        projectile = section["keys"]["projectile"].lower()
        warhead = section["keys"]["warhead"].lower()
        require(projectile in data, "[%s] Projectile=%s is not defined" % (weapon_name, projectile))
        require(warhead in data, "[%s] Warhead=%s is not defined" % (weapon_name, warhead))
    for orphan in ("T055Gun", "T055VLS", "T055Shell", "T055VLSMissile", "T055HE", "T055VLSWH"):
        require(orphan.lower() not in data, "asm-rules.ini must not depend on Type055 section %s" % orphan)

    for projectile_name, expected in EXPECTED_PROJECTILES.items():
        require(projectile_name.lower() in data, "projectile section [%s] is missing" % projectile_name)
        section = data[projectile_name.lower()]
        for key, value in expected.items():
            require_key(section, key, value, "[%s]" % projectile_name)
    for warhead_name, expected in EXPECTED_WARHEADS.items():
        require(warhead_name.lower() in data, "warhead section [%s] is missing" % warhead_name)
        section = data[warhead_name.lower()]
        for key, value in expected.items():
            if key == "Verses":
                actual = parse_verses(section["keys"]["verses"])
                require(actual == value, "[%s] Verses=%r, expected %r" % (warhead_name, actual, value))
            else:
                require_key(section, key, value, "[%s]" % warhead_name)

    graphics, _ = ini_sections(os.path.join(mod_dir, "asm-art.ini"))
    require("asmveh" in graphics, "asm-art.ini lacks [ASMVEH]")
    art = graphics["asmveh"]
    for key, expected in EXPECTED_GRAPHICS.items():
        require_key(art, key, expected, "asm-art.ini [ASMVEH]")
    require("turretoffset" not in art["keys"],
            "asm-art.ini [ASMVEH] must not set TurretOffset (Turret=no)")
    for key in ("Model", "CameoPicture"):
        require(os.path.isfile(os.path.join(mod_dir, art["keys"][key.lower()])),
                "asm-art.ini references missing file %s" % art["keys"][key.lower()])
    require("asmmissileart" in graphics, "asm-art.ini lacks [ASMMissileArt]")
    missile_art = graphics["asmmissileart"]
    for key, expected in EXPECTED_MISSILE_GRAPHICS.items():
        require_key(missile_art, key, expected, "asm-art.ini [ASMMissileArt]")
    require(os.path.isfile(os.path.join(mod_dir, missile_art["keys"]["model"])),
            "asm-art.ini references missing file %s" % missile_art["keys"]["model"])

    for filename, expected in EXPECTED_STRINGS.items():
        path = os.path.join(mod_dir, filename)
        raw = open(path, "rb").read()
        require(not raw.startswith(b"\xef\xbb\xbf"), "%s must be UTF-8 without BOM" % filename)
        sections, _ = ini_sections(path)
        require("strings" in sections, "%s lacks [Strings]" % filename)
        strings = sections["strings"]["keys"]
        for label, value in expected.items():
            require(strings.get(label.lower()) == value, "%s: %s mismatch" % (filename, label))
        if filename.endswith("zh-CN.ini"):
            require(any(u"\u4e00" <= ch <= u"\u9fff" for ch in strings["name:asmveh"]),
                    "%s NAME:ASMVEH must contain CJK characters" % filename)
            require(("NAME:ASMVEH=" + expected["NAME:ASMVEH"]).encode("utf-8") in raw,
                    "%s NAME:ASMVEH bytes are not the expected UTF-8" % filename)
            require(("STT:ASMVEH=" + expected["STT:ASMVEH"]).encode("utf-8") in raw,
                    "%s STT:ASMVEH bytes are not the expected UTF-8" % filename)
    # The checked-in scripts must also stay UTF-8 without BOM.
    repo_tools = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                              "tools", "asmveh")
    for script in ("build_art.py", "validate.py", "package.py", "README.md"):
        script_path = os.path.join(repo_tools, script)
        if os.path.isfile(script_path):
            script_raw = open(script_path, "rb").read()
            require(not script_raw.startswith(b"\xef\xbb\xbf"), "%s must be UTF-8 without BOM" % script)
            script_raw.decode("utf-8")
    return art, unit


def validate_scaling(art, unit, bounds):
    model_size = float(art["keys"]["modelsize"])
    require(abs(model_size - MODEL_SIZE_LEPTONS) <= 0.001, "ModelSize must be %d" % MODEL_SIZE_LEPTONS)
    body = bounds["body"]
    leptons_per_m = model_size / body["size"][2]
    require(abs(body["size"][2] - BODY_LENGTH_M) <= 0.15, "body is not %.1f m long" % BODY_LENGTH_M)
    require(abs(leptons_per_m - MODEL_SIZE_LEPTONS / BODY_LENGTH_M) <= 0.3,
            "leptons per metre %.3f differs from the 12 m design coupling" % leptons_per_m)
    require("turretoffset" not in art["keys"], "TurretOffset is not used on a Turret=no model")
    p = [float(x) for x in unit["keys"]["primaryfireflh"].split(",")]
    require(len(p) == 3, "PrimaryFireFLH must have 3 components")
    require(tuple(int(x) for x in p) == PRIMARY_FLH, "PrimaryFireFLH must be %r" % (PRIMARY_FLH,))
    # The engine reads PrimaryFireFLH from the retained fixed ART section
    # (`pass_techno.rs` -> `WeaponOffsets::read_pass`), so the ART copy must
    # match the design key in asm-rules.ini.
    require_key(art, "PrimaryFireFLH", "%d,%d,%d" % PRIMARY_FLH, "asm-art.ini [ASMVEH]")
    forward_m = p[0] / leptons_per_m
    lateral_m = p[1] / leptons_per_m
    height_m = p[2] / leptons_per_m
    require(abs(forward_m - FORWARD_OFFSET_M) <= 0.1,
            "PrimaryFireFLH forward is %.2f m, expected ~%.2f m" % (forward_m, FORWARD_OFFSET_M))
    require(abs(lateral_m) <= 0.01, "PrimaryFireFLH lateral must be 0")
    require(abs(height_m - MUZZLE_HEIGHT_M) <= 0.15,
            "PrimaryFireFLH height is %.2f m, expected ~%.2f m" % (height_m, MUZZLE_HEIGHT_M))
    require(height_m < body["max"][1] + 0.5,
            "PrimaryFireFLH height %.2f m sits above the model height %.2f m" % (height_m, body["max"][1]))


# ---------------------------------------------------------------------------
# Art folder checks
# ---------------------------------------------------------------------------
def check_mask(path):
    data = open(path, "rb").read()
    png = decode_png(data)
    require((png["width"], png["height"]) == (512, 512),
            "ASMVEH.mask.png must be 512x512, got %dx%d" % (png["width"], png["height"]))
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
            "ASMVEHICON.png must be 120x96 (2x 60x48), got %dx%d" % (png["width"], png["height"]))
    raw = png["data"]
    opaque = 0
    total = 120 * 96
    luma_sum = 0.0
    luma_sq = 0.0
    label_pixels = 0
    label_min_x = label_min_y = 10_000
    label_max_x = label_max_y = -1
    for index in range(total):
        i = index * 4
        r, g, b, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
        if a == 255:
            opaque += 1
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        luma_sum += luma
        luma_sq += luma * luma
        if (r, g, b) == (255, 236, 150):
            label_pixels += 1
            px, py = index % 120, index // 120
            label_min_x = min(label_min_x, px)
            label_max_x = max(label_max_x, px)
            label_min_y = min(label_min_y, py)
            label_max_y = max(label_max_y, py)
    require(opaque == total, "cameo canvas must be fully opaque (%d/%d)" % (opaque, total))
    mean = luma_sum / total
    std = (luma_sq / total - mean * mean) ** 0.5
    require(std >= 18.0, "cameo looks blank/flat (luma std %.1f)" % std)
    require(label_pixels >= 60, "cameo is missing the ASM label pixels (%d)" % label_pixels)
    require(label_max_x - label_min_x >= 24 and label_max_y - label_min_y >= 10,
            "cameo ASM label is too small")
    return {
        "bytes": len(data), "luma_std": round(std, 2), "label_pixels": label_pixels,
        "label_bbox": [label_min_x, label_min_y, label_max_x, label_max_y],
    }


def missile_glb_checks(path):
    size = os.path.getsize(path)
    require(size <= GLB_BUDGET, "ASMMissile.glb exceeds the 1.5 MiB design budget")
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
            "ASMMissile.mask.png must be 128x128, got %dx%d" % (png["width"], png["height"]))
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
    glb = glb_checks(os.path.join(folder, "ASMVEH.glb"))
    mask = check_mask(os.path.join(folder, "ASMVEH.mask.png"))
    cameo = check_cameo(os.path.join(folder, "ASMVEHICON.png"))
    return glb, mask, cameo


def file_sha256(path):
    return sha256(open(path, "rb").read()).hexdigest()


def validate_mod(folder, compare=None):
    if compare:
        glb, mask, cameo = validate_art_dir(folder)
        print("GLB: %s" % json.dumps(glb, sort_keys=True))
        print("mask: %s" % json.dumps(mask, sort_keys=True))
        print("cameo: %s" % json.dumps(cameo, sort_keys=True))
        for name in ART_FILES:
            a = file_sha256(os.path.join(folder, name))
            b = file_sha256(os.path.join(compare, name))
            print("sha256 %s %s %s" % (name, a, "MATCH" if a == b else "DIFFERENT from %s" % b))
            require(a == b, "%s differs between %s and %s (non-deterministic build)"
                    % (name, folder, compare))
        print("OK: regenerated art is byte-identical to %s" % compare)
        return

    for name in RUNTIME_FILES:
        path = os.path.join(folder, name)
        require(os.path.isfile(path) and not os.path.islink(path), "missing runtime file %s" % name)
    require(os.path.getsize(os.path.join(folder, "ASMVEH.glb")) <= GLB_BUDGET, "GLB exceeds 1.5 MiB")
    art, unit = validate_ini(folder)
    bounds = glb_bounds(os.path.join(folder, "ASMVEH.glb"))
    validate_scaling(art, unit, bounds)
    glb, mask, cameo = validate_art_dir(folder)
    missile = missile_glb_checks(os.path.join(folder, "ASMMissile.glb"))
    missile_mask = missile_mask_checks(os.path.join(folder, "ASMMissile.mask.png"))
    print("INI: [ASMVEH] and weapon/projectile/warhead sections resolve")
    print("scaling: ModelSize=380 FLH=35,0,165 consistent with 12.0 m body (Turret=no)")
    print("GLB: %s" % json.dumps(glb, sort_keys=True))
    print("mask: %s" % json.dumps(mask, sort_keys=True))
    print("cameo: %s" % json.dumps(cameo, sort_keys=True))
    print("missile GLB: %s" % json.dumps(missile, sort_keys=True))
    print("missile mask: %s" % json.dumps(missile_mask, sort_keys=True))
    for name in RUNTIME_FILES:
        path = os.path.join(folder, name)
        print("  %-20s %8d bytes  sha256 %s" % (name, os.path.getsize(path), file_sha256(path)[:16]))
    print("OK: %s passed all static checks" % folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="mod folder (or art-only folder with --compare)")
    parser.add_argument("--compare", metavar="REFERENCE",
                        help="reference folder for deterministic art comparison")
    args = parser.parse_args(argv)
    try:
        validate_mod(os.path.abspath(args.folder), os.path.abspath(args.compare) if args.compare else None)
    except ValidationError as error:
        print("FAIL: %s" % error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

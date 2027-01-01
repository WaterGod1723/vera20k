"""Validate the AWACS Command Helicopter mod with the Python standard library.

    python tools/awacs/validate.py [data/Mods/AWACS]

Checks the manifest and include roots, the unit and art sections, both string
tables, the model nodes, bounds and 64-key rotation clip, the mask and cameo
PNGs and the simulation module's container and imports. Exits non-zero on the
first failed group and prints every failed check.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_MOD = REPO / "data" / "Mods" / "AWACS"

RUNTIME_FILES = {
    "mod.ini", "rules.ini", "art.ini", "awacs-rules.ini", "awacs-art.ini",
    "strings.ini", "strings.zh-CN.ini", "AWACS.glb", "AWACS.mask.png",
    "AWACSICON.png", "rules.wasm",
}

MODEL_SIZE = 580
BODY_LENGTH_M = 16.0
CLIP_KEYS = 64
TRIANGLE_LIMIT = 20000
NODES = {"body", "shadow", "rotor_main", "rotor_tail", "radar_dome"}
ANIMATED = {"rotor_main": ("Y", 2), "rotor_tail": ("X", 4), "radar_dome": ("Y", 1)}

UNIT_KEYS = {
    "UIName": "NAME:AWACS",
    "Name": "AWACS Command Helicopter",
    "Prerequisite": "GAWEAP,GATECH",
    "Prerequisite.Lists": "2",
    "Prerequisite.List1": "NAWEAP,NATECH",
    "Prerequisite.List2": "YAWEAP,YATECH",
    "Owner": "British,French,Germans,Americans,Alliance,Russians,Confederation,Africans,Arabs,YuriCountry",
    "Category": "AirPower",
    "Strength": "240",
    "Armor": "light",
    "TechLevel": "9",
    "Sight": "12",
    "SensorsSight": "10",
    "DetectDisguise": "yes",
    "DetectDisguiseRange": "8",
    "Cost": "1500",
    "Soylent": "750",
    "JumpJet": "yes",
    "JumpjetHeight": "600",
    "BuildLimit": "1",
    "WalkRate": "1",
    "IdleRate": "1",
    "Trainable": "no",
    "IsSelectableCombatant": "no",
    "Locomotor": "{92612C46-F71F-11d1-AC9F-006008055BB5}",
    "MovementZone": "Fly",
    "SpeedType": "Hover",
}

ART_KEYS = {
    "Voxel": "yes",
    "Remapable": "yes",
    "Model": "AWACS.glb",
    "ModelSize": str(MODEL_SIZE),
    "CameoPicture": "AWACSICON.png",
}

STRINGS_EN = {
    "NAME:AWACS": "AWACS Command Helicopter",
    "STT:AWACS": "Early-warning command helicopter. Automatically directs idle combat vehicles within 10 cells against visible intruders and splits them across multiple threats. Friendly vehicles in range gain firepower and armour. Unarmed and lightly armoured; escort it with combat vehicles.",
    "NAME:ATTACK_AWACS": "Attack Command Helicopter",
    "STT:ATTACK_AWACS": "Attack command helicopter. Carries the neural attack model and directs nearby friendly combat units against enemy targets inside the attack centre. With only this helicopter selected, click the ground to set the attack centre. Unarmed and lightly armoured; escort it with combat vehicles.",
}
STRINGS_ZH = {
    "NAME:AWACS": "\u9884\u8b66\u6307\u6325\u76f4\u5347\u673a",
    "STT:AWACS": "\u9884\u8b66\u6307\u6325\u76f4\u5347\u673a\u3002\u81ea\u52a8\u8c03\u5ea610\u683c\u5185\u5f85\u547d\u7684\u4f5c\u6218\u8f66\u8f86\u8fce\u51fb\u53ef\u89c1\u7684\u5165\u4fb5\u76ee\u6807\uff0c\u9762\u5bf9\u591a\u4e2a\u5a01\u80c1\u65f6\u4f1a\u667a\u80fd\u5206\u914d\u706b\u529b\uff1b\u8303\u56f4\u5185\u7684\u5df1\u65b9\u8f66\u8f86\u83b7\u5f97\u706b\u529b\u4e0e\u88c5\u7532\u52a0\u6210\u3002\u81ea\u8eab\u6ca1\u6709\u6b66\u5668\u4e14\u88c5\u7532\u8584\u5f31\uff0c\u9700\u8981\u4f5c\u6218\u8f66\u8f86\u62a4\u822a\u3002",
    "NAME:ATTACK_AWACS": "\u653b\u51fb\u6307\u6325\u76f4\u5347\u673a",
    "STT:ATTACK_AWACS": "\u653b\u51fb\u6307\u6325\u76f4\u5347\u673a\u3002\u643a\u5e26\u653b\u51fb\u795e\u7ecf\u7f51\u7edc\u6a21\u578b\uff0c\u6307\u6325\u9644\u8fd1\u5df1\u65b9\u4f5c\u6218\u5355\u4f4d\u653b\u51fb\u6307\u5b9a\u653b\u51fb\u4e2d\u5fc3\u5185\u7684\u654c\u65b9\u76ee\u6807\uff1b\u4ec5\u9009\u4e2d\u8be5\u76f4\u5347\u673a\u65f6\u70b9\u51fb\u5730\u9762\u53ef\u6307\u5b9a\u653b\u51fb\u4e2d\u5fc3\u3002\u81ea\u8eab\u6ca1\u6709\u6b66\u5668\u4e14\u88c5\u7532\u8584\u5f31\uff0c\u9700\u8981\u4f5c\u6218\u8f66\u8f86\u62a4\u822a\u3002",
}
FORBIDDEN_UNIT_KEYS = {"Primary", "Secondary", "ElitePrimary", "EliteSecondary", "Radar"}
FORBIDDEN_ART_KEYS = {"PrimaryFireFLH", "SecondaryFireFLH"}


class CheckError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise CheckError(message)


# ---------------------------------------------------------------------- PNG
def decode_png(raw):
    """Decode an 8-bit RGB/RGBA non-interlaced PNG into a dict."""
    require(raw[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG")
    pos = 8
    chunks = []
    while pos + 8 <= len(raw):
        length, kind = struct.unpack_from(">I4s", raw, pos)
        data = raw[pos + 8:pos + 8 + length]
        require(len(data) == length, "truncated PNG chunk")
        crc = struct.unpack_from(">I", raw, pos + 8 + length)[0] if pos + 12 + length <= len(raw) else None
        require(crc == (zlib.crc32(kind + data) & 0xFFFFFFFF), "bad PNG CRC")
        chunks.append((kind, data))
        pos += 12 + length
        if kind == b"IEND":
            break
    require(chunks and chunks[0][0] == b"IHDR", "PNG has no IHDR")
    w, h, depth, color, compression, filter_method, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    require(depth == 8, "PNG bit depth is not 8")
    require(color in (2, 6), "PNG colour type must be RGB or RGBA")
    require(compression == 0 and filter_method == 0 and interlace == 0, "unsupported PNG layout")
    channels = 4 if color == 6 else 3
    idat = b"".join(data for kind, data in chunks if kind == b"IDAT")
    pixels = zlib.decompress(idat)
    stride = w * channels
    require(len(pixels) == h * (stride + 1), "PNG pixel data size mismatch")
    out = bytearray(h * stride)
    prev = bytearray(stride)
    at = 0
    for y in range(h):
        kind = pixels[at]
        line = bytearray(pixels[at + 1:at + 1 + stride])
        at += stride + 1
        if kind == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif kind == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif kind == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif kind == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        elif kind != 0:
            raise CheckError("unknown PNG filter type %d" % kind)
        out[y * stride:(y + 1) * stride] = line
        prev = line
    if channels == 3:
        rgba = bytearray(w * h * 4)
        for i in range(w * h):
            rgba[i * 4:i * 4 + 3] = out[i * 3:i * 3 + 3]
            rgba[i * 4 + 3] = 255
        out = rgba
    return {"width": w, "height": h, "channels": channels, "data": bytes(out)}


# ---------------------------------------------------------------------- GLB
def read_glb(path):
    data = Path(path).read_bytes()
    require(len(data) >= 20, "GLB too short")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    require(magic == b"glTF" and version == 2 and length == len(data), "bad GLB header")
    pos = 12
    chunks = {}
    while pos + 8 <= len(data):
        clen, ctype = struct.unpack_from("<I4s", data, pos)
        payload = data[pos + 8:pos + 8 + clen]
        require(len(payload) == clen, "truncated GLB chunk")
        chunks[ctype] = payload
        pos += 8 + clen
    require(b"JSON" in chunks and b"BIN\x00" in chunks, "GLB lacks JSON or BIN chunk")
    gltf = json.loads(chunks[b"JSON"].decode("utf-8"))
    return gltf, chunks[b"BIN\x00"]


def accessor_values(gltf, binary, index):
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    require(accessor["componentType"] == 5126, "accessor %d is not float" % index)
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    stride = view.get("byteStride") or components * 4
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    values = []
    for i in range(accessor["count"]):
        values.append(struct.unpack_from("<%df" % components, binary, offset + i * stride))
    return values


def mat_mul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def node_local(node):
    if "matrix" in node:
        m = node["matrix"]
        return [[m[c * 4 + r] for c in range(4)] for r in range(4)]
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    x, y, z, w = r
    rot = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m = [[rot[i][j] * s[j] for j in range(3)] + [t[i]] for i in range(3)]
    m.append([0.0, 0.0, 0.0, 1.0])
    return m


def mesh_positions(gltf, binary, node):
    points = []
    if "mesh" not in node:
        return points
    for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
        attr = primitive["attributes"]
        if "POSITION" in attr:
            points.extend(accessor_values(gltf, binary, attr["POSITION"]))
    return points


def world_matrices(gltf):
    nodes = gltf.get("nodes", [])
    parents = {}
    for index, node in enumerate(nodes):
        for child in node.get("children", []):
            parents[child] = index
    cache = {}

    def world(index):
        if index in cache:
            return cache[index]
        local = node_local(nodes[index])
        if index in parents:
            local = mat_mul(world(parents[index]), local)
        cache[index] = local
        return local

    return parents, world


def transform_points(points, matrix):
    out = []
    for x, y, z in points:
        out.append((
            matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z + matrix[0][3],
            matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z + matrix[1][3],
            matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z + matrix[2][3],
        ))
    return out


def bounds_of(points):
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {
        "min": [min(xs), min(ys), min(zs)],
        "max": [max(xs), max(ys), max(zs)],
        "size": [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)],
    }


def glb_bounds(path):
    gltf, binary = read_glb(path)
    nodes = gltf.get("nodes", [])
    _parents, world = world_matrices(gltf)
    everything = []
    for index, node in enumerate(nodes):
        everything.extend(transform_points(mesh_positions(gltf, binary, node), world(index)))
    result = bounds_of(everything)
    body_index = next((i for i, n in enumerate(nodes) if n.get("name") == "body"), None)
    if body_index is not None:
        body_points = []
        stack = [body_index]
        seen = set()
        while stack:
            index = stack.pop()
            if index in seen:
                continue
            seen.add(index)
            body_points.extend(transform_points(mesh_positions(gltf, binary, nodes[index]), world(index)))
            stack.extend(nodes[index].get("children", []))
        result["body"] = bounds_of(body_points)
    return result


def glb_checks(path):
    path = Path(path)
    gltf, binary = read_glb(path)
    nodes = gltf.get("nodes", [])
    names = [node.get("name") for node in nodes]
    require(sorted(n for n in names if n) == sorted(NODES), "unexpected nodes: %s" % names)
    by_name = {node.get("name"): index for index, node in enumerate(nodes)}
    parents, world = world_matrices(gltf)
    body_index = by_name["body"]
    shadow_index = by_name["shadow"]
    require(body_index not in parents and shadow_index not in parents,
            "body and shadow must be top-level nodes")
    for name in ("rotor_main", "rotor_tail", "radar_dome"):
        require(parents.get(by_name[name]) == body_index, "%s is not a child of body" % name)
    scene = gltf.get("scenes", [{}])[gltf.get("scene", 0)]
    require(sorted(scene.get("nodes", [])) == sorted([body_index, shadow_index]),
            "scene roots must be body and shadow")
    for name in ("shadow",):
        node = nodes[by_name[name]]
        require("translation" not in node and "rotation" not in node and "scale" not in node,
                "shadow must be an identity node")

    # Every node holds a mesh; count triangles.
    triangles = 0
    for node in nodes:
        require("mesh" in node, "node %s has no mesh" % node.get("name"))
        for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
            require(primitive.get("mode", 4) == 4, "non-triangle primitive")
            indices = primitive.get("indices")
            require(indices is not None, "mesh primitive has no indices")
            count = gltf["accessors"][indices]["count"]
            require(count % 3 == 0, "index count is not a multiple of 3")
            triangles += count // 3
            require("POSITION" in primitive["attributes"] and "TEXCOORD_0" in primitive["attributes"],
                    "primitive lacks POSITION or TEXCOORD_0")
            require("NORMAL" in primitive["attributes"], "primitive lacks NORMAL")
    require(triangles <= TRIANGLE_LIMIT, "too many triangles: %d" % triangles)

    # Embedded texture.
    images = gltf.get("images", [])
    require(len(images) == 1, "expected one embedded atlas image")
    require("bufferView" in images[0], "atlas image is not embedded")
    view = gltf["bufferViews"][images[0]["bufferView"]]
    require(view.get("byteLength", 0) > 1000, "atlas image is tiny")
    require("skins" not in gltf, "model must not be skinned")
    for mesh in gltf.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            require("targets" not in primitive, "model must not use morph targets")

    # Clip.
    animations = gltf.get("animations", [])
    require(len(animations) == 1, "expected exactly one animation clip")
    clip = animations[0]
    require(clip.get("name") == "body", "clip name must be body")
    require(len(clip.get("channels", [])) == len(ANIMATED), "channel count")
    seen = set()
    for channel in clip["channels"]:
        target = channel.get("target", {})
        require(target.get("path") == "rotation", "non-rotation channel")
        node_name = nodes[target["node"]]["name"]
        require(node_name in ANIMATED, "animation targets unexpected node %s" % node_name)
        require(node_name not in seen, "duplicate channel for %s" % node_name)
        seen.add(node_name)
        sampler = clip["samplers"][channel["sampler"]]
        times = accessor_values(gltf, binary, sampler["input"])
        values = accessor_values(gltf, binary, sampler["output"])
        require(len(times) == CLIP_KEYS and len(values) == CLIP_KEYS,
                "%s channel must have %d keys" % (node_name, CLIP_KEYS))
        require([t[0] for t in times] == [float(i) for i in range(CLIP_KEYS)],
                "%s key times must be 0..%d" % (node_name, CLIP_KEYS - 1))
        axis, turns = ANIMATED[node_name]
        verify_rotation(values, axis, turns, node_name)
    require(seen == set(ANIMATED), "missing animated channels")

    # Bounds and scale.
    bounds = glb_bounds(path)
    body = bounds.get("body")
    require(body is not None, "no body bounds")
    length = body["size"][2]
    require(abs(length - BODY_LENGTH_M) < 0.05, "body length %.3f != %.1f m" % (length, BODY_LENGTH_M))
    require(abs(bounds["size"][0] - 15.0) < 0.05, "rotor span %.3f != 15.0 m" % bounds["size"][0])
    require(-0.001 <= bounds["min"][1] <= 0.05, "model bottom y %.3f must sit on the ground" % bounds["min"][1])
    require(4.6 <= bounds["size"][1] <= 5.1, "model height %.3f out of range" % bounds["size"][1])

    return {
        "nodes": sorted(names),
        "triangles": triangles,
        "clip_keys": CLIP_KEYS,
        "bounds": {k: [round(v, 3) for v in vals] for k, vals in bounds["size"].items()}
        if isinstance(bounds.get("size"), dict) else [round(v, 3) for v in bounds["size"]],
        "body_length": round(length, 3),
    }


def verify_rotation(values, axis, turns, node_name):
    axis_index = {"X": 0, "Y": 1, "Z": 2}[axis]
    step = 2.0 * math.pi * turns / float(CLIP_KEYS)
    for key, quat in enumerate(values):
        x, y, z, w = quat
        half = key * step * 0.5
        expected = [0.0, 0.0, 0.0, math.cos(half)]
        expected[axis_index] = math.sin(half)
        for got, want in zip((x, y, z, w), expected):
            require(abs(got - want) < 1e-4, "%s key %d does not match %s turn" % (node_name, key, axis))
    # Seamless loop: after the last key the next step returns to the first
    # rotation (a whole number of turns). Quaternions are double covers, so
    # compare the squared dot product (q and -q are the same rotation).
    half = CLIP_KEYS * step * 0.5
    expected = [0.0, 0.0, 0.0, math.cos(half)]
    expected[axis_index] = math.sin(half)
    dot = sum(a * b for a, b in zip(values[0], expected))
    require(abs(abs(dot) - 1.0) < 1e-4, "%s does not loop seamlessly" % node_name)


# ---------------------------------------------------------------------- INI
def parse_ini(path):
    require(path.is_file(), "missing file %s" % path.name)
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    sections = {}
    section = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            sections.setdefault(section, {})
            continue
        require(section is not None, "%s: value before section: %s" % (path.name, line))
        require("=" in line, "%s: malformed line %r" % (path.name, line))
        key, value = line.split("=", 1)
        sections[section][key.strip()] = value.strip()
    return sections


def read_include_root(path):
    sections = parse_ini(path)
    require(set(sections) == {"$Include"}, "%s must contain only [$Include]" % path.name)
    entries = sections["$Include"]
    require([int(k) for k in entries] == list(range(1, len(entries) + 1)), "%s keys must be sequential" % path.name)
    return [entries[k] for k in sorted(entries, key=int)]


# ------------------------------------------------------------------- WASM
def wasm_checks(path):
    data = Path(path).read_bytes()
    require(data[:8] == b"\x00asm\x01\x00\x00\x00", "rules.wasm is not a Wasm 1.0 module")
    require(len(data) < 128 * 1024, "rules.wasm is larger than 128 KiB")
    require(b"vera:sim@1.0" in data, "rules.wasm does not import vera:sim@1.0")
    require(b"on_frame" in data, "rules.wasm does not export on_frame")
    for needle in (b"AWACS",):
        require(needle in data, "rules.wasm does not mention %s" % needle.decode())
    return {"bytes": len(data)}


# ------------------------------------------------------------------- checks
def validate_mod(folder=DEFAULT_MOD, check_runtime=True):
    folder = Path(folder)
    require(folder.is_dir(), "mod folder missing: %s" % folder)
    present = {path.name for path in folder.iterdir()}
    extra = present - RUNTIME_FILES - {"mod-files.txt"}
    require(not extra, "unexpected files in mod folder: %s" % sorted(extra))
    missing = RUNTIME_FILES - present
    require(not missing, "missing files in mod folder: %s" % sorted(missing))

    mod = parse_ini(folder / "mod.ini")
    require(mod.get("Mod", {}).get("Name") == "AWACS Command Helicopter", "mod Name")
    require(mod.get("Mod", {}).get("Version") == "1.0", "mod Version")
    require(mod.get("Files", {}).get("Rules") == "rules.ini", "mod Rules")
    require(mod.get("Files", {}).get("Art") == "art.ini", "mod Art")
    require(mod.get("Extensions", {}).get("Ares") == "yes", "mod must enable Ares")
    require(read_include_root(folder / "rules.ini") == ["rulesmd.ini", "awacs-rules.ini"], "rules.ini include")
    require(read_include_root(folder / "art.ini") == ["artmd.ini", "awacs-art.ini"], "art.ini include")

    rules = parse_ini(folder / "awacs-rules.ini")
    require(rules.get("VehicleTypes", {}).get("AWACS") == "AWACS", "VehicleTypes AWACS entry")
    require(rules.get("VehicleTypes", {}).get("ATTACK_AWACS") == "ATTACK_AWACS", "VehicleTypes ATTACK_AWACS entry")
    for type_name in ("AWACS", "ATTACK_AWACS"):
        unit = rules.get(type_name, {})
        for key, want in UNIT_KEYS.items():
            if key == "UIName":
                want = "NAME:" + type_name
            if key == "Name" and type_name == "ATTACK_AWACS":
                want = "Attack Command Helicopter"
            require(unit.get(key) == want, "%s rules %s = %r, expected %r" % (type_name, key, unit.get(key), want))
        for key in FORBIDDEN_UNIT_KEYS:
            require(key not in unit, "%s must stay unarmed/support (found %s)" % (type_name, key))
    require(len(rules) == 3, "awacs-rules.ini must define only VehicleTypes, AWACS and ATTACK_AWACS")

    art = parse_ini(folder / "awacs-art.ini")
    require(set(art) == {"AWACS", "ATTACK_AWACS"}, "awacs-art.ini sections")
    for type_name in ("AWACS", "ATTACK_AWACS"):
        art_unit = art[type_name]
        for key, want in ART_KEYS.items():
            require(art_unit.get(key) == want, "%s art %s = %r, expected %r" % (type_name, key, art_unit.get(key), want))
        for key in FORBIDDEN_ART_KEYS:
            require(key not in art_unit, "%s art must not carry %s" % (type_name, key))

    for name, expected in (("strings.ini", STRINGS_EN), ("strings.zh-CN.ini", STRINGS_ZH)):
        raw = (folder / name).read_bytes()
        require(not raw.startswith(b"\xef\xbb\xbf"), "%s must be UTF-8 without BOM" % name)
        strings = parse_ini(folder / name)
        require(strings.get("Strings") == expected, "%s contents differ" % name)

    # Mask PNG.
    mask_raw = (folder / "AWACS.mask.png").read_bytes()
    mask = decode_png(mask_raw)
    require((mask["width"], mask["height"]) == (512, 512), "mask size must be 512x512")
    require(mask["channels"] == 4 and all(mask["data"][i] == 255 for i in range(3, len(mask["data"]), 4)),
            "mask alpha must be opaque")
    red = sum(1 for i in range(0, len(mask["data"]), 4) if mask["data"][i] == 255 and mask["data"][i + 1] == 0)
    green = sum(1 for i in range(0, len(mask["data"]), 4) if mask["data"][i] == 0 and mask["data"][i + 1] == 255)
    require(red > 500 and green > 500, "mask needs both house-colour and unlit areas")

    # Cameo PNG.
    cameo_raw = (folder / "AWACSICON.png").read_bytes()
    cameo = decode_png(cameo_raw)
    require((cameo["width"], cameo["height"]) == (120, 96), "cameo must be 120x96")
    require(all(cameo["data"][i] == 255 for i in range(3, len(cameo["data"]), 4)), "cameo must be opaque")
    luma = [sum(cameo["data"][i:i + 3]) for i in range(0, len(cameo["data"]), 4)]
    require(max(luma) - min(luma) > 200, "cameo looks blank")

    glb = glb_checks(folder / "AWACS.glb")
    wasm = wasm_checks(folder / "rules.wasm")
    return {"mod": folder.name, "glb": glb, "wasm": wasm, "cameo": "120x96", "mask": "512x512"}


def main(argv):
    folder = Path(argv[1]) if len(argv) > 1 else DEFAULT_MOD
    try:
        report = validate_mod(folder)
    except CheckError as error:
        print("FAIL: %s" % error, file=sys.stderr)
        return 1
    print("OK:", json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

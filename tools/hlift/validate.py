"""Pure-stdlib validator for the HLIFT Heavy Lift Helicopter mod.

Usage:
    python tools/hlift/validate.py data/Mods/HLIFT
    python tools/hlift/validate.py .agents/type055/scratch/hlift-art-b --compare data/Mods/HLIFT

With --compare the folder may hold only the generated art files; it validates
them and reports whether HLIFT.glb, HLIFT.mask.png and HLIFTICON.png are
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
    "hlift-rules.ini",
    "hlift-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "HLIFT.glb",
    "HLIFT.mask.png",
    "HLIFTICON.png",
]
ART_FILES = ["HLIFT.glb", "HLIFT.mask.png", "HLIFTICON.png"]

MOD_INI_LIMIT = 64 * 1024
GLB_BUDGET = 1536 * 1024          # 1.5 MiB design budget
GLB_ENGINE_CAP = 64 * 1024 * 1024
ROTOR_NAMES = ("rotor_front", "rotor_rear")
ROTOR_AXES = {"rotor_front": "Y", "rotor_rear": "Y"}
# Hub centres in glTF model space (+Y up, +Z forward): Blender (0, -4.80, 4.51)
# and (0, 4.80, 5.59) map to (x, z, -y).
ROTOR_HUBS = {
    "rotor_front": (0.0, 4.51, 4.80),
    "rotor_rear": (0.0, 5.59, -4.80),
}
MODEL_SIZE_LEPTONS = 760
BODY_LENGTH_M = 20.89
BODY_WIDTH_M = 12.8
BODY_HEIGHT_M = 5.68
TRI_MIN, TRI_MAX = 1500, 7000
VERT_BUDGET = 14000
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


def accessor_values(info, index):
    gltf = info["gltf"]
    acc = gltf["accessors"][index]
    require(acc.get("componentType") == 5126, "animation accessor must be FLOAT")
    comps = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}.get(acc.get("type"))
    require(comps is not None, "unsupported animation accessor type %r" % acc.get("type"))
    view = gltf["bufferViews"][acc["bufferView"]]
    start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(view.get("byteStride", comps * 4))
    count = int(acc["count"])
    raw = info["bin"]
    require(stride >= comps * 4, "animation view stride is too small")
    require(start + stride * (count - 1) + comps * 4 <= len(raw),
            "animation accessor overruns the BIN chunk")
    out = []
    for i in range(count):
        values = struct.unpack_from("<%df" % comps, raw, start + i * stride)
        require(all(v == v and abs(v) != float("inf") for v in values),
                "animation key values must be finite")
        out.append(values[0] if comps == 1 else values)
    return out


def rotor_clip_checks(info, expected_axes):
    gltf = info["gltf"]
    nodes = info["nodes"]
    animations = gltf.get("animations", [])
    require(len(animations) == 1, "model must ship exactly one body clip, found %d" % len(animations))
    animation = animations[0]
    require(animation.get("name") == "body", "rotor clip must be named 'body'")
    channels = animation.get("channels", [])
    samplers = animation.get("samplers", [])
    require(len(channels) == len(expected_axes),
            "body clip must have %d rotation channels, found %d" % (len(expected_axes), len(channels)))
    by_node = {}
    for channel in channels:
        target = channel.get("target", {})
        require(target.get("path") == "rotation", "rotor channels must animate rotation")
        node = target.get("node")
        require(isinstance(node, int) and 0 <= node < len(nodes), "rotor channel node out of range")
        name = nodes[node].get("name")
        require(name in expected_axes, "unexpected animated node %r" % name)
        require(name not in by_node, "duplicate channel for %r" % name)
        sampler_index = channel.get("sampler")
        require(isinstance(sampler_index, int) and 0 <= sampler_index < len(samplers),
                "rotor channel sampler out of range")
        sampler = samplers[sampler_index]
        require(sampler.get("interpolation", "LINEAR") == "LINEAR", "rotor keys must be LINEAR")
        times = accessor_values(info, sampler["input"])
        quats = accessor_values(info, sampler["output"])
        require(len(times) == len(quats) and len(times) >= 4,
                "%s needs at least 4 rotation keys" % name)
        require(times[0] == 0.0 and all(b > a for a, b in zip(times, times[1:])),
                "%s key times must start at 0 and strictly increase" % name)
        acc = gltf["accessors"][sampler["input"]]
        require(acc.get("min") == [times[0]] and acc.get("max") == [times[-1]],
                "%s input accessor needs matching min/max" % name)
        axis = expected_axes[name]
        for q in quats:
            x, y, z, w = q
            require(abs(x * x + y * y + z * z + w * w - 1.0) <= 1e-4,
                    "%s rotation keys must be unit quaternions" % name)
            if axis == "Y":
                require(abs(x) <= 1e-6 and abs(z) <= 1e-6, "%s must spin about +Y" % name)
            elif axis == "X":
                require(abs(y) <= 1e-6 and abs(z) <= 1e-6, "%s must spin about +X" % name)
            else:
                require(abs(x) <= 1e-6 and abs(y) <= 1e-6, "%s must spin about +Z" % name)
        if axis == "Y":
            require(all(q[1] >= -1e-6 for q in quats) and any(q[1] > 1e-3 for q in quats[1:]),
                    "%s rotation keys must advance about +Y" % name)
        x, y, z, w = quats[0]
        require(abs(x) <= 1e-6 and abs(y) <= 1e-6 and abs(z) <= 1e-6 and abs(w - 1.0) <= 1e-6,
                "%s first key must be the identity rotation" % name)
        require(any(abs(a - b) > 1e-6 for q in quats[1:] for a, b in zip(q, quats[0])),
                "%s rotation keys must actually spin" % name)
        by_node[name] = {"keys": len(times), "axis": axis}
    require(set(by_node) == set(expected_axes), "missing animation channel for a rotor node")
    return {"name": "body", "channels": by_node}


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
    require(len(nodes) <= 1024, "too many nodes")

    lower_names = {}
    for index, node in enumerate(nodes):
        name = node.get("name", "")
        require(".001" not in name, "unexpected duplicate suffix in node name %r" % name)
        lower_names.setdefault(name.lower(), []).append(index)
    for key in ("body", "shadow") + ROTOR_NAMES:
        found = lower_names.get(key, [])
        require(len(found) == 1, "expected exactly one node named %r, found %d" % (key, len(found)))
        require(nodes[found[0]].get("name") == key, "node %r must be spelled exactly %r" % (key, key))
    for absent in ("turret", "barrel"):
        require(not lower_names.get(absent), "Turret=no model must not carry a %r node" % absent)
    require(set(lower_names) == {"body", "shadow", *ROTOR_NAMES},
            "unexpected node names: %s" % sorted(set(lower_names) - {"body", "shadow", *ROTOR_NAMES}))
    require(len(nodes) == 2 + len(ROTOR_NAMES),
            "expected body, shadow and %d rotor nodes, found %d" % (len(ROTOR_NAMES), len(nodes)))
    parents = info["parents"]
    body_index = lower_names["body"][0]
    shadow_index = lower_names["shadow"][0]
    rotor_indices = [lower_names[name][0] for name in ROTOR_NAMES]
    require(body_index not in parents and shadow_index not in parents,
            "body and shadow must be top-level nodes")
    require(nodes[body_index].get("children") == rotor_indices,
            "body children must be the rotor nodes in order")
    for rotor_index in rotor_indices:
        require(parents.get(rotor_index) == body_index, "rotor nodes must be children of body")
    for key in ("body", "shadow"):
        require("mesh" in nodes[lower_names[key][0]], "node %r has no mesh" % key)
    for name in ROTOR_NAMES:
        node = nodes[lower_names[name][0]]
        require("mesh" in node, "rotor node %r has no mesh" % name)
        require(not node.get("children"), "rotor node %r must not have children" % name)
        require("translation" in node and len(node["translation"]) == 3,
                "rotor node %r needs a 3-float hub translation" % name)
        require(all(isinstance(v, (int, float)) and v == v for v in node["translation"]),
                "rotor node %r translation must be finite" % name)
        expected = ROTOR_HUBS[name]
        for got, want in zip(node["translation"], expected):
            require(abs(float(got) - want) <= 0.005,
                    "rotor node %r hub translation %r differs from expected %r"
                    % (name, node["translation"], list(expected)))
        for field in ("rotation", "scale", "matrix"):
            require(field not in node, "rotor node %r must keep %s unset" % (name, field))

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
    # glTF: +Y up, +Z forward. Body length along Z, rotor span along X.
    require(abs(body["size"][2] - BODY_LENGTH_M) <= 0.15,
            "body length along +Z is %.3f, expected %.2f" % (body["size"][2], BODY_LENGTH_M))
    require(abs(body["size"][0] - BODY_WIDTH_M) <= 0.15,
            "body width along X is %.3f, expected %.1f" % (body["size"][0], BODY_WIDTH_M))
    require(abs(body["min"][1]) <= 0.10, "body min Y is %.3f, expected ~0 (wheel bottom)" % body["min"][1])
    require(BODY_HEIGHT_M - 0.15 <= body["max"][1] <= BODY_HEIGHT_M + 0.15,
            "body max Y is %.3f, expected ~%.2f" % (body["max"][1], BODY_HEIGHT_M))
    require(abs(body["max"][2] - BODY_LENGTH_M / 2.0) <= 0.15
            and abs(body["min"][2] + BODY_LENGTH_M / 2.0) <= 0.15,
            "body must span glTF Z -%.2f..+%.2f (nose forward at +Z), got %.2f..%.2f"
            % (BODY_LENGTH_M / 2.0, BODY_LENGTH_M / 2.0, body["min"][2], body["max"][2]))
    require(abs(body["center"][0]) <= 0.05, "body must be centred on X=0")
    require(shadow["max"][1] - shadow["min"][1] <= 0.2, "shadow planform must be flat")
    require(shadow["size"][0] <= BODY_WIDTH_M + 0.2 and shadow["size"][2] <= BODY_LENGTH_M + 0.2,
            "shadow planform exceeds the body footprint")
    require(shadow["min"][1] >= -0.05, "shadow must sit at or above ground")
    clip = rotor_clip_checks(info, ROTOR_AXES)

    return {
        "bytes": size,
        "triangles": total_triangles,
        "vertices": total_vertices,
        "nodes": [n.get("name") for n in nodes],
        "body_size": [round(v, 2) for v in body["size"]],
        "body_y": [round(body["min"][1], 2), round(body["max"][1], 2)],
        "body_z": [round(body["min"][2], 2), round(body["max"][2], 2)],
        "shadow_size": [round(v, 2) for v in shadow["size"]],
        "atlas": [png["width"], png["height"]],
        "animation": clip,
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
    "UIName": "NAME:HLIFT",
    "Name": "Heavy Lift Helicopter",
    "Prerequisite": "GAWEAP,GATECH",
    "Prerequisite.Lists": "2",
    "Prerequisite.List1": "NAWEAP,NATECH",
    "Prerequisite.List2": "YAWEAP,YATECH",
    "Owner": "British,French,Germans,Americans,Alliance,Russians,Confederation,Africans,Arabs,YuriCountry",
    "Category": "AirPower",
    "Strength": "400",
    "Armor": "light",
    "TechLevel": "8",
    "Sight": "7",
    "Speed": "11",
    "PitchSpeed": "1.0",
    "JumpJet": "yes",
    "JumpjetSpeed": "24",
    "JumpjetClimb": "8",
    "JumpjetCrash": "45",
    "JumpjetHeight": "500",
    "JumpjetTurnRate": "3",
    "JumpjetAccel": "6",
    "JumpjetWobbles": ".01",
    "JumpjetDeviation": "1",
    "Cost": "1750",
    "Soylent": "875",
    "Points": "30",
    "ROT": "4",
    "Crewed": "yes",
    "ConsideredAircraft": "yes",
    "Primary": "HLiftGun",
    "ElitePrimary": "HLiftGunE",
    "PrimaryFireFLH": "181,68,75",
    "Turret": "no",
    "Landable": "yes",
    "PipScale": "Passengers",
    "Passengers": "16",
    "SizeLimit": "6",
    "WalkRate": "1",
    "IdleRate": "1",
    "HoverAttack": "yes",
    "Crashable": "yes",
    "TooBigToFitUnderBridge": "true",
    "Trainable": "yes",
    "VeteranAbilities": "STRONGER,FIREPOWER,SIGHT,FASTER",
    "EliteAbilities": "SELF_HEAL,STRONGER,FIREPOWER,ROF",
    "PreventAttackMove": "yes",
    "CanPassiveAquire": "no",
    "Crusher": "no",
    "Bunkerable": "no",
    "CrateGoodie": "no",
    "AllowedToStartInMultiplayer": "no",
    "IsSelectableCombatant": "yes",
    "ThreatPosed": "15",
    "Size": "15",
    "Explosion": "TWLT070,S_BANG48,S_BRNL58,S_CLSN58,S_TUMU60",
    "MaxDebris": "6",
    "DamageParticleSystems": "SparkSys,SmallGreySSys",
    "Locomotor": "{92612C46-F71F-11d1-AC9F-006008055BB5}",
    "MovementZone": "Fly",
    "SpeedType": "Hover",
    "VoiceSelect": "BlackOpsSelect",
    "VoiceMove": "BlackOpsMove",
    "VoiceAttack": "BlackOpsAttackCommand",
    "VoiceCrashing": "BlackOpsVoiceDie",
    "CrashingSound": "BlackOpsDie",
    "ImpactLandSound": "GenAircraftCrash",
    "MoveSound": "BlackOpsMoveLoop",
    "EnterTransportSound": "EnterTransport",
    "LeaveTransportSound": "ExitTransport",
}
EXPECTED_WEAPONS = {
    "HLiftGun": {
        "Damage": "30", "ROF": "30", "Range": "6", "Projectile": "HLiftGunProj",
        "Speed": "100", "Warhead": "SA", "Report": "BlackOpsAttack",
        "Anim": "MGUN-N,MGUN-NE,MGUN-E,MGUN-SE,MGUN-S,MGUN-SW,MGUN-W,MGUN-NW",
        "OmniFire": "yes",
    },
    "HLiftGunE": {
        "Damage": "35", "ROF": "30", "Range": "6", "Projectile": "HLiftGunProj",
        "Speed": "100", "Warhead": "SSA", "Report": "BlackOpsAttack",
        "Anim": "MGUN-N,MGUN-NE,MGUN-E,MGUN-SE,MGUN-S,MGUN-SW,MGUN-W,MGUN-NW",
        "OmniFire": "yes",
    },
}
EXPECTED_PROJECTILES = {
    "HLiftGunProj": {
        "Inviso": "yes", "Image": "none", "Shadow": "no", "AA": "no", "AG": "yes",
        "SubjectToElevation": "no", "SubjectToCliffs": "no", "SubjectToWalls": "no",
    },
}
TOOLTIP_EN = (
    "Heavy tandem-rotor transport helicopter whose spinning rotors carry up to 16 infantry, or "
    "vehicles and heavy equipment up to Size 6 within its 16-point cargo hold, across land and "
    "water. It is slow and lightly armoured, with only a defensive door gun against infantry; "
    "escort it against anti-aircraft fire and fighters. Vehicles it carries are slung "
    "visibly beneath the hull on suspension cables while airborne."
)
TOOLTIP_ZH = (
    "重型纵列双旋翼运输直升机，旋转的旋翼可搭载最多16名步兵，或在16点载重上限内搭载体积不超过6的"
    "车辆与重型装备，跨越陆地与水面。它飞行缓慢、装甲薄弱，仅有一门自卫舱门机炮，需要战斗机掩护以防"
    "防空火力和拦截机。运载车辆时，车辆会通过吊索悬挂在机身下方，低空或着陆时自动收起。"
)
EXPECTED_STRINGS = {
    "strings.ini": {
        "NAME:HLIFT": "Heavy Lift Helicopter",
        "STT:HLIFT": TOOLTIP_EN,
    },
    "strings.zh-CN.ini": {
        "NAME:HLIFT": "重型运输直升机",
        "STT:HLIFT": TOOLTIP_ZH,
    },
}
EXPECTED_MOD_NAME = "Heavy Lift Helicopter"
EXPECTED_GRAPHICS = {
    "Voxel": "yes",
    "Remapable": "yes",
    "Model": "HLIFT.glb",
    "ModelSize": "760",
    "PrimaryFireFLH": "181,68,75",
    "CameoPicture": "HLIFTICON.png",
    "SlingCargo": "yes",
    "SlingCargoOffset": "-230,0,-200",
    "SlingCargoSpacing": "230,170",
    "SlingCargoColumns": "2",
    "SlingCargoMax": "5",
    "SlingCargoRopes": "yes",
}
OWNER_COUNTRIES = ["British", "French", "Germans", "Americans", "Alliance", "Russians",
                   "Confederation", "Africans", "Arabs", "YuriCountry"]
FORBIDDEN_UNIT_KEYS = (
    "weapon1", "weapon2", "sensorssight", "secondarytargets", "turretcount", "turretspins",
    "naval", "underwater", "ammo", "spawns", "dock", "unitreload", "buildlimit",
    "deathweapon", "gunner", "opentopped", "deployer", "deployfire", "turretoffset",
    "balloonhover", "airportbound", "fighter",
)
FORBIDDEN_ORPHANS = (
    "t055", "t055gun", "t055vls", "asmwh", "asmlauncher", "asmveh", "rvan", "mheli",
)


def validate_ini(mod_dir):
    mod_path = os.path.join(mod_dir, "mod.ini")
    require(os.path.getsize(mod_path) <= MOD_INI_LIMIT, "mod.ini exceeds 64 KiB")
    mod, _ = ini_sections(mod_path)
    require_key(mod["mod"], "Name", EXPECTED_MOD_NAME, "mod.ini [Mod]")
    require_key(mod["mod"], "Version", "1.0", "mod.ini [Mod]")
    require_key(mod["mod"], "Author", "VERA20K contributors", "mod.ini [Mod]")
    about = mod["mod"]["keys"].get("about", "")
    require("heavy lift helicopter" in about.lower() and "16 infantry" in about.lower()
            and "size 6" in about.lower() and "spinning rotors" in about.lower()
            and "slung" in about.lower() and "suspension cables" in about.lower()
            and "battle lab" in about.lower(),
            "mod.ini [Mod] About missing the heavy transport/rotor/slung description")
    require("Ares" not in about, "mod.ini [Mod] About should not require Ares gameplay")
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
    require([inc["keys"].get("1"), inc["keys"].get("2")] == ["rulesmd.ini", "hlift-rules.ini"],
            "rules.ini must include rulesmd.ini then hlift-rules.ini")
    require(inc["order"] == ["1", "2"], "rules.ini include order must be 1 then 2")
    art_root, _ = ini_sections(os.path.join(mod_dir, "art.ini"))
    require("$include" in art_root, "art.ini needs a [$Include] section")
    ainc = art_root["$include"]
    require([ainc["keys"].get("1"), ainc["keys"].get("2")] == ["artmd.ini", "hlift-art.ini"],
            "art.ini must include artmd.ini then hlift-art.ini")
    require(ainc["order"] == ["1", "2"], "art.ini include order must be 1 then 2")

    data, _ = ini_sections(os.path.join(mod_dir, "hlift-rules.ini"))
    expected_sections = {
        "vehicletypes", "hlift", "hliftgun", "hliftgune", "hliftgunproj",
    }
    require(set(data) == expected_sections,
            "hlift-rules.ini sections differ: %s" % sorted(set(data) ^ expected_sections))
    require(data["vehicletypes"]["keys"].get("hlift") == "HLIFT",
            "[VehicleTypes] must register HLIFT=HLIFT")

    unit = data["hlift"]
    for key, expected in EXPECTED_UNIT.items():
        if key == "Locomotor":
            actual = unit["keys"].get("locomotor", "")
            require(actual.lower() == expected.lower(),
                    "[HLIFT] Locomotor=%r, expected %r" % (actual, expected))
        else:
            require_key(unit, key, expected, "[HLIFT]")
    allowed = {key.lower() for key in EXPECTED_UNIT}
    extra = set(unit["keys"]) - allowed
    require(not extra, "[HLIFT] has unexpected keys: %s" % sorted(extra))
    for forbidden in FORBIDDEN_UNIT_KEYS:
        require(forbidden not in unit["keys"], "[HLIFT] must not set %s" % forbidden)
    owners = [o.strip() for o in unit["keys"]["owner"].split(",") if o.strip()]
    for country in OWNER_COUNTRIES:
        require(country in owners, "[HLIFT] Owner is missing %s" % country)
    require(len(owners) == len(OWNER_COUNTRIES),
            "[HLIFT] Owner should list exactly the 10 skirmish countries")

    for name, expected in EXPECTED_WEAPONS.items():
        section = data[name.lower()]
        for key, value in expected.items():
            require_key(section, key, value, "[%s]" % name)
        require(set(section["keys"]) == {k.lower() for k in expected},
                "[%s] has unexpected keys: %s" % (name, sorted(set(section["keys"]) - {k.lower() for k in expected})))
    for name, expected in EXPECTED_PROJECTILES.items():
        section = data[name.lower()]
        for key, value in expected.items():
            require_key(section, key, value, "[%s]" % name)
        require(set(section["keys"]) == {k.lower() for k in expected},
                "[%s] has unexpected keys" % name)

    graphics, _ = ini_sections(os.path.join(mod_dir, "hlift-art.ini"))
    require(set(graphics) == {"hlift"}, "hlift-art.ini should hold only [HLIFT]")
    art = graphics["hlift"]
    for key, expected in EXPECTED_GRAPHICS.items():
        require_key(art, key, expected, "hlift-art.ini [HLIFT]")
    require("turretoffset" not in art["keys"],
            "hlift-art.ini [HLIFT] must not set TurretOffset (Turret=no)")
    for key in ("PrimaryFireFLH",):
        require(art["keys"][key.lower()] == unit["keys"][key.lower()],
                "%s must match between rules and art" % key)
    for key in ("Model", "CameoPicture"):
        require(os.path.isfile(os.path.join(mod_dir, art["keys"][key.lower()])),
                "hlift-art.ini references missing file %s" % art["keys"][key.lower()])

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
            require(any(u"\u4e00" <= ch <= u"\u9fff" for ch in strings["name:hlift"]),
                    "%s NAME:HLIFT must contain CJK characters" % filename)
            require(("NAME:HLIFT=" + expected["NAME:HLIFT"]).encode("utf-8") in raw,
                    "%s NAME:HLIFT bytes are not the expected UTF-8" % filename)
            require(("STT:HLIFT=" + expected["STT:HLIFT"]).encode("utf-8") in raw,
                    "%s STT:HLIFT bytes are not the expected UTF-8" % filename)
    # The standalone mod must not depend on the other unit mod folders.
    for section in list(data.values()) + [art]:
        for value in section["keys"].values():
            for orphan in FORBIDDEN_ORPHANS:
                require(orphan not in value.lower(),
                        "%s must not depend on %s" % (section["name"], orphan))
    # The checked-in scripts must also stay UTF-8 without BOM.
    repo_tools = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                              "tools", "hlift")
    for script in ("build_art.py", "validate.py", "package.py", "README.md"):
        script_path = os.path.join(repo_tools, script)
        if os.path.isfile(script_path):
            script_raw = open(script_path, "rb").read()
            require(not script_raw.startswith(b"\xef\xbb\xbf"), "%s must be UTF-8 without BOM" % script)
            script_raw.decode("utf-8")
    return art, unit


def parse_flh(text, label):
    parts = [p.strip() for p in text.split(",")]
    require(len(parts) == 3 and all(p.lstrip("-").isdigit() for p in parts),
            "%s must be three integers, got %r" % (label, text))
    return tuple(int(p) for p in parts)


def validate_scaling(art, unit, bounds):
    model_size = float(art["keys"]["modelsize"])
    require(abs(model_size - MODEL_SIZE_LEPTONS) <= 0.001, "ModelSize must be %d" % MODEL_SIZE_LEPTONS)
    body = bounds["body"]
    leptons_per_m = model_size / body["size"][2]
    require(abs(body["size"][2] - BODY_LENGTH_M) <= 0.15, "body is not %.1f m long" % BODY_LENGTH_M)
    require(abs(leptons_per_m - MODEL_SIZE_LEPTONS / BODY_LENGTH_M) <= 0.2,
            "leptons per metre %.3f differs from the %.2f m design coupling"
            % (leptons_per_m, BODY_LENGTH_M))
    require("turretoffset" not in art["keys"], "TurretOffset is not used on a Turret=no model")
    require("secondaryfireflh" not in art["keys"] and "secondary" not in unit["keys"],
            "HLIFT has no secondary weapon")
    # Muzzle coordinates in Blender metres (right = -X, forward = -Y, up = +Z);
    # keep in sync with tools/hlift/build_art.py.
    expected_primary = (181, 68, 75)  # starboard forward cabin door gun (-1.88, -4.98, 2.05)
    for source, label in ((unit, "[HLIFT]"), (art, "hlift-art.ini [HLIFT]")):
        flh = parse_flh(source["keys"]["primaryfireflh"], "%s PrimaryFireFLH" % label)
        require(flh == expected_primary, "%s PrimaryFireFLH=%r, expected %r"
                % (label, flh, expected_primary))
        fwd_m, lat_m, height_m = (flh[0] / leptons_per_m, flh[1] / leptons_per_m,
                                  flh[2] / leptons_per_m)
        require(-BODY_LENGTH_M / 2.0 <= fwd_m <= BODY_LENGTH_M / 2.0,
                "%s PrimaryFireFLH forward %.2f m out of body" % (label, fwd_m))
        require(0.0 <= lat_m <= BODY_WIDTH_M / 2.0,
                "%s PrimaryFireFLH lateral %.2f m out of rotor span" % (label, lat_m))
        require(0.0 <= height_m <= BODY_HEIGHT_M,
                "%s PrimaryFireFLH height %.2f m out of body" % (label, height_m))

    # VERA-only slung cargo layout: vehicles hang below the belly, within the
    # rotor span, with enough spacing for five tanks in two columns/three rows
    # and enough altitude clearance for the JumpjetHeight cruise.
    require(art["keys"].get("slingcargo", "").lower() == "yes",
            "hlift-art.ini [HLIFT] SlingCargo=yes is required for visible slung vehicles")
    require(art["keys"].get("slingcargoropes", "").lower() == "yes",
            "hlift-art.ini [HLIFT] SlingCargoRopes=yes is required for suspension cables")
    offset = parse_flh(art["keys"]["slingcargooffset"], "SlingCargoOffset")
    spacing_parts = [p.strip() for p in art["keys"]["slingcargospacing"].split(",")]
    require(len(spacing_parts) == 2 and all(p.lstrip("-").isdigit() for p in spacing_parts),
            "SlingCargoSpacing must be two integers, got %r" % art["keys"]["slingcargospacing"])
    spacing = tuple(int(p) for p in spacing_parts)
    columns = int(art["keys"]["slingcargocolumns"])
    max_cargo = int(art["keys"]["slingcargomax"])
    require(1 <= columns <= 3, "SlingCargoColumns must be 1..3")
    require(0 <= max_cargo <= 8, "SlingCargoMax must be 0..8")
    require(columns == 2 and max_cargo == 5,
            "HLIFT sling layout should be 2 columns and 5 vehicles")
    require(spacing[0] > 0 and spacing[1] > 0,
            "SlingCargoSpacing steps must be positive")
    require(offset[2] <= -100,
            "SlingCargoOffset height %d is not clearly below the belly" % offset[2])
    clearance = -offset[2] + 96
    jumpjet_height = int(unit["keys"]["jumpjetheight"])
    require(clearance <= jumpjet_height,
            "slung cargo clearance %d exceeds JumpjetHeight=%d" % (clearance, jumpjet_height))
    rows = (max_cargo + columns - 1) // columns
    rotor_half_fwd = BODY_LENGTH_M / 2.0 * leptons_per_m
    rotor_half_lat = BODY_WIDTH_M / 2.0 * leptons_per_m
    for row in range(rows):
        fwd = offset[0] + row * spacing[0]
        require(abs(fwd) <= rotor_half_fwd,
                "slung row %d forward %d lepton is outside the rotor span" % (row, fwd))
    for col in range(columns):
        centered = 2 * col - (columns - 1)
        lat = offset[1] + centered * spacing[1] // 2
        require(abs(lat) <= rotor_half_lat,
                "slung column %d lateral %d lepton is outside the rotor span" % (col, lat))
    require(spacing[0] >= 180 and spacing[1] >= 120,
            "SlingCargoSpacing is too tight for vehicle hulls")
    require(offset[0] - spacing[0] <= 0 and offset[0] + (rows - 1) * spacing[0] >= 0,
            "slung rows should straddle the hull centre")


# ---------------------------------------------------------------------------
# Art folder checks
# ---------------------------------------------------------------------------
def check_mask(path):
    data = open(path, "rb").read()
    png = decode_png(data)
    require((png["width"], png["height"]) == (512, 512),
            "HLIFT.mask.png must be 512x512, got %dx%d" % (png["width"], png["height"]))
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
            "HLIFTICON.png must be 120x96 (2x 60x48), got %dx%d" % (png["width"], png["height"]))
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
    require(label_pixels >= 60, "cameo is missing the LFT label pixels (%d)" % label_pixels)
    require(label_max_x - label_min_x + 1 >= 34 and label_max_y - label_min_y + 1 >= 14,
            "cameo LFT label is too small (%d x %d)"
            % (label_max_x - label_min_x + 1, label_max_y - label_min_y + 1))
    return {
        "bytes": len(data), "luma_std": round(std, 2), "label_pixels": label_pixels,
        "label_bbox": [label_min_x, label_min_y, label_max_x, label_max_y],
    }


def validate_art_dir(folder):
    for name in ART_FILES:
        path = os.path.join(folder, name)
        require(os.path.isfile(path) and not os.path.islink(path), "missing art file %s" % name)
    glb = glb_checks(os.path.join(folder, "HLIFT.glb"))
    mask = check_mask(os.path.join(folder, "HLIFT.mask.png"))
    cameo = check_cameo(os.path.join(folder, "HLIFTICON.png"))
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
    require(os.path.getsize(os.path.join(folder, "HLIFT.glb")) <= GLB_BUDGET, "GLB exceeds 1.5 MiB")
    art, unit = validate_ini(folder)
    bounds = glb_bounds(os.path.join(folder, "HLIFT.glb"))
    validate_scaling(art, unit, bounds)
    glb, mask, cameo = validate_art_dir(folder)
    print("INI: [HLIFT] heavy tandem-lift transport section and weapons resolve")
    print("scaling: ModelSize=760 consistent with 20.89 m body and PrimaryFireFLH")
    print("GLB: %s" % json.dumps(glb, sort_keys=True))
    print("mask: %s" % json.dumps(mask, sort_keys=True))
    print("cameo: %s" % json.dumps(cameo, sort_keys=True))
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

"""Build original 3D projectile art for the Type 055 and ASMVEH mods.

Run with Blender 5.3 headless from the repository root:
    blender.exe -b --factory-startup --python tools/missile_art/build_missiles.py -- \
        --out-root data/Mods --merged data/Mods/Type055ASM --preview .agents/type055/scratch

Outputs (procedural, no external images or fonts):
    ASMVEH/ASMMissile.glb        + ASMMissile.mask.png
    Type055/T055VLSMissile.glb   + T055VLSMissile.mask.png
    Type055ASM/<both>            when --merged is given

Both missiles use a single node `body`, forward along glTF +Z, an embedded
64x64 base-colour atlas and a 64x64 mask sidecar (green = unlit flame/glow).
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


ATLAS_SIZE = 128
TILE = 32
UNLIT = {
    "accent", "accent2", "nozzle_glow", "flame_outer", "flame_core",
}

PALETTES = {
    "ASM": {
        "body": (104, 116, 130),
        "body2": (72, 84, 98),
        "nose": (240, 238, 226),
        "accent": (255, 110, 12),
        "accent2": (255, 226, 132),
        "fin": (148, 166, 184),
        "nozzle": (54, 50, 48),
        "nozzle_glow": (255, 242, 176),
        "flame_outer": (255, 86, 12),
        "flame_core": (255, 250, 205),
    },
    "T055": {
        "body": (154, 180, 208),
        "body2": (96, 126, 158),
        "nose": (242, 249, 255),
        "accent": (0, 220, 255),
        "accent2": (186, 250, 255),
        "fin": (204, 226, 248),
        "nozzle": (56, 72, 96),
        "nozzle_glow": (232, 254, 255),
        "flame_outer": (0, 156, 255),
        "flame_core": (216, 251, 255),
    },
}
TILE_ORDER = ["body", "body2", "nose", "accent", "accent2", "fin", "nozzle", "nozzle_glow",
              "flame_outer", "flame_core"]


def png_bytes(rgba):
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def make_atlas(size=ATLAS_SIZE):
    atlas = np.zeros((size, size, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    return atlas


def fill_tile(img, index, color, unlit=False):
    col = index % 4
    row = index // 4
    x0, y0 = col * TILE, row * TILE
    rng = np.random.RandomState(100 + index)
    tile = np.empty((TILE, TILE, 3), dtype=np.float32)
    tile[:] = color
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32)
    # Soft top-left highlight and bottom-right shade, deterministic.
    shade = 1.0 + 0.16 * (1.0 - (xx + yy) / (2.0 * TILE - 2.0)) - 0.08
    tile *= shade[..., None]
    tile += rng.normal(0.0, 1.8, (TILE, TILE, 1))
    tile = np.clip(tile, 0, 255).astype(np.uint8)
    # Subtle horizontal panel bands on structural tiles.
    if not unlit and index < 8:
        tile[0:TILE:16, :, :] = np.clip(tile[0:TILE:16, :, :].astype(np.int16) + 12, 0, 255)
    img[y0:y0 + TILE, x0:x0 + TILE, :3] = tile


def make_textures(kind):
    palette = PALETTES[kind]
    atlas = make_atlas()
    mask = np.zeros_like(atlas)
    mask[..., 3] = 255
    for index, name in enumerate(TILE_ORDER):
        fill_tile(atlas, index, palette[name], name in UNLIT)
        col = index % 4
        row = index // 4
        x0, y0 = col * TILE, row * TILE
        if name in UNLIT:
            mask[y0:y0 + TILE, x0:x0 + TILE, 1] = 255
    return atlas, mask


def tile_rect(name):
    index = TILE_ORDER.index(name)
    col = index % 4
    row = index // 4
    x0 = col * TILE + 1
    x1 = col * TILE + TILE - 1
    y0 = row * TILE + 1
    y1 = row * TILE + TILE - 1
    s = float(ATLAS_SIZE)
    return x0 / s, 1.0 - y1 / s, x1 / s, 1.0 - y0 / s


class Builder:
    def __init__(self):
        self.verts = []
        self.faces = []
        self.uvs = []
        self.smooth = []

    def vert(self, p):
        self.verts.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.verts) - 1

    def face(self, indices, tile, smooth=True, uvs=None):
        if uvs is None:
            u0, v0, u1, v1 = tile_rect(tile)
            uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)][:len(indices)]
        self.faces.append(tuple(indices))
        self.uvs.append([(float(u), float(v)) for u, v in uvs])
        self.smooth.append(bool(smooth))

    def ring(self, y, radius, segments=24, phase=0.0):
        return [
            self.vert((radius * math.cos(phase + 2.0 * math.pi * i / segments),
                       y,
                       radius * math.sin(phase + 2.0 * math.pi * i / segments)))
            for i in range(segments)
        ]

    def tube(self, stations, segments=24):
        """stations: list of (y, radius, tile_to_next_or_None)."""
        rings = []
        for y, radius, _tile in stations:
            rings.append(self.ring(y, radius, segments))
        for i in range(len(stations) - 1):
            tile = stations[i][2]
            a, b = rings[i], rings[i + 1]
            u0, v0, u1, v1 = tile_rect(tile)
            for j in range(segments):
                k = (j + 1) % segments
                uv = [
                    (u0 + (u1 - u0) * j / segments, v0),
                    (u0 + (u1 - u0) * (j + 1) / segments, v0),
                    (u0 + (u1 - u0) * (j + 1) / segments, v1),
                    (u0 + (u1 - u0) * j / segments, v1),
                ]
                self.face([a[j], a[k], b[k], b[j]], tile, smooth=True, uvs=uv)
        # end cap at last ring
        last = rings[-1]
        center = self.vert((0.0, stations[-1][0], 0.0))
        tile = stations[-1][2] or "nozzle"
        u0, v0, u1, v1 = tile_rect(tile)
        for j in range(segments):
            k = (j + 1) % segments
            uv = [(0.5 * (u0 + u1), 0.5 * (v0 + v1)), (u0, v0), (u1, v0)]
            self.face([center, last[j], last[k]], tile, smooth=False, uvs=uv)
        # nose cap at first ring
        if stations[0][1] > 0.01:
            first = rings[0]
            center = self.vert((0.0, stations[0][0], 0.0))
            tile = stations[0][2]
            u0, v0, u1, v1 = tile_rect(tile)
            for j in range(segments):
                k = (j + 1) % segments
                uv = [(0.5 * (u0 + u1), 0.5 * (v0 + v1)), (u0, v0), (u1, v0)]
                self.face([center, first[k], first[j]], tile, smooth=False, uvs=uv)

    def fin(self, angle, y0, y1, r0, r1, thickness, tile):
        ca, sa = math.cos(angle), math.sin(angle)
        tx, tz = -sa, ca
        profile = [
            (r0, y0),
            (r1, y0 + 0.28 * (y1 - y0)),
            (r1, y1 - 0.08 * (y1 - y0)),
            (r0, y1),
        ]
        h = thickness * 0.5
        left = [self.vert((r * ca + tx * h, y, r * sa + tz * h)) for r, y in profile]
        right = [self.vert((r * ca - tx * h, y, r * sa - tz * h)) for r, y in profile]
        # two broad faces
        self.face(list(reversed(left)), tile, smooth=False)
        self.face(right, tile, smooth=False)
        # edges
        for i in range(4):
            j = (i + 1) % 4
            self.face([left[i], left[j], right[j], right[i]], tile, smooth=False)


def build_mesh(kind):
    b = Builder()
    if kind == "ASM":
        stations = [
            (-2.00, 0.015, "nose"),
            (-1.78, 0.15, "nose"),
            (-1.34, 0.28, "nose"),
            (-1.12, 0.305, "accent"),
            (-0.98, 0.305, "body"),
            (0.18, 0.305, "body"),
            (0.30, 0.315, "accent2"),
            (0.40, 0.305, "body"),
            (1.18, 0.298, "body2"),
            (1.34, 0.288, "accent"),
            (1.46, 0.272, "body2"),
            (1.66, 0.245, "nozzle"),
            (1.84, 0.215, "nozzle_glow"),
            (1.90, 0.195, "nozzle_glow"),
        ]
    else:
        stations = [
            (-2.00, 0.015, "nose"),
            (-1.80, 0.145, "nose"),
            (-1.36, 0.275, "nose"),
            (-1.14, 0.302, "accent"),
            (-1.00, 0.302, "body"),
            (0.14, 0.302, "body"),
            (0.26, 0.312, "accent2"),
            (0.36, 0.302, "body"),
            (1.14, 0.296, "body2"),
            (1.30, 0.286, "accent"),
            (1.44, 0.270, "body2"),
            (1.64, 0.244, "nozzle"),
            (1.82, 0.214, "nozzle_glow"),
            (1.88, 0.194, "nozzle_glow"),
        ]
    b.tube(stations, segments=24)
    # four swept tail fins and four small canards (X arrangement)
    for i in range(4):
        angle = math.pi * 0.25 + i * math.pi * 0.5
        b.fin(angle, 0.58, 1.84, 0.27, 0.94, 0.065, "fin")
        b.fin(angle, -1.02, -0.66, 0.30, 0.56, 0.05, "accent2")
    # layered exhaust flame, outer then bright core (both unlit via mask)
    b.tube([
        (1.86, 0.19, "flame_outer"),
        (2.16, 0.23, "flame_outer"),
        (2.62, 0.14, "flame_outer"),
        (3.28, 0.012, "flame_outer"),
    ], segments=16)
    b.tube([
        (1.86, 0.12, "flame_core"),
        (2.10, 0.145, "flame_core"),
        (2.46, 0.08, "flame_core"),
        (2.78, 0.008, "flame_core"),
    ], segments=16)
    return b


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def make_material(name, atlas):
    image = bpy.data.images.new(name + "Atlas", width=ATLAS_SIZE, height=ATLAS_SIZE,
                                alpha=True, float_buffer=False)
    image.colorspace_settings.name = "sRGB"
    flipped = np.flipud(atlas).astype(np.float32) / 255.0
    image.pixels.foreach_set(np.ascontiguousarray(flipped).reshape(-1))
    image.update()
    image.file_format = "PNG"
    image.pack()
    mat = bpy.data.materials.new(name + "Atlas")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Linear"
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.45
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.35
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_object(builder, material):
    mesh = bpy.data.meshes.new("body")
    mesh.from_pydata(builder.verts, [], builder.faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly_index, poly in enumerate(mesh.polygons):
        poly.use_smooth = builder.smooth[poly_index]
        for corner, uv in zip(poly.loop_indices, builder.uvs[poly_index]):
            uv_layer.data[corner].uv = uv
    mesh.materials.append(material)
    obj = bpy.data.objects.new("body", mesh)
    bpy.context.scene.collection.objects.link(obj)
    # Recalculate outward normals per connected shell.
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)
    return obj


def export_glb(path, obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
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
    kwargs = {key: value for key, value in wanted.items() if key in rna}
    bpy.ops.export_scene.gltf(**kwargs)


def canonicalize_glb(path):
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


def render_preview(obj, path, title):
    scene = bpy.context.scene
    camera_data = bpy.data.cameras.new("PreviewCam")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 6.4
    camera = bpy.data.objects.new("PreviewCam", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (3.5, -6.0, 2.6)
    target = __import__("mathutils").Vector((0.0, 0.35, 0.0))
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    world = bpy.data.worlds.new("PreviewWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.015, 0.02, 0.03, 1.0)
        bg.inputs[1].default_value = 1.0
    scene.world = world
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 480
    scene.render.resolution_y = 320
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "Standard"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "TEXTURE"
    shading.show_cavity = True
    shading.cavity_type = "WORLD"
    shading.cavity_ridge_factor = 1.2
    shading.cavity_valley_factor = 1.1
    shading.show_shadows = False
    shading.show_specular_highlight = True
    try:
        shading.studio_light = "paint.sl"
    except Exception:
        pass
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("preview:", title, path)


def build_one(kind, folder, asset_name, preview_dir=None):
    os.makedirs(folder, exist_ok=True)
    clear_scene()
    atlas, mask = make_textures(kind)
    material = make_material(kind + "Missile", atlas)
    builder = build_mesh(kind)
    obj = make_object(builder, material)
    glb_path = os.path.join(folder, asset_name + ".glb")
    export_glb(glb_path, obj)
    canonicalize_glb(glb_path)
    mask_path = os.path.join(folder, asset_name + ".mask.png")
    with open(mask_path, "wb") as handle:
        handle.write(png_bytes(mask))
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
        render_preview(obj, os.path.join(preview_dir, asset_name + "-preview.png"), kind)
    print("%s wrote %s (%d bytes) and %s" % (
        kind, glb_path, os.path.getsize(glb_path), os.path.basename(mask_path)))


def main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default="data/Mods",
                        help="folder containing ASMVEH/ and Type055/ (default data/Mods)")
    parser.add_argument("--merged", default=None,
                        help="optional merged mod folder that receives both missile assets")
    parser.add_argument("--preview", default=None, help="optional preview render folder")
    parser.add_argument("--only", choices=["ASM", "T055"], default=None)
    args = parser.parse_args(argv)
    root = os.path.abspath(args.out_root)
    targets = [
        ("ASM", os.path.join(root, "ASMVEH"), "ASMMissile"),
        ("T055", os.path.join(root, "Type055"), "T055VLSMissile"),
    ]
    if args.only:
        targets = [t for t in targets if t[0] == args.only]
    for kind, folder, asset in targets:
        build_one(kind, folder, asset, args.preview)
    if args.merged:
        merged = os.path.abspath(args.merged)
        for kind, asset in [("ASM", "ASMMissile"), ("T055", "T055VLSMissile")]:
            if args.only and kind != args.only:
                continue
            # Rebuild directly into the merged folder so bytes stay canonical.
            build_one(kind, merged, asset)


if __name__ == "__main__":
    main()

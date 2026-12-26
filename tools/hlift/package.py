"""Build or check the HLIFT Heavy Lift Helicopter mod using only its own files."""

import argparse
from hashlib import sha256
from pathlib import Path
import zipfile


SOURCE = Path(__file__).resolve().parents[2] / "data" / "Mods" / "HLIFT"
# Keep the archive independent of working copies, local game INIs and SDK output.
# HLIFT.glb embeds the body/shadow meshes, rotor_front/rotor_rear child nodes
# and the single `body` rotor-spin clip; hlift-rules.ini ships the heavy
# 16-point cargo hold (SizeLimit=6, WalkRate=1, IdleRate=1).
FILES = frozenset("""
mod.ini rules.ini art.ini hlift-rules.ini hlift-art.ini
strings.ini strings.zh-CN.ini
HLIFT.glb HLIFT.mask.png HLIFTICON.png
""".split())


def unlisted(name):
    # Mirrors app::mod_files::uncompared for a flat mod folder: the manifest,
    # per-player strings tables and the list itself are not part of a list.
    return (name in {"mod.ini", "mod-files.txt", "strings.ini"}
            or (name.startswith("strings.") and name.endswith(".ini")))


def contents(source=SOURCE):
    files = {}
    for name in sorted(FILES):
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or linked HLIFT file: %s" % name)
        files[name] = path.read_bytes()
    # Refuse to package a folder with stray files (for example a leftover
    # temp render), so the ZIP is exactly the validated runtime set.
    for path in sorted(source.iterdir()):
        if path.name not in FILES and not (path.name == "mod-files.txt" and path.is_file()):
            raise ValueError("Unexpected file in HLIFT folder: %s" % path.name)
    # Match the game's Make File List action for this flat, fixed set of
    # files. It skips the manifest, per-player strings and the list itself.
    lines = ["VERA20K mod files 1"]
    for name in sorted(files, key=str.upper):
        if not unlisted(name):
            data = files[name]
            lines.append("%s %d %s" % (sha256(data).hexdigest(), len(data), name))
    files["mod-files.txt"] = ("\n".join(lines) + "\n").encode("ascii")
    return files


def build(archive, source=SOURCE):
    files = contents(source)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w") as output:
        for name, data in files.items():
            # Fixed timestamp and permissions, independent of checkout and OS.
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            output.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)


def check(archive, source=SOURCE):
    files = contents(source)
    with zipfile.ZipFile(archive) as package:
        if sorted(package.namelist()) != sorted(files):
            raise ValueError("Unexpected contents in the HLIFT archive")
        for name, expected in files.items():
            if package.read(name) != expected:
                raise ValueError("HLIFT content mismatch: %s" % name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check", action="store_true", help="verify an installed archive")
    args = parser.parse_args()
    if not args.check:
        build(args.archive)
    check(args.archive)
    print("OK: %s" % args.archive)

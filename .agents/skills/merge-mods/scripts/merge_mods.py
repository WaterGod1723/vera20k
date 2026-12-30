#!/usr/bin/env python3
"""Merge standalone VERA20k mods into one combined mod folder.

Merges include roots, addon INIs, assets, per-locale strings and extensions.
Can also write a deterministic ZIP and install/activate the result in a profile.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ROOT_INCLUDES = {"rulesmd.ini", "artmd.ini"}
IGNORED_TOP_LEVEL = {
    "mod.ini", "mod-files.txt", "rules.ini", "art.ini",
    "strings.ini", "thumbs.db", "desktop.ini",
}


def fail(message: str) -> None:
    raise SystemExit("error: " + message)


def read_text(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        fail("cannot read %s as UTF-8: %s" % (path, error))


def parse_include_root(path: Path) -> list[str]:
    text = read_text(path)
    section = ""
    values = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section != "$include":
            continue
        if "=" not in line:
            fail("%s: malformed $Include line: %s" % (path, line))
        key, value = line.split("=", 1)
        if not key.strip().isdigit():
            fail("%s: $Include key is not numeric: %s" % (path, key))
        values.append(value.strip().strip('"'))
    if not values:
        fail("%s has no [$Include] entries" % path)
    return values


def parse_simple_ini(path: Path) -> dict[str, dict[str, str]]:
    text = read_text(path)
    result: dict[str, dict[str, str]] = {}
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            result.setdefault(section, {})
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        result.setdefault(section, {})[key.strip()] = value.strip()
    return result


def ci_get(table: dict[str, str], key: str) -> str | None:
    for name, value in table.items():
        if name.lower() == key.lower():
            return value
    return None


def safe_relative(base: Path, name: str) -> Path:
    relative = Path(name.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        fail("unsafe relative path %r in %s" % (name, base))
    path = (base / relative).resolve()
    root = base.resolve()
    if root != path and root not in path.parents:
        fail("path escapes mod folder: %s" % name)
    return relative


def merge_strings(sources: list[Path], output: Path) -> None:
    tags: dict[str, dict[str, str]] = {}
    for source in sources:
        for path in sorted(source.iterdir()):
            if not path.is_file():
                continue
            name = path.name.lower()
            if not (name == "strings.ini" or (name.startswith("strings.") and name.endswith(".ini"))):
                continue
            tag = "" if name == "strings.ini" else path.name[len("strings."):-len(".ini")]
            table = tags.setdefault(tag, {})
            section = ""
            for raw in read_text(path).splitlines():
                line = raw.strip()
                if not line or line.startswith(";"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    section = line[1:-1].strip().lower()
                    continue
                if section != "strings" or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                existing = table.get(key)
                if existing is not None and existing != value:
                    fail("conflicting string %s in %s" % (key, path))
                table[key] = value
    for tag, table in sorted(tags.items()):
        filename = "strings.ini" if tag == "" else "strings.%s.ini" % tag
        lines = ["[Strings]"] + ["%s=%s" % (key, value) for key, value in table.items()]
        (output / filename).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def mod_file_lines(files: dict[str, bytes]) -> bytes:
    lines = ["VERA20K mod files 1"]
    for name in sorted(files, key=str.upper):
        if name in {"mod.ini", "mod-files.txt", "strings.ini"} or (
            name.startswith("strings.") and name.endswith(".ini")
        ):
            continue
        data = files[name]
        lines.append("%s %d %s" % (hashlib.sha256(data).hexdigest(), len(data), name))
    return ("\n".join(lines) + "\n").encode("ascii")


def merge(args: argparse.Namespace) -> dict[str, bytes]:
    sources = [Path(p).resolve() for p in args.source]
    if len(sources) < 2:
        fail("give at least two --source mod folders")
    for source in sources:
        if not (source / "mod.ini").is_file():
            fail("missing mod.ini in %s" % source)

    output = Path(args.output).resolve()
    if output.exists():
        if any(output.iterdir()) and not args.replace:
            fail("output folder is not empty: %s (pass --replace)" % output)
        if args.replace:
            shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    rules_additions: list[str] = []
    art_additions: list[str] = []
    copied: dict[str, bytes] = {}
    extensions: dict[str, str] = {}
    about_parts = []
    for source in sources:
        meta = parse_simple_ini(source / "mod.ini")
        files = meta.get("files", {})
        rules_root = ci_get(files, "rules")
        art_root = ci_get(files, "art")
        if not rules_root or not art_root:
            fail("%s/mod.ini needs [Files] Rules= and Art=" % source)
        for name, value in meta.get("extensions", {}).items():
            existing = extensions.get(name)
            if existing is not None and existing.lower() != value.lower():
                fail("conflicting extension %s: %s vs %s" % (name, existing, value))
            extensions[name] = value
        if not args.about:
            about = ci_get(meta.get("mod", {}), "about") or ""
            if about:
                about_parts.append(about)

        roots = {
            "rules": (rules_root, rules_additions),
            "art": (art_root, art_additions),
        }
        skip = {rules_root.replace("\\", "/").lower(), art_root.replace("\\", "/").lower()}
        skip.update(IGNORED_TOP_LEVEL)
        for kind, (root_name, additions) in roots.items():
            root_relative = safe_relative(source, root_name)
            root_path = source / root_relative
            if not root_path.is_file():
                fail("missing root INI %s in %s" % (root_name, source))
            for entry in parse_include_root(root_path):
                relative = safe_relative(source, entry)
                rel_key = relative.as_posix()
                if rel_key.lower() in ROOT_INCLUDES:
                    continue
                if not (source / relative).is_file():
                    fail("%s includes missing file %s" % (root_path, rel_key))
                if rel_key not in additions:
                    additions.append(rel_key)

        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            rel_key = relative.as_posix()
            lowered = rel_key.lower()
            if lowered in skip or lowered.startswith("."):
                continue
            if lowered.startswith("strings.") and lowered.endswith(".ini"):
                continue
            data = path.read_bytes()
            existing = copied.get(rel_key)
            if existing is not None and existing != data:
                fail("both mods provide different %s" % rel_key)
            copied[rel_key] = data

    for key, entries in (("rules", rules_additions), ("art", art_additions)):
        base = "rulesmd.ini" if key == "rules" else "artmd.ini"
        lines = ["[$Include]", "1=" + base]
        for index, entry in enumerate(entries, 2):
            lines.append("%d=%s" % (index, entry))
        (output / (key + ".ini")).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    for rel_key, data in copied.items():
        target = output / rel_key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    merge_strings(sources, output)

    about = args.about or " ".join(about_parts).strip() or "Combined VERA20K mod."
    mod_lines = [
        "[Mod]",
        "Name=%s" % args.name,
        "Version=1.0",
        "Author=VERA20K contributors",
        "About=%s" % about,
        "",
        "[Files]",
        "Rules=rules.ini",
        "Art=art.ini",
    ]
    if extensions:
        mod_lines += ["", "[Extensions]"]
        mod_lines += ["%s=%s" % item for item in extensions.items()]
    (output / "mod.ini").write_bytes(("\n".join(mod_lines) + "\n").encode("utf-8"))

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "mod-files.txt":
            files[path.relative_to(output).as_posix()] = path.read_bytes()
    manifest = mod_file_lines(files)
    (output / "mod-files.txt").write_bytes(manifest)
    files["mod-files.txt"] = manifest
    return files


def write_zip(archive: Path, files: dict[str, bytes]) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w") as package:
        for name in sorted(files):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            package.writestr(entry, files[name], compress_type=zipfile.ZIP_DEFLATED)


def install_profile(profile: Path, folder: str, files: dict[str, bytes], replace: bool) -> None:
    destination = profile / "Mods" / folder
    if destination.exists():
        if not replace:
            fail("profile mod folder exists: %s (pass --replace)" % destination)
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print("installed:", destination)


def activate_profile(profile: Path, folder: str) -> None:
    ini_path = profile / "VERA.INI"
    if not ini_path.is_file():
        fail("profile VERA.INI not found: %s" % ini_path)
    raw = ini_path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    out: list[str] = []
    section = None
    found_paths = False
    set_mod = False

    def insert_mod() -> None:
        nonlocal set_mod
        out.append("Mod=" + folder)
        set_mod = True

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if section == "paths" and not set_mod:
                insert_mod()
            section = stripped[1:-1].strip().lower()
            if section == "paths":
                found_paths = True
            out.append(line)
            continue
        if section == "paths" and stripped.lower().startswith("mod="):
            if not set_mod:
                insert_mod()
            continue
        out.append(line)
    if section == "paths" and not set_mod:
        insert_mod()
    if not found_paths:
        while out and out[-1] == "":
            out.pop()
        out += ["", "[Paths]", "Mod=" + folder]
    while out and out[-1] == "":
        out.pop()
    text = newline.join(out) + newline
    ini_path.write_bytes(text.encode("utf-8"))
    print("activated:", ini_path, "Mod=" + folder)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True,
                        help="source mod folder (repeat in include order)")
    parser.add_argument("--output", required=True, help="merged repo mod folder")
    parser.add_argument("--name", required=True, help="mod.ini Name=")
    parser.add_argument("--about", default="", help="mod.ini About=")
    parser.add_argument("--zip", type=Path, help="also write a deterministic ZIP")
    parser.add_argument("--install-profile", type=Path,
                        help="copy the merged mod into <profile>/Mods/<folder>")
    parser.add_argument("--activate-profile", type=Path,
                        help="set [Paths] Mod=<folder> in <profile>/VERA.INI")
    parser.add_argument("--replace", action="store_true",
                        help="replace an existing output or profile mod folder")
    args = parser.parse_args()
    folder = Path(args.output).name
    if not folder or any(c in folder for c in '/\\:*?"<>|'):
        fail("--output must end in a valid folder name")
    files = merge(args)
    if args.zip:
        write_zip(args.zip, files)
        print("wrote:", args.zip)
    if args.install_profile:
        install_profile(args.install_profile, folder, files, args.replace)
    if args.activate_profile:
        activate_profile(args.activate_profile, folder)
    print("merged:", Path(args.output).resolve(), "(%d files)" % len(files))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as error:
        fail(str(error))

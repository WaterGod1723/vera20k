"""Read and edit VERA20k mod INI files without disturbing their layout.

The module is deliberately dependency-free.  It understands the small subset
of the engine's INI dialect a mod-debugging tool needs: sections, ``Key=Value``
entries, ``;`` comments, ``$Include`` lists and case-insensitive names.  Edits
keep the file's encoding, line endings and every untouched line verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re


INCLUDE_SECTION = "$INCLUDE"
TYPE_LIST_SECTIONS = {
    "VEHICLETYPES": "unit",
    "INFANTRYTYPES": "infantry",
    "AIRCRAFTTYPES": "aircraft",
    "BUILDINGTYPES": "structure",
}
# Keys whose production home is the ART section rather than the rules section.
# Used only as a hint for ``--domain auto``; callers can always name a domain.
ART_KEYS = frozenset({
    "VOXEL", "MODEL", "MODELSIZE", "TURROFFSET", "TURTOFFSET", "CAMEO",
    "CAMEOPICTURE", "CAMEO_PICTURE", "NEWTHEATER", "REMAPABLE", "REMAPCOLOR",
    "USECOLORFROM", "OWNERDRAW", "PALETTE", "SHADOW", "SHADOWINDEX",
    "TURRETOFFSET", "TURRETANIM", "BARREL", "TURRET", "SPEED", "WALKING",
    "SEQ", "START", "STOP", "PIPS", "PIPSCALE", "OCCLUSION",
    "ISSELECTABLE", "SIZESELECTIONBRACKET", "PIXELSELECTIONBRACKETDELTA",
    "PIXELSELECTIONBRACKET", "BODYLENGTH", "BARREL_LENGTH", "TURBLENGTH",
    "TURBHEIGHT", "MINZ", "MAXZ", "BUILDINGANIM", "ACTIVEANIM",
    "IDLEANIM", "PRODUCEANIM", "CAPTUREDANIM", "BOUNCINGANIM",
    "SPECIALFRAMES", "TURRETSPINS", "PRIMARYFIREFLH", "SECONDARYFIREFLH",
    "ELITEPRIMARYFIREFLH", "ELITESECONDARYFIREFLH", "WEAPON1FIREFLH",
    "WEAPON2FIREFLH", "FIRINGANIM", "FIRINGANIMDELTA", "MUZZLEFLASH",
    "MUZZLEFLASHES", "VETERANMUZZLEFLASH", "ELITEMUZZLEFLASH",
})


class ModError(Exception):
    """An invalid or unreadable mod or INI edit."""


def _strip_comment(text: str) -> str:
    """Drop an INI line comment that is not inside quotes."""
    quote: str | None = None
    for index, char in enumerate(text):
        if char in ('"', "'"):
            quote = None if quote == char else (char if quote is None else quote)
        elif char == ';' and quote is None:
            return text[:index]
    return text


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse INI text into ``{SECTION: {KEY: value}}`` (upper-case names)."""
    sections: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(';'):
            continue
        if line.startswith('[') and line.endswith(']'):
            name = line[1:-1].strip().upper()
            current = sections.setdefault(name, {})
            continue
        if current is None or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip().upper()
        value = _strip_comment(value).strip()
        if key:
            current[key] = value
    return sections


def decode_ini(raw: bytes) -> tuple[str, str, bool]:
    """Decode bytes preserving the original encoding and BOM presence."""
    bom = raw.startswith(b'\xef\xbb\xbf')
    payload = raw[3:] if bom else raw
    for encoding in ('utf-8', 'cp1252', 'latin-1'):
        try:
            return payload.decode(encoding), encoding, bom
        except UnicodeDecodeError:
            continue
    return payload.decode('latin-1'), 'latin-1', bom


def encode_ini(text: str, encoding: str, bom: bool) -> bytes:
    data = text.encode(encoding)
    return b'\xef\xbb\xbf' + data if bom else data


def read_text(path: Path) -> tuple[str, str, bool]:
    return decode_ini(path.read_bytes())


def write_text(path: Path, text: str, encoding: str, bom: bool) -> None:
    path.write_bytes(encode_ini(text, encoding, bom))


def newline_of(text: str) -> str:
    return '\r\n' if '\r\n' in text else '\n'


def find_child_ci(folder: Path, name: str) -> Path | None:
    """Resolve ``name`` inside ``folder`` case-insensitively, without escaping."""
    wanted = name.replace('\\', '/')
    if not wanted or wanted.startswith('/') or ':' in wanted or '..' in wanted.split('/'):
        return None
    candidate = folder / Path(*wanted.split('/'))
    if candidate.exists():
        return candidate
    current = folder
    for part in wanted.split('/'):
        if not current.is_dir():
            return None
        found = None
        for entry in current.iterdir():
            if entry.name.casefold() == part.casefold():
                found = entry
                break
        if found is None:
            return None
        current = found
    return current


@dataclass
class IniFile:
    path: Path
    domain: str
    text: str
    encoding: str
    bom: bool
    sections: dict[str, dict[str, str]] = field(default_factory=dict)

    def value(self, section: str, key: str) -> str | None:
        return self.sections.get(section.upper(), {}).get(key.upper())


@dataclass
class ModLayout:
    root: Path
    mod_ini: Path
    meta: dict[str, dict[str, str]]
    files: list[IniFile] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def meta_value(self, section: str, key: str) -> str | None:
        return self.meta.get(section.upper(), {}).get(key.upper())

    @property
    def name(self) -> str:
        return self.meta_value("Mod", "Name") or self.root.name

    @property
    def version(self) -> str:
        return self.meta_value("Mod", "Version") or ""

    @property
    def rules_root_name(self) -> str:
        return self.meta_value("Files", "Rules") or "rulesmd.ini"

    @property
    def art_root_name(self) -> str:
        return self.meta_value("Files", "Art") or "artmd.ini"

    def domain_files(self, domain: str) -> list[IniFile]:
        return [item for item in self.files if item.domain == domain]

    def sections(self, domain: str) -> dict[str, dict[str, str]]:
        """Merge all files of one domain in include order (later wins)."""
        merged: dict[str, dict[str, str]] = {}
        for item in self.domain_files(domain):
            for name, values in item.sections.items():
                merged.setdefault(name, {}).update(values)
        return merged

    def effective(self, section: str, domain: str) -> dict[str, tuple[str, Path]]:
        """Values of one section with the file that last set each key."""
        result: dict[str, tuple[str, Path]] = {}
        for item in self.domain_files(domain):
            for key, value in item.sections.get(section.upper(), {}).items():
                result[key] = (value, item.path)
        return result

    def defining_file(self, section: str, domain: str) -> IniFile | None:
        wanted = section.upper()
        for item in reversed(self.domain_files(domain)):
            if wanted in item.sections:
                return item
        return None

    def declared_types(self) -> list["DeclaredType"]:
        """Types registered by this mod's ``[VehicleTypes]``-style sections."""
        result: list[DeclaredType] = []
        seen: set[tuple[str, str]] = set()
        for item in self.domain_files("rules"):
            for section, kind in TYPE_LIST_SECTIONS.items():
                for alias, unit_id in item.sections.get(section, {}).items():
                    unit_id = unit_id.strip()
                    if not unit_id:
                        continue
                    key = (kind, unit_id.upper())
                    if key in seen:
                        continue
                    seen.add(key)
                    result.append(DeclaredType(kind=kind, type_id=unit_id,
                                               alias=alias, path=item.path))
        return result


@dataclass(frozen=True)
class DeclaredType:
    kind: str
    type_id: str
    alias: str
    path: Path


def _include_names(sections: dict[str, dict[str, str]]) -> list[str]:
    entries = sections.get(INCLUDE_SECTION, {})
    ordered: list[str] = []
    numeric: list[tuple[int, str]] = []
    for key, value in entries.items():
        if not value.strip():
            continue
        if key.isdigit():
            numeric.append((int(key), value.strip()))
        else:
            ordered.append(value.strip())
    numeric.sort()
    return ordered + [name for _, name in numeric]


def load_mod_folder(root: Path | str) -> ModLayout:
    root = Path(root).resolve()
    if not root.is_dir():
        raise ModError(f"mod folder does not exist: {root}")
    mod_ini = find_child_ci(root, "mod.ini")
    if mod_ini is None:
        raise ModError(f"no mod.ini in {root}")
    text, _, _ = read_text(mod_ini)
    meta = parse_ini(text)
    layout = ModLayout(root=root, mod_ini=mod_ini, meta=meta)

    for domain, root_name in (("rules", layout.rules_root_name),
                              ("art", layout.art_root_name)):
        seen: set[Path] = set()

        def visit(name: str, parent: Path, depth: int) -> None:
            if depth > 32:
                layout.warnings.append(f"{domain} include chain is deeper than 32 files at {name}")
                return
            path = find_child_ci(parent, name)
            if path is None:
                # rulesmd.ini/artmd.ini usually live in the retail install and are
                # intentionally absent from an addon mod.  Other missing files are
                # worth reporting.
                if name.casefold() not in ("rulesmd.ini", "artmd.ini"):
                    layout.warnings.append(
                        f"{domain} file {name!r} is referenced but not present in the mod folder")
                return
            if path.is_dir() or path.suffix.casefold() not in (".ini", ".txt"):
                return
            resolved = path.resolve()
            if resolved in seen:
                return
            seen.add(resolved)
            file_text, encoding, bom = read_text(path)
            sections = parse_ini(file_text)
            layout.files.append(IniFile(path=path, domain=domain, text=file_text,
                                        encoding=encoding, bom=bom, sections=sections))
            for child in _include_names(sections):
                visit(child, path.parent, depth + 1)

        root_path = find_child_ci(root, root_name)
        if root_path is None:
            layout.warnings.append(
                f"mod.ini [Files] {domain.title()} names {root_name!r}, which is not in the mod folder")
        else:
            # The root itself may include retail's base INI and addon files.
            visit(root_name, root, 0)
    if not layout.domain_files("rules") and not layout.domain_files("art"):
        raise ModError(f"{root} has neither a readable rules root nor an art root")
    return layout


def art_key_hint(key: str) -> bool:
    upper = key.upper()
    return upper in ART_KEYS or upper.endswith("FIREFLH")


def choose_domain(layout: ModLayout, section: str, key: str,
                  requested: str = "auto") -> str:
    if requested in ("rules", "art"):
        return requested
    key = key.strip()
    hint = art_key_hint(key)
    in_rules = layout.defining_file(section, "rules") is not None
    in_art = layout.defining_file(section, "art") is not None
    if hint and in_art:
        return "art"
    if in_rules and not in_art:
        return "rules"
    if in_art and not in_rules:
        return "art"
    return "art" if hint else "rules"


def update_ini_text(text: str, section: str, key: str, value: str) -> tuple[str, str | None]:
    """Set ``[section] key=value``; return (new text, previous value or None).

    Duplicate sections are merged by the INI reader, so the last matching key
    across all blocks of the section wins and is the one replaced here.
    """
    newline = newline_of(text)
    lines = text.splitlines(keepends=True)
    section_upper = section.strip().upper()
    key_pattern = re.compile(
        r'^(\s*)(' + re.escape(key.strip()) + r')(\s*=\s*)(.*?)(\r?\n)?$',
        re.IGNORECASE)

    # Find every content range of the target section, including duplicates.
    blocks: list[tuple[int, int]] = []
    block_start: int | None = None
    for index, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            if block_start is not None:
                blocks.append((block_start, index))
                block_start = None
            if stripped[1:-1].strip().upper() == section_upper:
                block_start = index + 1
    if block_start is not None:
        blocks.append((block_start, len(lines)))

    if not blocks:
        prefix = newline if text and not text.endswith(('\n', '\r')) else ''
        addition = f"{prefix}[{section.strip()}]{newline}{key.strip()}={value}{newline}"
        return text + addition, None

    last_match: tuple[int, re.Match[str]] | None = None
    for start, end in blocks:
        for index in range(start, end):
            match = key_pattern.match(lines[index])
            if match:
                last_match = (index, match)

    if last_match is not None:
        index, match = last_match
        old = _strip_comment(match.group(4)).strip()
        ending = match.group(5) or ''
        # Keep the spelling of the existing key rather than the caller's case.
        new_line = f"{match.group(1)}{match.group(2)}{match.group(3)}{value}{ending}"
        lines[index] = new_line
        return ''.join(lines), old

    start, end = blocks[-1]
    insert_at = end
    while insert_at > start and not lines[insert_at - 1].strip():
        insert_at -= 1
    line = f"{key.strip()}={value}{newline}"
    if insert_at == len(lines) and lines and not lines[-1].endswith(('\n', '\r')):
        lines[-1] += newline
    lines.insert(insert_at, line)
    return ''.join(lines), None


def edit_file(path: Path, section: str, key: str, value: str) -> tuple[str, str | None]:
    text, encoding, bom = read_text(path)
    new_text, old = update_ini_text(text, section, key, value)
    if new_text != text:
        write_text(path, new_text, encoding, bom)
    return new_text, old


def section_lines(path: Path, section: str) -> dict[str, str]:
    text, _, _ = read_text(path)
    return parse_ini(text).get(section.upper(), {})

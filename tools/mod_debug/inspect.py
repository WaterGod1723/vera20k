"""Static inspection of a combat unit defined by a VERA20k mod."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from . import ini


# Enough stock type names to choose the right map section for common targets.
STOCK_INFANTRY = frozenset({
    "E1", "E2", "SHK", "DESO", "INIT", "BRUTE", "VIRUS", "SNIPE", "GGI",
    "FLAKT", "TANY", "CLEG", "SPY", "ENGINEER", "CTECH", "WEEDGUY", "GHOST",
    "BORIS", "TERROR", "CCOMAND", "PTROOP", "ADOG", "DOG", "PRES", "SS",
    "VLADIMIR", "YURI", "YURIPR",
})
STOCK_AIRCRAFT = frozenset({
    "ZEP", "BEAG", "ORCA", "HIND", "BLACK", "BPLN", "SHAD", "KIROV",
    "HARV", "HORNET", "ASW", "DRON", "DISK", "SCHO", "ADRON", "KARV",
})
STOCK_STRUCTURES = frozenset({
    "GACNST", "NACNST", "YACNST", "GAPOWR", "NAPOWR", "YAPOWR", "GAREFN",
    "NAREFN", "YAREFN", "GAWEAP", "NAWEAP", "YAWEAP", "GAPILE", "NAHAND",
    "YABRCK", "GAAIRC", "NARADR", "NATECH", "YATECH", "GAYARD", "NAYARD",
    "YAYARD", "GATECH", "NATBNK", "NAPSIS", "GADEPT", "NADEPT", "YADEPT",
})


@dataclass
class UnitInfo:
    type_id: str
    kind: str
    name: str = ""
    tooltip: str = ""
    rules: dict[str, tuple[str, str]] = field(default_factory=dict)
    art: dict[str, tuple[str, str]] = field(default_factory=dict)
    weapons: dict[str, dict] = field(default_factory=dict)
    projectiles: dict[str, dict] = field(default_factory=dict)
    warheads: dict[str, dict] = field(default_factory=dict)
    strings: dict[str, str] = field(default_factory=dict)
    assets: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def rules_value(self, key: str, default: str | None = None) -> str | None:
        item = self.rules.get(key.upper())
        return item[0] if item else default

    def art_value(self, key: str, default: str | None = None) -> str | None:
        item = self.art.get(key.upper())
        return item[0] if item else default

    def is_naval(self) -> bool:
        return (self.rules_value("NAVAL", "").lower() in ("yes", "true", "1")
                or self.rules_value("MOVEMENTZONE", "").lower() == "water"
                or self.rules_value("SPEEDTYPE", "").lower() == "float")

    def to_dict(self) -> dict:
        return {
            "type_id": self.type_id,
            "kind": self.kind,
            "name": self.name,
            "tooltip": self.tooltip,
            "rules": {key: {"value": value, "file": path}
                      for key, (value, path) in self.rules.items()},
            "art": {key: {"value": value, "file": path}
                    for key, (value, path) in self.art.items()},
            "weapons": self.weapons,
            "projectiles": self.projectiles,
            "warheads": self.warheads,
            "strings": self.strings,
            "assets": self.assets,
            "warnings": self.warnings,
        }


_WEAPON_ONLY_KEYS = frozenset({
    "DAMAGE", "ROF", "BURST", "PROJECTILE", "WARHEAD", "MINIMUMRANGE", "ANIM",
})
_UNIT_SECTION_KEYS = frozenset({
    "STRENGTH", "ARMOR", "SPEEDTYPE", "COST", "PRIMARY", "SECONDARY", "SIGHT",
})


def weapon_key_hint(key: str) -> bool:
    """True for keys that almost always belong to a weapon section."""
    upper = key.upper()
    if upper in _WEAPON_ONLY_KEYS:
        return True
    return upper.startswith("BURSTDELAY") and upper[len("BURSTDELAY"):].isdigit()


def unit_key_mismatches(layout: ini.ModLayout, section: str,
                        keys: list[str]) -> list[str]:
    """Return weapon-ish keys supplied for a section that looks like a unit."""
    section_upper = section.upper()
    declared = {item.type_id.upper() for item in layout.declared_types()}
    section_rules = set(layout.effective(section, "rules"))
    looks_like_unit = section_upper in declared or bool(section_rules & _UNIT_SECTION_KEYS)
    if not looks_like_unit:
        return []
    return [key for key in keys if weapon_key_hint(key)]


def _flat(values: dict[str, tuple[str, Path]]) -> dict[str, tuple[str, str]]:
    return {key: (value, str(path)) for key, (value, path) in values.items()}


def stock_kind(type_id: str) -> str:
    upper = type_id.upper()
    if upper in STOCK_INFANTRY:
        return "infantry"
    if upper in STOCK_AIRCRAFT:
        return "aircraft"
    if upper in STOCK_STRUCTURES:
        return "structure"
    if upper:
        # Most stock combat vehicles and almost all modded combat units are Units.
        return "unit"
    return "unknown"


def kind_of(layout: ini.ModLayout, type_id: str) -> str:
    upper = type_id.upper()
    for item in layout.declared_types():
        if item.type_id.upper() == upper:
            return item.kind
    return stock_kind(type_id)


def _read_strings(layout: ini.ModLayout) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for path in sorted(layout.root.glob("strings*.ini")):
        if not path.is_file():
            continue
        text, _, _ = ini.read_text(path)
        sections = ini.parse_ini(text)
        strings = sections.get("STRINGS", {})
        if strings:
            result[path.name] = strings
    return result


def _find_strings(tables: dict[str, dict[str, str]], keys: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for filename, table in tables.items():
        for key in keys:
            wanted = key.upper()
            for real_key, value in table.items():
                if real_key == wanted:
                    found[f"{filename}:{key}"] = value
                    break
    return found


def _lookup_section(layout: ini.ModLayout, name: str) -> tuple[dict[str, str], str]:
    effective = layout.effective(name, "rules")
    if not effective:
        return {}, "retail/unknown"
    return {key: value for key, (value, _) in effective.items()}, "mod"


def _check_asset(layout: ini.ModLayout, relative: str) -> dict:
    resolved = ini.find_child_ci(layout.root, relative)
    return {
        "name": relative,
        "present_in_mod": bool(resolved and resolved.is_file()),
        "path": str(resolved) if resolved and resolved.is_file() else None,
    }


def resolve_unit(layout: ini.ModLayout, type_id: str) -> UnitInfo:
    type_id = type_id.strip()
    if not type_id:
        raise ini.ModError("unit type id is empty")
    kind = kind_of(layout, type_id)
    effective_rules = layout.effective(type_id, "rules")
    info = UnitInfo(type_id=type_id, kind=kind,
                    rules=_flat(effective_rules))

    image = info.rules_value("IMAGE") or type_id
    art_section = image
    effective_art = layout.effective(art_section, "art")
    if not effective_art and image.upper() != type_id.upper():
        art_section = type_id
        effective_art = layout.effective(art_section, "art")
    if not effective_art:
        art_section = image
        effective_art = layout.effective(art_section, "art")
    info.art = _flat(effective_art)
    if effective_art:
        image = info.art_value("IMAGE") or image

    strings = _read_strings(layout)
    labels = _find_strings(strings, [f"NAME:{type_id}", f"STT:{type_id}"])
    info.strings = labels
    for key, value in labels.items():
        if key.endswith(f":NAME:{type_id.upper()}"):
            info.name = value
        if key.endswith(f":STT:{type_id.upper()}"):
            info.tooltip = value
    if not info.name:
        info.name = info.rules_value("UINAME") or info.rules_value("NAME") or type_id

    # Weapons are looked up from the unit's rules section.  Indexed gunner
    # turrets use Weapon1..N; ordinary two-slot units use Primary/Secondary.
    weapon_keys = ["PRIMARY", "SECONDARY", "ELITEPRIMARY", "ELITESECONDARY"]
    weapon_keys += [f"WEAPON{index}" for index in range(1, 9)]
    seen_weapons: set[str] = set()
    warnings: list[str] = []
    for key in weapon_keys:
        weapon_name = info.rules_value(key)
        if not weapon_name or weapon_name.upper() in seen_weapons:
            continue
        seen_weapons.add(weapon_name.upper())
        weapon, source = _lookup_section(layout, weapon_name)
        entry = {"slot": key, "name": weapon_name, "source": source,
                 "values": weapon, "projectile": None, "warhead": None}
        projectile_name = weapon.get("PROJECTILE")
        if projectile_name:
            projectile, psource = _lookup_section(layout, projectile_name)
            info.projectiles[projectile_name.upper()] = {
                "name": projectile_name, "source": psource, "values": projectile,
                "referenced_by": [weapon_name],
            }
            entry["projectile"] = projectile_name
            if not projectile:
                warnings.append(
                    f"weapon {weapon_name} uses projectile {projectile_name}, which is not defined in the mod")
        warhead_name = weapon.get("WARHEAD")
        if warhead_name:
            warhead, wsource = _lookup_section(layout, warhead_name)
            info.warheads[warhead_name.upper()] = {
                "name": warhead_name, "source": wsource, "values": warhead,
                "referenced_by": [weapon_name],
            }
            entry["warhead"] = warhead_name
            if not warhead:
                warnings.append(
                    f"weapon {weapon_name} uses warhead {warhead_name}, which is not defined in the mod")
        if not weapon:
            warnings.append(
                f"unit {type_id} references weapon {weapon_name}, which is not defined in the mod")
        info.weapons[weapon_name.upper()] = entry

    # Asset references in the art section.
    for key, relative in (("MODEL", info.art_value("MODEL")),
                          ("CAMEO_PICTURE", info.art_value("CAMEO_PICTURE")
                           or info.art_value("CAMEOPICTURE"))):
        if relative:
            info.assets.append(_check_asset(layout, relative))
    if info.art_value("VOXEL", "").lower() in ("yes", "true", "1"):
        for suffix in (".vxl", ".hva"):
            info.assets.append(_check_asset(layout, image + suffix))
    if image:
        # SHP or PNG picture named by Image= (or the type id).
        for suffix in (".shp", ".png"):
            candidate = ini.find_child_ci(layout.root, image + suffix)
            if candidate and candidate.is_file():
                info.assets.append({"name": image + suffix,
                                    "present_in_mod": True,
                                    "path": str(candidate)})

    # Pitfall checks distilled from docs and the mod-unit workflow.
    if info.rules_value("SPEEDTYPE", "").lower() == "water":
        warnings.append("SpeedType=Water is invalid; ships use SpeedType=Float")
    if info.rules_value("MOVEMENTZONE", "").lower() == "subterannean":
        warnings.append("MovementZone=Subterannean is misspelled; use Subterranean")
    turret_count = info.rules_value("TURRETCOUNT")
    if turret_count and turret_count.strip() not in ("", "0"):
        if info.rules_value("PRIMARY") or info.rules_value("SECONDARY"):
            warnings.append(
                "TurretCount>0 selects indexed Weapon1..N slots; Primary/Secondary are ignored")
    for key, (_, path) in info.rules.items():
        if key.endswith("FIREFLH"):
            warnings.append(
                f"{key} is in the rules section ({Path(path).name}); *FireFLH belongs in ART")
    for projectile in info.projectiles.values():
        values = projectile["values"]
        if (values.get("VERTICAL", "").lower() in ("yes", "true", "1")
                and values.get("ROT", "0") not in ("", "0")
                and values.get("COLDLAUNCH", "").lower() not in ("yes", "true", "1")):
            warnings.append(
                f"projectile {projectile['name']} combines Vertical=yes with ROT>0; "
                "use ColdLaunch=yes for a cold launch")
    if (not info.weapons
            and info.rules_value("PRIMARY") is None
            and info.rules_value("SECONDARY") is None
            and kind in ("unit", "infantry", "aircraft")):
        warnings.append(f"unit {type_id} defines no Primary/Secondary weapon in the mod")
    if f"NAME:{type_id}" not in labels and f"STT:{type_id}" not in labels:
        # A declared unit without a label may still have one in a full rules copy.
        if any(item.type_id.upper() == type_id.upper() for item in layout.declared_types()):
            warnings.append(f"strings.ini has no NAME:{type_id} / STT:{type_id} label")
    info.warnings = warnings
    return info


def auto_unit(layout: ini.ModLayout) -> str:
    declared = layout.declared_types()
    unique: dict[str, ini.DeclaredType] = {}
    for item in declared:
        unique.setdefault(item.type_id.upper(), item)
    if len(unique) == 1:
        return next(iter(unique.values())).type_id
    if not unique:
        raise ini.ModError(
            "no [VehicleTypes]/[InfantryTypes]/[AircraftTypes]/[BuildingTypes] "
            "entries in this mod; pass --unit")
    listing = ", ".join(f"{item.type_id} ({item.kind})" for item in unique.values())
    raise ini.ModError(f"this mod declares several types; pass --unit: {listing}")


def inspect_mod(layout: ini.ModLayout, unit_id: str | None = None) -> dict:
    declared = []
    seen = set()
    for item in layout.declared_types():
        key = (item.kind, item.type_id.upper())
        if key in seen:
            continue
        seen.add(key)
        declared.append({"type_id": item.type_id, "kind": item.kind,
                         "alias": item.alias, "file": str(item.path)})
    report: dict = {
        "mod": {
            "root": str(layout.root),
            "name": layout.name,
            "version": layout.version,
            "about": layout.meta_value("Mod", "About") or "",
            "author": layout.meta_value("Mod", "Author") or "",
            "extensions": layout.meta.get("EXTENSIONS", {}),
            "rules_root": layout.rules_root_name,
            "art_root": layout.art_root_name,
            "files": [
                {"path": str(item.path), "domain": item.domain,
                 "sections": len(item.sections)}
                for item in layout.files
            ],
            "warnings": layout.warnings,
        },
        "declared_types": declared,
        "unit": None,
    }
    if unit_id is None:
        unique = {item["type_id"].upper() for item in declared}
        if len(unique) == 1:
            unit_id = declared[0]["type_id"]
    if unit_id is not None:
        report["unit"] = resolve_unit(layout, unit_id).to_dict()
    return report


_ART_ROWS = (
    ("Voxel", ("VOXEL", "MODEL", "MODELSIZE", "TURROFFSET", "TURRETOFFSET")),
    ("Fire offsets", tuple(key for key in sorted(ini.ART_KEYS) if key.endswith("FIREFLH"))),
    ("Pictures", ("CAMEOPICTURE", "CAMEO_PICTURE", "IMAGE")),
)


def format_inspect(report: dict) -> str:
    mod = report["mod"]
    lines = [f"Mod: {mod['name']} {mod['version']}".rstrip(),
             f"  folder: {mod['root']}",
             f"  rules root: {mod['rules_root']}  art root: {mod['art_root']}"]
    if mod.get("about"):
        lines.append(f"  about: {mod['about']}")
    for item in mod["files"]:
        lines.append(f"  {item['domain']:5} {item['path']} ({item['sections']} sections)")
    for warning in mod["warnings"]:
        lines.append(f"  warning: {warning}")
    declared = report.get("declared_types") or []
    if declared:
        lines.append("Declared types:")
        for item in declared:
            lines.append(f"  {item['type_id']} ({item['kind']}) -> {item['file']}")
    unit = report.get("unit")
    if not unit:
        lines.append("Unit: pass --unit <ID> to inspect its resolved data")
        return "\n".join(lines)
    lines.append(f"Unit: {unit['type_id']}  [{unit['kind']}]  {unit['name']}")
    if unit["tooltip"]:
        lines.append(f"  tooltip: {unit['tooltip']}")
    if unit["rules"]:
        lines.append("Rules (last value in include chain):")
        for key in sorted(unit["rules"]):
            value, path = unit["rules"][key]["value"], unit["rules"][key]["file"]
            lines.append(f"  {key}={value}  [{Path(path).name}]")
    if unit["art"]:
        lines.append("Art:")
        for key in sorted(unit["art"]):
            value, path = unit["art"][key]["value"], unit["art"][key]["file"]
            lines.append(f"  {key}={value}  [{Path(path).name}]")
    for weapon in unit["weapons"].values():
        lines.append(f"Weapon {weapon['name']} ({weapon['source']}, slot {weapon['slot']}):")
        for key in sorted(weapon["values"]):
            lines.append(f"  {key}={weapon['values'][key]}")
        if weapon["projectile"]:
            projectile = unit["projectiles"].get(weapon["projectile"].upper())
            if projectile:
                lines.append(f"  Projectile {projectile['name']} ({projectile['source']}):")
                for key in sorted(projectile["values"]):
                    lines.append(f"    {key}={projectile['values'][key]}")
        if weapon["warhead"]:
            warhead = unit["warheads"].get(weapon["warhead"].upper())
            if warhead:
                lines.append(f"  Warhead {warhead['name']} ({warhead['source']}):")
                for key in sorted(warhead["values"]):
                    lines.append(f"    {key}={warhead['values'][key]}")
    if unit["strings"]:
        lines.append("Strings:")
        for key, value in sorted(unit["strings"].items()):
            lines.append(f"  {key} = {value}")
    if unit["assets"]:
        lines.append("Referenced art files:")
        for asset in unit["assets"]:
            state = "in mod" if asset["present_in_mod"] else "not in mod (retail or missing)"
            lines.append(f"  {asset['name']}: {state}")
    for warning in unit["warnings"]:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)

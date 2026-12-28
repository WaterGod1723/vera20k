"""Build a deterministic 1v1 combat scene, run VERA20k's map capture, analyze it."""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import ini
from . import png

SIMULATION_HZ = 45.0
HUMAN_OWNER = "VERA-OBSERVER"
COMPUTER_OWNER = "Computer1"
HUMAN_TOKEN = "<human player>"
COMPUTER_TOKEN = "Computer"
WIDTH = 800
HEIGHT = 600
DEFAULT_TICKS = 180
DEFAULT_FIGHT_TICKS = 450
# In tools/map_observation/examples/ai_dred_bombard.map the lake is roughly
# x=30..55, y=44..52 and clear ground lies at x>=56.  Keep both pairs away
# from the map edge and from each other's water/land boundary.  The naval
# attacker cell is close enough to shore that a typical 9-11 cell weapon can
# reach a land target without waiting for the ship to sail into range.
LAND_ATTACKER_CELL = (57, 48)
LAND_TARGET_CELL = (60, 48)
WATER_ATTACKER_CELL = (48, 47)
WATER_TARGET_CELL = (51, 47)
NAVAL_TO_LAND_TARGET_CELL = (57, 47)
LAND_TO_NAVAL_TARGET_CELL = (51, 47)

DENIED_ENVIRONMENT = (
    "RA2_QUICKPLAY", "RA2_QUICKPLAY_AI_COUNT", "RA2_QUICKPLAY_AI_DIFFICULTY",
    "RA2_QUICKPLAY_HOLD", "RA2_HOLD_MATCH_START", "RA2_DEV_SKIRMISH_SHELL",
    "RA2_DEBUG_SPAWN_UNITS", "RA2_DEBUG_SPAWN_MARCH", "RA2_DISABLE_LAT",
    "RA2_ENABLE_LAT", "RA2_DEBUG_CAMEO_PALETTES", "RA2_DEBUG_BRIDGE_RENDER_BUCKETS",
    "RA2_FORCE_TIB3_TO_TIB01", "RA2_TIB_ID_OFFSET", "RA2_FORCE_TIB_IMAGE",
    "RA2_DEBUG_MOUSE_CURSOR_SHEET", "RA2_NORMAL_COUNT", "RA2_NORMALS",
    "RA2_QUEUE_FRAME_MS", "RA2_DIR", "RA2_DUMP_SHROUD", "RA2_DEBUG_DEPTH_VIEW",
)


class CaptureError(Exception):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class Environment:
    game_dir: Path
    executable: Path
    repo: Path


def _config_game_dir(path: Path) -> str | None:
    try:
        text, _, _ = ini.read_text(path)
    except OSError:
        return None
    values = ini.parse_ini(text).get("PATHS", {})
    value = values.get("GAMEDIR")
    if not value:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    return value or None


def _has_game_archive(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    try:
        return any(entry.name.casefold() == "ra2md.mix" for entry in folder.iterdir())
    except OSError:
        return False


def _environment_state_path(repo: Path) -> Path:
    return repo / "target" / "mod-debug" / "environment.json"


def _remembered_environment(repo: Path) -> dict:
    try:
        data = json.loads(_environment_state_path(repo).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _remember_environment(repo: Path, game_dir: Path, executable: Path) -> None:
    try:
        path = _environment_state_path(repo)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "game_dir": str(game_dir),
            "executable": str(executable),
        }, indent=2), encoding="utf-8")
    except OSError:
        pass


def _config_candidates(repo: Path, cwd: Path) -> list[Path]:
    result = [repo / "VERA.INI", cwd / "VERA.INI"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        result.append(Path(local) / "VERA20k" / "VERA.INI")
    home = Path.home()
    result.append(home / "Library" / "Application Support" / "VERA20k" / "VERA.INI")
    xdg = os.environ.get("XDG_DATA_HOME")
    result.append(Path(xdg) / "VERA20k" / "VERA.INI" if xdg
                  else home / ".local" / "share" / "VERA20k" / "VERA.INI")
    return result


def resolve_game_dir(explicit: Path | str | None = None,
                     cwd: Path | str | None = None,
                     repo: Path | None = None) -> Path:
    repo = repo or repo_root()
    cwd = Path(cwd) if cwd else Path.cwd()
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for variable in ("VERA20K_GAME_DIR", "RA2_DIR"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value))
    for config in _config_candidates(repo, cwd):
        value = _config_game_dir(config)
        if value:
            path = Path(value)
            if not path.is_absolute():
                path = config.parent / path
            candidates.append(path)
    remembered = _remembered_environment(repo).get("game_dir")
    if remembered:
        candidates.append(Path(remembered))
    tried = []
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        tried.append(str(candidate))
        if _has_game_archive(candidate):
            return candidate
    raise CaptureError(
        "cannot find the Yuri's Revenge game folder (needs ra2md.mix); "
        "pass --game-dir or set VERA20K_GAME_DIR/RA2_DIR (successful paths are "
        "remembered). Tried: " + (", ".join(tried) if tried else "nothing"))


def _executable_candidates(repo: Path) -> list[Path]:
    result: list[Path] = []
    for profile in ("release", "fast"):
        try:
            from tools.cargo_run import resolve_binary
            found, _ = resolve_binary(repo, "vera20k", profile)
            if found is not None:
                result.append(Path(found))
        except Exception:
            pass
    for folder in (repo / "target" / "release", repo / "target" / "fast",
                   repo / "target" / "debug"):
        for name in ("vera20k.exe", "vera20k"):
            candidate = folder / name
            if candidate.is_file():
                result.append(candidate)
    owned = repo / "target" / "owned-worktrees"
    if owned.is_dir():
        for child in sorted(owned.iterdir()):
            for profile in ("release", "fast", "debug"):
                for name in ("vera20k.exe", "vera20k"):
                    candidate = child / profile / name
                    if candidate.is_file():
                        result.append(candidate)
    artifacts = repo / ".git" / "owned-builds" / "artifacts"
    if artifacts.is_dir():
        for child in sorted(artifacts.iterdir()):
            for name in ("vera20k.exe", "vera20k"):
                candidate = child / "0" / name
                if candidate.is_file():
                    result.append(candidate)
    return result


def resolve_executable(explicit: Path | str | None = None,
                       repo: Path | None = None) -> Path:
    repo = repo or repo_root()
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise CaptureError(f"executable does not exist: {path}")
        return path
    env = os.environ.get("VERA20K_EXE")
    if env:
        path = Path(env).expanduser().resolve()
        if not path.is_file():
            raise CaptureError(f"VERA20K_EXE does not name a file: {path}")
        return path
    remembered = _remembered_environment(repo).get("executable")
    if remembered:
        candidate = Path(remembered).expanduser()
        if candidate.is_file():
            return candidate.resolve()
    candidates = [path for path in _executable_candidates(repo) if path.is_file()]
    if not candidates:
        raise CaptureError(
            "no runnable vera20k found; build one with "
            "`python -m tools.cargo_run -- build --profile fast -p vera20k --bin vera20k` "
            "or pass --exe")
    # Prefer optimized builds and the most recently written candidate.
    def key(path: Path) -> tuple[int, float]:
        text = str(path).replace("\\", "/").casefold()
        priority = 0 if "/release/" in text else (1 if "/fast/" in text else 2)
        return (-priority, -path.stat().st_mtime)
    candidates.sort(key=key)
    return candidates[0].resolve()


def resolve_environment(game_dir: Path | str | None = None,
                        executable: Path | str | None = None,
                        repo: Path | None = None) -> Environment:
    repo = repo or repo_root()
    resolved_game = resolve_game_dir(game_dir, repo=repo)
    resolved_exe = resolve_executable(executable, repo)
    _remember_environment(repo, resolved_game, resolved_exe)
    return Environment(game_dir=resolved_game, executable=resolved_exe, repo=repo)


def _check_mod_name(name: str) -> str:
    if not name or name in (".", "..") or any(char in name for char in '/\\:*?"<>|'):
        raise CaptureError(f"invalid --mod-name {name!r}: use one folder name without separators")
    return name


def sync_mod_folder(source: Path | str, destination: Path) -> Path:
    source = Path(source).resolve()
    if not (source / "mod.ini").is_file() and ini.find_child_ci(source, "mod.ini") is None:
        raise CaptureError(f"{source} is not a mod folder (no mod.ini)")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    return destination


def prepare_runtime(work_dir: Path | str, mod_source: Path | str, mod_name: str | None,
                    game_dir: Path | str) -> tuple[Path, str, Path]:
    """Create an isolated settings folder and return (work_dir, mod_name, map_dir)."""
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    mod_source = Path(mod_source).resolve()
    name = _check_mod_name(mod_name or mod_source.name)
    game_dir = Path(game_dir).resolve()
    config = (
        "[Paths]\n"
        f"GameDir={ini_quote(game_dir.as_posix())}\n"
        f"Mod={name}\n"
        "[INI]\nProfile=yr\n"
        "[VERA]\nInputDelayTicks=15\nFullScreen=yes\n"
    )
    (work / "VERA.INI").write_text(config, encoding="utf-8", newline="\n")
    mods = work / "Mods"
    mods.mkdir(parents=True, exist_ok=True)
    sync_mod_folder(mod_source, mods / name)
    maps = work / "Maps"
    maps.mkdir(exist_ok=True)
    return work, name, maps


def ini_quote(value: str) -> str:
    if any(char in value for char in ' \t;#"'):
        return '"' + value.replace('"', '') + '"'
    return value


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


_TEMPLATE_MAP: str | None = None
_TEMPLATE_PROFILE: dict | None = None


def _template_map_text(repo: Path) -> str:
    global _TEMPLATE_MAP
    if _TEMPLATE_MAP is None:
        path = repo / "tools" / "map_observation" / "examples" / "ai_dred_bombard.map"
        if not path.is_file():
            raise CaptureError(f"missing combat scene template map: {path}")
        _TEMPLATE_MAP = path.read_text(encoding="utf-8")
    return _TEMPLATE_MAP


def _template_profile(repo: Path) -> dict:
    global _TEMPLATE_PROFILE
    if _TEMPLATE_PROFILE is None:
        path = repo / "tools" / "map_observation.ai-dred-bombard.example.json"
        if not path.is_file():
            raise CaptureError(f"missing observation profile template: {path}")
        _TEMPLATE_PROFILE = _load_json(path)
    return copy.deepcopy(_TEMPLATE_PROFILE)


def _replace_map_section(text: str, section: str, entries: list[str]) -> str:
    lines = text.splitlines()
    header = f"[{section}]"
    start = None
    for index, line in enumerate(lines):
        if line.strip().casefold() == header.casefold():
            start = index
            break
    body = [header, *entries]
    if start is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines.extend(["", *body])
        return "\n".join(lines) + "\n"
    end = len(lines)
    for index in range(start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            end = index
            break
    # Keep one blank line between sections.
    suffix = lines[end:]
    if suffix and suffix[0].strip():
        body.append('')
    new_lines = lines[:start] + body + suffix
    return "\n".join(new_lines) + ("\n" if text.endswith("\n") else "")


def unit_entry(owner: str, type_id: str, kind: str, cell: tuple[int, int],
               computer: bool) -> str:
    x, y = cell
    house_flag = 1 if computer else 0
    if kind == "aircraft":
        return f"{owner},{type_id},256,{x},{y},64,Guard,None,0,-1,0,-1"
    if kind == "structure":
        return f"{owner},{type_id},256,{x},{y},0,None,0,0,1,0,0,None,None,None,0,0"
    # Units and infantry share the same 14-field row in the scene template.
    return f"{owner},{type_id},256,{x},{y},64,Guard,None,0,-1,0,-1,{house_flag},1"


def _section_for_kind(kind: str) -> str:
    return {"unit": "Units", "infantry": "Infantry", "aircraft": "Aircraft",
            "structure": "Structures"}.get(kind, "Units")


def default_cell(kind: str, naval: bool, attacker: bool) -> tuple[int, int]:
    if kind == "structure":
        return (55, 62) if not attacker else (58, 62)
    if naval:
        return WATER_ATTACKER_CELL if attacker else WATER_TARGET_CELL
    return LAND_ATTACKER_CELL if attacker else LAND_TARGET_CELL


def default_scene_cells(attacker_kind: str, attacker_naval: bool,
                        target_kind: str, target_naval: bool
                        ) -> tuple[tuple[int, int], tuple[int, int]]:
    """Choose cells that keep a mixed land/sea pair close enough to engage."""
    attacker_cell = default_cell(attacker_kind, attacker_naval, True)
    if attacker_naval and not target_naval and target_kind != "structure":
        target_cell = NAVAL_TO_LAND_TARGET_CELL
    elif not attacker_naval and target_naval:
        target_cell = LAND_TO_NAVAL_TARGET_CELL
    else:
        target_cell = default_cell(target_kind, target_naval, False)
    return attacker_cell, target_cell


def parse_cell(value: str | tuple[int, int] | list[int] | None) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])
    parts = str(value).replace('(', '').replace(')', '').split(',')
    if len(parts) != 2:
        raise CaptureError(f"cell must be X,Y: {value!r}")
    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except ValueError as error:
        raise CaptureError(f"cell must be X,Y: {value!r}") from error


def build_scene_map(repo: Path, output: Path, map_name: str,
                    attacker: str, attacker_kind: str, attacker_cell: tuple[int, int],
                    target: str | None, target_kind: str | None,
                    target_cell: tuple[int, int] | None) -> Path:
    text = _template_map_text(repo)
    lines = text.splitlines()
    # Update the map's display name and clear the template's scripted trigger.
    for index, line in enumerate(lines):
        if line.startswith("Name="):
            lines[index] = f"Name={map_name}"
            break
    text = "\n".join(lines) + "\n"
    for section in ("Structures", "Units", "Infantry", "Aircraft"):
        text = _replace_map_section(text, section, [])
    if target is not None and target_kind is not None:
        target_cell = target_cell or default_cell(target_kind, False, False)
    sections: dict[str, list[str]] = {name: [] for name in
                                      ("Structures", "Units", "Infantry", "Aircraft")}
    attacker_section = _section_for_kind(attacker_kind)
    sections[attacker_section].append(
        unit_entry(HUMAN_TOKEN, attacker, attacker_kind, attacker_cell, computer=False))
    if target is not None and target_kind is not None and target_cell is not None:
        target_section = _section_for_kind(target_kind)
        sections[target_section].append(
            unit_entry(COMPUTER_TOKEN, target, target_kind, target_cell, computer=True))
    sections = {
        name: [f"{index}={entry}" for index, entry in enumerate(entries)]
        for name, entries in sections.items()
    }
    for section in ("Structures", "Units", "Infantry", "Aircraft"):
        text = _replace_map_section(text, section, sections[section])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8", newline="\n")
    return output


def build_attack_profile(repo: Path, map_path: Path, attacker: str, target: str,
                         attacker_cell: tuple[int, int], target_cell: tuple[int, int],
                         ticks: int, attack_step: int = 10,
                         observe_types: list[str] | None = None) -> dict:
    profile = _template_profile(repo)
    profile["launch"]["selected_map_file"] = str(map_path.resolve())
    profile["launch"]["options"]["starting_credits"] = 50000
    profile["launch"]["options"]["unit_count"] = 0
    profile["ticks"] = int(ticks)
    profile["width"] = WIDTH
    profile["height"] = HEIGHT
    profile["timeout_seconds"] = 300
    profile["seed"] = 305419896
    profile["input_delay_ticks"] = 15
    profile["observe_owners"] = [HUMAN_OWNER, COMPUTER_OWNER]
    types: list[str] = []
    for item in [attacker, target, *(observe_types or [])]:
        if item and item.upper() not in {existing.upper() for existing in types}:
            types.append(item)
    profile["observe_types"] = types
    profile["observe_projectiles"] = True
    profile["observe_action_line_inputs"] = True
    profile.pop("observe_anim_types", None)
    camera = (round((attacker_cell[0] + target_cell[0]) / 2),
              round((attacker_cell[1] + target_cell[1]) / 2))
    profile["camera_cell"] = [camera[0], camera[1]]
    profile["cursor_position"] = [720, 556]
    commands = [
        {
            "issue_after_step": 0,
            "owner": HUMAN_OWNER,
            "payload": {
                "Select": {
                    "entity_ids": [{"owner": HUMAN_OWNER, "type_id": attacker,
                                    "cell": [attacker_cell[0], attacker_cell[1]]}],
                    "additive": False,
                }
            },
        },
        {
            "issue_after_step": int(attack_step),
            "owner": HUMAN_OWNER,
            "payload": {
                "Attack": {
                    "attacker_id": {"owner": HUMAN_OWNER, "type_id": attacker,
                                    "cell": [attacker_cell[0], attacker_cell[1]]},
                    "target_id": {"owner": COMPUTER_OWNER, "type_id": target},
                }
            },
        },
    ]
    # The capture contract requires commands to be issued before the final
    # step, so short pre-shot frames simply omit the later commands.
    profile["commands"] = [command for command in commands
                           if int(command["issue_after_step"]) < int(ticks)]
    return profile


def run_capture(env: Environment, work_dir: Path, mod_name: str,
                profile: dict, output: Path, timeout: int = 360) -> Path:
    work_dir = Path(work_dir).resolve()
    profile_dir = work_dir / "profiles"
    profile_dir.mkdir(exist_ok=True)
    profile_path = profile_dir / (output.name + ".json")
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    output = output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    contract = env.repo / "src" / "app" / "diagnostics" / "tactical_capture" / "contract.v2.json"
    if not contract.is_file():
        raise CaptureError(f"missing capture contract: {contract}")
    child_env = dict(os.environ)
    for name in DENIED_ENVIRONMENT:
        child_env.pop(name, None)
    command = [str(env.executable), "--mod", mod_name,
               "--tactical-capture", "map-observe-v1",
               "--profile", str(profile_path), "--contract", str(contract),
               "--output", str(output)]
    try:
        completed = subprocess.run(command, cwd=work_dir, env=child_env,
                                   capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise CaptureError(f"capture timed out after {timeout}s: {' '.join(command)}") from error
    stderr = completed.stderr.decode("utf-8", errors="replace").strip()
    stdout = completed.stdout.decode("utf-8", errors="replace").strip()
    if completed.returncode != 0 or not (output / "capture.json").is_file():
        log_path = work_dir / "logs" / "ra2.log"
        log_tail = ""
        if log_path.is_file():
            try:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                log_tail = " | ".join(lines[-6:])
            except OSError:
                pass
        details = " | ".join(item for item in (stderr[-600:], stdout[-300:], log_tail[-600:]) if item)
        raise CaptureError(
            f"capture failed (exit {completed.returncode}): {details or 'no diagnostic output'}")
    capture = _load_json(output / "capture.json")
    status = capture.get("status")
    if status != "COMPLETE":
        raise CaptureError(f"capture status is {status!r}, not COMPLETE")
    return output


def load_capture_json(capture_dir: Path | str) -> dict:
    path = Path(capture_dir) / "capture.json"
    if not path.is_file():
        raise CaptureError(f"{capture_dir} has no capture.json")
    return _load_json(path)


def _actors_in_frame(frame: dict) -> list[dict]:
    return frame.get("actors") or []


def _actor_match(actor: dict, owner: str, type_id: str) -> bool:
    return (str(actor.get("owner", "")).casefold() == owner.casefold()
            and str(actor.get("type_id", "")).casefold() == type_id.casefold())


def analyze_capture(capture: dict, attacker: str, target: str,
                    attack_step: int = 10) -> dict:
    """Summarize health transitions, projectiles and timing from a capture."""
    frames = ((capture.get("observations") or {}).get("frames")) or []
    attacker_owner = HUMAN_OWNER
    target_owner = COMPUTER_OWNER

    def find_initial(owner: str, type_id: str) -> dict | None:
        for frame in frames:
            for actor in _actors_in_frame(frame):
                if _actor_match(actor, owner, type_id):
                    return actor
        return None

    initial_attacker = find_initial(attacker_owner, attacker)
    initial_target = find_initial(target_owner, target)

    def track(initial: dict | None) -> dict:
        if initial is None:
            return {"found": False, "type_id": None, "stable_id": None,
                    "initial_health": None, "final_health": None,
                    "alive": False, "damage_taken": 0, "damage_events": [],
                    "died_tick": None}
        stable_id = initial.get("stable_id")
        initial_health = initial.get("health")
        previous = initial_health
        events = []
        last_health = initial_health
        alive = bool(initial.get("object_alive", True))
        died_tick = None
        last_seen_tick = 0
        for frame in frames:
            tick = frame.get("simulation_tick")
            if tick is None:
                tick = frame.get("completed_steps", 0)
            last_seen_tick = tick
            missing = frame.get("missing_actor_ids") or []
            actor = None
            for candidate in _actors_in_frame(frame):
                if candidate.get("stable_id") == stable_id:
                    actor = candidate
                    break
            if actor is None:
                if stable_id in missing:
                    if alive:
                        alive = False
                        died_tick = tick
                    if last_health not in (None, 0):
                        events.append({"tick": tick, "before": last_health, "after": 0,
                                       "amount": last_health, "reason": "missing"})
                        last_health = 0
                continue
            health = actor.get("health")
            if health is not None:
                if previous is not None and health < previous:
                    events.append({"tick": tick, "before": previous, "after": health,
                                   "amount": previous - health, "reason": "damage"})
                if (previous is None or health > previous) and events:
                    pass
                previous = health
                last_health = health
            actor_alive = actor.get("object_alive")
            if actor_alive is False and alive:
                alive = False
                died_tick = tick
            if (health is not None and health <= 0) and alive:
                alive = False
                died_tick = tick
            if actor.get("in_limbo") and alive:
                alive = False
                died_tick = tick
        return {
            "found": True,
            "type_id": initial.get("type_id"),
            "stable_id": stable_id,
            "initial_health": initial_health,
            "final_health": last_health,
            "alive": alive,
            "died_tick": died_tick,
            "damage_taken": sum(item["amount"] for item in events),
            "damage_events": events,
            "last_seen_tick": last_seen_tick,
        }

    attacker_info = track(initial_attacker)
    attacker_info["type_id"] = attacker
    target_info = track(initial_target)
    target_info["type_id"] = target
    attacker_stable_id = (initial_attacker or {}).get("stable_id")
    target_stable_id = (initial_target or {}).get("stable_id")

    # Projectiles: unique stable IDs, their spawn/last ticks and labels.
    projectile_ticks: dict[int, dict] = {}
    attackers_weapons: set[str] = set()
    target_weapons: set[str] = set()
    other_weapons: set[str] = set()
    for frame in frames:
        tick = frame.get("simulation_tick")
        if tick is None:
            tick = frame.get("completed_steps", 0)
        effects = frame.get("effects") or {}
        for projectile in effects.get("projectiles") or []:
            stable_id = projectile.get("stable_id")
            if stable_id is None:
                stable_id = (projectile.get("type_id"), projectile.get("source_id"), tick)
            source_id = projectile.get("source_id")
            if attacker_stable_id is not None and source_id == attacker_stable_id:
                side = "attacker"
            elif target_stable_id is not None and source_id == target_stable_id:
                side = "target"
            else:
                side = "other"
            entry = projectile_ticks.setdefault(stable_id, {
                "first_tick": tick, "last_tick": tick,
                "type_id": projectile.get("type_id"),
                "weapon": projectile.get("weapon"),
                "source_id": source_id,
                "side": side,
                "positions": [],
            })
            entry["last_tick"] = tick
            if projectile.get("type_id") and not entry["type_id"]:
                entry["type_id"] = projectile.get("type_id")
            if projectile.get("weapon") and not entry["weapon"]:
                entry["weapon"] = projectile.get("weapon")
            position = projectile.get("physical_leptons")
            if position and len(entry["positions"]) < 4:
                entry["positions"].append(position)
            weapon = projectile.get("weapon")
            if weapon:
                bucket = (attackers_weapons if side == "attacker" else
                          target_weapons if side == "target" else other_weapons)
                bucket.add(str(weapon))
        for actor in _actors_in_frame(frame):
            if actor.get("stable_id") == attacker_stable_id:
                inputs = actor.get("action_line_inputs") or {}
                weapon = inputs.get("current_weapon")
                if weapon:
                    attackers_weapons.add(str(weapon))
    projectiles = sorted(projectile_ticks.values(),
                         key=lambda row: (row["first_tick"], str(row["type_id"])))
    weapons_seen = attackers_weapons | target_weapons | other_weapons
    first_spawn_tick = min((row["first_tick"] for row in projectiles), default=None)
    last_projectile_tick = max((row["last_tick"] for row in projectiles), default=None)

    target_events = target_info["damage_events"]
    attacker_events = attacker_info["damage_events"]
    first_damage_tick = target_events[0]["tick"] if target_events else None
    last_damage_tick = target_events[-1]["tick"] if target_events else None
    kill_tick = target_info["died_tick"]
    duration_seconds = max(1, int(capture.get("exact_step_count") or len(frames))) / SIMULATION_HZ
    warnings: list[str] = []
    if not frames:
        warnings.append("capture has no observation frames")
    if initial_attacker is None:
        warnings.append(f"attacker {attacker} ({attacker_owner}) was not observed")
    if initial_target is None:
        warnings.append(f"target {target} ({target_owner}) was not observed")
    if initial_attacker is not None and initial_target is not None:
        if first_spawn_tick is None and first_damage_tick is None:
            warnings.append("attacker fired no observed projectile and dealt no damage in the run")
    first_fire_tick = first_spawn_tick if first_spawn_tick is not None else first_damage_tick

    return {
        "completed_steps": int(capture.get("exact_step_count") or len(frames)),
        "duration_seconds": round(duration_seconds, 3),
        "attacker": attacker_info,
        "target": target_info,
        "first_fire_tick": first_fire_tick,
        "first_projectile_tick": first_spawn_tick,
        "last_projectile_tick": last_projectile_tick,
        "first_target_damage_tick": first_damage_tick,
        "last_target_damage_tick": last_damage_tick,
        "kill_tick": kill_tick,
        "time_to_first_damage_seconds": (
            round(max(0, first_damage_tick - attack_step) / SIMULATION_HZ, 3)
            if first_damage_tick is not None else None),
        "time_to_kill_seconds": (
            round(max(0, kill_tick - attack_step) / SIMULATION_HZ, 3)
            if kill_tick is not None else None),
        "hits": len(target_events),
        "total_damage": target_info["damage_taken"],
        "average_damage_per_hit": (
            round(target_info["damage_taken"] / len(target_events), 2)
            if target_events else 0.0),
        "observed_dps": round(target_info["damage_taken"] / duration_seconds, 2),
        "projectile_count": len(projectiles),
        "projectiles": projectiles[:40],
        "weapons_seen": sorted(weapons_seen),
        "attacker_weapons": sorted(attackers_weapons),
        "target_weapons": sorted(target_weapons),
        "warnings": warnings,
    }


def schedule_sheet_ticks(first_fire_tick: int | None, first_damage_tick: int | None,
                         last_projectile_tick: int | None, frames: int = 6,
                         max_tick: int = DEFAULT_TICKS,
                         shot_ticks: list[int] | None = None) -> list[int]:
    """Pick capture ticks around the first shot, flight and impact."""
    frames = max(2, int(frames))
    if shot_ticks:
        valid_shots = sorted({int(tick) for tick in shot_ticks
                              if tick is not None and 1 <= int(tick) <= max_tick})
        if len(valid_shots) > 1:
            first = valid_shots[0]
            impact = first_damage_tick
            if impact is None and last_projectile_tick is not None:
                impact = last_projectile_tick
            if impact is None:
                impact = first + 4
            impact = max(first, min(max_tick, impact))
            priority: list[int] = []

            def add(tick: int) -> None:
                if 1 <= tick <= max_tick and tick not in priority:
                    priority.append(tick)

            add(first)
            add(impact)
            for shot in valid_shots[1:]:
                add(shot)
            for anchor in [first, *valid_shots[1:]]:
                add(anchor - 1)
                add(anchor + 1)
            add(first - 3)
            add(min(max_tick, impact + 1))
            add(min(max_tick, impact + 2))
            if len(priority) < frames:
                start = min(priority)
                end = max(max(priority), min(max_tick, last_projectile_tick or max(priority)))
                span = max(1, end - start)
                for index in range(frames * 2):
                    add(round(start + span * index / max(1, frames - 1)))
            return sorted(priority[:frames])
    if first_fire_tick is None and first_damage_tick is None:
        if max_tick <= frames:
            return list(range(1, max_tick + 1))
        step = max(1, (max_tick - 10) / max(1, frames - 1))
        return sorted({max(1, min(max_tick, round(10 + index * step)))
                       for index in range(frames)})
    event = first_fire_tick if first_fire_tick is not None else first_damage_tick
    impact = first_damage_tick
    if impact is None and last_projectile_tick is not None:
        impact = last_projectile_tick
    if impact is None:
        impact = event + 4
    impact = max(impact, event)
    start = max(1, event - 3)
    end = max(start + frames - 1, impact + 2)
    if last_projectile_tick is not None and last_projectile_tick > event:
        end = max(end, min(max_tick, last_projectile_tick + 2))
    end = min(max_tick, end)
    start = min(start, max(1, end - frames + 1))
    picks: set[int] = {start, max(1, event - 1), event, event + 1,
                       impact, min(max_tick, impact + 1),
                       min(max_tick, impact + 2)}
    picks = {tick for tick in picks if 1 <= tick <= max_tick}
    # Fill remaining evenly between the first shot and the impact tail.
    span = max(1, end - start)
    for index in range(frames * 2):
        picks.add(min(max_tick, max(1, round(start + span * index / max(1, frames - 1)))))
        if len(picks) >= frames:
            break
    ordered = sorted(picks)
    # Prefer the earliest frames, but always keep one near the impact.
    must = {start, event, event + 1 if event + 1 <= max_tick else event,
            impact if 1 <= impact <= max_tick else event}
    selected = [tick for tick in ordered if tick in must]
    for tick in ordered:
        if len(selected) >= frames:
            break
        if tick not in selected:
            selected.append(tick)
    selected = sorted(selected)
    # If we overshot the frame budget, fall back to even resampling while
    # retaining the event and impact.
    if len(selected) > frames:
        anchor = {event, impact if 1 <= impact <= max_tick else event}
        others = [tick for tick in selected if tick not in anchor]
        budget = max(0, frames - len(anchor))
        if budget == 0:
            selected = sorted(anchor)
        else:
            indices = {round(index * (len(others) - 1) / max(1, budget - 1))
                       for index in range(budget)} if budget > 1 else {0}
            selected = sorted(anchor | {others[index] for index in sorted(indices)
                                        if index < len(others)})
    return selected


def auto_crop_bounds(frames: list[bytearray], width: int, height: int,
                     default_width: int = 320, default_height: int = 220,
                     margin: int = 24, sidebar_width: int = 160,
                     bottom_bar_height: int = 48) -> tuple[int, int, int, int]:
    """Frame every changed pixel in the playfield, expanding if needed.

    The tactical capture has a sidebar on the right and a command bar at the
    bottom; changes there must not pull the crop away from the fight.
    """
    tactical_width = max(160, width - sidebar_width)
    if height > 240:
        play_height = max(160, height - bottom_bar_height)
    else:
        play_height = height
    fallback_w = min(default_width, tactical_width)
    fallback_h = min(default_height, play_height)
    if len(frames) < 2:
        return ((tactical_width - fallback_w) // 2, (play_height - fallback_h) // 2,
                fallback_w, fallback_h)
    baseline = frames[-1]
    comparisons = max(1, len(frames) - 1)
    # Ignore the animated 8 px strip at the playfield's right edge and the
    # extreme border so UI shimmer cannot stretch the crop across the screen.
    scan_x0 = 4 if tactical_width > 32 else 0
    scan_x1 = tactical_width - 8 if tactical_width > 32 else tactical_width
    scan_y0 = 4 if play_height > 32 else 0
    scan_y1 = play_height - 4 if play_height > 32 else play_height
    col_counts = [0] * tactical_width
    row_counts = [0] * play_height
    min_x, min_y = tactical_width, play_height
    max_x = max_y = -1
    for frame in frames[:-1]:
        for y in range(scan_y0, scan_y1):
            row = y * width * 3
            for x in range(scan_x0, scan_x1):
                offset = row + x * 3
                if frame[offset:offset + 3] != baseline[offset:offset + 3]:
                    col_counts[x] += 1
                    row_counts[y] += 1
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
                    if y < min_y:
                        min_y = y
                    if y > max_y:
                        max_y = y
    if max_x < min_x:
        return ((tactical_width - fallback_w) // 2, (play_height - fallback_h) // 2,
                fallback_w, fallback_h)

    def active_span(counts: list[int], low: int, high: int) -> tuple[int, int] | None:
        threshold = comparisons + 1
        active = [index for index in range(low, high) if counts[index] >= threshold]
        if not active:
            return None
        groups: list[tuple[int, int, int]] = []
        start = previous = active[0]
        weight = counts[start]
        for index in active[1:]:
            if index - previous <= 9:
                previous = index
                weight += counts[index]
            else:
                groups.append((start, previous, weight))
                start = previous = index
                weight = counts[index]
        groups.append((start, previous, weight))
        min_weight = threshold * 4
        kept = [group for group in groups if group[2] >= min_weight]
        if not kept:
            kept = [max(groups, key=lambda group: group[2])]
        return min(group[0] for group in kept), max(group[1] for group in kept)

    x_span = active_span(col_counts, scan_x0, scan_x1)
    y_span = active_span(row_counts, scan_y0, scan_y1)
    if x_span is not None:
        min_x, max_x = x_span
    if y_span is not None:
        min_y, max_y = y_span
    margin = max(0, int(margin))
    min_x = max(0, min_x - margin)
    max_x = min(tactical_width - 1, max_x + margin)
    min_y = max(0, min_y - margin)
    max_y = min(play_height - 1, max_y + margin)
    bbox_w = max_x - min_x + 1
    bbox_h = max_y - min_y + 1
    crop_w = min(tactical_width, max(fallback_w, bbox_w))
    crop_h = min(play_height, max(fallback_h, bbox_h))
    center_x = (min_x + max_x) // 2
    center_y = (min_y + max_y) // 2
    # Centre on the changed bbox, then clamp the origin so no edge of the
    # (margin-expanded) bbox is clipped.
    x0 = center_x - crop_w // 2
    x0 = min(x0, min_x)
    x0 = max(x0, max_x - crop_w + 1)
    x0 = max(0, min(tactical_width - crop_w, x0))
    y0 = center_y - crop_h // 2
    y0 = min(y0, min_y)
    y0 = max(y0, max_y - crop_h + 1)
    y0 = max(0, min(play_height - crop_h, y0))
    return x0, y0, crop_w, crop_h


def format_analysis(analysis: dict) -> str:
    attacker = analysis["attacker"]
    target = analysis["target"]
    lines = [
        f"Attacker {attacker['type_id']}: health {attacker['initial_health']} -> "
        f"{attacker['final_health']} (alive={attacker['alive']}, took {attacker['damage_taken']})",
        f"Target   {target['type_id']}: health {target['initial_health']} -> "
        f"{target['final_health']} (alive={target['alive']}, took {target['damage_taken']})",
    ]
    if analysis["first_fire_tick"] is not None:
        lines.append(
            f"First fire tick {analysis['first_fire_tick']}; first target damage tick "
            f"{analysis['first_target_damage_tick']}; kill tick {analysis['kill_tick']}")
    else:
        lines.append("No shot detected in the captured window")
    lines.append(
        f"Hits {analysis['hits']}, total damage {analysis['total_damage']}, "
        f"avg/hit {analysis['average_damage_per_hit']}, observed DPS {analysis['observed_dps']}, "
        f"TTK {analysis['time_to_kill_seconds']}")
    if analysis.get("attacker_weapons"):
        lines.append("Attacker weapons: " + ", ".join(analysis["attacker_weapons"]))
    if analysis.get("target_weapons"):
        lines.append("Target weapons: " + ", ".join(analysis["target_weapons"]))
    if analysis["weapons_seen"] and not (analysis.get("attacker_weapons")
                                         or analysis.get("target_weapons")):
        lines.append("Weapons seen: " + ", ".join(analysis["weapons_seen"]))
    if analysis["projectiles"]:
        kinds = sorted({str(item["type_id"]) for item in analysis["projectiles"]})
        lines.append(f"Projectiles: {analysis['projectile_count']} ({', '.join(kinds)})")
    for warning in analysis["warnings"]:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def write_frame_png(capture_dir: Path | str, output: Path | str) -> dict:
    manifest, width, height, rgb = png.load_capture_frame(capture_dir)
    png.write_png_rgb(output, width, height, rgb)
    return {"output": str(Path(output).resolve()), "width": width, "height": height,
            "capture": str(Path(capture_dir).resolve())}

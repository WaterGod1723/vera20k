"""Command-line entry point for ``python -m tools.mod_debug``."""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
import re
import sys

from . import capture as cap
from . import ini
from . import inspect
from . import png


def _slug(text: str) -> str:
    value = re.sub(r'[^A-Za-z0-9._-]+', '_', text).strip('_')
    return value or "unit"


def _add_environment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--game-dir", type=Path,
                        help="Yuri's Revenge install folder (default: VERA.INI GameDir or VERA20K_GAME_DIR)")
    parser.add_argument("--exe", type=Path,
                        help="vera20k executable to run (default: recorded/owned optimized build)")
    parser.add_argument("--work", type=Path,
                        help="scratch folder for the isolated profile, mod copy and captures")
    parser.add_argument("--mod-name", help="folder name used under the scratch Mods folder")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")


def _add_scene_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target", default="HTNK", help="target unit type id (default: HTNK)")
    parser.add_argument("--attacker-cell", help="attacker map cell X,Y")
    parser.add_argument("--target-cell", help="target map cell X,Y")
    parser.add_argument("--output", type=Path, help="output folder")
    _add_environment_args(parser)


def _scene_inputs(layout: ini.ModLayout, args: argparse.Namespace
                  ) -> tuple[str, inspect.UnitInfo, str, inspect.UnitInfo,
                             tuple[int, int], tuple[int, int], str, str]:
    attacker = args.attacker or args.unit or inspect.auto_unit(layout)
    attacker_info = inspect.resolve_unit(layout, attacker)
    target = args.target
    target_info = inspect.resolve_unit(layout, target)
    attacker_kind = attacker_info.kind
    target_kind = target_info.kind
    attacker_naval = attacker_info.is_naval()
    target_naval = target_info.is_naval()
    default_attacker, default_target = cap.default_scene_cells(
        attacker_kind, attacker_naval, target_kind, target_naval)
    attacker_cell = cap.parse_cell(args.attacker_cell)
    if attacker_cell is None:
        attacker_cell = default_attacker
    target_cell = cap.parse_cell(args.target_cell)
    if target_cell is None:
        target_cell = default_target
    return (attacker, attacker_info, target, target_info,
            attacker_cell, target_cell, attacker_kind, target_kind)


def _default_work(repo: Path, layout: ini.ModLayout) -> Path:
    return repo / "target" / "mod-debug" / _slug(layout.root.name) / "work"


def _default_output(repo: Path, layout: ini.ModLayout, name: str) -> Path:
    return repo / "target" / "mod-debug" / _slug(layout.root.name) / name


def command_inspect(args: argparse.Namespace) -> int:
    layout = ini.load_mod_folder(args.mod)
    report = inspect.inspect_mod(layout, args.unit)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(inspect.format_inspect(report))
    return 0


def command_set(args: argparse.Namespace) -> int:
    layout = ini.load_mod_folder(args.mod)
    section = args.section
    if not section:
        unit = args.unit or inspect.auto_unit(layout)
        section = unit
    if not args.set:
        raise ini.ModError("--set KEY=VALUE is required at least once")
    changes: list[tuple[str, str, str | None]] = []
    pairs: list[tuple[str, str]] = []
    for item in args.set:
        if '=' not in item:
            raise ini.ModError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split('=', 1)
        key = key.strip()
        if not key:
            raise ini.ModError(f"--set has an empty key: {item!r}")
        pairs.append((key, value))
    mismatches = inspect.unit_key_mismatches(
        layout, section, [key for key, _ in pairs])
    warnings: list[str] = []
    if mismatches:
        keys_label = ", ".join(mismatches)
        verb = "is a weapon key" if len(mismatches) == 1 else "are weapon keys"
        message = (
            f"{keys_label} {verb}, but section [{section}] looks like a unit "
            "section; putting them there usually has no effect. Pass --section "
            "<WeaponSection> (see `inspect`), or --allow-mismatch if this is "
            "intentional.")
        if not args.allow_mismatch:
            raise ini.ModError(message)
        warnings.append(message)
    if args.file:
        target_path = (layout.root / args.file).resolve()
        try:
            target_path.relative_to(layout.root)
        except ValueError as error:
            raise ini.ModError(f"--file must stay inside the mod folder: {args.file}") from error
        domain = args.domain if args.domain in ("rules", "art") else (
            "art" if ini.art_key_hint(pairs[0][0]) else "rules")
    else:
        domain = ini.choose_domain(layout, section, pairs[0][0], args.domain)
        defining = layout.defining_file(section, domain)
        if defining is None:
            raise ini.ModError(
                f"section [{section}] is not defined in the mod's {domain} files; "
                "pass --file <addon.ini> to create or edit it explicitly")
        target_path = defining.path
    original_bytes = target_path.read_bytes() if target_path.exists() else b""
    text, encoding, bom = ini.decode_ini(original_bytes) if original_bytes else ("", "utf-8", False)
    current = text
    for key, value in pairs:
        current, old = ini.update_ini_text(current, section, key, value)
        changes.append((key, value, old))
    changed = current != text or not target_path.exists()
    if changed and not args.dry_run:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        ini.write_text(target_path, current, encoding, bom)
    result = {
        "file": str(target_path),
        "section": section,
        "changes": [{"key": key, "value": value, "old": old}
                    for key, value, old in changes],
        "changed": changed,
        "dry_run": bool(args.dry_run),
        "warnings": warnings,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{'Would edit' if args.dry_run else 'Edited'} {target_path} [{section}]")
        for warning in warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
        for key, value, old in changes:
            print(f"  {key}: {old!r} -> {value!r}")
        if changed:
            diff = difflib.unified_diff(
                text.splitlines(keepends=True), current.splitlines(keepends=True),
                fromfile=str(target_path), tofile=str(target_path))
            sys.stdout.writelines(diff)
    return 0


def _probe_and_schedule(cap_env: cap.Environment, work: Path, mod_name: str,
                        layout: ini.ModLayout, map_path: Path,
                        attacker: str, attacker_info: inspect.UnitInfo,
                        target: str, attacker_cell: tuple[int, int],
                        target_cell: tuple[int, int], probe_ticks: int,
                        frames: int, shots: int, progress
                        ) -> tuple[list[int], dict | None, Path]:
    profile = cap.build_attack_profile(
        cap_env.repo, map_path, attacker, target, attacker_cell, target_cell,
        probe_ticks)
    probe_out = work / "runs" / "probe"
    progress(f"probing up to {probe_ticks} ticks for first fire/impact...")
    cap.run_capture(cap_env, work, mod_name, profile, probe_out)
    capture = cap.load_capture_json(probe_out)
    analysis = cap.analyze_capture(capture, attacker, target)
    shot_ticks = [row["first_tick"] for row in analysis["projectiles"]]
    if shots > 1:
        shot_ticks = shot_ticks[:shots]
    else:
        shot_ticks = None
    ticks = cap.schedule_sheet_ticks(
        analysis["first_fire_tick"], analysis["first_target_damage_tick"],
        analysis["last_projectile_tick"], frames=frames, max_tick=probe_ticks,
        shot_ticks=shot_ticks)
    return ticks, analysis, probe_out


def command_sheet(args: argparse.Namespace) -> int:
    repo = cap.repo_root()
    layout = ini.load_mod_folder(args.mod)
    (attacker, attacker_info, target, target_info,
     attacker_cell, target_cell, attacker_kind, target_kind) = _scene_inputs(layout, args)
    env = cap.resolve_environment(args.game_dir, args.exe, repo)
    work = (args.work or _default_work(repo, layout)).resolve()
    work, mod_name, maps = cap.prepare_runtime(work, layout.root, args.mod_name, env.game_dir)
    map_path = maps / f"{_slug(attacker)}_vs_{_slug(target)}.map"
    cap.build_scene_map(repo, map_path, f"{attacker} vs {target} combat scene",
                        attacker, attacker_kind, attacker_cell,
                        target, target_kind, target_cell)

    def progress(message: str) -> None:
        print(f"[mod-debug] {message}", file=sys.stderr, flush=True)

    explicit_ticks = None
    if args.ticks:
        try:
            explicit_ticks = sorted({int(item.strip()) for item in args.ticks.split(',')
                                     if item.strip()})
        except ValueError as error:
            raise cap.CaptureError(f"--ticks expects comma-separated integers: {args.ticks!r}") from error
        if not explicit_ticks or any(tick < 1 or tick > 10000 for tick in explicit_ticks):
            raise cap.CaptureError("--ticks values must be between 1 and 10000")
    analysis = None
    probe_out = None
    if explicit_ticks is not None:
        ticks = explicit_ticks
    else:
        ticks, analysis, probe_out = _probe_and_schedule(
            env, work, mod_name, layout, map_path, attacker, attacker_info,
            target, attacker_cell, target_cell,
            max(1, args.probe_ticks), max(2, args.frames),
            max(1, args.shots), progress)
        progress(f"planned ticks: {ticks}")

    frames_data: list[tuple[int, int, int, bytearray]] = []
    for index, tick in enumerate(ticks, 1):
        progress(f"capturing frame {index}/{len(ticks)} at tick {tick}")
        profile = cap.build_attack_profile(
            repo, map_path, attacker, target, attacker_cell, target_cell,
            tick)
        run_dir = work / "runs" / f"tick-{tick:04d}"
        cap.run_capture(env, work, mod_name, profile, run_dir)
        _, width, height, rgb = png.load_capture_frame(run_dir)
        frames_data.append((tick, width, height, rgb))

    width, height = frames_data[0][1], frames_data[0][2]
    if args.crop:
        try:
            parts = [int(item.strip()) for item in args.crop.replace(' ', ',').split(',') if item.strip()]
        except ValueError as error:
            raise cap.CaptureError(f"--crop expects X,Y,W,H: {args.crop!r}") from error
        if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
            raise cap.CaptureError(f"--crop expects X,Y,W,H: {args.crop!r}")
        crop_x, crop_y, crop_w, crop_h = parts
    else:
        crop_x, crop_y, crop_w, crop_h = cap.auto_crop_bounds(
            [entry[3] for entry in frames_data], width, height)
    scale = max(1, int(args.scale))
    output = (args.output or _default_output(repo, layout, f"sheet-{_slug(attacker)}")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for stale in output.glob("frame-*.png"):
        stale.unlink()
    first_tick = ticks[0]
    cells = []
    cell_meta = []
    for tick, _, _, rgb in frames_data:
        scaled_w, scaled_h, cropped = png.crop_scale(
            rgb, width, height, crop_x, crop_y, crop_w, crop_h, scale)
        frame_path = output / f"frame-{tick:04d}.png"
        png.write_png_rgb(frame_path, scaled_w, scaled_h, cropped)
        delta = (tick - first_tick) / cap.SIMULATION_HZ
        label = f"tick {tick} (+{delta:.2f} sec)"
        cells.append((label, scaled_w, scaled_h, cropped))
        cell_meta.append({"tick": tick, "file": str(frame_path),
                          "seconds_from_first": round(delta, 3)})
    sheet_path = output / "sheet.png"
    columns = max(1, min(int(args.columns), len(cells)))
    sheet_w, sheet_h, sheet_rgb, layout_meta = png.contact_sheet(cells, columns=columns)
    png.write_png_rgb(sheet_path, sheet_w, sheet_h, sheet_rgb)
    result = {
        "sheet": str(sheet_path),
        "width": sheet_w,
        "height": sheet_h,
        "columns": columns,
        "mod": str(layout.root),
        "attacker": attacker,
        "target": target,
        "attacker_cell": list(attacker_cell),
        "target_cell": list(target_cell),
        "frame_ticks": ticks,
        "crop": {"x": crop_x, "y": crop_y, "width": crop_w, "height": crop_h, "scale": scale},
        "frames": cell_meta,
        "probe_analysis": analysis,
        "probe_capture": str(probe_out) if probe_out else None,
        "cells": layout_meta,
    }
    (output / "sheet.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Sheet: {sheet_path} ({sheet_w}x{sheet_h}, {len(cells)} frames, {columns} columns)")
        print(f"  action: {attacker} @ {attacker_cell} vs {target} @ {target_cell}")
        print(f"  ticks: {', '.join(str(tick) for tick in ticks)}")
        print(f"  crop: x={crop_x} y={crop_y} {crop_w}x{crop_h} scale={scale}")
        if analysis:
            print(cap.format_analysis(analysis))
        print(f"  metadata: {output / 'sheet.json'}")
    return 0


def command_fight(args: argparse.Namespace) -> int:
    repo = cap.repo_root()
    layout = ini.load_mod_folder(args.mod)
    (attacker, attacker_info, target, target_info,
     attacker_cell, target_cell, attacker_kind, target_kind) = _scene_inputs(layout, args)
    env = cap.resolve_environment(args.game_dir, args.exe, repo)
    work = (args.work or _default_work(repo, layout)).resolve()
    work, mod_name, maps = cap.prepare_runtime(work, layout.root, args.mod_name, env.game_dir)
    map_path = maps / f"{_slug(attacker)}_vs_{_slug(target)}.map"
    cap.build_scene_map(repo, map_path, f"{attacker} vs {target} combat scene",
                        attacker, attacker_kind, attacker_cell,
                        target, target_kind, target_cell)
    ticks = max(1, int(args.ticks))
    profile = cap.build_attack_profile(
        repo, map_path, attacker, target, attacker_cell, target_cell,
        ticks)
    run_dir = work / "runs" / f"fight-{_slug(attacker)}-vs-{_slug(target)}"
    print(f"[mod-debug] fighting {attacker} vs {target} for up to {ticks} ticks...",
          file=sys.stderr, flush=True)
    cap.run_capture(env, work, mod_name, profile, run_dir)
    capture = cap.load_capture_json(run_dir)
    analysis = cap.analyze_capture(capture, attacker, target)
    output = (args.output or _default_output(
        repo, layout, f"fight-{_slug(attacker)}-vs-{_slug(target)}")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    png.write_png_rgb(output / "final.png", *png.load_capture_frame(run_dir)[1:])
    result = {
        "mod": str(layout.root),
        "mod_name": layout.name,
        "attacker": attacker,
        "target": target,
        "attacker_cell": list(attacker_cell),
        "target_cell": list(target_cell),
        "capture": str(run_dir),
        "final_frame": str(output / "final.png"),
        "analysis": analysis,
    }
    (output / "fight.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    (output / "fight.txt").write_text(cap.format_analysis(analysis) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(cap.format_analysis(analysis))
        print(f"  final frame: {output / 'final.png'}")
        print(f"  metadata: {output / 'fight.json'}")
    return 0


def command_stitch(args: argparse.Namespace) -> int:
    if not args.inputs:
        raise cap.CaptureError("stitch needs at least one capture folder or PNG")
    labels = None
    if args.labels:
        labels = [item.strip() for item in args.labels.split(',')]
        if len(labels) != len(args.inputs):
            raise cap.CaptureError("--labels needs one label per input image")
    crop = None
    if args.crop:
        try:
            parts = [int(item.strip()) for item in args.crop.replace(' ', ',').split(',') if item.strip()]
        except ValueError as error:
            raise cap.CaptureError(f"--crop expects X,Y,W,H: {args.crop!r}") from error
        if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
            raise cap.CaptureError(f"--crop expects X,Y,W,H: {args.crop!r}")
        crop = parts
    scale = max(1, int(args.scale))
    sources = []
    for index, item in enumerate(args.inputs):
        path = Path(item).resolve()
        _, width, height, rgb = png.load_image(path)
        if crop:
            width, height, rgb = png.crop_scale(rgb, width, height, *crop, scale)
        elif scale != 1:
            width, height, rgb = png.crop_scale(rgb, width, height, 0, 0, width, height, scale)
        label = (labels[index] if labels else
                 (f"{path.name} tick {index}" if path.is_dir() else path.stem))
        sources.append((label, width, height, rgb, str(path)))
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = png.stitch_outputs(sources, output, columns=args.columns)
    sidecar = output.with_suffix('.json')
    sidecar.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Sheet: {result['output']} ({result['width']}x{result['height']}, "
              f"{len(sources)} images, {result['columns']} columns)")
        print(f"  metadata: {sidecar}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.mod_debug",
        description="Inspect, fight, capture and tune a VERA20k combat unit mod.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p = subparsers.add_parser("inspect", help="show resolved unit, weapon, warhead and art data")
    p.add_argument("mod", type=Path, help="mod folder (contains mod.ini)")
    p.add_argument("--unit", help="unit type id (auto if the mod declares one type)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=command_inspect)

    p = subparsers.add_parser("set", help="edit INI values in the mod source")
    p.add_argument("mod", type=Path, help="mod folder")
    p.add_argument("--unit", "--section", dest="section",
                   help="INI section, normally the unit type id")
    p.add_argument("--domain", choices=("auto", "rules", "art"), default="auto")
    p.add_argument("--file", help="explicit INI file relative to the mod folder")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="value to set (repeatable)")
    p.add_argument("--allow-mismatch", action="store_true",
                   help="write weapon-looking keys into a unit section anyway")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=command_set)

    p = subparsers.add_parser(
        "sheet", help="capture several ticks and stitch weapon animation frames into one PNG")
    p.add_argument("mod", type=Path, help="mod folder")
    p.add_argument("--attacker", "--unit", dest="attacker",
                   help="attacker unit type id (auto if the mod declares one type)")
    _add_scene_args(p)
    p.add_argument("--ticks", help="explicit comma-separated capture ticks (skips the probe run)")
    p.add_argument("--probe-ticks", type=int, default=cap.DEFAULT_TICKS,
                   help="ticks in the timing probe run (default: 180)")
    p.add_argument("--frames", type=int, default=6,
                   help="number of frames in an automatically planned sheet (default: 6)")
    p.add_argument("--shots", type=int, default=1,
                   help="when the probe sees several shots, anchor frames on the first N (default: 1)")
    p.add_argument("--crop", help="crop X,Y,W,H in frame pixels (default: auto around changed pixels)")
    p.add_argument("--scale", type=int, default=2, help="nearest-neighbour scale (default: 2)")
    p.add_argument("--columns", type=int, default=3, help="contact-sheet columns (default: 3)")
    p.set_defaults(func=command_sheet)

    p = subparsers.add_parser("fight", help="run a deterministic 1v1 fight and summarize damage/TTK")
    p.add_argument("mod", type=Path, help="mod folder")
    p.add_argument("--attacker", "--unit", dest="attacker",
                   help="attacker unit type id (auto if the mod declares one type)")
    _add_scene_args(p)
    p.add_argument("--ticks", type=int, default=cap.DEFAULT_FIGHT_TICKS,
                   help="maximum ticks to observe (default: 450, about 10 seconds)")
    p.set_defaults(func=command_fight)

    p = subparsers.add_parser("stitch", help="stitch existing PNGs or capture folders into one sheet")
    p.add_argument("output", type=Path, help="output PNG path")
    p.add_argument("inputs", nargs="+", help="capture folders or PNG files, in cell order")
    p.add_argument("--crop", help="crop X,Y,W,H applied to each input")
    p.add_argument("--scale", type=int, default=1, help="nearest-neighbour scale (default: 1)")
    p.add_argument("--columns", type=int, default=3, help="contact-sheet columns (default: 3)")
    p.add_argument("--labels", help="comma-separated labels, one per input")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=command_stitch)
    return parser


def _configure_console() -> None:
    """Keep Windows console output readable instead of failing on Unicode."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError):
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ini.ModError, cap.CaptureError, png.ImageError, OSError, ValueError) as error:
        print(f"mod-debug: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

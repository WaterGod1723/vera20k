# Combat-unit mod debugger

`python -m tools.mod_debug` is a dependency-free toolkit for inspecting and
tuning VERA20k combat-unit mods. It reads a mod's INI include chain, edits
values in place without disturbing the rest of a file, runs deterministic 1v1
combat captures in the real `vera20k` engine, summarizes the fight, and
stitches frames captured at different simulation ticks into one labelled PNG
contact sheet.

Run commands from the checkout root with Python 3.12 or newer. Only the Python
standard library is used.

## Quick start

```bash
# 1. See the mod, declared unit types and one unit's resolved stats.
python -m tools.mod_debug inspect path/to/MyMod --unit MYTANK

# 2. Change a weapon value (weapon keys live in the weapon section, not the
#    unit section).  --dry-run prints the diff without writing.
python -m tools.mod_debug set path/to/MyMod --section MyGun --set Damage=250 --dry-run
python -m tools.mod_debug set path/to/MyMod --section MyGun --set Damage=250

# 3. Run a short fight and measure the result.
python -m tools.mod_debug fight path/to/MyMod --attacker MYTANK --target HTNK --ticks 300

# 4. Capture the firing animation at auto-selected ticks as one sheet.
python -m tools.mod_debug sheet path/to/MyMod --attacker MYTANK --target HTNK

# Or stitch existing capture folders / PNGs yourself.
python -m tools.mod_debug stitch out.png run-tick-0010 run-tick-0012 run-tick-0020 \
  --labels "tick 10,tick 12,tick 20" --columns 3
```

Each command prints a short report, or JSON with `--json` on `inspect`, `set`,
`sheet` and `stitch` (and `fight`). The default output root is
`target/mod-debug/<mod-folder-name>/`; pass `--output` or `--work` to move it.

## Requirements and environment

The capture commands need:

- a Yuri's Revenge install folder containing `ra2md.mix`, and
- a runnable `vera20k` executable that supports `--tactical-capture`.

Resolution order:

| Setting | Flag | Environment | Default |
| --- | --- | --- | --- |
| Game folder | `--game-dir` | `VERA20K_GAME_DIR`, then `RA2_DIR` | `GameDir=` in `VERA.INI` (checkout, current folder, user config), or the last working path remembered in `target/mod-debug/environment.json` |
| Executable | `--exe` | `VERA20K_EXE` | remembered executable, otherwise newest preserved `target/owned-worktrees/*/{release,fast}` or `target/{release,fast}` build |
| Runtime copy | `--mod-name`, `--work` | | isolated folder under `target/mod-debug/` |

A successful resolution of the game folder and executable is remembered in
`target/mod-debug/environment.json` (ignored by Git), so a path supplied once
via `--game-dir` / `--exe` or the environment is reused on later commands.
Prepare a checkout's ignored `VERA.INI` / `ini/` configuration with
`python -m tools.prepare_checkout` if the game folder is not discovered
automatically. Captures run from an isolated scratch folder: the tool writes a
private `VERA.INI`, copies the mod into `<work>/Mods/<mod-name>`, writes a
small map based on the stock observation scene template, and runs one
`map-observe-v1` capture per requested tick. The original mod folder and the
installed player profile are not modified.

## Commands

### `inspect MOD [--unit ID] [--json]`

Parses `mod.ini`, follows `[Files] Rules=/Art=` and each file's `[$Include]`
chain (case-insensitively, without escaping the mod folder), and merges
sections in include order. With one declared type `--unit` may be omitted; for
a multi-unit mod pass `--unit`.

The report includes:

- resolved unit rules and art values, each with the file that last set it;
- weapons referenced by `Primary`/`Secondary`/`Elite*`/`Weapon1..8`, plus their
  projectiles and warheads when they are defined in the mod;
- `strings*.ini` labels (`Name:`/`Stt:`) and referenced art files;
- warnings for common authoring mistakes, such as putting `*FireFLH` in rules,
  `SpeedType=Water`, misspelled `Subterranean`, `TurretCount>0` with
  `Primary`/`Secondary`, `Vertical=yes` with `ROT>0` but no `ColdLaunch=yes`,
  missing weapon/projectile/warhead sections and missing strings.

Weapons, projectiles and warheads inherited from retail are reported as
`retail/unknown` because the tool does not parse the retail MIX archives; use
`inspect` on the mod's own data to see what it adds or overrides.

### `set MOD --set KEY=VALUE ...`

Edits one section in the mod source. `--unit ID` targets that unit's section;
use `--section NAME` for a weapon, projectile, warhead or other section printed
by `inspect`. `--domain rules|art` (default `auto`) and `--file relative.ini`
select the file explicitly. By default the tool picks the last include-file
that defines the section (for rules or art, using key-name hints such as
`*FireFLH`), so the edit becomes the effective override.

- Existing keys keep their original spelling, and the file's encoding, BOM,
  line endings and untouched lines are preserved.
- Duplicate sections are treated as merged; the last matching key is updated.
- Repeat `--set` to change several keys in one section.
- `--dry-run` prints what would change without writing; a unified diff is
  printed after a write.
- Weapon-only keys such as `Damage`, `ROF`, `Burst`, `Projectile` and
  `Warhead` are rejected when the target is a unit section (they would normally
  be silently ignored by the engine). Use `--section <WeaponSection>` from
  `inspect`; pass `--allow-mismatch` only to override that guard intentionally.

### `fight MOD --attacker UNIT [--target HTNK] [--ticks 450]`

Generates a 1v1 scene with the attacker (`<human player>`) and target
(`Computer`), selects the attacker and orders an attack on step 10, then runs
one deterministic capture for the requested ticks (default 450 ticks = 10 s at
45 Hz). Writes `fight.json`, `fight.txt` and `final.png` under `--output`.

The summary reports attacker/target health before and after, hits, total
damage, average damage per hit, observed DPS, time to first damage, time to
kill, first fire tick, projectile count/types, and separate attacker/target
weapons. Placement is automatic: land units use clear land cells, naval units
(`Naval=yes`, `SpeedType=Float` or `MovementZone=Water`) use water cells, and
mixed land/sea pairs are placed on opposite sides of the shoreline close
enough to engage without a long approach. Override with
`--attacker-cell X,Y` / `--target-cell X,Y`.

### `sheet MOD --attacker UNIT [--target HTNK] [--frames 6]`

Captures the weapon animation/effect at multiple simulation ticks and writes a
single contact sheet `sheet.png` (plus `frame-NNNN.png`, `sheet.json` in the
same output folder).

By default the tool first runs a probe capture for `--probe-ticks` ticks
(default 180) and reads per-tick observations to find the first projectile
spawn, first target damage and last projectile tick. It then plans `--frames`
ticks around those events (`--ticks 9,11,12,13,85,86` skips the probe and uses
exactly those ticks). When the probe sees several shots, `--shots N` anchors
frames on the first N projectile spawns (useful for bursts and repeated ROF
fire; keep `--probe-ticks` long enough to see them). Each tick is captured in a
fresh deterministic run.

Frames are auto-cropped around the changed playfield pixels, expanding beyond
the default crop so the whole action (attacker, projectiles and target) stays
visible, while ignoring the sidebar, bottom command bar and scattered
background shimmer (`--crop X,Y,W,H` overrides). Frames are upscaled with
nearest-neighbour (`--scale`, default 2) and laid out left-to-right in a grid
(`--columns`, default 3). Every cell is labelled with its simulation tick and
seconds relative to the first frame.

`sheet.json` records the chosen ticks, crop, per-frame files, cell positions
and the probe fight analysis. Point `--output` at a stable folder to keep the
sheet for review, then edit with `set` and run `sheet` again.

### `stitch OUTPUT.png INPUT ...`

Composes existing capture folders (containing `capture.json` and `frame.bgra`)
or PNG files into one labelled PNG. Options: `--labels a,b,c` (one per input),
`--crop X,Y,W,H`, `--scale N`, `--columns N`, `--json`. A `.json` sidecar with
the same basename records the layout and source paths.

## Troubleshooting

- **Capture fails with "observed type ... is absent"** — `observe_types` only
  accepts rule unit types; the tool already limits it to attacker and target.
- **Capture fails with a missing actor/selector** — the scene placement or
  target type did not load. Check the unit id with `inspect` and pass explicit
  cells on the template map (`tools/map_observation/examples/ai_dred_bombard.map`).
- **No shot detected** — increase `--ticks`/`--probe-ticks`, confirm range and
  weapon/section names with `inspect`, and check that the target is a valid
  enemy for the attacker. Warnings from `fight`/`sheet` name the unobserved
  actor or empty window.
- **Unicode console text is garbled** on Windows — run Python with `-X utf8`
  or use `--json`.

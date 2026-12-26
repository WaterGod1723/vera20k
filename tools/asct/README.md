# ASCT Pathfinder Auto-Scout mod tooling

`data/Mods/ASCT` adds the Pathfinder Auto-Scout (`ASCT`) as a fast, lightly
armoured unarmed reconnaissance vehicle for every house. It is a standalone
mod with its own `mod.ini`, independent of the Type055, ASMVEH, RVAN, MHELI,
HLIFT and DRILL mod folders. It layers `asct-rules.ini` / `asct-art.ini` onto
retail `rulesmd.ini` / `artmd.ini` through `rules.ini` / `art.ini`
`[$Include]` roots and requires Ares for the all-house
`Prerequisite.Lists`.

## Role and balance

- 6.2 m four-wheel recon car with a rear sensor mast, $800, 180 HP, light
  armour, `Speed=9` Wheel/Drive, `MovementZone=Normal`, `ROT=12`,
  `Turret=no`, `Sight=8`, `Sensors=yes`, `SensorsSight=8`,
  `DetectDisguise=yes`, `DetectDisguiseRange=8`. It has no weapon, is not
  trainable, cannot crush infantry and is not allowed to start in
  multiplayer.
- Opt-in `AutoScout=yes`: when idle on Guard, the unit automatically picks
  the nearest shrouded, passable, unoccupied cell in its own movement zone
  and queues a Move toward it. On arrival it returns to Guard and repeats
  until the owner's map is clear or no shrouded reachable cell remains. The
  destination search is deterministic (square-ring order, no RNG) and the
  behaviour adds no saved state. Without `AutoScout=` (or with
  `AutoScout=no`), Guard behaves exactly like stock.
- Prerequisites: `GAWEAP` with Ares lists `NAWEAP` and `YAWEAP`; with Ares
  off only the stock fallback `Prerequisite=GAWEAP` applies.
- Compared with the stock IFV ($600, armed and armoured) and the unarmed
  RVAN ($700, transport), the scout pays $800 for speed, sensors, disguise
  detection and automatic shroud exploration with zero firepower and
  180 light-armour HP. Any armed unit or base defence removes it quickly;
  it is a map-reveal and early-warning tool, not a combat unit.
- Long human playtesting was not performed; balance follows the numbers above
  and the headless smoke tests.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/asct/build_art.py -- --out data/Mods/ASCT
```

This writes `ASCT.glb` (nodes `body`, `shadow`; embedded 512x512 base-colour
atlas; 6.2 m x 2.45 m x 2.75 m olive recon car with sloped windshield, four
wheels, rear equipment deck, sensor mast, forward dish and whip antenna),
`ASCT.mask.png` (512x512 RGBA; red house-colour side stripes, roof bands and
deck panel, green unlit lamps) and `ASCTICON.png` (120x96 opaque cameo
labelled `ASCT`). The build is deterministic: regenerating into another folder
yields identical SHA-256 hashes. Add `--preview <file.png>` for a 960x720
render plus top-down and 60x48 inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools/asct/validate.py data/Mods/ASCT
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected values, exact English and zh-CN strings (UTF-8 without BOM), GLB
structure and budgets (900-5000 triangles, <=1.5 MiB), node names and bounds,
scaling (`ModelSize=210`, `Turret=no`, no `TurretOffset`, no `PrimaryFireFLH`
or weapon keys), mask/cameo headers and pixels, and the cameo `ASCT` label.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/asct/build_art.py -- --out .agents/type055/scratch/asct-art-b
D:\python313\python.exe tools/asct/validate.py .agents/type055/scratch/asct-art-b --compare data/Mods/ASCT
```

## Package

```powershell
D:\python313\python.exe tools/asct/package.py ASCT.zip
D:\python313\python.exe tools/asct/package.py --check ASCT.zip
```

The deterministic ZIP contains only the runtime mod files plus
`mod-files.txt` (no scripts or docs) and installs with **Options -> Mods ->
Add Mod**.

## Install and play

Copy `data/Mods/ASCT` into the game profile's `Mods/` folder (or import the
ZIP with **Add Mod**), enable it in **Options -> Mods**, then start a
skirmish. Build it from a War Factory; new strings are visible in English
(`strings.ini`) and Simplified Chinese (`strings.zh-CN.ini`).

## Notes

- `rules.ini` includes `rulesmd.ini` then `asct-rules.ini`; `art.ini` includes
  `artmd.ini` then `asct-art.ini`. No retail INIs are copied into the mod.
- `[ASCT]` keeps `Turret=no` and defines no weapon sections, so weapon
  selection always returns empty and the hull is the only target-facing.
- The Drive locomotor CLSID is
  `{4A582741-9839-11d1-B709-00A024DDAFD1}`; `SpeedType=Wheel` with
  `MovementZone=Normal` keeps the scout on land.
- `ModelSize=210` maps 210 leptons to the 6.2 m body (about 33.9 leptons/m),
  matching the RVAN vehicle-scale convention (220 leptons for 7.2 m).
- `AutoScout=` is an opt-in VERA key and enters the rules config hash through
  the `vera-auto-scout-v1` later digest part; stock rules and saves are
  unchanged.
- The mod is not bundled into desktop installers; the ZIP is optional.

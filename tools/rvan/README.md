# RVAN Rapid Troop Van mod tooling

`data/Mods/RVAN` adds the Rapid Troop Van (`RVAN`) as a fast, lightly armoured
10-seat infantry transport for every house. It is a standalone mod with its
own `mod.ini`, independent of the Type055 and ASMVEH mod folders. It layers
`rvan-rules.ini` / `rvan-art.ini` onto retail `rulesmd.ini` / `artmd.ini`
through `rules.ini` / `art.ini` `[$Include]` roots and requires Ares for the
all-house `Prerequisite.Lists`.

## Role and balance

- 7.2 m high-roof wheeled van, $700, 160 HP, light armour, `Speed=12`
  Wheel/Drive, `MovementZone=Normal`, `ROT=12`, `Turret=no`, `Sight=7`.
  It has no weapon, is not trainable, cannot crush infantry and has no
  sensors or special weapons.
- `Passengers=10`, `SizeLimit=2`, `PipScale=Passengers`: ten Size=1
  infantry fit in one load; a Size=2 heavy infantryman is admitted but uses
  two of the ten capacity points. Boarding, unloading, passenger death on
  destruction and entering/leaving use stock `sim/passenger` and
  `sim/transport_unload` code.
- Prerequisites: `GAWEAP` with Ares lists `NAWEAP` and `YAWEAP`; with Ares
  off only the stock fallback `Prerequisite=GAWEAP` applies.
- Compared with the stock IFV ($600, armed, armoured and smaller hold) and
  Nighthawk ($1000, airborne, 5-seat), the van pays for speed and seats with
  zero firepower and 160 light-armour HP. It outruns most vehicles and moves a
  full ten-man squad in one trip, but a single tank shell, rocket or sustained
  rifle fire removes it and its load. It is a transport/raid tool, not a
  combat unit.
- Long human playtesting was not performed; balance follows the numbers above
  and the headless smoke tests.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/rvan/build_art.py -- --out data/Mods/RVAN
```

This writes `RVAN.glb` (nodes `body`, `shadow`; embedded 512x512 base-colour
atlas; 7.2 m x 2.3 m x 2.95 m high-roof minibus with sloped windshield, four
side windows per side, sliding door, roof air-conditioning pod, roof rails,
mirrors, bumpers, grille, headlights/taillights and four wheels),
`RVAN.mask.png` (512x512 RGBA; red house-colour side stripes and roof bands,
green unlit lamps) and `RVANICON.png` (120x96 opaque cameo labelled `VAN`).
The build is deterministic: regenerating into another folder yields identical
SHA-256 hashes. Add `--preview <file.png>` for a 960x720 render plus top-down
and 60x48 inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools/rvan/validate.py data/Mods/RVAN
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected values, exact English and zh-CN strings (UTF-8 without BOM), GLB
structure and budgets (900-5000 triangles, <=1.5 MiB), node names and bounds,
scaling (`ModelSize=220`, `Turret=no`, no `TurretOffset`, no `PrimaryFireFLH`
or weapon keys), mask/cameo headers and pixels, and the cameo `VAN` label.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/rvan/build_art.py -- --out .agents/type055/scratch/rvan-art-b
D:\python313\python.exe tools/rvan/validate.py .agents/type055/scratch/rvan-art-b --compare data/Mods/RVAN
```

## Package

```powershell
D:\python313\python.exe tools\rvan\package.py RVAN.zip
D:\python313\python.exe tools\rvan\package.py --check RVAN.zip
```

The deterministic ZIP contains only the runtime mod files plus
`mod-files.txt` (no scripts or docs) and installs with **Options -> Mods ->
Add Mod**.

## Install and play

Copy `data/Mods/RVAN` into the game profile's `Mods/` folder (or import the
ZIP with **Add Mod**), enable it in **Options -> Mods**, then start a
skirmish. Build it from a War Factory; new strings are visible in English
(`strings.ini`) and Simplified Chinese (`strings.zh-CN.ini`).

## Notes

- `rules.ini` includes `rulesmd.ini` then `rvan-rules.ini`; `art.ini` includes
  `artmd.ini` then `rvan-art.ini`. No retail INIs are copied into the mod.
- `[RVAN]` keeps `Turret=no` and defines no weapon sections, so weapon
  selection always returns empty and the hull is the only target-facing.
- The Drive locomotor CLSID is
  `{4A582741-9839-11d1-B709-00A024DDAFD1}`; `SpeedType=Wheel` with
  `MovementZone=Normal` keeps the van on land.
- `ModelSize=220` maps 220 leptons to the 7.2 m body (about 30.6 leptons/m),
  matching the ASMVEH vehicle-scale convention (380 leptons for 12 m).
- The mod is not bundled into desktop installers; the ZIP is optional.

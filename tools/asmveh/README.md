# ASMVEH Coastal Anti-Ship Missile Vehicle mod tooling

`data/Mods/ASMVEH` adds the Coastal Anti-Ship Missile Vehicle (`ASMVEH`) as a
late-game land-based anti-ship unit for every house. It is a standalone mod
with its own `mod.ini`, independent of the Type055 mod folder. It layers
`asm-rules.ini` / `asm-art.ini` onto retail `rulesmd.ini` / `artmd.ini` through
`rules.ini` / `art.ini` `[$Include]` roots and requires Ares for the all-house
`Prerequisite.Lists`. The missile reuses VERA20k's opt-in projectile
cold-launch keys ([rules reference](../../docs/en/secondary-targets-cold-launch.md)).

## Role and balance

- 8×8 wheeled TEL truck, $1400, 320 HP, light armour, `Speed=6` Wheel/Drive,
  `MovementZone=Normal`, `Turret=no`, `Sight=8`, no `SensorsSight`. It cannot
  chase ships and has no anti-air, anti-submarine or close-defence weapon.
- Single weapon slot: `Primary=ASMLauncher` (`Damage=130`, `ROF=110`,
  `Range=13`), `ElitePrimary=ASMLauncherE` (`Damage=150`, `ROF=100`). No
  `Secondary`/`EliteSecondary`.
- `ASMMissile` (`Image=DRAGON`, `AA=no`, `AG=yes`, `Arm=2`, `ROT=50`,
  `ColdLaunch=yes`, `ColdLaunchSpeed=32`, `ColdLaunchFrames=12`) ejects
  vertically for 12 frames, then homes on surface ships and land targets.
  Because `AA=no`, high-flying aircraft are not a legal target.
- `ASMWH` (`Wall=yes`, `Wood=yes`, `CellSpread=1`, `PercentAtMax=0.25`,
  `Verses=5%,15%,30%,60%,85%,110%,85%,75%,65%,100%,100%`) deals about 143
  damage per hit against heavy armour (130 × 1.10; the native percent parser
  and damage truncation land on 142 in the headless path) — roughly 19.5 DPS
  versus heavy ships for $1400. It is weak against infantry (5/15/30%) and
  mediocre against light vehicles (60%), while damaging buildings at
  85/75/65%.
- Range 13 marginally outranges Destroyer guns (8), Aegis (12) and Type 055 VLS
  (11), but loses to Dreadnought/V3 artillery, aircraft, close armour/infantry
  and submerged submarines. Compared with V3 ($800, range 18, 150 HP) it costs
  more, reaches less far, is tougher ($1400 for 320 HP) and trades
  anti-building/anti-ground flexibility for a heavy-armour anti-ship warhead.
  Type 055 ($2200, 1200 HP, heavy) kills an exposed truck in about 4 s once its
  weapons are in range; two or three trucks in prepared positions threaten
  ships but do not replace a fleet.
- Prerequisites: `GAWEAP,GATECH` with Ares lists `NAWEAP,NATECH` and
  `YAWEAP,YATECH`; with Ares off only the Allied fallback pair applies.
- Long human playtesting was not performed; balance is derived from the
  numbers above and headless combat smoke tests.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/asmveh/build_art.py -- --out data/Mods/ASMVEH
```

This writes `ASMVEH.glb` (nodes `body`, `shadow`; embedded 512×512
base-colour atlas; ~12.0 m long, 2.9 m wide, ~5.6 m high 8×8 TEL truck with
twin 20°-elevated canisters, cab, wheels, stabilizer jacks and radar/optics
mast), `ASMVEH.mask.png` (512×512 RGBA; red house colour on cab doors, roof
stripe and tail markings, green unlit headlights/taillights/convoy lamps) and
`ASMVEHICON.png` (120×96 opaque cameo labelled `ASM`). The build is
deterministic: regenerating into another folder yields identical SHA-256
hashes. Add `--preview <file.png>` for a 960×720 render plus top-down and 60×48
inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools/asmveh/validate.py data/Mods/ASMVEH
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected values, exact English and zh-CN strings (UTF-8 without BOM), the
missile cold-launch keys, GLB structure and budgets (2500–5000 triangles,
≤1.5 MiB), node names and bounds, scaling (`ModelSize=380`, `Turret=no`, no
`TurretOffset`, `PrimaryFireFLH=35,0,165`), mask/cameo headers and pixels, and
the cameo `ASM` label.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/asmveh/build_art.py -- --out .agents/type055/scratch/asmveh-art-b
D:\python313\python.exe tools/asmveh/validate.py .agents/type055/scratch/asmveh-art-b --compare data/Mods/ASMVEH
```

## Package

```powershell
D:\python313\python.exe tools/asmveh\package.py ASMVEH.zip
D:\python313\python.exe tools\asmveh\package.py --check ASMVEH.zip
```

The deterministic ZIP contains only the runtime mod files plus
`mod-files.txt` (no scripts or docs) and installs with **Options → Mods → Add
Mod**.

## Install and play

Copy `data/Mods/ASMVEH` into the game profile's `Mods/` folder (or import the
ZIP with **Add Mod**), enable it in **Options → Mods**, then start a skirmish.
Build it from a War Factory after a Battle Lab; new strings are visible in
English (`strings.ini`) and Simplified Chinese (`strings.zh-CN.ini`).

## Notes

- `rules.ini` includes `rulesmd.ini` then `asm-rules.ini`; `art.ini` includes
  `artmd.ini` then `asm-art.ini`. No retail INIs are copied into the mod.
- `[ASMVEH]` keeps `Turret=no` with a single `Primary=`/`ElitePrimary=` slot,
  so the hull points the launcher at the target; no `TurretOffset` is used.
- The Drive locomotor CLSID is
  `{4A582741-9839-11d1-B709-00A024DDAFD1}` (known installed CLSID);
  `SpeedType=Wheel` with `MovementZone=Normal` keeps the truck on land.
- `PrimaryFireFLH=35,0,165` maps at `ModelSize=380` (380 leptons per 12.0 m
  body) to 1.11 m forward and 5.21 m high — the canister muzzle — and scales
  with any future `ModelSize=` change. It is kept in `asm-rules.ini` per the
  design and mirrored in `asm-art.ini` because the engine reads firing offsets
  from the retained fixed ART section (`WeaponOffsets::read_pass`); the
  validator requires both copies to match.
- `ASMMissile` is resolved by section reference from the weapons, matching
  retail YR's format; no `[ProjectileTypes]` list is needed. Retail references
  by name only: projectile image `DRAGON`, explosion/voice/particle names from
  stock data.
- The mod is not bundled into desktop installers; the ZIP is optional.

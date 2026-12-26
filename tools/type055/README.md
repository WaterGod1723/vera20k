# Type 055 Destroyer mod tooling

`data/Mods/Type055` adds the Type 055 guided-missile destroyer (`T055`) as a
late-game naval unit for every house. It layers `t055-data.ini` /
`t055-graphics.ini` onto retail `rulesmd.ini` / `artmd.ini` through
`[$Include]` roots and requires Ares for the all-house `Prerequisite.Lists`.
The unit uses VERA20k's opt-in `SecondaryTargets=` weapon selection and
projectile cold-launch keys ([rules reference](../../docs/en/secondary-targets-cold-launch.md)).

## Regenerate the art

Art is fully procedural (Blender 5.3.1, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/type055/build_art.py -- --out data/Mods/Type055
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/missile_art/build_missiles.py -- --out-root data/Mods --only T055 --merged data/Mods/Type055ASM
```

This writes `T055.glb` (nodes `body`, `turret`, `barrel`, `shadow`; embedded
512×512 base-colour atlas), `T055.mask.png` and `T055ICON.png` (120×96 cameo).
`build_missiles.py` writes `T055VLSMissile.glb` (single `body` node, embedded
128×128 atlas, 5.28 m long) and `T055VLSMissile.mask.png` (green unlit hot
exhaust/glow, lit hull), drawn at `ModelSize=240` with a cyan
`UseLineTrail=yes` trail from the `[T055VLSArt]` art section.
The build is deterministic: regenerating into another folder yields identical
SHA-256 hashes. Add `--preview <file.png>` to `build_art.py` for a 960×720 render plus top-down
and 60×48 inspection images next to it.

## Validate

```powershell
python tools/type055/validate.py data/Mods/Type055
```

Pure stdlib; checks the manifest, INI structure/cross-references/strings,
`SecondaryTargets=`, the VLS cold-launch keys, GLB structure and budgets (ship
and missile), node names and bounds, scaling (`ModelSize=820`,
`TurretOffset=164`, FLH), missile art and mask sidecar, cameo pixels, and the
triangle budget.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/type055/build_art.py -- --out .agents/type055/scratch/art-b
python tools/type055/validate.py .agents/type055/scratch/art-b --compare data/Mods/Type055
```

## Package

```powershell
python tools/type055/package.py Type055.zip
python tools/type055/package.py --check Type055.zip
```

The deterministic ZIP contains only the runtime mod files plus `mod-files.txt`
(no scripts or docs) and installs with **Options → Mods → Add Mod**.

## Install and play

Copy `data/Mods/Type055` into the game profile's `Mods/` folder (or import the
ZIP with **Add Mod**), enable it in **Options → Mods**, then start a naval
skirmish. Build it from a Shipyard after a Battle Lab; new strings are visible
in English (`strings.ini`) and Simplified Chinese (`strings.zh-CN.ini`).

## Notes

- `[T055]` keeps `Turret=yes` but deliberately does **not** set `TurretCount=1`:
  a non-zero `TurretCount` switches the type to indexed `Weapon1/Weapon2`
  gunner turrets, ignoring `Primary`/`Secondary` and target-dependent weapon
  selection (naval/anti-air), which this design needs.
- `SpeedType=Float` (not `Water`, which the engine rejects as invalid) with
  `MovementZone=Water` keeps the ship water-only; the Ship locomotor CLSID is
  `{2BEA74E1-7CCA-11D3-BE14-00104B62A16C}` (an unknown CLSID would fall back
  to teleport).
- `SecondaryTargets=naval,submerged,aircraft,vehicles,buildings` routes surface
  ships, submerged submarines, aircraft, land vehicles and buildings to the
  `Secondary` VLS (`T055VLS`/`T055VLSE`); infantry stays on the `Primary`
  130 mm gun (`T055Gun`/`T055GunE`). `T055VLSMissile` uses `ColdLaunch=yes`
  with `ColdLaunchSpeed=32` and `ColdLaunchFrames=30`, so it ejects vertically
  before slow homing (`ROT=20`, `CourseLockDuration=15`, `Acceleration=2`).
  `SensorsSight=8` matches stock `DEST`, so submerged (cloaked)
  submarines are detected and the VLS can acquire and keep them as targets.
- Missile battery balance follows a V3-like high-damage, low-rate-of-fire
  profile: `T055VLS` uses `Damage=200`, `Burst=2`, `ROF=150`, and elite
  `T055VLSE` uses `Damage=250`, `Burst=2`, `ROF=120` (the gun stats are
  unchanged). Each VLS salvo therefore hits hard but reloads slowly.
  `BurstDelay0=30` staggers the two missiles of a salvo by about half a
  second so the low rate of fire is visible in the launch sequence, and
  `Anim=GUNFIRE` gives each shot a stock muzzle flash.
- Cold launch is deliberately visible and V3-like: `T055VLSMissile` keeps
  `ColdLaunch=yes` and `ColdLaunchSpeed=32` but ejects vertically for
  `ColdLaunchFrames=30`, then starts slow homing with `ROT=20`,
  `CourseLockDuration=15` and `Acceleration=2`. `[T055VLSArt]` adds
  `Trailer=DURASMOKE` with `SpawnDelay=2` for a stock smoke trail beside the
  cyan line trail.
- The ship's firing offsets live in the ART `[T055]` section
  (`PrimaryFireFLH=36,0,61`, `SecondaryFireFLH=-19,0,53`) because the engine
  reads unit FLH from ART; `t055-data.ini` keeps no inert duplicates.
- Retail references by name only: the 130 mm gun projectile image `120MM`,
  explosion/voice/sound IDs from stock data. `T055VLSMissile` resolves the
  dedicated `[T055VLSArt]` section in `t055-graphics.ini`, leaving retail
  `DRAGON` untouched; `T055VLSMissile.glb` / `T055VLSMissile.mask.png` are
  packaged beside the ship art.
- `ModelSize=820` is in leptons and accounts for the engine's
  `MODEL_UNITS_PER_LEPTON` conversion (~0.1657 voxels per lepton), giving about
  136 voxels body length (between stock Destroyer/Dreadnought and Carrier).
  `TurretOffset=164` (`164 / (820/180) = 36.0 m`) and the two fire FLHs are
  scaled by the same factor so the turret pivot and muzzle/launch points stay at
  the same physical positions on the 180 m hull.
- The mod is not bundled into desktop installers; the ZIP is optional.

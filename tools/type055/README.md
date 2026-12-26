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
python tools/type055/build_fx.py --out data/Mods/Type055
```

This writes `T055.glb` (nodes `body`, `turret`, `barrel`, `shadow`; embedded
512×512 base-colour atlas), `T055.mask.png` and `T055ICON.png` (120×96 cameo).
`build_missiles.py` writes `T055VLSMissile.glb` (single `body` node, embedded
128×128 atlas, 5.28 m long) and `T055VLSMissile.mask.png` (green unlit hot
exhaust/glow, lit hull), drawn at `ModelSize=144` with a cyan
`UseLineTrail=yes` trail from the `[T055VLSArt]` art section.
`build_fx.py` is pure Python/stdlib and writes the original launch effects as
whole-canvas APNG pictures: `T055VLSFlash.png` (96×96, 8 frames, 2×
`PictureSize=48,48`; white-hot/cyan deck flash, orange embers and climbing grey
exhaust smoke) and `T055VLSSmoke.png` (56×56, 6 frames, 2×
`PictureSize=28,28`; hot exhaust puff turning into rising grey smoke).
The build is deterministic: regenerating into another folder yields identical
SHA-256 hashes. Add `--preview <file.png>` to `build_art.py` for a 960×720 render plus top-down
and 60×48 inspection images next to it.

## Validate

```powershell
python tools/type055/validate.py data/Mods/Type055
```

Pure stdlib; checks the manifest, INI structure/cross-references/strings,
`SecondaryTargets=`, the VLS cold-launch keys, custom `[Animations]` and effect
art sections (APNG signatures, frame counts, PictureSize 2× canvases, non-blank
and fading frames), GLB structure and budgets (ship and missile), node names
and bounds, scaling (`ModelSize=820`, `TurretOffset=164`, hull-fixed
`SecondaryFireFLH=98,17,54`, missile `ModelSize=144`), missile art and mask
sidecar, cameo pixels, launch-geometry fit (nozzle hidden inside the deck at
spawn, clears the hatch after 7 ticks, 30-tick rise), and the triangle budget.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/type055/build_art.py -- --out .agents/type055/scratch/art-b
python tools/type055/build_fx.py --out .agents/type055/scratch/art-b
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
  130 mm gun (`T055Gun`/`T055GunE`, both with `Anim=GUNFIRE` for a stock
  muzzle flash). `T055VLSMissile` uses `ColdLaunch=yes`
  with `ColdLaunchSpeed=14` and `ColdLaunchFrames=30`, so it rises slowly
  (420 leptons ≈ 92 m over 30 ticks, about 3 m/tick) before slow homing
  (`ROT=20`, `CourseLockDuration=15`, `Acceleration=2`).
  `SensorsSight=8` matches stock `DEST`, so submerged (cloaked)
  submarines are detected and the VLS can acquire and keep them as targets.
- Missile battery balance follows a V3-like high-damage, low-rate-of-fire
  profile: `T055VLS` uses `Damage=200`, `Burst=2`, `ROF=150`, and elite
  `T055VLSE` uses `Damage=250`, `Burst=2`, `ROF=120` (the gun stats are
  unchanged). Each VLS salvo therefore hits hard but reloads slowly.
  `BurstDelay0=30` staggers the two missiles of a salvo by about half a
  second so the low rate of fire is visible in the launch sequence, and
  `Anim=T055VLSFlash` gives each shot a custom deck launch flash.
- Cold launch is deliberately visible and V3-like: `T055VLSMissile` keeps
  `ColdLaunch=yes` and `ColdLaunchSpeed=14` with `ColdLaunchFrames=30`, then
  starts slow homing with `ROT=20`, `CourseLockDuration=15` and
  `Acceleration=2`. The engine resolves a cold-launch weapon (`ColdLaunch=yes`,
  `ROT>0`) in hull space, so `SecondaryFireFLH=98,17,54` stays fixed on the
  forward 8×8 VLS deck block regardless of where the rotating 130 mm turret
  points; stock burst parity alternates the lateral side between the block's
  two outer cell columns (±17 leptons). `[T055VLSArt]` uses
  `Trailer=T055VLSSmoke` with `SpawnDelay=1` for a launch smoke puff on every
  tick (including the hatch puff on the spawn tick) beside the cyan line trail.
  `T055VLSMissile.glb` is drawn at `ModelSize=144`, so at launch its nozzle
  starts hidden inside the deck and clears the hatch after 7 ticks instead of
  popping into the air.
- The ship's firing offsets live in the ART `[T055]` section
  (`PrimaryFireFLH=36,0,61`, `SecondaryFireFLH=98,17,54`) because the engine
  reads unit FLH from ART; `t055-data.ini` keeps no inert duplicates.
- Retail references by name only: the 130 mm gun projectile image `120MM`,
  explosion/voice/sound IDs from stock data. `T055Shell` uses the stock
  `Cannon`/`Ballistic` delivery profile: `Arcing=yes` (so the shot is aimed on
  a ballistic arc instead of dropping short from a flat ROT=0 launch) and
  `SubjectToCliffs=yes`, `SubjectToElevation=yes`, `SubjectToWalls=yes`.
  `T055VLSMissile` resolves the
  dedicated `[T055VLSArt]` section in `t055-graphics.ini`, leaving retail
  `DRAGON` untouched; `T055VLSMissile.glb` / `T055VLSMissile.mask.png` and the
  two APNG launch effects (`T055VLSFlash.png`, `T055VLSSmoke.png`) are
  packaged beside the ship art.
- `ModelSize=820` is in leptons and accounts for the engine's
  `MODEL_UNITS_PER_LEPTON` conversion (~0.1657 voxels per lepton), giving about
  136 voxels body length (between stock Destroyer/Dreadnought and Carrier).
  `TurretOffset=164` (`164 / (820/180) = 36.0 m`) and the two fire FLHs are
  scaled by the same factor so the turret pivot and muzzle/launch points stay at
  the same physical positions on the 180 m hull. The VLS forward offset 98
  leptons (21.5 m) centres the forward 8×8 VLS block (16.9–26.1 m forward),
  lateral 17 leptons is the outer cell column, and height 54 leptons (11.9 m)
  is the hatch top.
- The mod is not bundled into desktop installers; the ZIP is optional.

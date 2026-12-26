# MHELI Missile Helicopter mod tooling

`data/Mods/MHELI` adds the Missile Helicopter (`MHELI`) as a fast hover gunship
with homing anti-armour missiles and a defensive anti-aircraft missile for every
house. It is a standalone mod with its own `mod.ini`, independent of the
Type055, ASMVEH and RVAN mod folders. It layers `mheli-rules.ini` /
`mheli-art.ini` onto retail `rulesmd.ini` / `artmd.ini` through `rules.ini` /
`art.ini` `[$Include]` roots and requires Ares for the all-house
`Prerequisite.Lists`.

## Role and balance

- 14.0 m fuselage, 12.6 m four-blade rotor, 4.2 m to the tail rotor top.
  `JumpJet=yes` with the stock Jumpjet locomotor, `SpeedType=Hover`,
  `MovementZone=Fly`, `HoverAttack=yes`, `ConsideredAircraft=yes`,
  `Crashable=yes`, `Speed=13`, `JumpjetSpeed=34`, `JumpjetHeight=500`,
  `ROT=6`, `Sight=8`, `Turret=no`, `Trainable=yes`.
- $1250, 220 HP, light armour, `TechLevel=8`, Battle Lab required
  (`Prerequisite=GAWEAP,GATECH`; Ares lists `NAWEAP,NATECH` and
  `YAWEAP,YATECH`). With Ares off only the stock Allied pair applies.
- Primary `MHeliATGM` (and elite `MHeliATGME`): two homing missiles per volley,
  200 damage each (`250` elite), ROF 150 (`120` elite), range 9 cells, speed 55
  (`60` elite), `MHeliATGMProj` (`AA=no`, `AG=yes`, `ROT=25`,
  `Image=MHeliMissileArt`) and `MHeliATGW`
  (`Verses=10%,20%,30%,70%,100%,110%,45%,40%,55%,100%,100%`). Strong against
  medium/heavy vehicles and structures, weak against infantry.
- Secondary `MHeliAAMissile` (and elite `MHeliAAMissileE`): 150 damage (`200`
  elite), ROF 120 (`100` elite), range 8 cells, speed 90 (`100` elite),
  `MHeliSAM` (`AA=yes`, `AG=no`, `ROT=45`, `Proximity=yes`,
  `Image=MHeliMissileArt`) and stock pure anti-air `SAMWH`. Stock weapon
  selection uses it against high-flying targets
  and fire legality admits aircraft; ground, building and infantry targets
  select the primary slot. `AG=no` keeps the projectile marked anti-air-only
  (native T41 tests it for non-techno ground/water targets).
- Visible launch cadence: the low rate of fire is shown in the firing itself.
  `BurstDelay0=30` makes the `Burst=2` ATGM fire shot 1 from one pylon and
  shot 2 from the opposite side 30 frames later; all four weapons carry
  `Anim=GUNFIRE` for a muzzle flash at the FLH on each shot. `ROT=25` (ATGM)
  and `ROT=45` (SAM) give the missiles wider, visibly slower homing turns.
  Helicopter missiles are not cold-launched (no `ColdLaunch`/
  `CourseLockDuration`); they keep the engine's air-launched motion.
- Balance: a two-missile volley does 438 damage to heavy armour (219 per
  missile after the ~110% multiplier) every 10 seconds, so one helicopter
  outranges and outdamages a Rhino ($900, 90 damage every 4.33 s, range 5.75)
  and can kite slow tanks, but its low rate of fire rewards cover and target
  choice. It costs more than a Siege Chopper ($1100, 300 HP,
  cannon plus 160 mm artillery), has less HP and no anti-infantry gun, and
  loses to anti-aircraft fire, interceptors and massed rifle infantry. Two AA
  missiles usually remove a stock harrier; it is not a transport or a
  replacement for the Siege Chopper's deploy role.
- Both projectiles draw the original `[MHeliMissileArt]` section (`Voxel=yes`,
  `Model=MHeliMissile.glb`, `ModelSize=240`, orange `UseLineTrail=yes` with
  `LineTrailColor=255,128,32` and decrement 14, plus the stock
  `Trailer=DURASMOKE` smoke trail at `SpawnDelay=2` frames cadence).
- `WalkRate=1` and `IdleRate=1` advance the body animation counter while moving
  and while hovering, so the main and tail rotors spin in place.
- Long human playtesting was not performed; balance follows the numbers above
  and the headless smoke tests plus the real-data capture.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/mheli/build_art.py -- --out data/Mods/MHELI
```

This writes:
- `MHELI.glb`: nodes `body` and `shadow`, plus the body's `rotor_main` and
  `rotor_tail` child nodes at their hub origins and one embedded `body` glTF
  animation clip (8 linear rotation keys per rotor) that spins them about
  glTF +Y and +X; embedded 512x512 base-colour atlas; olive-grey fuselage with
  raised cockpit canopy, chin sensor ball, twin engine nacelles, four-blade
  main rotor with house-colour tips, stub wings with four under-wing 2x2
  missile pods, wingtip anti-air missiles, tail fin with house-colour band,
  horizontal stabiliser, tail rotor and landing skids.
- `MHELI.mask.png`: 512x512 RGBA; red house-colour bands/stripes/tips, green
  unlit navigation lamps and beacon.
- `MHELIICON.png`: 120x96 opaque cameo labelled `MSL`.
- `MHeliMissile.glb`: original projectile model, single identity `body` node,
  forward along glTF +Z, 5.28 m long, 1.38 m fin span, 912 triangles, embedded
  128x128 atlas (olive body, red bands, pale nose, orange flame).
- `MHeliMissile.mask.png`: 128x128 RGBA sidecar with green unlit flame/accent
  tiles (`g=255`) and black lit tiles.

The build is deterministic: regenerating into another folder yields identical
SHA-256 hashes. Add `--preview <file.png>` for a 960x720 render, top-down
`-top`, 60x48 `-60` and projectile `-missile` inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools/mheli/validate.py data/Mods/MHELI
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected unit, weapon, projectile, warhead, graphics and missile-art
values (`BurstDelay0=30`, `WalkRate`/`IdleRate`, weapon `Anim=GUNFIRE`, the
lower `ROT=25`/`45`, and `[MHeliMissileArt]` with `ModelSize=240`, orange line
trail, `Trailer=DURASMOKE` and `SpawnDelay=2`), exact
English and zh-CN strings (UTF-8 without BOM), GLB structure and budgets
(1200-7000 triangles, <=1.5 MiB), node names (`body`, `shadow`, `rotor_main`,
`rotor_tail` parented to `body`) and bounds, the single `body` rotor animation
clip and its key accessors, scaling (`ModelSize=520` for the 14.0 m body,
`Turret=no`, no `TurretOffset`, both FLHs matching the art and rules copies and
sitting on the model), mask/cameo headers and pixels, the cameo `MSL` label,
and the projectile GLB/mask (`MHeliMissile.glb` single `body` node, 128x128
atlas, 100-10000 triangles, 5.28 m length, 1.38 m fin span; 128x128 RGBA mask
with lit and unlit tile pixels). All five generated art files and all runtime
files (`MHeliMissile.glb`, `MHeliMissile.mask.png` included) are checked.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/mheli/build_art.py -- --out .agents/type055/scratch/mheli-art-b
D:\python313\python.exe tools/mheli/validate.py .agents/type055/scratch/mheli-art-b --compare data/Mods/MHELI
```

## Package

```powershell
D:\python313\python.exe tools/mheli/package.py MHELI.zip
D:\python313\python.exe tools/mheli/package.py --check MHELI.zip
```

The deterministic ZIP contains only the runtime mod files plus
`mod-files.txt` (no scripts or docs) and installs with **Options -> Mods ->
Add Mod**.

## Install and play

Copy `data/Mods/MHELI` into the game profile's `Mods/` folder (or import the
ZIP with **Add Mod**), enable it in **Options -> Mods**, then start a
skirmish. Build it from a War Factory after a Battle Lab; new strings are
visible in English (`strings.ini`) and Simplified Chinese
(`strings.zh-CN.ini`).

## Notes

- `rules.ini` includes `rulesmd.ini` then `mheli-rules.ini`; `art.ini` includes
  `artmd.ini` then `mheli-art.ini`. No retail INIs are copied into the mod.
- The Jumpjet locomotor CLSID is
  `{92612C46-F71F-11d1-AC9F-006008055BB5}` (the same one stock SHAD/SCHP use).
- `ModelSize=520` maps 520 leptons to the 14.0 m body (about 37.14 leptons/m).
  `PrimaryFireFLH=63,94,55` is the starboard outer under-wing pod muzzle;
  `SecondaryFireFLH=67,109,76` is the starboard wingtip AAM rail. The FLHs are
  in both the art section (where the engine reads them) and the rules section
  as a mirrored design copy.
- `Turret=no`, so the model has `body`, `shadow` and the two body-child rotor
  nodes and turns its whole hull toward targets through the stock jumpjet
  facing path. `WalkRate=1` / `IdleRate=1` keep the body animation counter
  advancing while moving and hovering so the `body` clip spins both rotors.
- `BurstDelay0=30` spaces the two ATGM missiles 30 frames apart (shot 2 from
  the opposite pylon); each shot shows `Anim=GUNFIRE` at the FLH, and the
  `DURASMOKE` trailer plus orange line trail follow the slower-turning
  (`ROT=25`/`45`) missile model.
- `MHeliATGMProj` and `MHeliSAM` resolve `Image=MHeliMissileArt` in
  `mheli-art.ini` (a dedicated `Voxel=yes` `Model=MHeliMissile.glb`
  `ModelSize=240` section matching the Type055/ASMVEH projectile convention,
  plus the orange line trail and smoke trailer).
- The mod is not bundled into desktop installers; the ZIP is optional.

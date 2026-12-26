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
  110 damage each (`130` elite), ROF 75 (`65` elite), range 9 cells, speed 55
  (`60` elite), `MHeliATGMProj` (`AA=no`, `AG=yes`, `ROT=60`) and `MHeliATGW`
  (`Verses=10%,20%,30%,70%,100%,110%,45%,40%,55%,100%,100%`). Strong against
  medium/heavy vehicles and structures, weak against infantry.
- Secondary `MHeliAAMissile` (and elite `MHeliAAMissileE`): 60 damage (`75`
  elite), ROF 50 (`45` elite), range 8 cells, speed 90 (`100` elite),
  `MHeliSAM` (`AA=yes`, `AG=no`, `ROT=90`, `Proximity=yes`) and stock pure
  anti-air `SAMWH`. Stock weapon selection uses it against high-flying targets
  and fire legality admits aircraft; ground, building and infantry targets
  select the primary slot. `AG=no` keeps the projectile marked anti-air-only
  (native T41 tests it for non-techno ground/water targets).
- Balance: a two-missile volley does 242 damage to heavy armour (121 per
  missile after the ~110% multiplier) every 5 seconds, so one helicopter
  outranges and outdamages a Rhino ($900, 90 damage every 4.33 s, range 5.75)
  and can kite slow tanks. It costs more than a Siege Chopper ($1100, 300 HP,
  cannon plus 160 mm artillery), has less HP and no anti-infantry gun, and
  loses to anti-aircraft fire, interceptors and massed rifle infantry. Two AA
  missiles usually remove a stock harrier; it is not a transport or a
  replacement for the Siege Chopper's deploy role.
- Long human playtesting was not performed; balance follows the numbers above
  and the headless smoke tests plus the real-data capture.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/mheli/build_art.py -- --out data/Mods/MHELI
```

This writes `MHELI.glb` (nodes `body`, `shadow`; embedded 512x512 base-colour
atlas; olive-grey fuselage with raised cockpit canopy, chin sensor ball, twin
engine nacelles, four-blade main rotor with house-colour tips, stub wings with
four under-wing 2x2 missile pods, wingtip anti-air missiles, tail fin with
house-colour band, horizontal stabiliser, tail rotor and landing skids),
`MHELI.mask.png` (512x512 RGBA; red house-colour bands/stripes/tips, green
unlit navigation lamps and beacon) and `MHELIICON.png` (120x96 opaque cameo
labelled `MSL`). The build is deterministic: regenerating into another folder
yields identical SHA-256 hashes. Add `--preview <file.png>` for a 960x720 render
plus top-down and 60x48 inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools/mheli/validate.py data/Mods/MHELI
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected values, exact English and zh-CN strings (UTF-8 without BOM), GLB
structure and budgets (1200-7000 triangles, <=1.5 MiB), node names and bounds,
scaling (`ModelSize=520` for the 14.0 m body, `Turret=no`, no `TurretOffset`,
both FLHs matching the art and rules copies and sitting on the model), all
weapon/projectile/warhead sections, mask/cameo headers and pixels, and the
cameo `MSL` label.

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
- `Turret=no`, so the model has only `body` and `shadow` nodes and turns its
  whole hull toward targets through the stock jumpjet facing path.
- The mod is not bundled into desktop installers; the ZIP is optional.

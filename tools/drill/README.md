# DRILL Deep-Drill Mining Truck mod tooling

`data/Mods/DRILL` adds the Deep-Drill Mining Truck (`DRILL`) as a slow,
heavily armoured late-game ore truck for every house. It is a standalone mod
with its own `mod.ini`, independent of the Type055, ASMVEH, RVAN, MHELI and
HLIFT mod folders. It layers `drill-rules.ini` / `drill-art.ini` onto retail
`rulesmd.ini` / `artmd.ini` through `rules.ini` / `art.ini` `[$Include]` roots
and requires Ares for the all-house `Prerequisite.Lists` and the Yuri
refinery `DockUnloadCell=` override.

## Role and balance

- 9.6 m long x 3.6 m wide x 4.21 m high (4.2 m design height), eight-wheeled
  industrial mining truck with a sloped cab, ore hopper with visible crystals,
  A-frame drill mast and rotary drill string, plus a roof cupola autocannon.
  `Harvester=yes`, `ResourceGatherer=yes`, `Storage=80`,
  `Dock=NAREFN,GAREFN,YAREFN`, `PipScale=Tiberium`, `Nominal=yes`,
  `ToProtect=yes`, `CrateGoodie=no`, non-teleporting drive locomotor
  `{4A582741-9839-11d1-B709-00A024DDAFD1}`, `Speed=3`, `SpeedType=Wheel`,
  `MovementZone=Crusher`, `ROT=4`.
- $2000, 1500 HP, heavy armour, `TechLevel=8`, Battle Lab, War Factory and
  Refinery required (`Prerequisite=GAWEAP,PROC,GATECH`; Ares lists
  `NAWEAP,PROC,NATECH` and `YAWEAP,PROC,YATECH`). With Ares off only the
  stock Allied pair applies. `Soylent=1000`, `Points=60`, `Weight=5.0`,
  `Size=4`, `Crewed=yes`, `SelfHealing=yes`, `Trainable=yes`,
  `OpportunityFire=yes`, `Turret=yes`.
- All-house support: the stock Yuri refinery (`YAREFN`) does not accept
  unloading by default, so this mod adds the mod-only rules override
  `[YAREFN] DockUnload=yes` and art override `[YAREFN] DockUnloadCell=2,1`.
  Stock `YAREFN` is a 2x2 foundation while the Ares default
  `DockUnloadCell=3,1` puts the pad outside its footprint, where the unload
  pass's west-cell building lookup cannot find the refinery; `2,1` puts the
  pad just east of the 2x2 footprint with the building's east cell to its
  west. Both overrides rely on the mod's required Ares extension. The truck
  is owned by all ten skirmish countries and docks at all three refineries.
- Single defensive autocannon `DrillGun` (elite `DrillGunE`): 40 damage
  (`55` elite), ROF 30 (`25` elite), range 6 cells, speed 110, invisible
  projectile `DrillRound` (`AA=no`, `AG=yes`, `Inviso=yes`, `Image=none`,
  `Shadow=no`, `SubjectToElevation=yes`, `SubjectToCliffs=yes`,
  `SubjectToWalls=yes`) with stock `HARVWH` warhead, `WarMinerAttack` report
  and `GUNFIRE` muzzle animation. It has no secondary slot.
- Late-game ore-truck balance: compared with the $1400 Chrono Miner and War
  Miner (1000 HP, speed 4, Storage 20 / 40, TechLevel 1), DRILL costs 1.43x
  and must wait for a Battle Lab, moves at speed 3, has no chrono teleport,
  carries 80 bales per load (2x the War Miner's 40, 4x the Chrono Miner's
  20), has 1.5x the HP and heavy armour, and sells for 1000 rather than its
  full cost. Its autocannon is a defensive anti-infantry/light-vehicle gun:
  `HARVWH` does 100% to unarmoured infantry, 80% to flak, 70% to plate, 50%
  to light, 20% to medium/heavy, 15% to wood, and 10% to steel/concrete, so
  tanks, aircraft, artillery and concentrated attacks still counter it. It
  cannot attack aircraft (`AA=no`). Long human playtesting was not performed;
  balance follows these numbers plus the headless smoke tests and the real
  captures.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/drill/build_art.py -- --out data/Mods/DRILL
```

This writes `DRILL.glb` (nodes `body`, `turret`, `barrel`, `shadow`;
512x512 embedded atlas; ochre eight-wheel mining truck with sloped cab, ore
hopper and raw green/cyan crystals, A-frame drill mast, rotary drill string,
hazard stripes, house-colour bands, roof cupola autocannon and separate turret
and barrel pivots), `DRILL.mask.png` (512x512 RGBA; red house-colour trim and
green unlit lamps) and `DRILLICON.png` (120x96 opaque cameo labelled `DRL`).
The build is deterministic: regenerating into another folder yields identical
SHA-256 hashes. Add `--preview <file.png>` for a 960x720 render plus top-down
and 60x48 inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools\drill\validate.py data\Mods\DRILL
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected values, exact English and zh-CN strings (UTF-8 without BOM), GLB
structure and budgets (1800-7000 triangles, <=1.5 MiB), node names `body`,
`turret`, `barrel`, `shadow` and bounds, scaling (`ModelSize=300` for the
9.6 m body, `TurretOffset=97` = 3.10 m pivot, `Turret=yes`, `PrimaryFireFLH`
matching the art and rules copies and sitting on the turret-relative muzzle,
no secondary), weapon/projectile sections, `[YAREFN] DockUnload=yes` and
`[YAREFN] DockUnloadCell=2,1`, mask and cameo headers/pixels, and the cameo
`DRL` label.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/drill/build_art.py -- --out .agents/type055/scratch/drill-art-b
D:\python313\python.exe tools\drill\validate.py .agents/type055/scratch/drill-art-b --compare data/Mods/DRILL
```

## Package

```powershell
D:\python313\python.exe tools\drill\package.py DRILL.zip
D:\python313\python.exe tools\drill\package.py --check DRILL.zip
```

The deterministic ZIP contains only the runtime mod files plus
`mod-files.txt` (no scripts or docs) and installs with **Options -> Mods ->
Add Mod**.

## Install and play

Copy `data/Mods/DRILL` into the game profile's `Mods/` folder (or import the
ZIP with **Add Mod**), enable it in **Options -> Mods**, then start a
skirmish. Build it from a War Factory after a Battle Lab and Refinery; new
strings are visible in English (`strings.ini`) and Simplified Chinese
(`strings.zh-CN.ini`).

## Notes

- `rules.ini` includes `rulesmd.ini` then `drill-rules.ini`; `art.ini`
  includes `artmd.ini` then `drill-art.ini`. No retail INIs are copied into
  the mod.
- `ModelSize=300` maps 300 leptons to the 9.6 m hull (31.25 leptons/m).
  `TurretOffset=97` places the turret pivot 3.10 m forward of the origin, and
  `PrimaryFireFLH=83,0,112` is the turret-relative muzzle 2.656 m forward of
  that pivot and 3.584 m above ground, in both the art section (where the
  engine reads it) and the rules section as a mirrored design copy.
- `[YAREFN] DockUnload=yes` (rules) and `[YAREFN] DockUnloadCell=2,1` (art)
  are mod-only overrides so Yuri can unload the truck at his own 2x2 refinery;
  both are validated by the real Yuri mine/refinery capture (the first 5000
  tick probe without `DockUnloadCell` reached Unload but never drained cargo,
  while the `2,1` capture unloaded all 80 bales for +$2000 and resumed
  harvesting).
- The mod is not bundled into desktop installers; the ZIP is optional.

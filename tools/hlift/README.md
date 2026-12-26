# HLIFT Heavy Lift Helicopter mod tooling

`data/Mods/HLIFT` adds the Heavy Lift Helicopter (`HLIFT`) as a heavy
tandem-rotor airborne transport for every house. It is a standalone mod with
its own `mod.ini`, independent of the Type055, ASMVEH, RVAN and MHELI mod
folders. It layers `hlift-rules.ini` / `hlift-art.ini` onto retail
`rulesmd.ini` / `artmd.ini` through `rules.ini` / `art.ini` `[$Include]` roots
and requires Ares for the all-house `Prerequisite.Lists`.

## Role and balance

- 20.89 m overall rotor-tip span, 12.8 m across the front blades, 5.68 m to
  the rear rotor hub, 17 m cabin/nacelle fuselage. `JumpJet=yes` with the stock
  Jumpjet locomotor, `SpeedType=Hover`, `MovementZone=Fly`, `HoverAttack=yes`,
  `ConsideredAircraft=yes`, `Landable=yes`, `Crashable=yes`, `Speed=11`,
  `JumpjetSpeed=24`, `JumpjetClimb=8`, `JumpjetCrash=45`, `JumpjetHeight=500`,
  `JumpjetTurnRate=3`, `JumpjetAccel=6`, `ROT=4`, `Sight=7`, `Turret=no`,
  `Trainable=yes`, `CanPassiveAquire=no`.
- $1750, 400 HP, light armour, `TechLevel=8`, Battle Lab required
  (`Prerequisite=GAWEAP,GATECH`; Ares lists `NAWEAP,NATECH` and
  `YAWEAP,YATECH`). With Ares off only the stock Allied pair applies.
- Airborne heavy transport: `Passengers=16`, `SizeLimit=2`, `PipScale=Passengers`.
  It carries sixteen Size=1 infantry (or eight Size=2 heavy infantry) across
  land and water, lands anywhere (`Landable=yes`) and uses the stock
  `EnterTransport` / `ExitTransport` sounds.
- Single defensive door gun `HLiftGun` (elite `HLiftGunE`): 30 damage (`35`
  elite), ROF 30, range 6 cells, speed 100, `HLiftGunProj` (`AA=no`, `AG=yes`,
  `Inviso=yes`, `Image=none`, `Shadow=no`, invisible shell) with stock `SA`
  (`SSA` elite) warhead, `OmniFire=yes`, and
  stock `BlackOpsAttack` report plus `MGUN-*` muzzle animations. It has no
  anti-aircraft or anti-armour weapon, and no secondary slot.
- Tandem-lift balance: compared with the $1000 Nighthawk (5 seats, 175 HP,
  speed 14, 35-damage door gun), HLIFT costs 1.75x, carries 3.2x the infantry,
  has 2.3x the HP, but flies at 11 vs 14, turns and accelerates more slowly
  (`JumpjetTurnRate=3`, `JumpjetAccel=6`, `ROT=4`), presents a much larger
  target and needs a Battle Lab. Its door gun is weaker against vehicles
  (`SA` does 50% to light, 25% to medium/heavy) and only one gun covers the
  whole helicopter, so massed anti-aircraft fire, interceptors and rocketeers
  remain its counter. It carries no vehicles and is not a replacement for the
  Siege Chopper's deploy role. Long human playtesting was not performed;
  balance follows these numbers plus the headless smoke tests and the real
  capture.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/hlift/build_art.py -- --out data/Mods/HLIFT
```

This writes `HLIFT.glb` (nodes `body`, `shadow`; embedded 512x512 base-colour
atlas; olive-drab boxy fuselage with raised glazed cockpit greenhouse, square
cabin windows, starboard sliding door and pintle door gun, rear loading ramp
with hazard edge, twin roof turboshaft nacelles, tall rear rotor pylon, two
three-blade tandem rotors with house-colour blade tips, swept tail fin with
house-colour band, horizontal stabiliser, four-wheel side sponsons plus tail
wheel, and navigation/beacon lamps), `HLIFT.mask.png` (512x512 RGBA; red
house-colour trim/bands/tips, green unlit lamps) and `HLIFTICON.png` (120x96
opaque cameo labelled `LFT`). The build is deterministic: regenerating into
another folder yields identical SHA-256 hashes. Add `--preview <file.png>` for
a 960x720 render plus top-down and 60x48 inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools\hlift\validate.py data\Mods\HLIFT
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected values, exact English and zh-CN strings (UTF-8 without BOM), GLB
structure and budgets (1500-7000 triangles, <=1.5 MiB), node names and bounds,
scaling (`ModelSize=760` for the 20.89 m rotor-tip length, `Turret=no`, no
`TurretOffset`, `PrimaryFireFLH` matching the art and rules copies and sitting
on the door gun muzzle, no secondary), door gun/projectile sections, mask and
cameo headers/pixels, and the cameo `LFT` label.

To prove deterministic regeneration:

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/hlift/build_art.py -- --out .agents/type055/scratch/hlift-art-b
D:\python313\python.exe tools\hlift\validate.py .agents\type055\scratch\hlift-art-b --compare data\Mods\HLIFT
```

## Package

```powershell
D:\python313\python.exe tools\hlift\package.py HLIFT.zip
D:\python313\python.exe tools\hlift\package.py --check HLIFT.zip
```

The deterministic ZIP contains only the runtime mod files plus
`mod-files.txt` (no scripts or docs) and installs with **Options -> Mods ->
Add Mod**.

## Install and play

Copy `data/Mods/HLIFT` into the game profile's `Mods/` folder (or import the
ZIP with **Add Mod**), enable it in **Options -> Mods**, then start a
skirmish. Build it from a War Factory after a Battle Lab; new strings are
visible in English (`strings.ini`) and Simplified Chinese
(`strings.zh-CN.ini`).

## Notes

- `rules.ini` includes `rulesmd.ini` then `hlift-rules.ini`; `art.ini`
  includes `artmd.ini` then `hlift-art.ini`. No retail INIs are copied into
  the mod.
- The Jumpjet locomotor CLSID is
  `{92612C46-F71F-11d1-AC9F-006008055BB5}` (the same one stock SHAD/SCHP use).
  The canonical lowercase `Jumpjet*` keys are used: stock `rulesmd.ini`
  misspells `JumpJetTurnRate`/`JumpJetAccel` with a capital J, which gamemd
  ignores; HLIFT deliberately authors `JumpjetTurnRate=3` and `JumpjetAccel=6`.
- `ModelSize=760` maps 760 leptons to the 20.89 m rotor-tip length (about
  36.4 leptons/m). `PrimaryFireFLH=181,68,75` is the starboard forward door
  gun muzzle in both the art section (where the engine reads it) and the rules
  section as a mirrored design copy.
- `Turret=no`, so the model has only `body` and `shadow` nodes and turns its
  whole hull toward targets through the stock jumpjet facing path.
- The mod is not bundled into desktop installers; the ZIP is optional.

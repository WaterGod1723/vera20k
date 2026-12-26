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
- Single weapon slot: `Primary=ASMLauncher` (`Damage=300`, `ROF=180`,
  `Range=13`), `ElitePrimary=ASMLauncherE` (`Damage=400`, `ROF=150`). No
  `Secondary`/`EliteSecondary`. The V3-like high-damage, low-rate-of-fire
  profile keeps sustained DPS modest while making each missile count. Both
  launcher sections use `Anim=GUNFIRE` for a stock muzzle flash; `Burst=1`,
  so no `BurstDelay0` is set.
- `ASMMissile` (`Image=ASMMissileArt`, `AA=no`, `AG=yes`, `Arm=2`, `ROT=20`,
  `ColdLaunch=yes`, `ColdLaunchSpeed=32`, `ColdLaunchFrames=36`,
  `CourseLockDuration=20`, `Acceleration=2`) ejects vertically for 36 frames
  (2.4 s), then accelerates slowly and turns slowly onto surface ships and
  land targets. Because `AA=no`, high-flying aircraft are not a legal target.
  `[ASMMissileArt]` adds `Trailer=DURASMOKE` with `SpawnDelay=2` for a stock
  smoke trail beside the orange line trail.
- `ASMWH` (`Wall=yes`, `Wood=yes`, `CellSpread=1`, `PercentAtMax=0.25`,
  `Verses=5%,15%,30%,60%,85%,110%,85%,75%,65%,100%,100%`) deals about 330
  damage per hit against heavy armour (300 × 1.10; the native percent parser
  and damage truncation land on 329 in the headless path) — roughly 27.5 DPS
  versus heavy ships for $1400 at ROF 180 (12 s). Elite 400 damage at ROF 150
  deals about 440 per hit (439 in the headless path) and roughly 44 DPS. It is
  weak against infantry (5/15/30%) and mediocre against light vehicles (60%),
  while damaging buildings at 85/75/65% (about 255 per hit).
- Range 13 marginally outranges Destroyer guns (8), Aegis (12) and Type 055 VLS
  (11), but loses to Dreadnought/V3 artillery, aircraft, close armour/infantry
  and submerged submarines. Compared with V3 ($800, range 18, 150 HP) it costs
  more, reaches less far, is tougher ($1400 for 320 HP) and trades
  anti-building/anti-ground flexibility for a heavy-armour anti-ship warhead.
  Type 055 ($2200, 1200 HP, heavy) kills an exposed truck with a single VLS
  burst once its weapons are in range; two or three trucks in prepared
  positions threaten ships but do not replace a fleet.
- Prerequisites: `GAWEAP,GATECH` with Ares lists `NAWEAP,NATECH` and
  `YAWEAP,YATECH`; with Ares off only the Allied fallback pair applies.
- Long human playtesting was not performed; balance is derived from the
  numbers above and headless combat smoke tests.

## Regenerate the art

Art is fully procedural (Blender 5.3.1 headless, no external images or fonts):

```powershell
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/asmveh/build_art.py -- --out data/Mods/ASMVEH
& 'E:\blender-5.3.1-windows-x64\blender.exe' -b --factory-startup --python tools/missile_art/build_missiles.py -- --out-root data/Mods --only ASM --merged data/Mods/Type055ASM
```

`build_missiles.py` also writes the matching Type 055 VLS missile when `--only` is omitted.

This writes `ASMVEH.glb` (nodes `body`, `shadow`; embedded 512×512
base-colour atlas; ~12.0 m long, 2.9 m wide, ~5.6 m high 8×8 TEL truck with
twin 20°-elevated canisters, cab, wheels, stabilizer jacks and radar/optics
mast), `ASMVEH.mask.png` (512×512 RGBA; red house colour on cab doors, roof
stripe and tail markings, green unlit headlights/taillights/convoy lamps) and
`ASMVEHICON.png` (120×96 opaque cameo labelled `ASM`). `build_missiles.py`
writes `ASMMissile.glb` (single `body` node, embedded 128×128 atlas, 5.28 m
long) and `ASMMissile.mask.png` (green unlit hot exhaust/glow, lit hull).
`ASMMissile` is drawn at `ModelSize=240` with an orange
`UseLineTrail=yes` trail instead of retail `DRAGON`. The build is
deterministic: regenerating into another folder yields identical SHA-256
hashes. Add `--preview <file.png>` for a 960×720 render plus top-down and 60×48
inspection images next to it.

## Validate

```powershell
D:\python313\python.exe tools/asmveh/validate.py data/Mods/ASMVEH
```

Pure stdlib; checks the manifest, INI include roots/cross-references/forbidden
keys/expected values, exact English and zh-CN strings (UTF-8 without BOM), the
missile cold-launch keys, GLB structure and budgets (2500–5000 triangles for
the truck, 100–10000 for the missile; ≤1.5 MiB each), node names and bounds,
scaling (`ModelSize=380`, `Turret=no`, no `TurretOffset`,
`PrimaryFireFLH=35,0,165`), mask/cameo headers and pixels, the missile
art/mask checks and the cameo `ASM` label.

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
- `ASMMissile` resolves `[ASMMissileArt]` in `asm-art.ini` (a dedicated
  projectile section, so retail `DRAGON` users stay untouched); no
  `[ProjectileTypes]` list is needed. The long visible cold launch, slow
  `ROT=20` turn with `Acceleration=2`/`CourseLockDuration=20`, muzzle flash,
  and `DURASMOKE` smoke trailer are all stock-engine keys. `ASMMissile.glb` /
  `ASMMissile.mask.png` are packaged alongside the truck art.
  Explosion/voice/particle names remain stock data references.
- The mod is not bundled into desktop installers; the ZIP is optional.

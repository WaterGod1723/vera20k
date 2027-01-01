# AWACS Command Helicopter

The optional mod in [data/Mods/AWACS](../../data/Mods/AWACS) adds two unarmed
command helicopters: the early-warning `AWACS` with a small simulation module
(`rules.wasm`) that coordinates nearby combat vehicles, and the
`ATTACK_AWACS` Attack Command Helicopter that carries the neural attack layer
in the game executable (select the helicopter alone and click the map to set
its attack centre).

## What it does

- **Build:** War Factory plus Battle Lab for every house (Ares prerequisite
  lists), cost 1500, 240 HP, light armour, `BuildLimit=1`, tech level 9.
- **Early warning:** `Sight=12`, `SensorsSight=10`, `DetectDisguise=yes`,
  `DetectDisguiseRange=8`. It has no weapons and relies on escorted combat
  vehicles.
- **Command circle:** every game second the module scans a 10-cell circle
  around each live AWACS:
  - Armed friendly vehicles inside the circle gain **+12% firepower** and
    **+10% armour**, refreshed while they stay in range and expiring three
    seconds after leaving or after the AWACS is lost.
  - Idle (`Guard` / `Area Guard`) vehicles are matched to visible enemy
    intruders inside the circle. Intruders nearest the AWACS are served first.
    Vehicles are handed out round by round, each to the nearest target, until
    every target receives a share sized by its health: 1 (up to 150 HP), 2
    (up to 350), 3 (up to 700) or 4 vehicles. Several intruders therefore split
    the escort evenly instead of all vehicles chasing the first target.
  - A vehicle is only ordered when it is not already attacking its assigned
    target. Manual player orders (Move, Attack, Stop, ...) leave a vehicle's
    mission non-idle, so the module does not override them, and a target's
    share counts attackers already on it so new idle vehicles are not piled
    onto a target that is already covered.
- The scan is stateless apart from the game's own mission state: it is
  deterministic, safe across save/load, and needs no module variables.

The aircraft is a 16 m twin-engine helicopter with a 15 m four-blade main
rotor, tail rotor, a 4.3 m dorsal rotodome, under-wing electronic-warfare
pods and fixed tricycle landing gear. `AWACS.glb` carries a 64-key `body`
clip that rotates the main rotor (2 turns per loop), tail rotor (4 turns) and
radar dome (1 slow turn, with an asymmetric house-colour sweep stripe and rim
beacon) every Foot body frame (`WalkRate=1`, `IdleRate=1`).

## Runtime files

Both vehicles share the same art/model files but have separate rules and
string entries (`ATTACK_AWACS` is the attack command helicopter). Runtime files:

`mod.ini`, `rules.ini`, `art.ini`, `awacs-rules.ini`, `awacs-art.ini`,
`strings.ini`, `strings.zh-CN.ini`, `AWACS.glb`, `AWACS.mask.png`,
`AWACSICON.png`, `rules.wasm`. Packaging writes `mod-files.txt`.

## Validate

Run from the repository root with Python 3.11 or newer:

```sh
python tools/awacs/validate.py
python -m unittest tools.awacs.test_awacs
python tools/awacs/package.py AWACS.zip
python tools/awacs/package.py --check AWACS.zip
```

`validate.py` checks the manifest and include roots, the unit and art values,
both string tables, the GLB nodes, bounds, 64-key animation clip, mask and
cameo PNGs, and the module's Wasm container and `vera:sim@1.0` import.

## Rebuild the art

`build_art.py` is an original procedural Blender generator (tested with
Blender 5.3.1 headless):

```sh
blender -b --factory-startup --python tools/awacs/build_art.py -- \
  --out data/Mods/AWACS --preview target/awacs/art-preview.png
```

Rebuilding into two folders produces byte-identical `AWACS.glb`,
`AWACS.mask.png` and `AWACSICON.png`.

## Rebuild the simulation module

`tools/awacs/rules` is a `no_std` Rust crate using the VERA20K Rust SDK from
the [wasm-sdk](https://github.com/YuriPlanet/wasm-sdk) repository. Point
`--sdk` at a wasm-sdk checkout (or directly at `rust/vera20k-sdk`):

```sh
python tools/awacs/build_rules.py --sdk ../wasm-sdk
python tools/awacs/build_rules.py --sdk ../wasm-sdk --check
```

The build script uses the `wasm32-unknown-unknown` target and sets the Wasm
MVP feature flags the engine accepts. Check a built module with
`asset wasm-check data/Mods/AWACS/rules.wasm`.

## Gameplay evidence

Measured with the real engine in isolated `map-observe-v1` captures
(`AWACS` + four idle `MTNK` against two `HTNK`, and an `MTNK` vs `HTNK` duel
with and without an AWACS):

- With no player commands, all four Guard tanks switch to Attack within the
  first scan and split two per intruder (`Entity 6` and `Entity 7`); both
  intruders are destroyed. The same split happens with fog of war and shroud
  enabled.
- An `MTNK` manually ordered to Move keeps its Move mission while the other
  three tanks are directed against both intruders.
- With an AWACS in range, an `MTNK` hit deals 72 damage instead of 65
  (`65 × 1.12`), and an `HTNK` return hit deals 81 damage instead of 90
  (`90 / 1.10`).
- Captures at ticks 3, 12 and 21 show the main rotor and radome turning while
  the AWACS idles in `Guard`; the log reports `Mod in use`, the mod's rules/art
  include chain, the cameo and the module-enabled match.
- `asset wasm-check` reports `{"bytes":3759,"ok":true}`; rebuilding
  `build_rules.py --check` reproduces the checked-in module.

Long human playtesting across all factions and online matches was not
performed; the balance numbers are the role-based starting point above.

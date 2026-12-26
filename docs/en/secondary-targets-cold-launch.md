# Secondary targets and projectile cold launch

Two opt-in VERA20k rules extensions for mods that need finer weapon selection
or vertical-launch missiles. Without the new keys, stock rules parse and play
exactly as before.

## `SecondaryTargets=`

An optional comma-separated token list on a TechnoType (`[InfantryTypes]`,
`[VehicleTypes]`, `[AircraftTypes]`, or `[BuildingTypes]`). It selects slot 1
(the `Secondary=`/`EliteSecondary=` weapon) for the listed target classes,
after every stock weapon-selection arm has had its chance.

- Tokens are trimmed and ASCII case-insensitive; empty or unknown tokens are
  ignored. The default is empty, which disables the extension.
- `infantry`: target is infantry.
- `vehicles`: target is a unit on land (not `Naval=yes` and not on water/beach).
- `naval`: target is a surface unit (`Naval=yes` or on water/beach), excluding
  underwater units.
- `submerged`: target is submerged (`Underwater=yes` or the submerged flag).
- `aircraft`: target is an aircraft.
- `buildings`: target is a building.
- `land`: target is a cell or terrain object whose land type is not water/beach.
- `water`: target is a cell whose land type is water or beach.
- `cells`: any cell or terrain-object target.
- `all`: any target, including technos, cells, and terrain objects.

Terrain-object targets (`Terrain`) carry no land type in the selector, so they
match `land`, `cells`, and `all`, and never `water`.

Selection order:

1. All stock arms run first, including the stock zero-Verses primary/secondary
   fallbacks (`R` and `S`). A target the primary cannot damage still falls back
   exactly as in stock, even when it matches `SecondaryTargets=`.
2. For cell and terrain targets, `SecondaryTargets=` is checked after the
   stock primary and Firestorm-webbable arms and before the stock cell gate.
3. For techno targets, `SecondaryTargets=` is checked after the zero-Verses
   fallbacks and before the stock naval/water and anti-air arms.

Example:

```ini
[T055]
Primary=T055Gun
Secondary=T055VLS
NavalTargeting=1
SecondaryTargets=naval,submerged,aircraft,vehicles,buildings
```

## Projectile cold launch

Optional keys on a `[ProjectileTypes]` section:

- `ColdLaunch=yes|no` (default `no`): when `ROT > 0`, the projectile ejects
  vertically before homing. Ignored when `ROT <= 0`.
- `ColdLaunchSpeed=` (default `32`, clamped to `1..=255`; non-positive values
  fall back to `32`): vertical ejection speed in leptons per frame.
- `ColdLaunchFrames=` (default `12`, clamped to `0..=300`; `0` skips the
  ejection phase and homes immediately): number of ejection frames.

During ejection the projectile keeps its x/y coordinate, moves straight up by
`ColdLaunchSpeed` each frame, and keeps velocity `(0, 0, speed)`. It does not
steer, run the ranged proximity fuse, or test target reach. Map bounds, ground
collision, and Firestorm handling still apply. On the frame after the counter
reaches zero, normal guided flight resumes.

A weapon whose projectile has `ColdLaunch=yes` and `ROT > 0` launches from its
firing FLH in **hull space**: `TurretOffset=` and the turret facing are
skipped, so the FLH stays at its authored cell on the hull however the turret
turns (for example a VLS cell, while the same ship's ordinary gun keeps the
stock turret-space FLH). Stock burst parity still alternates the lateral side
of hull-space `SecondaryFireFLH=` on odd bursts. Other weapons are unchanged.

Example:

```ini
[T055VLSMissile]
ROT=60
ColdLaunch=yes
ColdLaunchSpeed=32
ColdLaunchFrames=12
```

Cold-launch state is saved with the projectile (`cold_launch_frames_remaining`,
`cold_launch_speed`); older saves load with both zero and keep stock guided
flight.

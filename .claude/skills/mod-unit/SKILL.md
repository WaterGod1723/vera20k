---
name: mod-unit
description: >
  Design, build, extend, balance, validate and accept a VERA20k unit mod
  (rules, original GLB/PNG art, strings, smoke tests and in-game capture).
  Use when adding or changing a modded unit, or when a modded unit is
  mis-scaled, missing, unbuildable, cannot acquire targets, or its weapons do
  not fire or look wrong.
---

# VERA20k unit mod workflow

This skill captures the pitfalls found while shipping real modded units. Follow
the order below: data and engine contract first, original art next, static and
headless validation, and finally a real retail-data capture.

## 1. Mod skeleton and loading

- A mod lives in `data/Mods/<Mod>/` and is read through `mod.ini`:
  `[Files] Rules=...`, `Art=...`, and `[Extensions]` if needed. Runtime copies
  live in the profile's ignored `Mods/<Mod>/`; the repository copy is the source
  of truth. Sync every tracked edit to the runtime copy before captures.
- Keep the include-root pattern: `rules.ini` contains only
  `[$Include] 1=rulesmd.ini 2=<additions>.ini`; `art.ini` likewise includes
  `artmd.ini` then the additions. Do not copy retail INIs into the mod.
- `strings.ini` (UTF-8, no BOM) is the default language; add
  `strings.zh-CN.ini` etc. for per-language overrides. A mod's `strings.ini`
  overlays labels one at a time ahead of the game table and language files, and
  `strings.<tag>.ini` wins over `strings.ini` only for that language, so ship
  only the labels the mod needs. Label conventions: `UIName=NAME:<ID>`, tooltip
  `STT:<ID>`.
- Packaging has an explicit runtime file list and generates `mod-files.txt`.
  Add new runtime files to the packaging tool/manifest or they will be omitted
  from the ZIP and desync multiplayer. Docs, scripts and test files stay out.
- Do not bundle into release/installer/Android artifacts unless the user asked.
  Do not commit ignored working docs (`.agents/`), `Maps/`, `Mods/`, logs or
  machine-local INIs.

## 2. Rules contract pitfalls (read the engine before trusting a stock key)

- **TurretCount vs Primary/Secondary:** `TurretCount>0` switches to indexed
  gunner turrets (`Weapon1=`, `Weapon2=`, ...) and makes weapon selection
  target-independent. `Primary=`/`Secondary=` are ignored. For a normal
  two-slot target-dependent unit use `Turret=yes` and leave `TurretCount`
  unset/0. `Turret=yes`, `Turret=no`, `TurretSpins` do not replace the two-slot
  ladder.
- **Ship movement:** stock ships use `SpeedType=Float`, `Naval=yes`,
  `MovementZone=Water`, and the Ship locomotor CLSID
  `{2BEA74E1-7CCA-11D3-BE14-00104B62A16C}`. `SpeedType=Water` parses Invalid;
  a guessed locomotor CLSID falls back to Teleport. Verify the CLSID and enum
  in `src/rules/locomotor_type.rs`.
- **Role prerequisites:** new units must register in `[VehicleTypes]` (or the
  right type list); new warheads must register in `[Warheads]`. Weapons and
  projectiles are looked up by section name. War factories are `GAWEAP`,
  `NAWEAP`, `YAWEAP`; `YAYARD` is the Yuri naval yard. For all-house
  prerequisites with Ares, set `[Extensions] Ares=yes`, keep a stock
  `Prerequisite=` fallback (list 0), and add `Prerequisite.Lists=` +
  `Prerequisite.ListN=`. Remember Ares off means only list 0 applies.
- **Weapon selection is an ordered ladder** (`src/sim/combat/combat_weapon.rs`):
  special arms first (airstrike, drain, area fire, overpower, webby, etc.),
  then zero-`Verses` fallbacks, then on-water naval selector, land targeting,
  and AA-vs-high-flying. `NavalTargeting=1` uses the secondary slot only for
  `Underwater=yes` units on water, not for ordinary surface ships; a high-flying
  target selects an AA secondary only when its projectile has `AA=yes`.
  Surface/land targets normally use slot 0 unless the primary warhead has zero
  `Verses` against that armour. To route ships/land to a secondary, use VERA's
  opt-in `SecondaryTargets=` key (placed after zero-Verses, before the stock
  naval/land/AA arms) or a stock-valid server-side rule; never assume
  `NavalTargeting` does it.
- **Fire legality is separate from threat bits:** projectile `AA=`/`AG=` gate
  fire in `GetFireError` (T38/T39/T40/T41), including low-flying targets and
  land/water cells. Check both the selector and fire legality before claiming a
  weapon can engage a target class. A projectile can be selected and still be
  refused if `AG=no` against ground targets, etc.
- **Submerged submarines:** acquisition/retention needs sensor coverage.
  Stock `DEST` has `SensorsSight=8`; an anti-sub unit with only `Sight=` may
  acquire nothing while a submarine is cloaked/submerged. Set `SensorsSight=`
  deliberately and test it in a real capture.
- **Projectile flight keys:** stock `Vertical=yes` is the non-homing straight-up
  arm ending at `DetonationAltitude=`; with `ROT>0` the homing arm runs first
  and ignores `Vertical=`. For a real cold launch use the opt-in `ColdLaunch=yes`
  with `ROT>0` and tune `ColdLaunchSpeed=`/`ColdLaunchFrames=`; ejection is
  vertical and unguided, then the homing arm provides ignition/turning. Do not
  model cold launch with `Vertical=yes` plus `ROT>0`.
- Do not use `NoAmmoWeapon`, gattling-stage tricks or target-independent slot
  hacks to emulate target-dependent selection. Prefer a small opt-in VERA key
  defaulting off, parsed case-insensitively with graceful fallback for invalid
  values, and covered by parser + selector + fire-legality tests.
- When extending the engine: keep stock behavior byte-for-byte when the key is
  absent, store runtime state in existing serializable structs with
  `#[serde(default)]` for old saves, keep determinism (no RNG, no hash-map order,
  exact integer/float policy), and verify config/save hash coverage. Update all
  struct literals in tests instead of weakening types.

## 3. Art and scale pitfalls

- **`ModelSize=` is in leptons, not pixels.** The renderer scales GLB units by
  `ModelSize / body_length` and converts to voxels with
  `MODEL_UNITS_PER_LEPTON ≈ 0.16573`. A 180 m ship at `ModelSize=340` rendered
  only ~56 voxels, far smaller than stock ships. Choose size from stock VXL
  body lengths (`asset info NAME.VXL`) converted to leptons, then verify in a
  real capture.
- When changing `ModelSize`, rescale `TurretOffset=` and every `*FireFLH=` by
  the same factor (`ModelSize / old ModelSize`) so the physical turret, muzzle
  and launch points stay on the unchanged model geometry. Update the validator
  and tests in the same change.
- **`*FireFLH=` and `TurretOffset=` are read from the ART section**, not the rules
  section: `native_processing::pass_techno` calls `WeaponOffsets::read_pass` on
  the fixed ART section after `Image=` selects it. Put them in the art INI. A
  rules copy alone reads as `(0,0,0)` in production; if a design keeps a rules
  copy for documentation, mirror it in ART and enforce both in the validator.
- `*.png` is globally ignored in `.gitignore` (except a few allow-listed
  paths), so generated masks/cameos need `git add -f`; check `git status` that
  every runtime PNG actually entered the commit.
- Model contract (`docs/en/picture-model-art.md`): art `Voxel=yes` + `Model=`
  with `ModelSize` 1..1536. Node names `body` (required), `turret`/`turretN`,
  `barrel`/`barrelN`, `shadow`; unit GLB `+Y` up, body length along `+Z`, origin
  at ground/keel centre. Model `turret`/`barrel` at the world X/Y origin; the
  engine adds `TurretOffset` and yaw/pitch. On a `Turret=yes` unit all FLHs are
  relative to the turret pivot and rotate with it, so keep secondary FLHs near
  the pivot if the hull mounts are fixed. No skins, morphs or forbidden glTF
  extensions; missing required nodes reject the whole model (no VXL fallback).
- Sidecars: `NAME.mask.png` (same UV space as base texture; red = house colour,
  green = unlit, alpha 255) and `CameoPicture=` PNG (60x48 or whole multiple;
  use 120x96 for 2x). Verify PNG headers and opaque cameo canvas.
- Generate original art procedurally (e.g. local Blender headless script checked
  into the repo), never copy retail or external images. Fix seeds, canonicalize
  GLB/PNG bytes, and prove determinism by rebuilding into a second folder and
  comparing SHA-256. Keep generated art byte-identical across edits that only
  change data.
- Visually inspect the generated model/cameo with the Read tool and at least one
  real in-game capture before accepting scale and silhouette.

## 4. Strings, tooling and validation discipline

- Changing behavior means updating the whole chain together: mod INI +
  strings (English and localized) + `tools/<mod>/validate.py` expected values
  + smoke test assertions + README/docs. `package.py` includes only the runtime
  files; rebuild the scratch ZIP and run `package.py --check` after data edits.
- **Encodings:** use UTF-8 no BOM for `strings*.ini`, validator and source.
  PowerShell consoles often mangle CJK output; check exact bytes or decode with
  Python rather than trusting terminal rendering. Edit with the dedicated file
  tools when the file already exists, preserving its existing encoding.
- **Python/Cargo environment:** the bare `python` may be an old Anaconda; use
  `D:\python313\python.exe` for `tools/cargo_run` and stdlib tools. Run Cargo
  through `python -m tools.cargo_run -- ...` so worktrees share the compile
  lock. Use default `test`/`dev` profiles for `test`/`check`/`clippy`; never
  pass `--profile fast`/`--release` to them. `--profile fast` is only for a
  runnable binary needed for captures. Batch edits, then one focused test run.
  `cargo test --lib` builds/runs every workspace test crate; when a limit is
  tight use `-j 2` and package filters (`-p vera20k-rules`, `-p
  vera20k-sim-world`) for the crate that owns the test.
- **Smoke tests** for a mod live in a test-only module (e.g.
  `src/sim/combat/combat_tests/<name>_mod_tests.rs`) and are compiled into the
  root crate and nested workspace crates. Locate the mod folder by walking
  ancestors of `CARGO_MANIFEST_DIR` for `data/Mods/<Mod>/mod.ini`; do not
  assume the repo root is the manifest dir. `include_str!` paths are relative
  to the test source file.
- In live fixtures keep every interned owner/type name in the same
  `StringInterner` as the entities; mismatched interners silently break lookups.
  Remember `emit_detonations` has no map occupancy (airborne area scans may need
  the damage-commit path), and Ares-on vs Ares-off `Verses` read different
  tables. Test selection for each target class, zero-Verses fallback, damage,
  buildability, projectile flags, art parse and deterministic new mechanics.
- Static validator should check manifest files/sizes, PNG/GLB structure and
  scale, INI cross-references/forbidden keys, expected values and exact strings.
  Run it plus focused tests plus package check before each commit.

## 5. In-game acceptance with retail data

- The sealed capture wrapper (`tools/map_observation.py`) does not forward
  `--mod` and rejects relative profile paths. Invoke the built exe directly:
  `vera20k.exe --mod <Mod> --tactical-capture map-observe-v1 --profile <abs
  profile.json> --contract <abs contract.v2.json> --output <abs dir>`.
  If engine Rust changed, rebuild the runnable binary first; preserve the fast
  build artifact and reuse it for data-only iterations. Copy the tracked mod
  files into the ignored runtime `Mods/<Mod>/` first.
- Start from `tools/map_observation/examples/ai_dred_bombard.map` (water lake
  x=30..55, y=44..52; land x>=56) or an equivalent authored map under ignored
  `Maps/`, with a scratch profile under ignored `.agents/<mod>/scratch/`.
  Set `input_delay_ticks=15`, `observe_projectiles=true`, and issue
  `Select`/`Attack` commands by owner/type/cell. Put a real target for each
  role: surface ship, land vehicle/building on land, aircraft, submerged sub.
- Sealed captures follow the system locale (e.g. zh-CN) and ignore
  `VERA.INI [VERA] Language=`. Check the log for `Mod in use`, loaded roots,
  strings and cameo; inspect the final frame PNG (helper converts 800x600 BGRA
  to PNG) and the capture JSON.
- Instrumentation quirk: `observe_action_line_inputs.current_weapon` can report
  the primary slot label even while secondary projectiles are firing. Trust
  projectile `weapon`/`type_id`, source ids, actor targets/health changes and
  projectile `physical_leptons` trajectories. For cold launch verify the first
  N frames change z only (x/y constant), then x/y and velocity turn toward the
  target, and the target takes damage. For submerged work confirm
  `cloak.state_i32=2` and target retention.
- Real fullscreen is Alt+Enter (the maximized decorated window is not
  fullscreen). Capture rendering follows the game window size, not `.bgra`
  assumptions.

## 6. Balance method and final checklist

- Write explicit role, counters and numbers against stock units (cost, HP,
  armor, speed, range, ROF, burst, damage, warhead `Verses`, tech/prereq).
  A modded unit should have a clear payoff and counterplay, not dominate a
  stock class at the same cost; verify with scripted fights/captures, and state
  that long human playtesting was not performed unless it was.
- Before finishing: tracked worktree only has intended changes; mod data,
  strings (all locales), validator expectations, package manifest/check, smoke
  tests and docs agree; art remains deterministic; ignored runtime copy is
  synced for evidence; no push/PR/merge without authority; no ignored files
  committed. Record exact commands/results and residual gaps honestly.

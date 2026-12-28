---
name: mod-debug
description: "Debug and tune a VERA20k combat-unit mod by inspecting INI data, capturing stitched weapon-animation sheets, measuring 1v1 fights, and editing values in place."
---

# Debug a combat-unit mod

Use `python -m tools.mod_debug` from the checkout root. It uses only the Python
standard library and runs the real `vera20k` tactical capture in an isolated
scratch profile, so the player's installed mod and `VERA.INI` are not changed.

1. **Inspect the mod and choose the unit.**

   ```powershell
   python -m tools.mod_debug inspect <mod-folder> --unit <UNIT>
   ```

   Read the resolved rules/art values, weapons, projectiles, warheads, strings,
   art assets and warnings. Note the exact section names: unit keys belong to
   `<UNIT>`, weapon keys to the weapon section (for example `MyGun`), projectile
   keys to the projectile section, art/FLH keys to the `<UNIT>` art section.

2. **Find the game and executable if auto-detection fails.** Pass
   `--game-dir <retail-folder>` (must contain `ra2md.mix`) and/or `--exe
   <vera20k>`; `VERA20K_GAME_DIR` / `RA2_DIR` and `VERA20K_EXE` are also read.
   The default game folder comes from `GameDir=` in `VERA.INI`; the default
   executable is the newest preserved optimized build under `target/`. Once
   resolved, both paths are remembered in `target/mod-debug/environment.json`
   and reused by later commands.

3. **Measure and view the current behavior.**

   ```powershell
   python -m tools.mod_debug fight <mod-folder> --attacker <UNIT> --target HTNK --ticks 300
   python -m tools.mod_debug sheet <mod-folder> --attacker <UNIT> --target HTNK --output target/mod-debug/<name>/sheet
   ```

   `fight` reports health changes, hits, damage, observed DPS, TTK, first fire
   tick, projectiles and attacker/target weapons. `sheet` probes first
   fire/impact, captures several ticks, auto-crops to include the whole action
   while ignoring UI strips, and writes one labelled contact sheet `sheet.png`
   plus per-frame PNGs and `sheet.json` under `--output`. Open `sheet.png` to
   judge the visual/weapon effect; use `--crop X,Y,W,H`, `--scale`,
   `--columns`, `--frames`, `--shots N` (anchor on several projectile spawns),
   `--probe-ticks` or explicit `--ticks a,b,c` to adjust the view.
   `stitch OUT.png IN...` combines already captured folders or PNGs.

4. **Tune values in the mod source.** Use `--dry-run` first and keep edits
   focused:

   ```powershell
   python -m tools.mod_debug set <mod-folder> --section MyGun --set Damage=250 --dry-run
   python -m tools.mod_debug set <mod-folder> --section MyGun --set Damage=250
   ```

   `set --unit <UNIT>` edits the unit section; use `--section <WEAPON>` for
   weapon values. Weapon-only keys (`Damage`, `ROF`, `Burst`, `Projectile`,
   `Warhead`, ...) are rejected on a unit section unless `--allow-mismatch` is
   passed. Use `--domain art` and `--file` when needed. The tool preserves
   encoding, BOM, line endings and untouched lines, and updates the last
   occurrence for duplicate sections.

5. **Re-run** `fight` and `sheet`, compare the reports/sheets, and repeat. Report
   the exact commands, changed files/values, fight metrics, and the paths of
   the generated `sheet.png` / `sheet.json`.

If capture fails, read the tool's error: missing game folder, missing build,
unknown unit type, or bad placement cells (`--attacker-cell`, `--target-cell`).
Use `--json` for machine-readable output and `-X utf8` on Windows for Unicode.

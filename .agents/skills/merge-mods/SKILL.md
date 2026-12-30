---
name: merge-mods
description: >
  Merge two or more standalone VERA20k mods into one combined mod, install it
  into the player's actual profile (including %LOCALAPPDATA%\VERA20k), and make
  the launched vera20k.exe load it. Use when a user asks to combine mods, or
  says they launched vera20k.exe and cannot see a mod / newly added units.
---

# Merge and install VERA20k mods

Use this when the user wants several mods active together, or reports that a
mod is missing after launching a copied `vera20k.exe`. One VERA20k launch
loads only one mod folder from `<profile>/Mods/<Folder>`, chosen by
`--mod <Folder>` or `VERA.INI [Paths] Mod=`.

## 1. Diagnose what the user actually launched

1. Check the running process and the exe path; do not kill the user's game.

   ```powershell
   Get-Process vera20k -ErrorAction SilentlyContinue |
     Select-Object Id,StartTime,Path,MainWindowTitle
   ```

   After changing files, tell the user to close and restart the game: a running
   instance already loaded its profile and mod.

2. Check the exe build before trusting it. Preserved builds have a manifest:

   ```powershell
   Get-Content .git\owned-builds\artifacts\<label>\manifest.json
   ```

   Compare `source.head` with the worktree `git rev-parse HEAD`. An older exe
   can lack engine keys used by the mod (for example `SecondaryTargets=` and
   `ColdLaunch=`). Use the preserved artifact matching the mod branch, or build
   a fresh `--profile fast` runnable via `tools.cargo_run`.

3. Find the **actual profile directory**. Resolution order:
   `--settings-dir`, `VERA20K_SETTINGS_DIR`, `VERA.INI` in the working
   directory, `VERA.INI` beside the exe, else the per-user default. On Windows
   the default is `%LOCALAPPDATA%\VERA20k`.

   - A copied exe such as `F:\...\ra2\vera20k.exe` usually has no `VERA.INI`
     beside it, so its profile is `C:\Users\<user>\AppData\Local\VERA20k`.
   - Logs may be written under the retail game folder's `logs\`; that does
     **not** mean the profile or `Mods` folder is there.
   - The profile's `Mods\` folder is `<profile>\Mods\`; an installed mod is a
     subfolder with `mod.ini`, not a bare file.
   - Read the profile `VERA.INI`: `[Paths] Mod=<Folder>` selects the default
     mod; `--mod <Folder>` overrides it for one launch. The UI (Options -> Mods)
     writes `[Paths] Mod=` for the next start.

4. Check the mod sources in `data/Mods/<Mod>/` and the ignored runtime copy
   `Mods/<Mod>/` in the worktree. Repository `data/Mods` is the source of
   truth; runtime/profile copies are installs.

## 2. Merge structure

Use the helper script when the mods follow the normal VERA20k layout:

```powershell
$py = 'D:\python313\python.exe'   # bare python may be old 3.7 Anaconda
& $py .agents\skills\merge-mods\scripts\merge_mods.py `
  --source data\Mods\Type055 --source data\Mods\ASMVEH `
  --output data\Mods\Type055ASM `
  --name "Type 055 + Coastal Anti-Ship Missile Vehicle" `
  --about "Combined mod for every house." `
  --zip .agents\type055\scratch\Type055ASM.zip `
  --install-profile "$env:LOCALAPPDATA\VERA20k" `
  --activate-profile "$env:LOCALAPPDATA\VERA20k" `
  --replace
```

The script does the following; do it by hand if a mod has an unusual layout:

- `mod.ini`: `[Mod]` metadata from `--name`/`--about`; `[Files] Rules=rules.ini`
  and `Art=art.ini`; union of `[Extensions]` keys from the source mods
  (`Ares=yes` for prerequisite lists).
- `rules.ini` and `art.ini` are include roots only:
  `[$Include] 1=rulesmd.ini`, then each source's addition files in source
  order. Do the same with `1=artmd.ini`. Copy each source's addon INIs, GLB and
  PNG files unchanged into the merged folder.
- Keep addon files separate. Both the engine and the include overlay merge keys
  from separate addon files; if two files define the same section with
  different values, the later file wins. Check for real conflicts (same type /
  asset / string key) before shipping.
- Merge strings per locale file: `strings.ini` and every `strings.<tag>.ini`
  are UTF-8 **without BOM**, one `[Strings]` section, keys from all sources
  (`NAME:<TYPE>` and `STT:<TYPE>` for each unit). Do not let one source's
  `strings.ini` overwrite the other's.
- Generate `mod-files.txt` (`VERA20K mod files 1`, lines
  `<sha256> <length> <name>`) excluding `mod.ini`, `mod-files.txt`,
  `strings.ini` and `strings.<tag>.ini`. The deterministic ZIP includes it;
  rerunning the script on the same sources reproduces the same contents.
- Sync the merged folder to the worktree `Mods/<OutName>/` and, for the user's
  actual launch, `<profile>\Mods\<OutName>\`. Put the ZIP somewhere convenient
  (for example `.agents/<task>/scratch/<OutName>.zip`).

## 3. Verify before saying it works

1. Probe with the user's actual exe from the retail directory, **without**
   `--mod`, after activating `[Paths] Mod=`:

   ```powershell
   Set-Location 'F:\...\ra2'
   $out = & .\vera20k.exe --probe 2>&1 | Out-String
   $out.Length
   ([regex]::Matches($out, 'Type055ASM')).Count
   ```

   A working merged mod shows its folder/title in the probe JSON
   (`"source":"mod"` for the rules/art roots) and produces no config/parse
   error. `--probe --art-check` returns an empty list unless a scenario/art
   context is supplied, so do not treat that empty list as a failure.
2. Check the profile `VERA.INI` has `[Paths] Mod=<OutName>` and that
   `<profile>\Mods\<OutName>\` contains `mod.ini`, `mod-files.txt` and all
   referenced INIs/GLBs/PNGs.
3. Check logs for `Mod in use` and the loaded roots (`rules.ini`, `art.ini`
   include chain) if a capture/probe log exists.
4. Check `git status`: only add intended source files; never commit ignored
   `Mods/`, `.agents/` scratch, logs, or machine-local INIs.

## 4. Pitfalls learned from the Type 055 + ASMVEH merge

- Do not trust `python` on PATH: on this machine it is Anaconda Python 3.7.
  Use `D:\python313\python.exe` (3.11). Some tools such as `tools/skill_sync.py`
  need Python 3.12+ (`Path.is_junction`); if unavailable, mirror the skill files
  into `.claude\skills\` manually.
- PowerShell consoles mangle Chinese text; use dedicated file readers/writers
  or Python UTF-8 to preserve `strings.zh-CN.ini`.
- The `F:\...\ra2\vera20k.exe` copy is fine if its SHA-256 matches the current
  preserved fast build, but its profile still lives in
  `%LOCALAPPDATA%\VERA20k`. Copying the mod into the retail game folder does not
  install it there.
- Adding `[Paths] Mod=<OutName>` to `%LOCALAPPDATA%\VERA20k\VERA.INI` makes the
  next launch load the merged mod automatically; keep the separate original
  mod folders in `Mods\` so Options -> Mods can still switch between them.
- Example shipped merge: `data/Mods/Type055ASM/` (Type055 + ASMVEH) with
  `tools/type055asm/package.py`. Build requirements: Type 055 at a Shipyard
  after a Battle Lab; ASMVEH at a War Factory after a Battle Lab.

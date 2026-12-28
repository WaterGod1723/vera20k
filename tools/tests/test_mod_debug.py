"""Dependency-free tests for the combat-unit mod debugging tool."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.mod_debug import __main__ as cli
from tools.mod_debug import capture, ini, inspect, png


def write_mod(root: Path, *, rules: str, art: str | None = None,
              extra: dict[str, str] | None = None, strings: str | None = None) -> None:
    (root / "mod.ini").write_text(
        "[Mod]\nName=Test Pack\nVersion=1.2\nAbout=Test units\n\n"
        "[Files]\nRules=rules.ini\nArt=art.ini\n",
        encoding="utf-8")
    (root / "rules.ini").write_text(rules, encoding="utf-8")
    (root / "art.ini").write_text(art if art is not None else "[ART]\n", encoding="utf-8")
    for name, text in (extra or {}).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if strings is not None:
        (root / "strings.ini").write_text(strings, encoding="utf-8")


SAMPLE_RULES = """\
; root include chain
[$Include]
1=addon.ini
2=rulesmd.ini

[VehicleTypes]
0=TESTTANK
1=BOAT

[TESTTANK]
UIName=Name:TESTTANK
Name=Test Tank
Image=TESTTANK
Primary=TestGun
Strength=500
Armor=heavy
SpeedType=Track
TurretCount=0
Sight=8

[BOAT]
UIName=Name:BOAT
Primary=BoatGun
Strength=800
Naval=yes
SpeedType=Float
MovementZone=Water

[TestGun]
Damage=100
ROF=30
Range=8
Projectile=TestShell
Warhead=TestHE
"""

SAMPLE_ADDON = """\
[VehicleTypes]
2=BROKEN

[TESTTANK]
SpeedType=Track
Owner=Americans

[BROKEN]
Primary=MissingWeapon
Strength=100
SpeedType=Water
MovementZone=Subterannean
PrimaryFireFLH=10,0,20

[TestShell]
Image=120MM
AA=no
AG=yes
Vertical=yes
ROT=5

[BoatGun]
Damage=50
Projectile=BoatShell
Warhead=TestHE

[TestHE]
Verses=100%,100%,100%,100%,100%,100%
CellSpread=.5
"""

SAMPLE_ART = """\
[TESTTANK]
Voxel=yes
Model=TESTTANK.glb
CameoPicture=TESTTANKICON.png
PrimaryFireFLH=20,0,30
"""


class IniTests(unittest.TestCase):
    def test_parse_ini_sections_comments_and_include_values(self):
        parsed = ini.parse_ini(
            "; comment\n[$Include]\n1=one.ini\n\n[TestGun]\nDamage=100 ; inline\n"
            "Range=8;tight\n=ignored\nNoEquals\n")
        self.assertEqual(parsed["$INCLUDE"], {"1": "one.ini"})
        self.assertEqual(parsed["TESTGUN"]["DAMAGE"], "100")
        self.assertEqual(parsed["TESTGUN"]["RANGE"], "8")
        self.assertNotIn("NOEQUALS", parsed["TESTGUN"])

    def test_decode_encode_preserves_bom_and_cp1252(self):
        original = b"\xef\xbb\xbf[TEST]\r\nName=%s\r\n" % "Tank".encode("utf-8")
        text, encoding, bom = ini.decode_ini(original)
        self.assertTrue(bom)
        self.assertEqual(encoding, "utf-8")
        self.assertEqual(ini.encode_ini(text, encoding, bom), original)

        raw = b"[NAME]\nValue=\x80\n"
        text, encoding, bom = ini.decode_ini(raw)
        self.assertEqual(encoding, "cp1252")
        self.assertFalse(bom)
        self.assertEqual(ini.encode_ini(text, encoding, bom), raw)

    def test_update_replaces_existing_key_and_keeps_crlf(self):
        text = "[TESTTANK]\r\n; keep me\r\nStrength=500\r\nArmor=heavy\r\n\r\n[NEXT]\r\nX=1\r\n"
        updated, old = ini.update_ini_text(text, "testtank", "strength", "900")
        self.assertEqual(old, "500")
        self.assertIn("; keep me\r\nStrength=900\r\nArmor=heavy\r\n\r\n[NEXT]", updated)
        self.assertNotIn("\r\r", updated)
        self.assertTrue(updated.endswith("\r\n"))

    def test_update_inserts_into_section_before_trailing_blank_and_appends_section(self):
        text = "[A]\nX=1\n\n[B]\nY=2\n"
        updated, old = ini.update_ini_text(text, "A", "Z", "3")
        self.assertIsNone(old)
        self.assertEqual(updated, "[A]\nX=1\nZ=3\n\n[B]\nY=2\n")

        appended, old = ini.update_ini_text(updated, "C", "K", "V")
        self.assertIsNone(old)
        self.assertEqual(appended, updated + "[C]\nK=V\n")

        no_newline, _ = ini.update_ini_text("[A]\nX=1", "A", "Y", "2")
        self.assertEqual(no_newline, "[A]\nX=1\nY=2\n")

    def test_update_handles_missing_final_newline_and_duplicate_sections(self):
        text = "[A]\nX=1\n[A]\nY=2\n"
        updated, old = ini.update_ini_text(text, "A", "Y", "9")
        self.assertEqual(old, "2")
        self.assertEqual(updated, "[A]\nX=1\n[A]\nY=9\n")

    def test_find_child_case_insensitive_and_no_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Sub").mkdir()
            (root / "Sub" / "Data.INI").write_text("[X]\nA=1\n", encoding="utf-8")
            self.assertEqual(ini.find_child_ci(root, "sub/data.ini"), root / "Sub" / "Data.INI")
            self.assertIsNone(ini.find_child_ci(root, "../outside.ini"))
            self.assertIsNone(ini.find_child_ci(root, "/absolute.ini"))


class ModLoadingAndInspectTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        write_mod(
            self.root,
            rules=SAMPLE_RULES,
            art=SAMPLE_ART,
            extra={
                "addon.ini": SAMPLE_ADDON,
                "strings.ini": "[Strings]\nName:TESTTANK=Test Tank Label\n"
                               "STT:TESTTANK=Test tooltip\nName:BOAT=Gunboat\n",
                "testtank.vxl": "",
                "testtank.hva": "",
                "TESTTANKICON.png": "",
                "TestTank.glb": "",
            },
        )

    def tearDown(self):
        self._temp.cleanup()

    def test_load_folder_follows_numbered_includes_and_merges_in_order(self):
        layout = ini.load_mod_folder(self.root)
        self.assertEqual(layout.name, "Test Pack")
        self.assertEqual(layout.version, "1.2")
        self.assertEqual([item.path.name for item in layout.domain_files("rules")],
                         ["rules.ini", "addon.ini"])
        effective = layout.effective("TESTTANK", "rules")
        self.assertEqual(effective["SPEEDTYPE"][0], "Track")
        self.assertEqual(effective["OWNER"][0], "Americans")
        self.assertEqual(effective["OWNER"][1].name, "addon.ini")
        # Addon values override basic values in the merged section view.
        self.assertEqual(layout.sections("rules")["TESTTANK"]["SPEEDTYPE"], "Track")
        declared = {(item.type_id, item.kind) for item in layout.declared_types()}
        self.assertEqual(declared, {("TESTTANK", "unit"), ("BOAT", "unit"),
                                    ("BROKEN", "unit")})
        # Root rulesmd.ini is intentionally absent and not a warning.
        self.assertFalse(any("rulesmd.ini" in warning for warning in layout.warnings))

    def test_missing_addon_file_is_reported(self):
        (self.root / "addon.ini").unlink()
        layout = ini.load_mod_folder(self.root)
        self.assertTrue(any("addon.ini" in warning for warning in layout.warnings))
        self.assertEqual([item.path.name for item in layout.domain_files("rules")],
                         ["rules.ini"])

    def test_resolve_unit_reports_weapons_regions_strings_and_pitfalls(self):
        layout = ini.load_mod_folder(self.root)
        tank = inspect.resolve_unit(layout, "TESTTANK")
        self.assertEqual(tank.kind, "unit")
        self.assertEqual(tank.name, "Test Tank Label")
        self.assertEqual(tank.tooltip, "Test tooltip")
        self.assertEqual(tank.rules_value("OWNER"), "Americans")
        self.assertEqual(tank.art_value("PrimaryFireFLH"), "20,0,30")
        gun = tank.weapons["TESTGUN"]
        self.assertEqual(gun["slot"], "PRIMARY")
        self.assertEqual(gun["values"]["DAMAGE"], "100")
        self.assertEqual(gun["projectile"], "TestShell")
        self.assertIn("TESTSHELL", tank.projectiles)
        self.assertIn("TESTHE", tank.warheads)
        self.assertTrue(any("Vertical=yes" in warning for warning in tank.warnings))

        broken = inspect.resolve_unit(layout, "BROKEN")
        text = "\n".join(broken.warnings)
        self.assertIn("MissingWeapon", text)
        self.assertIn("SpeedType=Water", text)
        self.assertIn("Subterannean", text)
        self.assertIn("PRIMARYFIREFLH", text)

        boat = inspect.resolve_unit(layout, "BOAT")
        self.assertTrue(boat.is_naval())
        self.assertIn("BOATGUN", boat.weapons)
        self.assertEqual(boat.weapons["BOATGUN"]["source"], "mod")
        self.assertTrue(any("BoatShell" in warning for warning in boat.warnings))

    def test_resolve_unit_warns_for_turret_count_with_primary_secondary(self):
        layout = ini.load_mod_folder(self.root)
        (self.root / "rules.ini").write_text(
            SAMPLE_RULES + "\n[MISSILE]\nPrimary=X\nSecondary=Y\nTurretCount=2\n"
                           "Strength=100\n",
            encoding="utf-8")
        (self.root / "addon.ini").write_text("", encoding="utf-8")
        layout = ini.load_mod_folder(self.root)
        info = inspect.resolve_unit(layout, "MISSILE")
        self.assertTrue(any("TurretCount>0" in warning for warning in info.warnings))

    def test_inspect_mod_and_cli_output(self):
        report = inspect.inspect_mod(ini.load_mod_folder(self.root), "TESTTANK")
        self.assertEqual(report["unit"]["type_id"], "TESTTANK")
        self.assertEqual(len(report["declared_types"]), 3)
        output = inspect.format_inspect(report)
        self.assertIn("Mod: Test Pack 1.2", output)
        self.assertIn("Weapon TestGun", output)
        self.assertIn("Projectile TestShell", output)
        self.assertIn("Warhead TestHE", output)
        self.assertIn("WARNING:", output)

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.main(["inspect", str(self.root), "--unit", "TESTTANK", "--json"])
        self.assertEqual(code, 0)
        parsed = json.loads(buffer.getvalue())
        self.assertEqual(parsed["unit"]["type_id"], "TESTTANK")

    def test_auto_unit_requires_unambiguous_declaration(self):
        layout = ini.load_mod_folder(self.root)
        with self.assertRaisesRegex(ini.ModError, "pass --unit"):
            inspect.auto_unit(layout)


class SetCommandTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        write_mod(self.root, rules=SAMPLE_RULES, art=SAMPLE_ART,
                  extra={"addon.ini": SAMPLE_ADDON})

    def tearDown(self):
        self._temp.cleanup()

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_set_edits_defining_file_and_preserves_other_lines(self):
        code, output, _ = self.run_cli(
            "set", str(self.root), "--unit", "TESTTANK",
            "--set", "Strength=777", "--set", "NewKey=abc", "--json")
        self.assertEqual(code, 0)
        result = json.loads(output)
        self.assertTrue(result["changed"])
        # addon.ini is included after rules.ini, so it is the file that can
        # override the unit section without touching its original definition.
        self.assertEqual(Path(result["file"]).name, "addon.ini")
        text = (self.root / "addon.ini").read_text(encoding="utf-8")
        self.assertIn("Strength=777", text)
        self.assertIn("NewKey=abc", text)
        self.assertIn("Owner=Americans", text)
        # The earlier definition in rules.ini remains byte-identical.
        self.assertIn("Strength=500", (self.root / "rules.ini").read_text(encoding="utf-8"))
        # A second run updates the value and reports the previous one.
        code, output, _ = self.run_cli(
            "set", str(self.root), "--unit", "TESTTANK", "--set", "Strength=888", "--json")
        self.assertEqual(code, 0)
        changes = json.loads(output)["changes"]
        self.assertEqual(changes[0]["old"], "777")
        self.assertEqual(changes[0]["value"], "888")

    def test_set_auto_domain_places_art_key_in_art_file(self):
        code, output, _ = self.run_cli(
            "set", str(self.root), "--unit", "TESTTANK",
            "--set", "PrimaryFireFLH=1,2,3", "--json")
        self.assertEqual(code, 0)
        result = json.loads(output)
        self.assertEqual(Path(result["file"]).name, "art.ini")
        self.assertIn("PrimaryFireFLH=1,2,3", (self.root / "art.ini").read_text(encoding="utf-8"))

    def test_set_dry_run_and_explicit_file_for_missing_section(self):
        original = (self.root / "rules.ini").read_text(encoding="utf-8")
        code, output, _ = self.run_cli(
            "set", str(self.root), "--section", "TestGun",
            "--set", "Damage=999", "--dry-run", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(output)["dry_run"])
        self.assertEqual((self.root / "rules.ini").read_text(encoding="utf-8"), original)

        code, output, _ = self.run_cli(
            "set", str(self.root), "--section", "TestGun", "--file", "addon.ini",
            "--set", "Damage=999", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(Path(json.loads(output)["file"]).name, "addon.ini")
        self.assertIn("Damage=999", (self.root / "addon.ini").read_text(encoding="utf-8"))

        code, _, err = self.run_cli(
            "set", str(self.root), "--section", "NOPE", "--set", "Damage=1")
        self.assertEqual(code, 2)
        self.assertIn("--file", err)
        code, _, err = self.run_cli(
            "set", str(self.root), "--section", "TESTGUN")
        self.assertEqual(code, 2)
        self.assertIn("--set", err)

    def test_set_rejects_file_outside_mod(self):
        code, _, err = self.run_cli(
            "set", str(self.root), "--section", "TESTTANK",
            "--file", "../outside.ini", "--set", "A=1")
        self.assertEqual(code, 2)
        self.assertIn("inside the mod folder", err)
        code, _, err = self.run_cli(
            "set", str(self.root), "--section", "TESTTANK",
            "--file", "missing/child.ini", "--set", "A=1", "--json")
        self.assertEqual(code, 0)

    def test_set_blocks_weapon_keys_in_unit_section_unless_allowed(self):
        before = (self.root / "rules.ini").read_text(encoding="utf-8")
        code, _, err = self.run_cli(
            "set", str(self.root), "--unit", "TESTTANK",
            "--set", "DAMAGE=999", "--set", "ROF=20")
        self.assertEqual(code, 2)
        self.assertIn("weapon key", err)
        self.assertIn("--section <WeaponSection>", err)
        self.assertEqual((self.root / "rules.ini").read_text(encoding="utf-8"), before)

        code, output, err = self.run_cli(
            "set", str(self.root), "--unit", "TESTTANK",
            "--set", "DAMAGE=999", "--allow-mismatch", "--json")
        self.assertEqual(code, 0)
        result = json.loads(output)
        self.assertTrue(result["warnings"])
        self.assertIn("DAMAGE", (self.root / "addon.ini").read_text(encoding="utf-8"))
        # The correct section still works normally.
        code, output, _ = self.run_cli(
            "set", str(self.root), "--section", "TestGun", "--set", "Damage=777", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["changes"][0]["old"], "100")


class PngTests(unittest.TestCase):
    def test_png_round_trip_and_bgra_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = bytes((255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30))
            path = root / "frame.png"
            png.write_png_rgb(path, 2, 2, pixels)
            width, height, rgb = png.read_png(path)
            self.assertEqual((width, height), (2, 2))
            self.assertEqual(bytes(rgb), pixels)

            bgra = bytes((0, 0, 255, 255, 0, 255, 0, 255,
                          255, 0, 0, 255, 30, 20, 10, 255))
            self.assertEqual(bytes(png.bgra_to_rgb(bgra, 2, 2)),
                             bytes((255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30)))

    def test_crop_scale_and_out_of_bounds_background(self):
        rgb = bytes((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12))
        width, height, out = png.crop_scale(rgb, 2, 2, 1, 1, 2, 2, scale=2,
                                            background=(99, 98, 97))
        self.assertEqual((width, height), (4, 4))
        # Top-left source pixel (1,1) -> RGB(10,11,12), expanded to 2x2.
        self.assertEqual(bytes(out[0:3]), bytes((10, 11, 12)))
        self.assertEqual(bytes(out[3:6]), bytes((10, 11, 12)))
        # Top-right source is outside the image -> background.
        self.assertEqual(bytes(out[6:9]), bytes((99, 98, 97)))

    def test_contact_sheet_layout_and_labels(self):
        red = bytes((255, 0, 0)) * (4 * 4)
        blue = bytes((0, 0, 255)) * (4 * 4)
        w, h, sheet, meta = png.contact_sheet(
            [("tick 1", 4, 4, red), ("tick 2", 4, 4, blue)],
            columns=2, padding=2, label_scale=1)
        self.assertEqual(len(meta), 2)
        self.assertGreater(w, 8)
        self.assertGreater(h, 4)
        self.assertEqual(len(sheet), w * h * 3)
        self.assertEqual((meta[0]["row"], meta[0]["column"]), (0, 0))
        self.assertEqual((meta[1]["row"], meta[1]["column"]), (0, 1))
        first = meta[0]
        offset = (first["y"] * w + first["x"]) * 3
        self.assertEqual(bytes(sheet[offset:offset + 3]), bytes((255, 0, 0)))
        second = meta[1]
        offset = (second["y"] * w + second["x"]) * 3
        self.assertEqual(bytes(sheet[offset:offset + 3]), bytes((0, 0, 255)))

    def test_capture_frame_and_stitch_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture_dir = root / "capture"
            capture_dir.mkdir()
            width, height = 3, 2
            bgra = bytearray()
            for _ in range(width * height):
                bgra.extend((30, 20, 10, 255))
            (capture_dir / "frame.bgra").write_bytes(bytes(bgra))
            manifest = {"frame": {"width": width, "height": height,
                                  "file_name": "frame.bgra", "row_stride": width * 4}}
            (capture_dir / "capture.json").write_text(json.dumps(manifest), encoding="utf-8")
            loaded, w, h, rgb = png.load_capture_frame(capture_dir)
            self.assertEqual(loaded, manifest)
            self.assertEqual((w, h), (3, 2))
            self.assertEqual(bytes(rgb[0:3]), bytes((10, 20, 30)))

            result = png.stitch_outputs(
                [("one", 3, 2, rgb, str(capture_dir)),
                 ("two", 3, 2, rgb, str(capture_dir))],
                root / "out.png", columns=2)
            self.assertTrue((root / "out.png").is_file())
            self.assertEqual(result["columns"], 2)
            self.assertEqual(len(result["cells"]), 2)
            self.assertEqual(result["cells"][0]["source"], str(capture_dir))
            read_w, read_h, _ = png.read_png(root / "out.png")
            self.assertEqual((read_w, read_h), (result["width"], result["height"]))


class CaptureAnalysisTests(unittest.TestCase):
    def test_analyze_capture_tracks_projectiles_damage_and_death(self):
        def frame(tick, target_health, target_present=True, seen=True):
            actor = {"stable_id": 2, "owner": capture.COMPUTER_OWNER, "type_id": "HTNK",
                     "health": target_health, "object_alive": True}
            target_actors = [actor] if target_present else []
            effects = {}
            if seen:
                effects["projectiles"] = [{
                    "stable_id": 50, "type_id": "Cannon", "weapon": "TestGun",
                    "source_id": 1, "physical_leptons": [100, 200, 0]}]
            return {
                "simulation_tick": tick,
                "actors": [
                    {"stable_id": 1, "owner": capture.HUMAN_OWNER, "type_id": "TESTTANK",
                     "health": 500, "object_alive": True,
                     "action_line_inputs": {"current_weapon": "TestGun"}},
                    *target_actors,
                ],
                "missing_actor_ids": [] if target_present else [2],
                "effects": effects,
            }

        capture_doc = {
            "exact_step_count": 90,
            "observations": {
                "frames": [
                    frame(0, 400, seen=False),
                    frame(10, 400, seen=True),
                    frame(20, 400, seen=True),
                    frame(30, 300, seen=True),
                    frame(60, 0, seen=False),
                    frame(70, 0, target_present=False, seen=False),
                ]
            },
        }
        analysis = capture.analyze_capture(capture_doc, "TESTTANK", "HTNK")
        self.assertEqual(analysis["first_fire_tick"], 10)
        self.assertEqual(analysis["first_projectile_tick"], 10)
        self.assertEqual(analysis["last_projectile_tick"], 30)
        self.assertEqual(analysis["first_target_damage_tick"], 30)
        self.assertEqual(analysis["kill_tick"], 60)
        # Two health drops: 400 -> 300 at tick 30 and 300 -> 0 at tick 60.
        self.assertEqual(analysis["hits"], 2)
        self.assertEqual(analysis["total_damage"], 400)
        self.assertEqual(analysis["average_damage_per_hit"], 200.0)
        self.assertEqual(analysis["projectile_count"], 1)
        self.assertIn("TestGun", analysis["weapons_seen"])
        self.assertEqual(analysis["attacker_weapons"], ["TestGun"])
        self.assertEqual(analysis["target_weapons"], [])
        self.assertEqual(analysis["projectiles"][0]["side"], "attacker")
        self.assertEqual(analysis["attacker"]["final_health"], 500)
        self.assertFalse(analysis["target"]["alive"])
        self.assertEqual(analysis["time_to_first_damage_seconds"], round(20 / 45.0, 3))
        self.assertEqual(analysis["time_to_kill_seconds"], round(50 / 45.0, 3))
        self.assertIn("Attacker TESTTANK", capture.format_analysis(analysis))

    def test_analyze_capture_warns_when_attacker_never_fires(self):
        capture_doc = {
            "exact_step_count": 5,
            "observations": {"frames": [{
                "simulation_tick": 1,
                "actors": [
                    {"stable_id": 1, "owner": capture.HUMAN_OWNER, "type_id": "TESTTANK",
                     "health": 500, "object_alive": True},
                    {"stable_id": 2, "owner": capture.COMPUTER_OWNER, "type_id": "HTNK",
                     "health": 400, "object_alive": True},
                ],
                "effects": {},
            }]},
        }
        analysis = capture.analyze_capture(capture_doc, "TESTTANK", "HTNK")
        self.assertIsNone(analysis["first_fire_tick"])
        self.assertTrue(any("no observed projectile" in warning
                            for warning in analysis["warnings"]))

    def test_schedule_sheet_ticks_brackets_first_fire_and_impact(self):
        ticks = capture.schedule_sheet_ticks(12, 85, 86, frames=6, max_tick=180)
        self.assertEqual(len(ticks), 6)
        self.assertEqual(ticks, sorted(set(ticks)))
        self.assertIn(12, ticks)
        self.assertIn(85, ticks)
        self.assertTrue(all(1 <= tick <= 180 for tick in ticks))

        short = capture.schedule_sheet_ticks(2, 3, 3, frames=4, max_tick=5)
        self.assertTrue(all(1 <= tick <= 5 for tick in short))

        idle = capture.schedule_sheet_ticks(None, None, None, frames=4, max_tick=100)
        self.assertEqual(len(idle), 4)
        self.assertEqual(idle, sorted(set(idle)))
        self.assertTrue(all(1 <= tick <= 100 for tick in idle))

        multi = capture.schedule_sheet_ticks(
            73, 90, 120, frames=6, max_tick=300, shot_ticks=[73, 118])
        self.assertEqual(len(multi), 6)
        self.assertEqual(multi, sorted(set(multi)))
        self.assertIn(73, multi)
        self.assertIn(90, multi)
        self.assertIn(118, multi)

        # A single shot list keeps the original first-shot bracket.
        single = capture.schedule_sheet_ticks(
            12, 85, 86, frames=6, max_tick=180, shot_ticks=[12])
        self.assertEqual(single, ticks)

    def test_auto_crop_expands_to_fit_changed_bbox_with_margin(self):
        width, height = 400, 400
        baseline = bytearray(width * height * 3)
        frames = [bytearray(baseline), bytearray(baseline)]
        # A tall, wide changed region that the old fixed 100x80 crop would clip.
        for y in range(60, 260):
            for x in range(40, 180):
                if x in (40, 179) or y in (60, 259):
                    offset = (y * width + x) * 3
                    frames[0][offset:offset + 3] = b"\x00\xff\x00"
        x0, y0, crop_w, crop_h = capture.auto_crop_bounds(
            frames, width, height, default_width=100, default_height=80, margin=10)
        self.assertTrue(40 - 10 >= x0 and x0 <= 40)
        self.assertGreaterEqual(x0 + crop_w, 179 + 10 + 1)
        self.assertLessEqual(y0, 60 - 10)
        self.assertGreaterEqual(y0 + crop_h, 259 + 10 + 1)
        self.assertLessEqual(x0 + crop_w, width - 160)
        self.assertLessEqual(y0 + crop_h, height - 48)

        # Changes only inside the sidebar/bottom command bar are ignored.
        ui_frames = [bytearray(baseline), bytearray(baseline)]
        for y in range(370, 395):
            for x in range(300, 390):
                offset = (y * width + x) * 3
                ui_frames[0][offset:offset + 3] = b"\xff\xff\xff"
        x0, y0, crop_w, crop_h = capture.auto_crop_bounds(ui_frames, width, height)
        self.assertEqual((crop_w, crop_h), (240, 220))
        self.assertLessEqual(y0 + crop_h, height - 48)
        self.assertLessEqual(x0 + crop_w, width - 160)

    def test_auto_crop_centres_on_changed_pixels(self):
        width, height = 400, 300
        baseline = bytearray(width * height * 3)
        frames = [bytearray(baseline), bytearray(baseline)]
        # Paint a changed blob around (200, 150) in the first frame, inside
        # the tactical area (the right 160 px are sidebar).
        for y in range(140, 160):
            for x in range(190, 210):
                offset = (y * width + x) * 3
                frames[0][offset:offset + 3] = b"\xff\x00\x00"
        x0, y0, crop_w, crop_h = capture.auto_crop_bounds(
            frames, width, height, default_width=100, default_height=80)
        self.assertLessEqual(crop_w, width - 160)
        self.assertGreaterEqual(x0, 0)
        self.assertLessEqual(x0 + crop_w, width - 160)
        self.assertGreaterEqual(y0, 0)
        self.assertLessEqual(y0 + crop_h, height)
        self.assertLessEqual(x0, 200)
        self.assertGreaterEqual(x0 + crop_w, 200)
        self.assertLessEqual(y0, 150)
        self.assertGreaterEqual(y0 + crop_h, 150)

    def test_build_scene_map_uses_indexed_entries_and_keeps_template(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.map"
            capture.build_scene_map(repo, path, "Scene", "TESTTANK", "unit",
                                    (57, 48), "HTNK", "unit", (60, 48))
            text = path.read_text(encoding="utf-8")
            self.assertIn("Name=Scene", text)
            self.assertIn("0=<human player>,TESTTANK,256,57,48,", text)
            self.assertIn("1=Computer,HTNK,256,60,48,", text)
            parsed = ini.parse_ini(text)
            self.assertEqual(parsed["UNITS"]["0"].split(",")[1], "TESTTANK")
            self.assertEqual(parsed["UNITS"]["1"].split(",")[1], "HTNK")
            self.assertNotIn("DRED", parsed.get("UNITS", {}).get("0", ""))
            self.assertIn("ISOMAPPACK5", parsed)

    def test_attack_profile_respects_short_ticks_and_observation_fields(self):
        repo = Path(__file__).resolve().parents[2]
        profile = capture.build_attack_profile(
            repo, repo / "scene.map", "TESTTANK", "HTNK", (57, 48), (60, 48), 9)
        self.assertEqual(profile["ticks"], 9)
        self.assertNotIn("observe_anim_types", profile)
        self.assertEqual([command["issue_after_step"] for command in profile["commands"]], [0])
        self.assertTrue(profile["observe_projectiles"])
        self.assertEqual(profile["observe_types"], ["TESTTANK", "HTNK"])
        self.assertEqual(profile["camera_cell"], [58, 48])

        full = capture.build_attack_profile(
            repo, repo / "scene.map", "TESTTANK", "HTNK", (57, 48), (60, 48), 180)
        self.assertEqual([command["issue_after_step"] for command in full["commands"]], [0, 10])

    def test_prepare_runtime_writes_config_and_copies_mod(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mod = root / "my_mod"
            mod.mkdir()
            write_mod(mod, rules=SAMPLE_RULES, extra={"addon.ini": SAMPLE_ADDON})
            work, name, maps = capture.prepare_runtime(root / "work", mod, None, root / "game")
            self.assertEqual(name, "my_mod")
            self.assertTrue(maps.is_dir())
            config = (work / "VERA.INI").read_text(encoding="utf-8")
            self.assertIn("Mod=my_mod", config)
            self.assertIn("GameDir=", config)
            self.assertTrue((work / "Mods" / "my_mod" / "mod.ini").is_file())
            self.assertTrue((work / "Mods" / "my_mod" / "addon.ini").is_file())

    def test_parse_cell_validation(self):
        self.assertEqual(capture.parse_cell("12, 34"), (12, 34))
        self.assertEqual(capture.parse_cell([12, 34]), (12, 34))
        with self.assertRaises(capture.CaptureError):
            capture.parse_cell("12")
        with self.assertRaises(capture.CaptureError):
            capture.parse_cell("a,b")

    def test_default_cells_separate_land_and_water(self):
        self.assertEqual(capture.default_cell("unit", False, True),
                         capture.LAND_ATTACKER_CELL)
        self.assertEqual(capture.default_cell("unit", True, True),
                         capture.WATER_ATTACKER_CELL)
        self.assertNotEqual(capture.default_cell("unit", False, True),
                            capture.default_cell("unit", False, False))

    def test_default_scene_cells_keep_mixed_pairs_in_weapon_range(self):
        attacker, target = capture.default_scene_cells("unit", True, "unit", False)
        self.assertEqual(attacker, capture.WATER_ATTACKER_CELL)
        self.assertEqual(target, capture.NAVAL_TO_LAND_TARGET_CELL)
        self.assertLessEqual(abs(target[0] - attacker[0]) + abs(target[1] - attacker[1]), 11)
        self.assertEqual(capture.default_scene_cells("unit", True, "unit", True),
                         (capture.WATER_ATTACKER_CELL, capture.WATER_TARGET_CELL))
        self.assertEqual(capture.default_scene_cells("unit", False, "unit", False),
                         (capture.LAND_ATTACKER_CELL, capture.LAND_TARGET_CELL))
        self.assertEqual(capture.default_scene_cells("unit", False, "unit", True),
                         (capture.LAND_ATTACKER_CELL, capture.LAND_TO_NAVAL_TARGET_CELL))

    def test_remembered_environment_is_used_when_config_has_no_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            game = root / "game"
            game.mkdir()
            (game / "ra2md.mix").write_bytes(b"")
            exe = root / "vera20k.exe"
            exe.write_bytes(b"")
            with patch.object(capture, "_config_candidates", return_value=[]), \
                    patch.dict(os.environ, {"VERA20K_GAME_DIR": "", "RA2_DIR": "",
                                            "VERA20K_EXE": ""}):
                with self.assertRaises(capture.CaptureError):
                    capture.resolve_game_dir(cwd=root, repo=repo)
                capture._remember_environment(repo, game, exe)
                self.assertEqual(capture.resolve_game_dir(cwd=root, repo=repo), game)
                with patch.object(capture, "_executable_candidates", return_value=[]):
                    self.assertEqual(capture.resolve_executable(repo=repo), exe.resolve())


class StitchCommandTests(unittest.TestCase):
    def test_stitch_cli_reads_pngs_and_writes_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.png"
            second = root / "b.png"
            red = bytes((255, 0, 0)) * 16
            blue = bytes((0, 0, 255)) * 16
            png.write_png_rgb(first, 4, 4, red)
            png.write_png_rgb(second, 4, 4, blue)
            output = root / "sheet.png"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = cli.main(["stitch", str(output), str(first), str(second),
                                 "--columns", "2", "--labels", "first,second",
                                 "--scale", "2", "--json"])
            self.assertEqual(code, 0)
            result = json.loads(buffer.getvalue())
            self.assertEqual(result["cells"][0]["label"], "first")
            self.assertEqual(result["cells"][1]["label"], "second")
            self.assertEqual(result["cells"][0]["width"], 8)
            self.assertTrue(result["width"] > result["cells"][0]["width"] * 2)
            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix(".json").is_file())

    def test_stitch_cli_rejects_mismatched_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "a.png"
            png.write_png_rgb(image, 2, 2, bytes((1, 2, 3)) * 4)
            _, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err):
                code = cli.main(["stitch", str(root / "out.png"), str(image),
                                 "--labels", "one,two"])
            self.assertEqual(code, 2)
            self.assertIn("one label per input", err.getvalue())


if __name__ == "__main__":
    unittest.main()

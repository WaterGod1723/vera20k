"""Standard-library checks for the AWACS mod validator and packager."""

import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.awacs import package, validate  # noqa: E402


class AwacsModTests(unittest.TestCase):
    def test_runtime_folder_validates(self):
        report = validate.validate_mod()
        self.assertEqual(report["mod"], "AWACS")
        self.assertEqual(report["glb"]["clip_keys"], 64)
        self.assertEqual(report["glb"]["body_length"], 16.0)
        self.assertGreater(report["wasm"]["bytes"], 1000)

    def test_package_is_deterministic_and_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "one.zip"
            second = Path(temp) / "two.zip"
            package.build(first)
            package.build(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            package.check(first)
            with zipfile.ZipFile(first) as archive:
                names = set(archive.namelist())
            self.assertEqual(names, package.FILES | {"mod-files.txt"})
            self.assertIn("rules.wasm", names)

    def test_validator_rejects_missing_rules_module(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "AWACS"
            shutil.copytree(validate.DEFAULT_MOD, copy)
            (copy / "rules.wasm").unlink()
            with self.assertRaises(validate.CheckError):
                validate.validate_mod(copy)

    def test_validator_rejects_armed_unit(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "AWACS"
            shutil.copytree(validate.DEFAULT_MOD, copy)
            rules = copy / "awacs-rules.ini"
            rules.write_text(rules.read_text(encoding="utf-8") + "Primary=M60\n",
                             encoding="utf-8")
            with self.assertRaises(validate.CheckError):
                validate.validate_mod(copy)


if __name__ == "__main__":
    unittest.main()

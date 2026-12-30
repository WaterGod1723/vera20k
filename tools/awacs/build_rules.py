"""Build the AWACS Command Helicopter simulation module (rules.wasm).

Needs a wasm-sdk checkout (the `vera20k-sdk` Rust crate) and the
`wasm32-unknown-unknown` Rust target:

    python tools/awacs/build_rules.py --sdk ../wasm-sdk
    python tools/awacs/build_rules.py --sdk ../wasm-sdk --check

`--sdk` may point at the wasm-sdk root or directly at `rust/vera20k-sdk`.
Without `--check` the built module is written to data/Mods/AWACS/rules.wasm;
with `--check` the source is rebuilt in a scratch folder and compared with the
checked-in module, leaving the mod untouched.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE / "rules"
OUTPUT = REPO / "data" / "Mods" / "AWACS" / "rules.wasm"


def resolve_sdk(path: Path) -> Path:
    path = path.resolve()
    candidates = (path, path / "rust" / "vera20k-sdk", path / "vera20k-sdk")
    for candidate in candidates:
        if (candidate / "Cargo.toml").is_file() and (candidate / "src" / "lib.rs").is_file():
            return candidate
    raise SystemExit(f"error: no vera20k-sdk crate at {path}")


def build(sdk: Path, work: Path) -> Path:
    crate = work / "rules"
    shutil.copytree(SOURCE, crate)
    manifest = crate / "Cargo.toml"
    text = manifest.read_text(encoding="utf-8")
    marker = 'path = "../../../wasm-sdk/rust/vera20k-sdk"'
    if marker not in text:
        raise SystemExit("error: Cargo.toml SDK path placeholder changed")
    manifest.write_text(
        text.replace(marker, 'path = "%s"' % sdk.as_posix()), encoding="utf-8"
    )
    target = work / "target"
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target)
    # The engine accepts the Wasm MVP plus mutable globals, sign extension,
    # non-trapping float-to-int, bulk memory and multi-value (RFC 0001 3).
    env["RUSTFLAGS"] = " ".join((
        "-C target-cpu=mvp",
        "-C target-feature=+mutable-globals,+sign-ext,+nontrapping-fptoint,+bulk-memory,+multivalue",
    ))
    command = [
        "cargo",
        "build",
        "--release",
        "--manifest-path",
        str(manifest),
        "--target",
        "wasm32-unknown-unknown",
    ]
    completed = subprocess.run(command, env=env)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    artifact = target / "wasm32-unknown-unknown" / "release" / "awacs_rules.wasm"
    if not artifact.is_file():
        raise SystemExit(f"error: cargo produced no module at {artifact}")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", required=True, type=Path, help="wasm-sdk checkout or vera20k-sdk crate")
    parser.add_argument("--check", action="store_true", help="verify the checked-in module is current")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="module path to write")
    args = parser.parse_args()
    sdk = resolve_sdk(args.sdk)
    with tempfile.TemporaryDirectory(prefix="awacs-rules-") as temp:
        artifact = build(sdk, Path(temp))
        data = artifact.read_bytes()
    if args.check:
        if not args.output.is_file():
            raise SystemExit(f"error: missing module {args.output}")
        if args.output.read_bytes() != data:
            raise SystemExit("error: rules.wasm differs from a fresh build; rerun without --check")
        print(f"OK: {args.output} matches a fresh build ({len(data)} bytes)")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(f"wrote {args.output} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

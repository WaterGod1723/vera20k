"""Debug and tune VERA20k combat unit mods from the command line.

The package backs ``python -m tools.mod_debug``.  It parses a mod's INI
include chain, builds a small deterministic combat scene, runs the real
``vera20k`` tactical capture, summarizes what happened, and stitches several
captured frames into one labelled contact sheet.
"""
from __future__ import annotations

__all__ = ["__version__"]
__version__ = "1.0"

"""Locations of the library modules (gcb/) and the experiment entry points (scripts/)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module_path(file):
    """the file of a library module or an entry point, by file name."""
    p = ROOT / "gcb" / file
    return p if p.exists() else ROOT / "scripts" / file

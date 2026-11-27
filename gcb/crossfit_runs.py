"""
Cross-fitted factor runs on the two halves of the human-labelled test persons (report-only rows of the
intervention and human-label analyses).
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient69"
SEEDS_OF = {"train": (0, 2), "test": (1, 3)}


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S68 = _load("s68_69", "68_teacher_factors.py")
S64, S61, S58 = S68.S64, S68.S61, S68.S58


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def other(h):
    return "test" if h == "train" else "train"

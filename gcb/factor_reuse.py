"""
Facing-factor readout on ViewSpatial-Bench orientation questions (report-only rows of the readout analyses).
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient78"
VSB = ROOT / "data" / "raw" / "viewspatial" / "eval" / "ViewSpatial-Bench.json"
QTYPE = "Camera perspective - Object View Orientation"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S75 = _load("s75_78", "75_readout_position.py")
S74, S72 = S75.S74, S75.S72
S64, S61, S58 = S72.S64, S72.S61, S72.S58


def items():
    """the camera-orientation questions on the P-Rel images, in benchmark order."""
    files = {r["file"] for r in S61.rows61()}
    out = []
    for k, e in enumerate(json.load(open(VSB))):
        if e["question_type"] != QTYPE:
            continue
        p = e["image_path"][0] if isinstance(e["image_path"], list) else e["image_path"]
        f = Path(p).name
        if f not in files:
            continue
        ch = [re.match(r"^([A-D])\.\s*(.+)$", c.strip()) for c in e["choices"].split("\n") if c.strip()]
        opts = [m.group(2).strip() for m in ch]
        a = "ABCD".index(e["answer"].strip()[0])
        assert opts[a] == e["answer"].split(".", 1)[1].strip(), f"gold text mismatch at {k}"
        out.append({"id": f"co{k}", "file": f, "image": str(S58.IMG_DIR / f), "question": e["question"],
                    "options": opts, "answer": a, "kind": S58.ref_kind(e["question"])})
    return out


def prior_pred(opts):
    return min(range(len(opts)), key=lambda j: S64.adist(S64.D8[opts[j]], 180))

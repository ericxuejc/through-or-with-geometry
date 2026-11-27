"""
Geometric facts for ViewSpatial-Bench items and their conversion to training items.
"""

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

FACTS = ROOT / "runs" / "viewspatial" / "facts59.json"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S58 = _load("s58", "viewspatial.py")


# ------------------------------------------------------------------------------------------------------------ facts


def load_facts():
    d = json.load(open(FACTS))
    assert d["vsb_md5"] == S58.VSB_MD5, "facts were built from another ViewSpatial-Bench file"
    return d


# ------------------------------------------------------------------------------------------------------------ check
def cmd_check(args):
    d = load_facts()
    rows = d["items"]
    its = {it["id"]: it for it in S58.items()}                     # also checks the benchmark md5
    assert len(rows) == len(its) and all(its[r["id"]]["question"] == r["question"] and
                                         its[r["id"]]["options"] == r["options"] and
                                         its[r["id"]]["answer"] == r["answer"] for r in rows),\
        "GATE FAILED: facts59.json does not match the benchmark"
    miss = [r["file"] for r in rows if not (S58.IMG_DIR / r["file"]).exists()]
    assert not miss, f"GATE FAILED: {len(miss)} images missing in {S58.IMG_DIR} (run step 58 fetch)"
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    print(f"facts59 OK: train {len(tr)}, test {len(te)}; step 58 caches {d['step58_caches_md5']}; images present")
    for name, L in (("train", tr), ("test", te)):
        print(f"  {name}: with a fact {sum(r['rel_body'] is not None for r in L)}, oa fact differs "
              f"{sum(r['rel_oa'] != r['rel_body'] for r in L)}")
    ex = next(r for r in te if r["rel_oa"] != r["rel_body"])
    print("example test item:", ex["id"], ex["question"], ex["options"], "| gold", ex["options"][ex["answer"]])
    print("  body:", ex["rel_body"])
    print("  oa:  ", ex["rel_oa"])


# -------------------------------------------------------------------------------------------------------- training
def to53(r, arm):
    rel = None if arm == "none" else r["rel_" + arm]
    return {"id": r["id"], "image": str(S58.IMG_DIR / r["file"]), "question": r["question"], "options": r["options"],
            "answer": r["answer"], "task": r["kind"], "rel": rel, "cam": None}

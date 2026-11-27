"""
The option-geometry shortcut of ViewSpatial-Bench P-Rel and the geometry-balanced option sets (four directions
spaced at 90 degrees that contain the gold).

Usage:  python scripts/61_debiased_benchmark.py shortcut   (pure Python: the shortcut analysis of the original P-Rel)
        python scripts/61_debiased_benchmark.py check      (CPU)
        python scripts/61_debiased_benchmark.py train --arm {none,oa,body} --seed {0,1} [--smoke]
        python scripts/61_debiased_benchmark.py report     (CPU)
"""

import argparse
import hashlib
import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S59 = _load("s59_61", "viewspatial_facts.py")
S58 = S59.S58
D8 = S58.D8
NAME_OF = {v: k for k, v in D8.items()}


def ang(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def valid(options):
    """indices of the options that are >= 90 degrees from every other option (the gold always is, in P-Rel)."""
    return [k for k, o in enumerate(options) if all(ang(D8[o], D8[q]) >= 90 for j, q in enumerate(options) if j != k)]


def cross(gold, qid):
    """the debiased options of a direction question: the gold's cross, order fixed by the question id."""
    g = D8[gold]
    opts = [NAME_OF[(g + d) % 360] for d in (0, 90, 180, 270)]
    random.Random(int(hashlib.md5(("vs61" + qid).encode()).hexdigest(), 16)).shuffle(opts)
    return opts, opts.index(gold)


def debias(r):
    if r["kind"] != "direction":
        return dict(r)
    opts, ans = cross(r["options"][r["answer"]], r["id"])
    return dict(r, options=opts, answer=ans)


def rows61():
    return [debias(r) for r in S59.load_facts()["items"]]


# --------------------------------------------------------------------------------------------------------- shortcut
def cmd_shortcut(args):
    rows = S59.load_facts()["items"]
    D = [r for r in rows if r["kind"] == "direction"]
    tr = [r for r in D if r["split"] == "train"]
    te = [r for r in D if r["split"] == "test"]
    nv = Counter(len(valid(r["options"])) for r in D)
    assert all(r["answer"] in valid(r["options"]) for r in D), "the gold is not always structurally valid"
    mind = min(min(ang(D8[r["options"][r["answer"]]], D8[o]) for k, o in enumerate(r["options"]) if k != r["answer"])
               for r in D)
    uni = lambda S: 100 * sum(1 / len(valid(r["options"])) for r in S) / len(S)  # noqa: E731
    prior = Counter(r["options"][r["answer"]] for r in tr)
    pick = lambda r, cand: max(cand, key=lambda k: (prior[r["options"][k]], -k))  # noqa: E731
    sp = lambda S: 100 * sum(pick(r, valid(r["options"])) == r["answer"] for r in S) / len(S)  # noqa: E731
    lines = ["# The option-structure shortcut of ViewSpatial-Bench P-Rel (report-only)", "",
             f"Direction questions: {len(D)}. Smallest angle between the gold and any distractor: {mind} degrees (the "
             f"benchmark's distractor rule excludes the gold's two 45-degree neighbours); distractors may be 45 degrees apart.",
             f"Options that are >= 90 degrees from every other option, per question: {dict(sorted(nv.items()))} -> "
             f"{nv[1]} questions ({100 * nv[1] / len(D):.0f}%) are answerable from the options alone.",
             f"Text-only baselines (no image): uniform among those options {uni(D):.1f} (all {len(D)}; chance 25.0); "
             f"test half {uni(te):.1f}; plus the train-half label prior {sp(te):.1f} (test half, {len(te)} questions)", ""]
    groups = {k: [r for r in te if len(valid(r["options"])) == k] for k in (1, 2, 4)}
    lines += [f"group sizes (test half): 1 valid {len(groups[1])}, 2 valid {len(groups[2])}, 4 valid {len(groups[4])}; "
              f"text-only shortcut + prior per group: {sp(groups[1]):.1f} / {sp(groups[2]):.1f} / {sp(groups[4]):.1f}",
              "Consequence: the evaluation uses geometry-balanced options (the gold's cross: four directions 90 degrees "
              "apart, so no option is structurally distinguishable)."]
    out = ROOT / "results" / "validation" / "viewspatial_shortcut.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------------------ check
def cmd_check(args):
    S59.cmd_check(args)                                           # facts59 matches the benchmark; images present
    rows = rows61()
    D = [r for r in rows if r["kind"] == "direction"]
    assert all(len(r["options"]) == 4 and len(valid(r["options"])) == 4 for r in D), "GATE FAILED: debiased options"
    orig = {r["id"]: r for r in S59.load_facts()["items"]}
    assert all(r["options"][r["answer"]] == orig[r["id"]]["options"][orig[r["id"]]["answer"]] for r in rows),\
        "GATE FAILED: gold changed"
    assert all(r == orig[r["id"]] for r in rows if r["kind"] != "direction"), "GATE FAILED: limb questions changed"
    tr = [r for r in D if r["split"] == "train"]
    te = [r for r in D if r["split"] == "test"]
    fam = Counter(frozenset(r["options"]) for r in tr)
    best = {f: Counter(r["options"][r["answer"]] for r in tr if frozenset(r["options"]) == f).most_common(1)[0][0]
            for f in fam}
    base = 100 * sum(r["options"][r["answer"]] == best[frozenset(r["options"])] for r in te) / len(te)
    ex = te[0]
    print(f"debiased P-Rel OK: {len(D)} direction questions with cross options (4 structurally valid each), "
          f"{len(rows) - len(D)} limb questions unchanged; text-only baseline (train-half prior within the option set) "
          f"on the test-half direction questions {base:.1f} (chance 25.0)")
    print(f"example {ex['id']}: original {orig[ex['id']]['options']} -> debiased {ex['options']} | gold "
          f"{ex['options'][ex['answer']]}")


# ---------------------------------------------------------------------------------------------------------- report


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("shortcut")
    sub.add_parser("check")
    args = ap.parse_args()
    {"shortcut": cmd_shortcut, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()

"""
Third-seed analysis of the comparisons without explicit facing supervision.

Usage:  python scripts/77_three_seeds.py [--labels runs/human_facing/<labels>.json]     (CPU)
"""

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

SEEDS3 = (0, 1, 2)
LABELS = ROOT / "runs" / "human_facing" / "facing_labels_annotator_ddad3207171f.json"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S74 = _load("s74_77", "74_human_facing.py")
S72 = S74.S72
S68, S64, S61, S58 = S72.S68, S72.S64, S72.S61, S72.S58


def run_of(arm, f, s):
    p = (S68.OUT / "train_ptf" / f"s{s}_ptf.json") if (arm, f) == ("ptf", 100) else\
        (S72.O70 / "train_aux" / f"s{s}_aux.json") if (arm, f) == ("aux", 100) else\
        (S72.OUT / f"f{f}" / f"train_{arm}" / f"s{s}_{arm}.json")
    if not p.exists():
        return None
    d = json.load(open(p))
    return None if d.get("smoke") else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(LABELS))
    args = ap.parse_args()
    S72.mac_copies()
    vs, P = S74.context()
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731
    R = {}
    for arm, f in (("ptf", 0), ("aux", 0), ("ptf", 10), ("mlp", 10), ("mlp", 0)):
        for s in SEEDS3:
            d = run_of(arm, f, s)
            if d:
                R[(arm, f, s)] = {x["id"]: x for x in d["after"]}
                R[(arm, f, s, "log")] = d.get("log", [{}])[-1]

    def seeds(arm, f, use):
        return [s for s in use if (arm, f, s) in R]

    def acc(arm, f, use):
        o = {}
        for i in D:
            v = [float(am(R[(arm, f, s)][f"dx_{i}"]["readout"]) == R[(arm, f, s)][f"dx_{i}"]["answer"])
                 for s in seeds(arm, f, use) if f"dx_{i}" in R[(arm, f, s)]]
            if v:
                o[i] = sum(v) / len(v)
        return o

    def facing(arm, f, use, ref):
        o = {}
        for i in ref:
            v = [float(S64.adist(S64.angle_of(R[(arm, f, s)][f"dx_{i}"]["face_p"]), ref[i]) <= 45)
                 for s in seeds(arm, f, use) if "face_p" in R[(arm, f, s)].get(f"dx_{i}", {})]
            if v:
                o[i] = sum(v) / len(v)
        return o

    def paired(a, b):
        L = [i for i in a if i in b]
        dd = [a[i] - b[i] for i in L]
        lo, hi = S58.boot(dd)
        return 100 * sum(dd) / len(dd), lo, hi, len(L)

    def verdict(r, thr):
        return "SUPPORTED" if (r[0] >= thr and r[1] > 0) else ("NOT SUPPORTED" if r[0] <= 0 else "AMBIGUOUS")

    # references
    jb = {i: P[i]["jb"] for i in P}
    tr = S72.train_factor_rows()
    cats = sorted({c for *_, c in tr if c}, key=len, reverse=True)
    tcat = {i: next((c for c in cats if re.search(r"\b" + re.escape(c) + r"s?\b", P[i]["tgt"].lower())), None) for i in P}
    pols = S72.fit_baselines(tr)
    base_jb = {n: {i: float(S64.adist(pol(P[i]["tb"], tcat[i]), jb[i]) <= 45) for i in P} for n, pol in pols.items()}
    bn = max(base_jb, key=lambda n: pct(base_jb[n]))
    HUM = {}
    if Path(args.labels).exists():
        _, first, _ = S74.load_labels(args.labels)
        HUM = {i: S74.KEY_ANGLE[L["key"]] for i, L in first.items() if i in P and S74.KEY_ANGLE[L["key"]] is not None}
    base_h = {n: {i: float(S64.adist(pol(P[i]["tb"], tcat[i]), HUM[i]) <= 45) for i in HUM} for n, pol in pols.items()}
    bh = max(base_h, key=lambda n: pct(base_h[n])) if HUM else None

    lines = ["# Step 77: three seeds for step 72's key comparisons", ""]
    have = {k: seeds(*k, SEEDS3) for k in (("ptf", 0), ("aux", 0), ("ptf", 10), ("mlp", 10), ("mlp", 0))}
    lines.append("Seeds found: " + "; ".join(f"{a} {f}%: {v}" for (a, f), v in have.items()))
    complete = all(len(v) == 3 for v in have.values())
    if not complete:
        lines.append("INCOMPLETE: some seed-2 runs are missing (three-seed values below use the seeds found)")
    lines.append("")
    tests = [("T1 (step 72 H1) gap(0%) = ptf readout - aux readout", lambda u: paired(acc("ptf", 0, u), acc("aux", 0, u)), 2.0),
             (f"T2 (step 72 H3) ptf 0% facing vs JointBDOE - '{bn}'", lambda u: paired(facing("ptf", 0, u, jb), base_jb[bn]), 5.0)]
    if HUM:
        tests.append((f"T3 (step 74 HF2) ptf 0% facing vs human - '{bh}'", lambda u: paired(facing("ptf", 0, u, HUM), base_h[bh]), 5.0))
    tests.append(("T4 (step 72 H4) ptf readout - mlp readout at 10%", lambda u: paired(acc("ptf", 10, u), acc("mlp", 10, u)), 2.0))
    lines += ["| comparison | seeds 0, 1 | verdict | seeds 0, 1, 2 | verdict | same category |", "|---|---|---|---|---|---|"]
    for name, fn, thr in tests:
        r2, r3 = fn((0, 1)), fn(SEEDS3)
        v2, v3 = verdict(r2, thr), verdict(r3, thr)
        lines.append(f"| {name} | {r2[0]:+.1f} [{r2[1]:+.1f}, {r2[2]:+.1f}] | {v2} | {r3[0]:+.1f} [{r3[1]:+.1f}, {r3[2]:+.1f}] | "
                     f"{v3}{'' if complete else ' (incomplete)'} | {'yes' if v2 == v3 else 'NO'} |")
    r = paired(acc("ptf", 0, SEEDS3), acc("mlp", 0, SEEDS3))
    lines += ["", f"Report-only: ptf readout - mlp readout at 0%, three seeds: {r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]", "",
              "| arm | facing labels | seed | letters | readout | facing vs JointBDOE | facing vs human | last-epoch letters loss |",
              "|---|---|---|---|---|---|---|---|"]
    for (arm, f), ss in have.items():
        for s in ss:
            X = R[(arm, f, s)]
            let = 100 * sum(am(X[f"dx_{i}"]["probs"]) == X[f"dx_{i}"]["answer"] for i in D) / len(D)
            ro = 100 * sum(am(X[f"dx_{i}"]["readout"]) == X[f"dx_{i}"]["answer"] for i in D) / len(D)
            fj = pct(facing(arm, f, (s,), jb))
            fh = f"{pct(facing(arm, f, (s,), HUM)):.1f}" if HUM else "-"
            loss = R[(arm, f, s, "log")].get("loss_letters")
            lines.append(f"| {arm} | {f}% | {s} | {let:.1f} | {ro:.1f} | {fj:.1f} | {fh} | "
                         f"{loss:.3f}{' (near ln 4)' if loss and abs(loss - math.log(4)) < 0.05 else ''} |" if loss else
                         f"| {arm} | {f}% | {s} | {let:.1f} | {ro:.1f} | {fj:.1f} | {fh} | - |")
        if len(ss) > 1:
            v = [100 * sum(am(R[(arm, f, s)][f"dx_{i}"]["readout"]) == R[(arm, f, s)][f"dx_{i}"]["answer"] for i in D) / len(D)
                 for s in ss]
            m = sum(v) / len(v)
            lines.append(f"| {arm} | {f}% | spread | | {min(v):.1f}-{max(v):.1f} (sd {math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)):.1f}) | | | |")
    out = ROOT / "results" / "validation" / "three_seeds.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


if __name__ == "__main__":
    main()

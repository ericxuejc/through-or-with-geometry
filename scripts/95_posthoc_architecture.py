"""
Post hoc comparisons of whole configurations with the direct answer head (no decision rule).

Usage:  python3 scripts/95_posthoc_architecture.py   -> results/validation/posthoc_architecture.md
"""

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S70 = _load("s70_95", "70_aux_readout.py")
S81 = _load("s81_95", "81_derived_facing.py")
SEEDS = (0, 1)
OUT = ROOT / "results" / "validation" / "posthoc_architecture.md"


def items(path):
    d = json.load(open(path))
    assert not d.get("smoke"), f"GATE FAILED: {path} is a smoke run"
    return {x["id"]: x for x in d["after"]}


def main():
    vs = {r["id"]: r for r in S70.S61.rows61()}
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    assert len(D) == 669, f"GATE FAILED: {len(D)} direction questions"
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    sub, arm = S81.CONDS["psd-ptf"]
    runs = {
        "Direct": ({s: items(S70.S68.OUT / "train_direct" / f"s{s}_direct.json") for s in SEEDS}, "readout"),
        "Aux + exact": ({s: items(S70.OUT / "train_aux" / f"s{s}_aux.json") for s in SEEDS}, "readout_comp"),
        "PTF": ({s: items(S70.S68.OUT / "train_ptf" / f"s{s}_ptf.json") for s in SEEDS}, "readout"),
        "PSD-PTF": ({s: items(S81.OUT / sub / f"train_{arm}" / f"s{s}_{arm}.json") for s in SEEDS}, "readout"),
    }
    acc = {k: {i: sum(float(am(r[s][f"dx_{i}"][f]) == r[s][f"dx_{i}"]["answer"]) for s in SEEDS) / len(SEEDS) for i in D}
           for k, (r, f) in runs.items()}
    pct = {k: 100 * sum(v.values()) / len(D) for k, v in acc.items()}
    ref = {"Direct": 60.8, "Aux + exact": 66.9, "PTF": 65.7, "PSD-PTF": 65.8}           # Table 1 (steps 70 / 81)
    assert all(abs(pct[k] - ref[k]) < 0.05 for k in ref), f"GATE FAILED: accuracies {pct} vs Table 1 {ref}"
    lines = ["# Step 95: the bottleneck against a direct answer head (post hoc, report-only)", "",
             "669 debiased P-Rel direction questions; per-question correctness averaged over seeds 0 / 1; paired bootstrap "
             "95% CI over questions (10000 resamples). Written after all results were known: no threshold or decision.", "",
             "| comparison | facing labels in training | delta QA (pp) | 95% CI |", "|---|---|---|---|"]
    for k, lab in (("Aux + exact", "teacher"), ("PTF", "teacher"), ("PSD-PTF", "none (inverse-derived target)")):
        dif = [acc[k][i] - acc["Direct"][i] for i in D]
        lo, hi = S70.S58.boot(dif)
        lines.append(f"| {k} - Direct | {lab} | {100 * sum(dif) / len(D):+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
    lines += ["", "Accuracies (%): " + ", ".join(f"{k} {v:.1f}" for k, v in pct.items()),
              "Direct is trained toward the teacher's relative angle, so it receives the teacher's facing implicitly."]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""
Image-free label-prior baselines on the geometry-balanced options (cross-fitted).

Usage:  python3 scripts/89_label_prior.py   -> results/validation/debiased_prior.md
"""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

spec = importlib.util.spec_from_file_location("s61_89", module_path("61_debiased_benchmark.py"))
S61 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S61)

RES = ROOT / "results" / "validation"
DATA_JB = [ROOT / "runs" / "orient68" / f"data_jb_{m}.jsonl" for m in ("A", "B")]
ORDER = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]
CARDINAL = {"front", "right", "back", "left"}


def gold(r, key="answer"):
    return r["options"][r[key]]


def prior_pick(prior, r):
    return max(range(len(r["options"])), key=lambda k: (prior[r["options"][k]], -k))


def acc(prior, rows):
    return 100 * sum(prior_pick(prior, r) == r["answer"] for r in rows) / len(rows)


def main():
    lines = ["# Step 89: image-free label-prior baselines on the debiased P-Rel options (audit after the freeze; "
             "report-only)", ""]

    # regression check: step 61's analysis of the original options
    orig = [r for r in S61.S59.load_facts()["items"] if r["kind"] == "direction"]
    o_te = [r for r in orig if r["split"] == "test"]
    o_tr = [r for r in orig if r["split"] == "train"]
    uni = lambda S: 100 * sum(1 / len(S61.valid(r["options"])) for r in S) / len(S)  # noqa: E731
    pr_o = Counter(gold(r) for r in o_tr)
    pick_o = lambda r: max(S61.valid(r["options"]), key=lambda k: (pr_o[r["options"][k]], -k))  # noqa: E731
    sp = 100 * sum(pick_o(r) == r["answer"] for r in o_te) / len(o_te)
    ref = [ln for ln in (RES / "viewspatial_shortcut.md").read_text().splitlines() if ln.startswith("Text-only")][0]
    got = [f"{uni(orig):.1f}", f"{uni(o_te):.1f}", f"{sp:.1f}"]
    assert all(g in ref for g in got), f"GATE FAILED: the original-option numbers {got} differ from step 61's: {ref}"
    lines += [f"Regression check, original options: uniform among structurally valid options {got[0]} (all {len(orig)}); "
              f"test half {got[1]}; with the train-half label prior {got[2]} (test half, {len(o_te)}): identical to "
              "viewspatial_shortcut.md", ""]

    # debiased options
    D = [r for r in S61.rows61() if r["kind"] == "direction"]
    tr = [r for r in D if r["split"] == "train"]
    te = [r for r in D if r["split"] == "test"]
    assert len(D) == len(orig) and all(len(r["options"]) == 4 for r in D), "GATE FAILED: debiased set"
    assert all({S61.D8[o] % 90 for o in r["options"]} == {S61.D8[gold(r)] % 90} for r in D), "GATE FAILED: not a cross"
    a_te, a_tr = acc(Counter(gold(r) for r in tr), te), acc(Counter(gold(r) for r in te), tr)
    cross_fit = (a_te * len(te) + a_tr * len(tr)) / len(D)

    # the training data's prior (both machines' copies must be identical)
    texts = [p.read_bytes() for p in DATA_JB]
    assert texts[0] == texts[1], "GATE FAILED: data_jb differs between machines A and B"
    jb = [json.loads(ln) for ln in texts[0].decode().splitlines() if ln.strip()]
    jb_dir = [r for r in jb if r["kind"] == "direction"]
    pr_jb = Counter(gold(r, "answer_body") for r in jb_dir)
    a_jb = acc(pr_jb, D)

    lines += [f"Debiased direction questions: {len(D)} (step 61's split: train half {len(tr)}, test half {len(te)}); "
              "every option set is the gold's cross", "",
              "| rule (no image, no question) | test half | train half | all |", "|---|---|---|---|",
              "| options only (uniform) | 25.0 | 25.0 | 25.0 |",
              f"| benchmark label prior, fitted on the other half | {a_te:.1f} | {a_tr:.1f} | {cross_fit:.1f} (cross-fitted) |",
              f"| training-data label prior (data_jb, {len(jb_dir)} direction rows) | {acc(pr_jb, te):.1f} | "
              f"{acc(pr_jb, tr):.1f} | {a_jb:.1f} |", ""]

    bench = Counter(gold(r) for r in D)
    lines += ["Gold labels by direction (share of the set):", "",
              "| set | n | " + " | ".join(ORDER) + " |", "|---|---|" + "---|" * len(ORDER),
              f"| benchmark (debiased P-Rel) | {len(D)} | " + " | ".join(f"{100 * bench[d] / len(D):.1f}" for d in ORDER) + " |",
              f"| training data (data_jb) | {len(jb_dir)} | " + " | ".join(f"{100 * pr_jb[d] / len(jb_dir):.1f}"
                                                                         for d in ORDER) + " |", ""]
    for name, S in (("cardinal cross", [r for r in D if gold(r) in CARDINAL]),
                    ("diagonal cross", [r for r in D if gold(r) not in CARDINAL])):
        c = Counter(gold(r) for r in S)
        top, n = c.most_common(1)[0]
        tj = max((d for d in ORDER if (d in CARDINAL) == (name == "cardinal cross")), key=lambda d: pr_jb[d])
        lines.append(f"{name}: {len(S)} questions; most frequent gold '{top}' ({100 * n / len(S):.1f}%); the training "
                     f"data's most frequent direction in this cross is '{tj}' (gold in {100 * c[tj] / len(S):.1f}% here)")
    lines += ["", "Reading: the debiased options leave no structural cue (25%), but the benchmark's gold labels are uneven "
              "('front' alone is " f"{100 * bench['front'] / len(D):.1f}% of them), so a rule that knows the benchmark's "
              f"label frequencies reaches {cross_fit:.1f}% without the image. The training data's frequencies differ, and "
              f"their prior scores {a_jb:.1f}% on the benchmark: a student can absorb only that prior from its training data."]
    (RES / "debiased_prior.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

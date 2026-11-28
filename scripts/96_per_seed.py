"""
Per-seed breakdown of the main controlled comparisons (descriptive).

Usage:  python3 scripts/96_per_seed.py   -> results/validation/per_seed.md
"""

import importlib.util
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


S81 = _load("s81_96", "81_derived_facing.py")
S82 = _load("s82_96", "82_second_backbone.py")
S70 = _load("s70_96", "70_aux_readout.py")
S75, S74, S72, S68 = S81.S75, S81.S74, S81.S72, S81.S68
SEEDS = (0, 1)
OUT = ROOT / "results" / "validation" / "per_seed.md"


def main():
    S72.mac_copies()
    vs, P = S74.context()
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    assert len(D) == 669, f"GATE FAILED: {len(D)} direction questions"
    run = S75._run
    # (run file pattern, QA field): QA uses each configuration's own answer pathway (Table 1)
    QA = {
        "Direct": (S68.OUT / "train_direct" / "s{s}_direct.json", "readout"),
        "Aux": (S70.OUT / "train_aux" / "s{s}_aux.json", "readout"),
        "Aux + exact": (S70.OUT / "train_aux" / "s{s}_aux.json", "readout_comp"),
        "PTF": (S68.OUT / "train_ptf" / "s{s}_ptf.json", "readout"),
        "PTF 0%": (S75.OUT / "f0" / "train_ptf" / "s{s}_ptf.json", "readout"),
        "PSD-Aux": (S81.OUT / "psd" / "train_aux" / "s{s}_aux.json", "readout"),
        "PSD-PTF": (S81.OUT / "psd" / "train_ptf" / "s{s}_ptf.json", "readout"),
    }
    FACE = {   # 4B facing heads (Table 1) and the 2B replication
        "Aux": S70.OUT / "train_aux" / "s{s}_aux.json",
        "PTF": S68.OUT / "train_ptf" / "s{s}_ptf.json",
        "MLP 0%": S72.OUT / "f0" / "train_mlp" / "s{s}_mlp.json",
        "PTF 0%": S75.OUT / "f0" / "train_ptf" / "s{s}_ptf.json",
        "PSD-Aux": S81.OUT / "psd" / "train_aux" / "s{s}_aux.json",
        "PSD-PTF": S81.OUT / "psd" / "train_ptf" / "s{s}_ptf.json",
        "2B PTF 0%": S82.OUT / "f0" / "train_ptf" / "s{s}_ptf.json",
        "2B MLP 0%": S82.OUT / "f0" / "train_mlp" / "s{s}_mlp.json",
    }
    R = {}
    for n, (pat, _) in QA.items():
        for s in SEEDS:
            R[(n, s)] = run(Path(str(pat).format(s=s)))
    for n, pat in FACE.items():
        for s in SEEDS:
            R[("F " + n, s)] = run(Path(str(pat).format(s=s)))
    miss = [k for k, v in R.items() if v is None]
    assert not miss, f"GATE FAILED: missing runs {miss}"

    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731

    def qa(n, s):
        items, f = R[(n, s)]["items"], QA[n][1]
        return 100 * sum(float(am(items[f"dx_{i}"][f]) == items[f"dx_{i}"]["answer"]) for i in D) / len(D)

    lab, HUM = S81.human_labels(None, P)
    assert len(HUM) == 300, f"GATE FAILED: {len(HUM)} certain human labels"
    bname, bagree = S81.body_blind_star(P, HUM)
    prior = 100 * sum(bagree.values()) / len(bagree)

    def face(n, s):
        X = S81.Runs({(n, s): R[("F " + n, s)]}, list(P), D)
        a = X.facing(n, HUM, seeds=(s,))
        assert len(a) == 300, f"GATE FAILED: {n} seed {s} has facing for {len(a)} persons"
        return 100 * sum(a.values()) / len(a)

    q = {(n, s): qa(n, s) for n in QA for s in SEEDS}
    f = {(n, s): face(n, s) for n in FACE for s in SEEDS}
    mean = lambda d, n: sum(d[(n, s)] for s in SEEDS) / len(SEEDS)  # noqa: E731
    T1 = {"Direct": 60.8, "Aux": 64.2, "Aux + exact": 66.9, "PTF": 65.7, "PTF 0%": 58.4, "PSD-Aux": 65.1, "PSD-PTF": 65.8}
    F1 = {"Aux": 87.0, "PTF": 89.7, "MLP 0%": 36.7, "PTF 0%": 81.2, "PSD-Aux": 85.2, "PSD-PTF": 87.3}
    for n, v in T1.items():
        assert abs(mean(q, n) - v) < 0.051, f"GATE FAILED: QA {n} {mean(q, n):.2f} vs Table 1 {v}"
    for n, v in F1.items():
        assert abs(mean(f, n) - v) < 0.051, f"GATE FAILED: facing {n} {mean(f, n):.2f} vs Table 1 {v}"
    assert abs(prior - 59.0) < 0.051, f"GATE FAILED: B* {prior:.2f}"

    rows = [  # (block, label, metric, A, B, Table 2 point estimate)
        ("Geometry in training and inference", "Aux - Direct", "QA", "Aux", "Direct", 3.4),
        ("Geometry in training and inference", "Aux + exact - Aux", "QA", "Aux + exact", "Aux", 2.7),
        ("Geometry in training and inference", "PTF - (Aux + exact)", "QA", "PTF", "Aux + exact", -1.2),
        ("Geometry in training and inference", "PTF - Aux", "QA", "PTF", "Aux", 1.5),
        ("Facing recovery", "PTF 0% - bearing-only prior, 4B", "facing", "PTF 0%", None, 22.2),
        ("Facing recovery", "PTF 0% - bearing-only prior, 2B", "facing", "2B PTF 0%", None, 1.2),
        ("Facing recovery", "PTF 0% - MLP 0%, 4B", "facing", "PTF 0%", "MLP 0%", 44.5),
        ("Facing recovery", "PTF 0% - MLP 0%, 2B", "facing", "2B PTF 0%", "2B MLP 0%", 31.2),
        ("Derived facing targets", "PSD-Aux - PTF 0%", "QA", "PSD-Aux", "PTF 0%", 6.7),
        ("Derived facing targets", "PSD-Aux - PTF 0%", "facing", "PSD-Aux", "PTF 0%", 4.0),
        ("Derived facing targets", "PSD-PTF - PTF 0%", "QA", "PSD-PTF", "PTF 0%", 7.3),
        ("Derived facing targets", "PSD-PTF - PTF 0%", "facing", "PSD-PTF", "PTF 0%", 6.2),
    ]
    lines = ["# Step 96: per-seed breakdown of the main controlled comparisons (post hoc, report-only)", "",
             "Seed s of A minus seed s of B; QA on the 669 debiased direction questions (each configuration's answer "
             "pathway), facing within 45 deg of the 300 human labels (" + lab.name + f"); B* = '{bname}' ({prior:.1f}%). "
             "The mean of the two seeds equals the Table 2 point estimate; no threshold or decision.", "",
             "| block | comparison | metric | seed 0 | seed 1 | mean | Table 2 | same sign in both seeds |",
             "|---|---|---|---|---|---|---|---|"]
    tex = []
    for blk, lab_, met, a, b, t2 in rows:
        d = {}
        for s in SEEDS:
            if met == "QA":
                d[s] = q[(a, s)] - q[(b, s)]
            else:
                d[s] = f[(a, s)] - (prior if b is None else f[(b, s)])
        m = sum(d.values()) / len(d)
        assert abs(round(m, 1) - t2) < 0.051 or abs(m - t2) < 0.15, f"GATE FAILED: {lab_} {met} mean {m:.2f} vs Table 2 {t2}"
        same = "yes" if (d[0] > 0) == (d[1] > 0) and d[0] != 0 and d[1] != 0 else "no"
        lines.append(f"| {blk} | {lab_} | {met} | {d[0]:+.1f} | {d[1]:+.1f} | {m:+.1f} | {t2:+.1f} | {same} |")
        tex.append((blk, lab_, met, d[0], d[1], m))
    lines += ["", "Per-seed accuracies (%):", ""]
    lines += [f"- QA {n}: " + " / ".join(f"{q[(n, s)]:.1f}" for s in SEEDS) for n in QA]
    lines += [f"- facing {n}: " + " / ".join(f"{f[(n, s)]:.1f}" for s in SEEDS) for n in FACE]
    lines += ["", "Two seeds provide an insufficient basis for reliably estimating training-seed variability; this table only shows whether each "
              "difference has the same sign in both tested seeds."]
    OUT.write_text("\n".join(lines) + "\n")
    sg = lambda x: f"{x:+.1f}".replace("-", "$-$")  # noqa: E731
    L = ["% generated by scripts/96_per_seed.py from the saved predictions - do not edit by hand",
         r"\begin{table}[H]", r"  \centering", r"  \small",
         r"  \caption{Per-seed breakdown of the training, facing-recovery and derived-target comparisons in Table~\ref{tab:core} (post hoc, descriptive; the intervention comparison is not split): seed $s$ of $A$ "
         r"minus seed $s$ of $B$, in pp; the mean is Table~\ref{tab:core}'s point estimate. QA: 669 questions; facing: 300 "
         r"human-labelled persons. Two seeds provide an insufficient basis for reliably estimating training-seed variability; the table shows whether a "
         r"difference has the same sign in both.}",
         r"  \label{tab:seeds}", r"  \setlength{\tabcolsep}{5pt}",
         r"  \begin{tabular}{@{}llrrr@{}}", r"    \toprule", r"    Comparison & Metric & Seed 0 & Seed 1 & Mean \\"]
    cur = None
    for blk, lab_, met, d0, d1, m in tex:
        if blk != cur:
            L += [r"    \midrule", rf"    \multicolumn{{5}}{{@{{}}l}}{{\textit{{{blk}}}}} \\"]
            cur = blk
        name = lab_.replace("%", r"\%").replace(" - ", r" $-$ ")
        L.append(rf"    \quad {name} & {met} & {sg(d0)} & {sg(d1)} & {sg(m)} \\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (ROOT / "report" / "tables" / "table_seeds.tex").write_text("\n".join(L) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

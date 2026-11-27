"""
Expert intervention for PSD-Aux and PSD-PTF compared with PTF 0%.

Usage:  python3 scripts/88_intervention_psd.py report   (pure Python, on CPU; writes results/validation/intervention_psd.md)
"""

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S73 = _load("s73_88", "73_expert_intervention.py")
S72, S68, S64, S61, S58 = S73.S72, S73.S68, S73.S64, S73.S61, S73.S58
BUDGETS, B_TEST, SEEDS = S73.BUDGETS, 25, (0, 1)
THR, EQ = 2.0, 3.0
MODELS = {
    "ptf 0%": "runs/orient75/f0/train_ptf/s{s}_ptf.json",
    "psd-aux": "runs/orient81/psd/train_aux/s{s}_aux.json",
    "psd-ptf": "runs/orient81/psd/train_ptf/s{s}_ptf.json",
    "ptf 0% (step 72)": "runs/orient72/f0/train_ptf/s{s}_ptf.json",
    "ptf 100% (step 68)": "runs/orient68/train_ptf/s{s}_ptf.json",
    "aux 100% (step 70)": "runs/orient70/train_aux/s{s}_aux.json",
}


def curves(runs, persons, opts, jb):
    """policy (U, R) -> budget -> {question: correctness averaged over seeds}, through the exact composition."""
    per_run = []
    for R in runs:
        X = R["items"]
        qs = [i for i in persons if f"dx_{i}" in X and "face_p" in X[f"dx_{i}"]]
        own, exp, su = {}, {}, {}
        for i in qs:
            x, o = X[f"dx_{i}"], opts[f"dx_{i}"]
            own[i] = float(S73.am(S64.readout(S64.compose_py(x["face_p"], x["bear_p"]), o)) == x["answer"])
            exp[i] = float(S73.am(S64.readout(S64.compose_py(S64.soft(jb[i]), x["bear_p"]), o)) == x["answer"])
            su[i] = S73.ent(x["face_p"])
        order = sorted(qs, key=lambda i: (-su[i], i))
        U = {}
        for b in BUDGETS:
            chosen = set(order[:round(b / 100 * len(qs))])
            U[b] = {i: exp[i] if i in chosen else own[i] for i in qs}
        Rd = {b: {i: (1 - b / 100) * own[i] + b / 100 * exp[i] for i in qs} for b in BUDGETS}
        per_run.append({"U": U, "R": Rd})
    out = {}
    for p in ("U", "R"):
        out[p] = {}
        for b in BUDGETS:
            d = {}
            for i in persons:
                v = [pr[p][b][i] for pr in per_run if i in pr[p][b]]
                if v:
                    d[i] = sum(v) / len(v)
            out[p][b] = d
    return out


def native_direct(runs, persons):
    """psd-aux's own answer (direct head, option-blind readout), per question averaged over seeds."""
    d = {}
    for i in persons:
        v = [float(S73.am(R["items"][f"dx_{i}"]["readout"]) == R["items"][f"dx_{i}"]["answer"])
             for R in runs if "readout" in R["items"].get(f"dx_{i}", {})]
        if v:
            d[i] = sum(v) / len(v)
    return d


def pct(d):
    return 100 * sum(d.values()) / max(1, len(d))


def paired(a, b):
    L = [i for i in a if i in b]
    dd = [a[i] - b[i] for i in L]
    lo, hi = S58.boot(dd)
    return 100 * sum(dd) / len(dd), lo, hi, len(L)


def category(r):
    dv, lo, hi, _ = r
    if lo >= -EQ and hi <= EQ:
        return "EQUIVALENT"
    if dv >= THR and lo > 0:
        return "FIRST HIGHER"
    if dv <= -THR and hi < 0:
        return "SECOND HIGHER"
    return "INCONCLUSIVE"


def fmt(r):
    return f"{r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]} persons)"


def regression(C):
    """this script's curves vs step 73's report table, for the two rows both compute."""
    rows = {}
    for ln in (ROOT / "results" / "validation" / "selective_intervention.md").read_text().splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) >= 3 + len(BUDGETS) and c[1] == "exact" and c[2] in ("U", "R"):
            rows[(c[0], c[2])] = [float(v) for v in c[3:3 + len(BUDGETS)]]
    bad = []
    for mine, theirs in (("ptf 0% (step 72)", "ptf 0%"), ("aux 100% (step 70)", "aux 100%")):
        for p in ("U", "R"):
            got = [round(pct(C[mine][p][b]), 1) for b in BUDGETS]
            if got != rows.get((theirs, p)):
                bad.append(f"{mine} {p}: {got} vs step 73 {rows.get((theirs, p))}")
    return bad


def cmd_report(args):
    S72.mac_copies()
    vs = {r["id"]: r for r in S61.rows61()}
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    opts = {it["id"]: it["options"] for it in S64.test_items()}
    jb = S68.facing_file()["facing"]
    persons = [i for i in D if i in jb]
    runs = {n: S73.runs_of(p) for n, p in MODELS.items()}
    miss = [n for n, r in runs.items() if r is None]
    C = {n: curves(r, persons, opts, jb) for n, r in runs.items() if r is not None}
    lines = ["# Step 88: expert facing intervention in the derived-target models (CPU only)", ""]
    if miss:
        lines += [f"INCOMPLETE: missing runs {miss}", ""]
    bad = regression(C) if all(n in C for n in ("ptf 0% (step 72)", "aux 100% (step 70)")) else ["rows missing"]
    lines += [f"Regression check against step 73's table: {'identical' if not bad else 'MISMATCH: ' + '; '.join(bad)}", "",
              f"Persons with an expert facing: {len(persons)}. Every model read through the exact composition of its own "
              "facing and bearing heads.", ""]

    def sel(n):
        return {i: C[n]["U"][B_TEST][i] - C[n]["R"][B_TEST][i] for i in C[n]["U"][B_TEST]}

    for second in ("psd-aux", "psd-ptf"):
        tag = "P1 (primary)" if second == "psd-aux" else "P4 / P1"
        if second in C and "ptf 0%" in C:
            r = paired(sel(second), sel("ptf 0%"))
            lines.append(f"{tag} selection advantage at {B_TEST}% [acc(U) - acc(R)], {second} - ptf 0%: {fmt(r)} -> "
                         f"{category(r)}")
            r = paired(C[second]["U"][100], C["ptf 0%"]["U"][100])
            lines.append(f"{'P2' if second == 'psd-aux' else 'P4 / P2'} accuracy with every facing from the expert, "
                         f"{second} - ptf 0%: {fmt(r)} -> {category(r)}")
            r = paired(C[second]["U"][B_TEST], C["ptf 0%"]["U"][B_TEST])
            lines.append(f"{'P3' if second == 'psd-aux' else 'P4 / P3'} accuracy at {B_TEST}% with policy U, "
                         f"{second} - ptf 0%: {fmt(r)} -> {category(r)}")
        else:
            lines.append(f"{tag}: missing runs")
    lines += ["", "Report-only (accuracy %, the 551 persons):", "",
              "| model | policy | " + " | ".join(f"{b}%" for b in BUDGETS) + " | gain recovered at 25% |",
              "|---|---|" + "---|" * len(BUDGETS) + "---|"]
    for n in MODELS:
        if n not in C:
            continue
        own, full = pct(C[n]["U"][0]), pct(C[n]["U"][100])
        for p in ("U", "R"):
            rec = f"{100 * (pct(C[n]['U'][B_TEST]) - own) / (full - own):.0f}%" if p == "U" and abs(full - own) >= 1 else ""
            lines.append(f"| {n} | {p} | " + " | ".join(f"{pct(C[n][p][b]):.1f}" for b in BUDGETS) + f" | {rec} |")
    if runs.get("psd-aux"):
        lines += ["", f"psd-aux native answer (direct head, unaffected by a facing intervention): "
                      f"{pct(native_direct(runs['psd-aux'], persons)):.1f}% on the same {len(persons)} persons"]
    out = ROOT / "results" / "validation" / "intervention_psd.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report")
    args = ap.parse_args()
    {"report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

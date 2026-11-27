"""
Budgeted expert intervention: facing distributions replaced by stored JointBDOE predictions, selected by
normalised facing entropy (uncertainty-first) or at random, and recomposed with the model's own bearing.

Usage:  python3 scripts/73_expert_intervention.py report   (pure Python, on CPU; writes results/validation/selective_intervention.md)
"""

import argparse
import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

BUDGETS = (0, 10, 20, 25, 30, 50, 75, 100)
B_TEST = 25
SEEDS = (0, 1)
THR = 2.0


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S72 = _load("s72_73", "72_no_facing_labels.py")
S69 = _load("s69_73", "crossfit_runs.py")
S68, S64, S61, S58 = S72.S68, S72.S64, S72.S61, S72.S58


def ent(p):
    """normalised Shannon entropy in [0, 1]."""
    return -sum(v * math.log(v) for v in p if v > 0) / math.log(len(p))


def am(p):
    return max(range(len(p)), key=lambda k: p[k])


def runs_of(path_fmt):
    out = [S72._load_run(ROOT / path_fmt.format(s=s)) for s in SEEDS]
    return out if all(out) else None


def model_table():
    """name -> (list of per-seed run dicts, or a callable giving each question's runs) for the factor models."""
    O68, O70, O72 = "runs/orient68", "runs/orient70", "runs/orient72"
    T = {"ptf 100%": runs_of(O68 + "/train_ptf/s{s}_ptf.json")}
    for f in (30, 10, 0):
        T[f"ptf {f}%"] = runs_of(O72 + f"/f{f}/train_ptf/s{{s}}_ptf.json")
    T["aux 100%"] = runs_of(O70 + "/train_aux/s{s}_aux.json")
    for f in (30, 10, 0):
        T[f"aux {f}%"] = runs_of(O72 + f"/f{f}/train_aux/s{{s}}_aux.json")
    for f in (10, 0):
        T[f"mlp {f}%"] = runs_of(O72 + f"/f{f}/train_mlp/s{{s}}_mlp.json")
    half = {r["id"]: r["split"] for r in S61.rows61()}
    R28 = {(h, s): S72._load_run(S69.OUT / f"ptfh_{h}" / "train_ptf" / f"s{s}_ptf.json")
           for h, ss in S69.SEEDS_OF.items() for s in ss}
    T["ptfh (step 69)"] = (R28, half) if all(R28.values()) else None
    return T


def runs_for(entry, i):
    """the run dicts that score question i (ptfh: the other half's models)."""
    if isinstance(entry, tuple):
        R28, half = entry
        h = S69.other(half[i])
        return [r for (hh, s), r in R28.items() if hh == h]
    return entry


def cmd_report(args):
    S72.mac_copies()
    vs = {r["id"]: r for r in S61.rows61()}
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    opts = {it["id"]: it["options"] for it in S64.test_items()}
    jb = S68.facing_file()["facing"]
    persons = [i for i in D if i in jb]
    T = model_table()
    miss = [k for k, v in T.items() if v is None]

    def verdict(dv, lo):
        if miss:
            return "PRELIMINARY"
        return "SUPPORTED" if (dv >= THR and lo > 0) else ("NOT SUPPORTED" if dv <= 0 else "AMBIGUOUS (not rescued)")

    def paired(a, b):
        L = [i for i in a if i in b]
        dd = [a[i] - b[i] for i in L]
        lo, hi = S58.boot(dd)
        return 100 * sum(dd) / len(dd), lo, hi, len(L)

    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731

    def curves(entry, combine):
        """policy -> budget -> {question: correctness averaged over that question's runs}."""
        per_run = {}                                   # id(run) -> policy -> budget -> {question: 0/1 or expectation}
        runs = {id(r): r for i in persons for r in runs_for(entry, i)}
        for rid, R in runs.items():
            X = R["items"]
            fn = S72._comb_fn(R["comb"]) if combine == "mlp" else S64.compose_py
            qs = [i for i in persons if f"dx_{i}" in X and "face_p" in X[f"dx_{i}"]
                  and any(r is R for r in runs_for(entry, i))]
            own, exp, su, sa = {}, {}, {}, {}
            for i in qs:
                x = X[f"dx_{i}"]
                o = opts[f"dx_{i}"]
                po = S64.readout(fn(x["face_p"], x["bear_p"]), o)
                own[i] = float(am(po) == x["answer"])
                exp[i] = float(am(S64.readout(fn(S64.soft(jb[i]), x["bear_p"]), o)) == x["answer"])
                su[i], sa[i] = ent(x["face_p"]), ent(po)
            pol = {}
            for name, score in (("U", su), ("A", sa)):
                order = sorted(qs, key=lambda i: (-score[i], i))
                pol[name] = {}
                for b in BUDGETS:
                    k = round(b / 100 * len(qs))
                    chosen = set(order[:k])
                    pol[name][b] = {i: exp[i] if i in chosen else own[i] for i in qs}
            pol["R"] = {b: {i: (1 - b / 100) * own[i] + b / 100 * exp[i] for i in qs} for b in BUDGETS}
            per_run[rid] = pol
        out = {}
        for p in ("U", "A", "R"):
            out[p] = {}
            for b in BUDGETS:
                d = {}
                for i in persons:
                    v = [per_run[id(r)][p][b][i] for r in runs_for(entry, i) if i in per_run[id(r)][p][b]]
                    if v:
                        d[i] = sum(v) / len(v)
                out[p][b] = d
        return out

    lines = ["# Step 73: selective facing intervention and hybrid readout (CPU only)", ""]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing runs {miss}", ""]
    lines += [f"Questions with an expert facing: {len(persons)} persons. Budget = share of them sent to the expert.", "",
              "| model | combine | policy | " + " | ".join(f"{b}%" for b in BUDGETS) + " | gain recovered at 25% |",
              "|---|---|---|" + "---|" * len(BUDGETS) + "---|"]
    C = {}
    for name in ("ptf 100%", "ptf 30%", "ptf 10%", "ptf 0%", "ptfh (step 69)", "aux 100%", "aux 30%", "aux 10%",
                 "mlp 10%", "mlp 0%"):
        if T.get(name) is None:
            continue
        for combine in (("mlp", "exact") if name.startswith("mlp") else ("exact",)):
            cv = curves(T[name], combine)
            C[(name, combine)] = cv
            own, full = pct(cv["U"][0]), pct(cv["U"][100])
            for p in ("U", "A", "R"):
                rec = ""
                if p == "U" and abs(full - own) >= 1:
                    rec = f"{100 * (pct(cv['U'][B_TEST]) - own) / (full - own):.0f}%"
                lines.append(f"| {name} | {combine} | {p} | " + " | ".join(f"{pct(cv[p][b]):.1f}" for b in BUDGETS)
                             + f" | {rec} |")
    lines.append("")
    key = ("ptf 0%", "exact")
    if key in C:
        r = paired(C[key]["U"][B_TEST], C[key]["R"][B_TEST])
        lines.append(f"H1 (primary) ptf at 0% facing labels, budget {B_TEST}%: acc(U) - acc(R) = {r[0]:+.1f} (95% CI "
                     f"{r[1]:+.1f} to {r[2]:+.1f}, n {r[3]} persons) -> {verdict(r[0], r[1])}")
        r = paired(C[key]["U"][B_TEST], C[key]["A"][B_TEST])
        lines.append(f"H2 same model and budget: acc(U) - acc(A) = {r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, "
                     f"n {r[3]} persons) -> {verdict(r[0], r[1])}")
    else:
        lines += ["H1: missing", "H2: missing"]

    # ---- H3: hybrid readout in the aux models, on all 669 questions
    def aux_scores(name):
        Rs = T.get(name)
        if Rs is None:
            return None
        S = {h: {} for h in ("direct", "composition", "hybrid", "letters x hybrid", "letters x direct")}
        for i in D:
            v = {h: [] for h in S}
            for R in Rs:
                x = R["items"].get(f"dx_{i}")
                if not x or "readout_comp" not in x:
                    continue
                d, c, L = x["readout"], x["readout_comp"], x["probs"]
                hy = [a * b for a, b in zip(d, c)]
                v["direct"].append(float(am(d) == x["answer"]))
                v["composition"].append(float(am(c) == x["answer"]))
                v["hybrid"].append(float(am(hy) == x["answer"]))
                v["letters x hybrid"].append(float(am([a * b for a, b in zip(L, hy)]) == x["answer"]))
                v["letters x direct"].append(float(am([a * b for a, b in zip(L, d)]) == x["answer"]))
            for h in S:
                if v[h]:
                    S[h][i] = sum(v[h]) / len(v[h])
        return S
    A = {n: aux_scores(n) for n in ("aux 100%", "aux 30%", "aux 10%", "aux 0%")}
    conds = ["aux 100%", "aux 30%", "aux 10%"]
    if all(A[n] for n in conds):
        Lq = [i for i in D if all(i in A[n]["hybrid"] for n in conds)]
        mh = {i: sum(A[n]["hybrid"][i] for n in conds) / 3 for i in Lq}
        md = {i: sum(A[n]["direct"][i] for n in conds) / 3 for i in Lq}
        r = paired(mh, md)
        lines.append(f"H3 hybrid readout (aux at 100 / 30 / 10%), hybrid - direct head = {r[0]:+.1f} (95% CI {r[1]:+.1f} "
                     f"to {r[2]:+.1f}, n {r[3]} questions) -> {verdict(r[0], r[1])}")
    else:
        lines.append("H3: missing")
    lines += ["", "Report-only, aux readouts on the 669 debiased direction questions:",
              "| aux model | direct head | exact composition | hybrid (direct x composition) | letters x hybrid | letters x direct |",
              "|---|---|---|---|---|---|"]
    for n, S in A.items():
        if S:
            lines.append(f"| {n} | " + " | ".join(f"{pct(S[h]):.1f}" for h in ("direct", "composition", "hybrid",
                                                                                 "letters x hybrid", "letters x direct")) + " |")

    # ---- facing calibration
    lines += ["", "Report-only, facing calibration: facing head within 45 deg of JointBDOE by facing-entropy quintile "
              "(1 = most certain), seeds pooled:"]
    for name in ("ptf 100%", "ptf 10%", "ptf 0%", "mlp 10%"):
        Rs = T.get(name)
        if not Rs:
            continue
        rows = []
        for R in Rs:
            X = R["items"]
            rows += [(ent(X[f"dx_{i}"]["face_p"]), S64.adist(S64.angle_of(X[f"dx_{i}"]["face_p"]), jb[i]) <= 45)
                     for i in persons if "face_p" in X.get(f"dx_{i}", {})]
        rows.sort(key=lambda t: t[0])
        q = len(rows) / 5
        cells = [100 * sum(ok for _, ok in rows[int(k * q):int((k + 1) * q)]) / max(1, len(rows[int(k * q):int((k + 1) * q)]))
                 for k in range(5)]
        lines.append(f"  {name}: " + " | ".join(f"Q{k + 1} {c:.1f}%" for k, c in enumerate(cells)))
    out = ROOT / "results" / "validation" / "selective_intervention.md"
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

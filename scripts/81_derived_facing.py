"""
Derived facing targets (PSD-Aux, PSD-PTF): the facing implied by the answer and the bearing label, added as an
explicit target; facing agreement with the human labels and the comparisons with PTF 0%.

Usage:  python scripts/81_derived_facing.py check                                         (CPU)
        python scripts/81_derived_facing.py train --cond {psd-aux,psd-ptf,aux0} --seed S [--smoke]   (GPU)
        python scripts/81_derived_facing.py report [--labels runs/human_facing/<labels>.json]   (CPU)
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient81"
LABELS = ROOT / "runs" / "human_facing" / "facing_labels_annotator_ddad3207171f.json"
LABELS_MD5 = "f444c5f54b195a495b96f0ed08dd4185"
CONDS = {"psd-aux": ("psd", "aux"), "psd-ptf": ("psd", "ptf"), "aux0": ("f0", "aux")}
SEEDS = (0, 1)
THR, NI_MARGIN = 5.0, 2.0
IMPLIED_MAX = 15.0


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S75 = _load("s75_81", "75_readout_position.py")
S74, S72 = S75.S74, S75.S72
S68, S64, S61, S58 = S75.S68, S75.S64, S75.S61, S75.S58
K, BIN = S64.K, S64.BIN


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ rows
def psd_rows(smoke=False):
    """step 68's rows (step 68: data_jb + JointBDOE factors) with every factor-labelled direction row's facing label
    replaced by the facing implied by its bearing label and its answer option, phi_hat = theta_cam - D8(answer), and its
    answer-frame label by D8(answer) (step 72's withheld rows' answer-frame label). Rows without factors: unchanged."""
    out = []
    for r in S68.frame_rows(smoke):
        if r["phi"] is None:
            out.append(r)
            continue
        d8 = S72.option_direction(r)
        out.append(dict(r, phi=(r["theta_cam"] - d8) % 360, theta_rel=d8))
    return out


def rows_of(cond, smoke=False):
    return psd_rows(smoke) if CONDS[cond][0] == "psd" else S72.frac_rows(0, smoke)


def implied_stats(base, psd):
    """agreement of the implied facing with JointBDOE's on the factor-labelled rows."""
    err, same = [], 0
    for a, b in zip(psd, base):
        if b["phi"] is None:
            continue
        err.append(S64.adist(a["phi"], b["phi"]))
        same += round(a["phi"] / BIN) % K == round(b["phi"] / BIN) % K
    err.sort()
    n = len(err)
    return {"n": n, "max": err[-1], "median": err[n // 2], "within15": 100 * sum(e <= IMPLIED_MAX + 1e-6 for e in err) / n,
            "within7.5": 100 * sum(e <= 7.5 for e in err) / n, "same_bin": 100 * same / n}


# -------------------------------------------------------------------------------------------------------- commands
def cmd_check(args):
    S72.gate_data()
    PR = S75.load_probes()
    src = inspect.getsource(S64.cmd_train)
    for needle in ('elif arm == "aux" and it["phi"] is not None', 'elif arm in ("ptf", "pfx", "ent"):',
                   'it["phi"] is None and it["theta_cam"] is not None', 'getattr(args, "post", None)'):
        assert needle in src, f"GATE FAILED: step 64 lacks the code path this step needs ({needle})"
    base, psd, f0 = S68.frame_rows(False), psd_rows(False), S72.frac_rows(0)
    assert len(psd) == len(base) == len(f0), "GATE FAILED: row counts differ"
    assert psd == psd_rows(False), "GATE FAILED: the rows must be deterministic"
    n_fac = 0
    for a, b, c in zip(psd, base, f0):
        for k in ("id", "image", "question", "options", "answer", "task", "theta_cam"):
            assert a[k] == b[k] == c[k], f"GATE FAILED: {k} changed on {b['id']}"
        if b["phi"] is None:
            assert a == b == c, f"GATE FAILED: a row without factors changed ({b['id']})"
            continue
        n_fac += 1
        assert b["theta_cam"] is not None, f"GATE FAILED: facing without bearing on {b['id']}"
        d8 = S72.option_direction(b)
        assert a["theta_rel"] == d8 == c["theta_rel"] and d8 % 45 == 0, f"GATE FAILED: answer-frame label on {b['id']}"
        assert c["phi"] is None, "GATE FAILED: step 72's 0% rows must have no facing label"
        assert S64.adist(a["phi"], (b["theta_cam"] - d8) % 360) < 1e-9, f"GATE FAILED: implied facing on {b['id']}"
        # what the composition sees: the implied facing composed with the bearing label gives the answer direction
        assert S64.adist((a["theta_cam"] - a["phi"]) % 360, a["theta_rel"]) < 1e-9
    st = implied_stats(base, psd)
    print(f"rows {len(psd)}; factor-labelled direction rows {n_fac} (facing label = implied facing on all of them); "
          f"rows without factors unchanged {len(psd) - n_fac}")
    print(f"implied facing vs JointBDOE: max {st['max']:.2f} deg, median {st['median']:.2f}, within 15 deg {st['within15']:.1f}%, "
          f"within 7.5 deg {st['within7.5']:.1f}%, same 16-bin bin {st['same_bin']:.1f}%")
    assert st["within15"] == 100.0, "GATE FAILED: an implied facing is more than 15 deg from JointBDOE's (step 60's filter?)"
    lab = Counter(round(r["phi"] / 45) * 45 % 360 for r in psd if r["phi"] is not None)
    print("implied facing labels (nearest 45): " + ", ".join(f"{a}: {c}" for a, c in sorted(lab.items())))
    print(f"probe set: {len(PR['items'])} questions over {len(PR['persons'])} persons")
    print("check ok")


def make_post(cond):
    p75 = S75.make_post(cond)

    def post(ctx):
        out = p75(ctx)
        adir = Path(out["adapter"])
        json.dump({"step": 81, "cond": cond, "arm": ctx["arm"], "seed": ctx["seed"], "smoke": ctx["smoke"],
                   "rows": ("implied facing (theta_cam - D8(answer)) as the facing label; D8(answer) as the answer-frame "
                            "label" if CONDS[cond][0] == "psd" else "step 72's 0% rows (facing withheld)")},
                  open(adir / "config81.json", "w"), indent=1)
        out["cond"] = cond
        return out
    return post


def cmd_train(args):
    S72.gate_data()
    S75.load_probes()
    sub, arm = CONDS[args.cond]
    S64.OUT = OUT / sub
    S64.train_rows = lambda smoke=False: rows_of(args.cond, smoke)
    S64.cmd_train(argparse.Namespace(arm=arm, seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4,
                                     post=make_post(args.cond)))


# ------------------------------------------------------------------------------------------------------ report
def human_labels(path, P):
    lab = Path(path) if path else LABELS
    if not lab.exists():
        return lab, {}
    assert path or md5(lab) == LABELS_MD5, f"GATE FAILED: {lab} is not step 74's primary label file"
    _, first, _ = S74.load_labels(lab)
    return lab, {i: S74.KEY_ANGLE[L["key"]] for i, L in first.items() if i in P and S74.KEY_ANGLE[L["key"]] is not None}


def body_blind_star(P, HUM):
    """step 74's B*: the body-blind policy (fitted on training rows) with the highest agreement with the human labels;
    per-person agreement dict and its name."""
    tr = S72.train_factor_rows()
    cats = sorted({c for *_, c in tr if c}, key=len, reverse=True)
    tcat = {i: next((c for c in cats if re.search(r"\b" + re.escape(c) + r"s?\b", P[i]["tgt"].lower())), None) for i in P}
    best = None
    for name, pol in S72.fit_baselines(tr).items():
        a = {i: float(S64.adist(pol(P[i]["tb"], tcat[i]), HUM[i]) <= 45) for i in HUM}
        if best is None or sum(a.values()) > sum(best[1].values()):
            best = (name, a)
    return best


class Runs:
    """per-person / per-question aggregation over the seeds of named runs (steps 75 / 80 conventions)."""

    def __init__(self, R, persons, D):
        self.R, self.persons, self.D = R, persons, D

    def have(self, name, seeds=SEEDS):
        return [self.R[(name, s)] for s in seeds if self.R.get((name, s))]

    def facing(self, name, ref, seeds=SEEDS):
        o = {}
        for i in self.persons:
            if i not in ref:
                continue
            v = [float(S64.adist(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]), ref[i]) <= 45)
                 for Rr in self.have(name, seeds) if "face_p" in Rr["items"].get(f"dx_{i}", {})]
            if v:
                o[i] = sum(v) / len(v)
        return o

    def bearing(self, name, ref, seeds=SEEDS):
        o = {}
        for i in self.persons:
            v = [float(S64.adist(S64.angle_of(Rr["items"][f"dx_{i}"]["bear_p"]), ref[i]) <= 45)
                 for Rr in self.have(name, seeds) if "bear_p" in Rr["items"].get(f"dx_{i}", {})]
            if v:
                o[i] = sum(v) / len(v)
        return o

    def qa(self, name, how="readout", seeds=SEEDS):
        am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
        o = {}
        for i in self.D:
            v = []
            for Rr in self.have(name, seeds):
                x = Rr["items"].get(f"dx_{i}")
                if x:
                    v.append(float((am(x["readout"]) if how == "readout" else am(x["probs"]) if how == "letters"
                                    else x["fused_pred"]) == x["answer"]))
            if v:
                o[i] = sum(v) / len(v)
        return o


def paired(a, b):
    L = [i for i in a if i in b]
    if not L:
        return None
    dd = [a[i] - b[i] for i in L]
    lo, hi = S58.boot(dd)
    return 100 * sum(dd) / len(dd), lo, hi, len(L)


def pct(d):
    return 100 * sum(d.values()) / max(1, len(d))


def fmt(r):
    return f"{r[0]:+.1f} points (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]})" if r else "-"


def category(r, missing):
    if r is None:
        return "INCOMPLETE"
    if missing:
        return "PRELIMINARY"
    d, lo, hi, _ = r
    if d >= THR and lo > 0:
        return "HIGHER"
    if d <= -THR and hi < 0:
        return "LOWER"
    if lo > -THR and hi < THR:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def noninf(r, missing):
    if r is None:
        return "INCOMPLETE"
    if missing:
        return "PRELIMINARY"
    return "NON-INFERIOR" if r[1] > -NI_MARGIN else ("INFERIOR" if r[2] < -NI_MARGIN else "INCONCLUSIVE")


def cmd_report(args):
    S72.mac_copies()
    PR = S75.load_probes()
    vs, P = S74.context()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    run = S75._run
    R = {}
    for cond, (sub, arm) in CONDS.items():
        for s in SEEDS:
            R[(cond, s)] = run(OUT / sub / f"train_{arm}" / f"s{s}_{arm}.json")
    for s in SEEDS:
        R[("ptf 0% (r32)", s)] = run(S75.OUT / "f0" / "train_ptf" / f"s{s}_ptf.json")
        R[("ptf 100% (r32)", s)] = run(S75.OUT / "f100" / "train_ptf" / f"s{s}_ptf.json")
        R[("aux 100% (r29a)", s)] = run(S72.O70 / "train_aux" / f"s{s}_aux.json")
    for s in (0, 1, 2):
        for arm in ("ptf", "aux", "mlp"):
            R[(f"{arm} 0% (r30)", s)] = run(S72.OUT / "f0" / f"train_{arm}" / f"s{s}_{arm}.json")
    X = Runs(R, persons, D)
    jb = {i: P[i]["jb"] for i in P}
    tb = {i: P[i]["tb"] for i in P}
    lab, HUM = human_labels(args.labels, P)
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    lines = ["# Step 81: derived facing targets (PSD-Aux, PSD-PTF)", ""]
    need = [(c, s) for c in ("psd-aux", "psd-ptf", "ptf 0% (r32)") for s in SEEDS]
    miss = [k for k in need if R.get(k) is None]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing {miss}", ""]
    base, psd = S68.frame_rows(False), psd_rows(False)
    st = implied_stats(base, psd)
    lines += [f"Implied facing (theta_cam - D8(answer)) vs JointBDOE on the {st['n']} training rows: max {st['max']:.1f} deg, "
              f"median {st['median']:.1f}, within 15 deg {st['within15']:.1f}%, same 16-bin bin {st['same_bin']:.1f}%",
              f"Human labels: {lab.name} ({len(HUM)} persons); JointBDOE: {len(persons)} persons; QA: {len(D)} questions", ""]
    m1 = [k for k in need if k[0] in ("psd-aux", "ptf 0% (r32)") and R.get(k) is None]
    m2 = [k for k in need if k[0] in ("psd-ptf", "ptf 0% (r32)") and R.get(k) is None]
    read1 = {"HIGHER": "EXPLICIT BETTER", "LOWER": "TRANSFORM BETTER"}
    if HUM and X.have("psd-aux") and X.have("ptf 0% (r32)"):
        r = paired(X.facing("psd-aux", HUM), X.facing("ptf 0% (r32)", HUM))
        c = category(r, m1)
        lines.append(f"S1 (primary) facing within 45 of the human label, psd-aux - ptf 0%: {fmt(r)} -> {read1.get(c, c)}")
    else:
        lines.append("S1: INCOMPLETE (runs or human labels missing)")
    if HUM and X.have("psd-ptf") and X.have("ptf 0% (r32)"):
        r = paired(X.facing("psd-ptf", HUM), X.facing("ptf 0% (r32)", HUM))
        c = category(r, m2)
        lines.append(f"S2 facing within 45 of the human label, psd-ptf - ptf 0%: {fmt(r)} -> " +
                     {"HIGHER": "HIGHER (ptf 0% leaves implied facing information unused)"}.get(c, c))
    else:
        lines.append("S2: INCOMPLETE")
    for name, mm in (("psd-aux", m1), ("psd-ptf", m2)):
        if X.have(name) and X.have("ptf 0% (r32)"):
            r = paired(X.qa(name), X.qa("ptf 0% (r32)"))
            lines.append(f"S3 QA (readout, {len(D)}), {name} - ptf 0%: {r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]}) "
                         f"-> {noninf(r, mm)}; CI excludes 0: {'yes' if r[1] > 0 or r[2] < 0 else 'no'}")
    if X.have("psd-aux") and X.have("ptf 0% (r32)"):
        r = paired(X.facing("psd-aux", jb), X.facing("ptf 0% (r32)", jb))
        c = category(r, m1)
        lines.append(f"S4 facing within 45 of JointBDOE, psd-aux - ptf 0%: {fmt(r)} -> {read1.get(c, c)}")
    # ---------------------------------------------------------------- report-only
    lines += ["", "Report-only:", "", "| run | seeds | QA letters | QA readout | QA fused | facing vs JointBDOE | facing vs human | "
              "facing vs human per seed | bearing vs Depth Pro | facing argmax = 'facing the camera' (180) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    names = ["psd-aux", "psd-ptf", "aux0", "ptf 0% (r32)", "ptf 100% (r32)", "aux 100% (r29a)", "ptf 0% (r30)",
             "aux 0% (r30)", "mlp 0% (r30)"]
    seeds_of = lambda n: (0, 1, 2) if n.endswith("(r30)") else SEEDS  # noqa: E731
    for n in names:
        ss = seeds_of(n)
        Rs = X.have(n, ss)
        if not Rs:
            continue
        got = [s for s in ss if R.get((n, s))]
        per = " / ".join(f"{pct(X.facing(n, HUM, (s,))):.1f}" for s in got) if HUM else "-"
        cam = []
        for Rr in Rs:
            v = [S64.adist(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]), 180) < BIN / 2 for i in persons
                 if "face_p" in Rr["items"].get(f"dx_{i}", {})]
            cam.append(f"{100 * sum(v) / max(1, len(v)):.0f}%")
        lines.append(f"| {n} | {','.join(map(str, got))} | {pct(X.qa(n, 'letters', ss)):.1f} | {pct(X.qa(n, seeds=ss)):.1f} | "
                     f"{pct(X.qa(n, 'fused', ss)):.1f} | {pct(X.facing(n, jb, ss)):.1f} | "
                     f"{pct(X.facing(n, HUM, ss)):.1f} | {per} | {pct(X.bearing(n, tb, ss)):.1f} | {' / '.join(cam)} |"
                     if HUM else
                     f"| {n} | {','.join(map(str, got))} | {pct(X.qa(n, 'letters', ss)):.1f} | {pct(X.qa(n, seeds=ss)):.1f} | "
                     f"{pct(X.qa(n, 'fused', ss)):.1f} | {pct(X.facing(n, jb, ss)):.1f} | - | - | "
                     f"{pct(X.bearing(n, tb, ss)):.1f} | {' / '.join(cam)} |")
    if HUM:
        bname, bagree = body_blind_star(P, HUM)
        lines.append(f"\nB* (step 74) = '{bname}': {pct(bagree):.1f}% within 45 of the human label")
        for n in ("psd-aux", "psd-ptf", "ptf 0% (r32)"):
            if X.have(n):
                lines.append(f"{n} - B*: {fmt(paired(X.facing(n, HUM), bagree))}")
        # agreement per human-label direction: more than the 'facing the camera' prior?
        dirs = sorted(set(HUM.values()))
        lines += ["", "Facing within 45 of the human label, by the human label's direction (persons per direction in "
                  "brackets):", "", "| run | " + " | ".join(f"{d} ({sum(v == d for v in HUM.values())})" for d in dirs) + " |",
                  "|---|" + "---|" * len(dirs)]
        for n in names:
            ss = seeds_of(n)
            if not X.have(n, ss):
                continue
            f = X.facing(n, HUM, ss)
            cells = []
            for d in dirs:
                L = [f[i] for i in f if HUM[i] == d]
                cells.append(f"{100 * sum(L) / max(1, len(L)):.0f}")
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("| always 'facing the camera' (180) | " + " | ".join(
            f"{100 * float(S64.adist(180, d) <= 45):.0f}" for d in dirs) + " |")
        # histograms of the facing argmax
        lines += ["", "Facing argmax (nearest 45) over the human-labelled persons, per seed; human labels first:", "",
                  "human: " + ", ".join(f"{a}: {c}" for a, c in sorted(Counter(HUM.values()).items()))]
        for n in ("psd-aux", "psd-ptf", "aux0", "ptf 0% (r32)"):
            for s in SEEDS:
                Rr = R.get((n, s))
                if not Rr:
                    continue
                h = Counter(round(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]) / 45) * 45 % 360 for i in HUM
                            if "face_p" in Rr["items"].get(f"dx_{i}", {}))
                lines.append(f"{n} seed {s}: " + ", ".join(f"{a}: {c}" for a, c in sorted(h.items())))
        lines.append("")
        for a_, b_ in (("psd-aux", "aux 100% (r29a)"), ("psd-ptf", "ptf 100% (r32)"), ("aux0", "aux 0% (r30)")):
            if X.have(a_) and X.have(b_):
                lines.append(f"{a_} - {b_}, facing within 45 of the human label: {fmt(paired(X.facing(a_, HUM), X.facing(b_, HUM)))}")
    if X.have("aux0") and X.have("aux 0% (r30)"):
        for s in SEEDS:
            a_, b_ = R.get(("aux0", s)), R.get(("aux 0% (r30)", s))
            if a_ and b_:
                qa_a = sum(am(a_["items"][f"dx_{i}"]["readout"]) == a_["items"][f"dx_{i}"]["answer"] for i in D) / len(D)
                qa_b = sum(am(b_["items"][f"dx_{i}"]["readout"]) == b_["items"][f"dx_{i}"]["answer"] for i in D) / len(D)
                same = sum(am(a_["items"][f"dx_{i}"]["readout"]) == am(b_["items"][f"dx_{i}"]["readout"]) for i in D) / len(D)
                lines.append(f"Reproduction aux 0% seed {s}: QA readout rerun {100 * qa_a:.1f} vs step 72 {100 * qa_b:.1f}; "
                             f"same readout answer on {100 * same:.1f}% of questions")
    for cond in CONDS:
        for s in SEEDS:
            Rr = R.get((cond, s))
            if Rr and Rr["d"].get("log"):
                lg = Rr["d"]["log"][-1]
                lines.append(f"{cond} seed {s}: training head accuracy within 22.5 deg {lg.get('train_acc_within_22.5')}; "
                             f"letters loss {lg.get('loss_letters', float('nan')):.3f}")
    # linear probes (post-hoc, step 75's protocol)
    for cond in CONDS:
        Ls = [Rr["lp"] for Rr in X.have(cond) if Rr.get("lp")]
        if not Ls:
            continue
        cells = []
        for tokn in ("clause", "question"):
            o = {}
            for i in persons:
                v = [float(S64.adist(S64.angle_of(L[tokn]["test"][i]), jb[i]) <= 45) for L in Ls if i in L[tokn]["test"]]
                if v:
                    o[i] = sum(v) / len(v)
            cells.append(f"{tokn} token vs JointBDOE {pct(o):.1f}%")
        lines.append(f"Linear probe, {cond}: " + "; ".join(cells))
    out = ROOT / "results" / "validation" / "pseudo_facing.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("train")
    p.add_argument("--cond", choices=tuple(CONDS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--labels")
    args = ap.parse_args()
    {"check": cmd_check, "train": cmd_train, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

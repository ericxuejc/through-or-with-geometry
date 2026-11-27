"""
Aux configuration: factor heads and losses next to a direct answer head, read directly or through the exact
composition (Aux + exact), and the nested comparisons with Direct and PTF.

Usage:  python scripts/70_aux_readout.py check                       (CPU)
        python scripts/70_aux_readout.py aux --seed S [--smoke]      (GPU, ~75 min)
        python scripts/70_aux_readout.py report                      (pure Python; on CPU, with step 68's runs)
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient70"
DATA_JB_MD5 = "682d1220916ab60977062bab9eb8f36a"
FAC_JB_MD5 = "1a4723cc663e585747167da46a2702e5"
SEEDS = (0, 1)
READER_SEED = {"train": 0, "test": 1}          # step 68's JointBDOE readers (step 68), one per human half
THR = 2.0


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S68 = _load("s68_70", "68_teacher_factors.py")
S64, S61, S58 = S68.S64, S68.S61, S68.S58


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def other(h):
    return "test" if h == "train" else "train"


def gate_data():
    assert md5(S68.DATA_JB) == DATA_JB_MD5, "GATE FAILED: runs/orient68/data_jb.jsonl is not step 68's data"
    assert md5(S68.fac_jb_path(False)) == FAC_JB_MD5, "GATE FAILED: runs/orient68/factors_jb.jsonl is not step 68's"


# ---------------------------------------------------------------------------------------------------- commands
def cmd_check(args):
    gate_data()
    src = inspect.getsource(S64.cmd_train)
    for needle in ('arm == "aux" and it["phi"] is not None', '"readout_comp_pred"', '"aux": ["face", "bear", "rel"]'):
        assert needle in src, f"GATE FAILED: step 64 lacks the aux arm ({needle})"
    one = lambda k: [1.0 if j == k else 0.0 for j in range(S64.K)]  # noqa: E731
    pr = S64.compose_py(one(2), one(6))                 # facing 45 deg, bearing 135 deg -> answer frame 90 deg
    assert max(range(S64.K), key=lambda k: pr[k]) == 4, "exact transform sanity check failed"
    rows = S68.frame_rows(False)                         # step 68's gate: factors for >= 95% of the direction rows
    D = [r for r in rows if r["task"] == "direction"]
    print(f"data_jb rows {len(rows)}; direction rows with factor labels {sum(r['phi'] is not None for r in D)} of {len(D)} "
          f"(as in step 68, rows without factors get no head losses in any arm)")
    for arm in ("ptf", "direct"):
        for s in SEEDS:
            R = _items(S68.OUT / f"train_{arm}" / f"s{s}_{arm}.json")
            if R is None:
                print(f"step 68 {arm} seed {s}: not on this machine (needed only by the report)")
                continue
            dx = [x for x in R.values() if x["task"] == "dx_direction"]
            need = ("readout", "face_p", "bear_p") if arm == "ptf" else ("readout",)
            have = sum(all(k in x for k in need) for x in dx)
            print(f"step 68 {arm} seed {s}: {have} of {len(dx)} debiased direction records with {need}" +
                  ("" if have == len(dx) else "  WARNING: the report needs all of them"))
    print("check ok")


def cmd_aux(args):
    gate_data()
    S64.OUT = OUT
    S64.train_rows = S68.frame_rows
    S64.cmd_train(argparse.Namespace(arm="aux", seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4))


# ------------------------------------------------------------------------------------------------------ report
def _items(path):
    if not path.exists():
        return None
    d = json.load(open(path))
    return None if d.get("smoke") else {x["id"]: x for x in d["after"]}


def cmd_report(args):
    vs = {r["id"]: r for r in S61.rows61()}
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    half = {i: vs[i]["split"] for i in vs}
    O68 = S68.OUT
    runs = {}
    for s in SEEDS:
        runs[("aux", s)] = _items(OUT / "train_aux" / f"s{s}_aux.json")
        runs[("ptf", s)] = _items(O68 / "train_ptf" / f"s{s}_ptf.json")
        runs[("direct", s)] = _items(O68 / "train_direct" / f"s{s}_direct.json")
    reader = {h: _items(O68 / f"reader_{h}" / f"s{READER_SEED[h]}_text.json") for h in READER_SEED}
    miss = [k for k, v in runs.items() if v is None]
    complete = not miss
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    L = lambda p: [math.log(max(x, 1e-9)) for x in p]  # noqa: E731
    field = {"letters": "probs", "readout": "readout", "comp": "readout_comp"}

    def ok(rec, how):
        if how == "fused":
            return float(rec["fused_correct"])
        return float(am(rec[field[how]]) == rec["answer"])

    def acc(model, how, s=None):
        """question -> correctness (one seed) or mean correctness over the available seeds."""
        o = {}
        for i in D:
            v = [ok(runs[(model, t)][f"dx_{i}"], how) for t in (SEEDS if s is None else (s,))
                 if runs[(model, t)] and f"dx_{i}" in runs[(model, t)]]
            if v:
                o[i] = sum(v) / len(v)
        return o
    pct = lambda d, Ls: 100 * sum(d[i] for i in Ls) / max(1, len(Ls))  # noqa: E731
    M = {"A": acc("aux", "letters"), "A'": acc("aux", "readout"), "B": acc("aux", "comp"), "C": acc("ptf", "letters"),
         "D": acc("ptf", "readout"), "Cd": acc("direct", "letters"), "Dd": acc("direct", "readout")}
    lines = ["# Step 70: the auxiliary-supervision control", ""]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing runs {miss}", ""]
    lines += ["| model (debiased P-Rel direction, seeds 0 + 1) | letters | direct head readout | exact composition |",
              "|---|---|---|---|"]
    def cell(k):
        if not M[k]:
            return "-"
        n = "" if len(M[k]) == len(D) else f", n {len(M[k])}"
        return f"{pct(M[k], list(M[k])):.1f} ({k}{n})"
    cA, cAp, cB, cC, cD, cCd, cDd = (cell(k) for k in ("A", "A'", "B", "C", "D", "Cd", "Dd"))
    lines += [f"| aux (this step) | {cA} | {cAp} | {cB} |",
              f"| ptf (step 68) | {cC} | - | {cD} |",
              f"| direct (step 68) | {cCd} | {cDd} | - |", ""]

    def verdict(g, lo):
        if not complete:
            return "PRELIMINARY"
        return "HELPS" if (g >= THR and lo > 0) else ("NO" if g <= 0 else "AMBIGUOUS (not rescued)")
    res = {}
    for q, a, b, words in (("Q1 (primary) D - A'", "D", "A'", "the factorised student beyond auxiliary factor supervision"),
                           ("Q2 B - A'", "B", "A'", "the exact transform at test time, training fixed"),
                           ("Q3 D - B", "D", "B", "training the factor heads through the transform, readout fixed"),
                           ("Q4 A' - Dd", "A'", "Dd", "auxiliary factor supervision for a direct head")):
        Ls = [i for i in D if i in M[a] and i in M[b]]
        if not Ls:
            lines.append(f"{q}: missing")
            continue
        g = pct(M[a], Ls) - pct(M[b], Ls)
        lo, hi = S58.boot([M[a][i] - M[b][i] for i in Ls])
        res[q.split()[0]] = g
        lines.append(f"{q} = {g:+.1f} (95% CI {lo:+.1f} to {hi:+.1f}, n {len(Ls)}): {words} -> {verdict(g, lo)}")
    if all(k in res for k in ("Q1", "Q4")) and all(len(M[k]) for k in ("A'", "B", "D")):
        b_mid = min(pct(M["A'"], D), pct(M["D"], D)) <= pct(M["B"], D) <= max(pct(M["A'"], D), pct(M["D"], D))
        lines += ["", "Predictions written before running: Q1 HELPS -> " + ("met" if res["Q1"] >= THR else "not met") +
                  "; |Q4| < 2 -> " + ("met" if abs(res["Q4"]) < 2 else "not met") +
                  "; B between A' and D -> " + ("met" if b_mid else "not met")]
    lines += ["", "Report-only:"]
    Ls = [i for i in D if all(i in M[k] for k in ("A", "B", "C", "D"))]
    if Ls:
        dd = [(M["D"][i] - M["C"][i]) - (M["B"][i] - M["A"][i]) for i in Ls]
        lo, hi = S58.boot(dd)
        lines.append(f"  interaction (D - C) - (B - A) = {100 * sum(dd) / len(dd):+.1f} (95% CI {lo:+.1f} to {hi:+.1f}, "
                     f"n {len(Ls)}): composition gain over letters, ptf training vs aux training")
    for model in ("aux", "ptf", "direct"):
        f = acc(model, "fused")
        if f:
            lines.append(f"  {model} fused (letters x its own readout): {pct(f, list(f)):.1f} (n {len(f)})")
    jb = S68.facing_file()["facing"]
    cache = S68.S67.context()[0]

    def depth_bearing(i):
        p = cache.get(f"parse|{i}")
        if not p:
            return None
        ref, tgt = S58.strip_article(p["ref"]), S58.strip_article(p["tgt"])
        a_, b_ = cache.get(f"pos|{vs[i]['file']}|{ref}"), cache.get(f"pos|{vs[i]['file']}|{tgt}")
        return None if not (a_ and b_) else math.degrees(math.atan2(b_["x"] - a_["x"], b_["z"] - a_["z"])) % 360
    per = [i for i in D if i in jb]
    tb = {i: depth_bearing(i) for i in per}
    bins = ((0, 22.5, "<= 22.5"), (22.5, 45, "22.5-45"), (45, 181, "> 45"))
    for model in ("aux", "ptf"):
        for s in SEEDS:
            R = runs[(model, s)]
            if not R:
                continue
            X = {i: R[f"dx_{i}"] for i in per if f"dx_{i}" in R and "face_p" in R[f"dx_{i}"]}
            fe = {i: S64.adist(S64.angle_of(x["face_p"]), jb[i]) for i, x in X.items()}
            be = [S64.adist(S64.angle_of(x["bear_p"]), tb[i]) <= 45 for i, x in X.items() if tb[i] is not None]
            lines.append(f"  {model} seed {s} factor heads on {len(X)} person references: facing within 22.5 / 45 deg of "
                         f"JointBDOE {100 * sum(v <= 22.5 for v in fe.values()) / max(1, len(fe)):.1f} / "
                         f"{100 * sum(v <= 45 for v in fe.values()) / max(1, len(fe)):.1f}% | bearing within 45 deg of "
                         f"Depth Pro {100 * sum(be) / max(1, len(be)):.1f}%")
            how = (("B", "comp"), ("A'", "readout")) if model == "aux" else (("D", "readout"),)
            parts = []
            for lo_, hi_, tag in bins:
                ids = [i for i, v in fe.items() if (v <= hi_ if lo_ == 0 else lo_ < v <= hi_)]
                parts.append(f"{tag}: n {len(ids)}, " + ", ".join(
                    f"{k} {100 * sum(ok(X[i], h) for i in ids) / max(1, len(ids)):.1f}" for k, h in how))
            lines.append("    by the facing head's error vs JointBDOE: " + " | ".join(parts))
    if all(reader.values()):
        def rd(i):
            return reader[other(half[i])].get(i)
        for k, model, how in (("D", "ptf", "readout"), ("B", "aux", "comp"), ("A'", "aux", "readout"),
                              ("Dd", "direct", "readout")):
            for s in SEEDS:
                R = runs[(model, s)]
                if not R:
                    continue
                Ls = [i for i in D if rd(i) is not None and f"dx_{i}" in R]
                assert all(rd(i)["answer"] == R[f"dx_{i}"]["answer"] for i in Ls), "reader and student option orders differ"
                a = {i: float(am(rd(i)["probs"]) == rd(i)["answer"]) for i in Ls}
                b = {i: ok(R[f"dx_{i}"], how) for i in Ls}
                n = len(Ls)
                both = sum((1 - a[i]) * (1 - b[i]) for i in Ls) / n
                exp_ = (1 - sum(a.values()) / n) * (1 - sum(b.values()) / n)
                rw = [i for i in Ls if not a[i]]
                prob = {i: (R[f"dx_{i}"][field[how]]) for i in Ls}
                poe = {i: float(am([x + y for x, y in zip(L(rd(i)["probs"]), L(prob[i]))]) == rd(i)["answer"]) for i in Ls}
                fix = int(sum(poe[i] and not a[i] for i in Ls))
                brk = int(sum(a[i] and not poe[i] for i in Ls))
                lines.append(f"  reader x {k} ({model} seed {s}): both wrong {100 * both:.1f}% (independent: {100 * exp_:.1f}%)"
                             f" | right when the reader is wrong {100 * sum(b[i] for i in rw) / max(1, len(rw)):.1f}% | "
                             f"product of experts {100 * sum(poe.values()) / n:.1f} (fixes {fix}, breaks {brk}; n {n})")
    out = ROOT / "results" / "validation" / "aux_readout.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("aux")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    sub.add_parser("report")
    args = ap.parse_args()
    {"check": cmd_check, "aux": cmd_aux, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

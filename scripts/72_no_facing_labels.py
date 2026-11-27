"""
Configurations without explicit facing supervision (PTF 0%, Aux 0%, MLP 0%) and with reduced facing labels.

Usage:  python scripts/72_no_facing_labels.py check                                      (CPU)
        python scripts/72_no_facing_labels.py train --arm {ptf,aux,mlp} --frac {30,10,0} --seed S [--smoke]
        python scripts/72_no_facing_labels.py report                                     (pure Python; on CPU)
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient72"
O70 = ROOT / "runs" / "orient70"
DATA_JB_MD5 = "682d1220916ab60977062bab9eb8f36a"
FAC_JB_MD5 = "1a4723cc663e585747167da46a2702e5"
FRACS = (30, 10, 0)
MLP_FRACS = (10, 0)
SEEDS = (0, 1)
THR_ACC, THR_FACE = 2.0, 5.0


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S68 = _load("s68_72", "68_teacher_factors.py")
S64, S61, S58 = S68.S64, S68.S61, S68.S58
K, BIN = S64.K, S64.BIN


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def gate_data():
    assert md5(S68.DATA_JB) == DATA_JB_MD5, "GATE FAILED: runs/orient68/data_jb.jsonl is not step 68's data"
    assert md5(S68.fac_jb_path(False)) == FAC_JB_MD5, "GATE FAILED: runs/orient68/factors_jb.jsonl is not step 68's"


def mac_copies():
    """on CPU, step 68's bundles carry machine suffixes (identical md5s): use the A copies if the plain files are absent."""
    a, f = S68.OUT / "data_jb_A.jsonl", S68.OUT / "factors_jb_A.jsonl"
    if not S68.DATA_JB.exists() and a.exists() and f.exists() and md5(a) == DATA_JB_MD5 and md5(f) == FAC_JB_MD5:
        S68.DATA_JB = a
        S68.fac_jb_path = lambda smoke: f


def keeps_facing(rid, frac):
    return int(hashlib.md5(f"r30|{rid}".encode()).hexdigest(), 16) % 10000 < 100 * frac


def option_direction(r):
    return float(S64.D8[r["options"][r["answer"]]])


def frac_rows(frac, smoke=False):
    """step 68's training rows with the facing label withheld on the rows outside the frac subset."""
    out = []
    for r in S68.frame_rows(smoke):
        if r["phi"] is None or keeps_facing(r["id"], frac):
            out.append(r)
        else:
            out.append(dict(r, phi=None, theta_rel=option_direction(r)))
    return out


# ------------------------------------------------------------------------------------- body-blind facing baselines
def train_factor_rows():
    cat = {x["id"]: x.get("tgt_cat") for x in map(json.loads, open(S68.DATA_JB))}
    return [(f["phi"], f["theta_cam"], cat.get(f["id"])) for f in map(json.loads, open(S68.fac_jb_path(False)))]


def b8(theta):
    return round(theta / 45) % 8


def fit_baselines(tr, nmin=30):
    """policies that never look at the person, fitted on training rows: name -> f(bearing, category) -> facing."""
    def best(rows):
        return max(range(K), key=lambda k: sum(S64.adist(k * BIN, phi) <= 45 for phi, *_ in rows)) * BIN

    const = best(tr)

    def cond(key):
        g = defaultdict(list)
        for r in tr:
            g[key(*r)].append(r)
        return {k: best(v) for k, v in g.items() if len(v) >= nmin}
    CB = cond(lambda phi, th, c: b8(th))
    CC = cond(lambda phi, th, c: c)
    CBC = cond(lambda phi, th, c: (b8(th), c))
    return {"facing the camera (180)": lambda th, c: 180.0,
            f"training-set best constant ({const:.1f})": lambda th, c: const,
            "best given the target's bearing (8 bins)": lambda th, c: CB.get(b8(th), const),
            "best given the target's category": lambda th, c: CC.get(c, const),
            "best given bearing x category": lambda th, c: CBC.get((b8(th), c), CB.get(b8(th), CC.get(c, const)))}


# ---------------------------------------------------------------------------------------------------- commands
def mlp_capacity(steps=4000, batch=64):
    """fit step 64's combiner architecture to the exact transform on random factor pairs; sector-readout agreement."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    IDX = (torch.arange(K)[:, None] + torch.arange(K)[None, :]) % K
    comp = lambda pf, pb: (pb[:, IDX] * pf[:, None, :]).sum(-1)  # noqa: E731
    ang = torch.arange(K) * BIN

    def rand_dist(B, gen):
        a = torch.rand(B, generator=gen) * 360
        s = 10 + torch.rand(B, generator=gen) * 60
        d = (ang[None, :] - a[:, None]).abs() % 360
        d = torch.minimum(d, 360 - d)
        p = torch.exp(-d ** 2 / (2 * s[:, None] ** 2))
        p = p / p.sum(1, keepdim=True)
        w = (torch.rand(B, 1, generator=gen) < 0.2).float() * torch.rand(B, 1, generator=gen)
        return (1 - w) * p + w * torch.softmax(torch.randn(B, K, generator=gen) * 2, -1)
    net = nn.Sequential(nn.Linear(2 * K, S64.MLP_H), nn.GELU(), nn.Linear(S64.MLP_H, K))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        pf, pb = rand_dist(batch, g), rand_dist(batch, g)
        loss = -(comp(pf, pb) * F.log_softmax(net(torch.cat([pf, pb], 1)), -1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    g2 = torch.Generator().manual_seed(99)
    pf, pb = rand_dist(4000, g2), rand_dist(4000, g2)
    with torch.no_grad():
        tgt, out = comp(pf, pb), torch.softmax(net(torch.cat([pf, pb], 1)), -1)
    agree = []
    for opts in (["front", "right", "back", "left"], ["front-right", "back-right", "back-left", "front-left"]):
        W = torch.tensor(S64.sectors(opts), dtype=out.dtype)
        agree.append(100 * ((out @ W.T).argmax(1) == (tgt @ W.T).argmax(1)).float().mean().item())
    return agree


def cmd_check(args):
    gate_data()
    src = inspect.getsource(S64.cmd_train)
    for needle in ('it["phi"] is None and it["theta_cam"] is not None', '"mlp": ["face", "bear"]', '"comb_state"',
                   'arm == "aux" and it["phi"] is not None'):
        assert needle in src, f"GATE FAILED: step 64 lacks step 72's code ({needle})"
    base = S68.frame_rows(False)
    fac = [r for r in base if r["phi"] is not None]
    far = [r for r in fac if S64.adist(r["theta_rel"], option_direction(r)) > 45 + 1e-6]
    nearest = sum(r["answer"] == min(range(len(r["options"])), key=lambda j: S64.adist(S64.D8[r["options"][j]], r["theta_rel"]))
                  for r in fac)
    print(f"factor-labelled direction rows: {len(fac)} of {len(base)}; answer option = the option nearest to theta_body for "
          f"{nearest}; answer-option direction more than 45 deg from theta_body for {len(far)}")
    assert nearest >= 0.99 * len(fac), "GATE FAILED: the answer option is not the nearest option to theta_body"
    kept = {}
    for frac in FRACS:
        fr = frac_rows(frac)
        assert len(fr) == len(base) and fr == frac_rows(frac), "the rows must be deterministic"
        for a, b in zip(fr, base):
            assert a["id"] == b["id"] and a["answer"] == b["answer"] and a["options"] == b["options"]\
                and a["theta_cam"] == b["theta_cam"] and a["question"] == b["question"], "only facing / answer-frame may change"
            if b["phi"] is not None and a["phi"] is None:
                assert a["theta_rel"] == option_direction(b) and a["theta_rel"] % 45 == 0
            else:
                assert a == b, "a row that keeps its facing label must be unchanged"
        kept[frac] = {r["id"] for r in fr if r["phi"] is not None}
        share = 100 * len(kept[frac]) / len(fac)
        print(f"frac {frac}%: facing labels kept on {len(kept[frac])} of {len(fac)} rows ({share:.1f}%); withheld rows get "
              f"the answer option's direction")
        sd = 100 * math.sqrt(frac / 100 * (1 - frac / 100) / len(fac))
        assert abs(share - frac) <= 4 * sd, "GATE FAILED: realised fraction off"
    assert kept[0] == set() and kept[10] <= kept[30], "GATE FAILED: subsets must be nested"
    tr = train_factor_rows()
    for name, f in fit_baselines(tr).items():
        print(f"body-blind baseline '{name}': within 45 deg of JointBDOE on {100 * sum(S64.adist(f(th, c), phi) <= 45 for phi, th, c in tr) / len(tr):.1f}% "
              f"of the training rows")
    try:
        ag = mlp_capacity()
        print(f"mlp combiner fitted to the exact transform on random factor pairs: sector readout agrees on {ag[0]:.1f}% "
              f"(cross options) / {ag[1]:.1f}% (diagonal options)")
        assert min(ag) >= 90, "GATE FAILED: the combiner cannot represent the exact transform"
    except ImportError:
        print("mlp capacity check skipped (no torch here)")
    print("check ok")


def cmd_train(args):
    gate_data()
    if args.arm == "mlp" and args.frac not in MLP_FRACS:
        raise SystemExit(f"the mlp arm runs at frac {MLP_FRACS} only")
    S64.OUT = OUT / f"f{args.frac}"
    S64.train_rows = lambda smoke=False: frac_rows(args.frac, smoke)
    S64.cmd_train(argparse.Namespace(arm=args.arm, seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4))


# ------------------------------------------------------------------------------------------------------ report
def _load_run(path):
    if not path.exists():
        return None
    d = json.load(open(path))
    if d.get("smoke"):
        return None
    return {"items": {x["id"]: x for x in d["after"]}, "comb": d.get("comb_state")}


def _comb_fn(state):
    """the mlp arm's combiner as a function of (p_face, p_bear) -> p_rel (numpy if available, else pure Python)."""
    W1, b1, W2, b2 = state["0.weight"], state["0.bias"], state["2.weight"], state["2.bias"]
    try:
        import numpy as np
        A1, c1, A2, c2 = (np.array(v, dtype=float) for v in (W1, b1, W2, b2))
        erf = np.vectorize(math.erf)

        def f(pf, pb):
            x = np.array(list(pf) + list(pb), dtype=float)
            h = A1 @ x + c1
            h = 0.5 * h * (1 + erf(h / math.sqrt(2)))
            z = A2 @ h + c2
            e = np.exp(z - z.max())
            return list(e / e.sum())
        return f
    except ImportError:
        def f(pf, pb):
            x = list(pf) + list(pb)
            h = [sum(w * v for w, v in zip(row, x)) + b for row, b in zip(W1, b1)]
            h = [0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in h]
            z = [sum(w * v for w, v in zip(row, h)) + b for row, b in zip(W2, b2)]
            m = max(z)
            e = [math.exp(v - m) for v in z]
            s = sum(e)
            return [v / s for v in e]
        return f


def cmd_report(args):
    mac_copies()
    vs = {r["id"]: r for r in S61.rows61()}
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    opts = {it["id"]: it["options"] for it in S64.test_items()}
    runs = {}
    for s in SEEDS:
        runs[("ptf", 100, s)] = _load_run(S68.OUT / "train_ptf" / f"s{s}_ptf.json")
        runs[("aux", 100, s)] = _load_run(O70 / "train_aux" / f"s{s}_aux.json")
        for f in FRACS:
            for arm in ("ptf", "aux") + (("mlp",) if f in MLP_FRACS else ()):
                runs[(arm, f, s)] = _load_run(OUT / f"f{f}" / f"train_{arm}" / f"s{s}_{arm}.json")
    miss = [k for k, v in runs.items() if v is None]
    have = lambda arm, f: [runs[(arm, f, s)] for s in SEEDS if runs.get((arm, f, s))]  # noqa: E731
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    field = {"letters": "probs", "readout": "readout", "comp": "readout_comp"}

    def ok(rec, how):
        if how == "fused":
            return float(rec["fused_correct"])
        if how == "comp" and "readout_comp" not in rec:          # ptf: its readout is the exact composition
            how = "readout"
        return float(am(rec[field[how]]) == rec["answer"])

    def acc(arm, f, how):
        o = {}
        for i in D:
            v = [ok(R["items"][f"dx_{i}"], how) for R in have(arm, f) if f"dx_{i}" in R["items"]]
            if v:
                o[i] = sum(v) / len(v)
        return o
    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731

    def verdict(dv, lo, thr):
        if miss:
            return "PRELIMINARY"
        return "SUPPORTED" if (dv >= thr and lo > 0) else ("NOT SUPPORTED" if dv <= 0 else "AMBIGUOUS (not rescued)")

    def paired(a, b):
        Ls = [i for i in a if i in b]
        if not Ls:
            return None
        dd = [a[i] - b[i] for i in Ls]
        lo, hi = S58.boot(dd)
        return 100 * sum(dd) / len(dd), lo, hi, len(Ls)

    lines = ["# Step 72: facing-label efficiency", ""]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing runs {miss}", ""]
    lines += ["| arm | facing labels | letters | own readout | exact composition of its factor heads | fused |",
              "|---|---|---|---|---|---|"]
    for arm in ("ptf", "aux", "mlp"):
        for f in (100,) + FRACS:
            if (arm, f, 0) not in runs:
                continue
            cells = []
            for how in ("letters", "readout", "comp", "fused"):
                d = acc(arm, f, how)
                cells.append(f"{pct(d):.1f}" if d else "-")
            lines.append(f"| {arm} | {f}% | " + " | ".join(cells) + " |")
    gaps = {}
    lines += ["", "gap(f) = ptf readout - aux readout:"]
    for f in (100,) + FRACS:
        r = paired(acc("ptf", f, "readout"), acc("aux", f, "readout"))
        if r:
            gaps[f] = r[0]
            lines.append(f"  {f}%: {r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]})")
    lines.append("")
    r = paired(acc("ptf", 0, "readout"), acc("aux", 0, "readout"))
    lines.append(f"H1 (primary) gap(0%) = {r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]}) -> {verdict(r[0], r[1], THR_ACC)}"
                 if r else "H1: missing")

    # ---- facing heads on the person references
    jb = S68.facing_file()["facing"]
    cache = S68.S67.context()[0]

    def where(i):
        p = cache.get(f"parse|{i}")
        if not p:
            return None
        ref, tgt = S58.strip_article(p["ref"]), S58.strip_article(p["tgt"])
        a, b = cache.get(f"pos|{vs[i]['file']}|{ref}"), cache.get(f"pos|{vs[i]['file']}|{tgt}")
        return None if not (a and b) else (math.degrees(math.atan2(b["x"] - a["x"], b["z"] - a["z"])) % 360, tgt)
    W = {i: where(i) for i in D}
    persons = [i for i in D if i in jb and W[i]]
    tb = {i: W[i][0] for i in persons}
    tr = train_factor_rows()
    cats = sorted({c for *_, c in tr if c}, key=len, reverse=True)
    tcat = {i: next((c for c in cats if re.search(r"\b" + re.escape(c) + r"s?\b", W[i][1].lower())), None) for i in persons}
    base = {name: {i: float(S64.adist(pol(tb[i], tcat[i]), jb[i]) <= 45) for i in persons}
            for name, pol in fit_baselines(tr).items()}
    bname = max(base, key=lambda n: pct(base[n]))
    B = base[bname]

    def facing(arm, f, ref="jb"):
        o = {}
        for i in persons:
            v = []
            for R in have(arm, f):
                x = R["items"].get(f"dx_{i}")
                if x and "face_p" in x:
                    tgt = jb[i] if ref == "jb" else tb[i]
                    v.append(float(S64.adist(S64.angle_of(x["face_p"]), tgt) <= 45))
            if v:
                o[i] = sum(v) / len(v)
        return o

    def bearing(arm, f):
        o = {}
        for i in persons:
            v = [float(S64.adist(S64.angle_of(R["items"][f"dx_{i}"]["bear_p"]), tb[i]) <= 45) for R in have(arm, f)
                 if "bear_p" in R["items"].get(f"dx_{i}", {})]
            if v:
                o[i] = sum(v) / len(v)
        return o
    r = paired(facing("ptf", 10), facing("aux", 10))
    lines.append(f"H2 teacher-orientation recovery at 10%: facing within 45 deg of JointBDOE, ptf - aux = {r[0]:+.1f} points "
                 f"(95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]} persons) -> {verdict(r[0], r[1], THR_FACE)}" if r else "H2: missing")
    r = paired(facing("ptf", 0), B)
    lines.append(f"H3 at 0%: ptf facing within 45 deg of JointBDOE - body-blind baseline '{bname}' ({pct(B):.1f}%) = "
                 f"{r[0]:+.1f} points (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]} persons) -> {verdict(r[0], r[1], THR_FACE)}"
                 if r else "H3: missing")
    for f, tag in ((10, "H4 (at 10%)"), (0, "H4 alongside (at 0%, not a hypothesis)")):
        r = paired(acc("ptf", f, "readout"), acc("mlp", f, "readout"))
        if not r:
            lines.append(f"{tag}: missing")
            continue
        v = verdict(r[0], r[1], THR_ACC) if f == 10 else "reported"
        lines.append(f"{tag} exact - learned combination: ptf readout - mlp readout = {r[0]:+.1f} (95% CI {r[1]:+.1f} to "
                     f"{r[2]:+.1f}, n {r[3]}) -> {v}")

    # ---- report-only
    lines += ["", "Report-only:", f"  body-blind facing baselines on the {len(persons)} test persons (fitted on training rows): "
              + "; ".join(f"{n} {pct(v):.1f}%" for n, v in base.items())]
    lines.append(f"  JointBDOE facing within 45 deg of 'facing the target' (phi = bearing): "
                 f"{100 * sum(S64.adist(jb[i], tb[i]) <= 45 for i in persons) / len(persons):.1f}%")
    lines += ["", "| arm | facing labels | facing head within 45 of JointBDOE | bearing head within 45 of Depth Pro | facing head "
              "points at the target |", "|---|---|---|---|---|"]
    for arm in ("ptf", "aux", "mlp"):
        for f in (100,) + FRACS:
            if (arm, f, 0) not in runs or not have(arm, f):
                continue
            lines.append(f"| {arm} | {f}% | {pct(facing(arm, f)):.1f} | {pct(bearing(arm, f)):.1f} | "
                         f"{pct(facing(arm, f, ref='tb')):.1f} |")

    def soft(a):
        return S64.soft(a)
    rng = random.Random(0)
    order = persons[:]
    rng.shuffle(order)
    other = {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}
    lines += ["", "Factor swaps (exact composition of the arm's factor heads; mlp: also through its own combiner), accuracy on "
              f"the {len(persons)} persons, seeds pooled:",
              "| arm | facing labels | combine | own factors | JointBDOE facing + own bearing | own facing + Depth Pro bearing | "
              "population-mean facing | another question's facing |", "|---|---|---|---|---|---|---|---|"]
    for arm in ("ptf", "aux", "mlp"):
        for f in (100,) + FRACS:
            Rs = have(arm, f) if (arm, f, 0) in runs else []
            if not Rs:
                continue
            for comb_name in (("exact", "mlp") if arm == "mlp" else ("exact",)):
                score = Counter()
                n = 0
                for R in Rs:
                    X = R["items"]
                    fn = _comb_fn(R["comb"]) if comb_name == "mlp" else S64.compose_py
                    mean_face = [sum(X[f"dx_{i}"]["face_p"][k] for i in persons) / len(persons) for k in range(K)]
                    for i in persons:
                        x = X[f"dx_{i}"]
                        o = opts[f"dx_{i}"]
                        cases = {"own": (x["face_p"], x["bear_p"]), "jb": (soft(jb[i]), x["bear_p"]),
                                 "dp": (x["face_p"], soft(tb[i])), "mean": (mean_face, x["bear_p"]),
                                 "other": (X[f"dx_{other[i]}"]["face_p"], x["bear_p"])}
                        for k_, (pf, pb) in cases.items():
                            score[k_] += am(S64.readout(fn(pf, pb), o)) == x["answer"]
                        n += 1
                lines.append(f"| {arm} | {f}% | {comb_name} | " + " | ".join(f"{100 * score[k_] / n:.1f}" for k_ in
                                                                           ("own", "jb", "dp", "mean", "other")) + " |")
    lines += ["", "Facing / bearing error coupling (errors vs JointBDOE and Depth Pro, seeds pooled):"]
    wrap = lambda d: (d + 180) % 360 - 180  # noqa: E731
    for arm in ("ptf", "aux", "mlp"):
        for f in (100,) + FRACS:
            Rs = have(arm, f) if (arm, f, 0) in runs else []
            if not Rs:
                continue
            ef, eb = [], []
            for R in Rs:
                for i in persons:
                    x = R["items"][f"dx_{i}"]
                    ef.append(wrap(S64.angle_of(x["face_p"]) - jb[i]))
                    eb.append(wrap(S64.angle_of(x["bear_p"]) - tb[i]))
            n = len(ef)
            mx, my = sum(ef) / n, sum(eb) / n
            den = math.sqrt(sum((v - mx) ** 2 for v in ef) * sum((v - my) ** 2 for v in eb))
            corr = sum((a - mx) * (b - my) for a, b in zip(ef, eb)) / den if den else float("nan")
            idx = [k for k in range(n) if abs(ef[k]) > 45]
            canc = sum(abs(wrap(eb[k] - ef[k])) <= 45 for k in idx) / max(1, len(idx))
            ch = []
            for _ in range(200):
                sh = eb[:]
                rng.shuffle(sh)
                ch.append(sum(abs(wrap(sh[k] - ef[k])) <= 45 for k in idx) / max(1, len(idx)))
            lines.append(f"  {arm} {f}%: corr {corr:+.2f}; facing off by > 45 deg in {len(idx)} cases, the two errors cancel in "
                         f"{100 * canc:.1f}% (chance {100 * sum(ch) / len(ch):.1f}%)")
    out = ROOT / "results" / "validation" / "label_efficiency.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("train")
    p.add_argument("--arm", choices=("ptf", "aux", "mlp"), required=True)
    p.add_argument("--frac", type=int, choices=FRACS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    sub.add_parser("report")
    args = ap.parse_args()
    {"check": cmd_check, "train": cmd_train, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

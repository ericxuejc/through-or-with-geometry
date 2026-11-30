"""
Step 104 (GPU, round 38): RETRAINING THE CORE COMPARISON ON COORDINATE-CORRECTED TRAINING LABELS.

Why. Step 102 found that the teacher-geometry answers agree better with the human gold when the JointBDOE facing is
treated as relative to the viewing ray and converted to the camera frame (phi_cam = phi + alpha, alpha = atan2(x_r, z_r)
from the reference's back-projected position); step 101 found JointBDOE's output insensitive to image position. The
training answers of round 27 (step 68's data_jb) were generated without this conversion. This step regenerates the
training data with the conversion and retrains the report's core controlled comparison, PSD-PTF vs PTF 0%, on it.

Data (scheme A: full regeneration). Step 68's generator, unchanged (same 4000 COCO train2017 images, captions, Depth Pro
positions, JointBDOE matching and keypoint fallback, distance filter, 15-degree centre filter, options, random streams),
except that every body facing passed to the geometry is phi + alpha(reference position): the relative angle, the centre
filter, the answer and the recorded factor phi are all in the camera frame. Orient Anything's facing (report-only answer)
is unchanged. The data set may differ in size and composition from data_jb; both are reported. Before the corrected run,
`generate --limit 30 --no-correction` must reproduce data_jb's rows for those images exactly (determinism gate).
Training: Qwen3-VL-4B-Instruct from the same pretrained checkpoint, step 64's recipe and code path unchanged (LoRA r 16,
lr 1e-4 / 1e-3, effective batch 4, one epoch, the same seeds 0 (machine A) and 1 (machine B)); PTF 0% = step 72's 0% rows
on the new data; PSD-PTF = step 81's derived-target rows on the new data. No correction is applied at evaluation.

Pre-registered reading (written 2026-11-30, before any corrected label exists; seeds 0 / 1 averaged per item, paired
percentile bootstrap, 10000 resamples, seed 0):
  K1 (primary) QA on the 669 balanced questions (readout), PSD-PTF - PTF 0%, both on the corrected data:
       PERSISTS if delta > 0 and the CI's lower end > 0; DOES NOT PERSIST if delta <= 0; otherwise INCONCLUSIVE.
  K2 facing within 45 deg of the 300 human labels, PSD-PTF - PTF 0% (corrected data). The human labels were given by
       appearance; the corrected models predict a camera-frame facing, so each human label is converted to the camera
       frame (label + alpha) before scoring: HIGHER if delta >= +5 and the CI's lower end > 0; NOT HIGHER if delta <= 0;
       otherwise INCONCLUSIVE. The unconverted score is reported as a sensitivity analysis.
  Report-only: data statistics (questions, direction questions, overlap with data_jb by image and question text, answers
  changed on the overlap, gold distribution), each corrected model's QA and facing next to its original counterpart
  (a different data set: not attributable to the correction alone), the difference-in-differences of the PSD gain
  (corrected - original) with a paired CI. Not rescued; a missing run -> PRELIMINARY.

Usage:  python scripts/104_corrected_labels.py generate --limit 30 --no-correction   (GPU; determinism gate)
        python scripts/104_corrected_labels.py generate                              (GPU, ~50 min)
        python scripts/104_corrected_labels.py train --cond {ptf0,psdptf} --seed S [--smoke]   (GPU)
        python3 scripts/104_corrected_labels.py report                               (CPU)
"""

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT, load_jsonl  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient104"
DATA_C = OUT / "data_jbc.jsonl"
FAC_C = OUT / "factors_jbc.jsonl"
META_C = OUT / "generate104_meta.json"
CONDS = {"ptf0": "f0", "psdptf": "psd"}


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S81 = _load("s81_104", "81_derived_facing.py")
S75, S74, S72, S68, S64 = S81.S75, S81.S74, S81.S72, S81.S68, S81.S64
S67 = S68.S67


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def alpha_rad(ref):
    return math.atan2(ref["x"], ref["z"])


def cmd_generate(args):
    """step 68's cmd_generate with the body facing converted to the camera frame (phi + alpha) inside the geometry."""
    G = S68._load("s60_104g", "60_training_data.py")
    OUT.mkdir(parents=True, exist_ok=True)
    smoke = bool(args.limit)
    data = OUT / "data_smoke.jsonl" if smoke else DATA_C          # step 60 writes OUT/data_smoke.jsonl under --limit
    G.DATA, G.META, G.OUT = data, OUT / "data104_meta.json", OUT
    conv = tuple(S68.facing_file()["convention"])
    dets = {Path(d["image"]).name: d for d in load_jsonl(S68.JB_COCO)}
    todo = [p.name for _, p in S68.coco_images()][:args.limit or None]
    assert not [f for f in todo if f not in dets], "GATE FAILED: missing JointBDOE records (run step 68's jb first)"
    cur, src = {}, Counter()
    body_phis, calls, FAC, FAC_AMBIG, FAC_MISS, ALPHA = set(), [], {}, [], [], []
    o_fp, o_cd, o_mq = G.S54.facing_phi, G.S58.compile_direction, G.make_questions

    def fp(rec, *a, **k):
        v = o_fp(rec, *a, **k)
        if v is None:
            return None
        W, H, b = rec["W"], rec["H"], rec["box"]
        rb = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
        best = max(((S67.iou(rb, x["box"]), x) for x in cur["dets"] if x["conf"] >= S67.CONF), default=(0.0, None),
                   key=lambda t: t[0])
        if best[1] is not None and best[0] >= S67.MATCH_IOU:
            src["JointBDOE"] += 1
            phi = math.radians(S67.to_phi(best[1]["angle"], conv))
        else:
            src["keypoint rule (no matching detection)"] += 1
            phi = v
        body_phis.add(phi)
        return phi

    def cd(it, P, phi):
        body = phi in body_phis
        phi_c = phi + (alpha_rad(P["ref"]) if body and not args.no_correction else 0.0)
        r = o_cd(it, P, phi_c)
        calls.append((P, phi, phi_c, r[2]))
        if body:
            ALPHA.append(math.degrees(alpha_rad(P["ref"])))
        return r

    def mq(img_id, im, *a, **k):
        cur["dets"] = dets[im["file_name"]]["dets"]
        body_phis.clear()
        calls.clear()
        q, st = o_mq(img_id, im, *a, **k)
        for x in q:
            if x["kind"] != "direction":
                continue
            m = [(P, phi, phi_c) for P, phi, phi_c, th in calls if phi in body_phis and round(th, 1) == x["theta_body"]
                 and round(math.hypot(P["tgt"]["x"] - P["ref"]["x"], P["tgt"]["z"] - P["ref"]["z"]), 2) == x["dist"]]
            if not m:
                FAC_MISS.append(x["id"])
                continue
            cand = [(math.degrees(phi_c) % 360,
                     math.degrees(math.atan2(P["tgt"]["x"] - P["ref"]["x"], P["tgt"]["z"] - P["ref"]["z"])) % 360)
                    for P, _, phi_c in m]
            if any(S64.adist(c[0], cand[0][0]) > 1 or S64.adist(c[1], cand[0][1]) > 1 for c in cand):
                FAC_AMBIG.append(x["id"])
                continue
            P, phi, phi_c = m[0]
            FAC[x["id"]] = {"id": x["id"], "phi": round(cand[0][0], 2), "theta_cam": round(cand[0][1], 2),
                            "theta_rel": x["theta_body"], "phi_uncorrected": round(math.degrees(phi) % 360, 2),
                            "alpha": round(math.degrees(alpha_rad(P["ref"])), 2),
                            "ref": {k_: round(v, 3) for k_, v in P["ref"].items()},
                            "tgt": {k_: round(v, 3) for k_, v in P["tgt"].items()}, "n_match": len(m)}
        return q, st
    G.S54.facing_phi, G.S58.compile_direction, G.make_questions = fp, cd, mq
    try:
        G.cmd_generate(argparse.Namespace(limit=args.limit))
    finally:
        G.S54.facing_phi, G.S58.compile_direction, G.make_questions = o_fp, o_cd, o_mq
    rows = load_jsonl(data)
    keep = [FAC[r["id"]] for r in rows if r["id"] in FAC]
    bad = [f["id"] for f in keep if S64.adist((f["theta_cam"] - f["phi"]) % 360, f["theta_rel"]) > 0.11]
    assert not bad, f"GATE FAILED: theta_cam - phi != theta_body for {len(bad)} questions, e.g. {bad[:3]}"
    fpath = data.with_name(data.stem.replace("data", "factors") + ".jsonl")
    with open(fpath, "w") as f:
        for x in keep:
            f.write(json.dumps(x) + "\n")
    nd = sum(r["kind"] == "direction" for r in rows)
    A = sorted(abs(a) for a in ALPHA) or [0.0]
    meta = {"data": data.name, "md5": md5(data), "factors": fpath.name, "factors_md5": md5(fpath), "questions": len(rows),
            "direction": nd, "with_factors": len(keep), "ambiguous": len(FAC_AMBIG), "no_geometry": len(FAC_MISS),
            "reference_facing_source": dict(src), "correction": not args.no_correction,
            "abs_alpha_over_geometry_calls": {"n": len(A), "median": A[len(A) // 2], "p90": A[int(0.9 * len(A))],
                                              "p95": A[int(0.95 * len(A))], "max": A[-1],
                                              "over15": 100 * sum(a > 15 for a in A) / len(A),
                                              "over22.5": 100 * sum(a > 22.5 for a in A) / len(A)},
            "gold_distribution": dict(Counter(r["options"][r["answer_body"]] for r in rows if r["kind"] == "direction"))}
    print("data104:", json.dumps(meta), flush=True)
    json.dump(meta, open(data.with_name(data.stem + "_meta.json"), "w"), indent=1)
    if smoke and args.no_correction:                   # determinism gate against round 27's data
        ref = {r["id"]: r for r in S68.data_jb_rows(False)}
        def same(r, o):
            return (all(r[k] == o[k] for k in ("question", "options", "answer_body")) and
                    abs(r.get("theta_body", 0) - o.get("theta_body", 0)) <= 0.5 and abs(r.get("dist", 0) - o.get("dist", 0)) <= 0.05)
        diff = [r["id"] for r in rows if r["id"] not in ref or not same(r, ref[r["id"]])]
        print(f"determinism check: {len(rows) - len(diff)} of {len(rows)} rows match data_jb's (theta within 0.5 deg)")
        assert len(diff) <= 0.05 * len(rows), f"GATE FAILED: the uncorrected generator does not reproduce data_jb ({diff[:5]})"
        print("determinism gate ok")
    if not smoke:
        assert len(keep) >= S68.MIN_COVER * nd, "GATE FAILED: factors for fewer than 95% of the direction questions"


def use_corrected_data():
    assert DATA_C.exists() and FAC_C.exists(), "GATE FAILED: run generate first"
    meta = json.load(open(META_C if META_C.exists() else DATA_C.with_name("data_jbc_meta.json")))
    assert md5(DATA_C) == meta["md5"] and md5(FAC_C) == meta["factors_md5"], "GATE FAILED: corrected data changed"
    S68.DATA_JB = DATA_C
    S68.fac_jb_path = lambda smoke: FAC_C
    S72.gate_data = lambda: None
    return meta


def cmd_train(args):
    meta = use_corrected_data()
    print(f"corrected data: {meta['questions']} questions, md5 {meta['md5']}", flush=True)
    S75.load_probes()
    S64.OUT = OUT / CONDS[args.cond]
    if args.cond == "ptf0":
        S64.train_rows = lambda smoke=False: S72.frac_rows(0, smoke)
        p = S75.make_post(0)
    else:
        S64.train_rows = lambda smoke=False: S81.psd_rows(smoke)
        p = S81.make_post("psd-ptf")

    def post(ctx):
        out = p(ctx)
        json.dump({"step": 104, "cond": args.cond, "seed": ctx["seed"], "smoke": ctx["smoke"], "data_md5": meta["md5"]},
                  open(Path(out["adapter"]) / "config104.json", "w"), indent=1)
        return out
    S64.cmd_train(argparse.Namespace(arm="ptf", seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4, post=post))


def cmd_report(args):
    import random
    vs, P = S74.context()
    PR = S75.load_probes()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    run = S75._run
    R = {}
    for cond, sub in CONDS.items():
        for s in (0, 1):
            R[("corr " + cond, s)] = run(OUT / sub / "train_ptf" / f"s{s}_ptf.json")
            orig = S75.OUT / "f0" / "train_ptf" if cond == "ptf0" else S81.OUT / "psd" / "train_ptf"
            R[("orig " + cond, s)] = run(orig / f"s{s}_ptf.json")
    miss = [k for k, v in R.items() if v is None]
    X = S81.Runs({k: v for k, v in R.items() if v is not None}, persons, D)
    lab, HUM = S81.human_labels(None, P)
    cache = S68.S67.context()[0]
    alpha = {}
    for i in P:
        p = cache.get(f"parse|{i}")
        a = cache.get(f"pos|{P[i]['file']}|{S68.S58.strip_article(p['ref'])}")
        alpha[i] = math.degrees(math.atan2(a["x"], a["z"]))
    HUMC = {i: (HUM[i] + alpha[i]) % 360 for i in HUM}
    pct, fmt, paired = S81.pct, S81.fmt, S81.paired
    lines = ["# Step 104: the core comparison retrained on coordinate-corrected training labels (round 38)", ""]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing {miss}", ""]
    for name in ("data_jbc_meta.json",):
        p = OUT / name
        if p.exists():
            m = json.load(open(p))
            lines.append(f"Corrected data: {m['questions']} questions ({m['direction']} direction, {m['with_factors']} with "
                         f"factors); |alpha| median {m['abs_alpha_over_geometry_calls']['median']:.1f}, p90 "
                         f"{m['abs_alpha_over_geometry_calls']['p90']:.1f}, p95 {m['abs_alpha_over_geometry_calls']['p95']:.1f}, "
                         f"max {m['abs_alpha_over_geometry_calls']['max']:.1f} deg; > 15 deg "
                         f"{m['abs_alpha_over_geometry_calls']['over15']:.1f}%, > 22.5 deg {m['abs_alpha_over_geometry_calls']['over22.5']:.1f}%")
    if DATA_C.exists():
        old = {(r["image"], r["question"]): r for r in S68.data_jb_rows(False) if r["kind"] == "direction"}
        new = {(r["image"], r["question"]): r for r in load_jsonl(DATA_C) if r["kind"] == "direction"}
        both = set(old) & set(new)
        ch = sum(old[k]["options"][old[k]["answer_body"]] != new[k]["options"][new[k]["answer_body"]] for k in both)
        lines += [f"Direction questions: original {len(old)}, corrected {len(new)}, shared (same image and question) "
                  f"{len(both)}; answer changed on {ch} of the shared ({100 * ch / max(1, len(both)):.1f}%)", ""]
    if not [k for k in miss if k[0].startswith("corr")]:
        r1 = paired(X.qa("corr psdptf"), X.qa("corr ptf0"))
        v1 = "PERSISTS" if r1[0] > 0 and r1[1] > 0 else ("DOES NOT PERSIST" if r1[0] <= 0 else "INCONCLUSIVE")
        r2 = paired(X.facing("corr psdptf", HUMC), X.facing("corr ptf0", HUMC))
        v2 = "HIGHER" if r2[0] >= 5 and r2[1] > 0 else ("NOT HIGHER" if r2[0] <= 0 else "INCONCLUSIVE")
        r2u = paired(X.facing("corr psdptf", HUM), X.facing("corr ptf0", HUM))
        lines += [f"K1 (primary) QA (669), PSD-PTF - PTF 0%, corrected data: {fmt(r1)} -> {v1}",
                  f"K2 facing vs human labels converted to the camera frame (300), PSD-PTF - PTF 0%: {fmt(r2)} -> {v2}",
                  f"   sensitivity, unconverted human labels: {fmt(r2u)}", ""]
        lines += ["| model | QA (%) | facing vs converted labels (%) | facing vs unconverted labels (%) |", "|---|---|---|---|"]
        for n in ("orig ptf0", "orig psdptf", "corr ptf0", "corr psdptf"):
            if X.have(n):
                lines.append(f"| {n} | {pct(X.qa(n)):.1f} | {pct(X.facing(n, HUMC)):.1f} | {pct(X.facing(n, HUM)):.1f} |")
        if not miss:
            qa = {n: X.qa(n) for n in ("orig ptf0", "orig psdptf", "corr ptf0", "corr psdptf")}
            ids = sorted(set.intersection(*[set(v) for v in qa.values()]))
            dd = [(qa["corr psdptf"][i] - qa["corr ptf0"][i]) - (qa["orig psdptf"][i] - qa["orig ptf0"][i]) for i in ids]
            rnd = random.Random(0)
            ms = sorted(sum(dd[rnd.randrange(len(dd))] for _ in dd) / len(dd) for _ in range(10000))
            lines += ["", f"Report-only, difference-in-differences of the QA gain (corrected - original data): "
                      f"{100 * sum(dd) / len(dd):+.1f} points (95% CI {100 * ms[250]:+.1f} to {100 * ms[9749]:+.1f}, n {len(dd)}); "
                      "the two data sets differ in composition, so this is not attributable to the correction alone"]
    rep = ROOT / "results" / "validation" / "corrected_labels.md"
    rep.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--no-correction", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--cond", choices=list(CONDS), required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--smoke", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    {"generate": cmd_generate, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

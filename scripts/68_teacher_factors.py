"""
Teacher factors and the Direct / PTF configurations: JointBDOE facings and Depth Pro bearings for the training
images, and training of the direct answer head and the factorised model with teacher facing labels.

Usage:  python scripts/68_teacher_factors.py check [--allow-missing]           (CPU)
        python scripts/68_teacher_factors.py reader --half H --seed S [--smoke]  (GPU)
        python scripts/68_teacher_factors.py jb [--limit N] [--device cuda]      (GPU: JointBDOE on step 60's images)
        python scripts/68_teacher_factors.py generate [--limit N]                (GPU: Depth Pro + Orient Anything, ~47 min)
        python scripts/68_teacher_factors.py mix --half H --seed S [--smoke]
        python scripts/68_teacher_factors.py frame --arm {ptf,direct} --seed S [--smoke]
        python scripts/68_teacher_factors.py report                              (CPU)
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

OUT = ROOT / "runs" / "orient68"
FACING = ROOT / "runs" / "orient67" / "facing_vs.json"
FACING_MD5 = "6a83848b95352e4fde5eb088aba793a5"          # step 67's probe output (convention [-1, 0], 551 facings)
JB_COCO = OUT / "jb_coco.jsonl"
DATA_JB = OUT / "data_jb.jsonl"
GEN_META = OUT / "generate68_meta.json"
HALVES = ("train", "test")
MIN_COVER = 0.95


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S67 = _load("s67_68", "jointbdoe.py")
S65 = _load("s65_68", "training_rows.py")
S64 = _load("s64_68", "factorisation.py")
S60 = S65.S60
S61 = S65.S61
S58 = S60.S58


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def exists(p):
    try:
        return Path(p).exists()
    except OSError:
        return False


def other(h):
    return "test" if h == "train" else "train"


def facing_file():
    assert md5(FACING) == FACING_MD5, f"GATE FAILED: {FACING} is not step 67's probe output"
    return json.load(open(FACING))


# ------------------------------------------------------------------------------------------- ViewSpatial facts
def jb_facts():
    """{question id: fact text with the JointBDOE facing} for step 67's matched person references (step 58's format)."""
    F = facing_file()
    cache, R36, conv, idx, its, rows = S67.context()
    out = {}
    for r in rows:
        if r["id"] not in F["facing"]:
            continue
        it = dict(its[r["id"]], options=r["options"], answer=r["answer"])
        p = cache[f"parse|{r['id']}"]
        ref, tgt = S58.strip_article(p["ref"]), S58.strip_article(p["tgt"])
        P = {"ref": cache[f"pos|{it['file']}|{ref}"], "tgt": cache[f"pos|{it['file']}|{tgt}"]}
        out[r["id"]] = S58.compile_direction({**it, "parse": p}, P, math.radians(F["facing"][r["id"]]))[1]
    return out


def keypoint_facts():
    """the same construction with the keypoint facing (radians straight from the rule, as step 58 does): must
    reproduce facts59's rel_body (identity check of the fact path)."""
    cache, R36, conv, idx, its, rows = S67.context()
    out = {}
    for r in rows:
        pr = S67.person_ref(cache, r)
        if pr is None:
            continue
        p, ref = pr
        tgt = S58.strip_article(p["tgt"])
        P = {"ref": cache.get(f"pos|{r['file']}|{ref}"), "tgt": cache.get(f"pos|{r['file']}|{tgt}")}
        rec = cache.get(f"kp|{r['file']}|{ref}")
        if P["ref"] is None or P["tgt"] is None or rec is None:
            continue
        phi = S67.S54.facing_phi(rec, *S67.S58.SEL, idx)
        if phi is None:
            continue
        it = dict(its[r["id"]], options=r["options"], answer=r["answer"])
        out[r["id"]] = S58.compile_direction({**it, "parse": p}, P, phi)[1]
    return out


def vs_rows_jb():
    F = jb_facts()
    return [dict(r, rel_body=F.get(r["id"], r["rel_body"])) for r in S61.rows61()]


# ------------------------------------------------------------------------------------------------- COCO data
def coco_images():
    """step 60's selected images (md5 order) as (image id, file path)."""
    c = json.load(open(S60.CAND))
    sub = json.load(open(S60.SUBSET))
    fn = {im["id"]: im["file_name"] for im in sub["images"]}
    return [(i, S60.TRAIN_IMG / fn[i]) for i in c["images"]]


def data_jb_rows(smoke=False):
    p = DATA_JB if (exists(DATA_JB) or not smoke) else OUT / "data_smoke.jsonl"
    assert exists(p), f"GATE FAILED: {p} missing (run generate first)"
    return load_jsonl(p)


def fac_jb_path(smoke):
    return OUT / ("factors_jb_smoke.jsonl" if smoke else "factors_jb.jsonl")


def frame_rows(smoke=False):
    """step 64's train_rows on data_jb with the JointBDOE factors."""
    use_smoke = smoke and not exists(DATA_JB)
    rows = data_jb_rows(smoke)
    fp = fac_jb_path(use_smoke)
    fac = {x["id"]: x for x in load_jsonl(fp)} if exists(fp) else {}
    D = [r for r in rows if r["kind"] == "direction"]
    cov = sum(r["id"] in fac for r in D) / max(1, len(D))
    if not smoke:
        assert cov >= MIN_COVER, f"GATE FAILED: factors for only {100 * cov:.1f}% of data_jb's direction questions"
    out = []
    for r in rows:
        f = fac.get(r["id"]) if r["kind"] == "direction" else None
        out.append({"id": r["id"], "image": r["image"], "question": r["question"], "options": r["options"],
                    "answer": r["answer_body"], "task": r["kind"], "phi": f["phi"] if f else None,
                    "theta_cam": f["theta_cam"] if f else None, "theta_rel": r["theta_body"] if f else None})
    return out


# ---------------------------------------------------------------------------------------------------- commands
def cmd_check(args):
    F = facing_file()
    print(f"step 67 facings: {len(F['facing'])}, convention {F['convention']}")
    kf = keypoint_facts()
    rows = {r["id"]: r for r in S61.rows61()}
    bad = [i for i in kf if kf[i] != rows[i]["rel_body"]]
    assert not bad, f"GATE FAILED: the fact construction does not reproduce facts59 for {len(bad)} questions, e.g. {bad[:3]}"
    jf = jb_facts()
    changed = sum(jf[i] != rows[i]["rel_body"] for i in jf)
    print(f"fact identity with the keypoint facing: {len(kf)} questions OK; JointBDOE facts {len(jf)}, text changed {changed}")
    e = next((i for i in jf if jf[i] != rows[i]["rel_body"]), None)
    if e:
        print(f"  e.g. {e}: keypoint {rows[e]['rel_body']!r}\n         JointBDOE {jf[e]!r}")
    vj = vs_rows_jb()
    for h in HALVES:
        tr = [r for r in vj if r["split"] == h]
        print(f"  reader on '{h}': train {len(tr)} questions, JointBDOE facts {sum(r['id'] in jf for r in tr)}")
    if exists(S60.CAND) and exists(S60.SUBSET):
        imgs = coco_images()
        miss = [str(p) for _, p in imgs if not exists(p)]
        print(f"step 60 images: {len(imgs)}, missing {len(miss)}")
        assert len(imgs) == S60.N_IMG, "GATE FAILED: step 60's candidate list changed"
        if miss and not args.allow_missing:
            raise SystemExit("GATE FAILED: step 60's COCO images are missing on this machine")
    elif not args.allow_missing:
        raise SystemExit("GATE FAILED: step 60's candidates.json / coco_subset.json are missing on this machine")
    else:
        print("step 60 candidates / COCO subset not on this machine (allowed: CPU check only)")
    assert md5(S60.DATA) == S65.DATA_MD5, "GATE FAILED: runs/distill/data.jsonl is not step 60's data"
    if exists(JB_COCO):
        print(f"JointBDOE records so far: {len(load_jsonl(JB_COCO))}")
    print("check ok")


def cmd_reader(args):
    S65.OUT = OUT
    S65.vs_rows = vs_rows_jb                 # the reader's items take the facts from here
    S65.data_rows = lambda: []               # no COCO labelling in this round
    S65.cmd_teach(argparse.Namespace(half=args.half, seed=args.seed, smoke=args.smoke))


def cmd_jb(args):
    """JointBDOE on step 60's COCO images (resumable; --limit runs only the first N images)."""
    torch, attempt_load, nms, scale_coords = S67.jb_runtime()
    import numpy as np
    from PIL import Image
    imgs = coco_images()
    if args.limit:
        imgs = imgs[:args.limit]
    model = attempt_load(args.weights or S67.weights_path(), map_location=args.device)
    for m in model.modules():
        if isinstance(m, torch.nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None
    stride = int(model.stride.max())
    OUT.mkdir(parents=True, exist_ok=True)
    done = {Path(json.loads(x)["image"]).name for x in open(JB_COCO)} if exists(JB_COCO) else set()
    print(f"JointBDOE on {len(imgs)} step-60 images (done {len(done)}); device {args.device}", flush=True)
    with open(JB_COCO, "a") as fo, torch.no_grad():
        for n, (i, p) in enumerate(imgs):
            if p.name in done:
                continue
            im0 = Image.open(p).convert("RGB")
            arr, _, _ = S67.letterbox(im0, S67.IMGSZ, stride)
            x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).to(args.device).float()[None] / 255.0
            det = nms(model(x, augment=True, scales=[1])[0], S67.CONF, S67.NMS_IOU, num_angles=1)[0]
            boxes = scale_coords(x.shape[2:], det[:, :4].clone(), (im0.size[1], im0.size[0])).cpu().tolist()
            dets = [{"box": [round(v, 1) for v in b], "conf": round(float(c), 4), "angle": round(float(a) * 360.0, 2)}
                    for b, c, a in zip(boxes, det[:, 4].tolist(), det[:, 6].tolist())]
            fo.write(json.dumps({"image": str(p), "image_id": i, "W": im0.size[0], "H": im0.size[1], "dets": dets}) + "\n")
            if n % 500 == 0:
                print(f"  [{n}/{len(imgs)}] {p.name}: {len(dets)} persons", flush=True)
    print(f"saved {JB_COCO}")


def cmd_generate(args, models=None):
    """step 60's generator with the JointBDOE facing for matched references; factors recorded as in step 64."""
    G = _load("s60_68g", "60_training_data.py")              # own instance: its paths are redirected below
    OUT.mkdir(parents=True, exist_ok=True)
    G.DATA, G.META, G.OUT = DATA_JB, OUT / "data_jb_meta.json", OUT    # --limit writes OUT/data_smoke.jsonl
    conv = tuple(facing_file()["convention"])
    dets = {Path(d["image"]).name: d for d in load_jsonl(JB_COCO)} if exists(JB_COCO) else {}
    wanted = [p.name for _, p in coco_images()][:args.limit or None]
    miss = [f for f in wanted if f not in dets]
    assert not miss, f"GATE FAILED: no JointBDOE record for {len(miss)} of the {len(wanted)} images (run jb first)"
    cur, src, agree = {}, Counter(), Counter()
    body_phis, calls, FAC, FAC_AMBIG, FAC_MISS = set(), [], {}, [], []
    o_fp, o_cd, o_mq = G.S54.facing_phi, G.S58.compile_direction, G.make_questions

    def fp(rec, *a, **k):
        v = o_fp(rec, *a, **k)
        if v is None:                                   # step 60's eligibility (both shoulders) is kept
            return None
        W, H, b = rec["W"], rec["H"], rec["box"]
        rb = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
        best = max(((S67.iou(rb, x["box"]), x) for x in cur["dets"] if x["conf"] >= S67.CONF), default=(0.0, None),
                   key=lambda t: t[0])
        if best[1] is not None and best[0] >= S67.MATCH_IOU:
            ang = best[1]["angle"]
            kpd = math.degrees(v) % 360
            for cv in S67.CONVENTIONS:
                agree[cv] += abs(S67.dif(S67.to_phi(ang, cv), kpd)) <= 45
            agree["n"] += 1
            src["JointBDOE"] += 1
            phi = math.radians(S67.to_phi(ang, conv))
        else:
            src["keypoint rule (no matching detection)"] += 1
            phi = v
        body_phis.add(phi)
        return phi

    def cd(it, P, phi):
        r = o_cd(it, P, phi)
        calls.append((P, phi, r[2]))
        return r

    def mq(img_id, im, *a, **k):
        cur["dets"] = dets[im["file_name"]]["dets"]
        body_phis.clear()
        calls.clear()
        q, st = o_mq(img_id, im, *a, **k)
        for x in q:
            if x["kind"] != "direction":
                continue
            m = [(P, phi) for P, phi, th in calls if phi in body_phis and round(th, 1) == x["theta_body"]
                 and round(math.hypot(P["tgt"]["x"] - P["ref"]["x"], P["tgt"]["z"] - P["ref"]["z"]), 2) == x["dist"]]
            if not m:
                FAC_MISS.append(x["id"])
                continue
            cand = [(math.degrees(phi) % 360,
                     math.degrees(math.atan2(P["tgt"]["x"] - P["ref"]["x"], P["tgt"]["z"] - P["ref"]["z"])) % 360)
                    for P, phi in m]
            if any(S64.adist(c[0], cand[0][0]) > 1 or S64.adist(c[1], cand[0][1]) > 1 for c in cand):
                FAC_AMBIG.append(x["id"])
                continue
            P, phi = m[0]
            FAC[x["id"]] = {"id": x["id"], "phi": round(cand[0][0], 2), "theta_cam": round(cand[0][1], 2),
                            "theta_rel": x["theta_body"], "ref": {k_: round(v, 3) for k_, v in P["ref"].items()},
                            "tgt": {k_: round(v, 3) for k_, v in P["tgt"].items()}, "n_match": len(m)}
        return q, st
    G.S54.facing_phi, G.S58.compile_direction, G.make_questions = fp, cd, mq
    try:
        G.cmd_generate(argparse.Namespace(limit=args.limit), models=models)
    finally:
        G.S54.facing_phi, G.S58.compile_direction, G.make_questions = o_fp, o_cd, o_mq
    path = DATA_JB if not args.limit else OUT / "data_smoke.jsonl"
    rows = load_jsonl(path)
    keep = [FAC[r["id"]] for r in rows if r["id"] in FAC]
    bad = [f["id"] for f in keep if S64.adist((f["theta_cam"] - f["phi"]) % 360, f["theta_rel"]) > 0.11]
    assert not bad, f"GATE FAILED: theta_cam - phi != theta_body for {len(bad)} questions, e.g. {bad[:3]}"
    with open(fac_jb_path(bool(args.limit)), "w") as f:
        for x in keep:
            f.write(json.dumps(x) + "\n")
    nd = sum(r["kind"] == "direction" for r in rows)
    best = max(S67.CONVENTIONS, key=lambda cv: agree[cv])
    ag = {f"{cv[0]:+d},{cv[1]}": round(100 * agree[cv] / max(1, agree["n"]), 1) for cv in S67.CONVENTIONS}
    meta = {"data": path.name, "md5": md5(path), "questions": len(rows), "direction": nd, "factors": len(keep),
            "ambiguous": len(FAC_AMBIG), "no_geometry": len(FAC_MISS), "reference_facing_source": dict(src),
            "convention": list(conv), "convention_agreement_with_keypoints_on_coco": ag,
            "gold_distribution": dict(Counter(r["options"][r["answer_body"]] for r in rows if r["kind"] == "direction"))}
    print(f"data_jb: {json.dumps(meta)}", flush=True)
    if not args.limit:
        json.dump(meta, open(GEN_META, "w"), indent=1)
        assert len(keep) >= MIN_COVER * nd, "GATE FAILED: factors for fewer than 95% of the direction questions"
        assert agree["n"] >= 100, f"GATE FAILED: only {agree['n']} references matched a JointBDOE detection"
        assert best == conv, f"GATE FAILED: on COCO the convention {best} agrees best with the keypoints, not {conv}"


def cmd_frame(args):
    S64.OUT = OUT
    S64.train_rows = frame_rows
    S64.cmd_train(argparse.Namespace(arm=args.arm, seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4))


# ------------------------------------------------------------------------------------------------------ report


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--allow-missing", action="store_true")
    r = sub.add_parser("reader")
    r.add_argument("--half", choices=HALVES, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--smoke", action="store_true")
    j = sub.add_parser("jb")
    j.add_argument("--limit", type=int, default=0)
    j.add_argument("--device", default="cuda")
    j.add_argument("--weights", default="")
    g = sub.add_parser("generate")
    g.add_argument("--limit", type=int, default=0)
    f = sub.add_parser("frame")
    f.add_argument("--arm", choices=["ptf", "direct"], required=True)
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    {"check": cmd_check, "reader": cmd_reader, "jb": cmd_jb, "generate": cmd_generate,
     "frame": cmd_frame}[args.cmd](args)


if __name__ == "__main__":
    main()

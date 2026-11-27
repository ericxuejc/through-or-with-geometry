"""
Training-data generator: relative-direction questions from RefCOCO / RefCOCO+ referring expressions on COCO
train2017, with the facing teacher, Depth Pro bearings and the 15-degree filter. The report command also records
the accuracy of the untrained VLM (zero-shot row), measured at the start of the training command.

Usage:  python scripts/60_training_data.py check      (CPU: test set 669 + 842 + 425, images, inputs; run first)
        python scripts/60_training_data.py fetch      (RefCOCO / RefCOCO+ parquet; COCO train2017 annotations, images)
        python scripts/60_training_data.py generate   (GPU: Depth Pro + Orient Anything) -> runs/distill/data.jsonl
        python scripts/60_training_data.py train --arm body --seed {0,1} [--smoke]   (GPU; its pre-training evaluation
                                                      is the zero-shot row)
        python scripts/60_training_data.py report     (CPU)
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT, load_jsonl  # noqa: E402
from gcb.paths import module_path  # noqa: E402

REF_DIR = ROOT / "data" / "raw" / "refcoco"
REF_REPOS = ["jxu124/refcoco", "jxu124/refcocoplus"]
COCO_DIR = ROOT / "data" / "coco"
ANN_ZIP = COCO_DIR / "annotations_trainval2017.zip"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
TRAIN_IMG = ROOT / "data" / "raw" / "coco_train2017"
IMG_URL = "http://images.cocodataset.org/train2017/"
OUT = ROOT / "runs" / "distill"
CAND = OUT / "candidates.json"
SUBSET = OUT / "coco_subset.json"                 # the COCO annotations of the selected images only
DATA = OUT / "data.jsonl"
META = OUT / "data_meta.json"
N_IMG = 4000
PER_IMG = 3
CENTRE_TOL = 15.0                         # degrees from one of the 8 direction centres
MIN_DIST = 0.3                            # metres between reference and target
SEL = ("V1", 0.6, None)                   # step 54's setting
IDX = {"nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4, "l_sh": 5, "r_sh": 6, "l_hip": 11, "r_hip": 12}
HOLD = {"cell phone", "cup", "bottle", "wine glass", "tennis racket", "baseball bat", "umbrella", "frisbee", "remote",
        "knife", "fork", "spoon", "banana", "donut", "hot dog", "sandwich", "toothbrush", "book", "handbag", "kite",
        "sports ball", "teddy bear", "scissors", "hair drier", "pizza", "apple", "orange", "cake", "baseball glove"}
DIR_T = ["From the perspective of {r}, where is {t} located?",
         "From {r}'s point of view, in which direction is {t}?",
         "If you were {r}, where would {t} be relative to you?",
         "From the viewpoint of {r}, where is {t} positioned?",
         "Imagine you are {r}. In which direction is {t}?"]
LIMB_T = ["Which hand is {r} using to hold the {o}?", "Which hand does {r} hold the {o} with?",
          "Which hand of {r} is holding the {o}?"]
ARMS = ["body"]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S58 = _load("s58", "viewspatial.py")
S61 = _load("s61_60", "61_debiased_benchmark.py")                 # the debiased options (one definition for steps 60 and 61)
S54 = S58.S54
D8 = S58.D8
NAME_OF = {v: k for k, v in D8.items()}


def md5_order(i):
    return hashlib.md5(f"distill{i}".encode()).hexdigest()


def phrase(caption):
    c = " ".join(caption.lower().strip().split())
    return c if c.startswith(("the ", "a ", "an ", "this ", "that ")) else "the " + c


def ang(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def gt_rec(ann, W, H):
    k = ann["keypoints"]
    x, y, w, h = ann["bbox"]
    return {"labels": list(range(17)), "kp": [[k[3 * j], k[3 * j + 1]] for j in range(17)],
            "score": [1.0 if k[3 * j + 2] > 0 else 0.0 for j in range(17)],
            "box": [x / W, y / H, (x + w) / W, (y + h) / H], "W": W, "H": H}


def h6_images():
    items = json.load(open(ROOT / "data" / "viewpoint" / "3dsr.json"))
    out = set()
    for it in items:
        stem = Path(it["image"]).stem
        if stem.isdigit():
            out.add(int(stem))
    return out


def vs_images():
    """COCO image ids of the ViewSpatial-Bench P-Rel images (file names 000000xxxxxx.jpg)."""
    return {int(Path(it["file"]).stem) for it in S58.items() if Path(it["file"]).stem.isdigit()}


def download(url, dst):
    """atomic: a partial file is never left under the final name (a later 'exists' check stays reliable)."""
    part = dst.with_name(dst.name + ".part")
    try:
        urllib.request.urlretrieve(url, part)
        os.replace(part, dst)
    finally:
        if part.exists():
            part.unlink()


# ----------------------------------------------------------------------------------------------------------- check
def cmd_check(args):
    te = test_items()
    c = Counter(it["task"] for it in te)
    dx = [it for it in te if it["task"].startswith("dx_")]
    vs = [it for it in te if it["task"].startswith("vs_")]
    h6 = [it for it in te if it["task"].startswith("h6_")]
    missing = [it["image"] for it in te if not Path(it["image"]).exists()]
    print(f"test questions {len(te)}: debiased P-Rel direction {len(dx)}, original P-Rel {len(vs)}, H6 test {len(h6)}; "
          f"tasks {dict(sorted(c.items()))}")
    print(f"test images missing: {len(missing)}" + (f" (e.g. {missing[:3]})" if missing else ""))
    assert len(dx) == 669 and len(vs) == 842 and len(h6) == 425, "GATE FAILED: test set is not 669 + 842 + 425"
    assert all(len(S61.valid(it["options"])) == 4 for it in dx), "GATE FAILED: debiased options are not crosses"
    assert not missing, "GATE FAILED: test images missing (run step 58 fetch / the H6 data setup on this machine)"
    assert all(0 <= it["answer"] < len(it["options"]) for it in te), "GATE FAILED: answer index out of range"
    conv = json.load(open(ROOT / "runs" / "rfpe" / "oa_convention.json"))
    print(f"Orient Anything convention: s_l {conv['s_l']}, s_d {conv['s_d']}; 3DSRBench COCO ids {len(h6_images())}; "
          f"ViewSpatial COCO ids {len(vs_images())}")
    print("example test items:", *(json.dumps({k: x[0][k] for k in ("id", "question", "options", "answer")})
                                     for x in (dx, vs, h6)))


# ----------------------------------------------------------------------------------------------------------- fetch
def coco_ann(name):
    path = COCO_DIR / "annotations" / f"{name}_train2017.json"
    if not path.exists():
        for attempt in range(3):
            if ANN_ZIP.exists():
                break
            COCO_DIR.mkdir(parents=True, exist_ok=True)
            print(f"downloading {ANN_URL}", flush=True)
            try:
                download(ANN_URL, ANN_ZIP)
            except Exception as e:  # noqa: BLE001
                print(f"  attempt {attempt + 1} failed: {type(e).__name__}: {e}", flush=True)
                time.sleep(30)
        assert ANN_ZIP.exists(), f"GATE FAILED: could not download {ANN_URL}"
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with zipfile.ZipFile(ANN_ZIP) as zf, zf.open(f"annotations/{name}_train2017.json") as src, open(part, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        os.replace(part, path)
    return json.load(open(path))


def refs():
    """{ann_id: {image_id, category_id, captions}} from the train splits of RefCOCO and RefCOCO+."""
    import pyarrow.parquet as pq
    out = {}
    for repo in REF_REPOS:
        files = sorted((REF_DIR / repo.split("/")[1]).rglob("*.parquet"))
        tr = [f for f in files if "train" in f.name]
        assert tr, f"GATE FAILED: no train parquet for {repo} in {REF_DIR}"
        for f in tr:
            for r in pq.read_table(f, columns=["image_id", "ann_id", "category_id", "captions", "split"]).to_pylist():
                if r["split"] != "train":
                    continue
                e = out.setdefault(r["ann_id"], {"image_id": r["image_id"], "category_id": r["category_id"], "captions": []})
                for c in r["captions"] or []:
                    c = " ".join(str(c).lower().split())
                    if len(c) >= 2 and c not in e["captions"]:
                        e["captions"].append(c)
    return out


def cmd_fetch(args):
    import socket
    from huggingface_hub import snapshot_download
    socket.setdefaulttimeout(60)                  # a stalled download fails and is retried instead of hanging the run
    for repo in REF_REPOS:
        snapshot_download(repo, repo_type="dataset", allow_patterns=["*.parquet"], local_dir=REF_DIR / repo.split("/")[1])
    R = refs()
    K = coco_ann("person_keypoints")
    kp = {a["id"]: a for a in K["annotations"] if not a["iscrowd"]}
    del K
    I = coco_ann("instances")
    imgs = {im["id"]: im for im in I["images"]}
    by_img = defaultdict(list)
    for aid, e in R.items():
        if e["captions"]:
            by_img[e["image_id"]].append(aid)
    excl = h6_images()
    vs_ids = vs_images()
    cand = []
    for i, aids in by_img.items():
        if i in excl or i not in imgs or len(aids) < 2:
            continue
        ok = [a for a in aids if R[a]["category_id"] == 1 and a in kp and kp[a]["num_keypoints"] >= 5
              and kp[a]["keypoints"][3 * 5 + 2] > 0 and kp[a]["keypoints"][3 * 6 + 2] > 0]
        if ok:
            cand.append(i)
    cand.sort(key=md5_order)
    sel = cand[:N_IMG]
    assert not set(sel) & excl, "GATE FAILED (leakage): a selected image is a 3DSRBench image"
    assert not set(sel) & vs_ids, "GATE FAILED (leakage): a selected image is a ViewSpatial-Bench image"
    TRAIN_IMG.mkdir(parents=True, exist_ok=True)

    def get(i):
        fn = imgs[i]["file_name"]
        dst = TRAIN_IMG / fn
        for attempt in range(4):
            if dst.exists() and dst.stat().st_size > 0:
                return True
            try:
                download(IMG_URL + fn, dst)
            except Exception:  # noqa: BLE001  (network errors of any kind: retry, then the gate below decides)
                time.sleep(2 ** attempt)
        return dst.exists() and dst.stat().st_size > 0
    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(get, sel))
    assert all(ok), "GATE FAILED: some COCO train2017 images could not be downloaded"
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"images": sel, "refs": {str(a): R[a] for i in sel for a in by_img[i]}}, open(CAND, "w"))
    ss = set(sel)
    json.dump({"images": [imgs[i] for i in sel], "categories": I["categories"],
               "annotations": [a for a in I["annotations"] if a["image_id"] in ss and not a["iscrowd"]],
               "keypoints": [a for a in kp.values() if a["image_id"] in ss]}, open(SUBSET, "w"))
    print(f"RefCOCO/RefCOCO+ train referents with captions: {sum(1 for e in R.values() if e['captions'])}; images with a "
          f"keypointed referred person and >= 2 referents: {len(cand)} (3DSRBench images excluded: {len(excl)}); "
          f"selected {len(sel)}; overlap with ViewSpatial / 3DSRBench images: 0 / 0; images downloaded {sum(ok)}")


# -------------------------------------------------------------------------------------------------------- generate
class Gen(S58.Models):
    """Depth Pro and Orient Anything only (step 58's loaders and calls)."""

    def __init__(self):
        import numpy as np
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.np, self.torch = np, torch
        self.dproc = AutoImageProcessor.from_pretrained("apple/DepthPro-hf")
        self.dmodel = AutoModelForDepthEstimation.from_pretrained("apple/DepthPro-hf", dtype=torch.float16).to("cuda").eval()
        self._load_oa()


def make_questions(img_id, im, anns, R, kp, cats, depth, fpx, orient, conv):
    """questions for one image; anns: referred annotations (instances) of the image."""
    W, H = im["width"], im["height"]
    rng = random.Random(img_id)
    Hh, Ww = depth.shape

    def pos(b):                                       # step 36 / 58 back-projection on the 640-px depth map
        x0, y0, x1, y1 = int(b[0] * Ww), int(b[1] * Hh), int(b[2] * Ww), int(b[3] * Hh)
        z = float(depth[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)].median())
        u = (b[0] + b[2]) / 2 * Ww
        return {"x": (u - Ww / 2) * z / fpx, "z": z}
    ent = {}
    for a in anns:
        x, y, w, h = a["bbox"]
        b = [x / W, y / H, (x + w) / W, (y + h) / H]
        ent[a["id"]] = {"box": b, "pos": pos(b), "cat": cats[a["category_id"]], "caps": R[str(a["id"])]["captions"]}
    out, stats = [], Counter()
    refs_ = [a for a in anns if a["category_id"] == 1 and a["id"] in kp and kp[a["id"]]["keypoints"][3 * 5 + 2] > 0
             and kp[a["id"]]["keypoints"][3 * 6 + 2] > 0]
    pairs = []
    for ra in refs_:
        phi_b = S54.facing_phi(gt_rec(kp[ra["id"]], W, H), *SEL, IDX)
        if phi_b is None:
            continue
        o = orient(ent[ra["id"]]["box"])
        phi_o = S58.oa_phi(o, conv)
        for ta in anns:
            if ta["id"] == ra["id"]:
                continue
            P = {"ref": ent[ra["id"]]["pos"], "tgt": ent[ta["id"]]["pos"]}
            dist = math.hypot(P["tgt"]["x"] - P["ref"]["x"], P["tgt"]["z"] - P["ref"]["z"])
            th_b = S58.compile_direction({"options": list(D8), "parse": {"ref": "r", "tgt": "t"}}, P, phi_b)[2]
            th_o = S58.compile_direction({"options": list(D8), "parse": {"ref": "r", "tgt": "t"}}, P, phi_o)[2]
            centre = (round(th_b / 45) * 45) % 360
            stats["pairs"] += 1
            if dist < MIN_DIST:
                stats["too close"] += 1
                continue
            if ang(th_b, centre) > CENTRE_TOL:
                stats["off-centre"] += 1
                continue
            pairs.append((ra, ta, th_b, th_o, centre, o["conf"], dist))
    rng.shuffle(pairs)
    for k, (ra, ta, th_b, th_o, centre, conf, dist) in enumerate(pairs[:PER_IMG]):
        rp = phrase(rng.choice(ent[ra["id"]]["caps"]))
        tp = phrase(rng.choice(ent[ta["id"]]["caps"]))
        if rp == tp:
            stats["same phrase"] += 1
            continue
        opts = [NAME_OF[(centre + d) % 360] for d in (0, 90, 180, 270)]     # the gold's cross: no structural cue
        rng.shuffle(opts)
        q = rng.choice(DIR_T).format(r=rp, t=tp)
        q = q[0].upper() + q[1:]
        out.append({"id": f"d{img_id}_{k}", "image_id": img_id, "kind": "direction", "question": q, "options": opts,
                    "answer_body": opts.index(NAME_OF[centre]), "answer_oa": S58.nearest_option(th_o, opts),
                    "theta_body": round(th_b, 1), "theta_oa": round(th_o, 1), "oa_conf": round(conf, 3),
                    "tgt_cat": ent[ta["id"]]["cat"], "dist": round(dist, 2)})
        stats["direction kept"] += 1
    # limb questions: annotated wrists and a holdable object (identical in both arms)
    for ra in refs_:
        k = kp[ra["id"]]["keypoints"]
        if not (k[3 * 9 + 2] > 0 and k[3 * 10 + 2] > 0):
            continue
        hp = ra["bbox"][3]
        objs = [a for a in im["_all"] if cats[a["category_id"]] in HOLD]
        cnt = Counter(cats[a["category_id"]] for a in objs)
        for oa_ in objs:
            if cnt[cats[oa_["category_id"]]] != 1:
                continue
            x, y, w, h = oa_["bbox"]
            box = [x, y, x + w, y + h]
            dl = S58.box_dist((k[27], k[28]), box)
            dr = S58.box_dist((k[30], k[31]), box)
            if min(dl, dr) <= 0.10 * hp and abs(dl - dr) >= 0.25 * hp:
                side = "left" if dl < dr else "right"
                rp = phrase(rng.choice(ent[ra["id"]]["caps"]))
                q = rng.choice(LIMB_T).format(r=rp, o=cats[oa_["category_id"]])
                q = q[0].upper() + q[1:]
                opts = ["left", "right"]
                out.append({"id": f"l{img_id}_{ra['id']}", "image_id": img_id, "kind": "limb", "question": q,
                            "options": opts, "answer_body": opts.index(side), "answer_oa": opts.index(side)})
                stats["limb kept"] += 1
                break
    return out, stats


def cmd_generate(args, models=None):
    from PIL import Image
    c = json.load(open(CAND))
    R = c["refs"]
    sub = json.load(open(SUBSET))
    imgs = {im["id"]: im for im in sub["images"]}
    cats = {x["id"]: x["name"] for x in sub["categories"]}
    allann = defaultdict(list)
    for a in sub["annotations"]:
        allann[a["image_id"]].append(a)
    kp = {a["id"]: a for a in sub["keypoints"]}
    conv = tuple(json.load(open(ROOT / "runs" / "rfpe" / "oa_convention.json"))[k] for k in ("s_l", "s_d"))
    M = models or Gen()
    selected = c["images"][: args.limit] if args.limit else c["images"]
    OUT.mkdir(parents=True, exist_ok=True)
    stats, rows, t0 = Counter(), [], time.time()
    for n, i in enumerate(selected):
        im = dict(imgs[i])
        im["_all"] = allann[i]
        anns = [a for a in allann[i] if str(a["id"]) in R]
        full = Image.open(TRAIN_IMG / im["file_name"]).convert("RGB")
        thumb = full.copy()
        thumb.thumbnail((640, 640))
        depth, fpx = M.depth(thumb)
        q, st = make_questions(i, im, anns, R, kp, cats, depth, fpx, lambda b: M.orient(full, b), conv)
        for x in q:
            x["image"] = str(TRAIN_IMG / im["file_name"])
        rows += q
        stats.update(st)
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(selected)} images, {len(rows)} questions ({time.time() - t0:.0f}s)", flush=True)
    path = DATA if not args.limit else OUT / "data_smoke.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "image_id"} | {"image_id": r["image_id"]}) + "\n")
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    D = [r for r in rows if r["kind"] == "direction"]
    agree = sum(r["answer_oa"] == r["answer_body"] for r in D)
    meta = {"md5": md5, "images": len(selected), "questions": len(rows), "direction": len(D), "limb": len(rows) - len(D),
            "oa_label_agrees_with_body": agree, "stats": dict(stats),
            "gold_distribution": dict(Counter(r["options"][r["answer_body"]] for r in rows))}
    if not args.limit:
        json.dump(meta, open(META, "w"), indent=1)
    print(f"generated {len(rows)} questions from {len(selected)} images ({time.time() - t0:.0f}s): {json.dumps(meta)}")


# -------------------------------------------------------------------------------------------------------- training
def test_items():
    """no facts (step 53 format): debiased P-Rel direction (669 questions, ids dx_vs*, the options of step 61), the
    original 842 P-Rel questions (ids vs*) and the 425 H6 test questions (ids h6_*; MultihopSpatial questions of the
    preliminary experiments, filtered out by every evaluation in the report)."""
    vs = [{"id": it["id"], "image": str(S58.IMG_DIR / it["file"]), "question": it["question"], "options": it["options"],
           "answer": it["answer"], "task": "vs_" + it["kind"], "rel": None, "cam": None} for it in S58.items()]
    dx = []
    for x in vs:
        if x["task"] == "vs_direction":
            opts, ans = S61.cross(x["options"][x["answer"]], x["id"])
            dx.append(dict(x, id="dx_" + x["id"], options=opts, answer=ans, task="dx_direction"))
    S53 = _load("s53_h6", "scaffold_training.py")
    _, h6 = S53.split_items()
    h6 = [{**it, "id": "h6_" + it["id"], "task": "h6_" + it["task"], "rel": None, "cam": None} for it in h6]
    return dx + vs + h6


def labels(rows, arm):
    """training labels (option indices): the body-orientation teacher's answer."""
    return [r["answer_" + arm] for r in rows]


def cmd_train(args):
    rows = load_jsonl(DATA)
    md5 = hashlib.md5(open(DATA, "rb").read()).hexdigest()
    lab = labels(rows, args.arm)
    same = sum(a == r["answer_body"] for a, r in zip(lab, rows))
    print(f"training data {DATA.name}: {len(rows)} questions, md5 {md5}; arm {args.arm} seed {args.seed}: labels equal "
          f"to the body label {same} ({100 * same / len(rows):.1f}%)", flush=True)
    tr = [{"id": r["id"], "image": r["image"], "question": r["question"], "options": r["options"],
           "answer": a, "task": r["kind"], "rel": None, "cam": None} for r, a in zip(rows, lab)]
    te = test_items()
    S53 = _load("s53", "scaffold_training.py")
    S53.split_items = lambda: (tr, te)
    S53.OUT = OUT / f"train_{args.arm}"
    S53.cmd_train(argparse.Namespace(arm="none", seed=args.seed, epochs=1, grad_accum=4, lr=1e-4, aux_weight=1.0,
                                     smoke=args.smoke))


# ---------------------------------------------------------------------------------------------------------- report


def cmd_report(args):
    """the generated training data and the accuracy of the untrained VLM; the training command evaluates the VLM on
    the test items before its first update, and only that evaluation is reported."""
    pct = lambda d, L: 100 * sum(d[i] for i in L) / max(1, len(L))  # noqa: E731
    runs = {}
    for arm in ARMS:
        for fn in sorted((OUT / f"train_{arm}").glob("s*_none.json")):
            d = json.load(open(fn))
            if not d.get("smoke"):
                runs[(d["seed"], arm)] = d
    lines = ["# Step 60: training data and the untrained VLM (Qwen3-VL-4B, zero-shot)", ""]
    metas = {w: OUT / f"data_{w}" / "data_meta.json" for w in ("A", "B")}   # data generated independently on two machines
    for w, m in metas.items():
        if m.exists():
            lines.append(f"data generated on machine {w}: {json.dumps(json.load(open(m)))}")
    if not any(m.exists() for m in metas.values()) and META.exists():
        lines.append(f"data: {json.dumps(json.load(open(META)))}")
    dfs = {w: OUT / f"data_{w}" / "data.jsonl" for w in ("A", "B")}
    if all(f.exists() for f in dfs.values()):
        key = lambda r: (r["question"], tuple(r["options"]), r["answer_body"])  # noqa: E731
        da = {r["id"]: r for r in load_jsonl(dfs["A"])}
        db = {r["id"]: r for r in load_jsonl(dfs["B"])}
        same = sum(1 for i in da if i in db and key(da[i]) == key(db[i]))
        lines.append(f"data of the two machines: A {len(da)} vs B {len(db)} questions; identical (question, options, body "
                     f"label): {same} ({100 * same / max(1, len(da)):.1f}% of A's data)")
    out = ROOT / "results" / "validation" / "distill.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not runs:
        raise SystemExit("no finished training run: the zero-shot evaluation is recorded by the train command")
    first = runs[sorted(runs)[0]]
    ids = [x["id"] for x in first["after"]]
    for k, d in runs.items():
        assert [x["id"] for x in d["after"]] == ids, f"run {k}: test items or order differ"
    task = {x["id"]: x["task"] for x in first["after"]}
    DX = [i for i in ids if task[i] == "dx_direction"]
    VS = [i for i in ids if task[i].startswith("vs_")]
    VD = [i for i in ids if task[i] == "vs_direction"]
    VL = [i for i in ids if task[i] == "vs_limb"]
    b0 = {x["id"]: float(x["correct"]) for x in first["before"]}
    lines += ["", "| seed | arm | training questions | debiased direction (669) | original P-Rel (842) | original direction | "
                  "limb |", "|---|---|---|---|---|---|---|",
              f"| - | before training (zero-shot) | - | {pct(b0, DX):.1f} | {pct(b0, VS):.1f} | {pct(b0, VD):.1f} | "
              f"{pct(b0, VL):.1f} |"]
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("fetch")
    g = sub.add_parser("generate")
    g.add_argument("--limit", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=ARMS, required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--smoke", action="store_true")
    sub.add_parser("report")
    args = ap.parse_args()
    {"check": cmd_check, "fetch": cmd_fetch, "generate": cmd_generate, "train": cmd_train,
     "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

"""
Factor readout from the reference person's entity state.

Usage:  python scripts/80_entity_readout.py boxes        (CPU; writes runs/orient80/ref_boxes.json and its meta)
        python scripts/80_entity_readout.py check        (CPU; on the server also the processor's token order)
        python scripts/80_entity_readout.py train --frac {100,0} --seed S [--smoke]   (GPU)
        python scripts/80_entity_readout.py base --seed S [--smoke]                  (GPU, diagnostic)
        python scripts/80_entity_readout.py report [--labels runs/human_facing/<labels>.json]   (CPU)
"""

import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT, load_jsonl  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient80"
REF_BOXES = OUT / "ref_boxes.json"
REF_META = OUT / "ref_boxes_meta.json"
REF_BOXES_MD5 = "2174ba777aa41ebc625cc231737ce303"   # `boxes` on CPU, 2026-11-24 (6891 of 6891 rows), before any run
JB_COCO_MD5 = "06a65b23337a0b2377d2b121ee76dee9"     # step 68's JointBDOE outputs on step 60's images (both machines)
LABELS = ROOT / "runs" / "human_facing" / "facing_labels_annotator_ddad3207171f.json"
LABELS_MD5 = "f444c5f54b195a495b96f0ed08dd4185"
FRACS, SEEDS = (100, 0), (0, 1)
PHI_TOL, DUP_IOU = 0.01, 0.9
MIN_TRAIN_BOX, MIN_TEST_BOX = 98.0, 99.0
THR_FACE, NI_MARGIN = 5.0, 2.0


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S75 = _load("s75_80", "75_readout_position.py")
S74, S72 = S75.S74, S75.S72
S68, S64, S61, S58 = S75.S68, S75.S64, S75.S61, S75.S58
S63, S60, S67 = S64.S63, S68.S60, S68.S67
K, BIN = S64.K, S64.BIN
_TEST_ITEMS = S64.test_items                         # step 64's own test items (no boxes), kept before any override


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def r4(v):
    return [round(float(a), 4) for a in v]


def valid_box(b):
    return (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
            and b[2] > b[0] and b[3] > b[1])


# ------------------------------------------------------------------------------------------- training boxes (CPU)
def templates():
    """step 60's direction templates split at the two slots: (index, prefix, middle, suffix)."""
    out = []
    for k, T in enumerate(S60.DIR_T):
        pre, rest = T.split("{r}")
        mid, suf = rest.split("{t}")
        assert pre and pre[0].isupper() and "{" not in pre + mid + suf, "a template must start with a capital, not a slot"
        out.append((k, pre, mid, suf))
    return out


def jb_coco_path():
    p = S68.JB_COCO
    if not p.exists() and (S68.OUT / "jb_coco_A.jsonl").exists():     # local copy of step 68's bundle
        p = S68.OUT / "jb_coco_A.jsonl"
    assert p.exists(), f"GATE FAILED: {p} missing"
    assert md5(p) == JB_COCO_MD5, f"GATE FAILED: {p} is not step 68's JointBDOE output"
    return p


def phi68(kp_ann, W, H, dets, conv):
    """(facing in degrees, source) of an annotated person exactly as step 68's generator computed it, or (None, None)
    when step 54's rule finds no shoulders (step 60 never makes such a person a reference)."""
    rec = S60.gt_rec(kp_ann, W, H)
    v = S60.S54.facing_phi(rec, *S60.SEL, S60.IDX)
    if v is None:
        return None, None
    b = rec["box"]
    rb = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
    best = max(((S67.iou(rb, x["box"]), x) for x in dets if x["conf"] >= S67.CONF), default=(0.0, None),
               key=lambda t: t[0])
    if best[1] is not None and best[0] >= S67.MATCH_IOU:
        return math.degrees(math.radians(S67.to_phi(best[1]["angle"], conv))) % 360, "JointBDOE"
    return math.degrees(v) % 360, "keypoint rule"


def cmd_boxes(args):
    S72.mac_copies()
    S72.gate_data()
    T = templates()
    c = json.load(open(S60.CAND))
    Rf = c["refs"]
    sub = json.load(open(S60.SUBSET))
    imgs = {im["id"]: im for im in sub["images"]}
    inst = defaultdict(list)
    for a in sub["annotations"]:
        inst[a["image_id"]].append(a)
    kp = {a["id"]: a for a in sub["keypoints"]}
    cats = {x["id"]: x["name"] for x in sub["categories"]}
    dets = {Path(d["image"]).name: d for d in load_jsonl(jb_coco_path())}
    conv = tuple(S68.facing_file()["convention"])
    fac = {x["id"]: x for x in load_jsonl(S68.fac_jb_path(False))}
    rows = [r for r in S68.data_jb_rows() if r["kind"] == "direction"]
    phr = {}

    def phrases(aid):
        if aid not in phr:
            phr[aid] = {S60.phrase(cap) for cap in Rf[str(aid)]["captions"]}
        return phr[aid]
    boxes, st, sign = {}, Counter(), Counter()
    for r in rows:
        st["direction rows"] += 1
        im = imgs[r["image_id"]]
        W, H = im["width"], im["height"]
        anns = [a for a in inst[r["image_id"]] if str(a["id"]) in Rf]       # step 60: the image's referred annotations
        refs_ = [a for a in anns if a["category_id"] == 1 and a["id"] in kp and kp[a["id"]]["keypoints"][3 * 5 + 2] > 0
                 and kp[a["id"]]["keypoints"][3 * 6 + 2] > 0]
        q = r["question"]
        cand, tcat = set(), {}
        for k, pre, mid, suf in T:
            if not (q.startswith(pre) and q.endswith(suf) and len(q) > len(pre) + len(suf)):
                continue
            body = q[len(pre):len(q) - len(suf)]
            for ra in refs_:
                for rp in phrases(ra["id"]):
                    if not body.startswith(rp + mid):
                        continue
                    tp = body[len(rp) + len(mid):]
                    tas = [ta for ta in anns if ta["id"] != ra["id"] and tp in phrases(ta["id"])]
                    if tas:
                        cand.add(ra["id"])
                        tcat.setdefault(ra["id"], set()).update(cats[ta["category_id"]] for ta in tas)
        if not cand:
            st["no reference candidate rebuilds the question"] += 1
            continue
        f = fac.get(r["id"])
        if f is None:
            st["no recorded factor"] += 1
            continue
        ok = []
        for aid in sorted(cand):
            v, src = phi68(kp[aid], W, H, dets[im["file_name"]]["dets"], conv)
            if v is not None and S64.adist(v, f["phi"]) <= PHI_TOL:
                ok.append((aid, src))
        if not ok:
            st["no candidate reproduces the recorded facing"] += 1
            continue
        bx = [S60.gt_rec(kp[aid], W, H)["box"] for aid, _ in ok]
        if len(ok) > 1:
            if min(S75.iou(bx[0], b) for b in bx[1:]) < DUP_IOU:
                st["ambiguous: several candidates reproduce the facing"] += 1
                continue
            st["several candidates with near-identical boxes (lowest id taken)"] += 1
        aid, src = ok[0]
        ia = next(a for a in anns if a["id"] == aid)
        if [round(v, 6) for v in ia["bbox"]] != [round(v, 6) for v in kp[aid]["bbox"]]:
            st["instance box differs from the keypoint box"] += 1
        boxes[r["id"]] = [round(v, 5) for v in bx[0]]
        st["recovered"] += 1
        st[f"facing source {src}"] += 1
        st[f"phrase-level reference candidates: {min(len(cand), 3)}{'+' if len(cand) >= 3 else ''}"] += 1
        st["target category consistent"] += r.get("tgt_cat") in tcat.get(aid, set())
        cx = (bx[0][0] + bx[0][2]) / 2                 # step 60's position: x = (cx - 1/2) * W_depth * z / f, z > 0
        x = fac[r["id"]]["ref"]["x"]
        if abs(cx - 0.5) >= 0.02 and abs(x) >= 0.0015:
            sign["checked"] += 1
            sign["consistent"] += (x > 0) == (cx > 0.5)
    n = st["direction rows"]
    cov = 100 * st["recovered"] / max(1, n)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"boxes": boxes}, open(REF_BOXES, "w"), sort_keys=True)
    meta = {"stats": dict(st), "position_sign_check": dict(sign), "coverage_pct": round(cov, 3), "ref_boxes_md5": md5(REF_BOXES),
            "inputs": {"candidates": md5(S60.CAND), "coco_subset": md5(S60.SUBSET), "data_jb": md5(S68.DATA_JB),
                       "factors_jb": md5(S68.fac_jb_path(False)), "jb_coco": JB_COCO_MD5}}
    json.dump(meta, open(REF_META, "w"), indent=1, sort_keys=True)
    for k_, v in sorted(st.items()):
        print(f"  {k_}: {v}")
    print(f"reference boxes for {st['recovered']} of {n} direction rows ({cov:.2f}%); reference position on the box's side of "
          f"the image centre: {sign['consistent']} of {sign['checked']} checked rows")
    print(f"saved {REF_BOXES} (md5 {md5(REF_BOXES)}): pin it as REF_BOXES_MD5 before any run")
    assert cov >= MIN_TRAIN_BOX, f"GATE FAILED: reference boxes for only {cov:.2f}% of the direction rows"


def load_ref_boxes():
    assert REF_BOXES.exists(), f"GATE FAILED: {REF_BOXES} missing (run `boxes` first)"
    assert REF_BOXES_MD5, "GATE FAILED: REF_BOXES_MD5 is not pinned"
    assert md5(REF_BOXES) == REF_BOXES_MD5, f"GATE FAILED: {REF_BOXES} is not the pinned box set"
    return json.load(open(REF_BOXES))["boxes"]


def train_rows(frac, smoke, B):
    """step 72's rows at this facing-label fraction; direction rows carry their reference box (None if not recovered)."""
    return [dict(r, ref_box=B.get(r["id"])) if r["task"] == "direction" else r for r in S72.frac_rows(frac, smoke)]


# ----------------------------------------------------------------------------------------------- test boxes (CPU)
def test_boxes():
    """{ViewSpatial direction question id: the box step 58 grounded for its parsed reference, or None}."""
    cache = S67.context()[0]
    out = {}
    for it in S58.items():
        if it["kind"] != "direction":
            continue
        p = cache.get(f"parse|{it['id']}")
        b = None
        if p and "failed" not in p and p.get("ref"):
            b = cache.get(f"box|{it['file']}|{S58.strip_article(p['ref'])}")
        out[it["id"]] = [float(v) for v in b] if valid_box(b) else None
    return out


_TI = []


def test_items():
    """step 64's test items; the direction questions (dx_ and vs_) carry the grounded box of their reference."""
    if not _TI:
        tb = test_boxes()
        for it in _TEST_ITEMS():
            if it["task"] in ("dx_direction", "vs_direction"):
                it = dict(it, ref_box=tb.get(it["id"][3:] if it["id"].startswith("dx_") else it["id"]))
            _TI.append(it)
    return _TI


# ------------------------------------------------------------------------------------------------------- check
def processor_order(proc, merge):
    """one white token cell in synthetic images whose sides are whole token cells: the cell's patch rows must be the
    4 rows of token r * W + c (row-major over the merged cells, the 2 x 2 patches of a cell adjacent)."""
    import numpy as np
    from PIL import Image
    ip = proc.image_processor
    ps, ms = int(ip.patch_size), int(getattr(ip, "merge_size", merge))
    assert ms == merge, f"GATE FAILED: processor merge size {ms} != model {merge}"
    cell, Hm, Wm = ps * ms, 15, 20
    for r, c in ((2, 7), (11, 3), (0, 19), (14, 0)):
        a = np.zeros((Hm * cell, Wm * cell, 3), dtype=np.uint8)
        a[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = 255
        o = ip(images=[Image.fromarray(a)], return_tensors="pt")
        g = [int(v) for v in o["image_grid_thw"][0]]
        assert g == [1, Hm * ms, Wm * ms], f"GATE FAILED: a {Wm * cell} x {Hm * cell} image became grid {g}"
        pv = o["pixel_values"].float()
        per = pv.reshape(Hm * Wm, ms * ms, -1)
        tok = per.mean(dim=(1, 2))
        k = int(tok.argmax())
        lo = per[k].min()
        others = per[[j for j in range(Hm * Wm) if j != k]].max()
        assert k == r * Wm + c and lo > others, f"GATE FAILED: the white cell ({r}, {c}) is token {k}, not {r * Wm + c}"
    print(f"processor token order: one white {cell}-px cell found exactly at token r * {Wm} + c in 4 synthetic "
          f"{Wm * cell} x {Hm * cell} images (patch {ps}, merge {ms})")


def cmd_check(args):
    S72.gate_data()
    import inspect
    src = inspect.getsource(S64.cmd_train)
    for needle in ('"ent": ["face", "bear"]', 'erd = make_entity_reader(model) if arm == "ent" else None',
                   'box=it.get("ref_box")', 'if arm in ("pfx", "ent"):'):
        assert needle in src, f"GATE FAILED: step 64 lacks step 80's code ({needle})"
    PR = S75.load_probes()
    print(f"probe set {md5(S75.PROBES)}: {dict(Counter(x['kind'] for x in PR['items']))}; linear-probe rows "
          f"{len(PR['linprobe_train'])}")
    # the cell rule (CPU)
    E = S64.entity_cells
    assert E([0, 0, 1, 1], 3, 4) == (list(range(12)), "box")
    assert E([0.5, 0.0, 1.0, 0.5], 2, 4) == ([2, 3], "box")                     # right half of the top row
    assert E([0.0, 0.5, 0.26, 1.0], 2, 4) == ([4], "box")                       # bottom-left cell only
    assert E([0.30, 0.30, 0.32, 0.32], 2, 4) == ([1], "tiny")                   # centre (0.31, 0.31) -> row 0, col 1
    assert E([0.9, 0.9, 1.0, 1.0], 2, 4) == ([7], "tiny")
    assert E([0.0, 0.0, 0.125, 0.25], 2, 4) == ([0], "box")                     # centres on the edges count
    print("entity-cell unit tests: OK")
    B = load_ref_boxes()
    tr = [r for r in train_rows(100, False, B) if r["theta_rel"] is not None]
    nb = sum(r["ref_box"] is not None for r in tr)
    bad = [i for i, b in B.items() if not (valid_box(b) and all(-1e-6 <= v <= 1 + 1e-6 for v in b))]
    print(f"training direction rows with a reference box: {nb} of {len(tr)} ({100 * nb / len(tr):.2f}%); invalid boxes "
          f"{len(bad)}; ref_boxes md5 {md5(REF_BOXES)}")
    assert 100 * nb / len(tr) >= MIN_TRAIN_BOX and not bad, "GATE FAILED: training boxes"
    vs, P = S74.context()
    tb = test_boxes()
    D = [i for i, r in vs.items() if r["kind"] == "direction"]
    nP = sum(tb.get(i) is not None for i in P)
    same = sum(tb.get(i) is not None and P[i]["box"] is not None and
               max(abs(a - b) for a, b in zip(tb[i], P[i]["box"])) < 1e-9 for i in P)
    print(f"test: direction questions with a grounded reference box {sum(tb.get(i) is not None for i in D)} of {len(D)}; "
          f"the {len(P)} persons {nP} (the box step 74 showed: {same})")
    assert nP >= MIN_TEST_BOX / 100 * len(P) and same == nP, "GATE FAILED: test boxes"
    te = [it for it in test_items() if it["task"] == "dx_direction"]
    assert all("ref_box" in it for it in te) and len(te) == len(D), "test items without the box field"
    try:
        from PIL import Image
        from transformers import AutoConfig, AutoProcessor
    except ImportError:
        print("token-order check skipped (no transformers here; it runs on the GPU server)")
        print("check ok")
        return
    O25 = S64._load("o25_80", "backbone.py")
    V32 = S64._load("v32_80", "prompting.py")
    cfg = AutoConfig.from_pretrained(O25.DEFAULT_MODEL)
    proc = AutoProcessor.from_pretrained(O25.DEFAULT_MODEL)
    IMG, M = int(cfg.image_token_id), int(cfg.vision_config.spatial_merge_size)
    processor_order(proc, M)
    st, cells = Counter(), []
    rows = [(it["question"], it["options"], it["image"], it["ref_box"]) for it in te[:300]] +\
           [(r["question"], r["options"], r["image"], r["ref_box"]) for r in tr[:300]]
    for q, opts, img, box in rows:
        im = Image.open(img).convert("RGB")
        im.thumbnail((640, 640))
        x = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im},
                                                                    {"type": "text", "text": V32.prompt({"question": q, "options": opts})}]}],
                                     tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        ids = x["input_ids"][0]
        pos = (ids == IMG).nonzero().flatten().tolist()
        t, gh, gw = (int(v) for v in x["image_grid_thw"][0])
        ok = t == 1 and len(pos) == (gh // M) * (gw // M) and pos[-1] - pos[0] == len(pos) - 1
        st["prompts"] += 1
        st["contiguous image block of the grid's cells"] += ok
        if box is not None:
            sel, how = S64.entity_cells(box, gh // M, gw // M)
            st[how] += 1
            cells.append(len(sel))
        else:
            st["nobox"] += 1
    cells.sort()
    print(f"real prompts: {dict(st)}; cells per box: median {cells[len(cells) // 2] if cells else '-'}, min "
          f"{cells[0] if cells else '-'}, max {cells[-1] if cells else '-'}")
    assert st["contiguous image block of the grid's cells"] == st["prompts"], "GATE FAILED: image-token block"
    print("check ok")


# ------------------------------------------------------------------------------------------------- GPU helpers
def linear_probes(model, tok, prompt_x, V32, PR, smoke, tag, B):
    """post-hoc: JointBDOE facing decodability from the frozen last-layer states at the reference's image tokens (mean),
    the reference-clause token and the last question token; step 75's protocol (LayerNorm + Linear, soft labels, AdamW
    lr 1e-3, weight decay 0.01, 300 full-batch steps, seed 0) on its 1000 training rows. Never changes the model."""
    import torch
    import torch.nn.functional as F
    t0 = time.time()
    bnd, pbnd = S64.make_boundary(tok), S64.make_prefix_boundary(tok)
    reader = S64.make_entity_reader(model)
    rows = {r["id"]: r for r in S72.frac_rows(100, smoke)}
    tr_ids = [i for i in PR["linprobe_train"] if i in rows]
    if smoke:
        tr_ids = [r["id"] for r in rows.values() if r["phi"] is not None and S64.ref_clause(r["question"])[0]][:16]
    te = {it["id"]: it for it in test_items()}
    persons = PR["persons"][:3] if smoke else PR["persons"]
    st = Counter()

    def states(L):
        H3 = {"entity": [], "clause": [], "question": []}
        with torch.no_grad():
            for q, opts, img, box in L:
                text = V32.prompt({"question": q, "options": opts})
                x = prompt_x(img, text)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(**x, output_hidden_states=True)
                ids = x["input_ids"][0].tolist()
                b = bnd(ids, q, text)
                b = len(ids) - 1 if b is None else b
                e, _ = pbnd(ids, q, text)
                if e is None or e >= b:
                    e = b
                    st["no clause token"] += 1
                pos, how = reader(x, box)
                st[how] += 1
                hs = o.hidden_states[-1][0]
                H3["entity"].append(hs[pos].float().mean(0))
                H3["clause"].append(hs[e].float())
                H3["question"].append(hs[b].float())
        return {k: torch.stack(v) for k, v in H3.items()}
    model.eval()
    X = states([(rows[i]["question"], rows[i]["options"], rows[i]["image"], B.get(i)) for i in tr_ids])
    T = states([(te[f"dx_{i}"]["question"], te[f"dx_{i}"]["options"], te[f"dx_{i}"]["image"], te[f"dx_{i}"]["ref_box"])
                for i in persons])
    Y = torch.tensor([S64.soft(rows[i]["phi"]) for i in tr_ids], device=X["entity"].device)
    out = {"n_train": len(tr_ids), "n_test": len(persons), "positions": dict(st)}
    for name in ("entity", "clause", "question"):
        Xn, Tn = X[name], T[name]
        with torch.random.fork_rng(devices=[Xn.device.index or 0] if Xn.is_cuda else []):
            torch.manual_seed(0)
            fc = torch.nn.Linear(Xn.shape[1], K).to(Xn.device)
        opt = torch.optim.AdamW(fc.parameters(), lr=S75.LP_LR, weight_decay=S75.LP_WD)
        norm = lambda Z: F.layer_norm(Z, (Z.shape[1],))  # noqa: E731
        for _ in range(S75.LP_STEPS):
            loss = -(Y * F.log_softmax(fc(norm(Xn)), -1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ptr = torch.softmax(fc(norm(Xn)), -1).tolist()
            pte = torch.softmax(fc(norm(Tn)), -1).tolist()
        acc = sum(S64.adist(S64.angle_of(pp), rows[i]["phi"]) <= 45 for pp, i in zip(ptr, tr_ids)) / max(1, len(tr_ids))
        out[name] = {"train_within45": round(100 * acc, 1), "test": {i: [round(v, 3) for v in pp] for i, pp in zip(persons, pte)}}
    print(f"[{tag}] linear probes ({time.time() - t0:.0f}s): train within 45 of JointBDOE - entity "
          f"{out['entity']['train_within45']}%, clause token {out['clause']['train_within45']}%, question token "
          f"{out['question']['train_within45']}%; positions {dict(st)}", flush=True)
    return out


def make_post(frac, B):
    def post(ctx):
        import torch
        model, heads, smoke, arm, seed = ctx["model"], ctx["heads"], ctx["smoke"], ctx["arm"], ctx["seed"]
        V32, lid = ctx["V32"], ctx["lid"]
        PR = S75.load_probes()
        te = {it["id"]: it for it in test_items()}
        items = [x for x in PR["items"] if x["kind"] in ("swap", "para")]
        if smoke:
            keep = {f"dx_{i}" for i in PR["persons"][:3]}
            items = [x for x in items if x["base"] in keep]
        model.eval()
        heads.eval()
        t0, recs = time.time(), []
        with torch.no_grad():
            for x_ in items:
                base = te[x_["base"]]
                text = V32.prompt({"question": x_["question"], "options": base["options"]})
                x = ctx["prompt_x"](base["image"], text)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(**x, output_hidden_states=True)
                lg = o.logits[0, -1].float()[lid[:len(base["options"])]]
                pf, pb, prel = ctx["dists"](ctx["state"](o, x, x_["question"], text, box=base["ref_box"]))
                ro = S64.readout(prel.tolist(), base["options"])
                recs.append({"pid": x_["pid"], "face_p": r4(pf.tolist()), "bear_p": r4(pb.tolist()), "readout": r4(ro),
                             "probs": r4(torch.softmax(lg, -1).tolist())})
        print(f"[{arm} seed {seed}] probe questions (swap, para): {len(recs)} ({time.time() - t0:.0f}s)", flush=True)
        lp = linear_probes(model, ctx["processor"].tokenizer, ctx["prompt_x"], V32, PR, smoke, f"{arm} seed {seed}", B)
        adir = ctx["out_dir"] / f"adapter_{'smoke_' if smoke else ''}s{seed}"
        model.save_pretrained(str(adir))
        torch.save({k: v.detach().float().cpu() for k, v in heads.state_dict().items()}, adir / "heads.pt")
        json.dump({"step": 80, "arm": arm, "frac": frac, "seed": seed, "smoke": smoke, "lora": "r 16, alpha 32, dropout 0.05",
                   "heads": "LayerNorm (no affine) + Linear, 16 bins",
                   "readout": "facing: mean of the last-layer states of the reference's image tokens (cell centre in the "
                              "box); bearing: last question token", "ref_boxes_md5": md5(REF_BOXES)},
                  open(adir / "config80.json", "w"), indent=1)
        print(f"[{arm} seed {seed}] adapter and heads saved to {adir}", flush=True)
        model.train()
        heads.train()
        return {"probes": recs, "linprobe": lp, "probes_md5": md5(S75.PROBES), "ref_boxes_md5": md5(REF_BOXES),
                "frac": frac, "adapter": str(adir)}
    return post


def cmd_train(args):
    S72.gate_data()
    S75.load_probes()
    B = load_ref_boxes()
    S64.OUT = OUT / f"f{args.frac}"
    S64.train_rows = lambda smoke=False: train_rows(args.frac, smoke, B)
    S64.test_items = test_items
    S64.cmd_train(argparse.Namespace(arm="ent", seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4,
                                     post=make_post(args.frac, B)))


def cmd_base(args):
    """the untrained model (LoRA B = 0, i.e. the base model): linear probes only."""
    import torch
    S72.gate_data()
    PR = S75.load_probes()
    B = load_ref_boxes()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    processor, model = S63.load_model()
    V32 = S64._load("v32_80b", "prompting.py")
    lp = linear_probes(model, processor.tokenizer, S75.make_prompt_x(processor, model.device), V32, PR, args.smoke,
                       f"base seed {args.seed}", B)
    d = OUT / "base"
    d.mkdir(parents=True, exist_ok=True)
    name = f"{'smoke_' if args.smoke else ''}s{args.seed}_base.json"
    json.dump({"arm": "base", "seed": args.seed, "smoke": args.smoke, "linprobe": lp, "probes_md5": md5(S75.PROBES),
               "ref_boxes_md5": md5(REF_BOXES)}, open(d / name, "w"))
    print(f"saved {d / name}")


# ------------------------------------------------------------------------------------------------------ report
def cmd_report(args):
    S72.mac_copies()
    PR = S75.load_probes()
    vs, P = S74.context()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    te = {it["id"]: it for it in test_items()}
    R = {}
    for f in FRACS:
        for s in SEEDS:
            R[("ent", f, s)] = S75._run(OUT / f"f{f}" / "train_ent" / f"s{s}_ent.json")
            for a in ("ptf", "pfx"):
                R[(a, f, s)] = S75._run(S75.OUT / f"f{f}" / f"train_{a}" / f"s{s}_{a}.json")
    base80 = [b for b in (S75._run(OUT / "base" / f"s{s}_base.json") for s in SEEDS) if b]
    base75 = [b for b in (S75._run(S75.OUT / "base" / f"s{s}_base.json") for s in SEEDS) if b]
    have = lambda a, f: [R[(a, f, s)] for s in SEEDS if R[(a, f, s)]]  # noqa: E731
    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    items_by = defaultdict(list)
    for x in PR["items"]:
        items_by[x["kind"]].append(x)

    def paired(a, b):
        L = [i for i in a if i in b]
        if not L:
            return None
        dd = [a[i] - b[i] for i in L]
        lo, hi = S58.boot(dd)
        return 100 * sum(dd) / len(dd), lo, hi, len(L)

    def facing(a, f, ref):
        o = {}
        for i in persons:
            if i not in ref:
                continue
            v = [float(S64.adist(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]), ref[i]) <= 45) for Rr in have(a, f)
                 if "face_p" in Rr["items"].get(f"dx_{i}", {})]
            if v:
                o[i] = sum(v) / len(v)
        return o

    def qa(a, f, how="readout", ids=None):
        o = {}
        for i in (D if ids is None else ids):
            v = []
            for Rr in have(a, f):
                x = Rr["items"].get(f"dx_{i}")
                if x:
                    v.append(float((am(x["readout"]) if how == "readout" else am(x["probs"]) if how == "letters"
                                    else x["fused_pred"]) == x["answer"]))
            if v:
                o[i] = sum(v) / len(v)
        return o

    def moved(a, f, kind):
        mv, tv, mx = defaultdict(list), defaultdict(list), 0.0
        for Rr in have(a, f):
            for x in items_by[kind]:
                pr, b = Rr["probes"].get(x["pid"]), Rr["items"].get(x["base"])
                if not pr or not b or "face_p" not in b:
                    continue
                i = x["base"][3:]
                mv[i].append(float(S64.adist(S64.angle_of(pr["face_p"]), S64.angle_of(b["face_p"])) >= 45 - 1e-9))
                t = 0.5 * sum(abs(u - v) for u, v in zip(pr["face_p"], b["face_p"]))
                tv[i].append(t)
                mx = max(mx, t)
        return {i: sum(v) / len(v) for i, v in mv.items()}, {i: sum(v) / len(v) for i, v in tv.items()}, mx
    jb = {i: P[i]["jb"] for i in P}
    lab = Path(args.labels) if args.labels else LABELS
    HUM = {}
    if lab.exists():
        assert md5(lab) == LABELS_MD5 or args.labels, f"GATE FAILED: {lab} is not step 74's primary label file"
        _, first, _ = S74.load_labels(lab)
        HUM = {i: S74.KEY_ANGLE[L["key"]] for i, L in first.items() if i in P and S74.KEY_ANGLE[L["key"]] is not None}
    lines = ["# Step 80: entity-anchored facing", ""]
    miss = [k for k in [("ent", 0, s) for s in SEEDS] + [("ptf", 0, s) for s in SEEDS] if R[k] is None]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing {miss}", ""]
    lines.append(f"Human labels: {lab.name} ({len(HUM)} persons); JointBDOE: {len(persons)} persons; QA: {len(D)} questions; "
                 f"probe set {md5(S75.PROBES)}")

    def verdict(r, need):
        if r is None:
            return "INCOMPLETE"
        if [k for k in need if R[k] is None]:
            return "PRELIMINARY"
        return "SUPPORTED" if (r[0] >= THR_FACE and r[1] > 0) else ("NOT SUPPORTED" if r[0] <= 0 else "AMBIGUOUS (not rescued)")
    need = [("ent", 0, s) for s in SEEDS] + [("ptf", 0, s) for s in SEEDS]
    fmt = lambda r: f"{r[0]:+.1f} points (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]})"  # noqa: E731
    if have("ent", 0) and have("ptf", 0):
        r = paired(facing("ent", 0, HUM), facing("ptf", 0, HUM)) if HUM else None
        lines.append("E1 (primary) facing within 45 of the human label, ent 0% - ptf 0%: " +
                     (f"{fmt(r)} -> {verdict(r, need)}" if r else "PENDING (no human labels)"))
        r = paired(facing("ent", 0, jb), facing("ptf", 0, jb))
        lines.append(f"E2 facing within 45 of JointBDOE, ent 0% - ptf 0%: {fmt(r)} -> {verdict(r, need)}")
        r = paired(qa("ent", 0), qa("ptf", 0))
        ni = "PRELIMINARY" if [k for k in need if R[k] is None] else\
            ("NON-INFERIOR" if r[1] > -NI_MARGIN else ("INFERIOR" if r[2] < -NI_MARGIN else "INCONCLUSIVE"))
        lines.append(f"E3 QA (readout, {len(D)}), ent 0% - ptf 0%: {r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]}) "
                     f"-> {ni}; CI excludes 0: {'yes' if r[1] > 0 or r[2] < 0 else 'no'}")
        if have("pfx", 0) and HUM:
            r = paired(facing("ent", 0, HUM), facing("pfx", 0, HUM))
            lines.append(f"E4 facing within 45 of the human label, ent 0% - pfx 0%: {fmt(r)} -> "
                         f"{verdict(r, [('ent', 0, s) for s in SEEDS] + [('pfx', 0, s) for s in SEEDS])}")
        else:
            lines.append("E4: INCOMPLETE (no pfx 0% run or no human labels)")
    else:
        lines.append("E1-E4: no ent 0% or ptf 0% run (yet)")
    # ---- report-only
    lines += ["", "Report-only:", "", "| arm | facing labels | QA letters | QA readout | QA fused | facing vs JointBDOE | "
              "facing vs human | swap moved | para moved | max TV (swap, para) | para QA (readout) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ("ptf", "pfx", "ent"):
        for f in FRACS:
            if not have(a, f):
                continue
            sm, _, smx = moved(a, f, "swap")
            pm, _, pmx = moved(a, f, "para")
            pq = []
            for Rr in have(a, f):
                for x in items_by["para"]:
                    pr = Rr["probes"].get(x["pid"])
                    if pr:
                        pq.append(float(am(pr["readout"]) == te[x["base"]]["answer"]))
            hv = f"{pct(facing(a, f, HUM)):.1f}" if HUM else "-"
            lines.append(f"| {a} | {f}% | {pct(qa(a, f, 'letters')):.1f} | {pct(qa(a, f)):.1f} | {pct(qa(a, f, 'fused')):.1f} | "
                         f"{pct(facing(a, f, jb)):.1f} | {hv} | {pct(sm):.1f} | {pct(pm):.1f} | {smx:.4f}, {pmx:.4f} | "
                         f"{100 * sum(pq) / max(1, len(pq)):.1f} |")
    for f in FRACS:
        for a in ("ptf", "pfx"):
            if have("ent", f) and have(a, f):
                for name, ref in (("human", HUM), ("JointBDOE", jb)):
                    r = paired(facing("ent", f, ref), facing(a, f, ref)) if ref else None
                    if r:
                        lines.append(f"  facing vs {name}, ent {f}% - {a} {f}%: {fmt(r)}")
                r = paired(qa("ent", f), qa(a, f))
                if r:
                    lines.append(f"  QA readout, ent {f}% - {a} {f}%: {r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]})")
    pers = [i for i in D if vs[i]["ref_kind"] == "person"]
    rest = [i for i in D if vs[i]["ref_kind"] != "person"]
    for f in FRACS:
        if have("ent", f):
            lines.append(f"  ent {f}% QA readout by reference: person (n {len(pers)}) {pct(qa('ent', f, ids=pers)):.1f}, other "
                         f"(n {len(rest)}) {pct(qa('ent', f, ids=rest)):.1f}; ptf {f}%: {pct(qa('ptf', f, ids=pers)):.1f}, "
                         f"{pct(qa('ptf', f, ids=rest)):.1f}")
            for Rr in have("ent", f):
                d = Rr["d"]
                fh = [float(S64.adist(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]), HUM[i]) <= 45) for i in persons if i in HUM]
                lines.append(f"  ent {f}% seed {d['seed']}: QA readout {100 * sum(am(Rr['items'][f'dx_{i}']['readout']) == Rr['items'][f'dx_{i}']['answer'] for i in D) / len(D):.1f}; "
                             f"facing vs human {100 * sum(fh) / max(1, len(fh)):.1f}; entity readouts {d.get('entity_readouts')} "
                             f"(box {d.get('entity_box')}, tiny {d.get('entity_tiny')}, nobox {d.get('entity_nobox')}); M-RoPE "
                             f"order checked on {d.get('rope_checked')} prompts; positions in the linear probes "
                             f"{(Rr['lp'] or {}).get('positions')}")
    # linear probes
    for name, Ls, toks in [(f"ent {f}%", [Rr["lp"] for Rr in have("ent", f) if Rr.get("lp")], ("entity", "clause", "question"))
                           for f in FRACS] +\
                          [("base (untrained), step 80", [b["lp"] for b in base80 if b.get("lp")], ("entity", "clause", "question")),
                           ("base (untrained), step 75", [b["lp"] for b in base75 if b.get("lp")], ("clause", "question"))]:
        if not Ls:
            continue
        cells = []
        for tokn in toks:
            o, oh = {}, {}
            for i in persons:
                v = [float(S64.adist(S64.angle_of(L[tokn]["test"][i]), jb[i]) <= 45) for L in Ls if i in L[tokn]["test"]]
                if v:
                    o[i] = sum(v) / len(v)
                if i in HUM:
                    v = [float(S64.adist(S64.angle_of(L[tokn]["test"][i]), HUM[i]) <= 45) for L in Ls if i in L[tokn]["test"]]
                    if v:
                        oh[i] = sum(v) / len(v)
            cells.append(f"{tokn}: vs JointBDOE {pct(o):.1f}%" + (f", vs human {pct(oh):.1f}%" if oh else "") +
                         f" (train {sum(L[tokn]['train_within45'] for L in Ls) / len(Ls):.1f}%)")
        lines.append(f"Linear probe, {name}: " + "; ".join(cells))
    # boxes
    if REF_META.exists():
        m = json.load(open(REF_META))
        lines.append(f"Training boxes: {m['coverage_pct']}% of the direction rows; {json.dumps(m['stats'], sort_keys=True)}; "
                     f"position-side check {m['position_sign_check']}")
    tb = {i: te[f"dx_{i}"]["ref_box"] for i in D}
    lines.append(f"Test boxes: {sum(v is not None for v in tb.values())} of {len(D)} questions; persons {sum(tb[i] is not None for i in P)} "
                 f"of {len(P)}; human-labelled persons {sum(tb[i] is not None for i in HUM)} of {len(HUM)}")
    # transfer to the camera-orientation questions of step 74's persons
    if HUM and (have("ent", 0) or have("ent", 100)):
        S78 = _load("s78_80", "factor_reuse.py")
        co = {it["id"]: it for it in S78.items()}
        match = {}
        for i in HUM:
            ref = P[i]["ref"].lower()
            c = [q for q, it in co.items() if it["file"] == P[i]["file"] and ref in it["question"].lower()]
            if len(c) == 1:
                match[i] = c[0]
        prior = sum(S78.prior_pred(co[q]["options"]) == co[q]["answer"] for q in match.values())
        gold_h = sum(S64.adist(S64.D8[co[q]["options"][co[q]["answer"]]], HUM[i]) <= 45 for i, q in match.items())
        lines += ["", f"Transfer to the camera-orientation questions naming step 74's persons (n {len(match)}; benchmark label "
                      f"within 45 of the human label {100 * gold_h / max(1, len(match)):.1f}%; 'always facing the camera' "
                      f"{100 * prior / max(1, len(match)):.1f}% of the benchmark labels):"]
        for f in FRACS:
            bench, hum, n = 0, 0, 0
            for Rr in have("ent", f):
                for i, q in match.items():
                    x = Rr["items"].get(f"dx_{i}")
                    if not x or "face_p" not in x:
                        continue
                    k = am(S64.readout(x["face_p"], co[q]["options"]))
                    bench += k == co[q]["answer"]
                    hum += S64.adist(S64.D8[co[q]["options"][k]], HUM[i]) <= 45
                    n += 1
            if n:
                lines.append(f"  ent {f}% facing (P-Rel entity state) scored with the camera-orientation options: benchmark "
                             f"label {100 * bench / n:.1f}%, human label {100 * hum / n:.1f}% (question-runs {n})")
            bench, hum, n = 0, 0, 0
            for s in SEEDS:
                p = S78.OUT / f"ptf_f{f}_s{s}.json"
                if not p.exists():
                    continue
                Rq = {x["id"]: x for x in json.load(open(p))["items"]}
                for i, q in match.items():
                    if q in Rq:
                        bench += Rq[q]["facing"] == co[q]["answer"]
                        hum += S64.adist(S64.D8[co[q]["options"][Rq[q]["facing"]]], HUM[i]) <= 45
                        n += 1
            if n:
                lines.append(f"  ptf {f}% facing readout on the camera-orientation question (step 78): benchmark label "
                             f"{100 * bench / n:.1f}%, human label {100 * hum / n:.1f}% (question-runs {n})")
    out = ROOT / "results" / "validation" / "entity_anchor.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("boxes")
    sub.add_parser("check")
    p = sub.add_parser("train")
    p.add_argument("--frac", type=int, choices=FRACS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("base")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--labels")
    args = ap.parse_args()
    {"boxes": cmd_boxes, "check": cmd_check, "train": cmd_train, "base": cmd_base, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

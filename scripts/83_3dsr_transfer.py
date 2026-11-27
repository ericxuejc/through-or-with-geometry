"""
Transfer to the person-perspective questions of 3DSRBench without fine-tuning on that benchmark.

Usage:  python scripts/83_3dsr_transfer.py fetch                     (server: downloads 3DSRBench's images if absent)
        python scripts/83_3dsr_transfer.py check                     (CPU)
        python scripts/83_3dsr_transfer.py eval --seed S [--base] [--smoke]   (GPU; the seed's adapters; --base: the
                                                                      untrained 4B and 2B, letters only)
        python scripts/83_3dsr_transfer.py report                    (CPU)
"""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient83"
DATA = ROOT / "data" / "viewpoint" / "3dsr.json"
DATA_MD5 = "a1dc68b4c211ae50a71472507d03b3ac"
IMG_ROOT = ROOT / "data" / "viewpoint" / "3dsr" / "images"
PRE = "Consider the real-world 3D locations and orientations of the objects. "
PATS = {
    "orientation_on_the_left": re.compile(r"If I stand at (?P<x>.+?)'s position facing where it is facing, is (?P<y>.+?) "
                                          r"on the left or right of me\?"),
    "orientation_in_front_of": re.compile(r"If I stand at (?P<x>.+?)'s position facing where it is facing, is (?P<y>.+?) "
                                          r"in front of me or behind me\?"),
    "orientation_viewpoint": re.compile(r"Which side of (?P<x>.+?) is facing the camera\?"),
    "multi_object_viewpoint_towards_object": re.compile(r"Which side of (?P<x>.+?) is facing (?P<y>.+?)\?"),
}
TASKS = tuple(PATS)
VIEW = "orientation_viewpoint"
MAP = {"on the left": "left", "on the right": "right", "in front of": "front", "behind": "back",
       "front": "front", "left": "left", "back": "back", "right": "right"}
SEEDS = (0, 1)
THR = 2.0
RELOAD_N, RELOAD_MIN = 100, 95.0
ROT_TAGS = ("base4b", "base2b", "4b_aux_f0", "2b_aux_f0", "4b_ptf_f0")   # models whose letters are asked in every rotation


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S82 = _load("s82_83", "82_second_backbone.py")
S81, S75, S74, S72 = S82.S81, S82.S75, S82.S74, S82.S72
S68, S64, S61, S58 = S82.S68, S82.S64, S82.S61, S82.S58
K, BIN = S64.K, S64.BIN


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def am(p):
    return max(range(len(p)), key=lambda k: p[k])


def r4(v):
    return [round(float(a), 4) for a in v]


# ------------------------------------------------------------------------------------------------------------ items
def items3d():
    """the four question types: (items, dropped-from-'ours' ids, unparsed ids)."""
    assert md5(DATA) == DATA_MD5, f"GATE FAILED: {DATA} is not step 32's 3DSRBench file"
    out, drop, bad = [], [], []
    for it in json.load(open(DATA)):
        t = it["task"]
        if t not in PATS:
            continue
        q = it["question"]
        body = q[len(PRE):] if q.startswith(PRE) else q
        m = PATS[t].fullmatch(body.strip())
        if not m:
            bad.append(it["id"])
            continue
        x = m.group("x").strip()
        y = m.group("y").strip() if "y" in m.groupdict() else None
        opts = [MAP[o] for o in it["options"]]
        ours = f"From the perspective of {x}, where is the camera located?" if t == VIEW else\
            f"From the perspective of {x}, where is {y} located?"
        if S64.ref_clause(ours)[1] != x:
            drop.append(it["id"])
            ours = None
        out.append({"id": it["id"], "task": t, "image": it["image"], "file": Path(it["image"]).name, "orig": q,
                    "orig_options": it["options"], "ours": ours, "options": opts, "answer": it["answer"], "x": x, "y": y,
                    "kind": S58.ref_kind(S58.strip_article(x))})
    return out, drop, bad


def image_path(it):
    """the item's image: its recorded path, else under data/viewpoint/3dsr/images; None if absent (or not readable here)."""
    try:
        p = Path(it["image"])
        if p.exists():
            return p
    except OSError:
        pass
    try:
        for c in sorted(IMG_ROOT.glob(f"**/{it['file']}")) if IMG_ROOT.exists() else []:
            return c
    except OSError:
        pass
    return None


def training_files():
    files = {Path(r["image"]).name for r in S68.frame_rows(False)}
    files |= {Path(json.loads(line)["image"]).name for line in open(S64.S60.DATA)}
    return files


def model_list(seed):
    """(tag, model id, arm, adapter dir, run json) of the seed's adapters, in evaluation order."""
    m4, m2 = S64._load("o25_83m", "backbone.py").DEFAULT_MODEL, S82.MODEL
    L = []
    for arm, frac in (("ptf", 0), ("ptf", 100), ("pfx", 0), ("pfx", 100)):
        d = S75.OUT / f"f{frac}" / f"train_{arm}"
        L.append((f"4b_{arm}_f{frac}", m4, arm, d / f"adapter_s{seed}", d / f"s{seed}_{arm}.json"))
    for cond, (sub, arm) in S81.CONDS.items():
        d = S81.OUT / sub / f"train_{arm}"
        tag = {"psd-aux": "4b_psdaux", "psd-ptf": "4b_psdptf", "aux0": "4b_aux_f0"}[cond]
        L.append((tag, m4, arm, d / f"adapter_s{seed}", d / f"s{seed}_{arm}.json"))
    for arm, frac in S82.RUNS:
        d = S82.OUT / f"f{frac}" / f"train_{arm}"
        L.append((f"2b_{arm}_f{frac}", m2, arm, d / f"adapter_s{seed}", d / f"s{seed}_{arm}.json"))
    return L


# ------------------------------------------------------------------------------------------------------- commands
def cmd_fetch(args):
    """3DSRBench's images, exactly as step 32 got them (ccvl/3DSRBench coco_images.zip), only if some are missing."""
    its, _, _ = items3d()
    miss = [it for it in its if image_path(it) is None]
    if not miss:
        print(f"3DSRBench images: all {len(its)} present")
        return
    import zipfile
    from huggingface_hub import hf_hub_download
    z = hf_hub_download("ccvl/3DSRBench", "coco_images.zip", repo_type="dataset", local_dir=ROOT / "data" / "viewpoint" / "3dsr")
    with zipfile.ZipFile(z) as f:
        f.extractall(IMG_ROOT)
    miss = [it for it in its if image_path(it) is None]
    print(f"3DSRBench images fetched; still missing {len(miss)} of {len(its)}")


def cmd_check(args):
    S72.mac_copies()
    its, drop, bad = items3d()
    print(f"3DSRBench questions of the four types: {len(its)} parsed, {len(bad)} unparsed; dropped from 'ours' (reference "
          f"not parsed back from the clause): {len(drop)}")
    assert not bad and len(its) == 4 * 175, "GATE FAILED: every question of the four types must parse"
    kinds = Counter((it["task"], it["kind"]) for it in its)
    for t in TASKS:
        print(f"  {t}: person {kinds[(t, 'person')]}, animal {kinds[(t, 'animal')]}, other {kinds[(t, 'other')]}")
    P = [it for it in its if it["kind"] == "person"]
    print(f"person references: {len(P)}; their 'ours' phrasing kept for {sum(it['ours'] is not None for it in P)}")
    tr = training_files()
    ov = {it["file"] for it in its} & tr
    print(f"images: {len({it['file'] for it in its})}; overlap with our training images ({len(tr)}): {len(ov)}")
    assert not ov, "GATE FAILED: a 3DSRBench image is one of our training images"
    for t in TASKS:
        L = [it for it in P if it["task"] == t]
        g = Counter(it["options"][it["answer"]] for it in L)
        print(f"  {t} (persons): gold {dict(g)}; majority-answer prior {100 * max(g.values()) / max(1, len(L)):.1f}%; "
              f"'A' prior {100 * sum(it['answer'] == 0 for it in L) / max(1, len(L)):.1f}%")
    for t in TASKS:
        it = next(i for i in P if i["task"] == t)
        print(f"  e.g. {it['orig']!r} {it['orig_options']}\n    -> {it['ours']!r} {it['options']} gold {it['options'][it['answer']]!r}")
    # the readout's option sectors for the two binary types: each option gets one half of the circle
    for opts in (["left", "right"], ["front", "back"]):
        W = S64.sectors(opts)
        print(f"  sectors {opts}: " + "; ".join(f"{o} {sum(W[j]) * BIN:.1f} deg" for j, o in enumerate(opts)))
        assert all(abs(sum(W[j]) * BIN - 180) < 1e-6 for j in range(2)), "GATE FAILED: binary sectors are not halves"
    # facing-only answer frame: camera bearing 180 -> answer frame 180 - facing
    for phi, want in ((180, "front"), (0, "back"), (90, "right"), (270, "left")):
        pr = S64.compose_py(S64.soft(phi), onehot(180))
        got = ["front", "left", "back", "right"][am(S64.readout(pr, ["front", "left", "back", "right"]))]
        assert got == want, f"GATE FAILED: facing {phi} should put the camera {want}, got {got}"
    print("  facing-only readout: facing the camera -> front, away -> back, facing image-right -> right, image-left -> left")
    have = sum(image_path(it) is not None for it in its)
    print(f"images on this machine: {have} of {len(its)}")
    print("check ok")


def onehot(theta):
    v = [0.0] * K
    v[round(theta / BIN) % K] = 1.0
    return v


def cmd_eval(args):
    import torch
    import torch.nn as nn
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    O25 = S64._load("o25_83", "backbone.py")
    V32 = S64._load("v32_83", "prompting.py")
    its, _, _ = items3d()
    miss = [it["id"] for it in its if image_path(it) is None]
    assert not miss, f"GATE FAILED: {len(miss)} 3DSRBench images missing on this machine (run `fetch`)"
    if args.smoke:
        its = [it for t in TASKS for it in [i for i in its if i["task"] == t and i["kind"] == "person"][:2]]
    processor = AutoProcessor.from_pretrained(O25.DEFAULT_MODEL)       # the 2B's processor is identical (step 82 check)
    tok = processor.tokenizer
    lid = [tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"]
    bnd, pbnd = S64.make_boundary(tok), S64.make_prefix_boundary(tok)
    te = S64.test_items()
    OUT.mkdir(parents=True, exist_ok=True)
    tag_s = "smoke_" if args.smoke else ""
    prompt_x = None

    def load_base(mid):
        m = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda")
        m.config.use_cache = False
        return m.eval()

    def make_heads(model, arm, adir):
        cfg = getattr(model.config, "text_config", model.config)

        class Head(nn.Module):                                 # step 64's head
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(cfg.hidden_size, elementwise_affine=False)
                self.fc = nn.Linear(cfg.hidden_size, K)

            def forward(self, h):
                return self.fc(self.norm(h))
        names = {"ptf": ["face", "bear"], "pfx": ["face", "bear"], "aux": ["face", "bear", "rel"], "mlp": ["face", "bear"]}[arm]
        heads = nn.ModuleDict({n: Head() for n in names})
        if arm == "mlp":
            heads["comb"] = nn.Sequential(nn.Linear(2 * K, S64.MLP_H), nn.GELU(), nn.Linear(S64.MLP_H, K))
        heads.load_state_dict(torch.load(adir / "heads.pt", map_location="cpu"))
        return heads.to(model.device).float().eval()

    cnt = Counter()

    def forward(model, q, opts, image):
        text = V32.prompt({"question": q, "options": opts})
        x = prompt_x(image, text)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**x, output_hidden_states=True)
        ids = x["input_ids"][0].tolist()
        b = bnd(ids, q, text)
        if b is None:
            cnt["question-token fallbacks"] += 1
            b = len(ids) - 1
        e, _ = pbnd(ids, q, text)
        if e is None or e >= b:
            e = None
        hs = out.hidden_states[-1][0]
        lg = out.logits[0, -1].float()[lid[:len(opts)]]
        return hs[b].float(), (hs[e].float() if e is not None else None), torch.softmax(lg, -1).tolist()

    def dists(arm, heads, hq, hc):
        with torch.no_grad():
            hf = hq
            if arm == "pfx":
                if hc is None:
                    cnt["reference-clause fallbacks"] += 1
                else:
                    hf = hc
            pf = torch.softmax(heads["face"](hf), -1)
            pb = torch.softmax(heads["bear"](hq), -1)
            if arm in ("ptf", "pfx"):
                own = S64.compose_py(pf.tolist(), pb.tolist())
            elif arm == "aux":
                own = torch.softmax(heads["rel"](hq), -1).tolist()
            else:
                own = torch.softmax(heads["comb"](torch.cat([pf, pb])), -1).tolist()
        return pf.tolist(), pb.tolist(), own

    def evaluate(model, arm, heads, rot):
        recs = []
        for it in its:
            for ph in ("orig", "ours"):
                q = it["orig"] if ph == "orig" else it["ours"]
                if q is None:
                    continue
                o_show = it["orig_options"] if ph == "orig" else it["options"]
                hq, hc, pr = forward(model, q, o_show, it["image_path"])
                rec = {"id": it["id"], "task": it["task"], "kind": it["kind"], "ph": ph, "answer": it["answer"],
                       "letters": am(pr), "probs": r4(pr)}
                if heads is not None:
                    pf, pb, own = dists(arm, heads, hq, hc)
                    opts = it["options"]
                    comp = S64.compose_py(pf, pb)
                    face_only = S64.compose_py(pf, onehot(180))
                    const = S64.compose_py(onehot(180), onehot(180) if it["task"] == VIEW else pb)
                    main = face_only if it["task"] == VIEW else own
                    rec.update({"readout": am(S64.readout(main, opts)), "own": am(S64.readout(own, opts)),
                                "comp": am(S64.readout(comp, opts)), "face_only": am(S64.readout(face_only, opts)),
                                "const": am(S64.readout(const, opts)), "face": S64.angle_of(pf), "bear": S64.angle_of(pb),
                                "face_p": r4(pf), "bear_p": r4(pb)})
                if rot and it["kind"] == "person":
                    n = len(o_show)
                    rp = [rec["letters"] == it["answer"]]
                    for r in range(1, n):
                        o_r = o_show[r:] + o_show[:r]
                        _, _, p_r = forward(model, q, o_r, it["image_path"])
                        rp.append((am(p_r) + r) % n == it["answer"])     # rotated option j is original option (j + r) % n
                    rec["rot_correct"] = [bool(v) for v in rp]
                recs.append(rec)
        return recs

    for it in its:
        it["image_path"] = str(image_path(it))

    def run_base(tag, mid, dst):
        nonlocal prompt_x
        t0 = time.time()
        cnt.clear()
        model = load_base(mid)
        prompt_x = S75.make_prompt_x(processor, model.device)
        recs = evaluate(model, None, None, True)
        json.dump({"model": mid, "tag": tag, "smoke": args.smoke, "items": recs, "counts": dict(cnt)}, open(dst, "w"))
        P = [r for r in recs if r["kind"] == "person"]
        for ph in ("orig", "ours"):
            L = [r for r in P if r["ph"] == ph]
            print(f"[{tag}] persons, {ph}: letters {100 * sum(r['letters'] == r['answer'] for r in L) / max(1, len(L)):.1f}% "
                  f"(rotation-averaged {100 * sum(sum(r['rot_correct']) / len(r['rot_correct']) for r in L) / max(1, len(L)):.1f}%) "
                  f"on {len(L)} ({time.time() - t0:.0f}s)", flush=True)

    def run_adapter(tag, mid, arm, adir, rj, dst):
        """True if evaluated; False if the reload gate failed."""
        nonlocal prompt_x
        t0 = time.time()
        cnt.clear()
        model = PeftModel.from_pretrained(load_base(mid), str(adir)).eval()
        heads = make_heads(model, arm, adir)
        prompt_x = S75.make_prompt_x(processor, model.device)
        saved = {x["id"]: x for x in json.load(open(rj))["after"]}
        chk = [it for it in te if it["id"] in saved and "readout_pred" in saved[it["id"]]][:RELOAD_N]
        ok_r = ok_f = 0
        for it in chk:
            hq, hc, _ = forward(model, it["question"], it["options"], it["image"])
            pf, pb, own = dists(arm, heads, hq, hc)
            ok_r += am(S64.readout(own, it["options"])) == saved[it["id"]]["readout_pred"]
            ok_f += S64.angle_of(pf) == saved[it["id"]]["face"]
        ra, fa = 100 * ok_r / max(1, len(chk)), 100 * ok_f / max(1, len(chk))
        print(f"[{tag} seed {args.seed}] reload check on {len(chk)} P-Rel questions: readout answer {ra:.1f}%, facing argmax "
              f"{fa:.1f}% the same as the saved run", flush=True)
        if not chk or ra < RELOAD_MIN or fa < RELOAD_MIN:
            print(f"[{tag} seed {args.seed}] GATE FAILED: the reloaded model does not reproduce its run; not evaluated", flush=True)
            return False
        cnt.clear()
        recs = evaluate(model, arm, heads, tag in ROT_TAGS)
        json.dump({"tag": tag, "model": mid, "arm": arm, "seed": args.seed, "smoke": args.smoke, "adapter": str(adir),
                   "reload": {"n": len(chk), "readout": ra, "facing": fa}, "counts": dict(cnt), "items": recs},
                  open(dst, "w"))
        P = [r for r in recs if r["kind"] == "person"]
        s = []
        for ph in ("ours", "orig"):
            L = [r for r in P if r["ph"] == ph]
            s.append(f"{ph}: readout {100 * sum(r['readout'] == r['answer'] for r in L) / max(1, len(L)):.1f}%, const facing "
                     f"{100 * sum(r['const'] == r['answer'] for r in L) / max(1, len(L)):.1f}%, letters "
                     f"{100 * sum(r['letters'] == r['answer'] for r in L) / max(1, len(L)):.1f}%")
        print(f"[{tag} seed {args.seed}] persons ({len(P) // 2}): " + " | ".join(s) + f"; {dict(cnt) or 'no fallbacks'} "
              f"({time.time() - t0:.0f}s)", flush=True)
        return True

    t_all = time.time()
    if args.base:
        for tag, mid in (("base4b", O25.DEFAULT_MODEL), ("base2b", S82.MODEL)):
            dst = OUT / f"{tag_s}{tag}.json"
            if dst.exists() and not args.smoke:
                print(f"[{tag}] already evaluated: skipped", flush=True)
                continue
            try:
                run_base(tag, mid, dst)
            except Exception as e:                      # one model's failure must not stop the others (smoke: it does)
                if args.smoke:
                    raise
                print(f"[{tag}] FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            torch.cuda.empty_cache()
    for tag, mid, arm, adir, rj in model_list(args.seed):
        dst = OUT / f"{tag_s}{tag}_s{args.seed}.json"
        if dst.exists() and not args.smoke:
            print(f"[{tag} seed {args.seed}] already evaluated: skipped", flush=True)
            continue
        if not (adir / "heads.pt").exists() or not rj.exists():
            print(f"[{tag} seed {args.seed}] no saved adapter / run at {adir}: skipped", flush=True)
            continue
        try:
            ok = run_adapter(tag, mid, arm, adir, rj, dst)
        except Exception as e:
            if args.smoke:
                raise
            print(f"[{tag} seed {args.seed}] FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            ok = False
        torch.cuda.empty_cache()
        if args.smoke and ok:
            break                                        # smoke: one adapter is enough to exercise the pipeline
    print(f"eval done ({time.time() - t_all:.0f}s)")


# ------------------------------------------------------------------------------------------------------ report
def cmd_report(args):
    its, drop, _ = items3d()
    by = {it["id"]: it for it in its}
    persons = [it["id"] for it in its if it["kind"] == "person"]
    tags = [t for t, *_ in model_list(0)]

    def load(name):
        p = OUT / name
        if not p.exists():
            return None
        d = json.load(open(p))
        return None if d.get("smoke") else {(r["id"], r["ph"]): r for r in d["items"]}
    R = {(t, s): load(f"{t}_s{s}.json") for t in tags for s in SEEDS}
    B = {t: load(f"{t}.json") for t in ("base4b", "base2b")}

    def per_q(tag, ph, field, ids, seeds=SEEDS):
        """per question correctness averaged over seeds; field 'rot' = rotation-averaged letters."""
        o = {}
        for i in ids:
            v = []
            srcs = [B[tag]] if tag in B else [R.get((tag, s)) for s in seeds]
            for Rr in srcs:
                r = Rr.get((i, ph)) if Rr else None
                if r is None:
                    continue
                if field == "rot":
                    if "rot_correct" in r:
                        v.append(sum(r["rot_correct"]) / len(r["rot_correct"]))
                elif field == "circ":
                    if "rot_correct" in r:
                        v.append(float(all(r["rot_correct"])))
                elif field in r:
                    v.append(float(r[field] == r["answer"]))
            if v:
                o[i] = sum(v) / len(v)
        return o
    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731
    have = lambda t: [s for s in SEEDS if R.get((t, s))]  # noqa: E731

    def best_ph(tag, ids):
        a, b = per_q(tag, "orig", "rot", ids), per_q(tag, "ours", "rot", ids)
        return ("orig", a) if pct(a) >= pct(b) else ("ours", b)

    def verdict(r, missing):
        if r is None:
            return "INCOMPLETE"
        if missing:
            return "PRELIMINARY"
        return "SUPPORTED" if (r[0] >= THR and r[1] > 0) else ("NOT SUPPORTED" if r[0] <= 0 else "AMBIGUOUS (not rescued)")
    paired, fmt = S81.paired, S81.fmt
    lines = ["# Step 83: transfer to 3DSRBench's person-perspective orientation questions (no fine-tuning on 3DSRBench)", ""]
    per_task = Counter(by[i]["task"] for i in persons)
    lines.append(f"Set: {len(its)} questions of four types; person references {len(persons)} ("
                 + ", ".join(f"{t} {per_task[t]}" for t in TASKS) + f"); dropped from 'ours' {len(drop)}")
    lines.append("")
    for model, base, ptf0, aux0 in (("4B", "base4b", "4b_ptf_f0", "4b_aux_f0"), ("2B", "base2b", "2b_ptf_f0", "2b_aux_f0")):
        miss = [(t, s) for t in (ptf0, aux0) for s in SEEDS if not R.get((t, s))] + ([base] if not B.get(base) else [])
        head = "" if model == "4B" else "(report-only, 2B) "
        pre = "T1 (primary)" if model == "4B" else "T1"
        if have(ptf0) and B.get(base):
            ph, bl = best_ph(base, persons)
            r = paired(per_q(ptf0, "ours", "readout", persons), bl)
            lines.append(f"{head}{pre} {model} ptf 0% factor readout ('ours') - untrained {model} letters (rotation-averaged, "
                         f"'{ph}'): {fmt(r)} -> {verdict(r, miss)}")
        else:
            lines.append(f"{head}{pre}: INCOMPLETE")
        if have(ptf0):
            r = paired(per_q(ptf0, "ours", "readout", persons), per_q(ptf0, "ours", "const", persons))
            lines.append(f"{head}T2 {model} ptf 0% factor readout - const facing (same model, 'ours'): {fmt(r)} -> "
                         f"{verdict(r, [m for m in miss if m[0] == ptf0])}")
        if have(ptf0) and have(aux0):
            ph, al = best_ph(aux0, persons)
            r = paired(per_q(ptf0, "ours", "readout", persons), al)
            lines.append(f"{head}T3 {model} ptf 0% factor readout ('ours') - aux 0% letters (rotation-averaged, '{ph}'): "
                         f"{fmt(r)} -> {verdict(r, [m for m in miss if m != base])}")
        lines.append("")
    # ---------------------------------------------------------------- report-only
    lines += ["Report-only (person references, the four types pooled; per question averaged over seeds):", "",
              "| model | seeds | readout ours | readout orig | const facing ours | letters ours | letters orig | "
              "letters rotation-avg (best) | CircularEval (best) |", "|---|---|---|---|---|---|---|---|---|"]
    for t in ("base4b", "base2b") + tuple(tags):
        if t in B:
            if not B[t]:
                continue
            ss = "-"
            ro = ["-", "-", "-"]
        else:
            if not have(t):
                continue
            ss = ",".join(map(str, have(t)))
            ro = [f"{pct(per_q(t, 'ours', 'readout', persons)):.1f}", f"{pct(per_q(t, 'orig', 'readout', persons)):.1f}",
                  f"{pct(per_q(t, 'ours', 'const', persons)):.1f}"]
        rot = per_q(t, "orig", "rot", persons)
        if rot:
            ph, bl = best_ph(t, persons)
            rs, cs = f"{pct(bl):.1f} ({ph})", f"{pct(per_q(t, ph, 'circ', persons)):.1f}"
        else:
            rs = cs = "-"
        lines.append(f"| {t} | {ss} | {' | '.join(ro)} | {pct(per_q(t, 'ours', 'letters', persons)):.1f} | "
                     f"{pct(per_q(t, 'orig', 'letters', persons)):.1f} | {rs} | {cs} |")
    lines += ["", "Per question type (persons; factor readout 'ours' / const facing 'ours' / letters 'orig'):", "",
              "| model | " + " | ".join(TASKS) + " |", "|---|" + "---|" * len(TASKS)]
    for t in tags + ["base4b", "base2b"]:
        if (t in B and not B[t]) or (t not in B and not have(t)):
            continue
        cells = []
        for task in TASKS:
            ids = [i for i in persons if by[i]["task"] == task]
            if t in B:
                cells.append(f"- / - / {pct(per_q(t, 'orig', 'letters', ids)):.1f}")
            else:
                cells.append(f"{pct(per_q(t, 'ours', 'readout', ids)):.1f} / {pct(per_q(t, 'ours', 'const', ids)):.1f} / "
                             f"{pct(per_q(t, 'orig', 'letters', ids)):.1f}")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    for kind in ("animal", "other"):
        ids = [it["id"] for it in its if it["kind"] == kind]
        cells = [f"{t} {pct(per_q(t, 'ours', 'readout', ids)):.1f}" for t in ("4b_ptf_f0", "4b_ptf_f100", "4b_psdaux") if have(t)]
        cells += [f"{t} letters {pct(per_q(t, 'orig', 'letters', ids)):.1f}" for t in ("base4b",) if B.get(t)]
        lines.append(f"\nNon-person references ({kind}, n {len(ids)}), factor readout 'ours': " + "; ".join(cells))
    vids = [i for i in persons if by[i]["task"] == VIEW]
    for t in ("4b_ptf_f0", "4b_ptf_f100", "4b_pfx_f0", "4b_psdaux"):
        if have(t):
            lines.append(f"orientation_viewpoint, {t}: facing-only {pct(per_q(t, 'ours', 'face_only', vids)):.1f} vs full "
                         f"composition {pct(per_q(t, 'ours', 'comp', vids)):.1f} (n {len(vids)})")
    for t in ("base4b", "base2b", "4b_ptf_f0"):
        src = [B[t]] if t in B else [R.get((t, s)) for s in SEEDS]
        for Rr in [x for x in src if x]:
            L = [r for (i, ph), r in Rr.items() if ph == "orig" and r["kind"] == "person"]
            lines.append(f"position bias {t}: answer 'A' on {100 * sum(r['letters'] == 0 for r in L) / max(1, len(L)):.1f}% "
                         f"of {len(L)} ('orig', benchmark order)")
    for t in tags:
        for s in have(t):
            p = OUT / f"{t}_s{s}.json"
            d = json.load(open(p))
            lines.append(f"{t} seed {s}: reload {d['reload']}; counts {d.get('counts')}")
    out = ROOT / "results" / "validation" / "transfer_3dsr.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("check")
    p = sub.add_parser("eval")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--base", action="store_true")
    p.add_argument("--smoke", action="store_true")
    sub.add_parser("report")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "check": cmd_check, "eval": cmd_eval, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

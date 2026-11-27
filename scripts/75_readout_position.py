"""
Factor readout position (question state vs perspective-clause state) and the question-state PTF runs with and
without facing labels.

Usage:  python scripts/75_readout_position.py probes                      (writes runs/orient75/probes.json)
        python scripts/75_readout_position.py check                       (CPU; on the server also the token positions)
        python scripts/75_readout_position.py train --arm {ptf,pfx} --frac {100,0} --seed S [--smoke]     (GPU)
        python scripts/75_readout_position.py base --seed S [--smoke]     (GPU, diagnostic)
        python scripts/75_readout_position.py report [--labels runs/human_facing/<labels>.json]   (CPU)
"""

import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient75"
PROBES = OUT / "probes.json"
PROBES_MD5 = "1bc437ae95bbe399517bff7c50d843d8"   # `probes` on CPU, 2026-11-23 (before any GPU run)
INSTANCES = ROOT / "data" / "coco" / "annotations" / "instances_val2017.json"
ARMS, FRACS, SEEDS = ("ptf", "pfx"), (100, 0), (0, 1)
N_SWAP, N_LP = 2, 1000
MIN_AREA_OBJ, MIN_AREA_PERSON, MIN_GAP, MAX_IOU, JB_CONF = 0.004, 0.02, 0.08, 0.3, 0.3
LP_STEPS, LP_LR, LP_WD = 300, 1e-3, 1e-2
GATE_FULL, GATE_REDUCED = 10.0, 5.0
THR_FACE, NI_MARGIN = 5.0, 2.0
RENAME = {"sports ball": "ball", "hair drier": "hair dryer", "remote": "remote control", "mouse": "computer mouse",
          "tv": "TV"}


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S74 = _load("s74_75", "74_human_facing.py")
S72 = S74.S72
S68, S64, S61, S58 = S72.S68, S72.S64, S72.S61, S72.S58
S63 = S64.S63
K, BIN = S64.K, S64.BIN


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def h(s):
    return hashlib.md5(s.encode()).hexdigest()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def load_probes():
    assert PROBES.exists(), f"GATE FAILED: {PROBES} missing (built on CPU by `probes`, copied with the code)"
    if PROBES_MD5:
        assert md5(PROBES) == PROBES_MD5, f"GATE FAILED: {PROBES} is not the pre-specified probe set"
    return json.load(open(PROBES))


# ------------------------------------------------------------------------------------------------------- probes
def cmd_probes(args):
    vs, P = S74.context()
    te = {it["id"]: it for it in S64.test_items()}
    inst = json.load(open(INSTANCES))
    cname = {c["id"]: c["name"] for c in inst["categories"]}
    imgs = {im["file_name"]: im for im in inst["images"]}
    anns = defaultdict(list)
    for a in inst["annotations"]:
        anns[a["image_id"]].append(a)
    dets = {}
    for line in open(ROOT / "runs" / "orient67" / "jb_vs.jsonl"):
        x = json.loads(line)
        dets[Path(x["image"]).name] = x
    F = S68.facing_file()
    s_, c_ = F["convention"]
    phi_of = lambda angle: (c_ + s_ * angle) % 360  # noqa: E731
    bad = [i for i, m in F["match"].items() if abs(S64.adist(phi_of(m[0]), F["facing"][i])) > 1e-6]
    assert not bad, f"the JointBDOE convention does not reproduce step 67's facings ({len(bad)})"
    cache = S68.S67.context()[0]
    items, stat = [], Counter()
    for i in sorted(P):
        p, base = P[i], te[f"dx_{i}"]
        q = base["question"]
        end, X = S64.ref_clause(q)
        if end is None:
            stat["no clause"] += 1
            continue
        rest = q[end:].lstrip()
        W, H = dets[p["file"]]["W"], dets[p["file"]]["H"]
        rb = [p["box"][0] * W, p["box"][1] * H, p["box"][2] * W, p["box"][3] * H]
        tbn = cache.get(f"box|{p['file']}|{p['tgt']}")
        tb = [tbn[0] * W, tbn[1] * H, tbn[2] * W, tbn[3] * H] if tbn else None
        words = (p["ref"] + " " + p["tgt"]).lower()
        # swap: another object in the photo as the target
        m = re.search(r"\b(?:the|a|an|this|that)\s+" + re.escape(p["tgt"]) + r"\b", rest, re.I) or\
            re.search(r"\b" + re.escape(p["tgt"]) + r"\b", rest, re.I)
        if not m:
            stat["target not found in the question"] += 1
        else:
            im = imgs.get(p["file"])
            A = anns.get(im["id"], []) if im else []
            n_cat = Counter(a["category_id"] for a in A)
            cand = []
            for a in A:
                name = cname[a["category_id"]]
                x0, y0, w, hh = a["bbox"]
                box = [x0, y0, x0 + w, y0 + hh]
                if name == "person" or a.get("iscrowd") or n_cat[a["category_id"]] != 1 or w * hh < MIN_AREA_OBJ * W * H:
                    continue
                phr = RENAME.get(name, name)
                if any(re.search(r"\b" + re.escape(t) + r"s?\b", words) for t in {name, phr} | set(name.split())):
                    continue
                if iou(box, rb) >= MAX_IOU or (tb and iou(box, tb) >= MAX_IOU):
                    continue
                cand.append(phr)
            cand = sorted(set(cand), key=lambda c: h(f"r32sw|{i}|{c}"))[:N_SWAP]
            stat[f"persons with {len(cand)} swap objects"] += 1
            for k, c in enumerate(cand):
                items.append({"pid": f"swap{k}|{i}", "base": f"dx_{i}", "kind": "swap",
                              "question": q[:end] + " " + rest[:m.start()] + "the " + c + rest[m.end():],
                              "meta": {"object": c}})
        # para: the reference clause reworded
        cap = rest[:1].upper() + rest[1:]
        other = f"From {X}'s perspective, {rest}" if q.startswith("From the perspective of ") else\
            f"From the perspective of {X}, {rest}"
        for k, qq in enumerate((other, f"Imagine you are {X}. {cap}")):
            assert S64.ref_clause(qq)[1] == X, f"paraphrase {k} of {i} does not parse back"
            items.append({"pid": f"para{k}|{i}", "base": f"dx_{i}", "kind": "para", "question": qq, "meta": {}})
        # ref: another person in the photo, by position
        D = [d for d in dets[p["file"]]["dets"] if d["conf"] >= JB_CONF]
        big = [d for d in D if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) >= 0.5 * MIN_AREA_PERSON * W * H]
        cx = lambda d: (d["box"][0] + d["box"][2]) / 2  # noqa: E731
        big.sort(key=cx)
        refd = None
        if len(big) >= 2:
            for side, d, nxt in (("left", big[0], big[1]), ("right", big[-1], big[-2])):
                area = (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                if abs(cx(d) - cx(nxt)) < MIN_GAP * W or area < MIN_AREA_PERSON * W * H:
                    continue
                if iou(d["box"], rb) >= MAX_IOU or (tb and iou(d["box"], tb) >= MAX_IOU):
                    continue
                if refd is None or h(f"r32ref|{i}|{side}") < h(f"r32ref|{i}|{refd[0]}"):
                    refd = (side, d)
        if refd:
            side, d = refd
            items.append({"pid": f"ref0|{i}", "base": f"dx_{i}", "kind": "ref",
                          "question": f"From the perspective of the person on the far {side}, {rest}",
                          "meta": {"side": side, "phi_new": round(phi_of(d["angle"]), 2), "phi_ref": p["jb"]}})
            stat["persons with a reference swap"] += 1
    lp = [r["id"] for r in S72.frac_rows(100) if r["phi"] is not None and S64.ref_clause(r["question"])[0] is not None]
    lp = sorted(lp, key=lambda r: h(f"r32lp|{r}"))[:N_LP]
    persons = sorted(P)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"persons": persons, "items": items, "linprobe_train": lp}, open(PROBES, "w"), sort_keys=True)
    kinds = Counter(x["kind"] for x in items)
    print(f"probe questions: {dict(kinds)} over {len(persons)} persons; {dict(sorted(stat.items()))}")
    for kind in ("swap", "para", "ref"):
        for ex in [x for x in items if x["kind"] == kind][:2]:
            print(f"  e.g. {kind}: {te[ex['base']]['question']!r} -> {ex['question']!r} {ex['meta'] or ''}")
    print(f"saved {PROBES} (md5 {md5(PROBES)}): pin it as PROBES_MD5 before any run")


# ------------------------------------------------------------------------------------------------------- check
def cmd_check(args):
    S72.gate_data()
    import inspect
    src = inspect.getsource(S64.cmd_train)
    for needle in ('"pfx": ["face", "bear"]', 'getattr(args, "post", None)', 'hb, hf = h'):
        assert needle in src, f"GATE FAILED: step 64 lacks step 75's code ({needle})"
    PR = load_probes()
    print(f"probe set: {dict(Counter(x['kind'] for x in PR['items']))}, {len(PR['persons'])} persons, "
          f"{len(PR['linprobe_train'])} linear-probe rows; md5 {md5(PROBES)}")
    # reference clauses: training direction rows with an answer-frame label, test direction questions, probe questions
    tr = [r for r in S72.frac_rows(100) if r["theta_rel"] is not None]
    te = [it for it in S64.test_items() if it["task"] in ("dx_direction", "vs_direction")]
    for name, L in (("training direction rows", [r["question"] for r in tr]), ("test direction questions", [it["question"] for it in te]),
                    ("probe questions", [x["question"] for x in PR["items"]])):
        ok = sum(S64.ref_clause(q)[0] is not None for q in L)
        print(f"reference clause found: {name} {ok} of {len(L)} ({100 * ok / max(1, len(L)):.2f}%)")
        assert ok >= 0.99 * len(L), f"GATE FAILED: reference clause missing for {name}"
    vs, P = S74.context()
    parse_ok = sum(1 for i in P if S58.strip_article(S64.ref_clause(next(it["question"] for it in te if it["id"] == f"dx_{i}"))[1] or "").lower()
                   == P[i]["ref"].lower())
    print(f"test persons whose clause reference equals step 58's parsed reference: {parse_ok} of {len(P)}")
    try:
        from transformers import AutoProcessor
        from PIL import Image
    except ImportError:
        print("token-position check skipped (no transformers here; it runs on the GPU server)")
        print("check ok")
        return
    O25 = S64._load("o25_75", "backbone.py")
    V32 = S64._load("v32_75", "prompting.py")
    proc = AutoProcessor.from_pretrained(O25.DEFAULT_MODEL)
    tok = proc.tokenizer
    bnd, pbnd = S64.make_boundary(tok), S64.make_prefix_boundary(tok)
    tem = {it["id"]: it for it in S64.test_items()}
    rows = [(it["question"], it["options"], it["image"]) for it in te if it["task"] == "dx_direction"] +\
           [(r["question"], r["options"], r["image"]) for r in tr[:300]] +\
           [(x["question"], tem[x["base"]]["options"], tem[x["base"]]["image"]) for x in PR["items"][:300]]
    st, ex = Counter(), None
    for q, opts, img in rows:
        text = V32.prompt({"question": q, "options": opts})
        im = Image.open(img).convert("RGB")
        im.thumbnail((640, 640))
        x = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im},
                                                                    {"type": "text", "text": text}]}],
                                     tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        ids = x["input_ids"][0].tolist()
        b = bnd(ids, q, text)
        e, exact = pbnd(ids, q, text)
        st["n"] += 1
        if e is None or b is None or e >= b:
            st["no target-blind position"] += 1
            continue
        st["exact" if exact else "inside the clause"] += 1
        after = len(ids) - ids[::-1].index(tok.convert_tokens_to_ids("<|vision_end|>"))
        seen = tok.decode(ids[after:e + 1]).strip()           # all the text the clause state can see
        clause = q[:S64.ref_clause(q)[0]]
        if not clause.startswith(seen) or (exact and seen != clause):
            st["text beyond the clause visible"] += 1
        if ex is None:
            ex = repr(tok.decode(ids[e - 6:e + 1])) + " | next: " + repr(tok.decode(ids[e + 1:e + 5]))
    print(f"reference-clause token on {st['n']} prompts: exact {st['exact']}, inside the clause {st['inside the clause']}, "
          f"none {st['no target-blind position']}, text beyond the clause visible {st['text beyond the clause visible']}; "
          f"e.g. {ex}")
    assert st["exact"] + st["inside the clause"] >= 0.99 * st["n"] and not st["text beyond the clause visible"],\
        "GATE FAILED: reference-clause token"
    print("check ok")


# ------------------------------------------------------------------------------------------------- GPU helpers
def r4(v):
    return [round(float(a), 4) for a in v]


def make_prompt_x(processor, device):
    from PIL import Image
    imgs = {}

    def image(path):
        if path not in imgs:
            im = Image.open(path).convert("RGB")
            im.thumbnail((640, 640))
            imgs[path] = im
            if len(imgs) > 64:
                imgs.pop(next(iter(imgs)))
        return imgs[path]

    def prompt_x(path, text):
        content = [{"type": "image", "image": image(path)}, {"type": "text", "text": text}]
        return processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                             add_generation_prompt=True, return_dict=True, return_tensors="pt").to(device)
    return prompt_x


def linear_probes(model, tok, prompt_x, V32, PR, smoke, tag):
    """post-hoc: JointBDOE facing decodability from the frozen last-layer states at the reference-clause token and at
    the last question token (LayerNorm + Linear, fixed protocol). Never changes the model."""
    import torch
    import torch.nn.functional as F
    t0 = time.time()
    bnd, pbnd = S64.make_boundary(tok), S64.make_prefix_boundary(tok)
    rows = {r["id"]: r for r in S72.frac_rows(100, smoke)}
    tr_ids = [i for i in PR["linprobe_train"] if i in rows]
    if smoke:
        tr_ids = [r["id"] for r in rows.values() if r["phi"] is not None and S64.ref_clause(r["question"])[0]][:16]
    te = {it["id"]: it for it in S64.test_items()}
    persons = PR["persons"][:3] if smoke else PR["persons"]

    def states(L):
        Hc, Hq, found = [], [], 0
        with torch.no_grad():
            for q, opts, img in L:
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
                else:
                    found += 1
                hs = o.hidden_states[-1][0]
                Hc.append(hs[e].float())
                Hq.append(hs[b].float())
        return torch.stack(Hc), torch.stack(Hq), found
    model.eval()
    Xc, Xq, f_tr = states([(rows[i]["question"], rows[i]["options"], rows[i]["image"]) for i in tr_ids])
    Tc, Tq, f_te = states([(te[f"dx_{i}"]["question"], te[f"dx_{i}"]["options"], te[f"dx_{i}"]["image"]) for i in persons])
    Y = torch.tensor([S64.soft(rows[i]["phi"]) for i in tr_ids], device=Xc.device)
    out = {"n_train": len(tr_ids), "n_test": len(persons), "clause_found_train": f_tr, "clause_found_test": f_te}
    for name, X, T in (("clause", Xc, Tc), ("question", Xq, Tq)):
        with torch.random.fork_rng(devices=[X.device.index or 0] if X.is_cuda else []):
            torch.manual_seed(0)
            fc = torch.nn.Linear(X.shape[1], K).to(X.device)
        opt = torch.optim.AdamW(fc.parameters(), lr=LP_LR, weight_decay=LP_WD)
        norm = lambda Z: F.layer_norm(Z, (Z.shape[1],))  # noqa: E731
        for _ in range(LP_STEPS):
            loss = -(Y * F.log_softmax(fc(norm(X)), -1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ptr = torch.softmax(fc(norm(X)), -1).tolist()
            pte = torch.softmax(fc(norm(T)), -1).tolist()
        acc = sum(S64.adist(S64.angle_of(pp), rows[i]["phi"]) <= 45 for pp, i in zip(ptr, tr_ids)) / max(1, len(tr_ids))
        out[name] = {"train_within45": round(100 * acc, 1), "test": {i: [round(v, 3) for v in pp] for i, pp in zip(persons, pte)}}
    print(f"[{tag}] linear probes ({time.time() - t0:.0f}s): train within 45 of JointBDOE - clause token "
          f"{out['clause']['train_within45']}%, question token {out['question']['train_within45']}%; clause token found "
          f"{f_tr}/{len(tr_ids)} train, {f_te}/{len(persons)} test", flush=True)
    return out


def make_post(frac):
    def post(ctx):
        import torch
        model, heads, smoke, arm, seed = ctx["model"], ctx["heads"], ctx["smoke"], ctx["arm"], ctx["seed"]
        V32, lid = ctx["V32"], ctx["lid"]
        PR = load_probes()
        te = {it["id"]: it for it in S64.test_items()}
        items = PR["items"]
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
                pf, pb, prel = ctx["dists"](ctx["state"](o, x, x_["question"], text))
                ro = S64.readout(prel.tolist(), base["options"])
                recs.append({"pid": x_["pid"], "face_p": r4(pf.tolist()), "bear_p": r4(pb.tolist()), "readout": r4(ro),
                             "probs": r4(torch.softmax(lg, -1).tolist())})
        print(f"[{arm} seed {seed}] probe questions: {len(recs)} ({time.time() - t0:.0f}s)", flush=True)
        lp = linear_probes(model, ctx["processor"].tokenizer, ctx["prompt_x"], V32, PR, smoke, f"{arm} seed {seed}")
        adir = ctx["out_dir"] / f"adapter_{'smoke_' if smoke else ''}s{seed}"
        model.save_pretrained(str(adir))
        torch.save({k: v.detach().float().cpu() for k, v in heads.state_dict().items()}, adir / "heads.pt")
        json.dump({"step": 75, "arm": arm, "frac": frac, "seed": seed, "smoke": smoke, "lora": "r 16, alpha 32, dropout 0.05",
                   "heads": "LayerNorm (no affine) + Linear, 16 bins", "readout": "facing at the reference-clause token"
                   if arm == "pfx" else "facing at the last question token"}, open(adir / "config75.json", "w"), indent=1)
        print(f"[{arm} seed {seed}] adapter and heads saved to {adir}", flush=True)
        model.train()
        heads.train()
        return {"probes": recs, "linprobe": lp, "probes_md5": md5(PROBES), "frac": frac, "adapter": str(adir)}
    return post


def cmd_train(args):
    S72.gate_data()
    load_probes()
    S64.OUT = OUT / f"f{args.frac}"
    S64.train_rows = lambda smoke=False: S72.frac_rows(args.frac, smoke)
    S64.cmd_train(argparse.Namespace(arm=args.arm, seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4,
                                     post=make_post(args.frac)))


def cmd_base(args):
    """the untrained model (LoRA B = 0, i.e. the base model): linear probes only."""
    import torch
    S72.gate_data()
    PR = load_probes()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    processor, model = S63.load_model()
    V32 = S64._load("v32_75b", "prompting.py")
    lp = linear_probes(model, processor.tokenizer, make_prompt_x(processor, model.device), V32, PR, args.smoke,
                       f"base seed {args.seed}")
    d = OUT / "base"
    d.mkdir(parents=True, exist_ok=True)
    name = f"{'smoke_' if args.smoke else ''}s{args.seed}_base.json"
    json.dump({"arm": "base", "seed": args.seed, "smoke": args.smoke, "linprobe": lp, "probes_md5": md5(PROBES)},
              open(d / name, "w"))
    print(f"saved {d / name}")


# ------------------------------------------------------------------------------------------------------ report
def _run(path):
    if not path.exists():
        return None
    d = json.load(open(path))
    if d.get("smoke"):
        return None
    return {"items": {x["id"]: x for x in d.get("after", [])}, "probes": {x["pid"]: x for x in d.get("probes", [])},
            "lp": d.get("linprobe"), "d": d}


def cmd_report(args):
    S72.mac_copies()
    PR = load_probes()
    vs, P = S74.context()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    te = {it["id"]: it for it in S64.test_items()}
    R = {(a, f, s): _run(OUT / f"f{f}" / f"train_{a}" / f"s{s}_{a}.json") for a in ARMS for f in FRACS for s in SEEDS}
    base_runs = [_run(OUT / "base" / f"s{s}_base.json") for s in SEEDS]
    have = lambda a, f: [R[(a, f, s)] for s in SEEDS if R[(a, f, s)]]  # noqa: E731
    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    items_by = defaultdict(list)
    for x in PR["items"]:
        items_by[x["kind"]].append(x)

    def paired(a, b):
        L = [i for i in a if i in b]
        dd = [a[i] - b[i] for i in L]
        lo, hi = S58.boot(dd)
        return 100 * sum(dd) / len(dd), lo, hi, len(L)

    def moved(a, f, kind):
        """per person: share of its probe questions (of this kind) whose facing argmax moved >= 45 deg; and mean TV."""
        mv, tv = defaultdict(list), defaultdict(list)
        for Rr in have(a, f):
            for x in items_by[kind]:
                pr, b = Rr["probes"].get(x["pid"]), Rr["items"].get(x["base"])
                if not pr or not b or "face_p" not in b:
                    continue
                i = x["base"][3:]
                mv[i].append(float(S64.adist(S64.angle_of(pr["face_p"]), S64.angle_of(b["face_p"])) >= 45 - 1e-9))
                tv[i].append(0.5 * sum(abs(u - v) for u, v in zip(pr["face_p"], b["face_p"])))
        return ({i: sum(v) / len(v) for i, v in mv.items()}, {i: sum(v) / len(v) for i, v in tv.items()},
                max((max(v) for v in tv.values()), default=0.0))

    def qa(a, f, how="readout"):
        o = {}
        for i in D:
            v = []
            for Rr in have(a, f):
                x = Rr["items"].get(f"dx_{i}")
                if x:
                    v.append(float((am(x["readout"]) if how == "readout" else am(x["probs"]) if how == "letters"
                                    else x["fused_pred"]) == x["answer"]))
            if v:
                o[i] = sum(v) / len(v)
        return o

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
    jb = {i: P[i]["jb"] for i in P}
    HUM = {}
    if args.labels:
        d1, first, _ = S74.load_labels(args.labels)
        HUM = {i: S74.KEY_ANGLE[L["key"]] for i, L in first.items() if i in P and S74.KEY_ANGLE[L["key"]] is not None}

    lines = ["# Step 75: target dependence of the facing head; reference-prefix-anchored factorisation", ""]
    miss1 = [k for k, v in R.items() if k[0] == "ptf" and v is None]
    if miss1:
        lines += [f"PRELIMINARY / INCOMPLETE stage 1: missing {miss1}", ""]
    lines.append(f"Probe set {md5(PROBES)}: " + ", ".join(f"{k} {len(v)}" for k, v in items_by.items()) +
                 f" over {len(persons)} persons")
    # ---- stage 1
    S = {}
    for f in FRACS:
        if not have("ptf", f):
            continue
        mv, tv, mx = moved("ptf", f, "swap")
        S[f] = pct(mv)
        lines.append(f"ptf {f}%: swap questions whose facing moved >= 45 deg {S[f]:.1f}% (persons {len(mv)}), mean TV "
                     f"{sum(tv.values()) / max(1, len(tv)):.3f}")
    if 0 in S:
        g = "FULL" if S[0] >= GATE_FULL else ("REDUCED" if S[0] >= GATE_REDUCED else "STOP")
        if miss1:
            g += " (PRELIMINARY)"
        lines.append(f"GATE S0 = {S[0]:.1f}% -> stage 2 {g}")
    # ---- stage 2
    lines.append("")
    if have("pfx", 0) and have("ptf", 0):
        miss2 = [k for k, v in R.items() if k[0] == "pfx" and k[1] == 0 and v is None]

        def verdict(r, thr):
            if miss2:
                return "PRELIMINARY"
            return "SUPPORTED" if (r[0] >= thr and r[1] > 0) else ("NOT SUPPORTED" if r[0] <= 0 else "AMBIGUOUS (not rescued)")
        if HUM:
            r = paired(facing("pfx", 0, HUM), facing("ptf", 0, HUM))
            lines.append(f"P1 (primary) facing within 45 of the human label, pfx 0% - ptf 0%: {r[0]:+.1f} points (95% CI "
                         f"{r[1]:+.1f} to {r[2]:+.1f}, n {r[3]}) -> {verdict(r, THR_FACE)}")
        else:
            lines.append("P1: PENDING (no human labels given: --labels)")
        r = paired(facing("pfx", 0, jb), facing("ptf", 0, jb))
        lines.append(f"P2 facing within 45 of JointBDOE, pfx 0% - ptf 0%: {r[0]:+.1f} points (95% CI {r[1]:+.1f} to "
                     f"{r[2]:+.1f}, n {r[3]}) -> {verdict(r, THR_FACE)}")
        r = paired(qa("pfx", 0), qa("ptf", 0))
        ni = "PRELIMINARY" if miss2 else ("NON-INFERIOR" if r[1] > -NI_MARGIN else ("INFERIOR" if r[2] < -NI_MARGIN else "INCONCLUSIVE"))
        lines.append(f"P3 QA (readout, 669), pfx 0% - ptf 0%: {r[0]:+.1f} (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]}) -> "
                     f"{ni}; CI excludes 0: {'yes' if r[1] > 0 or r[2] < 0 else 'no'}")
        mv, tv, mx = moved("pfx", 0, "swap")
        lines.append(f"P4 sanity: pfx 0% swap questions whose facing moved {pct(mv):.1f}%; max TV {mx:.4f}")
    else:
        lines.append("Stage 2: no pfx runs (yet)")
    # ---- report-only
    lines += ["", "Report-only:", "", "| arm | facing labels | QA letters | QA readout | QA fused | facing vs JointBDOE | "
              "facing vs human | swap moved | para moved | para QA (readout) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        for f in FRACS:
            if not have(a, f):
                continue
            pm, _, _ = moved(a, f, "para")
            sm, _, _ = moved(a, f, "swap")
            pq = []
            for Rr in have(a, f):
                for x in items_by["para"]:
                    pr = Rr["probes"].get(x["pid"])
                    if pr:
                        pq.append(float(am(pr["readout"]) == te[x["base"]]["answer"]))
            hv = f"{pct(facing(a, f, HUM)):.1f}" if HUM else "-"
            lines.append(f"| {a} | {f}% | {pct(qa(a, f, 'letters')):.1f} | {pct(qa(a, f)):.1f} | {pct(qa(a, f, 'fused')):.1f} | "
                         f"{pct(facing(a, f, jb)):.1f} | {hv} | {pct(sm):.1f} | {pct(pm):.1f} | "
                         f"{100 * sum(pq) / max(1, len(pq)):.1f} |")
    # reproduction of rounds 27 / 30
    orig = {100: S68.OUT / "train_ptf" / "s{s}_ptf.json", 0: S72.OUT / "f0" / "train_ptf" / "s{s}_ptf.json"}
    for f, fmt in orig.items():
        for s in SEEDS:
            a, b = R[("ptf", f, s)], S72._load_run(Path(str(fmt).format(s=s)))
            if a and b:
                qa_a = sum(am(a["items"][f"dx_{i}"]["readout"]) == a["items"][f"dx_{i}"]["answer"] for i in D) / len(D)
                qa_b = sum(am(b["items"][f"dx_{i}"]["readout"]) == b["items"][f"dx_{i}"]["answer"] for i in D) / len(D)
                same = sum(am(a["items"][f"dx_{i}"]["readout"]) == am(b["items"][f"dx_{i}"]["readout"]) for i in D) / len(D)
                lines.append(f"Reproduction ptf {f}% seed {s}: QA readout rerun {100 * qa_a:.1f} vs original {100 * qa_b:.1f}; "
                             f"same readout answer on {100 * same:.1f}% of questions")
    # reference swaps: does the facing follow the new person?
    for a in ARMS:
        for f in FRACS:
            if not have(a, f):
                continue
            new, old, n = 0.0, 0.0, 0
            for Rr in have(a, f):
                for x in items_by["ref"]:
                    pr = Rr["probes"].get(x["pid"])
                    m_ = x["meta"]
                    if not pr or S64.adist(m_["phi_new"], m_["phi_ref"]) < 90:
                        continue
                    ang = S64.angle_of(pr["face_p"])
                    new += S64.adist(ang, m_["phi_new"]) <= 45
                    old += S64.adist(ang, m_["phi_ref"]) <= 45
                    n += 1
            if n:
                lines.append(f"Reference swap {a} {f}% (persons >= 90 deg apart, {n} question-runs): facing within 45 of the "
                             f"NEW person's JointBDOE {100 * new / n:.1f}% vs of the original reference's {100 * old / n:.1f}%")
    # linear probes
    for name, Rs in [(f"{a} {f}%", have(a, f)) for a in ARMS for f in FRACS] + [("base (untrained)", [b for b in base_runs if b])]:
        Ls = [Rr["lp"] for Rr in Rs if Rr and Rr.get("lp")]
        if not Ls:
            continue
        cells = []
        for tokn in ("clause", "question"):
            o = {}
            for i in persons:
                v = [float(S64.adist(S64.angle_of(L[tokn]["test"][i]), jb[i]) <= 45) for L in Ls if i in L[tokn]["test"]]
                if v:
                    o[i] = sum(v) / len(v)
            oh = {}
            if HUM:
                for i in persons:
                    if i in HUM:
                        v = [float(S64.adist(S64.angle_of(L[tokn]["test"][i]), HUM[i]) <= 45) for L in Ls if i in L[tokn]["test"]]
                        if v:
                            oh[i] = sum(v) / len(v)
            cells.append(f"{tokn} token: vs JointBDOE {pct(o):.1f}%" + (f", vs human {pct(oh):.1f}%" if oh else "") +
                         f" (train {sum(L[tokn]['train_within45'] for L in Ls) / len(Ls):.1f}%)")
        lines.append(f"Linear probe, {name}: " + "; ".join(cells))
    for a in ("pfx",):
        for f in FRACS:
            for Rr in have(a, f):
                d = Rr["d"]
                lines.append(f"pfx {f}% seed {d['seed']}: reference-clause readouts {d.get('prefix_readouts')}, fallbacks "
                             f"{d.get('prefix_fallback')}, inside the clause {d.get('prefix_partial')}")
    out = ROOT / "results" / "validation" / "prefix_anchor.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probes")
    sub.add_parser("check")
    p = sub.add_parser("train")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--frac", type=int, choices=FRACS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("base")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--labels")
    args = ap.parse_args()
    {"probes": cmd_probes, "check": cmd_check, "train": cmd_train, "base": cmd_base, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

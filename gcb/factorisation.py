"""
The geometric concept bottleneck.

Facing and bearing heads on the VLM's last-layer state of the question's final token, their exact circular
composition into a relative-direction distribution, sector readout over the answer options, the training
objective (answer letters plus factor and relative-direction cross-entropies against soft targets) and the
training loop shared by all configurations (Direct, Aux, PTF, MLP; teacher, no or derived facing labels).
"""

import hashlib
import importlib.util
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT, load_jsonl  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "frame"
DATA_MD5 = "dc934cc2fa07480577c4210905991691"
LET = "ABCD"
K = 16                      # angle bins (22.5 degrees: every option angle and every sector boundary is a bin centre)
BIN = 360.0 / K
SIG = 15.0                  # degrees, soft labels
W_F = 0.25                  # facing / bearing cross-entropy weight (each)
W_R = 0.25                  # answer-frame cross-entropy weight
HEAD_LR = 1e-3
MLP_H = 256                 # step 72: hidden width of the mlp arm's learned combiner
CLIP = 1.0
MIN_COVER = 0.95            # share of direction questions that must have factors


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S63 = _load("s63_64", "student_eval.py")
S60 = S63.S60
D8 = S60.D8


# --------------------------------------------------------------------------------------------- angles (CPU)
def adist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def soft(theta):
    w = [math.exp(-adist(k * BIN, theta) ** 2 / (2 * SIG ** 2)) for k in range(K)]
    s = sum(w)
    return [v / s for v in w]


def compose_py(pf, pb):
    """p_rel[k] = sum_j pf[j] * pb[(k + j) % K]   (answer-frame bin k, facing bin j, bearing bin k + j)."""
    return [sum(pf[j] * pb[(k + j) % K] for j in range(K)) for k in range(K)]


def sectors(options):
    """weights (n_options x K): each bin goes to its nearest option; ties are split equally."""
    W = [[0.0] * K for _ in options]
    for k in range(K):
        d = [adist(k * BIN, D8[o]) for o in options]
        m = min(d)
        near = [i for i, v in enumerate(d) if v - m < 1e-6]
        for i in near:
            W[i][k] = 1.0 / len(near)
    return W


def readout(prel, options):
    W = sectors(options)
    p = [sum(w * q for w, q in zip(row, prel)) for row in W]
    s = sum(p)
    return [v / s for v in p] if s > 0 else [1.0 / len(p)] * len(p)


def angle_of(p):
    k = max(range(K), key=lambda i: p[i])
    return k * BIN


# ------------------------------------------------------------------------------------------------------------ data
def fac_path(smoke):
    return OUT / ("factors_smoke.jsonl" if smoke else "factors.jsonl")


def load_factors(smoke=False):
    p = fac_path(False)
    if smoke and not p.exists():
        p = fac_path(True)
    return {x["id"]: x for x in load_jsonl(p)} if p.exists() else {}


def train_rows(smoke=False):
    rows = load_jsonl(S60.DATA)
    assert hashlib.md5(open(S60.DATA, "rb").read()).hexdigest() == DATA_MD5, "GATE FAILED: not step 60's data"
    fac = load_factors(smoke)
    D = [r for r in rows if r["kind"] == "direction"]
    cov = sum(r["id"] in fac for r in D) / len(D)
    if not smoke:
        assert cov >= MIN_COVER, f"GATE FAILED: factors for only {100 * cov:.1f}% of the direction questions"
    out = []
    for r in rows:
        f = fac.get(r["id"]) if r["kind"] == "direction" else None
        out.append({"id": r["id"], "image": r["image"], "question": r["question"], "options": r["options"],
                    "answer": r["answer_body"], "task": r["kind"], "phi": f["phi"] if f else None,
                    "theta_cam": f["theta_cam"] if f else None, "theta_rel": r["theta_body"] if f else None})
    return out


def test_items():
    return S63.test_items()              # debiased P-Rel direction (669) + original P-Rel (842)


# ---------------------------------------------------------------------------------------------- readout position
def make_boundary(tok):
    """index of the last QUESTION token in the processed prompt (the options come after it), or None."""
    VE = tok.convert_tokens_to_ids("<|vision_end|>")

    def dec(t):
        try:
            return tok.decode(t, clean_up_tokenization_spaces=False)
        except TypeError:
            return tok.decode(t)

    def boundary(ids, question, text):
        ids = [int(v) for v in ids]
        if VE not in ids:
            return None
        after = len(ids) - 1 - ids[::-1].index(VE) + 1          # first position after the image
        tt = tok.encode(text, add_special_tokens=False)
        start = next((s for s in range(after, after + 8) if ids[s:s + len(tt)] == tt), None)
        if start is None:
            return None
        q = tok.encode(question, add_special_tokens=False)
        n = len(q)
        if n == 0 or tt[:n - 1] != q[:n - 1]:
            return None
        if dec(tt[:n]) not in (question, question + "\n"):
            return None
        return start + n - 1
    return boundary


# step 75: the reference clause ends at its ',' / '.': ViewSpatial P-Rel's templates and step 60's training templates
REF_CLAUSE = [re.compile(p) for p in (
    r"^(?P<c>From the perspective of (?P<x>.+?),) ",
    r"^(?P<c>From this perspective of (?P<x>.+?),) ",
    r"^(?P<c>From the viewpoint of (?P<x>.+?),) where is ",
    r"^(?P<c>From (?P<x>.+?)'s point of view,) in which direction is ",
    r"^(?P<c>From (?P<x>.+?)'s perspective,) ",
    r"^(?P<c>Imagine you are (?P<x>.+?)\.) ",
    r"^(?P<c>If you were (?P<x>.+?),) where would ",
)]


def ref_clause(question):
    """(end, reference): the character index just after the reference clause's ',' / '.', and the reference phrase as
    written; (None, None) for other templates."""
    for pat in REF_CLAUSE:
        m = pat.match(question)
        if m:
            return m.end("c"), m.group("x")
    return None, None


def make_prefix_boundary(tok):
    """step 75: (index of the last token of the reference clause in the processed prompt, exact) or (None, False).
    exact is False when the clause's last token merges with the following text; the index is then the last token of the
    longest prompt prefix that tokenizes like the clause (still inside the clause, so still target-blind)."""
    VE = tok.convert_tokens_to_ids("<|vision_end|>")

    def boundary(ids, question, text):
        end = ref_clause(question)[0]
        ids = [int(v) for v in ids]
        if end is None or VE not in ids:
            return None, False
        after = len(ids) - 1 - ids[::-1].index(VE) + 1
        tt = tok.encode(text, add_special_tokens=False)
        start = next((s for s in range(after, after + 8) if ids[s:s + len(tt)] == tt), None)
        if start is None:
            return None, False
        pp = tok.encode(question[:end], add_special_tokens=False)
        n = 0
        while n < min(len(pp), len(tt)) and pp[n] == tt[n]:
            n += 1
        if n == 0:
            return None, False
        return start + n - 1, n == len(pp)
    return boundary


# step 80: the reference's own image tokens
def entity_cells(box, Hm, Wm):
    """row-major indices of the Hm x Wm merged image-token cells whose centre lies inside the normalised box [x0, y0, x1,
    y1], and 'box'; if no cell centre does (a box smaller than a cell), the cell under the box centre, and 'tiny'."""
    x0, y0, x1, y1 = (float(v) for v in box)
    sel = [r * Wm + c for r in range(Hm) for c in range(Wm)
           if x0 <= (c + 0.5) / Wm <= x1 and y0 <= (r + 0.5) / Hm <= y1]
    if sel:
        return sel, "box"
    cx, cy = min(max((x0 + x1) / 2, 0.0), 1.0), min(max((y0 + y1) / 2, 0.0), 1.0)
    return [min(Hm - 1, int(cy * Hm)) * Wm + min(Wm - 1, int(cx * Wm))], "tiny"


def make_entity_reader(model, n_check=50):
    """step 80: reader(x, box) -> (positions of the reference's image tokens in the processed prompt x, how), how = 'box',
    'tiny' or 'nobox' (box None: every image token). The image tokens are the image's merged-patch cells in row-major
    order; the first n_check prompts check that order against the model's own M-RoPE (h, w) positions (GATE)."""
    import inspect
    import torch
    IMG = int(model.config.image_token_id)
    M = int(model.config.vision_config.spatial_merge_size)
    rope = next((m.get_rope_index for m in model.modules() if hasattr(m, "get_rope_index")), None)
    assert rope is not None, "GATE FAILED: the model has no get_rope_index (the M-RoPE order check is impossible)"
    sig = inspect.signature(rope).parameters
    done = {"n": 0}

    def reader(x, box):
        ids = x["input_ids"][0]
        pos = (ids == IMG).nonzero().flatten()
        t, gh, gw = (int(v) for v in x["image_grid_thw"][0])
        Hm, Wm = gh // M, gw // M
        assert t == 1 and gh % M == 0 and gw % M == 0 and len(pos) == Hm * Wm and int(pos[-1] - pos[0]) == len(pos) - 1,\
            "GATE FAILED: the image tokens are not one contiguous block of the grid's merged cells"
        if done["n"] < n_check:
            kw = {"input_ids": x["input_ids"], "image_grid_thw": x["image_grid_thw"]}
            if "attention_mask" in sig and "attention_mask" in x:
                kw["attention_mask"] = x["attention_mask"]
            if "mm_token_type_ids" in sig:
                kw["mm_token_type_ids"] = x["mm_token_type_ids"] if "mm_token_type_ids" in x else (x["input_ids"] == IMG).int()
            P = rope(**kw)[0][:, 0].cpu()
            pc, k = pos.cpu(), torch.arange(len(pos))
            ok = torch.equal(P[1, pc] - P[1, pc[0]], k // Wm) and torch.equal(P[2, pc] - P[2, pc[0]], k % Wm) and\
                bool((P[0, pc] == P[0, pc[0]]).all())
            assert ok, "GATE FAILED: the image-token order is not row-major over the merged cells (M-RoPE positions)"
            done["n"] += 1
        if box is None:
            return pos, "nobox"
        sel, how = entity_cells(box, Hm, Wm)
        return pos[sel], how
    reader.checked = done
    return reader


# ----------------------------------------------------------------------------------------------------------- train
def cmd_train(args, loader=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    V32 = _load("v32_64", "prompting.py")
    seed, arm = args.seed, args.arm
    tr, te = train_rows(args.smoke), test_items()      # built before seeding, as in steps 60 / 63
    random.seed(seed)                                   # as step 53: global stream = option-order shuffles
    torch.manual_seed(seed)
    epochs = 1
    if args.smoke:
        tr, te = tr[:16], te[:8]
    print(f"[{arm} seed {seed}] train {len(tr)} (with factors {sum(it['phi'] is not None for it in tr)}) | test "
          f"{len(te)} | epochs {epochs}", flush=True)
    processor, model = (loader or S63.load_model)()
    tok = processor.tokenizer
    lid = [tok.encode(L, add_special_tokens=False)[0] for L in LET]
    assert len(set(lid)) == len(lid), "letter tokens are not distinct single tokens"
    bnd = make_boundary(tok)
    cfg = getattr(model.config, "text_config", model.config)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(cfg.hidden_size, elementwise_affine=False)
            self.fc = nn.Linear(cfg.hidden_size, K)

        def forward(self, h):
            return self.fc(self.norm(h))
    names = {"ptf": ["face", "bear"], "aux": ["face", "bear", "rel"], "mlp": ["face", "bear"],
             "pfx": ["face", "bear"], "ent": ["face", "bear"]}.get(arm, ["rel"])
    heads = nn.ModuleDict({n: Head() for n in names}).to(model.device).float()   # after the LoRA init (as step 63)
    if arm == "mlp":                     # step 72: a learned combiner of the two factor distributions
        heads["comb"] = nn.Sequential(nn.Linear(2 * K, MLP_H), nn.GELU(), nn.Linear(MLP_H, K)).to(model.device).float()
    IDX = (torch.arange(K)[:, None] + torch.arange(K)[None, :]) % K
    IDX = IDX.to(model.device)

    def compose(pf, pb):
        return (pb[IDX] * pf[None, :]).sum(1)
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
                                             add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt").to(model.device)
    stat = Counter()
    pbnd = make_prefix_boundary(tok) if arm == "pfx" else None
    erd = make_entity_reader(model) if arm == "ent" else None

    def state(out, x, question, text, box=None):
        b = bnd(x["input_ids"][0].tolist(), question, text)
        if b is None:
            stat["fallback"] += 1
            b = x["input_ids"].shape[1] - 1
        stat["readouts"] += 1
        if erd is not None:                                               # step 80: (question state, entity state)
            pos, how = erd(x, box)
            stat["entity_readouts"] += 1
            stat[f"entity_{how}"] += 1
            hs = out.hidden_states[-1][0]
            return hs[b].float(), hs[pos].float().mean(0)
        if pbnd is None:
            return out.hidden_states[-1][0, b].float()
        e, exact = pbnd(x["input_ids"][0].tolist(), question, text)       # step 75: (question state, clause state)
        stat["prefix_readouts"] += 1
        if e is None or e >= b:
            stat["prefix_fallback"] += 1
            e = b
        elif not exact:
            stat["prefix_partial"] += 1
        return out.hidden_states[-1][0, b].float(), out.hidden_states[-1][0, e].float()

    def dists(h):
        """(p_face, p_bear, p_rel) for ptf; (None, None, p_rel) for direct; for aux (p_face, p_bear, p_rel of its
        separate direct head) - torch, on the device. pfx: h = (question state, reference-clause state); ent: h =
        (question state, entity state)."""
        if arm in ("pfx", "ent"):
            hq, hp = h
            pf, pb = torch.softmax(heads["face"](hp), -1), torch.softmax(heads["bear"](hq), -1)
            return pf, pb, compose(pf, pb)
        if arm == "ptf":
            pf, pb = torch.softmax(heads["face"](h), -1), torch.softmax(heads["bear"](h), -1)
            return pf, pb, compose(pf, pb)
        if arm == "aux":
            pf, pb = torch.softmax(heads["face"](h), -1), torch.softmax(heads["bear"](h), -1)
            return pf, pb, torch.softmax(heads["rel"](h), -1)
        if arm == "mlp":
            pf, pb = torch.softmax(heads["face"](h), -1), torch.softmax(heads["bear"](h), -1)
            return pf, pb, torch.softmax(heads["comb"](torch.cat([pf, pb])), -1)
        return None, None, torch.softmax(heads["rel"](h), -1)

    def T(theta):
        return torch.tensor(soft(theta), device=model.device)

    def evaluate():
        model.eval()
        heads.eval()
        res = []
        with torch.no_grad():
            for it in te:
                text = V32.prompt({"question": it["question"], "options": it["options"]})
                x = prompt_x(it["image"], text)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**x, output_hidden_states=True)
                lg = out.logits[0, -1].float()[lid[:len(it["options"])]]
                pr = torch.softmax(lg, -1).tolist()
                rec = {"id": it["id"], "task": it["task"], "answer": it["answer"], "pred": int(lg.argmax()),
                       "correct": int(lg.argmax()) == it["answer"], "probs": [round(p, 4) for p in pr]}
                if it["task"] in ("dx_direction", "vs_direction"):           # limb options are anatomical: no readout
                    pf, pb, prel = dists(state(out, x, it["question"], text, box=it.get("ref_box")))
                    prel = prel.tolist()
                    ro = readout(prel, it["options"])
                    fz = max(range(len(pr)), key=lambda j: math.log(max(pr[j], 1e-9)) + math.log(max(ro[j], 1e-9)))
                    rec.update({"rel": [round(v, 4) for v in prel], "readout": [round(v, 4) for v in ro],
                                "readout_pred": max(range(len(ro)), key=lambda j: ro[j]), "fused_pred": fz,
                                "fused_correct": fz == it["answer"]})
                    if pf is not None:                    # report-only: the two factor distributions themselves
                        rec.update({"face": angle_of(pf.tolist()), "bear": angle_of(pb.tolist()),
                                    "face_p": [round(v, 4) for v in pf.tolist()],
                                    "bear_p": [round(v, 4) for v in pb.tolist()]})
                    if arm in ("aux", "mlp"):             # steps 70 / 72: the same factor heads composed exactly
                        pc = compose(pf, pb).tolist()
                        rc = readout(pc, it["options"])
                        rec.update({"rel_comp": [round(v, 4) for v in pc], "readout_comp": [round(v, 4) for v in rc],
                                    "readout_comp_pred": max(range(len(rc)), key=lambda j: rc[j])})
                else:
                    rec.update({"fused_pred": rec["pred"], "fused_correct": rec["correct"]})
                res.append(rec)
        model.train()
        heads.train()
        return res

    t0 = time.time()
    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": list(heads.parameters()), "lr": HEAD_LR}])
    allp = lora + list(heads.parameters())
    step, ex_train, log = 0, None, []
    model.train()
    for ep in range(epochs):
        order_items = tr[:]
        (random.Random(ep) if seed == 0 else random.Random(1000 * seed + ep)).shuffle(order_items)
        tot, acc_c, n_h = Counter(), Counter(), 0
        for i, it in enumerate(order_items):
            order = list(range(len(it["options"])))
            random.shuffle(order)
            opts = [it["options"][k] for k in order]
            text = V32.prompt({"question": it["question"], "options": opts})
            x = prompt_x(it["image"], text)
            P = x["input_ids"].shape[1]
            if ex_train is None:
                ex_train = text
                print("example TRAIN prompt:\n" + text, flush=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**x, output_hidden_states=True)
            lg = out.logits[0, P - 1].float()[lid[:len(opts)]]
            loss = F.cross_entropy(lg[None], torch.tensor([order.index(it["answer"])], device=lg.device))
            tot["letters"] += loss.item()
            if it["theta_rel"] is not None:
                h = state(out, x, it["question"], text, box=it.get("ref_box"))
                hf = hb = h                                  # step 75: pfx reads the facing from the clause state
                if arm in ("pfx", "ent"):                    # step 80: ent from the entity state
                    hb, hf = h
                if arm in ("ptf", "pfx", "ent") and it["phi"] is None and it["theta_cam"] is None:
                    # an answer-frame label without factor labels (step 69's human questions): the loss reaches
                    # both factor heads only through the exact composition
                    lpf, lpb = F.log_softmax(heads["face"](hf), -1), F.log_softmax(heads["bear"](hb), -1)
                    prel = compose(lpf.exp(), lpb.exp())
                    lr_ = -(T(it["theta_rel"]) * torch.log(prel + 1e-6)).sum()
                    loss = loss + W_R * lr_
                    acc_c["rel"] += adist(angle_of(prel.tolist()), it["theta_rel"]) <= BIN
                    tot["answer_only"] += 1
                elif arm in ("ptf", "aux", "mlp", "pfx", "ent") and it["phi"] is None and it["theta_cam"] is not None:
                    # step 72: the facing label is withheld; the row keeps its bearing label and its answer-frame label
                    # (the answer option's direction). ptf: the answer reaches the facing head only through the exact
                    # transform; mlp: only through the learned combiner; aux: never (its direct head takes it)
                    lpb = F.log_softmax(heads["bear"](hb), -1)
                    lb = -(T(it["theta_cam"]) * lpb).sum()
                    if arm in ("ptf", "pfx", "ent"):
                        lpf = F.log_softmax(heads["face"](hf), -1)
                        prel = compose(lpf.exp(), lpb.exp())
                        lr_ = -(T(it["theta_rel"]) * torch.log(prel + 1e-6)).sum()
                    else:
                        if arm == "mlp":
                            lpf = F.log_softmax(heads["face"](h), -1)
                            lpr = F.log_softmax(heads["comb"](torch.cat([lpf.exp(), lpb.exp()])), -1)
                        else:
                            lpr = F.log_softmax(heads["rel"](h), -1)
                        prel = lpr.exp()
                        lr_ = -(T(it["theta_rel"]) * lpr).sum()
                    loss = loss + W_F * lb + W_R * lr_
                    tot["bear"] += lb.item()
                    acc_c["bear"] += adist(angle_of(lpb.tolist()), it["theta_cam"]) <= BIN
                    acc_c["rel"] += adist(angle_of(prel.tolist()), it["theta_rel"]) <= BIN
                    tot["answer_only_bear"] += 1
                elif arm in ("ptf", "pfx", "ent"):
                    lpf, lpb = F.log_softmax(heads["face"](hf), -1), F.log_softmax(heads["bear"](hb), -1)
                    lf, lb = -(T(it["phi"]) * lpf).sum(), -(T(it["theta_cam"]) * lpb).sum()
                    prel = compose(lpf.exp(), lpb.exp())
                    lr_ = -(T(it["theta_rel"]) * torch.log(prel + 1e-6)).sum()
                    loss = loss + W_F * (lf + lb) + W_R * lr_
                    tot["face"] += lf.item()
                    tot["bear"] += lb.item()
                    acc_c["face"] += adist(angle_of(lpf.tolist()), it["phi"]) <= BIN
                    acc_c["bear"] += adist(angle_of(lpb.tolist()), it["theta_cam"]) <= BIN
                    acc_c["rel"] += adist(angle_of(prel.tolist()), it["theta_rel"]) <= BIN
                elif arm == "aux" and it["phi"] is not None:
                    # step 70: the factor heads get the ptf arm's factor labels; the answer-frame label goes to a
                    # separate direct head, so it never passes through the exact transform
                    lpf, lpb = F.log_softmax(heads["face"](h), -1), F.log_softmax(heads["bear"](h), -1)
                    lf, lb = -(T(it["phi"]) * lpf).sum(), -(T(it["theta_cam"]) * lpb).sum()
                    lpr = F.log_softmax(heads["rel"](h), -1)
                    lr_ = -(T(it["theta_rel"]) * lpr).sum()
                    loss = loss + W_F * (lf + lb) + W_R * lr_
                    tot["face"] += lf.item()
                    tot["bear"] += lb.item()
                    acc_c["face"] += adist(angle_of(lpf.tolist()), it["phi"]) <= BIN
                    acc_c["bear"] += adist(angle_of(lpb.tolist()), it["theta_cam"]) <= BIN
                    acc_c["rel"] += adist(angle_of(lpr.tolist()), it["theta_rel"]) <= BIN
                elif arm == "mlp":
                    # step 72: the ptf arm's factor labels and weights; the learned combiner replaces the exact transform
                    assert it["phi"] is not None and it["theta_cam"] is not None, "mlp: a direction row without factors"
                    lpf, lpb = F.log_softmax(heads["face"](h), -1), F.log_softmax(heads["bear"](h), -1)
                    lf, lb = -(T(it["phi"]) * lpf).sum(), -(T(it["theta_cam"]) * lpb).sum()
                    lpr = F.log_softmax(heads["comb"](torch.cat([lpf.exp(), lpb.exp()])), -1)
                    lr_ = -(T(it["theta_rel"]) * lpr).sum()
                    loss = loss + W_F * (lf + lb) + W_R * lr_
                    tot["face"] += lf.item()
                    tot["bear"] += lb.item()
                    acc_c["face"] += adist(angle_of(lpf.tolist()), it["phi"]) <= BIN
                    acc_c["bear"] += adist(angle_of(lpb.tolist()), it["theta_cam"]) <= BIN
                    acc_c["rel"] += adist(angle_of(lpr.tolist()), it["theta_rel"]) <= BIN
                else:
                    lpr = F.log_softmax(heads["rel"](h), -1)
                    lr_ = -(T(it["theta_rel"]) * lpr).sum()
                    loss = loss + W_R * lr_
                    acc_c["rel"] += adist(angle_of(lpr.tolist()), it["theta_rel"]) <= BIN
                tot["rel"] += lr_.item()
                n_h += 1
            assert torch.isfinite(loss), "GATE FAILED: non-finite loss"
            (loss / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0:
                gn = float(torch.nn.utils.clip_grad_norm_(allp, CLIP))
                stat["clipped"] += gn > CLIP
                stat["steps"] += 1
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(order_items)}: letters {tot['letters'] / (i + 1):.3f}, answer-frame head "
                      f"{tot['rel'] / max(1, n_h):.3f} ({time.time() - t0:.0f}s)", flush=True)
        rec = {"epoch": ep, "loss_letters": tot["letters"] / len(order_items), "n_head": n_h,
               "loss_rel": tot["rel"] / max(1, n_h), "train_acc_within_22.5": {k: round(100 * v / max(1, n_h), 1)
                                                                               for k, v in acc_c.items()}}
        if arm in ("ptf", "aux", "mlp", "pfx", "ent"):
            rec.update({"loss_face": tot["face"] / max(1, n_h), "loss_bear": tot["bear"] / max(1, n_h)})
            if tot["answer_only"]:                         # step 69: factor statistics over the factor-labelled items
                nf = n_h - int(tot["answer_only"])
                rec.update({"answer_only_items": int(tot["answer_only"]), "loss_face": tot["face"] / max(1, nf),
                            "loss_bear": tot["bear"] / max(1, nf),
                            "train_acc_within_22.5": {k: round(100 * v / max(1, nf if k != "rel" else n_h), 1)
                                                      for k, v in acc_c.items()}})
            if tot["answer_only_bear"]:                    # step 72: facing statistics over the facing-labelled items
                nfl = n_h - int(tot["answer_only_bear"])
                rec.update({"facing_withheld_items": int(tot["answer_only_bear"]), "loss_face": tot["face"] / max(1, nfl),
                            "train_acc_within_22.5": {k: round(100 * v / max(1, nfl if k == "face" else n_h), 1)
                                                      for k, v in acc_c.items()}})
        log.append(rec)
        print(f"[{arm} seed {seed}] {json.dumps(rec)} ({time.time() - t0:.0f}s)", flush=True)
    clip_rate = stat["clipped"] / max(1, stat["steps"])
    after = evaluate()
    dx = [r for r in after if r["task"] == "dx_direction"]
    if dx:
        print(f"[{arm} seed {seed}] debiased direction: letters {100 * sum(r['correct'] for r in dx) / len(dx):.1f} | "
              f"readout {100 * sum(r['readout_pred'] == r['answer'] for r in dx) / len(dx):.1f} | fused "
              f"{100 * sum(r['fused_correct'] for r in dx) / len(dx):.1f} ({time.time() - t0:.0f}s)", flush=True)
        if arm in ("aux", "mlp"):
            print(f"[{arm} seed {seed}] debiased direction, exact composition of the {arm} factor heads (report-only): "
                  f"{100 * sum(r['readout_comp_pred'] == r['answer'] for r in dx) / len(dx):.1f}", flush=True)
    print(f"[{arm} seed {seed}] clipping rate {100 * clip_rate:.1f}%; readout-position fallbacks {stat['fallback']} of "
          f"{stat['readouts']}", flush=True)
    if arm == "pfx":
        print(f"[{arm} seed {seed}] reference-clause readouts {stat['prefix_readouts']}: fallbacks to the question token "
              f"{stat['prefix_fallback']}, inside the clause but not at its last token {stat['prefix_partial']}", flush=True)
    if arm == "ent":
        print(f"[{arm} seed {seed}] entity readouts {stat['entity_readouts']}: in the box {stat['entity_box']}, box smaller "
              f"than a token cell {stat['entity_tiny']}, no box (every image token) {stat['entity_nobox']}; M-RoPE order "
              f"checked on {erd.checked['n']} prompts", flush=True)
    d = OUT / f"train_{arm}"
    d.mkdir(parents=True, exist_ok=True)
    name = f"{'smoke_' if args.smoke else ''}s{seed}_{arm}.json"
    extra = {}
    if arm == "mlp":                                       # step 72: the learned combiner, for offline factor swaps
        extra["comb_state"] = {k: v.detach().float().cpu().tolist() for k, v in heads["comb"].state_dict().items()}
    if arm == "pfx":
        extra.update({k: stat[k] for k in ("prefix_readouts", "prefix_fallback", "prefix_partial")})
    if arm == "ent":
        extra.update({k: stat[k] for k in ("entity_readouts", "entity_box", "entity_tiny", "entity_nobox")})
        extra["rope_checked"] = erd.checked["n"]
    n_fb, n_ro = stat["fallback"], stat["readouts"]
    post = getattr(args, "post", None)
    if post is not None:                                   # step 75: probes, linear probes, saved adapter
        extra.update(post({"model": model, "processor": processor, "heads": heads, "dists": dists, "state": state,
                           "prompt_x": prompt_x, "lid": lid, "arm": arm, "seed": seed, "smoke": args.smoke,
                           "out_dir": d, "V32": V32, "bnd": bnd}))
    json.dump({"arm": arm, "seed": seed, "smoke": args.smoke, "n_train": len(tr), "n_test": len(te), "epochs": epochs,
               "lr": args.lr, "head_lr": HEAD_LR, "grad_accum": args.grad_accum, "clip": CLIP, "clip_rate": clip_rate,
               "K": K, "sigma": SIG, "w_f": W_F, "w_r": W_R, "fallbacks": n_fb, "readouts": n_ro,
               "optimizer_steps": step, "log": log, "after": after, "example_train_prompt": ex_train,
               "seconds": round(time.time() - t0), **extra}, open(d / name, "w"))
    print(f"saved {d / name}")


# ---------------------------------------------------------------------------------------------------------- report
def compiler_factors():
    """the training-free compiler's facing and bearing (degrees) on the P-Rel direction questions (step 58 caches)."""
    S58 = S60.S58
    try:
        cache = {}
        for p in (0, 1):
            for r in load_jsonl(S58.OUT / f"cache_p{p}.jsonl"):
                cache[r["key"]] = r["val"]
        R36 = _load("r36_64", "scene_parsing.py")
        conv = tuple(json.load(open(ROOT / "runs" / "rfpe" / "oa_convention.json"))[k] for k in ("s_l", "s_d"))
        idx = S58.S54.name_index(json.load(open(S58.S54.META)))
    except (OSError, KeyError):
        return {}
    rec, out, o_cd = [], {}, S58.compile_direction

    def cd(it, P, phi):
        r = o_cd(it, P, phi)
        rec.append((P, phi))
        return r
    S58.compile_direction = cd
    try:
        for it in S58.items():
            p = cache.get(f"parse|{it['id']}")
            if it["kind"] != "direction" or p is None:
                continue
            rec.clear()
            k, _, why = S58.answer(it, p, cache, conv, idx, "body", R36)
            if k is not None and why == "ok" and rec:
                P, phi = rec[-1]
                tc = math.degrees(math.atan2(P["tgt"]["x"] - P["ref"]["x"], P["tgt"]["z"] - P["ref"]["z"])) % 360
                out["dx_" + it["id"]] = (math.degrees(phi) % 360, tc)
    finally:
        S58.compile_direction = o_cd
    return out

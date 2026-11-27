"""
Training rows built from the generator's data (question, options, teacher factors) and the test-item views.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT, load_jsonl  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "teacher"
DATA_MD5 = "dc934cc2fa07480577c4210905991691"
LET = "ABCD"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S60 = _load("s60_65", "60_training_data.py")
S61 = S60.S61
S59 = S61.S59
S58 = S60.S58


def other(h):
    return "test" if h == "train" else "train"


# --------------------------------------------------------------------------------------------------------- data
def _template_res():
    out = []
    for t in S60.DIR_T:
        a, rest = t.split("{r}")
        b, c = rest.split("{t}")
        out.append(re.compile("^" + re.escape(a) + "(?P<r>.+?)" + re.escape(b) + "(?P<t>.+?)" + re.escape(c) + "$"))
    return out


TRES = _template_res()


def names(question):
    """(reference phrase, target phrase) of a step 60 direction question, or None."""
    for rx in TRES:
        m = rx.match(question)
        if m:
            return m.group("r"), m.group("t")
    return None


def coco_fact(r):
    """step 58's fact text from step 60's stored geometry (theta_body, dist) and the question's two names."""
    nm = names(r["question"])
    if nm is None:
        return None
    t = math.radians(r["theta_body"])
    a, b = r["dist"] * math.sin(t), r["dist"] * math.cos(t)
    st = S58.strip_article
    return (f"Estimated geometry in the {st(nm[0])}'s own frame (facing direction = front): the {st(nm[1])} is "
            f"{abs(a):.1f} m to its {'right' if a > 0 else 'left'} and {abs(b):.1f} m {'in front of' if b > 0 else 'behind'} it.")


def data_rows():
    assert hashlib.md5(open(S60.DATA, "rb").read()).hexdigest() == DATA_MD5, "GATE FAILED: not step 60's data"
    return load_jsonl(S60.DATA)


def vs_rows():
    return S61.rows61()                      # 842 P-Rel rows with facts, split and the debiased options of step 61


def reader_items(half):
    rows = vs_rows()
    tr = [S59.to53(r, "body") for r in rows if r["split"] == half]
    te = [S59.to53(r, "body") for r in rows if r["split"] == other(half)]
    return tr, te


def coco_items(rows):
    out = []
    for r in rows:
        if r["kind"] != "direction":
            continue
        f = coco_fact(r)
        assert f is not None, f"GATE FAILED: names not parsed in {r['id']}: {r['question']!r}"
        out.append({"id": r["id"], "image": r["image"], "question": r["question"], "options": r["options"],
                    "answer": r["answer_body"], "task": "coco_direction", "rel": f, "cam": None})
    return out


def labels_path(half, seed, smoke):
    return OUT / f"{'smoke_' if smoke else ''}labels_{half}_s{seed}.jsonl"


# ------------------------------------------------------------------------------------------------------- teacher
def cmd_teach(args):
    """train the reader on one human half (step 61's body arm), then label step 60's direction questions with it."""
    import torch
    import transformers
    from PIL import Image
    S53 = _load("s53_65", "scaffold_training.py")
    V32 = _load("v32_65", "prompting.py")
    rows = data_rows()
    tr, te = reader_items(args.half)
    S53.split_items = lambda: (tr, te)
    S53.OUT = OUT / f"reader_{args.half}"
    cap = {}
    o_m = transformers.AutoModelForImageTextToText.from_pretrained
    o_p = transformers.AutoProcessor.from_pretrained

    def grab_m(*a, **k):
        cap["model"] = o_m(*a, **k)
        return cap["model"]

    def grab_p(*a, **k):
        cap["proc"] = o_p(*a, **k)
        return cap["proc"]
    transformers.AutoModelForImageTextToText.from_pretrained = grab_m
    transformers.AutoProcessor.from_pretrained = grab_p
    try:
        S53.cmd_train(argparse.Namespace(arm="text", seed=args.seed, epochs=3, grad_accum=4, lr=1e-4, aux_weight=1.0,
                                         smoke=args.smoke))
    finally:
        transformers.AutoModelForImageTextToText.from_pretrained = o_m
        transformers.AutoProcessor.from_pretrained = o_p
    model, proc = cap["model"], cap["proc"]               # the base model now carries the trained LoRA layers
    lid = [proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in LET]
    imgs = {}

    def image(path):
        if path not in imgs:
            im = Image.open(path).convert("RGB")
            im.thumbnail((640, 640))
            imgs[path] = im
            if len(imgs) > 64:
                imgs.pop(next(iter(imgs)))
        return imgs[path]

    def score(items):                                     # step 53's test prompt and letter scoring, unchanged
        model.eval()
        res = []
        with torch.no_grad():
            for it in items:
                q = (it["rel"] + "\n" + it["question"]) if it["rel"] else it["question"]
                text = V32.prompt({"question": q, "options": it["options"]})
                content = [{"type": "image", "image": image(it["image"])}, {"type": "text", "text": text}]
                x = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                             add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt").to(model.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**x).logits[0, -1].float()[lid[:len(it["options"])]]
                res.append({"id": it["id"], "pred": int(lg.argmax()),
                            "probs": [round(p, 4) for p in torch.softmax(lg, -1).tolist()]})
        return res
    # gate: this scoring reproduces step 53's own evaluation of the held-out half (same model, same prompts)
    run = json.load(open(S53.OUT / f"{'smoke_' if args.smoke else ''}s{args.seed}_text.json"))
    ref = {x["id"]: x for x in run["after"]}
    mine = score(te[:len(ref)] if args.smoke else te)
    same = sum(x["pred"] == ref[x["id"]]["pred"] for x in mine)
    dev = max(max(abs(a - b) for a, b in zip(x["probs"], ref[x["id"]]["probs"])) for x in mine)
    print(f"reader scoring vs step 53's evaluation on {len(mine)} held-out questions: same answer {same}, max |prob "
          f"difference| {dev:.4f}", flush=True)
    assert same >= len(mine) - 1 and dev < 0.02, "GATE FAILED: the labelling path does not reproduce step 53's scoring"
    acc = 100 * sum(x["correct"] for x in run["after"] if x["task"] == "direction") / max(
        1, sum(x["task"] == "direction" for x in run["after"]))
    print(f"reader on its held-out half ('{other(args.half)}'): direction accuracy {acc:.1f}", flush=True)
    if not args.smoke:          # a collapsed reader (constant answers, ~25) must not label the data (step 61: 73.1 / 73.6)
        assert acc >= 50, f"GATE FAILED: the reader scores {acc:.1f} on its held-out half (collapsed training?)"
    items = coco_items(rows)
    if args.smoke:
        items = items[:16]
    t0 = time.time()
    lab = score(items)
    path = labels_path(args.half, args.seed, args.smoke)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for it, x in zip(items, lab):
            f.write(json.dumps({"id": it["id"], "label": x["pred"], "probs": x["probs"], "compiler": it["answer"]}) + "\n")
    ch = sum(x["pred"] != it["answer"] for it, x in zip(items, lab))
    print(f"labelled {len(lab)} COCO direction questions ({time.time() - t0:.0f}s): the reader changes {ch} compiler labels "
          f"({100 * ch / max(1, len(lab)):.1f}%) -> {path}", flush=True)

"""
Generic LoRA training and evaluation loop for multiple-choice questions, and the item splits.

"H6" items are 425 MultihopSpatial person-perspective questions from the project's preliminary experiments. The
evaluation loaders still build them (their frozen split is gcb/multihop_split_ids.json) and then drop them: no reported
result uses them. They are kept because removing them would change the gated item lists of the frozen runs.
"""

import hashlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT, load_jsonl  # noqa: E402
from gcb.paths import module_path  # noqa: E402

RF = ROOT / "runs" / "rfpe"
OUT = ROOT / "runs" / "scaffold"
SPLIT_IDS = Path(__file__).resolve().parent / "multihop_split_ids.json"
SINGLE = ["orientation_on_the_left", "orientation_in_front_of", "orientation_viewpoint",
          "multi_object_viewpoint_towards_object", "multi_object_facing"]
LET = "ABCD"
FADE_END = 2 / 3          # fraction of optimizer steps after which the answer-frame part is always dropped
AUX_MIN = 0.05            # metres: compiled facts closer to the boundary than this are not used as aux labels
TEST_FORBIDDEN = "own frame"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------------------ data
def build():
    """The H6 probe items (step 37 build with facing = Orient Anything), without step 37's depth-map filter (no effect
    on the item set: the frozen ids are checked), with both hints and the compiled answer-frame facts."""
    R36 = _load("r36", "scene_parsing.py")
    R38 = _load("r38", "orientation_vectors.py")
    U43 = _load("u43", "fact_texts.py")
    cache = {r["key"]: r["val"] for r in load_jsonl(RF / "cache.jsonl")}
    oa = {r["key"]: r["val"] for r in load_jsonl(RF / "oa_cache.jsonl")}
    c = json.load(open(RF / "oa_convention.json"))
    conv = (c["s_l"], c["s_d"])
    items = []
    for it in json.load(open(ROOT / "data/viewpoint/3dsr.json")):
        if it["task"] not in SINGLE:
            continue
        objs = R36.parse(it["question"], it["task"])
        if not objs:
            continue
        ref = objs[0]
        pos = cache.get(f"pos|{it['image']}|{ref.lower()}")
        if pos is None or pos.get("box") is None:
            continue
        r = R38.facing_vec(it["image"], ref, cache, oa, conv)
        if r is None:
            continue
        f = tuple(r[0])
        tgts = [("camera", (0.0, 0.0))] if it["task"] == "orientation_viewpoint" else []
        P, B = {ref: (pos["x"], pos["z"])}, {ref: pos["box"]}
        for name in objs[1:]:
            p = cache.get(f"pos|{it['image']}|{name.lower()}")
            if p is None or p.get("box") is None:
                tgts = None
                break
            tgts.append((name, (p["x"], p["z"])))
            P[name], B[name] = (p["x"], p["z"]), p["box"]
        if not tgts:
            continue
        rx, rz = f[1], -f[0]                        # the reference's right vector (step 36 convention)
        facts, parts = [], []
        for name, (x, z) in tgts:
            a = (x - P[ref][0]) * rx + (z - P[ref][1]) * rz
            b = (x - P[ref][0]) * f[0] + (z - P[ref][1]) * f[1]
            facts.append((name, a, b))
            parts.append(f"the {name} is {abs(a):.1f} m to its {'right' if a > 0 else 'left'} and {abs(b):.1f} m "
                         f"{'in front of' if b > 0 else 'behind'} it")
        h6hint = f"Estimated geometry in the {ref}'s own frame (facing direction = front): " + "; ".join(parts) + "."
        T = U43.texts({"objs": objs, "P": P, "B": B, "task": it["task"]}, f)
        assert T["rel"] == h6hint, f"answer-frame hint differs from H6 for {it['id']}"
        assert TEST_FORBIDDEN not in T["cam"], "camera-frame hint must not contain answer-frame text"
        split = "test" if int(hashlib.md5(it["image"].encode()).hexdigest(), 16) % 2 else "train"
        items.append({**it, "ref": ref, "facts": facts, "rel": T["rel"], "cam": T["cam"], "split": split})
    return items


def aux_questions(it):
    """Answer-frame facts as two-way questions (labels = the compiler's output for the GIVEN evidence)."""
    out = []
    stem = (f"Imagine standing at the {it['ref']}'s position and facing the same direction as the {it['ref']}.")
    for name, a, b in it["facts"]:
        tgt = "the camera" if name == "camera" else f"the {name}"
        if abs(a) >= AUX_MIN:
            out.append({"question": f"{stem} Is {tgt} on your left or on your right?",
                        "options": ["on your left", "on your right"], "answer": 1 if a > 0 else 0})
        if abs(b) >= AUX_MIN:
            out.append({"question": f"{stem} Is {tgt} in front of you or behind you?",
                        "options": ["in front of you", "behind you"], "answer": 0 if b > 0 else 1})
    return out


def split_items():
    items = build()
    tr = [it for it in items if it["split"] == "train"]
    te = [it for it in items if it["split"] == "test"]
    ids = json.load(open(SPLIT_IDS))
    assert [it["id"] for it in te] == ids["test"], "GATE FAILED: test split / order differs from the frozen H6 split"
    assert sorted(it["id"] for it in tr) == sorted(ids["train"]), "GATE FAILED: train split differs from H6"
    return tr, te


# -------------------------------------------------------------------------------------------------------- training
def cmd_train(args):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    O25 = _load("o25", "backbone.py")
    V32 = _load("v32", "prompting.py")
    seed, arm = args.seed, args.arm
    random.seed(seed)                       # global stream: option-order shuffles (as in H6)
    torch.manual_seed(seed)
    tr, te = split_items()
    epochs = args.epochs
    if args.smoke:
        tr, te, epochs = tr[:16], te[:8], 1
    print(f"[{arm} seed {seed}] train {len(tr)} | test {len(te)} | epochs {epochs}", flush=True)

    processor = AutoProcessor.from_pretrained(O25.DEFAULT_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(O25.DEFAULT_MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=O25.LORA_TARGETS, bias="none"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lid = [processor.tokenizer.encode(L, add_special_tokens=False)[0] for L in LET]
    assert len(set(lid)) == len(lid), "letter tokens are not distinct single tokens"

    imgs = {}

    def image(path):
        if path not in imgs:
            im = Image.open(path).convert("RGB")
            im.thumbnail((640, 640))
            imgs[path] = im
            if len(imgs) > 64:
                imgs.pop(next(iter(imgs)))
        return imgs[path]

    def text_of(hint, question, options):
        return V32.prompt({"question": (hint + "\n" + question) if hint else question, "options": options})

    def letter_logits(path, text, n):
        content = [{"type": "image", "image": image(path)}, {"type": "text", "text": text}]
        x = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                          add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt").to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**x).logits[0, -1].float()[lid[:n]]

    def test_hint(it):
        return {"none": "", "text": it["rel"]}.get(arm, it["cam"])

    def evaluate():
        model.eval()
        res = []
        with torch.no_grad():
            for it in te:
                text = text_of(test_hint(it), it["question"], it["options"])
                if arm in ("cam", "fade", "aux"):
                    assert TEST_FORBIDDEN not in text, "LEAK: answer-frame text in a camera-frame test prompt"
                lg = letter_logits(it["image"], text, len(it["options"]))
                pr = torch.softmax(lg, -1).tolist()
                res.append({"id": it["id"], "task": it["task"], "pred": int(lg.argmax()), "answer": it["answer"],
                            "correct": int(lg.argmax()) == it["answer"], "probs": [round(p, 4) for p in pr]})
        model.train()
        return res

    ex_test = text_of(test_hint(te[0]), te[0]["question"], te[0]["options"])
    print("example TEST prompt:\n" + ex_test, flush=True)
    t0 = time.time()
    if arm in ("fade", "aux"):                 # same test prompt and same base model as cam: identical, not repeated
        before = []
        print(f"[{arm} seed {seed}] test before training: = cam (same prompt, same base model)", flush=True)
    else:
        before = evaluate()
        acc_b = 100 * sum(r["correct"] for r in before) / len(before)
        print(f"[{arm} seed {seed}] test before training: {acc_b:.1f} ({time.time() - t0:.0f}s)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    total_steps = max(1, epochs * (len(tr) // args.grad_accum))
    rng_fade = random.Random(20000 + seed)        # separate streams: the global stream stays identical to H6
    rng_aux = random.Random(30000 + seed)
    step, ex_train, ex_aux, log = 0, None, None, []
    model.train()
    for ep in range(epochs):
        order_items = tr[:]
        (random.Random(ep) if seed == 0 else random.Random(1000 * seed + ep)).shuffle(order_items)
        tot, tot_aux, n_aux, kept = 0.0, 0.0, 0, 0
        for i, it in enumerate(order_items):
            order = list(range(len(it["options"])))
            random.shuffle(order)
            opts = [it["options"][k] for k in order]
            if arm == "none":
                hint = ""
            elif arm == "text":
                hint = it["rel"]
            elif arm == "fade":
                p_keep = max(0.0, 1.0 - step / (FADE_END * total_steps))
                keep = rng_fade.random() < p_keep
                kept += keep
                hint = it["cam"] + ("\n" + it["rel"] if keep else "")
            else:                                  # cam, aux
                hint = it["cam"]
            text = text_of(hint, it["question"], opts)
            if ex_train is None:
                ex_train = text
                print("example TRAIN prompt:\n" + text, flush=True)
            lg = letter_logits(it["image"], text, len(opts))
            loss = F.cross_entropy(lg[None], torch.tensor([order.index(it["answer"])], device=lg.device))
            assert torch.isfinite(loss), "GATE FAILED: non-finite loss"
            (loss / args.grad_accum).backward()
            tot += loss.item()
            if arm == "aux":
                qs = aux_questions(it)
                if qs:
                    q = qs[rng_aux.randrange(len(qs))]
                    o2 = [0, 1]
                    rng_aux.shuffle(o2)
                    text2 = text_of(it["cam"], q["question"], [q["options"][k] for k in o2])
                    if ex_aux is None:
                        ex_aux = text2
                        print("example AUX prompt:\n" + text2, flush=True)
                    lg2 = letter_logits(it["image"], text2, 2)
                    loss2 = F.cross_entropy(lg2[None], torch.tensor([o2.index(q["answer"])], device=lg2.device))
                    assert torch.isfinite(loss2), "GATE FAILED: non-finite aux loss"
                    (args.aux_weight * loss2 / args.grad_accum).backward()
                    tot_aux += loss2.item()
                    n_aux += 1
            if (i + 1) % args.grad_accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
        rec = {"epoch": ep, "loss": tot / len(order_items)}
        if arm == "fade":
            rec["kept_rel_share"] = kept / len(order_items)
        if arm == "aux":
            rec["aux_loss"] = tot_aux / max(1, n_aux)
            rec["aux_n"] = n_aux
        log.append(rec)
        print(f"[{arm} seed {seed}] {json.dumps(rec)} ({time.time() - t0:.0f}s)", flush=True)
    after = evaluate()
    acc_a = 100 * sum(r["correct"] for r in after) / len(after)
    print(f"[{arm} seed {seed}] test after training: {acc_a:.1f} ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{'smoke_' if args.smoke else ''}s{seed}_{arm}.json"
    json.dump({"arm": arm, "seed": seed, "smoke": args.smoke, "n_train": len(tr), "n_test": len(te),
               "epochs": epochs, "lr": args.lr, "grad_accum": args.grad_accum, "aux_weight": args.aux_weight,
               "optimizer_steps": step, "log": log, "before": before, "after": after,
               "example_train_prompt": ex_train, "example_aux_prompt": ex_aux, "example_test_prompt": ex_test,
               "seconds": round(time.time() - t0)}, open(OUT / name, "w"))
    print(f"saved {OUT / name}")

"""
ViewSpatial-Bench person-perspective relative-direction items: loading, reference parsing, the eight
directions, nearest-option assignment and the percentile bootstrap.
"""

import hashlib
import importlib.util
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

VSB_COMMIT = "2e85a5e41a29e7919b1d326d8aba316661579983"
VSB_MD5 = "b9e6d108ba71a850d92f08f4504b074c"
VSB_DIR = ROOT / "data" / "raw" / "viewspatial"                  # data/raw/ is not tracked by git
VSB_JSON = VSB_DIR / "eval" / "ViewSpatial-Bench.json"
IMG_DIR = ROOT / "data" / "raw" / "coco_val2017"
OUT = ROOT / "runs" / "viewspatial"
QTYPE = "Person perspective - Relative Direction"
SEL = ("V1", 0.6, None)                                            # step 54's setting
MIN_KP = 0.3
D8 = {"front": 0, "front-right": 45, "right": 90, "back-right": 135, "back": 180, "back-left": 225, "left": 270,
      "front-left": 315}
PERSON = re.compile(r"\b(man|men|woman|women|boy|boys|girl|girls|person|people|child|children|kid|kids|lady|ladies|guy|"
                    r"guys|player|players|skier|surfer|skateboarder|snowboarder|rider|batter|catcher|pitcher|umpire|chef|"
                    r"cook|baby|toddler|gentleman|father|mother|referee|he|she|athlete|tennis player|policeman|officer|"
                    r"worker|teenager|student|bride|groom|soldier|waiter|waitress|customer|passenger|driver)\b")
ANIMAL = re.compile(r"\b(horse|horses|dog|dogs|puppy|cat|cats|kitten|cow|cows|sheep|lamb|elephant|elephants|giraffe|"
                    r"giraffes|zebra|zebras|bird|birds|bear|bears|duck|goose|pigeon|parrot|calf|pony|ox|bull|monkey)\b")
LIMB = re.compile(r"\bwhich\s+(hand|foot|leg|arm)\b", re.I)
JOINTS = {"hand": (9, 10), "foot": (15, 16)}                       # COCO: (left, right) wrist / ankle


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S54 = _load("s54", "person_frames.py")


# ------------------------------------------------------------------------------------------------------------ data
def strip_article(p):
    return re.sub(r"^(?:the|this|that|a|an|his|her)\s+", "", p.strip())


def ref_kind(phrase):
    p = phrase.lower()
    return "person" if PERSON.search(p) else "animal" if ANIMAL.search(p) else "other"


def items():
    raw = open(VSB_JSON, "rb").read()
    md5 = hashlib.md5(raw).hexdigest()
    assert md5 == VSB_MD5, f"GATE FAILED: ViewSpatial-Bench.json md5 {md5} (expected {VSB_MD5}, commit {VSB_COMMIT})"
    out = []
    for i, r in enumerate(json.loads(raw)):
        if r["question_type"] != QTYPE:
            continue
        opts = [re.sub(r"^[A-D]\.\s*", "", c).strip() for c in r["choices"].split("\n")]
        gold = re.sub(r"^[A-D]\.\s*", "", r["answer"]).strip()
        assert gold in opts, f"gold not among the options for item {i}"
        fn = Path(r["image_path"][0]).name
        out.append({"id": f"vs{i}", "file": fn, "question": r["question"].strip(), "options": opts,
                    "answer": opts.index(gold), "kind": "limb" if LIMB.search(r["question"]) else "direction",
                    "part": int(hashlib.md5(fn.encode()).hexdigest(), 16) % 2})
    return out


# ------------------------------------------------------------------------------------------------------- geometry
def angle_of(f):
    return math.atan2(f[0], f[1]) % (2 * math.pi)


def qwen_phi(lp, R36):
    b = max(range(len(lp)), key=lambda k: lp[k])
    return angle_of(R36.FACING[b][1])


def oa_phi(o, conv):
    sl, sd = conv
    p = math.radians(o["az"])
    return angle_of((-sl * math.sin(p), -sd * math.cos(p)))


def head_phi(rec, idx, tau=0.5):
    """head yaw from the face keypoints (report-only ablation; the rule of the 2026-11-20 CPU check)."""
    P = lambda n: (rec["kp"][idx[n]], rec["score"][idx[n]])
    ok = lambda n: P(n)[1] >= MIN_KP
    face = max(P(n)[1] for n in ("nose", "l_eye", "r_eye"))
    if ok("l_ear") and ok("r_ear"):
        hx, w = (P("l_ear")[0][0] + P("r_ear")[0][0]) / 2, abs(P("l_ear")[0][0] - P("r_ear")[0][0])
    elif ok("l_eye") and ok("r_eye"):
        hx, w = (P("l_eye")[0][0] + P("r_eye")[0][0]) / 2, 2.5 * abs(P("l_eye")[0][0] - P("r_eye")[0][0])
    else:
        return None
    side = [P(n)[0][0] for n in (("nose",) if ok("nose") else ("l_eye", "r_eye")) if ok(n)]
    if not side:
        return None
    sn = max(-1.0, min(1.0, (sum(side) / len(side) - hx) / max(1.0, 0.5 * w)))
    cs = math.sqrt(max(0.0, 1 - sn * sn)) * (-1 if face >= tau else 1)
    return math.atan2(sn, cs) % (2 * math.pi)


def nearest_option(theta_deg, options):
    d = lambda o: min(abs(D8[o] - theta_deg) % 360, 360 - abs(D8[o] - theta_deg) % 360)
    return min(range(len(options)), key=lambda k: (d(options[k]), k))


def box_dist(pt, b):                                                   # point to a pixel box (x1, y1, x2, y2)
    dx = max(b[0] - pt[0], 0.0, pt[0] - b[2])
    dy = max(b[1] - pt[1], 0.0, pt[1] - b[3])
    return math.hypot(dx, dy)


def compile_direction(it, P, facing_phi_ref):
    """(option index, fact text) from the reference / target positions and the reference facing angle."""
    pr, pt = P["ref"], P["tgt"]
    f = (math.sin(facing_phi_ref), math.cos(facing_phi_ref))
    r = (f[1], -f[0])
    dx, dz = pt["x"] - pr["x"], pt["z"] - pr["z"]
    a, b = dx * r[0] + dz * r[1], dx * f[0] + dz * f[1]
    theta = math.degrees(math.atan2(a, b)) % 360
    k = nearest_option(theta, it["options"])
    fact = (f"Estimated geometry in the {strip_article(it['parse']['ref'])}'s own frame (facing direction = front): the "
            f"{strip_article(it['parse']['tgt'])} is {abs(a):.1f} m to its {'right' if a > 0 else 'left'} and {abs(b):.1f} m "
            f"{'in front of' if b > 0 else 'behind'} it.")
    return k, fact, theta


def compile_limb(it, rec, obj_box_px):
    """(option index, fact text) from the person's keypoint record (pixel coordinates) and the object box (pixels)."""
    limb = it["parse"].get("limb") or "hand"
    jl, jr = JOINTS[limb]
    cand = [(s, j) for s, j in (("left", jl), ("right", jr)) if rec["score"][j] >= MIN_KP]
    if not cand:
        return None, None
    if it["parse"].get("raise"):
        sh = {"left": 5, "right": 6}
        score = lambda s, j: rec["kp"][j][1] - rec["kp"][sh[s]][1]          # smaller = higher above the shoulder
        side = min(cand, key=lambda c: (score(*c), c[0]))[0]
        what = "raised higher"
    else:
        if obj_box_px is None:
            return None, None
        cx, cy = (obj_box_px[0] + obj_box_px[2]) / 2, (obj_box_px[1] + obj_box_px[3]) / 2
        key = lambda c: (box_dist(rec["kp"][c[1]], obj_box_px), math.hypot(rec["kp"][c[1]][0] - cx, rec["kp"][c[1]][1] - cy))
        side = min(cand, key=key)[0]
        what = f"closest to the {strip_article(it['parse']['obj'])}"
    if side not in it["options"]:
        return None, None
    fact = (f"Estimated from body keypoints: the {strip_article(it['parse']['person'])}'s {side} {limb} is the one "
            f"{what}.")
    return it["options"].index(side), fact


# ------------------------------------------------------------------------------------------------------------- run
class Models:
    """All model calls of this step (one place; the CPU test replaces this class with deterministic fakes)."""

    def __init__(self):
        import numpy as np
        import torch
        from transformers import (AutoImageProcessor, AutoModelForDepthEstimation, AutoProcessor,
                                  VitPoseForPoseEstimation)
        self.np, self.torch = np, torch
        P33 = _load("p33", "vlm_loading.py")
        self.R36 = _load("r36", "scene_parsing.py")
        self.qproc, self.qmodel = P33.load_model("none")
        self.lid = [self.qproc.tokenizer.encode(L, add_special_tokens=False)[0] for L in "ABCDEFGH"]
        assert len(set(self.lid)) == 8, "letter tokens are not distinct single tokens"
        self.dproc = AutoImageProcessor.from_pretrained("apple/DepthPro-hf")
        self.dmodel = AutoModelForDepthEstimation.from_pretrained("apple/DepthPro-hf", dtype=torch.float16).to("cuda").eval()
        self.kproc = AutoProcessor.from_pretrained(S54.MODEL_ID)
        self.kmodel = VitPoseForPoseEstimation.from_pretrained(S54.MODEL_ID, dtype=torch.float32).to("cuda").eval()
        self.id2label = {int(k): v for k, v in self.kmodel.config.id2label.items()}
        self._load_oa()

    def _load_oa(self):                       # Orient Anything exactly as step 38 loads it
        torch = self.torch
        sys.path.insert(0, str(ROOT / "third_party" / "Orient-Anything"))
        from vision_tower import DINOv2_MLP  # noqa: E402
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor
        dino = None
        for fname, odim in (("ronormsigma1/dino_weight.pt", 360 + 180 + 360 + 2), ("croplargeEX2/dino_weight.pt", 360 + 180 + 180 + 2)):
            try:
                ckpt = hf_hub_download("Viglong/Orient-Anything", fname, repo_type="model")
                dino = DINOv2_MLP(dino_mode="large", in_dim=1024, out_dim=odim, evaluate=True, mask_dino=False,
                                  frozen_back=False)
                sd = torch.load(ckpt, map_location="cpu")
                ren = {".attention.attention.query.": ".attention.q_proj.", ".attention.attention.key.": ".attention.k_proj.",
                       ".attention.attention.value.": ".attention.v_proj.", ".attention.output.dense.": ".attention.o_proj."}
                want = set(dino.state_dict().keys())
                if not any(k in want for k in sd if ".attention." in k):
                    for a, b in ren.items():
                        sd = {k.replace(a, b): v for k, v in sd.items()}
                assert set(sd) == want, "Orient Anything checkpoint keys differ"
                dino.load_state_dict(sd)
                print(f"Orient Anything checkpoint: {fname}", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"checkpoint {fname} failed: {type(e).__name__}: {str(e)[:300]}")
                dino = None
        assert dino is not None, "GATE FAILED: no Orient Anything checkpoint could be loaded"
        self.oa_model = dino.eval().to("cuda")
        self.oa_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-large")

    def _chat(self, img, text):
        content = ([{"type": "image", "image": img}] if img is not None else []) + [{"type": "text", "text": text}]
        return self.qproc.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                              add_generation_prompt=True, return_dict=True,
                                              return_tensors="pt").to(self.qmodel.device)

    def generate(self, img, text, n=64):
        x = self._chat(img, text)
        with self.torch.no_grad():
            g = self.qmodel.generate(**x, max_new_tokens=n, do_sample=False)
        return self.qproc.tokenizer.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True)

    def ground(self, thumb, name):            # step 36: same prompt, same 640-px image, relative 0..1000 boxes
        txt = self.generate(thumb, f'Locate the {name} in the image. Output its bounding box as JSON: '
                                   f'{{"bbox_2d": [x1, y1, x2, y2]}}.', 48)
        m = re.search(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]", txt)
        nums = [float(v) for v in m.groups()] if m else []
        if len(nums) < 4 or nums[2] <= nums[0] or nums[3] <= nums[1]:
            return None
        s = 1000.0 if max(nums) > 1.5 else 1.0
        return [min(max(v / s, 0.0), 1.0) for v in nums]

    def letter_probs(self, thumb, text, n):
        x = self._chat(thumb, text)
        with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            lg = self.qmodel(**x).logits[0, -1].float()[self.lid[:n]]
        return self.torch.softmax(lg, -1).tolist()

    def qwen_facing(self, thumb, name):       # step 36 prompt and options
        R36 = self.R36
        opts = "\n".join(f"{R36.LET[k]}. {d}" for k, (d, _) in enumerate(R36.FACING))
        x = self._chat(thumb, f"Look at the {name}. Which direction is the {name} facing, as seen in this image?\n{opts}\n"
                              f"Answer with the option's letter from the given choices directly.")
        with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            lg = self.qmodel(**x).logits[0, -1].float()
        return self.torch.log_softmax(lg[self.lid[:len(R36.FACING)]], -1).tolist()

    def depth(self, thumb):                   # step 36: Depth Pro on the 640-px image
        W, H = thumb.size
        x = self.dproc(images=thumb, return_tensors="pt").to("cuda")
        x = {k: (v.half() if v.is_floating_point() else v) for k, v in x.items()}
        with self.torch.no_grad():
            o = self.dmodel(**x)
        post = self.dproc.post_process_depth_estimation(o, target_sizes=[(H, W)])[0]
        fl = post.get("focal_length")
        fpx = float(fl) if fl is not None else W / (2 * math.tan(math.radians(30)))
        return post["predicted_depth"].float().squeeze().cpu(), fpx

    def keypoints(self, full, box):           # step 54: COCO x, y, w, h box in pixels of the full image
        W, H = full.size
        x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        bx = self.np.array([[x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]], dtype=self.np.float32)
        inputs = self.kproc(full, boxes=[bx], return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            r = self.kproc.post_process_pose_estimation(self.kmodel(**inputs), boxes=[bx])[0][0]
        return {"labels": [int(v) for v in r["labels"].tolist()],
                "kp": [[round(float(a), 1), round(float(b), 1)] for a, b in r["keypoints"].tolist()],
                "score": [round(float(v), 3) for v in r["scores"].tolist()], "box": box, "W": W, "H": H}

    def orient(self, full, box):              # step 38: crop with a 10% margin
        W, H = full.size
        mx, my = 0.1 * (box[2] - box[0]), 0.1 * (box[3] - box[1])
        crop = full.crop((max(0, (box[0] - mx) * W), max(0, (box[1] - my) * H), min(W, (box[2] + mx) * W),
                          min(H, (box[3] + my) * H)))
        x = self.oa_proc(images=crop, return_tensors="pt")
        with self.torch.no_grad():
            pred = self.oa_model({"pixel_values": x["pixel_values"].to("cuda")})
        az = float(self.torch.argmax(pred[:, 0:360], dim=-1))
        conf = float(self.torch.softmax(pred[:, -2:], dim=-1)[0][0])
        return {"az": az, "conf": conf}


def answer(it, p, cache, conv, idx, source, R36, kp_override=None):
    """(option index or None, fact or None, why) for one question; source = person facing for direction questions."""
    if "failed" in p:
        return None, None, "parse failed"
    if it["kind"] == "limb":
        person = strip_article(p["person"])
        rec = kp_override or cache.get(f"kp|{it['file']}|{person}")
        if rec is None:
            return None, None, "no person box"
        obj_px = None
        if p.get("obj"):
            ob = cache.get(f"box|{it['file']}|{strip_article(p['obj'])}")
            if ob is None:
                return None, None, "no object box"
            obj_px = [ob[0] * rec["W"], ob[1] * rec["H"], ob[2] * rec["W"], ob[3] * rec["H"]]
        k, fact = compile_limb({**it, "parse": p}, rec, obj_px)
        return k, fact, "ok" if k is not None else "limb keypoints not found"
    ref, tgt = strip_article(p["ref"]), strip_article(p["tgt"])
    P = {"ref": cache.get(f"pos|{it['file']}|{ref}"), "tgt": cache.get(f"pos|{it['file']}|{tgt}")}
    if P["ref"] is None or P["tgt"] is None:
        return None, None, "no box / position"
    kind = ref_kind(p["ref"])
    face, oa = cache.get(f"face|{it['file']}|{ref}"), cache.get(f"oa|{it['file']}|{ref}")
    step38 = (oa_phi(oa, conv) if (oa and oa["conf"] >= 0.5) else (qwen_phi(face, R36) if face else None))
    why = "ok"
    if kind == "person" and source in ("body", "head"):
        rec = kp_override or cache.get(f"kp|{it['file']}|{ref}")
        phi = (S54.facing_phi(rec, *SEL, idx) if source == "body" else head_phi(rec, idx)) if rec else None
        if phi is None:                                    # shoulders (head) not found: the step 38 rule, as in step 55
            phi, why = step38, "person facing from the step 38 rule"
    elif source == "qwen":
        phi = qwen_phi(face, R36) if face else None
    else:                                                  # step 38 rule (animals / objects; 'oa' ablation for persons)
        phi = step38
    if phi is None:
        return None, None, "no facing"
    k, fact, theta = compile_direction({**it, "parse": p}, P, phi)
    return k, fact, why


# ---------------------------------------------------------------------------------------------------------- report
def boot(diffs, n=10000, seed=0):
    rnd = random.Random(seed)
    k = len(diffs)
    m = sorted(sum(diffs[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * m[int(0.025 * n)], 100 * m[int(0.975 * n)]

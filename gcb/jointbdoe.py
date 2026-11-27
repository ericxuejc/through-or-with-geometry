"""
JointBDOE body-orientation teacher: runtime, detection-to-person matching, facing conventions and the cached
facings for the ViewSpatial-Bench persons.
"""

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gcb.paths import module_path  # noqa: E402
TP = ROOT / "third_party" / "JointBDOE"
HF_REPO = "HoyerChou/JointBDOE"
WEIGHTS = "coco_l_1024_e500_t010_w005_best.pt"
IMGSZ, CONF, NMS_IOU, MATCH_IOU = 1024, 0.3, 0.45, 0.5
CONVENTIONS = [(s, c) for s in (1, -1) for c in (0, 180)]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S58 = _load("s58_67", "viewspatial.py")
S61 = _load("s61_67", "61_debiased_benchmark.py")
S54 = S58.S54


def load_jsonl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def dif(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def to_phi(angle, conv):
    s, c = conv
    return (c + s * angle) % 360.0


# ------------------------------------------------------------------------------------------------------- the data
def context():
    """step 58's caches and helpers, exactly as step 61's compiler_debiased reads them."""
    cache = {}
    for p in (0, 1):
        for r in load_jsonl(S58.OUT / f"cache_p{p}.jsonl"):
            cache[r["key"]] = r["val"]
    R36 = _load("r36_67", "scene_parsing.py")
    conv = tuple(json.load(open(ROOT / "runs" / "rfpe" / "oa_convention.json"))[k] for k in ("s_l", "s_d"))
    idx = S54.name_index(json.load(open(S54.META)))
    its = {it["id"]: it for it in S58.items()}
    rows = [r for r in S61.rows61() if r["kind"] == "direction"]
    return cache, R36, conv, idx, its, rows


def person_ref(cache, r):
    """(parse, reference name) when the question's reference is a person with a grounded position, else None."""
    p = cache.get(f"parse|{r['id']}")
    if not p or "failed" in p or S58.ref_kind(p["ref"]) != "person":
        return None
    return p, S58.strip_article(p["ref"])


def match(ctx, dets):
    """id -> (JointBDOE angle, IoU, confidence) for person references matched to a detection."""
    cache, R36, conv, idx, its, rows = ctx
    by_file = {Path(d["image"]).name: d for d in dets}
    out = {}
    for r in rows:
        pr = person_ref(cache, r)
        if pr is None:
            continue
        p, ref = pr
        tgt = S58.strip_article(p["tgt"])
        if cache.get(f"pos|{r['file']}|{ref}") is None or cache.get(f"pos|{r['file']}|{tgt}") is None:
            continue
        d, box = by_file.get(r["file"]), cache.get(f"box|{r['file']}|{ref}")
        if d is None or box is None or "dets" not in d:
            continue
        W, H = d["W"], d["H"]
        rb = [box[0] * W, box[1] * H, box[2] * W, box[3] * H]
        best = max(((iou(rb, x["box"]), x) for x in d["dets"] if x["conf"] >= CONF), default=(0.0, None), key=lambda t: t[0])
        if best[1] is not None and best[0] >= MATCH_IOU:
            out[r["id"]] = (best[1]["angle"], round(best[0], 3), best[1]["conf"])
    return out


# ------------------------------------------------------------------------------------------------- JointBDOE runtime
class _Stub(types.ModuleType):
    """stands in for an optional import of JointBDOE's YOLOv5 utilities that the inference path never calls."""
    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        from unittest.mock import MagicMock
        return MagicMock(name=f"{self.__name__}.{k}")


def _nms(boxes, scores, thr):
    import torch
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(int(i))
        if order.numel() == 1:
            break
        b, rest = boxes[i], boxes[order[1:]]
        w = (torch.minimum(b[2], rest[:, 2]) - torch.maximum(b[0], rest[:, 0])).clamp(min=0)
        h = (torch.minimum(b[3], rest[:, 3]) - torch.maximum(b[1], rest[:, 1])).clamp(min=0)
        inter = w * h
        u = (b[2] - b[0]) * (b[3] - b[1]) + (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1]) - inter
        order = order[1:][inter / u <= thr]
    return torch.tensor(keep, dtype=torch.long)


def jb_runtime():
    """import JointBDOE's model code; optional modules it imports at module level but never uses at inference are
    replaced by stubs only when they are not installed (the main venv is not modified)."""
    for name in ("cv2", "pandas", "seaborn", "matplotlib", "matplotlib.pyplot", "scipy", "scipy.signal", "pkg_resources",
                 "thop", "requests", "yaml", "tqdm", "wandb", "pycocotools", "pafy", "google", "albumentations"):
        try:
            importlib.import_module(name)
        except Exception:
            sys.modules[name] = _Stub(name)
    try:
        importlib.import_module("torchvision")
    except Exception:
        tv = _Stub("torchvision")
        tv.ops = types.SimpleNamespace(nms=_nms, box_iou=None)
        tv.__version__ = "0"
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.ops"] = tv.ops
    sys.path.insert(0, str(TP))
    import torch
    _tl = torch.load
    torch.load = lambda *a, **k: _tl(*a, **{**k, "weights_only": False})   # the checkpoint is a pickled YOLOv5 model
    from models.experimental import attempt_load
    from utils.general import non_max_suppression, scale_coords
    return torch, attempt_load, non_max_suppression, scale_coords


def letterbox(img, new, stride, color=(114, 114, 114)):
    """YOLOv5's letterbox(auto=True) with PIL: keep the aspect ratio, long side = new, pad to a multiple of the stride.
    returns (uint8 HxWx3 RGB array, ratio, (pad_w, pad_h))."""
    import numpy as np
    from PIL import Image
    w0, h0 = img.size
    r = min(new / h0, new / w0)
    w1, h1 = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (new - w1) % stride / 2, (new - h1) % stride / 2
    if (w1, h1) != (w0, h0):
        img = img.resize((w1, h1), Image.BILINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = Image.new("RGB", (w1 + left + right, h1 + top + bottom), color)
    canvas.paste(img, (left, top))
    return np.asarray(canvas), r, (dw, dh)


def weights_path():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, WEIGHTS)

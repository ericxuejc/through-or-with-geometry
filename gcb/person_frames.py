"""
Pose-grounded person frames: COCO keypoints, the shoulder-keypoint facing rule and person name indexing.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402

OUT = ROOT / "runs" / "person_frames"
META = OUT / "meta.json"
MODEL_ID = "usyd-community/vitpose-base-simple"
MIN_KP = 0.3
COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip",
        "l_kn", "r_kn", "l_an", "r_an"]


# ----------------------------------------------------------------------------------------------------- facing rule
def name_index(meta):
    """keypoint name -> index in the 17-vector, from the model's id2label (COCO order as fallback)."""
    lab = {int(k): v.lower().replace(" ", "_").replace("-", "_") for k, v in meta.get("id2label", {}).items()}
    want = {"nose": ["nose"], "l_eye": ["l_eye", "left_eye"], "r_eye": ["r_eye", "right_eye"],
            "l_ear": ["l_ear", "left_ear"], "r_ear": ["r_ear", "right_ear"],
            "l_sh": ["l_shoulder", "left_shoulder"], "r_sh": ["r_shoulder", "right_shoulder"],
            "l_hip": ["l_hip", "left_hip"], "r_hip": ["r_hip", "right_hip"]}
    idx = {}
    for key, names in want.items():
        hit = [i for i, v in lab.items() if v in names]
        idx[key] = hit[0] if len(hit) == 1 else COCO.index(key)
    return idx


def facing_phi(rec, variant, k, tau, idx):
    """facing angle phi (radians, f = (sin phi, cos phi)) or None when the shoulders are not found."""
    lab = rec["labels"]
    pos = {lab[j]: j for j in range(len(lab))}          # label id -> position in the arrays
    def P(n):
        j = pos.get(idx[n])
        return None if j is None else (rec["kp"][j], rec["score"][j])
    def ok(n):
        v = P(n)
        return v is not None and v[1] >= MIN_KP
    if not (ok("l_sh") and ok("r_sh")):
        return None
    (lx, ly), _ = P("l_sh")
    (rx_, ry), _ = P("r_sh")
    s = lx - rx_
    mx, my = (lx + rx_) / 2, (ly + ry) / 2
    if ok("l_hip") and ok("r_hip"):
        (hx1, hy1), _ = P("l_hip")
        (hx2, hy2), _ = P("r_hip")
        T = math.hypot(mx - (hx1 + hx2) / 2, my - (hy1 + hy2) / 2)
    else:
        T = 0.35 * (rec["box"][3] - rec["box"][1]) * rec["H"]
    c = max(-1.0, min(1.0, s / (k * max(T, 1.0))))
    face = max((P(n)[1] if P(n) else 0.0) for n in ("nose", "l_eye", "r_eye"))
    if variant == "V1":
        cosphi = -c
    elif variant == "V2":
        cosphi = -abs(c) if face >= tau else abs(c)
    else:
        cosphi = -abs(c) if face >= tau + 0.2 else (abs(c) if face <= tau - 0.2 else -c)
    if ok("nose"):
        dx = P("nose")[0][0] - mx
    else:
        heads = [P(n)[0][0] for n in ("l_eye", "r_eye", "l_ear", "r_ear") if ok(n)]
        dx = (sum(heads) / len(heads) - mx) if heads else 0.0
    if dx == 0.0:
        cosphi, sinphi = (1.0 if cosphi >= 0 else -1.0), 0.0
    else:
        sinphi = math.copysign(math.sqrt(max(0.0, 1.0 - cosphi * cosphi)), dx)
    return math.atan2(sinphi, cosphi) % (2 * math.pi)

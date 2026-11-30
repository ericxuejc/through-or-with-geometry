"""
Step 101 (GPU, round 37; position-sensitivity diagnostic, written before any shifted detection exists): DOES
JOINTBDOE'S FACING CHANGE WITH THE PERSON'S IMAGE POSITION WHEN THE APPEARANCE IS HELD FIXED?

Why. The bearing is computed in the camera frame (angle from the optical axis direction). A facing estimated from
appearance is, physically, relative to the viewing ray from the camera to the person, which differs from the optical
axis by alpha = atan(horizontal offset / focal length). Composing a ray-relative facing with a camera-frame bearing
mixes frames (error alpha). This step measures whether JointBDOE compensates for image position, with the pixels held fixed. It is a diagnostic,
not a proof of the output's coordinate semantics: a 2D shift is not a 3D move (the appearance does not change), and an
insensitive output could still have been trained towards camera-aligned targets; a controlled 3D test would be needed.

Test. For each of step 74's 551 persons whose reference box lies in the middle half of the image (x0 >= 0.25, x1 <= 0.75,
normalised), JointBDOE is run on two crops of the full height and 75% of the width: L = [0, 0.75 W] and R = [0.25 W, W].
The person's pixels and scale are identical in L and R; only the position relative to the crop centre changes, so a
model that converts appearance into a camera-aligned facing must change its output by d_alpha = alpha_L - alpha_R
(> 0), while an appearance-only (viewing-ray-relative) model must not. alpha = atan((u - c) / f) with u the box centre,
c the crop centre and f = W / (2 tan 30 deg) (nominal 60 deg horizontal field of view; report also with 50 and 70 deg).
The facing is mapped to the pipeline's convention exactly as step 68 does (to_phi with the stored convention).
Matching: the detection with the highest IoU (>= 0.5) with the reference box in crop coordinates, confidence >= 0.3.

Pre-specified reading (slope b of d_phi = wrap(phi_L - phi_R) on d_alpha, least squares through the origin, paired
percentile bootstrap over persons, 10000 resamples, seed 0):
  POSITION-INSENSITIVE   if |b| < 0.25 and the CI excludes 0.5 (consistent with an appearance-only, ray-relative output);
  POSITION-COMPENSATING  if b > 0.75 and the CI excludes 0.5 (consistent with a camera-aligned output);
  otherwise PARTIAL. Persons with |d_phi| > 90 (detection flips) are reported and excluded from the slope.
Report-only: the full-image angle vs step 67's cached angle (regression check), mean |d_phi|, per-person table.

Usage:  python3 scripts/101_jointbdoe_shift.py prepare     (CPU; writes runs/orient101/persons.json)
        python scripts/101_jointbdoe_shift.py run          (GPU server; writes runs/orient101/shift.jsonl)
        python3 scripts/101_jointbdoe_shift.py report      (CPU; writes results/validation/jointbdoe_shift.md)
"""

import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "orient101"
PERSONS = OUT / "persons.json"
SHIFT = OUT / "shift.jsonl"
REPORT = ROOT / "results" / "validation" / "jointbdoe_shift.md"
FRAC, LO, HI = 0.75, 0.25, 0.75


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cmd_prepare(args):
    S74 = _load("s74_101", "74_human_facing.py")
    S68 = _load("s68_101", "68_teacher_factors.py")
    vs, P = S74.context()
    rows = []
    for i in sorted(P):
        p = P[i]
        if not p.get("box") or not p.get("size"):
            continue
        rows.append({"id": i, "file": p["file"], "W": p["size"][0], "H": p["size"][1], "box": [float(v) for v in p["box"]],
                     "jb": p.get("jb")})
    conv = list(S68.facing_file()["convention"])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"convention": conv, "persons": rows}, open(PERSONS, "w"))
    n = sum(r["box"][0] >= LO and r["box"][2] <= HI for r in rows)
    print(f"persons {len(rows)}; inside the middle half {n}; convention {conv}; saved {PERSONS} "
          f"(md5 {hashlib.md5(PERSONS.read_bytes()).hexdigest()})")


def cmd_run(args):
    S67 = _load("s67_101", "jointbdoe.py")
    torch, attempt_load, nms, scale_coords = S67.jb_runtime()
    import numpy as np
    from PIL import Image
    d = json.load(open(PERSONS))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = attempt_load(S67.weights_path(), map_location=dev)
    for m in model.modules():
        if isinstance(m, torch.nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None
    stride = int(model.stride.max())

    def detect(im):
        arr, _, _ = S67.letterbox(im, S67.IMGSZ, stride)
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).to(dev).float()[None] / 255.0
        pred = model(x, augment=True, scales=[1])[0]
        det = nms(pred, S67.CONF, S67.NMS_IOU, num_angles=1)[0]
        boxes = scale_coords(x.shape[2:], det[:, :4].clone(), (im.size[1], im.size[0])).cpu().tolist()
        return [(b, float(c), float(a) * 360.0) for b, c, a in zip(boxes, det[:, 4].tolist(), det[:, 6].tolist())]

    def best(dets, rb):
        c = [(S67.iou(rb, b), a, cf) for b, cf, a in dets if cf >= S67.CONF]
        c = max(c, default=(0.0, None, None))
        return (round(c[1], 2), round(c[0], 3)) if c[1] is not None and c[0] >= S67.MATCH_IOU else (None, round(c[0], 3))

    img_dir = Path(args.img_dir) if args.img_dir else ROOT / "data" / "raw" / "coco_val2017"
    smoke = args.smoke
    rows = d["persons"][:12] if smoke else d["persons"]
    out = SHIFT.with_name("shift_smoke.jsonl") if smoke else SHIFT
    out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with open(out, "w") as fo, torch.no_grad():
        for k, r in enumerate(rows):
            im = Image.open(img_dir / r["file"]).convert("RGB")
            W, H = im.size
            x0, y0, x1, y1 = r["box"]
            rb = [x0 * W, y0 * H, x1 * W, y1 * H]
            rec = {"id": r["id"], "W": W, "H": H, "full": best(detect(im), rb)}
            if x0 >= LO and x1 <= HI:
                wL = int(round(FRAC * W))
                oR = W - wL
                rec["L"] = best(detect(im.crop((0, 0, wL, H))), rb)
                rec["R"] = best(detect(im.crop((oR, 0, W, H))), [rb[0] - oR, rb[1], rb[2] - oR, rb[3]])
                rec["crop"] = [wL, oR]
                n_ok += rec["L"][0] is not None and rec["R"][0] is not None
            fo.write(json.dumps(rec) + "\n")
            if k % 50 == 0:
                print(f"[{k}/{len(rows)}] {r['id']}: {rec}", flush=True)
    print(f"run done: {len(rows)} persons, both crops matched {n_ok}; saved {out}")


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def cmd_report(args):
    d = json.load(open(PERSONS))
    s, c = d["convention"]
    P = {r["id"]: r for r in d["persons"]}
    recs = [json.loads(x) for x in open(SHIFT)]
    to_phi = lambda a: (c + s * a) % 360.0  # noqa: E731
    lines = ["# Step 101: does JointBDOE's facing follow the image position? (round 37)", ""]
    full = [(to_phi(r["full"][0]), P[r["id"]]["jb"]) for r in recs if r["full"][0] is not None and P[r["id"]].get("jb") is not None]
    reg = sum(abs(wrap(a - b)) <= 1.0 for a, b in full)
    lines.append(f"Regression check, full image vs step 67's cached facing: {reg} of {len(full)} within 1 deg")
    res = {}
    for fov in (60, 50, 70):
        pairs, flips = [], 0
        for r in recs:
            if "L" not in r or r["L"][0] is None or r["R"][0] is None:
                continue
            W = r["W"]
            wL, oR = r["crop"]
            x0, _, x1, _ = P[r["id"]]["box"]
            u = (x0 + x1) / 2 * W
            f = W / (2 * math.tan(math.radians(fov / 2)))
            da = math.degrees(math.atan((u - wL / 2) / f)) - math.degrees(math.atan((u - oR - wL / 2) / f))
            dp = wrap(to_phi(r["L"][0]) - to_phi(r["R"][0]))
            if abs(dp) > 90:
                flips += 1
                continue
            pairs.append((da, dp))
        b = sum(a * p for a, p in pairs) / max(1e-9, sum(a * a for a, _ in pairs))
        rnd = random.Random(0)
        bs = []
        for _ in range(10000):
            smp = [pairs[rnd.randrange(len(pairs))] for _ in pairs]
            bs.append(sum(a * p for a, p in smp) / max(1e-9, sum(a * a for a, _ in smp)))
        bs.sort()
        lo, hi = bs[250], bs[9749]
        verdict = ("POSITION-INSENSITIVE" if abs(b) < 0.25 and not (lo <= 0.5 <= hi) else
                   "POSITION-COMPENSATING" if b > 0.75 and not (lo <= 0.5 <= hi) else "PARTIAL")
        res[fov] = (b, lo, hi, verdict, len(pairs), flips,
                    sum(abs(p) for _, p in pairs) / max(1, len(pairs)), sum(a for a, _ in pairs) / max(1, len(pairs)))
    b, lo, hi, v, n, fl, mabs, mda = res[60]
    lines += ["", f"Primary (nominal 60 deg field of view): slope {b:.3f} (95% CI {lo:.3f} to {hi:.3f}), n {n} persons, "
              f"{fl} flips excluded -> {v}", f"mean d_alpha {mda:.1f} deg; mean |d_phi| {mabs:.1f} deg", "",
              "| field of view | slope | 95% CI | n | flips | reading |", "|---|---|---|---|---|---|"]
    for fov in (60, 50, 70):
        b, lo, hi, v, n, fl, _, _ = res[fov]
        lines.append(f"| {fov} deg | {b:.3f} | [{lo:.3f}, {hi:.3f}] | {n} | {fl} | {v} |")
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--img-dir", default=None)
    r.add_argument("--smoke", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

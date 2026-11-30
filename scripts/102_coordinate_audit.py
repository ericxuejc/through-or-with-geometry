"""
Step 102 (CPU; report-only, post hoc; protocol written before any of its numbers exists): ARE FACING AND BEARING IN THE
SAME FRAME? A COORDINATE-CONSISTENCY AUDIT.

Why. The bearing theta* is computed in the camera frame: the angle of (x_t - x_r, z_t - z_r) from the optical-axis
direction, with positions back-projected from Depth Pro. The facing teacher (JointBDOE, trained on MEBOW's visually
annotated orientations) estimates facing from appearance, which physically fixes the facing relative to the viewing ray
from the camera to the person. That ray deviates from the optical axis by alpha = atan2(x_r, z_r). If the facing is
ray-relative, the camera-frame facing is phi_cam = phi + alpha (sign fixed by the geometry, in the pipeline's
convention: angles clockwise from above, 0 = away from the camera, 90 = towards the right of the photo), and composing
theta* - phi without the correction is off by alpha.

Test. The 551 intervention questions (one per image and person; person reference with a JointBDOE facing and Depth Pro
positions), on the balanced options, scored against ViewSpatial-Bench's gold answers, which human annotators gave by
judging the scene itself (no facing or bearing estimate is involved, so the gold does not depend on either frame).
  uncorrected tool answer: the option nearest to theta* - phi_JB;   corrected: nearest to theta* - (phi_JB + alpha).
  C1 (primary): accuracy(corrected) - accuracy(uncorrected), paired percentile bootstrap over questions (10000, seed 0).
       RAY-RELATIVE SUPPORTED if delta > 0 and the CI's lower end > 0; CAMERA-ALIGNED SUPPORTED if delta < 0 and the CI's
       upper end < 0; otherwise INCONCLUSIVE.
Report-only: the distribution of |alpha|; C1 within |alpha| terciles (ray-relative predicts a gain growing with |alpha|);
the wrong-sign control (phi_JB - alpha); the same correction applied at inference to the exact-readout models' saved
facing distributions (p_phi shifted by alpha with circular linear interpolation, then Equation 2 and the sector readout;
PTF 0%, PSD-PTF, PSD-Aux's factor heads, PTF and Aux with teacher labels, 2B PTF 0%), on the 551 and on the 669 questions
where available; JointBDOE's agreement with the 300 human facing labels with and without the correction (the human labels
were given by appearance, so they are expected to agree better without it).

Usage:  python3 scripts/102_coordinate_audit.py      -> results/validation/coordinate_audit.md
"""

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

REPORT = ROOT / "results" / "validation" / "coordinate_audit.md"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S98 = _load("s98_102", "98_fresh_facing.py")
S81, S74, S68, S64, S58 = S98.S81, S98.S74, S98.S68, S98.S64, S98.S58
S61 = S81.S61


def dist(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def boot(diffs, n=10000, seed=0):
    rnd = random.Random(seed)
    k = len(diffs)
    m = sorted(sum(diffs[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * sum(diffs) / k, 100 * m[int(0.025 * n)], 100 * m[int(0.975 * n)]


def shift(p, deg):
    """p over K bins (bin j at j * 360 / K) moved by +deg: q(phi) = p(phi - deg), circular linear interpolation."""
    K = len(p)
    s = deg / (360.0 / K)
    q = []
    for j in range(K):
        x = (j - s) % K
        i0 = int(math.floor(x))
        w = x - i0
        q.append((1 - w) * p[i0 % K] + w * p[(i0 + 1) % K])
    t = sum(q)
    return [v / t for v in q]


def compose(pf, pb):
    K = len(pf)
    return [sum(pf[j] * pb[(k + j) % K] for j in range(K)) for k in range(K)]


def main():
    vs, P = S74.context()
    cache = S68.S67.context()[0]
    D8 = S61.D8
    alpha = {}
    for i in P:
        p = cache.get(f"parse|{i}")
        a = cache.get(f"pos|{P[i]['file']}|{S58.strip_article(p['ref'])}")
        alpha[i] = math.degrees(math.atan2(a["x"], a["z"]))
    opts = {i: (eval(vs[i]["options"]) if isinstance(vs[i]["options"], str) else vs[i]["options"]) for i in P}
    gold = {i: opts[i][int(vs[i]["answer"])] for i in P}

    def tool(i, corr):
        rel = (P[i]["tb"] - (P[i]["jb"] + corr)) % 360
        return min(opts[i], key=lambda o: (dist(D8[o], rel), opts[i].index(o))) == gold[i]
    ids = sorted(P)
    unc = {i: float(tool(i, 0.0)) for i in ids}
    cor = {i: float(tool(i, alpha[i])) for i in ids}
    wrong = {i: float(tool(i, -alpha[i])) for i in ids}
    d, lo, hi = boot([cor[i] - unc[i] for i in ids])
    v = ("RAY-RELATIVE SUPPORTED" if d > 0 and lo > 0 else "CAMERA-ALIGNED SUPPORTED" if d < 0 and hi < 0 else "INCONCLUSIVE")
    A = sorted(abs(alpha[i]) for i in ids)
    q = lambda f: A[min(len(A) - 1, int(f * len(A)))]  # noqa: E731
    acc = lambda m: 100 * sum(m.values()) / len(m)  # noqa: E731
    lines = ["# Step 102: coordinate-consistency audit (post hoc; protocol in the script header)", "",
             f"Questions: {len(ids)} (one per image and person); |alpha| median {q(0.5):.1f} deg, 90th percentile "
             f"{q(0.9):.1f}, max {A[-1]:.1f}", "",
             f"Tool accuracy (JointBDOE facing, Depth Pro bearing, balanced options, human gold): uncorrected {acc(unc):.1f}%, "
             f"corrected (phi + alpha) {acc(cor):.1f}%, wrong sign (phi - alpha) {acc(wrong):.1f}%",
             f"C1 (primary) corrected - uncorrected: {d:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f}, n {len(ids)}) -> {v}", "",
             "| |alpha| tercile | n | uncorrected | corrected | difference [95% CI] |", "|---|---|---|---|---|"]
    t1, t2 = q(1 / 3), q(2 / 3)
    for name, sel in (("low", lambda x: x < t1), ("middle", lambda x: t1 <= x < t2), ("high", lambda x: x >= t2)):
        S = [i for i in ids if sel(abs(alpha[i]))]
        dd, l2, h2 = boot([cor[i] - unc[i] for i in S])
        lines.append(f"| {name} ({min(abs(alpha[i]) for i in S):.1f}-{max(abs(alpha[i]) for i in S):.1f} deg) | {len(S)} | "
                     f"{100 * sum(unc[i] for i in S) / len(S):.1f} | {100 * sum(cor[i] for i in S) / len(S):.1f} | "
                     f"{dd:+.1f} [{l2:+.1f}, {h2:+.1f}] |")
    # human facing labels vs JointBDOE, with and without the correction
    lab, HUM = S81.human_labels(None, P)
    ag0 = sum(dist(P[i]["jb"], HUM[i]) <= 45 for i in HUM)
    ag1 = sum(dist(P[i]["jb"] + alpha[i], HUM[i]) <= 45 for i in HUM)
    ex0 = sum(dist(P[i]["jb"], HUM[i]) <= 22.5 for i in HUM)
    ex1 = sum(dist(P[i]["jb"] + alpha[i], HUM[i]) <= 22.5 for i in HUM)
    lines += ["", f"JointBDOE vs the {len(HUM)} human facing labels: within 45 deg {100 * ag0 / len(HUM):.1f}% uncorrected, "
              f"{100 * ag1 / len(HUM):.1f}% corrected; within 22.5 deg {100 * ex0 / len(HUM):.1f}% / {100 * ex1 / len(HUM):.1f}%", ""]
    # the exact-readout models, corrected at inference
    run = S98.S75._run
    lines += ["Models, exact composition of their own factor heads, p_phi shifted by alpha at inference (seeds 0 / 1 averaged "
              "per question; 551 questions):", "",
              "| model | uncorrected (%) | corrected (%) | difference [95% CI] |", "|---|---|---|---|"]
    for n, path in S98.MODELS.items():
        recs = [run(Path(str(path).format(s=s))) for s in S98.SEEDS]
        if not all(recs):
            continue
        u, c = {}, {}
        same = tot = 0
        for i in ids:
            vu, vc = [], []
            for Rr in recs:
                x = Rr["items"].get(f"dx_{i}")
                if not x or "face_p" not in x:
                    continue
                pb = x["bear_p"]
                ans = int(x["answer"])
                assert opts[i][ans] == gold[i], f"GATE FAILED: option order differs for {i}"
                for pf, store in ((x["face_p"], vu), (shift(x["face_p"], alpha[i]), vc)):
                    ro = S64.readout(compose(pf, pb), opts[i])
                    pred = max(range(len(ro)), key=lambda j: ro[j])
                    store.append(float(pred == ans))
                    if store is vu and n.startswith(("PTF", "PSD-PTF", "2B PTF")):
                        tot += 1
                        same += pred == int(x["readout_pred"])
            if vu:
                u[i], c[i] = sum(vu) / len(vu), sum(vc) / len(vc)
        if not u:
            continue
        if tot:
            assert same / tot > 0.97, f"GATE FAILED: recomputed readout reproduces the saved one for {same}/{tot} ({n})"
        dd, l2, h2 = boot([c[i] - u[i] for i in u])
        lines.append(f"| {n} | {acc(u):.1f} | {acc(c):.1f} | {dd:+.1f} [{l2:+.1f}, {h2:+.1f}] (n {len(u)}) |")
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""
Image-clustered bootstrap for the 3DSRBench transfer comparisons (sensitivity analysis).

Usage:  python3 scripts/97_cluster_boot.py   -> results/validation/cluster_boot_3dsr.md
"""

import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S83 = _load("s83_97", "83_3dsr_transfer.py")
S58 = S83.S81.S58
OUT = ROOT / "results" / "validation" / "cluster_boot_3dsr.md"
N_BOOT = 10000


def cluster_boot(diff, cluster, n=N_BOOT, seed=0):
    """percentile interval of the mean difference when whole clusters are resampled (mean over all resampled items)."""
    groups = defaultdict(list)
    for i, d in diff.items():
        groups[cluster[i]].append(d)
    G = [(sum(v), len(v)) for v in groups.values()]
    rnd, k, m = random.Random(seed), len(G), []
    for _ in range(n):
        s = c = 0
        for _ in range(k):
            a, b = G[rnd.randrange(k)]
            s, c = s + a, c + b
        m.append(s / c)
    m.sort()
    return 100 * m[int(0.025 * n)], 100 * m[int(0.975 * n)], k


def main():
    its, drop, _ = S83.items3d()
    by = {it["id"]: it for it in its}
    persons = [it["id"] for it in its if it["kind"] == "person"]
    assert len(persons) == 245, f"GATE FAILED: {len(persons)} person questions"
    img = {i: by[i]["file"] for i in persons}
    n_img = len(set(img.values()))
    assert n_img == 220, f"GATE FAILED: {n_img} images"
    SEEDS = S83.SEEDS

    def load(name):
        p = S83.OUT / name
        if not p.exists():
            return None
        d = json.load(open(p))
        return None if d.get("smoke") else {(r["id"], r["ph"]): r for r in d["items"]}
    tags = [t for t, *_ in S83.model_list(0)]
    R = {(t, s): load(f"{t}_s{s}.json") for t in tags for s in SEEDS}
    B = {t: load(f"{t}.json") for t in ("base4b", "base2b")}

    def per_q(tag, ph, field):   # step 83's per_q, unchanged
        o = {}
        for i in persons:
            v = []
            srcs = [B[tag]] if tag in B else [R.get((tag, s)) for s in SEEDS]
            for Rr in srcs:
                r = Rr.get((i, ph)) if Rr else None
                if r is None:
                    continue
                if field == "rot":
                    if "rot_correct" in r:
                        v.append(sum(r["rot_correct"]) / len(r["rot_correct"]))
                elif field in r:
                    v.append(float(r[field] == r["answer"]))
            if v:
                o[i] = sum(v) / len(v)
        return o
    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731

    def best_ph(tag):
        a, b = per_q(tag, "orig", "rot"), per_q(tag, "ours", "rot")
        return ("orig", a) if pct(a) >= pct(b) else ("ours", b)

    ref = {("4B", "T1"): (25.1, 18.2, 31.8), ("4B", "T2"): (19.8, 13.9, 25.5), ("4B", "T3"): (3.2, -1.6, 7.9)}
    lines = ["# Step 97: image-clustered bootstrap for the 3DSRBench transfer (post hoc sensitivity analysis)", "",
             f"{len(persons)} person-perspective questions from {n_img} images; paired differences as in step 83 "
             f"(per question averaged over seeds 0 / 1). Question-level: step 83's bootstrap over questions "
             f"(pre-specified). Image-level: {N_BOOT} resamples of images with all their questions.", "",
             "| model | test | comparison | delta (pp) | 95% CI, questions (pre-specified) | 95% CI, images |",
             "|---|---|---|---|---|---|"]
    for model, base, ptf0, aux0 in (("4B", "base4b", "4b_ptf_f0", "4b_aux_f0"), ("2B", "base2b", "2b_ptf_f0", "2b_aux_f0")):
        ours = per_q(ptf0, "ours", "readout")
        tests = [("T1", "PTF 0% readout - untrained VLM letters", best_ph(base)[1]),
                 ("T2", "PTF 0% readout - constant facing", per_q(ptf0, "ours", "const")),
                 ("T3", "PTF 0% readout - Aux 0% letters", best_ph(aux0)[1])]
        for t, name, other in tests:
            L = [i for i in ours if i in other]
            assert len(L) == 245, f"GATE FAILED: {model} {t} n {len(L)}"
            diff = {i: ours[i] - other[i] for i in L}
            dv = 100 * sum(diff.values()) / len(L)
            qlo, qhi = S58.boot([diff[i] for i in L])
            clo, chi, k = cluster_boot(diff, img)
            if (model, t) in ref:
                e = ref[(model, t)]
                assert abs(dv - e[0]) < 0.051 and abs(qlo - e[1]) < 0.051 and abs(qhi - e[2]) < 0.051,\
                    f"GATE FAILED: {model} {t} {dv:.2f} [{qlo:.2f}, {qhi:.2f}] vs step 83 {e}"
            lines.append(f"| {model} | {t} | {name} | {dv:+.1f} | [{qlo:+.1f}, {qhi:+.1f}] | [{clo:+.1f}, {chi:+.1f}] |")
    lines += ["", "The 2B rows are report-only in step 83 as well."]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

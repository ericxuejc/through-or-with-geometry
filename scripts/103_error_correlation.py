"""
Step 103 (CPU; report-only, post hoc, descriptive): DO THE FACING AND BEARING HEADS ERR TOGETHER?

Why. Equation 2 composes two marginals under a product model. If the two heads' errors are positively correlated
(e.g. both rotated by the same angle), they cancel in theta - phi: correct answers then hide incorrect factors (the
joint-rotation ambiguity of Section 4.1). This step measures that correlation on the 300 human-labelled persons.

Measures, per model (seeds 0 / 1 pooled as separate observations), argmax angles of the 16-bin heads:
  e_phi   = wrap(predicted facing - human facing label)      (both judged from appearance)
  e_theta = wrap(predicted bearing - Depth Pro bearing)      (the bearing has no independent human reference)
  circular correlation (Jammalamadaka-SenGupta) of e_phi and e_theta, and Pearson's r on the wrapped errors with
  |e| <= 90 deg (front/back flips counted and excluded); 95% percentile bootstrap over persons (10000, seed 0).
  The variance decomposition Var(e_theta - e_phi) = Var(e_theta) + Var(e_phi) - 2 Cov (wrapped errors, |e| <= 90).
No decision rule: a descriptive diagnostic for the report's discussion of the product model.

Usage:  python3 scripts/103_error_correlation.py   -> results/validation/error_correlation.md
"""

import importlib.util
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

REPORT = ROOT / "results" / "validation" / "error_correlation.md"
spec = importlib.util.spec_from_file_location("s98_103", module_path("98_fresh_facing.py"))
S98 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S98)
S81, S74 = S98.S81, S98.S74


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def circ_corr(pairs):
    ma = math.atan2(sum(math.sin(math.radians(a)) for a, _ in pairs), sum(math.cos(math.radians(a)) for a, _ in pairs))
    mb = math.atan2(sum(math.sin(math.radians(b)) for _, b in pairs), sum(math.cos(math.radians(b)) for _, b in pairs))
    sa = [math.sin(math.radians(a) - ma) for a, _ in pairs]
    sb = [math.sin(math.radians(b) - mb) for _, b in pairs]
    den = math.sqrt(sum(x * x for x in sa) * sum(y * y for y in sb))
    return sum(x * y for x, y in zip(sa, sb)) / den if den else float("nan")


def pearson(pairs):
    n = len(pairs)
    ma, mb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    va = sum((a - ma) ** 2 for a, _ in pairs) / n
    vb = sum((b - mb) ** 2 for _, b in pairs) / n
    cv = sum((a - ma) * (b - mb) for a, b in pairs) / n
    return cv / math.sqrt(va * vb) if va and vb else float("nan"), va, vb, cv


def boot_ci(groups, f, n=10000, seed=0):
    rnd = random.Random(seed)
    keys = list(groups)
    vals = []
    for _ in range(n):
        smp = [p for _ in keys for p in groups[keys[rnd.randrange(len(keys))]]]
        vals.append(f(smp))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def main():
    vs, P = S74.context()
    lab, HUM = S81.human_labels(None, P)
    run = S98.S75._run
    lines = ["# Step 103: correlation of facing and bearing errors (post hoc, descriptive)", "",
             f"Persons: {len(HUM)} human-labelled; bearing reference: Depth Pro (camera frame)", "",
             "| model | n obs | circular corr [95% CI] | flips excluded | Pearson r (|e| <= 90) [95% CI] | SD e_phi | SD e_theta | "
             "SD (e_theta - e_phi) |", "|---|---|---|---|---|---|---|---|"]
    for name, path in S98.MODELS.items():
        recs = [run(Path(str(path).format(s=s))) for s in S98.SEEDS]
        if not all(recs):
            continue
        G = {}
        for i in HUM:
            for Rr in recs:
                x = Rr["items"].get(f"dx_{i}")
                if x and x.get("face") is not None and x.get("bear") is not None:
                    G.setdefault(i, []).append((wrap(float(x["face"]) - HUM[i]), wrap(float(x["bear"]) - P[i]["tb"])))
        allp = [p for v in G.values() for p in v]
        if not allp:
            continue
        cc = circ_corr(allp)
        clo, chi = boot_ci(G, circ_corr)
        small = {i: [p for p in v if abs(p[0]) <= 90 and abs(p[1]) <= 90] for i, v in G.items()}
        small = {i: v for i, v in small.items() if v}
        sp = [p for v in small.values() for p in v]
        r, va, vb, cv = pearson(sp)
        rlo, rhi = boot_ci(small, lambda s: pearson(s)[0])
        vrel = sum((b - a - (sum(bb - aa for aa, bb in sp) / len(sp))) ** 2 for a, b in sp) / len(sp)
        lines.append(f"| {name} | {len(allp)} | {cc:+.2f} [{clo:+.2f}, {chi:+.2f}] | {len(allp) - len(sp)} | {r:+.2f} "
                     f"[{rlo:+.2f}, {rhi:+.2f}] | {math.sqrt(va):.1f} | {math.sqrt(vb):.1f} | {math.sqrt(vrel):.1f} |")
    lines += ["", "Reading: positive correlation means the two heads' errors partly cancel in theta - phi (SD of the "
              "difference below sqrt(SD_phi^2 + SD_theta^2)); negative means they compound."]
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

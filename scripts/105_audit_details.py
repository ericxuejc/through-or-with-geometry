"""
Step 105 (CPU; report-only, post hoc, descriptive): DETAILS OF THE COORDINATE AUDIT AND THE ERROR DIAGNOSTICS.

Adds the statistics a review asked for to steps 102 and 103 (no new decision rule; all post hoc):
  1. 551 intervention questions, teacher geometry: wrong -> right and right -> wrong counts for +alpha and -alpha;
     the circular distance of the relative angle to the gold direction's centre (a finer diagnostic than accuracy, not
     a continuous error: the gold is a discrete direction).
  2. The |alpha| dependence: the gain of +alpha in the high minus the low |alpha| tercile (bootstrap within the groups),
     and the slope of the per-question gain on |alpha| (least squares, bootstrap CI).
  3. Inference-time correction of the trained models: the PSD-PTF - PTF 0% gain before and after the correction and
     its difference-in-differences, paired over the 551 questions (seeds averaged).
  4. |alpha| on the training data (round 27's data_jb factor rows): median, P90, P95, max, shares above 15 and 22.5
     deg; how many existing training answers the correction would change or push outside the 15-degree filter (an
     approximation: questions that the filter removed cannot be counted here; step 104 regenerates the data).
  5. Error diagnostics on the 300 human-labelled persons (proxy references: the human label for facing, judged from
     appearance, also converted to the camera frame with +alpha; Depth Pro for bearing): signed circular mean biases,
     circular correlation, the cancellation index C = |e_phi| + |e_theta| - |wrap(e_theta - e_phi)| (descriptive), and
     the share of correctly answered questions whose facing or bearing is more than 45 deg from its reference;
     PTF 0% vs PSD-PTF paired over persons.
Bootstrap: 10000 resamples, seed 0, percentile 95% intervals.

Usage:  python3 scripts/105_audit_details.py   -> results/validation/audit_details.md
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

REPORT = ROOT / "results" / "validation" / "audit_details.md"
spec = importlib.util.spec_from_file_location("s102_105", module_path("102_coordinate_audit.py"))
S102 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S102)
S98, S81, S74, S68, S64, S61, S58 = S102.S98, S102.S81, S102.S74, S102.S68, S102.S64, S102.S61, S102.S58
dist, compose, shift = S102.dist, S102.compose, S102.shift


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def ci(vals_fn, groups, n=10000, seed=0):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(vals_fn([g[rnd.randrange(len(g))] for g in groups for _ in g] if False else
                           [[g[rnd.randrange(len(g))] for _ in g] for g in groups]))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n)]


def boot_mean(x, n=10000, seed=0):
    rnd = random.Random(seed)
    k = len(x)
    m = sorted(sum(x[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(x) / k, m[int(0.025 * n)], m[int(0.975 * n)]


def cmean(xs):
    s = sum(math.sin(math.radians(a)) for a in xs)
    c = sum(math.cos(math.radians(a)) for a in xs)
    return math.degrees(math.atan2(s, c)), math.hypot(s, c) / len(xs)


def main():
    vs, P = S74.context()
    cache = S68.S67.context()[0]
    D8 = S61.D8
    ids = sorted(P)
    alpha, opts, gold = {}, {}, {}
    for i in ids:
        p = cache.get(f"parse|{i}")
        a = cache.get(f"pos|{P[i]['file']}|{S58.strip_article(p['ref'])}")
        alpha[i] = math.degrees(math.atan2(a["x"], a["z"]))
        opts[i] = eval(vs[i]["options"]) if isinstance(vs[i]["options"], str) else vs[i]["options"]
        gold[i] = opts[i][int(vs[i]["answer"])]

    def rel(i, c):
        return (P[i]["tb"] - (P[i]["jb"] + c)) % 360

    def ok(i, c):
        r = rel(i, c)
        return min(opts[i], key=lambda o: (dist(D8[o], r), opts[i].index(o))) == gold[i]
    L = ["# Step 105: details of the coordinate audit and the error diagnostics (post hoc, descriptive)", ""]
    # 1
    u = {i: ok(i, 0) for i in ids}
    for name, sg in (("+alpha", 1), ("-alpha", -1)):
        c = {i: ok(i, sg * alpha[i]) for i in ids}
        wr = sum(not u[i] and c[i] for i in ids)
        rw = sum(u[i] and not c[i] for i in ids)
        dd = [dist(rel(i, sg * alpha[i]), D8[gold[i]]) - dist(rel(i, 0), D8[gold[i]]) for i in ids]
        m, lo, hi = boot_mean(dd)
        L.append(f"1. {name}: wrong -> right {wr}, right -> wrong {rw} (net {wr - rw:+d} of {len(ids)}); change in the distance "
                 f"to the gold direction's centre {m:+.2f} deg (95% CI {lo:+.2f} to {hi:+.2f})")
    # 2
    g = {i: float(ok(i, alpha[i])) - float(u[i]) for i in ids}
    A = sorted(abs(alpha[i]) for i in ids)
    t1, t2 = A[len(A) // 3], A[2 * len(A) // 3]
    low = [g[i] for i in ids if abs(alpha[i]) < t1]
    high = [g[i] for i in ids if abs(alpha[i]) >= t2]
    f = lambda gs: 100 * (sum(gs[1]) / len(gs[1]) - sum(gs[0]) / len(gs[0]))  # noqa: E731
    lo, hi = ci(f, [low, high])
    L.append(f"2. gain of +alpha, high minus low |alpha| tercile: {f([low, high]):+.1f} points (95% CI {lo:+.1f} to {hi:+.1f}; "
             f"n {len(low)} / {len(high)}; boundaries {t1:.1f} / {t2:.1f} deg)")
    pts = [(abs(alpha[i]), g[i]) for i in ids]
    slope = lambda pp: (sum((a - sum(x for x, _ in pp) / len(pp)) * b for a, b in pp)  # noqa: E731
                        / max(1e-9, sum((a - sum(x for x, _ in pp) / len(pp)) ** 2 for a, _ in pp)))
    lo, hi = ci(lambda gs: slope(gs[0]), [pts])
    L.append(f"   slope of the per-question gain on |alpha|: {100 * slope(pts):+.2f} points per degree (95% CI {100 * lo:+.2f} to "
             f"{100 * hi:+.2f})")
    # 3
    run = S98.S75._run

    def acc_runs(name, corr):
        path = S98.MODELS[name]
        recs = [run(Path(str(path).format(s=s))) for s in S98.SEEDS]
        o = {}
        for i in ids:
            v = []
            for Rr in recs:
                x = Rr["items"].get(f"dx_{i}")
                if not x or "face_p" not in x:
                    continue
                pf = shift(x["face_p"], alpha[i]) if corr else x["face_p"]
                ro = S64.readout(compose(pf, x["bear_p"]), opts[i])
                v.append(float(max(range(len(ro)), key=lambda j: ro[j]) == int(x["answer"])))
            if v:
                o[i] = sum(v) / len(v)
        return o
    a0, a1 = acc_runs("PTF 0%", False), acc_runs("PTF 0%", True)
    b0, b1 = acc_runs("PSD-PTF", False), acc_runs("PSD-PTF", True)
    for name, x, y in (("uncorrected", b0, a0), ("corrected", b1, a1)):
        m, lo, hi = boot_mean([x[i] - y[i] for i in ids])
        L.append(f"3. PSD-PTF - PTF 0% ({name}, 551, exact readout): {100 * m:+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f})")
    m, lo, hi = boot_mean([(b1[i] - a1[i]) - (b0[i] - a0[i]) for i in ids])
    L.append(f"   difference-in-differences (corrected gain - uncorrected gain): {100 * m:+.2f} points (95% CI {100 * lo:+.2f} to "
             f"{100 * hi:+.2f})")
    # 4
    fac = [json.loads(x) for x in open(ROOT / "runs" / "orient68" / "factors_jb_A.jsonl")]
    T = sorted(abs(math.degrees(math.atan2(f["ref"]["x"], f["ref"]["z"]))) for f in fac)
    q = lambda p: T[min(len(T) - 1, int(p * len(T)))]  # noqa: E731
    chg = out = 0
    for f in fac:
        a = math.degrees(math.atan2(f["ref"]["x"], f["ref"]["z"]))
        r0, r1 = f["theta_rel"] % 360, (f["theta_rel"] - a) % 360
        c0, c1 = round(r0 / 45) * 45 % 360, round(r1 / 45) * 45 % 360
        chg += c0 != c1
        out += dist(r1, c1) > 15
    L += ["", f"4. training data (round 27, {len(T)} factor rows): |alpha| median {q(0.5):.1f}, P90 {q(0.9):.1f}, P95 {q(0.95):.1f}, "
          f"max {T[-1]:.1f} deg; > 15 deg {100 * sum(t > 15 for t in T) / len(T):.1f}%, > 22.5 deg "
          f"{100 * sum(t > 22.5 for t in T) / len(T):.1f}%",
          f"   with phi + alpha, the answer direction would change on {chg} rows ({100 * chg / len(fac):.1f}%) and {out} rows "
          f"({100 * out / len(fac):.1f}%) would fall outside the 15-degree filter (existing rows only)",
          f"   test persons (551): |alpha| median {A[len(A) // 2]:.1f}, P90 {A[int(0.9 * len(A))]:.1f}, P95 {A[int(0.95 * len(A))]:.1f}, "
          f"max {A[-1]:.1f}; > 15 deg {100 * sum(t > 15 for t in A) / len(A):.1f}%, > 22.5 deg {100 * sum(t > 22.5 for t in A) / len(A):.1f}%", ""]
    # 5
    lab, HUM = S81.human_labels(None, P)
    L += ["5. error diagnostics on the 300 human-labelled persons (proxy references; seeds pooled as observations)", "",
          "| model | facing ref | mean e_phi (R) | mean e_theta (R) | circ. corr | mean C (deg) | mean C, errors re-paired at random (deg) | correct answers with a factor > 45 deg off |",
          "|---|---|---|---|---|---|---|---|"]
    perC = {}
    for name in ("PTF 0%", "PSD-PTF", "PTF (teacher labels)", "2B PTF 0%"):
        path = S98.MODELS[name]
        recs = [run(Path(str(path).format(s=s))) for s in S98.SEEDS]
        for fr, conv in (("appearance", 0), ("camera (+alpha)", 1)):
            E, Cs, bad, cor, pc = [], [], 0, 0, {}
            for i in HUM:
                ref_phi = (HUM[i] + conv * alpha[i]) % 360
                for Rr in recs:
                    x = Rr["items"].get(f"dx_{i}")
                    if not x or x.get("face") is None:
                        continue
                    ef, eb = wrap(float(x["face"]) - ref_phi), wrap(float(x["bear"]) - P[i]["tb"])
                    E.append((ef, eb))
                    cval = abs(ef) + abs(eb) - abs(wrap(eb - ef))
                    Cs.append(cval)
                    pc.setdefault(i, []).append(cval)
                    if int(x["readout_pred"]) == int(x["answer"]):
                        cor += 1
                        bad += abs(ef) > 45 or abs(eb) > 45
            mf, rf = cmean([e for e, _ in E])
            mb, rb = cmean([e for _, e in E])
            cc = S102_corr(E)
            rnd = random.Random(0)
            nul = []
            for _ in range(200):
                eb_ = [e for _, e in E]
                rnd.shuffle(eb_)
                nul.append(sum(abs(a) + abs(b) - abs(wrap(b - a)) for (a, _), b in zip(E, eb_)) / len(E))
            nul.sort()
            L.append(f"| {name} | {fr} | {mf:+.1f} ({rf:.2f}) | {mb:+.1f} ({rb:.2f}) | {cc:+.2f} | {sum(Cs) / len(Cs):.1f} | "
                     f"{sum(nul) / len(nul):.1f} [{nul[5]:.1f}, {nul[194]:.1f}] | {bad} of {cor} ({100 * bad / max(1, cor):.1f}%) |")
            perC[(name, fr)] = {i: sum(v) / len(v) for i, v in pc.items()}
    for fr in ("appearance", "camera (+alpha)"):
        a, b = perC[("PSD-PTF", fr)], perC[("PTF 0%", fr)]
        m, lo, hi = boot_mean([a[i] - b[i] for i in a if i in b])
        L.append(f"   mean C, PSD-PTF - PTF 0% ({fr} facing reference): {m:+.1f} deg (95% CI {lo:+.1f} to {hi:+.1f})")
    L += ["", "R: mean resultant length of the signed errors (1 = all errors equal). C is 0 when the two errors do not "
          "cancel in theta - phi and grows with the part that cancels; independent errors also cancel partly, so C is read against "
          "its value with the bearing errors re-paired at random across observations (200 permutations, mean [2.5%, 97.5%]); "
          "descriptive, not a causal contribution."]
    REPORT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def S102_corr(E):
    spec2 = importlib.util.spec_from_file_location("s103_105", module_path("103_error_correlation.py"))
    m = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(m)
    return m.circ_corr(E)


if __name__ == "__main__":
    main()

"""
Step 107 (CPU; post hoc, descriptive; a review asked for it): SENSITIVITY OF STEP 105'S ERROR-CANCELLATION BASELINE.

Step 105 pools the two seeds' errors of the 300 human-labelled persons as 600 observations and re-pairs the bearing
errors at random across all observations (200 permutations). Two concerns: the two observations of one person are not
independent, and a permutation across observations mixes the seeds. This step recomputes the baseline two ways, with
10000 permutations each (seed 0), on the same errors, references and models as step 105:
  within-seed:   bearing errors are permuted among persons within each seed; the mean C pools both seeds.
  person-level:  each person's C is averaged over the seeds; the bearing errors of a person (both seeds together) are
                 assigned to another person at random, so each person stays one unit.
Reported: observed mean C, the null mean and its 2.5-97.5% range, and the one-sided permutation p-value of excess
cancellation, (1 + #{null >= observed}) / (1 + 10000). The circular-correlation intervals of step 103 already resample
persons (both seeds of a person together) and need no change.

Usage:  python3 scripts/107_permutation_sensitivity.py   -> results/validation/permutation_sensitivity.md
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

REPORT = ROOT / "results" / "validation" / "permutation_sensitivity.md"
N_PERM = 10000


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S105 = _load("s105_107", "105_audit_details.py")
S98, S81, S74, S68, S58 = S105.S98, S105.S81, S105.S74, S105.S68, S105.S58


def wrapv(a):
    return (a + 180.0) % 360.0 - 180.0


def cval(ef, eb):
    return np.abs(ef) + np.abs(eb) - np.abs(wrapv(eb - ef))


def main():
    vs, P = S74.context()
    cache = S68.S67.context()[0]
    alpha = {}
    for i in P:
        p = cache.get(f"parse|{i}")
        a = cache.get(f"pos|{P[i]['file']}|{S58.strip_article(p['ref'])}")
        alpha[i] = math.degrees(math.atan2(a["x"], a["z"]))
    lab, HUM = S81.human_labels(None, P)
    run = S98.S75._run
    rng = np.random.default_rng(0)
    L = ["# Step 107: sensitivity of the error-cancellation baseline (post hoc, descriptive)", "",
         f"Permutations: {N_PERM} per baseline (numpy default_rng(0)); persons: human-labelled with a prediction in both seeds", "",
         "| model | facing ref | persons | observed mean C | step 105 (pooled, 200) | within-seed null mean [2.5%, 97.5%] | p | "
         "person-level observed | person-level null mean [2.5%, 97.5%] | p |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("PTF 0%", "PSD-PTF", "PTF (teacher labels)", "2B PTF 0%"):
        recs = [run(Path(str(S98.MODELS[name]).format(s=s))) for s in S98.SEEDS]
        for fr, conv in (("appearance", 0), ("camera (+alpha)", 1)):
            ids, EF, EB = [], [], []
            for i in HUM:
                xs = [Rr["items"].get(f"dx_{i}") for Rr in recs]
                if not all(x and x.get("face") is not None and x.get("bear") is not None for x in xs):
                    continue
                ref = (HUM[i] + conv * alpha[i]) % 360
                ids.append(i)
                EF.append([wrapv(float(x["face"]) - ref) for x in xs])
                EB.append([wrapv(float(x["bear"]) - P[i]["tb"]) for x in xs])
            EF, EB = np.array(EF), np.array(EB)            # persons x seeds
            n, k = EF.shape
            obs = cval(EF, EB).mean()
            # step 105's pooled baseline (200 random re-pairings across all observations), for reference
            ef, eb = EF.ravel(), EB.ravel()
            pooled = np.array([cval(ef, rng.permutation(eb)).mean() for _ in range(200)])
            # within-seed
            nul_w = np.empty(N_PERM)
            for t in range(N_PERM):
                cols = [cval(EF[:, s], EB[rng.permutation(n), s]) for s in range(k)]
                nul_w[t] = np.mean(np.concatenate(cols))
            p_w = (1 + np.sum(nul_w >= obs)) / (1 + N_PERM)
            # person-level
            obs_p = cval(EF, EB).mean(axis=1).mean()
            nul_p = np.empty(N_PERM)
            for t in range(N_PERM):
                nul_p[t] = cval(EF, EB[rng.permutation(n)]).mean(axis=1).mean()
            p_p = (1 + np.sum(nul_p >= obs_p)) / (1 + N_PERM)
            q = lambda v: f"{v.mean():.1f} [{np.quantile(v, 0.025):.1f}, {np.quantile(v, 0.975):.1f}]"
            L.append(f"| {name} | {fr} | {n} | {obs:.1f} | {q(pooled)} | {q(nul_w)} | {p_w:.3f} | {obs_p:.1f} | {q(nul_p)} | {p_p:.3f} |")
    L += ["", "C = |e_phi| + |e_theta| - |wrap(e_theta - e_phi)| (degrees); p: one-sided permutation p-value for excess "
          "cancellation (observed >= null). Descriptive; 16 tests (four models x two facing references x two baselines), no multiplicity correction."]
    REPORT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

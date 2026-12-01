"""
Audits: seed collapse of the facing head, the derived target's distance to the teacher, and isolation of the
human label files from training code.

Usage:  python3 scripts/84_audits.py [collapse] [implied] [labels]     (pure Python; all three by default)
        -> results/validation/audits.md
"""

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S81 = _load("s81_84", "81_derived_facing.py")
S75, S74, S72 = S81.S75, S81.S74, S81.S72
S68, S64, S61, S58 = S81.S68, S81.S64, S81.S61, S81.S58
K, BIN = S64.K, S64.BIN
S80_OUT = ROOT / "runs" / "orient80"
DIRS = list(range(0, 360, 45))


def near45(a):
    return int(round(a / 45) * 45 % 360)


def hist_line(c, n):
    return ", ".join(f"{d}: {c.get(d, 0)}" for d in DIRS) + f" (n {n})"


def collapse(lines, P, HUM, persons):
    tb = {i: P[i]["tb"] for i in P}
    runs = []
    for arm, base in (("ptf", S75.OUT), ("pfx", S75.OUT), ("ent", S80_OUT)):
        for f in (0, 100):
            for s in (0, 1, 2):
                R = S75._run(base / f"f{f}" / f"train_{arm}" / f"s{s}_{arm}.json")
                if R:
                    runs.append((arm, f, s, R))
    lines += ["## Collapse audit (0% vs 100% facing labels; per seed)", "",
              "Agreement = facing argmax within 45 deg of step 74's human label (300 persons). 'camera' = argmax within 11.25 deg "
              "of 180 (facing the camera). 'modal' = the most frequent predicted direction (nearest 45) and its share. Bearing = "
              "the bearing head's argmax within 45 deg of Depth Pro's target bearing (551 persons).", "",
              "| arm | labels | seed | vs human | camera (300) | modal (300) | bearing vs Depth Pro | " +
              " | ".join(f"recall {d}" for d in DIRS) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(DIRS)]
    nd = Counter(HUM.values())
    for arm, f, s, R in runs:
        it = R["items"]
        fac = {i: S64.angle_of(it[f"dx_{i}"]["face_p"]) for i in HUM if "face_p" in it.get(f"dx_{i}", {})}
        agree = {i: S64.adist(a, HUM[i]) <= 45 for i, a in fac.items()}
        cam = sum(S64.adist(a, 180) < BIN / 2 for a in fac.values())
        c = Counter(near45(a) for a in fac.values())
        md, mc = c.most_common(1)[0]
        bear = [S64.adist(S64.angle_of(it[f"dx_{i}"]["bear_p"]), tb[i]) <= 45 for i in persons
                if "bear_p" in it.get(f"dx_{i}", {})]
        rec = []
        for d in DIRS:
            L = [agree[i] for i in agree if HUM[i] == d]
            rec.append(f"{100 * sum(L) / len(L):.0f}" if L else "-")
        lines.append(f"| {arm} | {f}% | {s} | {100 * sum(agree.values()) / max(1, len(agree)):.1f} | {100 * cam / max(1, len(fac)):.0f}% | "
                     f"{md} ({100 * mc / max(1, len(fac)):.0f}%) | {100 * sum(bear) / max(1, len(bear)):.1f} | " + " | ".join(rec) + " |")
    lines.append("| prior: always 180 | - | - | " + f"{100 * sum(S64.adist(180, a) <= 45 for a in HUM.values()) / len(HUM):.1f}" +
                 " | 100% | 180 (100%) | - | " + " | ".join(f"{100 * float(S64.adist(180, d) <= 45):.0f}" for d in DIRS) + " |")
    lines += ["", "Human-label directions: " + hist_line(nd, len(HUM)), "", "Facing-argmax histograms (nearest 45) over the "
              "300 persons:", ""]
    for arm, f, s, R in runs:
        it = R["items"]
        c = Counter(near45(S64.angle_of(it[f"dx_{i}"]["face_p"])) for i in HUM if "face_p" in it.get(f"dx_{i}", {}))
        lines.append(f"- {arm} {f}% seed {s}: " + hist_line(c, sum(c.values())))
    lines.append("")


def implied(lines):
    base, psd = S68.frame_rows(False), S81.psd_rows(False)
    st = S81.implied_stats(base, psd)
    err = sorted(S64.adist(a["phi"], b["phi"]) for a, b in zip(psd, base) if b["phi"] is not None)
    bands = Counter("0-5" if e <= 5 else "5-10" if e <= 10 else "10-15" if e <= 15 + 1e-6 else ">15" for e in err)
    lines += ["## Implied facing on the training rows", "",
              f"phi_hat = theta_cam - D8(answer) vs JointBDOE's facing on {st['n']} factor-labelled direction rows: max "
              f"{st['max']:.2f} deg, median {st['median']:.2f}, within 15 deg {st['within15']:.1f}%, same 16-bin bin "
              f"{st['same_bin']:.1f}%; error bands " + ", ".join(f"{k} deg {100 * bands[k] / len(err):.1f}%" for k in ("0-5", "5-10", "10-15", ">15")),
              "Why: step 60 kept a direction question only if its precise answer-frame angle lay within 15 deg of an option "
              "direction; with the bearing label, the answer then fixes the facing to +/- 15 deg.",
              "Implied labels by direction (nearest 45): " + hist_line(Counter(near45(r["phi"]) for r in psd if r["phi"] is not None),
                                                                        st["n"]),
              "JointBDOE labels by direction (nearest 45): " + hist_line(Counter(near45(r["phi"]) for r in base if r["phi"] is not None),
                                                                          st["n"]), ""]


def labels(lines, vs, P, HUM, first, rep, d1):
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    chosen = sorted(sorted(P), key=lambda i: S74.h(f"r32hf|{i}"))[:S74.N_PERSONS]
    rest = [i for i in P if i not in set(chosen)]
    same = set(chosen) == set(HUM) | {i for i, L in first.items() if S74.KEY_ANGLE[L["key"]] is None}
    lines += ["## Human labels: sampling, blinding, isolation", ""]
    lines.append(f"- Persons: the {len(P)} test persons with a JointBDOE facing and both Depth Pro positions, out of the "
                 f"{len(D)} debiased direction questions (one reference each); the references of the other {len(D) - len(P)} "
                 "questions are in no facing measure (their QA still counts): a selection towards persons that JointBDOE "
                 "detects.")
    lines.append(f"- Selection: the first {S74.N_PERSONS} in md5 order of 'r32hf|<id>' (fixed before any label; any prefix is a "
                 f"random subset); the labelled persons are exactly this set: {'yes' if same else 'NO'}.")

    def summ(ids, name):
        jb = Counter(near45(P[i]["jb"]) for i in ids)
        cam = 100 * sum(S64.adist(P[i]["jb"], 180) <= 45 for i in ids) / max(1, len(ids))
        area = sorted((P[i]["box"][2] - P[i]["box"][0]) * (P[i]["box"][3] - P[i]["box"][1]) for i in ids if P[i]["box"])
        return (f"{name} (n {len(ids)}): JointBDOE within 45 of 'facing the camera' {cam:.1f}%; median reference-box area "
                f"{100 * area[len(area) // 2]:.1f}% of the image; JointBDOE directions " + hist_line(jb, len(ids)))
    lines.append("- Labelled vs unlabelled persons (a random split, so differences are sampling noise): ")
    lines.append(f"  - {summ(chosen, 'labelled')}")
    lines.append(f"  - {summ(rest, 'not labelled')}")
    html = (module_path("74_annotate.html")).read_text()
    banned = [w for w in ("question", "option", "answer", "jointbdoe", "predict", "teacher") if w in html.lower()]
    items = json.load(open(S74.OUT / "items.json"))
    fields = sorted({k for it in items["items"] for k in it})
    lines.append(f"- Page: the per-item data has only the fields {fields} (slot, id, image file and size, the grounded box, "
                 "the reference phrase); the page's text names a model only as the source of the yellow box ('a hint from "
                 "a grounding model': the untrained Qwen3-VL-4B's grounding, step 58). Words question / option / answer / "
                 "JointBDOE / predict / teacher in the page: " + (", ".join(banned) if banned else "none") + ".")
    users = sorted(p.name for p in list((ROOT / "scripts").glob("*.py")) + list((ROOT / "gcb").glob("*.py"))
                   if "facing_labels_annotator" in p.read_text() or "load_labels(" in p.read_text())
    train_like = [n for n in users if n.startswith(("63_", "64_", "72_"))]
    lines.append(f"- Isolation: scripts that read a label file: {', '.join(users)} - all in report / evaluation code; training "
                 f"code (63 / 64 / 72) reads none: {'yes' if not train_like else 'NO: ' + ', '.join(train_like)}. The labels were "
                 "the primary evaluation set of rounds 32a, 32, 32c, 33 and 34 (pre-specified each time); later designs were "
                 "chosen after earlier results on the same labels were seen (adaptive reuse of one test set).")
    pairs = [(first[i]["key"], rep[i]["key"]) for i in rep if i in first]
    both = [(a, b) for a, b in pairs if S74.KEY_ANGLE[a] is not None and S74.KEY_ANGLE[b] is not None]
    w45 = 100 * sum(S64.adist(S74.KEY_ANGLE[a], S74.KEY_ANGLE[b]) <= 45 for a, b in both) / max(1, len(both))
    lines.append(f"- Annotator: one (the author; knows the study's hypotheses, sees no prediction or teacher output); {len(HUM)} "
                 f"certain first-pass labels, can't tell {sum(S74.KEY_ANGLE[L['key']] is None for L in first.values())}; blind "
                 f"repeats {len(pairs)}: within 45 {w45:.1f}%, same direction {100 * sum(a == b for a, b in both) / max(1, len(both)):.1f}%, "
                 f"kappa {S74.kappa(both):.2f}. Two further annotators later labelled these persons independently (step 99, multi_annotator.md).")
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["collapse", "implied", "labels"])
    args = ap.parse_args()
    S72.mac_copies()
    PR = S75.load_probes()
    vs, P = S74.context()
    persons = [i for i in PR["persons"] if i in P]
    d1, first, rep = S74.load_labels(S81.LABELS)
    HUM = {i: S74.KEY_ANGLE[L["key"]] for i, L in first.items() if i in P and S74.KEY_ANGLE[L["key"]] is not None}
    lines = ["# Step 84: audits before the freeze (post-hoc diagnostics; nothing here is a pre-specified test)", ""]
    if "collapse" in args.parts:
        collapse(lines, P, HUM, persons)
    if "implied" in args.parts:
        implied(lines)
    if "labels" in args.parts:
        labels(lines, vs, P, HUM, first, rep, d1)
    out = ROOT / "results" / "validation" / "audits.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


if __name__ == "__main__":
    main()

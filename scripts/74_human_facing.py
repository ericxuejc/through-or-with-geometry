"""
Human facing labels for the test persons: the blind annotation page and the agreement analysis.

Usage:  python scripts/74_human_facing.py sample        (CPU; writes runs/human_facing/{items.json, files.txt, annotate.html})
        python scripts/74_human_facing.py report LABELS.json [SECOND_ANNOTATOR.json]
"""

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "runs" / "human_facing"
TEMPLATE = module_path("74_annotate.html")
N_PERSONS, BLOCK, N_REP, REP_POOL, REP_MIN_POS = 300, 50, 10, 30, 10
N_EXPECTED = 551            # rounds 30 / 31 persons
KEY_ANGLE = {"W": 0, "E": 45, "D": 90, "C": 135, "X": 180, "Z": 225, "A": 270, "Q": 315, "S": None}
THR_HF1, THR_HF2, MIN_LABELS = 10.0, 5.0, 150


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S72 = _load("s72_74", "72_no_facing_labels.py")
S69 = _load("s69_74", "crossfit_runs.py")
S68, S64, S61, S58 = S72.S68, S72.S64, S72.S61, S72.S58
K, BIN = S64.K, S64.BIN


def h(s):
    return hashlib.md5(s.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------- persons
def context():
    """the 551 test persons with what the page and the report need (same selection as step 72's report)."""
    S72.mac_copies()
    vs = {r["id"]: r for r in S61.rows61()}
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    jb = S68.facing_file()["facing"]
    cache = S68.S67.context()[0]
    size = {}
    for line in open(ROOT / "runs" / "orient67" / "jb_vs.jsonl"):
        x = json.loads(line)
        size[Path(x["image"]).name] = (x["W"], x["H"])
    P = {}
    for i in D:
        p = cache.get(f"parse|{i}")
        if i not in jb or not p:
            continue
        f = vs[i]["file"]
        ref, tgt = S58.strip_article(p["ref"]), S58.strip_article(p["tgt"])
        a, b = cache.get(f"pos|{f}|{ref}"), cache.get(f"pos|{f}|{tgt}")
        if not (a and b):
            continue
        P[i] = {"file": f, "ref": ref, "tgt": tgt, "box": cache.get(f"box|{f}|{ref}"), "size": size.get(f),
                "jb": jb[i], "tb": math.degrees(math.atan2(b["x"] - a["x"], b["z"] - a["z"])) % 360}
    return vs, P


def phrase(ref):
    return ref if re.match(r"^(?:the|this|that|a|an)\s", ref) else "the " + ref


def build_slots(ids):
    """300 persons in md5 order -> 360 slots: 6 blocks of 50 new persons, each later block with 10 blind repeats of the
    previous one, then a final block of 10 repeats."""
    first = sorted(ids, key=lambda i: h(f"r32hf|{i}"))[:N_PERSONS]
    blocks = [first[BLOCK * b:BLOCK * (b + 1)] for b in range(N_PERSONS // BLOCK)]
    slots, prev = [], []
    for b in range(len(blocks) + 1):
        rng = random.Random(f"r32hf-order|{b}")
        new = blocks[b][:] if b < len(blocks) else []
        rng.shuffle(new)
        seq = [(i, False) for i in new]
        for i in prev:
            seq.insert(rng.randint(min(REP_MIN_POS, len(seq)), len(seq)), (i, True))
        slots += seq
        prev = sorted(new[:REP_POOL], key=lambda i: h(f"r32hf-rep|{i}"))[:N_REP]
    return first, slots


def cmd_sample(args):
    vs, P = context()
    assert len(P) == N_EXPECTED, f"expected step 72's {N_EXPECTED} persons, got {len(P)}"
    first, slots = build_slots(sorted(P))
    assert len(slots) == N_PERSONS + 6 * N_REP and len({i for i, _ in slots}) == N_PERSONS
    seen = {}
    for s, (i, rep) in enumerate(slots):
        if rep:
            assert i in seen and s - seen[i] >= REP_MIN_POS + 1, "repeat too close to its first occurrence"
        else:
            seen[i] = s
    gaps = sorted(s - seen[i] for s, (i, rep) in enumerate(slots) if rep)
    items = []
    for s, (i, rep) in enumerate(slots):
        p = P[i]
        assert p["box"] and p["size"], f"no box / image size for {i}"
        items.append({"s": s, "id": i, "f": p["file"], "w": p["size"][0], "h": p["size"][1],
                      "box": [round(v, 4) for v in p["box"]], "d": phrase(p["ref"])})
    sid = h(json.dumps(items, sort_keys=True))[:12]
    # the grounded box must sit on a JointBDOE person (validates the box convention: fractions of width / height)
    det = {}
    for line in open(ROOT / "runs" / "orient67" / "jb_vs.jsonl"):
        x = json.loads(line)
        det[Path(x["image"]).name] = x
    ious = []
    for i in first:
        x, p = det.get(P[i]["file"]), P[i]
        if not x:
            continue
        W, H = x["W"], x["H"]
        b = [p["box"][0] * W, p["box"][1] * H, p["box"][2] * W, p["box"][3] * H]
        best = 0.0
        for d in x["dets"]:
            a = d["box"]
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
            best = max(best, ix * iy / u if u > 0 else 0.0)
        ious.append(best)
    ious.sort()
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"sample": sid, "items": items}, open(OUT / "items.json", "w"))
    (OUT / "files.txt").write_text("\n".join(sorted({it["f"] for it in items})) + "\n")
    html = TEMPLATE.read_text()
    for k, v in (("__ITEMS_JSON__", json.dumps(items)), ("__SAMPLE_ID__", sid),
                 ("__IMG_PREFIX__", "../../data/raw/coco_val2017/")):
        assert k in html, f"template lacks {k}"
        html = html.replace(k, v)
    (OUT / "annotate.html").write_text(html)
    print(f"sample {sid}: {len(slots)} slots = {N_PERSONS} persons + {len(slots) - N_PERSONS} blind repeats "
          f"(gap to the first occurrence: min {gaps[0]}, median {gaps[len(gaps) // 2]} slots); "
          f"{len({it['f'] for it in items})} images")
    print(f"grounded box vs the best JointBDOE person box: IoU median {ious[len(ious) // 2]:.2f}, "
          f"share >= 0.5: {100 * sum(v >= 0.5 for v in ious) / len(ious):.1f}%")
    print(f"label distribution of JointBDOE on the sample (nearest 45): "
          f"{dict(sorted(Counter(round(P[i]['jb'] / 45) * 45 % 360 for i in first).items()))}")
    print(f"saved {OUT / 'annotate.html'}, {OUT / 'items.json'}, {OUT / 'files.txt'}")


# -------------------------------------------------------------------------------------------------------- report
def load_labels(path):
    d = json.load(open(path))
    first, rep = {}, {}
    for L in sorted(d["labels"], key=lambda x: x["slot"]):
        assert L["key"] in KEY_ANGLE, f"unknown key {L['key']}"
        (first if L["id"] not in first else rep)[L["id"]] = L
    return d, first, rep


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def cmd_report(args):
    vs, P = context()
    d1, first, rep = load_labels(args.labels)
    items = json.load(open(OUT / "items.json"))
    assert d1.get("sample") == items["sample"], "the labels are for another sample"
    HUM = {i: KEY_ANGLE[L["key"]] for i, L in first.items() if i in P}
    cert = sorted(i for i, a in HUM.items() if a is not None)
    wrong = {i for i, L in first.items() if L.get("wrong_box")}
    prelim = len(cert) < MIN_LABELS
    within = lambda a, b, t=45: float(S64.adist(a, b) <= t + 1e-9)  # noqa: E731
    pct = lambda d: 100 * sum(d.values()) / max(1, len(d))  # noqa: E731

    def paired(a, b, L):
        L = [i for i in L if i in a and i in b]
        dd = [a[i] - b[i] for i in L]
        lo, hi = S58.boot(dd)
        return 100 * sum(dd) / len(dd), lo, hi, len(L)

    def verdict(dv, lo, thr):
        if prelim:
            return "PRELIMINARY"
        return "SUPPORTED" if (dv >= thr and lo > 0) else ("NOT SUPPORTED" if dv <= 0 else "AMBIGUOUS (not rescued)")

    # references that give one angle per person
    tr = S72.train_factor_rows()
    cats = sorted({c for *_, c in tr if c}, key=len, reverse=True)
    tcat = {i: next((c for c in cats if re.search(r"\b" + re.escape(c) + r"s?\b", P[i]["tgt"].lower())), None) for i in P}
    ANG = {"JointBDOE": {i: P[i]["jb"] for i in P}}
    for name, pol in S72.fit_baselines(tr).items():
        ANG[f"body-blind: {name}"] = {i: pol(P[i]["tb"], tcat[i]) for i in P}
    kp = {}
    for key, (phi, _tc) in S64.compiler_factors().items():
        if key.startswith("dx_") and key[3:] in P:
            kp[key[3:]] = phi
    if kp:
        ANG["keypoint facing (step 54 rule; the compiler)"] = kp
    vsl = defaultdict(list)
    for x in json.load(open(ROOT / "data" / "raw" / "viewspatial" / "eval" / "ViewSpatial-Bench.json")):
        if x["question_type"] == "Camera perspective - Object View Orientation":
            vsl[Path(x["image_path"][0]).name].append(x)
    vlab = {}
    for i in P:
        L = vsl.get(P[i]["file"], [])
        if len(L) == 1:
            g = L[0]["answer"].split(". ", 1)[-1].strip()
            if g in S64.D8:            # step 67: the label's 'front' = facing away from the camera
                vlab[i] = float(S64.D8[g])
    ANG["ViewSpatial camera-orientation label (Orient Anything; one-label images)"] = vlab

    def agree_ang(A, L, t=45):
        return {i: within(A[i], HUM[i], t) for i in L if i in A}

    # factor models: per person, the share of seeds whose facing head is within t of the human label
    T = {}
    O68, O70, O71, O72 = ROOT / "runs/orient68", ROOT / "runs/orient70", ROOT / "runs/orient71", ROOT / "runs/orient72"

    def runs(fmt):
        out = [S72._load_run(Path(str(fmt).format(s=s))) for s in (0, 1)]
        return [r for r in out if r]
    T["ptf 100% (step 68)"] = runs(O68 / "train_ptf" / "s{s}_ptf.json")
    T["aux 100% (step 70)"] = runs(O70 / "train_aux" / "s{s}_aux.json")
    for f in (30, 10, 0):
        for arm in ("ptf", "aux") + (("mlp",) if f in (10, 0) else ()):
            T[f"{arm} {f}% (step 72)"] = runs(O72 / f"f{f}" / f"train_{arm}" / f"s{{s}}_{arm}.json")
    for c in ("rand30", "rand60", "snap"):
        for arm in ("ptf", "aux"):
            T[f"{arm} noisy facing labels '{c}' (step 71)"] = runs(O71 / c / f"train_{arm}" / f"s{{s}}_{arm}.json")
    half = {r["id"]: r["split"] for r in S61.rows61()}
    R28 = {(hh, s): S72._load_run(S69.OUT / f"ptfh_{hh}" / "train_ptf" / f"s{s}_ptf.json")
           for hh, ss in S69.SEEDS_OF.items() for s in ss}

    def model_agree(name, L, t=45, ref=None):
        ref = ref or HUM
        o = {}
        for i in L:
            if name == "ptfh (step 69, cross-fitted)":
                Rs = [r for (hh, s), r in R28.items() if r and hh == S69.other(half[i])]
            else:
                Rs = T[name]
            v = [within(S64.angle_of(R["items"][f"dx_{i}"]["face_p"]), ref[i], t) for R in Rs
                 if "face_p" in R["items"].get(f"dx_{i}", {})]
            if v:
                o[i] = sum(v) / len(v)
        return o
    names = [n for n in T if T[n]] + (["ptfh (step 69, cross-fitted)"] if all(R28.values()) else [])
    missing = [n for n in T if not T[n]]

    lines = ["# Step 74: independent human facing labels", ""]
    if prelim:
        lines += [f"PRELIMINARY: {len(cert)} certain first-pass labels (< {MIN_LABELS})", ""]
    lines += [f"Annotator (primary): {d1.get('annotator') or '-'}; sample {items['sample']}; first-pass labels "
              f"{len(HUM)} of {len({it['id'] for it in items['items']})} persons; certain {len(cert)}; can't tell "
              f"{sum(a is None for a in HUM.values())}; box on a different person {len(wrong & set(HUM))}; "
              f"median seconds per label {sorted(L['ms'] for L in first.values())[len(first) // 2] / 1000:.1f}",
              "Human label distribution (certain): " + ", ".join(f"{a}: {c}" for a, c in sorted(Counter(HUM[i] for i in cert).items())),
              ""]
    base = {n: agree_ang(A, cert) for n, A in ANG.items() if n.startswith("body-blind")}
    bstar = max(base, key=lambda n: pct(base[n]))
    jbA = agree_ang(ANG["JointBDOE"], cert)
    r = paired(jbA, base[bstar], cert)
    lines.append(f"HF1 JointBDOE within 45 deg of the human label {pct(jbA):.1f}% vs B* = '{bstar[12:]}' {pct(base[bstar]):.1f}%: "
                 f"{r[0]:+.1f} points (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]}) -> {verdict(r[0], r[1], THR_HF1)}")
    if T["ptf 0% (step 72)"]:
        p0 = model_agree("ptf 0% (step 72)", cert)
        r = paired(p0, base[bstar], cert)
        v = verdict(r[0], r[1], THR_HF2) if len(T["ptf 0% (step 72)"]) == 2 else "PRELIMINARY (one seed)"
        lines.append(f"HF2 ptf at 0% facing labels within 45 deg of the human label {pct(p0):.1f}% vs B* {pct(base[bstar]):.1f}%: "
                     f"{r[0]:+.1f} points (95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]}) -> {v}")
    else:
        lines.append("HF2: step 72's ptf 0% runs missing")
    lines += ["", "Report-only:", "",
              "| reference | within 45 of human | within 22.5 of human | n | within 45 of JointBDOE (same persons) |",
              "|---|---|---|---|---|"]
    jb_ref = {i: P[i]["jb"] for i in P}
    for n, A in ANG.items():
        a45, a22 = agree_ang(A, cert), agree_ang(A, cert, 22.5)
        aj = {i: within(A[i], jb_ref[i]) for i in a45}
        lines.append(f"| {n} | {pct(a45):.1f} | {pct(a22):.1f} | {len(a45)} | {pct(aj):.1f} |")
    for n in names:
        a45, a22 = model_agree(n, cert), model_agree(n, cert, 22.5)
        aj = model_agree(n, list(a45), ref=jb_ref)
        lines.append(f"| {n} | {pct(a45):.1f} | {pct(a22):.1f} | {len(a45)} | {pct(aj):.1f} |")
    if missing:
        lines.append(f"(runs not found: {', '.join(missing)})")
    if T["ptf 100% (step 68)"]:
        r = paired(model_agree("ptf 100% (step 68)", cert), jbA, cert)
        lines.append(f"\nStudent vs teacher: ptf 100% facing head - JointBDOE, within 45 of human: {r[0]:+.1f} points "
                     f"(95% CI {r[1]:+.1f} to {r[2]:+.1f}, n {r[3]})")
    flips = [i for i in cert if S64.adist(P[i]["jb"], HUM[i]) > 135]
    lines.append(f"JointBDOE more than 135 deg from the human label (front / back flips): {len(flips)} of {len(cert)} "
                 f"({100 * len(flips) / max(1, len(cert)):.1f}%)")
    # answers from the exact composition with the human facing (oracle facing) and Depth Pro's bearing
    acc = Counter()
    opts = {it["id"]: it for it in S64.test_items()}
    for i in cert:
        it = opts[f"dx_{i}"]
        pb = S64.soft(P[i]["tb"])
        for name, phi in (("human facing", HUM[i]), ("JointBDOE facing", P[i]["jb"])):
            ro = S64.readout(S64.compose_py(S64.soft(phi), pb), it["options"])
            acc[name] += max(range(len(ro)), key=lambda j: ro[j]) == it["answer"]
    lines.append("Exact composition with Depth Pro's bearing, answer accuracy on these persons: " +
                 "; ".join(f"{n} {100 * acc[n] / max(1, len(cert)):.1f}%" for n in ("human facing", "JointBDOE facing")))
    # without the wrong-box items
    L2 = [i for i in cert if i not in wrong]
    r1 = paired(agree_ang(ANG["JointBDOE"], L2), agree_ang(ANG[bstar], L2), L2)
    s2 = f"Without the {len(cert) - len(L2)} wrong-box persons (n {len(L2)}): JointBDOE - B* {r1[0]:+.1f} (CI {r1[1]:+.1f} to {r1[2]:+.1f})"
    if T["ptf 0% (step 72)"]:
        r2 = paired(model_agree("ptf 0% (step 72)", L2), agree_ang(ANG[bstar], L2), L2)
        s2 += f"; ptf 0% - B* {r2[0]:+.1f} (CI {r2[1]:+.1f} to {r2[2]:+.1f})"
    lines.append(s2)
    # intra-annotator
    pairs = [(first[i]["key"], rep[i]["key"]) for i in rep if i in first]
    both = [(a, b) for a, b in pairs if KEY_ANGLE[a] is not None and KEY_ANGLE[b] is not None]
    if pairs:
        lines.append(f"Intra-annotator (blind repeats {len(pairs)}; both certain {len(both)}): within 45 "
                     f"{100 * sum(within(KEY_ANGLE[a], KEY_ANGLE[b]) for a, b in both) / max(1, len(both)):.1f}%, same direction "
                     f"{100 * sum(a == b for a, b in both) / max(1, len(both)):.1f}%, kappa {kappa(both):.2f}; one certain and one "
                     f"can't tell: {sum((KEY_ANGLE[a] is None) != (KEY_ANGLE[b] is None) for a, b in pairs)}")
    if args.second:
        d2, f2, _ = load_labels(args.second)
        L = [i for i in f2 if i in first and KEY_ANGLE[f2[i]["key"]] is not None and KEY_ANGLE[first[i]["key"]] is not None]
        pp = [(first[i]["key"], f2[i]["key"]) for i in L]
        lines.append(f"Second annotator ({d2.get('annotator') or '-'}; {len(f2)} first-pass labels; both certain on {len(L)}): "
                     f"within 45 {100 * sum(within(KEY_ANGLE[a], KEY_ANGLE[b]) for a, b in pp) / max(1, len(pp)):.1f}%, same "
                     f"direction {100 * sum(a == b for a, b in pp) / max(1, len(pp)):.1f}%, kappa {kappa(pp):.2f}")
    out = ROOT / "results" / "validation" / "human_facing.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    p = sub.add_parser("report")
    p.add_argument("labels")
    p.add_argument("second", nargs="?")
    args = ap.parse_args()
    {"sample": cmd_sample, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

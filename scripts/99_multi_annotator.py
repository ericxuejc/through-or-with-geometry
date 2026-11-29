"""
Step 99 (CPU; report-only, post hoc): TWO ADDITIONAL INDEPENDENT FACING ANNOTATORS.

Why. Every human facing label so far (steps 74 and 98, 450 persons) comes from one annotator (the author). This step
has two further annotators label the same 450 persons independently and blind, to measure inter-annotator agreement
and to check whether the facing comparisons depend on one person's judgement. Nothing is trained or re-run.

Protocol (frozen before any label of this step exists; `sample` writes it with file md5s to
results/validation/multi_annotator_protocol.md, which is committed before labelling).
  persons    ranks 0-449 of step 74's md5 order (md5("r32hf|<id>")): the 300 persons of step 74 and the 150 of step 98.
  annotators A and B: two classmates, not involved in the project; each labels alone, sees no other annotator's labels,
             no question, target, options, answer, teacher or model output, and is not told any result.
  slots      per annotator, the 450 persons in an annotator-specific shuffled order (random.Random("r99-order-<X>")), plus
             20 blind repeats drawn from the first two thirds, each at least 10 slots after its first occurrence: 470.
             Repeats measure intra-annotator consistency only.
  page       step 74's page and instructions unchanged (photo, grounded reference box, zoom, the reference phrase), with
             its own sample id per annotator; photos load from COCO's official image host, so no image is distributed.
  label      a person's first-pass label (8 directions or "can't tell"); wrong-box flags are kept and reported.
  references E = the author's labels (step 74 for ranks 0-299, step 98 for ranks 300-449); A; B;
             M = majority: a direction chosen by at least two of E, A, B (certain labels only); no majority -> excluded.
  agreement  for E-A, E-B, A-B on the persons both label as certain: same direction (%), within 45 deg (%), Cohen's
             kappa (unweighted, 8 directions); Fleiss' kappa on the persons all three label as certain.
  primary    M1: facing agreement(PSD-PTF) - agreement(PTF 0%) against M on the 450 persons (paired percentile bootstrap
             over persons, 95%, 10000 resamples, seed 0; each model averaged over seeds 0 / 1).
             HOLDS if delta > 0 and the CI's lower end > 0; DIRECTIONALLY CONSISTENT if delta > 0 otherwise;
             DOES NOT HOLD if delta <= 0. Fewer than 300 persons with a majority -> PRELIMINARY. Not rescued.
  secondary  (reported with CIs, no decision) against M, A and B separately: PSD-PTF - PTF 0%; PSD-Aux - PTF 0%;
             PTF 0% - B* (4B and 2B); PTF 0% - MLP 0% (4B and 2B). B* fixed to step 74's choice.
  reporting  whatever the outcome, the result goes into the report's appendix as is; the author's labels are not changed,
             and no model, checkpoint or rule is changed after labels exist.

Usage:  python3 scripts/99_multi_annotator.py sample                 -> runs/human_facing_v3/{items_A.json, items_B.json,
                                                                       annotate_A.html, annotate_B.html},
                                                                       results/validation/multi_annotator_protocol.md
        python3 scripts/99_multi_annotator.py report LABELS_A LABELS_B -> results/validation/multi_annotator.md
"""

import argparse
import hashlib
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

spec = importlib.util.spec_from_file_location("s98_99", module_path("98_fresh_facing.py"))
S98 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S98)
S81, S74, S72, S64 = S98.S81, S98.S74, S98.S72, S98.S64

OUT = ROOT / "runs" / "human_facing_v3"
PROTOCOL = ROOT / "results" / "validation" / "multi_annotator_protocol.md"
REPORT = ROOT / "results" / "validation" / "multi_annotator.md"
N_PERSONS, N_REP, REP_MIN_GAP, MIN_MAJ = 450, 20, 10, 300
ANNOTATORS = ("A", "B")
IMG_HOST = "https://images.cocodataset.org/val2017/"
E98 = ROOT / "runs" / "human_facing_v2" / "facing_labels_annotator_v212535b1a5a.json"


def h(s):
    return hashlib.md5(s.encode()).hexdigest()


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def persons(P):
    ids = S98.order(P)[:N_PERSONS]
    old = S98.old_labelled()
    assert set(ids[:300]) == set(old), "GATE FAILED: ranks 0-299 are not step 74's labelled persons"
    return ids


def page(items, sid, who):
    html = S74.TEMPLATE.read_text()
    R = [("About 360 photos", f"About {len(items)} photos"),
         ("<title>Facing annotation</title>", f"<title>Facing annotation {who}</title>"),
         ('<span class="title">Facing annotation</span>', f'<span class="title">Facing annotation &middot; {who}</span>'),
         ("<b>Export JSON</b> and move the file to <code>~/cs230-spatial/runs/human_facing/</code>.",
          "<b>Export JSON</b> and send the downloaded file to Eric."),
         ("Press <b>Export JSON</b> and move the file to ~/cs230-spatial/runs/human_facing/.",
          "Press <b>Export JSON</b> and send the downloaded file to Eric."),
         ("loads the\n     photos from the local data folder and sends nothing anywhere.",
          "loads the\n     photos from COCO's image host (images.cocodataset.org) and sends nothing anywhere."),
         ("  img.onerror = () => status(`Photo not found: ${PREFIX}${it.f}. Run tools/fetch_coco_images.sh first (see the chat).`, true);",
          "  img.onerror = () => {\n"
          "    if (img.src.startsWith(\"https://\")) { const u = img.src.replace(\"https://\", \"http://\"); img.src = u; $(\"cimg\").src = u; }\n"
          "    else status(`Photo could not be loaded (${it.f}): check the internet connection and reload the page.`, true);\n"
          "  };"),
         ("__ITEMS_JSON__", json.dumps(items)), ("__SAMPLE_ID__", sid), ("__IMG_PREFIX__", IMG_HOST)]
    for a, b in R:
        assert html.count(a) >= 1, f"template lacks: {a[:50]}"
        html = html.replace(a, b)
    assert "__" + "ITEMS" not in html
    return html


def cmd_sample(args):
    vs, P = S74.context()
    ids = persons(P)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = []
    for who in ANNOTATORS:
        rng = random.Random(f"r99-order-{who}")
        seq = [(i, "first") for i in ids]
        rng.shuffle(seq)
        early = [i for i, _ in seq[:len(seq) * 2 // 3]]
        reps = sorted(early, key=lambda i: h(f"r99-rep-{who}|{i}"))[:N_REP]
        for r in reps:
            first = next(k for k, (i, kind) in enumerate(seq) if i == r and kind == "first")
            seq.insert(rng.randint(min(first + REP_MIN_GAP + 1, len(seq)), len(seq)), (r, "repeat"))
        seen = {}
        for k, (i, kind) in enumerate(seq):
            if kind == "repeat":
                assert k - seen[i] > REP_MIN_GAP, "GATE FAILED: repeat too close"
            else:
                seen[i] = k
        items = []
        for s, (i, kind) in enumerate(seq):
            p = P[i]
            assert p["box"] and p["size"], f"no box / image size for {i}"
            items.append({"s": s, "id": i, "f": p["file"], "w": p["size"][0], "h": p["size"][1],
                          "box": [round(v, 4) for v in p["box"]], "d": S74.phrase(p["ref"])})
        sid = f"v3{who}" + h(json.dumps(items, sort_keys=True))[:10]
        kinds = {s: kind for s, (_, kind) in enumerate(seq)}
        json.dump({"sample": sid, "annotator": who, "items": items, "kinds": kinds, "persons": ids, "repeats": reps},
                  open(OUT / f"items_{who}.json", "w"))
        (OUT / f"annotate_{who}.html").write_text(page(items, sid, who))
        rec.append((who, sid, len(items), len({it["f"] for it in items})))
    lines = ["# Step 99: two additional facing annotators, frozen protocol", "",
             f"Frozen {__import__('datetime').date.today()} by `99_multi_annotator.py sample`, before any label of this step "
             "exists. The rules are in the script's header; this file records what they resolve to.", ""]
    for who, sid, n, ni in rec:
        lines.append(f"- annotator {who}: sample {sid}, {n} slots ({N_PERSONS} persons + {n - N_PERSONS} blind repeats), "
                     f"{ni} images; items_{who}.json md5 {md5f(OUT / f'items_{who}.json')}, annotate_{who}.html md5 "
                     f"{md5f(OUT / f'annotate_{who}.html')}")
    lines += [f"- the author's labels: `{S81.LABELS.relative_to(ROOT)}` md5 {md5f(S81.LABELS)} (ranks 0-299); "
              f"`{E98.relative_to(ROOT)}` md5 {md5f(E98)} (ranks 300-449)",
              f"- bearing-only prior: fixed to '{S98.BSTAR}'",
              "- primary M1: agreement(PSD-PTF) - agreement(PTF 0%) against the majority labels; HOLDS if delta > 0 and CI "
              "lower end > 0; DIRECTIONALLY CONSISTENT if delta > 0 otherwise; DOES NOT HOLD if delta <= 0; PRELIMINARY "
              f"if fewer than {MIN_MAJ} persons have a majority", "",
              "Prediction files: as recorded in fresh_facing_protocol.md (step 98), unchanged."]
    PROTOCOL.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------------------------------------- report
def first_labels(path, meta):
    d = json.load(open(path))
    assert d.get("sample") == meta["sample"], f"GATE FAILED: {path} is for another sample"
    kinds = {int(k): v for k, v in meta["kinds"].items()}
    first, rep, wb = {}, {}, set()
    for L in sorted(d["labels"], key=lambda x: x["slot"]):
        assert meta["items"][L["slot"]]["id"] == L["id"], "GATE FAILED: slot / id mismatch"
        a = S74.KEY_ANGLE[L["key"]]
        if kinds[L["slot"]] == "first":
            first[L["id"]] = a
            if L.get("wrong_box"):
                wb.add(L["id"])
        else:
            rep[L["id"]] = a
    return d, first, rep, wb


def author_labels():
    _, f74, _ = S74.load_labels(S81.LABELS)
    E = {i: S74.KEY_ANGLE[L["key"]] for i, L in f74.items()}
    meta98 = json.load(open(S98.OUT / "items.json"))
    kinds = {int(k): v for k, v in meta98["kinds"].items()}
    d = json.load(open(E98))
    assert d.get("sample") == meta98["sample"]
    for L in sorted(d["labels"], key=lambda x: x["slot"]):
        if kinds[L["slot"]] == "new" and L["id"] not in E:
            E[L["id"]] = S74.KEY_ANGLE[L["key"]]
    return E


def fleiss(rows, cats):
    n, N = 3, len(rows)
    if not N:
        return float("nan")
    p = {c: sum(r.count(c) for r in rows) / (n * N) for c in cats}
    Pi = [(sum(r.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for r in rows]
    Pb, Pe = sum(Pi) / N, sum(v * v for v in p.values())
    return (Pb - Pe) / (1 - Pe) if Pe < 1 else float("nan")


def cmd_report(args):
    vs, P = S74.context()
    ids = persons(P)
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    E = {i: a for i, a in author_labels().items() if i in set(ids)}
    lab, reps, wbs, who_names = {"E": E}, {}, {}, {}
    for who, path in zip(ANNOTATORS, (args.labels_a, args.labels_b)):
        meta = json.load(open(OUT / f"items_{who}.json"))
        d, first, rep, wb = first_labels(path, meta)
        lab[who], reps[who], wbs[who], who_names[who] = first, rep, wb, d.get("annotator") or "-"
    cert = {k: {i: a for i, a in v.items() if a is not None} for k, v in lab.items()}
    w45 = lambda pr: 100 * sum(S64.adist(a, b) <= 45 for a, b in pr) / max(1, len(pr))  # noqa: E731
    same = lambda pr: 100 * sum(a == b for a, b in pr) / max(1, len(pr))  # noqa: E731
    lines = ["# Step 99: two additional facing annotators", ""]
    for k in ("E", "A", "B"):
        n_lab = len(lab[k])
        lines.append(f"- {k}{'' if k == 'E' else ' (' + who_names[k] + ')'}: labelled {n_lab} of {N_PERSONS}; certain "
                     f"{len(cert[k])}; can't tell {n_lab - len(cert[k])}" + (f"; wrong-box flags {len(wbs[k])}" if k in wbs else ""))
    lines += ["", "| pair | n (both certain) | same direction (%) | within 45 deg (%) | Cohen's kappa |", "|---|---|---|---|---|"]
    for a, b in (("E", "A"), ("E", "B"), ("A", "B")):
        pr = [(cert[a][i], cert[b][i]) for i in ids if i in cert[a] and i in cert[b]]
        lines.append(f"| {a}-{b} | {len(pr)} | {same(pr):.1f} | {w45(pr):.1f} | {S74.kappa(pr):.2f} |")
    rows = [[cert[k][i] for k in ("E", "A", "B")] for i in ids if all(i in cert[k] for k in ("E", "A", "B"))]
    lines += ["", f"Fleiss' kappa (all three certain, n {len(rows)}): {fleiss(rows, sorted(set(S74.KEY_ANGLE.values()) - {None})):.2f}"]
    for who in ANNOTATORS:
        pr = [(reps[who][i], lab[who][i]) for i in reps[who] if i in lab[who] and reps[who][i] is not None and lab[who][i] is not None]
        lines.append(f"- {who} blind repeats: {len(pr)} certain pairs, same direction {same(pr):.1f}%, within 45 {w45(pr):.1f}%, "
                     f"kappa {S74.kappa(pr):.2f}")
    M = {}
    for i in ids:
        c = Counter(cert[k][i] for k in ("E", "A", "B") if i in cert[k])
        if c:
            a, n = c.most_common(1)[0]
            if n >= 2:
                M[i] = a
    prelim = len(M) < MIN_MAJ
    lines += ["", f"Majority labels: {len(M)} of {N_PERSONS} persons" + (" -> PRELIMINARY" if prelim else ""), ""]
    run = S98.S75._run
    R = {(n, s): run(Path(str(p).format(s=s))) for n, p in S98.MODELS.items() for s in S98.SEEDS}
    assert all(R.values()), "GATE FAILED: missing runs"
    X = S81.Runs(R, list(P), D)
    paired, fmt, pct = S81.paired, S81.fmt, S81.pct
    pols = S72.fit_baselines(S72.train_factor_rows())
    import re
    tr = S72.train_factor_rows()
    cats = sorted({c for *_, c in tr if c}, key=len, reverse=True)
    tcat = {i: next((c for c in cats if re.search(r"\b" + re.escape(c) + r"s?\b", P[i]["tgt"].lower())), None) for i in P}

    def agree(ref):
        A = {n: X.facing(n, ref) for n in S98.MODELS}
        A["B*"] = {i: float(S64.adist(pols[S98.BSTAR](P[i]["tb"], tcat[i]), ref[i]) <= 45) for i in ref}
        A["JointBDOE"] = {i: float(S64.adist(P[i]["jb"], ref[i]) <= 45) for i in ref}
        return A
    AM = agree(M)
    r = paired(AM["PSD-PTF"], AM["PTF 0%"])
    v = "PRELIMINARY" if prelim else ("HOLDS" if r[0] > 0 and r[1] > 0 else
                                      "DIRECTIONALLY CONSISTENT" if r[0] > 0 else "DOES NOT HOLD")
    lines += [f"M1 (primary) PSD-PTF - PTF 0% against the majority labels: {fmt(r)} -> {v}", ""]
    comps = [("PSD-PTF", "PTF 0%"), ("PSD-Aux", "PTF 0%"), ("PTF 0%", "B*"), ("2B PTF 0%", "B*"), ("PTF 0%", "MLP 0%"),
             ("2B PTF 0%", "2B MLP 0%")]
    refs = {"M": M, "E": cert["E"], "A": cert["A"], "B": cert["B"]}
    AA = {k: (AM if k == "M" else agree(v_)) for k, v_ in refs.items()}
    lines += ["| comparison | " + " | ".join(f"vs {k} (n {len(refs[k])})" for k in refs) + " |", "|---|" + "---|" * len(refs)]
    for a, b in comps:
        cells = []
        for k in refs:
            rr = paired(AA[k][a], AA[k][b])
            cells.append(f"{rr[0]:+.1f} [{rr[1]:.1f}, {rr[2]:.1f}]")
        lines.append(f"| {a} - {b} | " + " | ".join(cells) + " |")
    lines += ["", "| reference | " + " | ".join(f"vs {k}" for k in refs) + " |", "|---|" + "---|" * len(refs)]
    for n in list(S98.MODELS) + ["JointBDOE", "B*"]:
        lines.append(f"| {n} | " + " | ".join(f"{pct(AA[k][n]):.1f}" for k in refs) + " |")
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    r = sub.add_parser("report")
    r.add_argument("labels_a")
    r.add_argument("labels_b")
    a = ap.parse_args()
    {"sample": cmd_sample, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

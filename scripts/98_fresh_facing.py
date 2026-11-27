"""
Step 98 (CPU): A FRESH BLIND FACING CHECK on persons that no earlier analysis has labelled.

Why. Step 74's 300 human facing labels were used during model development, so the facing results in the report are
evidence of concept alignment rather than a held-out confirmatory test. This step labels persons of the same 551-person
pool that have never been labelled, with every model, checkpoint, metric, comparison and reading rule fixed below before
any new label exists. Nothing is trained, re-run or selected: the report reads the saved predictions of the models in
the paper. Limits that remain and must be stated: the same annotator (the author) and the same benchmark images.

Protocol (frozen 2026-11-27, before any new label; `sample` also writes it with file md5s to
results/validation/fresh_facing_protocol.md, which is committed before labelling).
  persons   step 74's 551 persons in step 74's md5 order (md5("r32hf|<id>")); step 74 labelled ranks 0-299, this step
            labels ranks 300-449 (150 persons). Any prefix of the order is a random subset, so the new persons are a
            random sample of the unlabelled 251, chosen by a rule fixed in step 74 before any label existed.
  slots     the 150 new persons in a fixed shuffled order, plus 15 blind repeats of new persons (drawn from the first two thirds of
            the order, each at least 10 slots after its first occurrence) and 15 anchors from step 74's labelled persons (md5("r35nf-anchor|<id>") order),
            for intra-annotator and over-time consistency only: 180 slots. Anchors and repeats never enter the tests.
  page      step 74's page (photo, grounded reference box, zoom and the reference phrase only; no question, target,
            options, answer, teacher or model output), with its own sample id and browser storage.
  label     as step 74: the described person's torso facing in 8 directions, or "can't tell"; a person's label is the
            first-pass label; "can't tell" persons are excluded; wrong-box flags are kept and reported.
  metric    agreement = predicted facing (argmax bin; per person averaged over seeds 0 / 1) within 45 deg of the label.
  models    (4B unless noted; the run files of Table 1, md5s recorded at `sample`) PTF 0%, PSD-PTF, PSD-Aux, MLP 0%,
            PTF (teacher labels), Aux (teacher labels), 2B PTF 0%, 2B MLP 0%; JointBDOE; the bearing-only prior B*
            FIXED as step 74's choice, "best given the target's bearing (8 bins)" (not re-selected on the new labels).
  statistics paired percentile bootstrap over persons, 95%, 10000 resamples (step 58's boot).
  primary   F1: agreement(PSD-PTF) - agreement(PTF 0%) on the new persons.
              REPLICATED if delta > 0 and the CI's lower end > 0; DIRECTIONALLY CONSISTENT if delta > 0 otherwise;
              NOT REPLICATED if delta <= 0. Fewer than 100 certain new labels -> PRELIMINARY. Not rescued.
  secondary (reported with CIs, no decision) F2 PTF 0% - B* (4B); F3 2B PTF 0% - B*; F4 PTF 0% - MLP 0% (4B);
            F5 PSD-Aux - PTF 0%; agreement of JointBDOE, PTF and Aux.
  report-only all 450 labelled persons pooled; B* re-selected on the new labels; anchors (agreement with step 74's labels,
            exact and within 45, Cohen's kappa); repeats; label distribution; can't-tell and wrong-box rates.
  reporting whatever the outcome, the result goes into the report as is; no model, checkpoint or rule is changed after
            labels exist.

Usage:  python3 scripts/98_fresh_facing.py sample      -> runs/human_facing_v2/{items.json, annotate.html},
                                                          results/validation/fresh_facing_protocol.md
        python3 scripts/98_fresh_facing.py report runs/human_facing_v2/<labels>.json
                                                       -> results/validation/fresh_facing.md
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S81 = _load("s81_98", "81_derived_facing.py")
S82 = _load("s82_98", "82_second_backbone.py")
S70 = _load("s70_98", "70_aux_readout.py")
S75, S74, S72, S68, S64, S58 = S81.S75, S81.S74, S81.S72, S81.S68, S81.S64, S81.S58
OUT = ROOT / "runs" / "human_facing_v2"
PROTOCOL = ROOT / "results" / "validation" / "fresh_facing_protocol.md"
REPORT = ROOT / "results" / "validation" / "fresh_facing.md"
LO, HI, N_REP, N_ANCHOR, REP_MIN_GAP, MIN_LABELS = 300, 450, 15, 15, 10, 100
BSTAR = "best given the target's bearing (8 bins)"
SEEDS = (0, 1)
MODELS = {
    "PTF 0%": S75.OUT / "f0" / "train_ptf" / "s{s}_ptf.json",
    "PSD-PTF": S81.OUT / "psd" / "train_ptf" / "s{s}_ptf.json",
    "PSD-Aux": S81.OUT / "psd" / "train_aux" / "s{s}_aux.json",
    "MLP 0%": S72.OUT / "f0" / "train_mlp" / "s{s}_mlp.json",
    "PTF (teacher labels)": S68.OUT / "train_ptf" / "s{s}_ptf.json",
    "Aux (teacher labels)": S70.OUT / "train_aux" / "s{s}_aux.json",
    "2B PTF 0%": S82.OUT / "f0" / "train_ptf" / "s{s}_ptf.json",
    "2B MLP 0%": S82.OUT / "f0" / "train_mlp" / "s{s}_mlp.json",
}


def h(s):
    return hashlib.md5(s.encode()).hexdigest()


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def order(P):
    ids = sorted(P, key=lambda i: h(f"r32hf|{i}"))
    assert len(ids) == S74.N_EXPECTED, f"GATE FAILED: {len(ids)} persons"
    return ids


def old_labelled():
    _, first, _ = S74.load_labels(S81.LABELS)
    return first


def cmd_sample(args):
    vs, P = S74.context()
    ids = order(P)
    old = old_labelled()
    assert set(ids[:LO]) == set(old), "GATE FAILED: step 74's labelled persons are not ranks 0-299 of its md5 order"
    new = ids[LO:HI]
    assert not set(new) & set(old)
    rng = random.Random("r35nf-order")
    seq = [(i, "new") for i in new]
    rng.shuffle(seq)
    anchors = sorted(old, key=lambda i: h(f"r35nf-anchor|{i}"))[:N_ANCHOR]
    for a in anchors:
        seq.insert(rng.randint(0, len(seq)), (a, "anchor"))
    early = [i for i, kind in seq[:len(seq) * 2 // 3] if kind == "new"]      # repeats come from the first two thirds
    reps = sorted(early, key=lambda i: h(f"r35nf-rep|{i}"))[:N_REP]
    for r in reps:
        first = next(k for k, (i, kind) in enumerate(seq) if i == r and kind == "new")
        seq.insert(rng.randint(min(first + REP_MIN_GAP + 1, len(seq)), len(seq)), (r, "repeat"))
    seen = {}
    for k, (i, kind) in enumerate(seq):
        if kind == "repeat":
            assert k - seen[i] > REP_MIN_GAP, "GATE FAILED: repeat too close"
        elif kind == "new":
            seen[i] = k
    items = []
    for s, (i, kind) in enumerate(seq):
        p = P[i]
        assert p["box"] and p["size"], f"no box / image size for {i}"
        items.append({"s": s, "id": i, "f": p["file"], "w": p["size"][0], "h": p["size"][1],
                      "box": [round(v, 4) for v in p["box"]], "d": S74.phrase(p["ref"])})
    sid = "v2" + h(json.dumps(items, sort_keys=True))[:10]
    kinds = {s: kind for s, (_, kind) in enumerate(seq)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"sample": sid, "items": items, "kinds": kinds, "new": new, "anchors": anchors, "repeats": reps},
              open(OUT / "items.json", "w"))
    html = S74.TEMPLATE.read_text()
    html = html.replace("About 360 photos", f"About {len(items)} photos")
    for k, v in (("__ITEMS_JSON__", json.dumps(items)), ("__SAMPLE_ID__", sid),
                 ("__IMG_PREFIX__", "../../data/raw/coco_val2017/")):
        assert k in html, f"template lacks {k}"
        html = html.replace(k, v)
    (OUT / "annotate.html").write_text(html)
    runs = {n: [str(Path(str(p).format(s=s)).relative_to(ROOT)) for s in SEEDS] for n, p in MODELS.items()}
    for n, L in runs.items():
        for f in L:
            assert (ROOT / f).exists(), f"GATE FAILED: missing {f}"
    lines = ["# Step 98: fresh blind facing check, frozen protocol", "",
             f"Frozen {__import__('datetime').date.today()} by `98_fresh_facing.py sample`, before any new label exists. "
             "The rules are in the script's header; this file records what they resolve to.", "",
             f"- sample id: {sid}; slots {len(items)} = {len(new)} new persons (ranks {LO}-{HI - 1} of step 74's md5 "
             f"order) + {len(reps)} blind repeats + {len(anchors)} anchors from step 74's labelled persons",
             f"- items.json md5: {md5f(OUT / 'items.json')}; annotate.html md5: {md5f(OUT / 'annotate.html')}",
             f"- step 74's label file (anchors only): {S81.LABELS.name}, md5 {md5f(S81.LABELS)}",
             f"- bearing-only prior: fixed to '{BSTAR}' (step 74's choice; not re-selected)",
             f"- primary F1: agreement(PSD-PTF) - agreement(PTF 0%) on the new persons; REPLICATED if delta > 0 and CI "
             f"lower end > 0; DIRECTIONALLY CONSISTENT if delta > 0 otherwise; NOT REPLICATED if delta <= 0; "
             f"PRELIMINARY if fewer than {MIN_LABELS} certain new labels", "", "Prediction files (seeds 0 / 1):", ""]
    for n, L in runs.items():
        lines.append(f"- {n}: " + "; ".join(f"`{f}` md5 {md5f(ROOT / f)}" for f in L))
    lines.append(f"- JointBDOE facings: `{Path(S68.facing_file.__code__.co_filename).name}`'s facing file (step 68), as in step 74")
    PROTOCOL.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {OUT / 'annotate.html'} ({len(items)} slots, {len({it['f'] for it in items})} images)")


def cmd_report(args):
    vs, P = S74.context()
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    meta = json.load(open(OUT / "items.json"))
    d, first, rep = S74.load_labels(args.labels)
    assert d.get("sample") == meta["sample"], "GATE FAILED: the labels are for another sample"
    kinds = {int(k): v for k, v in meta["kinds"].items()}
    lab_kind = {}
    for L in sorted(d["labels"], key=lambda x: x["slot"]):
        lab_kind.setdefault((L["id"], kinds[L["slot"]]), L)
    new_lab = {i: L for (i, k), L in lab_kind.items() if k == "new"}
    NEW = {i: S74.KEY_ANGLE[L["key"]] for i, L in new_lab.items()}
    cert = sorted(i for i, a in NEW.items() if a is not None)
    HUM = {i: NEW[i] for i in cert}
    prelim = len(cert) < MIN_LABELS
    run = S75._run
    R = {(n, s): run(Path(str(p).format(s=s))) for n, p in MODELS.items() for s in SEEDS}
    assert all(R.values()), f"GATE FAILED: missing runs {[k for k, v in R.items() if not v]}"
    X = S81.Runs(R, list(P), D)
    pct, paired, fmt = S81.pct, S81.paired, S81.fmt
    tr = S72.train_factor_rows()
    pols = S72.fit_baselines(tr)
    import re
    cats = sorted({c for *_, c in tr if c}, key=len, reverse=True)
    tcat = {i: next((c for c in cats if re.search(r"\b" + re.escape(c) + r"s?\b", P[i]["tgt"].lower())), None) for i in P}

    def pol_agree(name, ref):
        return {i: float(S64.adist(pols[name](P[i]["tb"], tcat[i]), ref[i]) <= 45) for i in ref}
    A = {n: X.facing(n, HUM) for n in MODELS}
    A["JointBDOE"] = {i: float(S64.adist(P[i]["jb"], HUM[i]) <= 45) for i in HUM}
    A["B*"] = pol_agree(BSTAR, HUM)
    lines = ["# Step 98: fresh blind facing check", ""]
    if prelim:
        lines += [f"PRELIMINARY: {len(cert)} certain new labels (< {MIN_LABELS})", ""]
    wb = sum(bool(L.get("wrong_box")) for L in new_lab.values())
    lines += [f"Annotator: {d.get('annotator') or '-'}; sample {meta['sample']}; new persons labelled {len(NEW)} of "
              f"{len(meta['new'])}; certain {len(cert)}; can't tell {len(NEW) - len(cert)}; wrong-box flags {wb}",
              "Label distribution (certain): " + ", ".join(f"{a}: {c}" for a, c in sorted(Counter(HUM.values()).items())), ""]
    r = paired(A["PSD-PTF"], A["PTF 0%"])
    v = "PRELIMINARY" if prelim else ("REPLICATED" if r[0] > 0 and r[1] > 0 else
                                      "DIRECTIONALLY CONSISTENT" if r[0] > 0 else "NOT REPLICATED")
    lines += [f"F1 (primary) PSD-PTF - PTF 0% facing agreement: {fmt(r)} -> {v}", ""]
    for tag, a, b in (("F2", "PTF 0%", "B*"), ("F3", "2B PTF 0%", "B*"), ("F4", "PTF 0%", "MLP 0%"), ("F5", "PSD-Aux", "PTF 0%")):
        lines.append(f"{tag} {a} - {b}: {fmt(paired(A[a], A[b]))}")
    lines += ["", "| reference | agreement on the new persons (%) | n |", "|---|---|---|"]
    for n in list(MODELS) + ["JointBDOE", "B*"]:
        lines.append(f"| {n} | {pct(A[n]):.1f} | {len(A[n])} |")
    # report-only
    old = old_labelled()
    OLD = {i: S74.KEY_ANGLE[L["key"]] for i, L in old.items() if S74.KEY_ANGLE[L["key"]] is not None and i in P}
    pool = {**OLD, **HUM}
    rp = paired(X.facing("PSD-PTF", pool), X.facing("PTF 0%", pool))
    best = max(pols, key=lambda n: sum(pol_agree(n, HUM).values()))
    an = [(S74.KEY_ANGLE[L["key"]], S74.KEY_ANGLE[old[i]["key"]]) for (i, k), L in lab_kind.items() if k == "anchor"]
    an_c = [(a, b) for a, b in an if a is not None and b is not None]
    rq = [(S74.KEY_ANGLE[L["key"]], S74.KEY_ANGLE[new_lab[i]["key"]]) for (i, k), L in lab_kind.items()
          if k == "repeat" and i in new_lab]
    rq_c = [(a, b) for a, b in rq if a is not None and b is not None]
    w45 = lambda pr: 100 * sum(S64.adist(a, b) <= 45 for a, b in pr) / max(1, len(pr))  # noqa: E731
    ps = {}
    for sd in SEEDS:
        ps[sd] = (pct(X.facing("PSD-PTF", HUM, seeds=(sd,))) - pct(X.facing("PTF 0%", HUM, seeds=(sd,))))
    lines += ["", "Report-only:",
              "- F1 per seed (seed s of PSD-PTF minus seed s of PTF 0%): " + " / ".join(f"{ps[sd]:+.1f}" for sd in SEEDS),
              f"- pooled 450-person pool ({len(pool)} certain): PSD-PTF - PTF 0% {fmt(rp)}",
              f"- B* re-selected on the new labels: '{best}' {pct(pol_agree(best, HUM)):.1f}% (fixed B*: {pct(A['B*']):.1f}%)",
              f"- anchors vs step 74's labels: {len(an_c)} certain pairs, same direction "
              f"{100 * sum(a == b for a, b in an_c) / max(1, len(an_c)):.1f}%, within 45 {w45(an_c):.1f}%, "
              f"kappa {S74.kappa(an_c):.2f}",
              f"- repeats: {len(rq_c)} certain pairs, same direction {100 * sum(a == b for a, b in rq_c) / max(1, len(rq_c)):.1f}%, "
              f"within 45 {w45(rq_c):.1f}%, kappa {S74.kappa(rq_c):.2f}"]
    REPORT.write_text("\n".join(lines) + "\n")
    if not prelim:   # LaTeX table for the report's appendix
        sg = lambda x: f"{x:+.1f}".replace("-", "$-$")  # noqa: E731
        T = ["% generated by scripts/98_fresh_facing.py report - do not edit by hand", r"\begin{table}[H]", r"  \centering",
             r"  \small",
             r"  \caption{Fresh blind facing check (step 98): " + str(len(cert)) + r" persons of the intervention set that no "
             r"earlier analysis had labelled, labelled by the same annotator after the protocol (models, metric, comparisons "
             r"and reading rule) was frozen and committed. Agreement within $45^\circ$; paired 95\% bootstrap intervals over "
             r"persons, with each model's agreement averaged over its two training seeds (the intervals reflect person sampling, "
             r"not seed variation; F1 per seed: " + " / ".join(f"{ps[sd]:+.1f}" for sd in SEEDS).replace("-", "$-$") + r"\,pp). "
             r"F1 is the pre-specified primary comparison (rule: replicated if $\Delta > 0$ and the interval's lower "
             r"end exceeds 0); F2--F5 are reported without a decision. The bearing-only prior is fixed to step 74's policy.}",
             r"  \label{tab:fresh}", r"  \setlength{\tabcolsep}{5pt}",
             r"  \begin{tabular}{@{}lr@{\hspace{18pt}}lr@{}}", r"    \toprule",
             r"    Reference & Agreement (\%) & Comparison & $\Delta$ (pp) [95\% CI] \\", r"    \midrule"]
        refs = ["PTF 0%", "PSD-PTF", "PSD-Aux", "MLP 0%", "PTF (teacher labels)", "2B PTF 0%", "JointBDOE", "B*"]
        cmp_ = [("F1$^{\\dagger}$ PSD-PTF $-$ PTF 0\\%", "PSD-PTF", "PTF 0%"), ("F2 PTF 0\\% $-$ prior, 4B", "PTF 0%", "B*"),
                ("F3 PTF 0\\% $-$ prior, 2B", "2B PTF 0%", "B*"), ("F4 PTF 0\\% $-$ MLP 0\\%", "PTF 0%", "MLP 0%"),
                ("F5 PSD-Aux $-$ PTF 0\\%", "PSD-Aux", "PTF 0%")]
        for k in range(max(len(refs), len(cmp_))):
            left = (refs[k].replace("%", r"\%").replace("B*", "bearing-only prior") + f" & {pct(A[refs[k]]):.1f}") if k < len(refs) else " & "
            if k < len(cmp_):
                nm, a_, b_ = cmp_[k]
                r_ = paired(A[a_], A[b_])
                right = f"{nm} & {sg(r_[0])} [{r_[1]:.1f}, {r_[2]:.1f}]".replace("[-", "[$-$")
            else:
                right = " & "
            T.append(f"    {left} & {right} \\\\")
        T += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
        (ROOT / "report" / "tables" / "table_fresh.tex").write_text("\n".join(T) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("sample")
    p = sp.add_parser("report")
    p.add_argument("labels")
    a = ap.parse_args()
    {"sample": cmd_sample, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

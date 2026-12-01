"""
Step 106 (GPU, round 39): THE BOTTLENECK AND TEACHER-LABEL CONTRASTS ON THE OTHER TWO MODEL FAMILIES.

Why. Step 100 replicated the report's derived-target comparison (PSD-PTF vs PTF 0%) on Gemma 3 4B and SmolVLM2 2.2B.
The report's title contrast - facing learned THROUGH the geometric composition (PTF 0%) vs WITH a learned combiner
(MLP 0%), both without facing labels - and the teacher-label run (PTF 100%) exist only on Qwen3-VL (4B, 2B; steps 72,
75, 82). This step trains MLP 0% and PTF 100% on the same two families with step 100's loader, LoRA pattern,
end-of-image token and readout, and step 72's rows (facing label withheld on 0% / kept on 100% of the rows); nothing
else changes (heads, losses, recipe, item order, option shuffles, test questions, readouts, step 75's post hook).
Seeds 0 (machine A) and 1 (machine B). Step 100's PTF 0% and PSD-PTF runs are reused unchanged.

Pre-specified 2026-11-30 18:20, before any MLP 0% or PTF 100% output of these models exists. Per family separately; seeds 0 / 1
averaged per item; paired percentile bootstrap, 10000 resamples, seed 0 (step 81's helpers, as steps 82 and 100):
  F1 (primary) facing within 45 deg of the human label (step 74's 300 persons), PTF 0% - MLP 0%:
       HIGHER if delta >= +5 and the CI's lower end > 0; NOT HIGHER if delta <= 0; otherwise INCONCLUSIVE
       (step 82's B2 contrast and threshold).
  F2 facing vs human, PTF 100% - PTF 0%: HIGHER / NOT HIGHER / INCONCLUSIVE by the same rule.
  Report-only: PSD-PTF - PTF 100% (QA and facing); PTF 0% - MLP 0% on QA; every run's QA and facing; MLP 0% facing vs
  the bearing-only prior.
All results are reported whatever their direction; a missing run -> PRELIMINARY; nothing here changes a Qwen3-VL
verdict or a step 100 verdict. InternVL3 is not run (step 100).

Usage:  python scripts/106_family_contrasts.py train --model M --cond {mlp0,ptf100} --seed S [--smoke]   (GPU)
        python3 scripts/106_family_contrasts.py report --model M                                     (CPU)
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

FAMS = ("gemma3", "smolvlm2")
CONDS = {"mlp0": (0, "mlp"), "ptf100": (100, "ptf")}
SEEDS = (0, 1)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S100 = _load("s100_106", "100_third_family.py")
S81, S75, S74, S72, S64 = S100.S81, S100.S75, S100.S74, S100.S72, S100.S64


def out_dir(frac):
    return S100.OUT / f"f{frac}_106"


def make_post(cond, frac):
    p75 = S75.make_post(frac)

    def post(ctx):
        out = p75(ctx)
        json.dump({"step": 106, "family": S100.FAM, "model": S100.chosen(), "cond": cond, "seed": ctx["seed"],
                   "smoke": ctx["smoke"]}, open(Path(out["adapter"]) / "config106.json", "w"), indent=1)
        out["model"] = S100.chosen()
        return out
    return post


def cmd_train(args):
    S72.gate_data()
    S75.load_probes()
    frac, arm = CONDS[args.cond]
    S64.OUT = out_dir(frac)
    S64.train_rows = lambda smoke=False: S72.frac_rows(frac, smoke)
    S64.cmd_train(argparse.Namespace(arm=arm, seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4,
                                     post=make_post(args.cond, frac)), loader=S100.loader)


def cmd_report(args):
    meta = json.load(open(S100.OUT / "model.json"))
    vs, P = S74.context()
    PR = S75.load_probes()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    run = S75._run
    paths = {"ptf0": S100.OUT / "f0" / "train_ptf", "psdptf": S100.OUT / "psd" / "train_ptf",
             "mlp0": out_dir(0) / "train_mlp", "ptf100": out_dir(100) / "train_ptf"}
    R = {}
    for c, d in paths.items():
        arm = "mlp" if c == "mlp0" else "ptf"
        for s in SEEDS:
            R[(c, s)] = run(d / f"s{s}_{arm}.json")
    miss = [k for k, v in R.items() if v is None]
    X = S81.Runs({k: v for k, v in R.items() if v is not None}, persons, D)
    lab, HUM = S81.human_labels(None, P)
    pct, fmt, paired = S81.pct, S81.fmt, S81.paired

    def rule(r):
        return "HIGHER" if (r[0] >= 5 and r[1] > 0) else ("NOT HIGHER" if r[0] <= 0 else "INCONCLUSIVE")
    lines = [f"# Step 106: MLP 0% and PTF 100% on {meta['model']} (round 39)", ""]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing {miss}", ""]
    have = {c for c, _ in R if all(R[(c, s)] is not None for s in SEEDS)}
    if {"ptf0", "mlp0"} <= have:
        r1 = paired(X.facing("ptf0", HUM), X.facing("mlp0", HUM))
        lines.append(f"F1 (primary) facing vs human (300), PTF 0% - MLP 0%: {fmt(r1)} -> {rule(r1)}")
    if {"ptf0", "ptf100"} <= have:
        r2 = paired(X.facing("ptf100", HUM), X.facing("ptf0", HUM))
        lines.append(f"F2 facing vs human (300), PTF 100% - PTF 0%: {fmt(r2)} -> {rule(r2)}")
    lines += ["", "Report-only:"]
    if {"psdptf", "ptf100"} <= have:
        lines.append(f"- PSD-PTF - PTF 100%: QA {fmt(paired(X.qa('psdptf'), X.qa('ptf100')))}; facing vs human "
                     f"{fmt(paired(X.facing('psdptf', HUM), X.facing('ptf100', HUM)))}")
    if {"ptf0", "mlp0"} <= have:
        lines.append(f"- PTF 0% - MLP 0%, QA: {fmt(paired(X.qa('ptf0'), X.qa('mlp0')))}")
    bstar = S81.body_blind_star(P, HUM)
    if "mlp0" in have:
        lines.append(f"- MLP 0% - B* ('{bstar[0]}', {pct(bstar[1]):.1f}%), facing: {fmt(paired(X.facing('mlp0', HUM), bstar[1]))}")
    lines += ["", "| run | QA (%) | facing vs human (%) |", "|---|---|---|"]
    for c in ("ptf0", "mlp0", "ptf100", "psdptf"):
        if c in have:
            lines.append(f"| {c} | {pct(X.qa(c)):.1f} | {pct(X.facing(c, HUM)):.1f} |")
    rep = ROOT / "results" / "validation" / f"family_contrasts_{S100.FAM}.md"
    rep.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=FAMS, required=True)
    t.add_argument("--cond", choices=list(CONDS), required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--smoke", action="store_true")
    sub.add_parser("report").add_argument("--model", choices=FAMS, required=True)
    a = ap.parse_args()
    S100.set_family(a.model)
    {"train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""
Replication on Qwen3-VL-2B-Instruct with the same data, heads, objectives and hyperparameters.

Usage:  python scripts/82_second_backbone.py fetch                     (server; downloads the 2B model once)
        python scripts/82_second_backbone.py check                     (CPU; on the server also the processor identity)
        python scripts/82_second_backbone.py train --arm A --frac F --seed S [--smoke]   (GPU; (A, F) in RUNS)
        python scripts/82_second_backbone.py report [--labels runs/human_facing/<labels>.json]   (CPU)
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
OUT = ROOT / "runs" / "orient82"
RUNS = (("ptf", 0), ("mlp", 0), ("ptf", 100), ("pfx", 100), ("pfx", 0), ("aux", 0))
SEEDS = (0, 1)
THR_FACE, THR_QA = 5.0, 2.0
N_PROC = 300


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S81 = _load("s81_82", "81_derived_facing.py")
S75, S74, S72 = S81.S75, S81.S74, S81.S72
S68, S64, S61, S58 = S81.S68, S81.S64, S81.S61, S81.S58
S63 = S64.S63
K, BIN = S64.K, S64.BIN


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------------- model
def load_model_2b():
    """step 63's load_model, unchanged, with the 2B model id: its module loader is wrapped so that the copy of
    25_oracle_eval.py it loads names the 2B model (DEFAULT_MODEL); LORA_TARGETS and every other line are step 63's."""
    orig = S63._load

    def patched(name, file):
        m = orig(name, file)
        if file == "backbone.py":
            m.DEFAULT_MODEL = MODEL
        return m
    S63._load = patched
    try:
        processor, model = S63.load_model()
    finally:
        S63._load = orig
    cfg = getattr(model.config, "text_config", model.config)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[2B] {MODEL}: language-model hidden size {cfg.hidden_size}, layers {cfg.num_hidden_layers}; trainable LoRA "
          f"parameters {n}", flush=True)
    return processor, model


def cmd_fetch(args):
    from huggingface_hub import snapshot_download
    p = Path(snapshot_download(MODEL))
    size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    print(f"{MODEL} at {p} ({size / 1e9:.2f} GB)")


def cmd_check(args):
    S72.gate_data()
    PR = S75.load_probes()
    src = inspect.getsource(S63.load_model)
    for needle in ('O25 = _load("o25_63", "backbone.py")', "AutoProcessor.from_pretrained(O25.DEFAULT_MODEL)",
                   "AutoModelForImageTextToText.from_pretrained(O25.DEFAULT_MODEL"):
        assert needle in src, f"GATE FAILED: step 63's load_model is not the one this step wraps ({needle})"
    src = inspect.getsource(S64.cmd_train)
    assert "processor, model = (loader or S63.load_model)()" in src, "GATE FAILED: step 64 takes no loader"
    for arm, frac in RUNS:
        rows = S72.frac_rows(frac)
        print(f"{arm} {frac}%: {len(rows)} rows, facing labels on {sum(r['phi'] is not None for r in rows)}")
    print(f"probe set: {len(PR['items'])} questions over {len(PR['persons'])} persons")
    try:
        import torch
        from PIL import Image
        from transformers import AutoProcessor
    except ImportError:
        print("processor identity check skipped (no transformers here; it runs on the GPU server)")
        print("check ok")
        return
    O25 = S64._load("o25_82c", "backbone.py")
    p4, p2 = AutoProcessor.from_pretrained(O25.DEFAULT_MODEL), AutoProcessor.from_pretrained(MODEL)
    V32 = S64._load("v32_82c", "prompting.py")
    tr = [r for r in S72.frac_rows(100) if r["theta_rel"] is not None][:N_PROC // 2]
    te = [it for it in S64.test_items() if it["task"] == "dx_direction"][:N_PROC // 2]
    same, n, ex = 0, 0, None
    for q, opts, img in [(r["question"], r["options"], r["image"]) for r in tr] + [(it["question"], it["options"], it["image"]) for it in te]:
        im = Image.open(img).convert("RGB")
        im.thumbnail((640, 640))
        msg = [{"role": "user", "content": [{"type": "image", "image": im},
                                            {"type": "text", "text": V32.prompt({"question": q, "options": opts})}]}]
        xs = [p.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
              for p in (p4, p2)]
        ok = set(xs[0]) == set(xs[1]) and all(torch.equal(xs[0][k], xs[1][k]) for k in xs[0])
        same += ok
        n += 1
        if not ok and ex is None:
            ex = {k: (tuple(xs[0][k].shape), tuple(xs[1][k].shape)) for k in xs[0] if k in xs[1]}
    print(f"2B processor vs 4B processor on {n} real prompts: identical tensors on {same}" + (f"; e.g. {ex}" if ex else ""))
    assert same == n, "GATE FAILED: the 2B processor does not produce the 4B processor's inputs"
    print("check ok")


def make_post(frac):
    p75 = S75.make_post(frac)

    def post(ctx):
        out = p75(ctx)
        adir = Path(out["adapter"])
        json.dump({"step": 82, "model": MODEL, "arm": ctx["arm"], "frac": frac, "seed": ctx["seed"], "smoke": ctx["smoke"]},
                  open(adir / "config82.json", "w"), indent=1)
        out["model"] = MODEL
        return out
    return post


def cmd_train(args):
    assert (args.arm, args.frac) in RUNS, f"not a run of this step: {(args.arm, args.frac)}"
    S72.gate_data()
    S75.load_probes()
    S64.OUT = OUT / f"f{args.frac}"
    S64.train_rows = lambda smoke=False: S72.frac_rows(args.frac, smoke)
    S64.cmd_train(argparse.Namespace(arm=args.arm, seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4,
                                     post=make_post(args.frac)), loader=load_model_2b)


# ------------------------------------------------------------------------------------------------------ report
def cmd_report(args):
    S72.mac_copies()
    PR = S75.load_probes()
    vs, P = S74.context()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    run = S75._run
    R = {}
    for arm, frac in RUNS:
        for s in SEEDS:
            R[(f"2B {arm} {frac}%", s)] = run(OUT / f"f{frac}" / f"train_{arm}" / f"s{s}_{arm}.json")
            src = (S75.OUT / f"f{frac}" / f"train_{arm}") if arm in ("ptf", "pfx") else (S72.OUT / f"f{frac}" / f"train_{arm}")
            R[(f"4B {arm} {frac}%", s)] = run(src / f"s{s}_{arm}.json")
    X = S81.Runs(R, persons, D)
    jb = {i: P[i]["jb"] for i in P}
    tb = {i: P[i]["tb"] for i in P}
    lab, HUM = S81.human_labels(args.labels, P)
    pct, fmt, paired = S81.pct, S81.fmt, S81.paired
    lines = ["# Step 82: a second backbone, Qwen3-VL-2B-Instruct", ""]
    miss = [k for k in R if k[0].startswith("2B") and R[k] is None]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing {miss}", ""]
    lines += [f"Human labels: {lab.name} ({len(HUM)} persons); JointBDOE: {len(persons)} persons; QA: {len(D)} questions", ""]

    def verdict(r, thr, need):
        if r is None:
            return "INCOMPLETE"
        if [k for k in need if R.get(k) is None]:
            return "PRELIMINARY"
        return "SUPPORTED" if (r[0] >= thr and r[1] > 0) else ("NOT SUPPORTED" if r[0] <= 0 else "AMBIGUOUS")
    bstar = S81.body_blind_star(P, HUM) if HUM else None
    if bstar:
        lines.append(f"B* = '{bstar[0]}': {pct(bstar[1]):.1f}% within 45 of the human label")
    tests = [("B1 (primary) facing vs human, ptf 0% - B*", lambda m: (X.facing(f"{m} ptf 0%", HUM), bstar[1] if bstar else {}),
              [("ptf", 0)], THR_FACE, "facing"),
             ("B2 facing vs human, ptf 0% - mlp 0%", lambda m: (X.facing(f"{m} ptf 0%", HUM), X.facing(f"{m} mlp 0%", HUM)),
              [("ptf", 0), ("mlp", 0)], THR_FACE, "facing"),
             ("B3 facing vs human, pfx 100% - ptf 100%", lambda m: (X.facing(f"{m} pfx 100%", HUM), X.facing(f"{m} ptf 100%", HUM)),
              [("pfx", 100), ("ptf", 100)], THR_FACE, "facing"),
             ("B4 facing vs human, pfx 0% - ptf 0%", lambda m: (X.facing(f"{m} pfx 0%", HUM), X.facing(f"{m} ptf 0%", HUM)),
              [("pfx", 0), ("ptf", 0)], THR_FACE, "facing"),
             ("B5 QA readout, ptf 0% - aux 0%", lambda m: (X.qa(f"{m} ptf 0%"), X.qa(f"{m} aux 0%")),
              [("ptf", 0), ("aux", 0)], THR_QA, "qa")]
    for name, fn, arms, thr, kind in tests:
        if kind == "facing" and not HUM:
            lines.append(f"{name}: PENDING (no human labels)")
            continue
        out = {}
        for m in ("2B", "4B"):
            need = [(f"{m} {a} {f}%", s) for a, f in arms for s in SEEDS]
            if not all(X.have(f"{m} {a} {f}%") for a, f in arms):
                out[m] = (None, "INCOMPLETE")
                continue
            a_, b_ = fn(m)
            r = paired(a_, b_)
            out[m] = (r, verdict(r, thr, need))
        rep = "-" if "INCOMPLETE" in (out["2B"][1], out["4B"][1]) or "PRELIMINARY" in (out["2B"][1], out["4B"][1]) else\
            ("REPLICATES" if out["2B"][1] == out["4B"][1] else "NOT REPLICATED")
        lines.append(f"{name}: 2B {fmt(out['2B'][0])} -> {out['2B'][1]} | 4B {fmt(out['4B'][0])} -> {out['4B'][1]} | {rep}")
    # ---------------------------------------------------------------- report-only
    lines += ["", "Report-only:", "", "| model | arm | facing labels | seeds | QA letters | QA readout | QA fused | facing vs JointBDOE | "
              "facing vs human | per seed (human) | bearing vs Depth Pro | facing argmax = 180, per seed |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, frac in RUNS:
        for m in ("2B", "4B"):
            n = f"{m} {arm} {frac}%"
            got = [s for s in SEEDS if R.get((n, s))]
            if not got:
                continue
            per = " / ".join(f"{pct(X.facing(n, HUM, (s,))):.1f}" for s in got) if HUM else "-"
            cam = []
            for s in got:
                Rr = R[(n, s)]
                v = [S64.adist(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]), 180) < BIN / 2 for i in persons
                     if "face_p" in Rr["items"].get(f"dx_{i}", {})]
                cam.append(f"{100 * sum(v) / max(1, len(v)):.0f}%")
            hv = f"{pct(X.facing(n, HUM)):.1f}" if HUM else "-"
            lines.append(f"| {m} | {arm} | {frac}% | {','.join(map(str, got))} | {pct(X.qa(n, 'letters')):.1f} | "
                         f"{pct(X.qa(n)):.1f} | {pct(X.qa(n, 'fused')):.1f} | {pct(X.facing(n, jb)):.1f} | {hv} | {per} | "
                         f"{pct(X.bearing(n, tb)):.1f} | {' / '.join(cam)} |")
    lines.append("")
    for arm, frac in RUNS:
        a_, b_ = f"2B {arm} {frac}%", f"4B {arm} {frac}%"
        if X.have(a_) and X.have(b_):
            s = f"2B - 4B, {arm} {frac}%: QA readout {fmt(paired(X.qa(a_), X.qa(b_)))}"
            if HUM:
                s += f"; facing vs human {fmt(paired(X.facing(a_, HUM), X.facing(b_, HUM)))}"
            lines.append(s)
    am = lambda p: max(range(len(p)), key=lambda k: p[k])  # noqa: E731
    for arm in ("mlp", "aux"):
        n = f"2B {arm} 0%"
        for Rr in X.have(n):
            dx = [Rr["items"][f"dx_{i}"] for i in D if "readout_comp" in Rr["items"].get(f"dx_{i}", {})]
            if dx:
                lines.append(f"{n} seed {Rr['d']['seed']}: exact composition of its own factor heads, QA "
                             f"{100 * sum(am(x['readout_comp']) == x['answer'] for x in dx) / len(dx):.1f} (own readout "
                             f"{100 * sum(am(x['readout']) == x['answer'] for x in dx) / len(dx):.1f})")
    if HUM:
        lines += ["", "Facing argmax (nearest 45) over the human-labelled persons, per seed; human labels first:", "",
                  "human: " + ", ".join(f"{a}: {c}" for a, c in sorted(Counter(HUM.values()).items()))]
        for arm, frac in RUNS:
            for s in SEEDS:
                Rr = R.get((f"2B {arm} {frac}%", s))
                if not Rr:
                    continue
                h = Counter(round(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]) / 45) * 45 % 360 for i in HUM
                            if "face_p" in Rr["items"].get(f"dx_{i}", {}))
                lines.append(f"2B {arm} {frac}% seed {s}: " + ", ".join(f"{a}: {c}" for a, c in sorted(h.items())))
    for arm, frac in RUNS:
        Ls = [Rr["lp"] for Rr in X.have(f"2B {arm} {frac}%") if Rr.get("lp")]
        if not Ls:
            continue
        cells = []
        for tokn in ("clause", "question"):
            o = {}
            for i in persons:
                v = [float(S64.adist(S64.angle_of(L[tokn]["test"][i]), jb[i]) <= 45) for L in Ls if i in L[tokn]["test"]]
                if v:
                    o[i] = sum(v) / len(v)
            cells.append(f"{tokn} token vs JointBDOE {pct(o):.1f}%")
        lines.append(f"Linear probe, 2B {arm} {frac}%: " + "; ".join(cells))
    for arm, frac in RUNS:
        for Rr in X.have(f"2B {arm} {frac}%"):
            d = Rr["d"]
            lines.append(f"2B {arm} {frac}% seed {d['seed']}: {d.get('seconds')} s, letters loss "
                         f"{d['log'][-1].get('loss_letters', float('nan')):.3f}, clipping {100 * d.get('clip_rate', 0):.1f}%, "
                         f"readout fallbacks {d.get('fallbacks')}" +
                         (f", clause fallbacks {d.get('prefix_fallback')}" if arm == "pfx" else ""))
    out = ROOT / "results" / "validation" / "second_backbone.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    sub.add_parser("check")
    p = sub.add_parser("train")
    p.add_argument("--arm", choices=sorted({a for a, _ in RUNS}), required=True)
    p.add_argument("--frac", type=int, choices=sorted({f for _, f in RUNS}), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--labels")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "check": cmd_check, "train": cmd_train, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

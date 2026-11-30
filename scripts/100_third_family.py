"""
Step 100 (GPU, round 37): OTHER MODEL FAMILIES - does the derived-target finding hold beyond Qwen3-VL?

Why. Every trained result is on Qwen3-VL (4B, and 2B as a same-family replication). The report's central controlled
comparison, PSD-PTF vs PTF 0% (same source labels; the derived facing target is the only difference), is re-run on a
VLM of another family with nothing else changed, before any output of that model exists.

Models (each a separate family, run independently; a model that cannot be downloaded or fails a gate is skipped):
  gemma3     google/gemma-3-4b-it               (Gemma 3 language model, SigLIP vision encoder; gated on Hugging Face)
  smolvlm2   HuggingFaceTB/SmolVLM2-2.2B-Instruct (SmolLM2 language model, SigLIP vision encoder)
  internvl3  OpenGVLab/InternVL3-2B-hf          (InternViT vision encoder; Qwen2.5 language model)
Each is loaded by step 63's own load_model with only the model id and the LoRA module pattern replaced (bf16; LoRA r 16 /
alpha 32 / dropout 0.05 on the language model's attention and MLP projections; gradient checkpointing). The only other
model-specific change: the token that ends the image block (Qwen's <|vision_end|>) is mapped to the family's own
(<end_of_image> / <fake_token_around_image> / </img>), so the question-state readout is defined as in step 64; `check`
verifies on 200 training prompts that the readout position is found and is the question's last token.
Everything else is unchanged: rows (step 72's 0% rows; step 81's derived-target rows), heads, losses, recipe, item order,
option shuffles, test questions, readouts, step 75's post hook. Seeds 0 (machine A) and 1 (machine B).

Pre-registered reading (written 2026-11-30, before any output of these models; per family separately, seeds 0 / 1
averaged per item, paired percentile bootstrap, 10000 resamples, seed 0):
  G1 (primary) facing within 45 deg of the human label (step 74's 300 persons), PSD-PTF - PTF 0%:
       HIGHER if delta >= +5 and the CI's lower end > 0; NOT HIGHER if delta <= 0; otherwise INCONCLUSIVE (as step 81's S2).
  G2 QA on the 669 balanced questions, PSD-PTF - PTF 0%: NON-INFERIOR if the CI's lower end > -2 (as step 81's S3).
  Report-only: PTF 0% - bearing-only prior (facing), each run's QA and facing, facing vs JointBDOE (551), the facing
  argmax histogram (collapse?), the same contrasts on the 450 persons labelled by the author (steps 74 + 98).
  Not rescued; a missing run -> PRELIMINARY. No result of this step changes a Qwen3-VL verdict.

Usage:  python scripts/100_third_family.py fetch --model M             (server; M in FAMILIES)
        python scripts/100_third_family.py check --model M             (server, GPU; readout-position gate)
        python scripts/100_third_family.py train --model M --cond {ptf0,psdptf} --seed S [--smoke]   (GPU)
        python3 scripts/100_third_family.py report --model M           (CPU)
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

LM = r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
FAMILIES = {
    "gemma3": ("google/gemma-3-4b-it", "<end_of_image>", r".*language_model.*" + LM),
    "smolvlm2": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "<fake_token_around_image>", r".*text_model.*" + LM),
    "internvl3": ("OpenGVLab/InternVL3-2B-hf", "</img>", r".*language_model.*" + LM),
}
ROOT_OUT = ROOT / "runs" / "orient100"
OUT = ROOT_OUT
FAM = None
CONDS = {"ptf0": ("f0", "ptf"), "psdptf": ("psd", "ptf")}
SEEDS = (0, 1)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S82 = _load("s82_100", "82_second_backbone.py")
S81, S75, S74, S72, S64, S63 = S82.S81, S82.S75, S82.S74, S82.S72, S82.S64, S82.S63


def set_family(name):
    global OUT, FAM
    FAM = name
    OUT = ROOT_OUT / name


def chosen():
    return FAMILIES[FAM][0]


def cmd_fetch(args):
    from huggingface_hub import snapshot_download
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        p = snapshot_download(chosen())
    except Exception as e:  # gated or unavailable
        sys.exit(f"GATE FAILED: {chosen()} could not be downloaded: {type(e).__name__}: {str(e)[:300]}")
    json.dump({"family": FAM, "model": chosen(), "path": p}, open(OUT / "model.json", "w"), indent=1)
    print(f"model: {chosen()} ({p})")


def patch_tokenizer(tok):
    """map Qwen's end-of-image token name to this family's, for step 64 / 75's readout-position code."""
    unk = getattr(tok, "unk_token_id", None)
    vocab = tok.get_vocab()
    ve = FAMILIES[FAM][1]
    assert ve in vocab and vocab[ve] != unk, f"GATE FAILED: {ve} is not a token of {type(tok).__name__}"
    orig = tok.convert_tokens_to_ids

    def conv(t):
        return orig(ve) if t == "<|vision_end|>" else orig(t)
    tok.convert_tokens_to_ids = conv
    return ve


def loader():
    orig = S63._load
    model_id = chosen()

    def patched(name, file):
        m = orig(name, file)
        if file == "25_oracle_eval.py":
            m.DEFAULT_MODEL = model_id
            m.LORA_TARGETS = FAMILIES[FAM][2]
        return m
    S63._load = patched
    try:
        processor, model = S63.load_model()
    finally:
        S63._load = orig
    ve = patch_tokenizer(processor.tokenizer)
    cfg = getattr(model.config, "text_config", model.config)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[family] {model_id}: hidden {cfg.hidden_size}, layers {cfg.num_hidden_layers}, end-of-image token {ve}, "
          f"trainable LoRA parameters {n}", flush=True)
    assert n > 0, "GATE FAILED: no LoRA parameters (target modules did not match)"
    return processor, model


def cmd_check(args):
    from PIL import Image
    processor, model = loader()
    tok = processor.tokenizer
    bnd = S64.make_boundary(tok)
    V32 = S64._load("v32_100", "prompting.py")
    rows = [r for r in S72.frac_rows(0) if r.get("image")][:200]
    ok = bad = 0
    for r in rows:
        im = Image.open(r["image"]).convert("RGB")
        im.thumbnail((640, 640))
        text = V32.prompt({"question": r["question"], "options": r["options"]})
        x = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im},
                                                                         {"type": "text", "text": text}]}],
                                          tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        ids = x["input_ids"][0].tolist()
        b = bnd(ids, r["question"], text)
        if b is None:
            bad += 1
            if bad <= 3:
                print("no readout position:", repr(tok.decode(ids[-80:]))[:400], flush=True)
            continue
        seen = tok.decode(ids[:b + 1])
        ok += seen.rstrip().endswith(r["question"].rstrip()[-20:])
    lid = [tok.encode(L, add_special_tokens=False)[0] for L in S64.LET]
    print(f"check: readout position found {len(rows) - bad} of {len(rows)}, ends the question {ok}; letter ids {lid}")
    assert bad == 0 and ok == len(rows), "GATE FAILED: readout position"
    assert len(set(lid)) == len(lid), "GATE FAILED: letter tokens"
    print("check ok")


def make_post(cond):
    p = S75.make_post(0) if cond == "ptf0" else S81.make_post("psd-ptf")

    def post(ctx):
        out = p(ctx)
        adir = Path(out["adapter"])
        json.dump({"step": 100, "family": FAM, "model": chosen(), "cond": cond, "seed": ctx["seed"], "smoke": ctx["smoke"]},
                  open(adir / "config100.json", "w"), indent=1)
        out["model"] = chosen()
        return out
    return post


def cmd_train(args):
    S72.gate_data()
    S75.load_probes()
    sub, arm = CONDS[args.cond]
    S64.OUT = OUT / sub
    if args.cond == "ptf0":
        S64.train_rows = lambda smoke=False: S72.frac_rows(0, smoke)
    else:
        S64.train_rows = lambda smoke=False: S81.rows_of("psd-ptf", smoke)
    S64.cmd_train(argparse.Namespace(arm=arm, seed=args.seed, smoke=args.smoke, lr=1e-4, grad_accum=4,
                                     post=make_post(args.cond)), loader=loader)


def cmd_report(args):
    meta = json.load(open(OUT / "model.json"))
    vs, P = S74.context()
    PR = S75.load_probes()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    run = S75._run
    R = {}
    for cond, (sub, arm) in CONDS.items():
        for s in SEEDS:
            R[(cond, s)] = run(OUT / sub / f"train_{arm}" / f"s{s}_{arm}.json")
    miss = [k for k, v in R.items() if v is None]
    X = S81.Runs({k: v for k, v in R.items() if v is not None}, persons, D)
    lab, HUM = S81.human_labels(None, P)
    pct, fmt, paired = S81.pct, S81.fmt, S81.paired
    lines = [f"# Step 100: another model family, {meta['model']} (round 37)", ""]
    if miss:
        lines += [f"PRELIMINARY / INCOMPLETE: missing {miss}", ""]
        (ROOT / "results" / "validation" / f"family_{FAM}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    fa, fb = X.facing("psdptf", HUM), X.facing("ptf0", HUM)
    r1 = paired(fa, fb)
    v1 = "HIGHER" if (r1[0] >= 5 and r1[1] > 0) else ("NOT HIGHER" if r1[0] <= 0 else "INCONCLUSIVE")
    qa, qb = X.qa("psdptf"), X.qa("ptf0")
    r2 = paired(qa, qb)
    v2 = "NON-INFERIOR" if r2[1] > -2 else "NOT NON-INFERIOR"
    bstar = S81.body_blind_star(P, HUM)
    lines += [f"G1 (primary) facing vs human (300), PSD-PTF - PTF 0%: {fmt(r1)} -> {v1}",
              f"G2 QA (669), PSD-PTF - PTF 0%: {fmt(r2)} -> {v2}", "",
              f"Report-only: PTF 0% - B* ('{bstar[0]}', {pct(bstar[1]):.1f}%): {fmt(paired(fb, bstar[1]))}", "",
              "| run | QA (%) | facing vs human (%) |", "|---|---|---|"]
    for cond in CONDS:
        lines.append(f"| {cond} | {pct(X.qa(cond)):.1f} | {pct(X.facing(cond, HUM)):.1f} |")
    (ROOT / "results" / "validation" / f"family_{FAM}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("fetch", "check", "report"):
        sub.add_parser(c).add_argument("--model", choices=list(FAMILIES), required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=list(FAMILIES), required=True)
    t.add_argument("--cond", choices=list(CONDS), required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    set_family(a.model)
    {"fetch": cmd_fetch, "check": cmd_check, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

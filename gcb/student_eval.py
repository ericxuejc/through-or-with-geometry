"""
Evaluation items for the student models (debiased and original ViewSpatial-Bench P-Rel) and model loading.
"""

import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S60 = _load("s60_63", "60_training_data.py")
D8 = S60.D8


# --------------------------------------------------------------------------------------------------------- data


def test_items():
    return [it for it in S60.test_items() if not it["task"].startswith("h6_")]


def implied(geo, options):
    """the option nearest to the direction of a geometry (None if not parseable or not a direction question)."""
    if geo is None or not all(o in D8 for o in options):
        return None
    th = math.degrees(math.atan2(geo[0], geo[1])) % 360
    return S60.S58.nearest_option(th, options)


# -------------------------------------------------------------------------------------------------------- model
def load_model():
    """step 53's model setup (Qwen3-VL-4B, bf16, LoRA r 16 / alpha 32 / dropout 0.05 on the language model)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    O25 = _load("o25_63", "backbone.py")
    processor = AutoProcessor.from_pretrained(O25.DEFAULT_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(O25.DEFAULT_MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=O25.LORA_TARGETS, bias="none"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return processor, model

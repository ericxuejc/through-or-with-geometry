"""
Loading of Qwen3-VL with its processor and, optionally, a trained LoRA adapter.
"""

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------------------------------------------------------------- run
def load_model(adapter):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    O = _load("o25", "backbone.py")
    processor = AutoProcessor.from_pretrained(O.DEFAULT_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(O.DEFAULT_MODEL, dtype=torch.bfloat16, device_map="cuda")
    if adapter != "none":
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                 target_modules=O.LORA_TARGETS, bias="none"))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        set_peft_model_state_dict(model, load_file(str(ROOT / "runs" / adapter / "best_adapter" /
                                                       "adapter_model.safetensors")))
    model.eval()
    return processor, model

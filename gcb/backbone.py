"""
Backbone configuration: the default Qwen3-VL checkpoint and the LoRA target modules.
"""

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"

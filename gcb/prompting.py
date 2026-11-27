"""
Question prompts for the VLM.
"""

LETTERS = "ABCDEF"


def prompt(it):
    opts = "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(it["options"]))
    return f"{it['question']}\n{opts}\nAnswer with the option's letter from the given choices directly."

"""
Repository root and JSONL helpers.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

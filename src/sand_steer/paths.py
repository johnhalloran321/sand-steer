"""Where runs live. Nothing is written outside the work directory (default: $SAND_STEER_HOME, else
$XDG_DATA_HOME/sand-steer, else ~/.local/share/sand-steer). The vendored stage drivers use paths RELATIVE to their
working directory (outputs/<stage>/..., data/think/...); every driver process runs with cwd = the work directory."""
from __future__ import annotations

import os
from typing import Optional


def work_dir(arg: Optional[str] = None) -> str:
    d = arg or os.environ.get("SAND_STEER_HOME")
    if not d:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
        d = os.path.join(base, "sand-steer")
    d = os.path.abspath(os.path.expanduser(d))
    os.makedirs(d, exist_ok=True)
    return d


DATA_REL = os.path.join("data", "think")
GSM8K_TRAIN = os.path.join(DATA_REL, "gsm8k", "train.jsonl")
GSM8K_TEST = os.path.join(DATA_REL, "gsm8k", "test.jsonl")
MATH500_TEST = os.path.join(DATA_REL, "math500", "test.jsonl")
MATH_TRAIN = os.path.join(DATA_REL, "math", "train.jsonl")
OUT = "outputs"
ARTIFACTS = "artifacts"


def stage_out(stage: str) -> str:
    return os.path.join(OUT, stage)

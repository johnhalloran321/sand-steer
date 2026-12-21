"""Shared CPU test helpers for stage onpolicy_v: onpolicy_edit's / ridge_edit's tiny random-weight Qwen3 on MLX's CPU
device (4 query heads, 2 KV heads, head_dim 8: the real model's GQA layout) and its fake pair. No real weights."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in (os.path.join(ROOT, "tests", "onpolicy_edit"), os.path.join(ROOT, "tests", "ridge_edit"),
          os.path.join(ROOT, "scripts", "think_edit"), os.path.join(ROOT, "scripts", "think")):
    if p not in sys.path:
        sys.path.insert(0, p)

from op_helpers import mx, tiny, rows_for, write_jlens  # noqa: E402,F401


def want_all(rows):
    want = {q: np.arange(rows[q].n) for q in range(len(rows))}
    slot, n = {}, 0
    for q in range(len(rows)):
        for j in range(rows[q].n):
            slot[(q, j)] = n
            n += 1
    return want, slot, n

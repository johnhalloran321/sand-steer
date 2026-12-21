"""Shared CPU test helpers for stage onpolicy_edit: ridge_edit's tiny random-weight Qwen3 on MLX's CPU device and its
fake think_steer pair (tests/ridge_edit), plus a tiny J-lens file. No real weights are ever loaded."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in (os.path.join(ROOT, "tests", "ridge_edit"), os.path.join(ROOT, "scripts", "think_edit"),
          os.path.join(ROOT, "scripts", "think")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ridge_helpers import mx, tiny, full_states, rows_for  # noqa: E402,F401


def write_jlens(path: str, nl: int, d: int, seed: int = 0, noise: float = 0.0) -> str:
    """A tiny 'J-lens' npz in think_edit's converted format (L<l> arrays (d, d) + meta): identity (+ noise)."""
    rng = np.random.default_rng(seed)
    arrs = {f"L{l}": (np.eye(d) + noise * rng.standard_normal((d, d))).astype(np.float32) for l in range(nl)}
    np.savez(path, meta=np.array(json.dumps(dict(test=True))), **arrs)
    return path

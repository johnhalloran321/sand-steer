"""Paths for the decode_speed CPU tests: this tree's scripts/decode_speed first, then the live repo's engine modules and
the sand_models tiny-model fixtures (tests/sand_models/_tiny.py: tiny random Qwen3 / Qwen3.5, MLX default device CPU).
Nothing here loads a real model."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
LIVE = os.environ.get("SANDM_REPO", os.environ["SAND_TEST_ROOT"])
if not os.environ.get("DS_GATE_LOG"):        # rev 14: launcher runs from this tree never write tree/logs/stage_gate.log
    import tempfile
    os.environ["DS_GATE_LOG"] = os.path.join(tempfile.mkdtemp(prefix="ds_gate_log_"), "stage_gate.log")
sys.path.insert(0, os.path.join(ROOT, "scripts", "decode_speed"))
for _r in (ROOT, LIVE):
    _d = os.path.join(_r, "tests", "sand_models")
    if os.path.exists(os.path.join(_d, "_tiny.py")):
        if _d not in sys.path:
            sys.path.append(_d)
        break

import _tiny as TT            # noqa: E402,F401  (sets the engine paths, MLX default device = CPU, cache limit)
from _tiny import mx          # noqa: E402,F401

mx.set_default_device(mx.cpu)

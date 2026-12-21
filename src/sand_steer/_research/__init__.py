"""Vendored research code of the SAND paper (verbatim; see README "The _research tree").

The tree keeps the research repository's layout (``scripts/<stage>/*.py`` and ``src/steering/``) because the stage
drivers locate each other through ``sys.path`` entries relative to their own files and hash their own source files
into resume keys. :func:`activate` puts those directories on ``sys.path``; it is called only by this package's CLI
processes and tests, never at ``import sand_steer`` time.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STAGE_DIRS = ("think", "think_edit", "think_followups", "qk_backprop", "branch_compare", "sand_models",
              "sand_math500", "sand_math500_models", "qwen35_gdn", "decode_speed", "loopfix_08b")


def paths():
    out = [os.path.join(ROOT, "scripts", d) for d in STAGE_DIRS]
    out.append(os.path.join(ROOT, "src"))
    return [p for p in out if os.path.isdir(p)]


def activate() -> str:
    """Put the vendored directories on sys.path (idempotent); returns ROOT."""
    for p in reversed(paths()):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("SANDM_REPO", ROOT)
    return ROOT

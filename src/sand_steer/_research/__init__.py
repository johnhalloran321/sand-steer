"""Vendored research code of the SAND paper (verbatim; see README "The _research tree").

The tree keeps the research repository's layout (``scripts/<stage>/*.py`` and ``src/steering/``) because the stage
drivers locate each other through ``sys.path`` entries relative to their own files and hash their own source files
into resume keys. :func:`activate` puts those directories on ``sys.path``; it is called only by this package's CLI
processes and tests, never at ``import sand_steer`` time.

The loop-vector stage (``sand-loopvec``) adds four stage directories (LOOPVEC_STAGE_DIRS) and runs on later revisions
of seven shared modules than the paper's runs (loopfix_08b's loopfix / lf_nudge / lf_plan, sand_models' sand_models /
sm_core, branch_compare's bc_core, qwen35_gdn's q35_core). Those live in ``loopvec_stack/scripts/<stage>/``, never on
the paper's path, next to unchanged copies of the sand_models files that sand_models.py reads or hashes from its own
directory (sm_mlx, sm_memguard, sm_park) or that put their own directory first on sys.path (sm_loopfix, sm_q35).
:func:`activate_loopvec` puts them in FRONT of the paper tree for loopvec processes only, and
:func:`check_loopvec_modules` verifies after import that every such module came from there.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STAGE_DIRS = ("think", "think_edit", "think_followups", "qk_backprop", "branch_compare", "sand_models",
              "sand_math500", "sand_math500_models", "qwen35_gdn", "decode_speed", "loopfix_08b")


LOOPVEC_STAGE_DIRS = ("loopvec_08b", "math500_08b", "m08_32k", "dart_budget")
LOOPVEC_STACK = os.path.join(ROOT, "loopvec_stack")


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


def loopvec_stack_modules():
    """{module name: file} of the later-revision modules the loop-vector stage runs on."""
    out = {}
    base = os.path.join(LOOPVEC_STACK, "scripts")
    for d in sorted(os.listdir(base)) if os.path.isdir(base) else ():
        for f in sorted(os.listdir(os.path.join(base, d))):
            if f.endswith(".py"):
                out[f[:-3]] = os.path.join(base, d, f)
    return out


def activate_loopvec() -> str:
    """activate(), then the loop-vector stage directories and its stack in front of the paper tree (idempotent)."""
    activate()
    base = os.path.join(LOOPVEC_STACK, "scripts")
    front = [os.path.join(base, d) for d in sorted(os.listdir(base))]
    front += [os.path.join(ROOT, "scripts", d) for d in LOOPVEC_STAGE_DIRS]
    for p in reversed(front):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return ROOT


def check_loopvec_modules() -> None:
    """Fail if a stack module was imported from the paper tree (a sys.path insert ahead of the stack)."""
    bad = []
    for name, f in loopvec_stack_modules().items():
        m = sys.modules.get(name)
        got = getattr(m, "__file__", None)
        if m is not None and (got is None or os.path.realpath(got) != os.path.realpath(f)):
            bad.append(f"{name}: {got}")
    if bad:
        raise SystemExit("LOOPVEC_FAIL stack modules imported from the paper tree: " + "; ".join(bad))

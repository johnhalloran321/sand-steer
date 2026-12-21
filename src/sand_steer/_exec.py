"""`python -m sand_steer._exec <module>[:function] [argv...]`: run one vendored research driver's main(argv) (or the
named function of a package module, e.g. sand_steer.qwen35:loopfix_step) in this process, with the vendored tree on
sys.path and the package's model registry applied (env SAND_STEER_MODEL / SAND_STEER_REPO). One driver step per
process, as the research queues ran them (one model load each)."""
from __future__ import annotations

import importlib
import os
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python -m sand_steer._exec <module>[:function] [args...]", file=sys.stderr)
        return 2
    from sand_steer import _research
    _research.activate()
    name = os.environ.get("SAND_STEER_MODEL")
    if name:
        from sand_steer import registry
        registry.patch_research_registries(name, os.environ.get("SAND_STEER_REPO") or None)
    modname, _, fn = sys.argv[1].partition(":")
    mod = importlib.import_module(modname)
    argv = sys.argv[2:]
    try:
        rc = getattr(mod, fn or "main")(argv)
    except SystemExit as e:              # the drivers fail loudly with SystemExit("<STAGE>_FAIL ...")
        if e.code in (None, 0):
            return 0
        print(str(e.code), file=sys.stderr, flush=True)
        return e.code if isinstance(e.code, int) else 1
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())

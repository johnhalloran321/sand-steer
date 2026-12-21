"""Shared setup of the loopfix_08b CPU tests: the vendored research tree (the conftest's overlay root, SAND_TEST_ROOT)
on sys.path, MLX pinned to the CPU. The research tests named per-revision patch trees (PATCH/tree_4x); here every
revision resolves to the one shipped copy of the code, so PATCH is a directory that holds no such tree."""
import os
import sys

ROOT = os.environ["SAND_TEST_ROOT"]
PATCH = os.path.join(ROOT, "tests", "loopfix_08b")
TREE = ROOT
LIVE = ROOT
os.environ.setdefault("SANDM_REPO", LIVE)
os.environ.setdefault("LF_NO_YIELD", "1")
for p in ("scripts/loopfix_08b", "scripts/sand_models"):
    sys.path.insert(0, os.path.join(ROOT, p))
for p in ("scripts/think_edit", "scripts/sand_models", "scripts/think", "scripts/branch_compare",
          "scripts/decode_speed", "scripts/qwen35_gdn", "src"):
    if os.path.join(ROOT, p) not in sys.path:
        sys.path.append(os.path.join(ROOT, p))


def mx_cpu():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    return mx

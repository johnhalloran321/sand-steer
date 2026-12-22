"""Shared setup of the loopvec_08b CPU tests. Each test file runs as its own process (test_run_lv_files.py), because
the loop-vector stage runs on its own stack (``_research.activate_loopvec``), which must not leak into the paper
tests' process. The research tests ran from the research repository's root, which held both the code and the stored
data; here the code root is the vendored tree and the data come from a work directory (``SAND_LOOPVEC_WORK``: data/think
from sand-data and, for the tests that read them, the stored rows of loopfix_08b / math500_08b). A test that needs a
missing input is skipped with the reason. Nothing here loads a real model; MLX is pinned to the CPU."""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
GH = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
_src = os.path.join(GH, "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
from sand_steer import _research, qwen35 as Q  # noqa: E402

ROOT = _research.ROOT                              # the vendored tree: code root of every stage
TREE = ROOT                                        # (research: the patch tree; one copy is shipped)
LIVE = ROOT                                        # (research: the live repository's code)
STACK = _research.LOOPVEC_STACK
PATCH = HERE
WORK = os.environ.get("SAND_LOOPVEC_WORK") or None
for _k in ("LV_REPO", "M32_REPO", "M08_REPO", "Q35_REPO", "SMM_REPO", "SMATH_REPO", "SANDM_REPO"):
    os.environ[_k] = ROOT
os.environ.setdefault("LF_NO_YIELD", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
_research.activate_loopvec()
for _d in ("tests/research/decode_speed", "tests/research/qwen35_gdn"):
    _p = os.path.join(GH, _d)
    if _p not in sys.path:
        sys.path.append(_p)
_SKIP_ALL = None


def chdir_live():
    """cwd = the work directory (relative data paths as the stage runs them; tests write only under temp dirs), or an
    empty temp dir when there is none. With data, the work dir gets the stage's prepared state (loopvec_prepare: the
    MATH-500 id file under data/think/math500/, math500_08b's --ids-file default, sm_loopfix.ROOT)."""
    global _SKIP_ALL
    if WORK and os.path.isdir(WORK):
        os.chdir(WORK)
        try:
            Q.loopvec_prepare()
        except SystemExit as e:
            _SKIP_ALL = f"work directory not prepared: {e}"
    else:
        os.chdir(tempfile.mkdtemp(prefix="lv_nowork_"))
        _SKIP_ALL = "needs SAND_LOOPVEC_WORK: a work directory with data/think (sand-data) and the stored rows"


def need_work(tc, *rel) -> None:
    """Skip unless the work directory is set and holds every relative path in `rel`."""
    if _SKIP_ALL:
        raise unittest.SkipTest(_SKIP_ALL)
    miss = [r for r in rel if not os.path.exists(r)]
    if miss:
        raise unittest.SkipTest(f"needs {', '.join(miss)} in the work directory")


def need_state(tc, S, D=None) -> None:
    """Skip unless the work directory holds what the test reads under THIS code's keys: math500_08b's prompt table
    (else the tokenizer would load: > 500 MB) and, with D, its stored 16k edited thinking-on rows. Rows stored by
    another revision of the code (other keys) are never read."""
    need_work(tc, S._table_path()[0])
    if D is not None:
        import loopvec as LV
        if LV.M08S.read_pass(S, D["eon"])[0] is None:
            raise unittest.SkipTest("needs math500_08b's 16k edited thinking-on rows stored by this code in the work "
                                    "directory")


def ids_file() -> str:
    return os.path.join(os.getcwd(), Q.LOOPVEC_IDS_REL)


def rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # macOS: bytes


def need_env(tc) -> None:
    """Tests that import the engine stack need mlx, mlx_vlm and transformers; without them the file is skipped."""
    import importlib.util
    miss = [m for m in ("mlx", "mlx_vlm", "transformers") if importlib.util.find_spec(m) is None]
    if miss:
        raise unittest.SkipTest(f"needs {', '.join(miss)} (pip install 'sand-steer[mlx]')")


def mlx_cpu():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(0)
    return mx

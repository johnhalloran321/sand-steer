"""Import, entry points registered and resolvable, vendored tree covered by package-data, import has no side effects."""
import glob
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GH = os.path.dirname(HERE)


def _pyproject():
    try:
        import tomllib
    except ImportError:          # Python 3.10
        import tomli as tomllib
    with open(os.path.join(GH, "pyproject.toml"), "rb") as f:
        return tomllib.load(f)


def test_import_has_no_side_effects():
    before = list(sys.path)
    import sand_steer
    assert sand_steer.__version__
    assert sys.path == before and "think_steer" not in sys.modules


def test_entry_points_resolve():
    eps = _pyproject()["project"]["scripts"]
    assert {"sand-train", "sand-validate", "sand-test", "sand-eval-math500", "sand-chat", "sand-data",
            "sand-jlens", "sand-methods", "sand-speed", "sand-loopfix", "sand-loopvec", "sand-paged35"} <= set(eps)
    for name, target in eps.items():
        mod, fn = target.split(":")
        assert callable(getattr(importlib.import_module(mod), fn)), name


def test_license_and_name():
    p = _pyproject()["project"]
    assert p["license"] == "EPL-2.0" and p["name"] == "sand-steer"
    assert p["authors"] == [{"name": "John T. Halloran", "email": "halloj3@uw.edu"}]
    assert open(os.path.join(GH, "LICENSE")).read().startswith("Eclipse Public License - v 2.0")


def test_package_data_covers_vendored_tree():
    pats = _pyproject()["tool"]["setuptools"]["package-data"]["sand_steer"]
    base = os.path.join(GH, "src", "sand_steer")
    covered = set()
    for p in pats:
        covered |= set(glob.glob(os.path.join(base, p)))
    files = set(glob.glob(os.path.join(base, "_research", "**", "*.py"), recursive=True))
    files.discard(os.path.join(base, "_research", "__init__.py"))
    assert files and files <= covered
    assert set(glob.glob(os.path.join(base, "splits", "*.json"))) <= covered   # the paper's GSM8K split
    assert os.path.exists(os.path.join(base, "splits", "gsm8k.json"))


def test_vendored_modules_import_without_data(tmp_path, monkeypatch):
    """No vendored module reads data / outputs files at import time (cwd = an empty dir)."""
    import builtins
    from sand_steer import _research
    _research.activate()
    monkeypatch.chdir(tmp_path)
    opened = []
    real = builtins.open

    def spy(f, *a, **k):
        opened.append(str(f))
        return real(f, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    for p in sorted(glob.glob(os.path.join(_research.ROOT, "scripts", "*", "*.py"))):
        if os.path.basename(os.path.dirname(p)) in _research.LOOPVEC_STAGE_DIRS:
            continue                    # the loop-vector stage runs on its own stack: next test, own process
        importlib.import_module(os.path.basename(p)[:-3])
    bad = [f for f in opened if not os.path.isabs(f) or f.startswith(str(tmp_path))]
    assert not bad, bad


def test_loopvec_modules_import_without_data(tmp_path):
    """The loop-vector stage's modules and its stack import (in a fresh process, as sand-loopvec runs them) without
    reading data / outputs files, and every stack module comes from loopvec_stack/ (not from the paper tree)."""
    import subprocess
    code = (
        "import builtins, glob, importlib, os, sys\n"
        "from sand_steer import _research\n"
        "_research.activate_loopvec()\n"
        "opened = []\n"
        "real = builtins.open\n"
        "def spy(f, *a, **k):\n"
        "    opened.append(str(f))\n"
        "    return real(f, *a, **k)\n"
        "builtins.open = spy\n"
        "names = sorted(_research.loopvec_stack_modules())\n"
        "for d in _research.LOOPVEC_STAGE_DIRS:\n"
        "    names += sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(_research.ROOT, 'scripts', d, '*.py')))\n"
        "for n in names:\n"
        "    importlib.import_module(n)\n"
        "_research.check_loopvec_modules()\n"
        "bad = [f for f in opened if not os.path.isabs(f) or f.startswith(os.getcwd())]\n"
        "assert not bad, bad\n"
        "print('LOOPVEC_IMPORTS_OK', len(names))\n")
    env = dict(os.environ, PYTHONPATH=os.path.join(GH, "src"), PYTHONDONTWRITEBYTECODE="1")
    env.pop("SANDM_REPO", None)
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "LOOPVEC_IMPORTS_OK" in r.stdout, r.stderr[-2000:]


def test_research_skip_list_names_real_tests():
    """Every explicitly skipped research test exists (a stale id would hide nothing but signals drift)."""
    import re
    src = open(os.path.join(HERE, "research", "conftest.py")).read()
    ids = re.findall(r'"([a-z_0-9]+/test_[a-z_0-9]+\.py)::(test_[A-Za-z_0-9]+)"', src)
    assert len(ids) == 39
    for f, name in ids:
        assert f"def {name}(" in open(os.path.join(HERE, "research", f)).read(), (f, name)

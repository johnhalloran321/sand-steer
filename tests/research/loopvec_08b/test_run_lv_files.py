"""Runs each loopvec_08b research test file (unittest, CPU, no real model) in its own process, as the research
repository ran them, and checks it passed and stayed small (peak RSS about 500 MB at most). A file whose every test skipped
(no work directory, no MLX stack, research scaffolding) is reported as skipped with its reasons.
Set SAND_LOOPVEC_WORK to a work directory with data/think (sand-data) and the stored rows to run the data tests.
The dryrun / keys / prompt_limit / smoke_r4 files read math500_08b's prompt table and 16k rows under THIS code's keys,
so they run only on a work directory whose math500_08b stage was run with this package (`sand-loopvec --stage
math500_08b`); the research run's stores carry the research dcode and are skipped, not read."""
import glob
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "test_lv_*.py")))
BOOT = ("import runpy, sys, unittest\n"
        "sys.argv = [sys.argv[1], '-v']\n"
        "try:\n"
        "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "except unittest.SkipTest as e:\n"
        "    print(f'LV_FILE_SKIP {e}')\n")


@pytest.mark.parametrize("name", FILES)
def test_lv_file(name):
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-c", BOOT, os.path.join(HERE, name)], cwd=HERE, env=env,
                       capture_output=True, text=True, timeout=1800)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-4000:]
    m = re.search(r"LV_FILE_SKIP (.*)", out)
    if m:
        pytest.skip(m.group(1))
    rss = re.findall(r"RSS_MB (\d+)", out)
    assert rss and int(rss[-1]) <= 550, out[-2000:]                # ~500 MB per process (dry run peaks ~410-510)
    ran = re.search(r"Ran (\d+) tests?", out)
    sk = re.search(r"OK \(skipped=(\d+)\)", out)
    if ran and sk and int(sk.group(1)) >= int(ran.group(1)):
        reasons = sorted(set(re.findall(r"skipped '([^']*)'", out)))
        pytest.skip("; ".join(reasons) or "all skipped")

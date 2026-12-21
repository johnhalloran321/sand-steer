"""Run vendored research driver steps, each in its own Python process with cwd = the work directory."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from typing import Optional, Sequence


def run(module: str, argv: Sequence[str], work: str, model: Optional[str] = None, repo: Optional[str] = None,
        dry_run: bool = False, log=print) -> int:
    env = dict(os.environ)
    if model:
        env["SAND_STEER_MODEL"] = model
    if repo:
        env["SAND_STEER_REPO"] = repo
    cmd = [sys.executable, "-m", "sand_steer._exec", module] + [str(x) for x in argv]
    log(f"SAND_STEP cwd={work} {' '.join(shlex.quote(c) for c in cmd[2:])}")
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=work, env=env)

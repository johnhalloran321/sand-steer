"""onpolicy_v LP / QP solves off the model process (rev 7, research/speedups.md rank 1): overlap the vlp chains' solves
with GPU verify forwards, several chains at a time, byte-identical to the serial path.

* `solve_inputs` is THE solve of a vlp chain step, used by BOTH the in-process serial path (--opv-lp-workers 0) and the
  worker: it builds the joint rows with te_onpolicy.joint_rows from the captured key bits, the per-block multipliers
  cc and the row indices (exactly the serial code's call), then runs te_lp_pool.solve_lp_job (L1: Barry / ours) or
  te_opv.qp_l2 (L2). Inputs reach a worker as exact .npy copies (content-addressed, written once per arm for the key
  bits, once per (chain, iteration) for cc), so a worker's result is byte-identical to the serial one (CPU test).
* Workers are `python -I te_opv_pool.py JOB.json` processes importing numpy / te_core / te_onpolicy / te_opv /
  te_lp_pool only (never MLX, never the model); `Pool` is think_edit's te_lp_pool.LPPool (FIFO thread pool, atomic
  result files, loud failure, overlap accounting) pointed at this worker script.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import te_lp_pool as LPP      # noqa: E402  (numpy / scipy / te_core only)
import te_onpolicy as OP      # noqa: E402  (numpy / te_core only)
import te_opv as OV           # noqa: E402  (numpy only)


def solve_inputs(key: dict, A: Sequence[np.ndarray], cc: Sequence[np.ndarray], di: np.ndarray, gi: np.ndarray,
                 delta: float, eps: float, C_: float, prefilter: int, k, tl: float, scale, pdhg: dict, lam: float,
                 x0=None, y0=None, return_state: bool = False):
    """One chain step's solve from its inputs (see the module docstring). -> (v or None, info). x0 / y0 /
    return_state: the L2 warm start (mlx_lp rev 2; in-process only, never through a worker job)."""
    var = key["variant"]
    dt = np.float32 if var in ("barry", "l2") else np.float64
    Ad = OP.joint_rows(cc, A, di, dt)
    Ag = OP.joint_rows(cc, A, gi, dt)
    if var == "l2":
        return OV.qp_l2(Ad, Ag, delta, eps, C_, lam, key["v_max_x_delta"] * delta, pdhg["iters"], pdhg["tol"],
                        pdhg["omega"], backend=pdhg.get("backend", "numpy"), x0=x0, y0=y0,
                        return_state=return_state)
    return LPP.solve_lp_job(key, Ad, Ag, delta, eps, C_, prefilter, k, tl, scale, pdhg)


def run_job_file(job_path: str) -> dict:
    job = json.load(open(job_path))
    t0 = time.time()
    A = [np.load(p, mmap_mode="r") for p in job["A"]]
    cc = list(np.load(job["cc"]))
    di, gi = np.load(job["di"]), np.load(job["gi"])
    scale = np.load(job["scale"]) if job.get("scale") else None
    v, info = solve_inputs(job["key"], A, cc, di, gi, job["delta"], job["eps"], job["C"], job["prefilter"], job["k"],
                           job["tl"], scale, job["pdhg"], job["lam"])
    LPP.save_npz(job["out"], v, info)
    res = dict(ok=True, out=job["out"], wall_s=round(time.time() - t0, 3), pid=os.getpid(),
               mlx_imported=any(m == "mlx" or m.startswith("mlx.") or m.startswith("mlx_") for m in sys.modules))
    with open(job_path + ".result.json", "w") as f:
        json.dump(res, f)
    return res


class Pool(LPP.LPPool):
    """te_lp_pool.LPPool running this module's worker."""

    def _run(self, job_path: str, out: str) -> dict:
        p = subprocess.run([self.python, "-I", os.path.join(HERE, "te_opv_pool.py"), job_path], env=self.env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        rp = job_path + ".result.json"
        if p.returncode != 0 or not os.path.exists(rp) or not os.path.exists(out):
            raise RuntimeError(f"THINK_EDIT_FAIL lp-worker rc={p.returncode} job={job_path} out={out}: "
                               f"{(p.stdout or '')[-2000:]}")
        return json.load(open(rp))


def workers_for(n: int, rows: int, cols: int, n_ext: int, cap_gb: float) -> int:
    """Concurrent workers under the host-RAM cap: each holds its joint rows + PDHG copies (rows x cols x 16 B) and, at
    worst, the key bits it maps (n_ext x cols x 2 B). 0 = the serial in-process path (also when one job alone exceeds
    the cap: in the pool its rows would stay resident during the parent's GPU verify forwards)."""
    per = (int(rows) * int(cols) * 16 + int(n_ext) * int(cols) * 2) / 2 ** 30
    if n <= 0 or per > cap_gb:              # rev-7 review S1: a job above the cap runs SERIALLY (rows freed before
        return 0                            # the GPU verify), never as an uncapped worker
    return min(int(n), int(cap_gb // per)) if per > 0 else int(n)


if __name__ == "__main__":
    run_job_file(sys.argv[1])

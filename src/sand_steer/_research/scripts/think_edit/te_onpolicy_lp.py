"""onpolicy_edit jlp: joint J-lens LP solves in CPU worker processes (stage onpolicy_edit_speed; README
research-notes/patches/onpolicy_edit_speed/README.md). Exact: same solve, same inputs, same cache files.

* The worker builds the joint LP rows with THE function the model process uses (`te_onpolicy.joint_rows`, block-wise
  float64 c x float32 a, written into the variant's dtype) from exact copies of the model process's inputs: the bf16
  bits of the LP rows (A_l[rows], rows = div then agree, as .npy uint16) and the chain's current coefficients
  (c_l[rows], float64 .npy). Indexing a row subset first and then rows 0..n-1 yields the same elements as indexing the
  full arrays at those rows, so Ad / Ag are bit-identical. It then calls `te_lp_pool.solve_lp_job` (the solve the
  serial path calls) and `te_lp_pool.save_npz` to the cache path the serial path would write (same key, same name).
* Workers are `python -I te_onpolicy_lp.py JOB.json` processes: numpy / scipy / te_core / te_onpolicy only (never MLX,
  never the model). `JointPool` is think_edit's `te_lp_pool.LPPool` (FIFO thread pool, at most n processes, loud
  THINK_EDIT_FAIL on a failed worker, worker vs exposed seconds) pointed at this script; te_lp_pool.py is unchanged.
* The bits are freed before the solve, so a worker's peak is the joint rows plus PDHG's stacked copy
  (`worker_gb`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import te_lp_pool as LPP    # noqa: E402  (numpy / scipy / te_core only)
import te_onpolicy as OP    # noqa: E402  (numpy / te_core only)

WORKER_OVERHEAD_GB = 0.35       # interpreter + numpy / scipy + stage-2 / HiGHS working set, per worker


def worker_gb(n_rows: int, n_cols: int, variant: str) -> float:
    """Upper estimate of one worker's peak host memory (GB). barry: float32 rows (Ad + Ag, 4 B) + PDHG's stacked K_
    (4 B) + the -Ad temporary of te_core.pdhg's np.concatenate([-Ad, Aa]) (<= 4 B; 2 B at the default 1000 / 1000
    rows), budgeted as 12 B / element; the bits (2 B / element) are freed before the solve. ours: float64 rows (8 B)
    + the prefilter / HiGHS working copies (budgeted as another 8 B)."""
    per = 12.0 if variant == "barry" else 16.0
    return n_rows * n_cols * per / 2 ** 30 + WORKER_OVERHEAD_GB


def run_joint_job(job_path: str) -> dict:
    """Worker body: rebuild the joint rows from the exact inputs, solve with solve_lp_job, save the cache file."""
    job = json.load(open(job_path))
    t0 = time.time()
    A = [np.load(p) for p in job["bits"]]                  # uint16 bf16 bits, rows = div (n_div) then agree
    cc = np.load(job["cc"])                                # (n_layers, rows) float64, the chain's current c_l[rows]
    n_div, n = int(job["n_div"]), int(A[0].shape[0])
    dt = np.dtype(job["dtype"])
    Ad = OP.joint_rows(list(cc), A, np.arange(n_div), dt)
    Ag = OP.joint_rows(list(cc), A, np.arange(n_div, n), dt)
    del A, cc
    scale = np.load(job["scale"]) if job.get("scale") else None
    v, info = LPP.solve_lp_job(job["key"], Ad, Ag, job["delta"], job["eps"], job["C"], job["prefilter"], job["k"],
                               job["tl"], scale, job.get("pdhg"))
    del Ad, Ag
    LPP.save_npz(job["out"], v, info)
    res = dict(ok=True, out=job["out"], wall_s=round(time.time() - t0, 3), pid=os.getpid(),
               mlx_imported=any(m == "mlx" or m.startswith("mlx.") or m.startswith("mlx_") for m in sys.modules))
    with open(job_path + ".result.json", "w") as f:
        json.dump(res, f)
    return res


class JointPool(LPP.LPPool):
    """think_edit's LPPool, running this module's worker (te_lp_pool.py itself is not touched). Rev 2 (audit S1/S2):
    workers are Popen children that `terminate_all()` stops on failure (the model process does not sit on its memory
    waiting for in-flight solves), and a worker killed by a signal (jetsam / OOM: rc < 0) reports MEM_ABORT, which the
    queue's OOM_RE matches, so its serial retry (--op-jlp-pool 0) runs."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.procs = set()
        self.lock = threading.Lock()
        self.stopping = False

    def _run(self, job_path: str, out: str) -> dict:
        with self.lock:
            if self.stopping:
                raise RuntimeError(f"THINK_EDIT_FAIL lp-worker cancelled job={job_path}")
            p = subprocess.Popen([self.python, "-I", os.path.join(HERE, "te_onpolicy_lp.py"), job_path], env=self.env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.procs.add(p)
        try:
            txt, _ = p.communicate()
        finally:
            with self.lock:
                self.procs.discard(p)
        rp = job_path + ".result.json"
        if p.returncode != 0 or not os.path.exists(rp) or not os.path.exists(out):
            mem = (f" MEM_ABORT worker killed by signal {-p.returncode} (likely memory)"
                   if p.returncode < 0 and not self.stopping else "")
            raise RuntimeError(f"THINK_EDIT_FAIL lp-worker{mem} rc={p.returncode} job={job_path} out={out}: "
                               f"{(txt or '')[-2000:]}")
        return json.load(open(rp))

    def terminate_all(self, grace_s: float = 5.0) -> int:
        """Stop queued jobs and terminate running workers (TERM, then KILL after grace_s). -> number terminated."""
        with self.lock:
            self.stopping = True
            ps = list(self.procs)
        self.ex.shutdown(wait=False, cancel_futures=True)
        for p in ps:
            if p.poll() is None:
                p.terminate()
        t0 = time.time()
        for p in ps:
            try:
                p.wait(timeout=max(0.1, grace_s - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                p.kill()
        return len(ps)


if __name__ == "__main__":
    run_joint_job(sys.argv[1])

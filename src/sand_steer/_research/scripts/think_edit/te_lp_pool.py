"""think_edit LP solves off the model process (stage think_edit_gate rev 7): overlap CPU LP solves with GPU work.

* `solve_lp_job` is THE solve (ours: te_core.lp_fit; barry: te_core.lp_fit_barry) used by both the sequential
  in-process path (think_edit.lp_cached) and the worker, so a worker result is byte-identical to a sequential one
  (same function, same float inputs: data are passed as exact .npy copies; E3's c(t)-weighted rows are rebuilt in the
  worker with the same float64 x float32 product the model process computes).
* `save_npz` writes the existing cache file (<te>/<exp>/lp/L<l>_<keyhash>.npz) atomically (tmp + os.replace), so a
  crash never leaves a half file and a resumed step reuses finished solves.
* Workers are separate `python -I te_lp_pool.py JOB.json` processes that import numpy / scipy / te_core only (never
  MLX, never the model). `LPPool` runs at most `n` of them at a time from a thread pool (FIFO), records each job's
  worker wall time (overlapped with GPU work) and the time the model process blocks on it (exposed), and fails loudly
  (THINK_EDIT_FAIL lp-worker ...) if a worker exits non-zero or writes no result.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import te_core as K   # noqa: E402  (numpy / scipy only)


def solve_lp_job(key: dict, A_div, A_agree, delta, eps, C_: float, prefilter: int, k: int, tl: float, scale=None,
                 pdhg: Optional[dict] = None) -> Tuple[Optional[np.ndarray], dict]:
    """One LP fit as think_edit.lp_cached defines it (dispatch on key["variant"])."""
    if key.get("variant") == "barry":
        p = pdhg or {}
        vmax = key["v_max_x_delta"] * float(np.max(np.asarray(delta, np.float64)))
        return K.lp_fit_barry(A_div, A_agree, delta, eps, C_, k=key["k"], scale=scale, iters=p["iters"],
                              omega=p["omega"], tol=p["tol"], v_max=vmax, backend=p.get("backend", "numpy"))
    return K.lp_fit(A_div, A_agree, delta, eps, C_, prefilter, k, tl)


def save_npz(path: str, v: Optional[np.ndarray], info: dict) -> None:
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".tmp_{os.getpid()}_{threading.get_ident()}_{os.path.basename(path)}")
    np.savez(tmp, ok=np.array(v is not None), v=v if v is not None else np.zeros(0, np.float32),
             info=np.array(json.dumps(info, default=K._np_default)))
    os.replace(tmp, path)


def load_npz(path: str):
    z = np.load(path, allow_pickle=False)
    return (z["v"] if z["ok"] else None), json.loads(str(z["info"]))


def save_array(path: str, x: np.ndarray) -> str:
    """Atomic .npy (inputs for workers; content-addressed by the caller, so an existing file is reused)."""
    if not os.path.exists(path):
        d = os.path.dirname(path)
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f".tmp_{os.getpid()}_{threading.get_ident()}_{os.path.basename(path)}")
        with open(tmp, "wb") as f:
            np.save(f, x)
        os.replace(tmp, path)
    return path


def run_job_file(job_path: str) -> dict:
    """Worker body: load inputs, solve, save the cache file, write <job>.result.json."""
    job = json.load(open(job_path))
    t0 = time.time()
    Ad = np.load(job["A_div"])
    Ag = np.load(job["A_agree"])
    if job.get("cc_div"):                       # E3: rows weighted by c(t), the model process's exact product
        Ad = np.load(job["cc_div"])[:, None] * Ad
        Ag = np.load(job["cc_agree"])[:, None] * Ag
    scale = np.load(job["scale"]) if job.get("scale") else None
    delta = job["delta"]
    eps = job["eps"]
    v, info = solve_lp_job(job["key"], Ad, Ag, delta, eps, job["C"], job["prefilter"], job["k"], job["tl"], scale,
                           job.get("pdhg"))
    save_npz(job["out"], v, info)
    res = dict(ok=True, out=job["out"], wall_s=round(time.time() - t0, 3), pid=os.getpid(),
               mlx_imported=any(m == "mlx" or m.startswith("mlx.") or m.startswith("mlx_") for m in sys.modules))
    with open(job_path + ".result.json", "w") as f:
        json.dump(res, f)
    return res


class LPPool:
    """At most `n` worker processes at a time (FIFO). submit(out_path, job) -> runs `python -I te_lp_pool.py job`;
    wait(out_path) blocks until it finished (exposed time) and raises loudly on failure."""

    def __init__(self, n: int, job_dir: str, python: Optional[str] = None):
        self.n, self.job_dir = int(n), job_dir
        self.python = python or sys.executable
        self.ex = ThreadPoolExecutor(max_workers=self.n, thread_name_prefix="lpworker")
        self.futs: Dict[str, Future] = {}
        self.meta: Dict[str, dict] = {}
        self.exposed_s = 0.0
        self.worker_s = 0.0
        os.makedirs(job_dir, exist_ok=True)
        self.env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        self.env["TE_LP_IN_WORKER"] = "1"           # mlx_lp: te_lp_mlx refuses to run in a worker (GPU stays with
                                                    # the model process)

    def pending(self, out: str) -> bool:
        return out in self.futs

    def _run(self, job_path: str, out: str) -> dict:
        p = subprocess.run([self.python, "-I", os.path.join(HERE, "te_lp_pool.py"), job_path], env=self.env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        rp = job_path + ".result.json"
        if p.returncode != 0 or not os.path.exists(rp) or not os.path.exists(out):
            raise RuntimeError(f"THINK_EDIT_FAIL lp-worker rc={p.returncode} job={job_path} out={out}: "
                               f"{(p.stdout or '')[-2000:]}")
        return json.load(open(rp))

    def submit(self, out: str, job: dict, meta: Optional[dict] = None) -> None:
        if ((job.get("pdhg") or {}).get("backend") or "numpy") != "numpy":
            raise SystemExit(f"THINK_EDIT_FAIL lp-worker: an --lp-backend mlx solve was queued on the CPU worker pool "
                             f"({out}); mlx solves run in the model process only")
        if out in self.futs or os.path.exists(out):
            return
        jp = os.path.join(self.job_dir, f"job_{len(self.futs):04d}_{os.path.basename(out)}.json")
        with open(jp, "w") as f:
            json.dump(dict(job, out=out), f, default=K._np_default)
        self.meta[out] = dict(meta or {}, job=jp, t_submit=time.time())
        self.futs[out] = self.ex.submit(self._run, jp, out)

    def wait(self, out: str) -> Tuple[float, dict]:
        """-> (seconds the caller blocked, worker result). Raises SystemExit (loud) if the worker failed."""
        t0 = time.time()
        try:
            res = self.futs[out].result()
        except Exception as e:                       # noqa: BLE001
            self.ex.shutdown(wait=False, cancel_futures=True)
            raise SystemExit(str(e) if str(e).startswith("THINK_EDIT_FAIL") else f"THINK_EDIT_FAIL lp-worker {e!r}")
        w = time.time() - t0
        if not self.meta[out].get("waited"):
            self.meta[out]["waited"] = True
            self.exposed_s += w
            self.worker_s += float(res.get("wall_s", 0.0))
        return w, res

    def close(self) -> dict:
        """Wait for every job (an unneeded prefetched job that failed still fails loudly), remove job files."""
        for out in list(self.futs):
            if not self.meta[out].get("waited"):
                self.wait(out)
        self.ex.shutdown(wait=True)
        for f in os.listdir(self.job_dir):
            if f.startswith("job_"):
                try:
                    os.remove(os.path.join(self.job_dir, f))
                except OSError:
                    pass
        return dict(jobs=len(self.futs), worker_s=round(self.worker_s, 2), exposed_s=round(self.exposed_s, 2),
                    overlapped_s=round(max(0.0, self.worker_s - self.exposed_s), 2))


if __name__ == "__main__":
    run_job_file(sys.argv[1])

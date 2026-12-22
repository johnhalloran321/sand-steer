"""rev 22 (rev 21 audit M3): the guard's footprint is now memguard's own measurement (job_footprint_gib: `footprint
-f bytes` over the job's process tree, memguard's parse via sm_mlx.footprint_gib), read at the guard cadence, BEFORE
clear_cache; the decision is max(MLX active + cache pre-clear, that footprint). Everything else is unchanged. Kept as
its own module (live q35_sched.py has no guard yet, so it cannot be imported); test_sm_memguard checks it against the
qwen35_gdn rev 21 patch with exactly one line different (the reader). When qwen35_gdn takes the same reader, both
stages should import ONE copy.

rev 21 (rev 20 audit M2): the in-process memory guard of qwen35_gdn rev 21 (q35_sched.py, patch
R/patches/qwen35_gdn/qwen35_gdn_rev18_to_rev21.patch), PORTED VERBATIM for the sand_models decode path. Live
q35_sched.py (rev 18) does not have it yet, so it cannot be imported; mlx_mem_gib / phys_footprint_gib / mem_decision
and the body of _mem_guard are that patch's code unchanged (test_sm_memguard checks them against q35_sched's once it
has them). Used by Qwen3.5-4B-8bit's engine (sm_q35); it enters only that model's decode key.

Every `mem_every` budget checks (= decode steps): read MLX active + cache AND the CURRENT process footprint
(rev 22: memguard's `footprint -f bytes` job tree) BEFORE mx.clear_cache(), decide on max(MLX, footprint): above the soft line (9.5 GiB) the
kv budget and the fail line shrink x 0.8 (floor min_budget = one row at the cap), so rows park / restart (keyed RNG:
tokens unchanged); above the hard line (10.5 GiB) BC_MEM_FAIL, which the queue retries with the retry profile. A
periodic QG_MEM line logs the footprint; a None footprint reader warns once. Scheduling only.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


class MemGuardMixin:
    """Mix in BEFORE the engine class (it extends _enforce_budget: the guard runs after the budget / restart logic,
    as in q35_sched.Q35EngineX._enforce_budget)."""

    def __init__(self, *a, mem_soft_gib: Optional[float] = None, mem_hard_gib: Optional[float] = None,
                 mem_every: int = 64, min_budget: int = 0, **kw):
        super().__init__(*a, **kw)
        self.mem_soft, self.mem_hard, self.mem_every = mem_soft_gib, mem_hard_gib, max(1, int(mem_every))
        self.min_budget = int(min_budget)
        self._mem_n = 0
        self.stats.update(mem_checks=0, mem_shrinks=0, mlx_active_max_gib=0.0, mlx_cache_max_gib=0.0)

    def _enforce_budget(self, caches, live, controller):
        caches, live = super()._enforce_budget(caches, live, controller)
        self._mem_guard(live, caches)
        return caches, live

    def _mem_guard(self, live, caches) -> None:
        """The lines apply to max(MLX active + cache, the CURRENT process footprint) (rev 20, audit rev 19 M1: memguard
        aborts on footprint / swap growth, which MLX's own counters miss if the growth is outside MLX). Rev 21 (audit
        rev 20 M1): both are read BEFORE mx.clear_cache(), so the decision counts the cache the OS still holds."""
        self._mem_n += 1
        if self._mem_n % self.mem_every:
            return
        mx = self.mx
        a, c = mlx_mem_gib(mx)                     # pre-clear readings: the decision uses these
        fp = job_footprint_gib()                   # rev 22 (sand_models audit M3): memguard's measurement
        mx.clear_cache()
        st = self.stats
        st["mem_checks"] += 1
        if fp is None and not st.get("footprint_none_warned"):
            st["footprint_none_warned"] = 1
            self.log("QG_WARN process footprint reader returned None (only MLX active + cache guards memory)")
        if a == 0.0 and c == 0.0 and not st.get("mlx_zero_warned"):
            st["mlx_zero_warned"] = 1
            self.log("QG_WARN mlx memory reader returned 0.0 (only the footprint guards memory)")
        st["mlx_active_max_gib"] = max(st["mlx_active_max_gib"], round(a, 3))
        st["mlx_cache_max_gib"] = max(st["mlx_cache_max_gib"], round(c, 3))
        st["footprint_max_gib"] = max(st.get("footprint_max_gib", 0.0), round(fp or 0.0, 3))
        if self._mem_n % (self.mem_every * 4) == 0:
            longest = max((len(r.gen) + r.spec.n_prompt for r in live), default=0)
            self.log(f"QG_MEM step {st['steps']} rows {len(live)} longest {longest} token_rows "
                     f"{len(live) * self._capacity(caches) if caches is not None else 0} budget {self.kv_budget} "
                     f"mlx_active_gib {a:.2f} mlx_cache_gib {c:.2f} footprint_gib "
                     f"{'na' if fp is None else f'{fp:.2f}'} parks {st['parks']} restarts {st['restarts']}")
        act, m = mem_decision(a + c, fp, self.mem_soft, self.mem_hard)
        if act == "fail":
            raise RuntimeError(f"BC_MEM_FAIL memory {m:.2f} GiB (max of MLX {a + c:.2f}, footprint "
                               f"{'na' if fp is None else f'{fp:.2f}'}) > the hard line {self.mem_hard} GiB "
                               f"(rows {len(live)}, budget {self.kv_budget})")
        if act == "shrink":
            nb = max(self.min_budget, int(self.kv_budget * 0.8))
            if nb < self.kv_budget:
                ratio = self.fail_tr / max(self.kv_budget, 1)
                self.kv_budget, self.fail_tr = nb, max(nb, int(nb * ratio))
                st["mem_shrinks"] += 1
                self.log(f"QG_MEM_SHRINK memory {m:.2f} GiB > {self.mem_soft} GiB: kv budget -> {self.kv_budget}, "
                         f"fail line -> {self.fail_tr}")


def job_pids(root: Optional[int] = None) -> List[int]:
    """rev 22: the job's process tree as memguard sees it (logs/memguard.sh tree_pids: the root and every descendant),
    rooted at this process (memguard's root is the job's python: `env` execs it). Read-only (`ps`)."""
    import os
    import subprocess
    root = int(root or os.getpid())
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True, timeout=30).stdout
    except Exception:                        # noqa: BLE001
        return [root]
    kids: Dict[int, List[int]] = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) == 2 and f[0].isdigit() and f[1].isdigit():
            kids.setdefault(int(f[1]), []).append(int(f[0]))
    seen, q = [root], [root]
    while q:
        for k in kids.get(q.pop(), []):
            if k not in seen:
                seen.append(k)
                q.append(k)
    return seen


def job_footprint_gib(root: Optional[int] = None) -> Optional[float]:
    """rev 22 (sand_models audit M3): the guard's footprint is memguard's job_gb: `footprint -f bytes` of the job's
    process tree, summed with memguard's parse (sm_mlx.footprint_gib: the "]: ... Footprint: N B" lines), in GiB.
    The rev 21 port read ri_phys_footprint (proc_pid_rusage V4 [9]), which stayed at 7.4-7.9 GiB in the live
    qwen35_gdn onprobe while memguard's job_gb went 9.63 -> 12.5 (swap, abort). None if no reading."""
    import sm_mlx as SM
    vals = [SM.footprint_gib(p) for p in job_pids(root)]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def mlx_mem_gib(mx) -> Tuple[float, float]:
    """(MLX active memory, MLX buffer cache) in GiB."""
    def get(n):
        f = getattr(mx, n, None) or getattr(getattr(mx, "metal", None), n, None)
        try:
            return float(f()) / 2 ** 30 if f else 0.0
        except Exception:                    # noqa: BLE001
            return 0.0
    return get("get_active_memory"), get("get_cache_memory")


def phys_footprint_gib(pid: Optional[int] = None) -> Optional[float]:
    """rev 20 (audit rev 19 M1): the CURRENT physical footprint of a process (what memguard and the OS account), in GiB:
    macOS proc_pid_rusage(pid, RUSAGE_INFO_V4, ...) -> rusage_info_v4 read as uint64s: [0:2] uuid, then user /
    system time, pkg idle wakeups, interrupt wakeups, pageins, wired, resident, **[9] ri_phys_footprint** (current; [30]
    is the lifetime maximum, not used). None where unavailable (non-macOS)."""
    try:
        import ctypes
        import os
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        buf = (ctypes.c_uint64 * 64)()
        if lib.proc_pid_rusage(ctypes.c_int(pid or os.getpid()), ctypes.c_int(4), ctypes.byref(buf)) != 0:
            return None
        return float(buf[9]) / 2 ** 30
    except Exception:                        # noqa: BLE001
        return None


def mem_decision(mlx_gib: float, footprint_gib: Optional[float], soft: Optional[float],
                 hard: Optional[float]) -> Tuple[str, float]:
    """('ok' | 'shrink' | 'fail', the measured value): the lines apply to max(MLX active + cache, footprint)."""
    m = max(float(mlx_gib), float(footprint_gib or 0.0))
    if hard is not None and m > hard:
        return "fail", m
    if soft is not None and m > soft:
        return "shrink", m
    return "ok", m

"""sand_models MLX layer: branch_compare's decoder (bc_mlx.Engine) with per-row residual nudges at several layers, for
Qwen3 (bc_mlx.Engine itself) and Qwen3.5 (qwen35_gdn's q35_mlx.Q35Engine, rev 5, unchanged), plus one addition shared
by both: RESTART of a pinned row above the absolute fail line. Only this module (and the captures it re-exports) touches
MLX.

Rows (RowSpec.meta, the Q35Engine scheme):
    meta["qid"]    question id: the per-row RNG key is (seed, QUESTION, stream, position) (bc_core.key_seed), so a row
                   draws the same noise whatever group / batch / wave it sits in
    meta["resid"]  (layer, alpha) or None: alpha * v[layer] added ONCE at the output of decoder layer `layer` on the
                   answer-start column (the last prompt token; push_k == 0, the "final" column) -- FadingAdd's /
                   AnswerStartRowAdd's arithmetic h + (v * alpha).astype(h.dtype) (bc_mlx.RowPush; tested bit-exact)
A row with a nudge, or a pinned plain row (arm "plain", v = 0, paired with the nudge rows), has spec.push set: it is
never PARKED (a re-prefill could not re-apply the answer-start push inside its prefix).

Restart (README "Memory"): bc_mlx.Engine raises BC_MEM_FAIL when rows x allocated KV capacity passes the absolute fail
line and only pushed rows are left (BatchKVCache pads every row to the longest one). With 8 GB of 4B weights the fail
line is ~1 row at the 8192 cap, so two pinned rows growing together would abort the pass. Instead, above the fail line
(never merely above the budget) the pinned row with the LEAST progress (never the longest row) is RESTARTED: it leaves
the batch and re-enters later as its original spec (its prompt and any forced prefix; the push at its answer-start
column as on any fresh row). Its keyed RNG reproduces the same draws, so the restarted row equals the uninterrupted one up to bf16 batch-shape
noise (AGENTS.md "Numerics"; CPU fp32 test: token-identical). The longest row always progresses, a restarted row is only
re-admitted under the (smaller) budget, so the pass terminates. Restarts and the tokens they discard are counted
(stats restarts / restart_tokens; SANDM_PASS line).
"""
from __future__ import annotations

import dataclasses
from typing import Dict, Optional

import numpy as np

import sm_core as SC          # noqa: F401  (sys.path)
import bc_core as B
import bc_mlx as M


GROW = 256                     # BatchKVCache grows every row by this many slots at once (models/cache.py step)


class RestartMixin:
    """bc_mlx.Engine._enforce_budget (copied, rev 5 of branch_compare: steps 1-2) + step 3, the restart of a pinned row
    above the absolute fail line, before the loud BC_MEM_FAIL. Every decision uses the PROJECTED token-rows rows x
    (capacity + 256) (the next forward may grow every row by one 256-slot step), so parking / restarting happens one
    growth step early and the allocated KV never exceeds the fail line (single rows excepted: one row at the cap fits)."""

    def _restart_spec(self, r) -> "M.RowSpec":
        s = r.spec
        if s.resume is not None:                    # pushed rows are never parked, so they never carry a resume
            raise RuntimeError(f"BC_FAIL restart of row {s.key} with a resume state")
        return dataclasses.replace(s, tokens=list(s.tokens), resume=None)   # the ORIGINAL spec: prompt (+ any forced prefix)

    def _enforce_budget(self, caches, live, controller):
        free_fn = getattr(controller, "free", lambda g: True) if controller is not None else (lambda g: True)
        self.stats.setdefault("restarts", 0)
        self.stats.setdefault("restart_tokens", 0)

        def tr():
            return len(live) * self._capacity(caches) if caches is not None else 0

        def proj():
            # review rev 1 #2: the KV grows by 256 slots for EVERY row inside the NEXT forward, before this check runs
            # again; decisions use the capacity after that growth, so the allocation never passes the fail line
            return len(live) * (self._capacity(caches) + GROW) if caches is not None else 0
        # the allocation right after the forward that may have grown the cache (before any park / restart)
        self.stats["max_alloc_token_rows"] = max(self.stats.get("max_alloc_token_rows", 0), tr())
        while caches is not None and len(live) > 1 and proj() > self.kv_budget:
            free = [i for i, r in enumerate(live) if r.spec.push is None and free_fn(r.spec.group)]
            if free:
                i = max(free, key=lambda j: len(live[j].gen) + live[j].spec.n_prompt)
                self.parked.append([self._resume_spec(live[i])])
                self.parked_groups.add(live[i].spec.group)
                caches, live = self._drop(caches, live, [i])
                self.stats["parks"] += 1
                continue
            groups: Dict[str, list] = {}
            for i, r in enumerate(live):
                groups.setdefault(r.spec.group, []).append(i)
            cand = [g for g, ix in groups.items() if all(live[i].spec.push is None for i in ix)]
            if len(groups) > 1 and cand:
                g = max(cand, key=lambda g: max(len(live[i].gen) + live[i].spec.n_prompt for i in groups[g]))
                ix = groups[g]
                self.parked.append([self._resume_spec(live[i]) for i in ix])
                self.parked_groups.add(g)
                caches, live = self._drop(caches, live, ix)
                self.stats["parks"] += len(ix)
                self.stats["group_parks"] += 1
                continue
            # 3. (sand_models) above the ABSOLUTE fail line only: restart the pinned row with the least progress; the
            #    longest row (it sets the capacity) is never restarted, so it always progresses
            if proj() > self.fail_tr and controller is None:
                longest = max(range(len(live)), key=lambda j: (len(live[j].gen) + live[j].spec.n_prompt, -j))
                pinned = [i for i, r in enumerate(live) if r.spec.push is not None and i != longest]
                if pinned:
                    i = min(pinned, key=lambda j: (len(live[j].gen), j))
                    self.stats["restarts"] += 1
                    self.stats["restart_tokens"] += max(0, int(live[i].n_dec) - 1)   # decode_tokens skips the prefill token
                    self.__dict__.setdefault("restart_log", []).append(dict(key=live[i].spec.key, at=len(live[i].gen),
                                                                             gen=list(live[i].gen)))
                    self.parked.append([self._restart_spec(live[i])])
                    self.parked_groups.add(live[i].spec.group)
                    caches, live = self._drop(caches, live, [i])
                    continue
            break
        self.stats["max_token_rows"] = max(self.stats["max_token_rows"], tr())
        self.stats["max_proj_token_rows"] = max(self.stats.get("max_proj_token_rows", 0), proj())
        if caches is not None and tr() > self.kv_budget:
            if len(live) > 1 and tr() > self.fail_tr:
                raise RuntimeError(f"BC_MEM_FAIL {len(live)} rows x KV capacity {self._capacity(caches)} = {tr()} token-"
                                   f"rows > the fail line {self.fail_tr} (kv budget {self.kv_budget}); no row or group "
                                   f"can be parked or restarted")
            if not self.stats["budget_warn"]:
                self.log(f"BC_MEM_WARN {len(live)} rows x {self._capacity(caches)} > kv budget {self.kv_budget}")
            self.stats["budget_warn"] += 1
        return caches, live


class SandEngine(RestartMixin, M.Engine):
    """bc_mlx.Engine on Qwen3 with the Q35Engine row scheme (meta qid / resid; module docstring): one bc_mlx.RowPush
    per layer used, weight alpha on the answer-start column only."""

    def __init__(self, b, piece, stop_ids, seed, make_rec, vecs: Optional[Dict[int, np.ndarray]] = None, **kw):
        super().__init__(b, piece, stop_ids, seed, make_rec, push_layer=None, push_vec=None, **kw)
        self.pushes = {int(L): M.RowPush(np.asarray(v, np.float32)) for L, v in (vecs or {}).items()}
        self.stats.update(restarts=0, restart_tokens=0, injected_rows=0)

    def run(self, groups, controller=None, on_group_done=None):
        """Engine.run keys a group's rows by RowSpec.branch: rows of one group get distinct branches by position
        (q35_mlx.Q35Engine.run's fix)."""
        G = []
        for g in groups:
            if len({r.group for r in g}) != 1:
                raise RuntimeError("BC_FAIL a group's rows must share one group id")
            G.append([dataclasses.replace(r, branch=j) for j, r in enumerate(g)])
        return super().run(G, controller=controller, on_group_done=on_group_done)

    def _install(self):
        self.b._clear_controls()
        for L, p in self.pushes.items():
            self.b._control(L).intervention = p

    def _set_w(self, rows):
        if not self.pushes:
            return
        W = {L: np.zeros(len(rows), np.float64) for L in self.pushes}
        for i, r in enumerate(rows):
            rs = r.spec.meta.get("resid")
            if rs is not None and B.push_weight(r.push_k, None) != 0.0:
                L, alpha = int(rs[0]), float(rs[1])
                if L not in W:
                    raise RuntimeError(f"BC_PUSH_FAIL row {r.spec.key}: no vector for layer {L}")
                W[L][i] = alpha
        for L, p in self.pushes.items():
            p.W = W[L]

    def _clear_w(self):
        for p in self.pushes.values():
            p.W = None

    def _new_live(self, s):
        lv = super()._new_live(s)
        lv.h = B.stream_hash(self.seed, s.meta.get("qid", s.group), s.stream)
        return lv


def _q35():
    import q35_mlx as QM                    # scripts/qwen35_gdn (rev 5, live); imported only for Qwen3.5
    return QM


def engine_class(family: str):
    if family == "qwen3":
        return SandEngine
    if family == "qwen3.5":
        QM = _q35()

        class SandQ35Engine(RestartMixin, QM.Q35Engine):
            """q35_mlx.Q35Engine (residual pushes only, no GDN-state direction) + the restart step."""

            def __init__(self, b, piece, stop_ids, seed, make_rec, vecs=None, **kw):
                super().__init__(b, piece, stop_ids, seed, make_rec, vecs=vecs, dS=None, **kw)
                self.stats.update(restarts=0, restart_tokens=0)
        return SandQ35Engine
    raise RuntimeError(f"BC_FAIL no engine for family {family!r}")


def make_engine(family: str, b, piece, stop_ids, seed, make_rec, vecs=None, **kw):
    return engine_class(family)(b, piece, stop_ids, seed, make_rec, vecs=vecs, **kw)


def resid_at_last(b, ids, layers):
    """Output of each decoder layer in `layers` at the LAST position of `ids`, teacher-forced, unsteered (q35_mlx's
    capture: MLXBackend._prefill_cache(ids[:-1]) then one forward of ids[-1] with the backend's layer capture; any
    family). float32 numpy per layer."""
    return _q35().resid_at_last(b, ids, layers)


def host_np(x) -> np.ndarray:
    """numpy copy of an MLX array (qwen35_gdn rev 5's fix): numpy has no bfloat16, so np.array(<bf16 mx.array>) raises
    "ValueError: 'bfloat16' is not a valid PEP 3118 buffer format string"; a bf16 array is widened to float32 first
    (exact), every other dtype is copied as is."""
    import mlx.core as mx
    if x.dtype == mx.bfloat16:
        x = x.astype(mx.float32)
    return np.array(x)


def logits_of(out):
    return out.logits if hasattr(out, "logits") else out


def footprint_gib(pid=None):
    """This process's phys footprint in GiB (2^30 B, as memguard's b2gb) as memguard and jetsam count it (`footprint -f bytes <pid>`, the same parse
    as logs/memguard.sh job_bytes); None if the tool gives nothing. Read-only (no signals)."""
    import os
    import re
    import subprocess
    try:
        out = subprocess.run(["footprint", "-f", "bytes", str(pid or os.getpid())], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception:                    # noqa: BLE001
        return None
    v = [int(x) for x in re.findall(r"\]: .*?Footprint: ([0-9]+) B", out)]
    return (sum(v) / 2 ** 30) if v else None


def active_gb(mx) -> float:
    f = getattr(mx, "get_active_memory", None) or getattr(getattr(mx, "metal", None), "get_active_memory", None)
    try:
        return float(f()) / 1e9 if f else 0.0
    except Exception:                    # noqa: BLE001
        return 0.0


class FootprintPoll:
    """Context manager: polls footprint_gib() of this process every `dt` s in a daemon thread (read-only, no signals)
    and keeps the max (rev 6: the memory gate uses the MEASURED peak footprint of the probe, as memguard does)."""

    def __init__(self, dt: float = 0.5):
        self.dt, self.peak_gib, self.n = float(dt), None, 0

    def _poll(self):
        while not self._stop.is_set():
            v = footprint_gib()
            if v is not None:
                self.peak_gib = v if self.peak_gib is None else max(self.peak_gib, v)
                self.n += 1
            self._stop.wait(self.dt)

    def __enter__(self):
        import threading
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=120)
        v = footprint_gib()                # one last reading at the end of the probe
        if v is not None:
            self.peak_gib = v if self.peak_gib is None else max(self.peak_gib, v)
            self.n += 1
        return False

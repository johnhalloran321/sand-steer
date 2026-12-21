"""qwen35_gdn rev 6 decoder layer (q35_mlx.Q35Engine + three additions). Used by the val grid, the test picks, the
optional `onprobe` step, and by EVERY pass when --penalties card_openai is set. With the penalty off, the base passes
and the capture keep rev 5's code path (q35_mlx.Q35Engine via St.run_pass) and rev 5's store keys.

1. Sub-groups that share ONE prefill (smoke failure 2026-12-06 09:16: one val question = 34 pinned rows; at the 8192 cap
   + 1,590 state tokens one such group alone is above the 312k-token-row fail line).
   * `plan_subgroups` splits a question's rows into k = ceil(n / P) balanced sub-groups, P = kv_budget // per-row cost
     at the cap (`row_cost`: BatchKVCache slots of the longest possible row, rounded to its 256 step, + the measured
     per-row GDN state STATE_TOK). So a sub-group alone at its cap is under the budget. Never a 1-row sub-group.
   * Admission sizes waves at CURRENT lengths, so a question's sub-groups often enter in the same wave (one prefill,
     deduplicated as in rev 5); the restarts of item 2 are what keep co-resident pinned rows under the fail line.
   * The first sub-group admitted prefills the question's prompt[:-1] once (the rev 5 prefill). Before the fork, the
     prefilled row is kept (`snap`: the same gather the Engine's fork uses, on a shallow copy of each layer cache;
     filter REBINDS every array, so neither copy ever writes the other). Every later sub-group forks from that kept
     row (snap of the kept copy, then the usual fork / inject / answer-start column). The KV, conv windows and S each
     sub-group starts from are therefore BIT-IDENTICAL to the unsplit fork; only the batch shape of later forwards
     differs (MLX bf16 batch-shape noise, AGENTS.md "Numerics"). The kept row is dropped when no later sub-group needs
     it (FIFO admission: at most ~1 question's prefix (~22 MB) is kept at a time).
   * The RNG key stays (seed, QUESTION id, stream, position) (meta["qid"]; q35_mlx._new_live), so sub-group ids change
     no draw.
2. Pinned rows (steered, or the arm-5 plain row) can be RESTARTED instead of failing. bc_mlx parks only unpinned
   rows; with only pinned rows left above the fail line it raised BC_MEM_FAIL. Here (no lockstep controller is ever
   used by this stage's passes): unpinned rows are parked exactly as bc_mlx rule 1 does; above the absolute fail line
   (--kv-fail-token-rows) with only pinned rows left, the pinned row with the LEAST progress (ties: the latest in the
   batch) is dropped and re-queued FROM SCRATCH (its original spec: prompt only; the injection / push is re-applied at
   its answer-start column; n_dec restarts at 0). Its tokens are a function of (prompt, intervention, keyed RNG), so
   the rerun reproduces them up to bf16 batch-shape noise; the discarded work is counted (stats restarts /
   restart_tokens). Between the budget and the fail line the rev 5 behaviour stands (BC_MEM_WARN, no action). The
   oldest rows always progress, and a sub-group alone at its cap is under the budget, so restarts cannot livelock.
3. Optional per-row presence penalty, OpenAI / vLLM semantics, exactly think_steer's `--penalties card_openai`:
   think_steer.OpenAIPresencePenalty._apply's arithmetic (subtract `penalty` ONCE from the logit of every distinct
   GENERATED token so far; prompt tokens never count), vectorised over the batch (rev 7), in the model's dtype, BEFORE
   logsumexp / top-p / top-k / temperature (mlx_vlm GenerationBatch: processors, then _sample_batch_tokens). Row
   penalty = meta["presence"] if given, else the engine default for the row's mode. No row penalised -> rev 5's
   _sample on the untouched logits (penalty OFF == rev 5, bit for bit).
"""
from __future__ import annotations

import copy
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import q35_core as Q   # noqa: F401  (sys.path set up)
import bc_mlx as M
import q35_mlx as QM

GROW = 256             # BatchKVCache growth step (slots): restarts keep one step of headroom below the fail line
SUB = "~sg"            # sub-group id = f"{qid}{SUB}{k}" (only when a question is split)


# ------------------------------------------------------------------------------------------------- sub-groups
def row_cost(specs: Sequence, state_tok: int, margin: int = 256) -> int:
    """Token-row equivalents ONE row can occupy at its cap: the BatchKVCache slots of the longest possible row of the
    pass (input prompt + cap generated tokens + the admission margin, rounded up to the cache's 256 step) + the fixed
    per-row GDN state in KV-token equivalents (q35_mlx.dims_of: 1,590 on Qwen3.5-2B)."""
    longest = max(int(s.n_prompt) + int(s.cap) for s in specs)
    return M._cap_round(longest + int(margin)) + int(state_tok)


BASE_MARGIN = 256      # bc_mlx.Engine's default admit_margin (St6 never overrides it): the sizing margin


def sizing_row_cost(specs: Sequence, state_tok: int) -> int:
    """rev 17 (audit rev 16 M6): THE per-row cost used to size sub-groups, shared by St6.run_pass and check_budget
    (via min_subgroup_need) so they can never disagree. It uses the BASE admission margin (256), never
    Q35EngineX.margin, which carries the empty-batch state term (rev 16) and would double count the state (4B
    10,276 -> 12,068, P = 1 at the 24k retry)."""
    return row_cost(specs, state_tok, BASE_MARGIN)


def min_subgroup_need(n_prompt: int, cap: int, state_tok: int) -> int:
    """The smallest budget holding one pinned sub-group (2 rows, never batch 1) of rows with n_prompt + cap tokens:
    2 x sizing_row_cost of such a row (check_budget's bound; St6.run_pass sizes with the same function)."""
    spec = M.RowSpec(key="need", group="need", branch=0, tokens=[0] * int(n_prompt), n_prompt=int(n_prompt),
                     stream="s", temp=1.0, top_p=1.0, top_k=0, cap=int(cap))
    return 2 * sizing_row_cost([spec], state_tok)


def plan_subgroups(n_rows: int, per_row: int, budget: int) -> List[int]:
    """Balanced sub-group sizes for one question's n rows: k = ceil(n / P), P = budget // per_row (rows that fit under
    the budget at the cap). Raises if a sub-group would have to be a single row (never batch 1)."""
    if n_rows <= 1:
        return [int(n_rows)]
    P = int(budget) // int(per_row)
    if P < 2:
        raise RuntimeError(f"BC_FAIL kv budget {budget} holds {P} row(s) at the cap ({per_row} token-rows each): "
                           f"a sub-group needs >= 2")
    k = -(-int(n_rows) // P)
    base, extra = divmod(int(n_rows), k)
    sizes = [base + 1] * extra + [base] * (k - extra)
    if min(sizes) < 2:
        raise RuntimeError(f"BC_FAIL {n_rows} rows into sub-groups of <= {P}: a 1-row sub-group (never batch 1)")
    return sizes


def split_groups(groups: Sequence[Sequence], per_row: int, budget: int) -> Tuple[List[List], Dict[str, Tuple[str, int, int]]]:
    """-> (sub-groups, {sub-group id: (original group id, index, count)}). Contiguous slices in the group's row order; a
    group that fits stays one group under its own id. Each sub-group is a new group id (bc_mlx.Engine keys lockstep
    state by group); every row keeps its meta["qid"] (RNG key, record id)."""
    import dataclasses
    out, info = [], {}
    for g in groups:
        g = list(g)
        gid = g[0].group
        # only groups with pinned rows split (unpinned rows park exactly; review rev 6 #8)
        sizes = plan_subgroups(len(g), per_row, budget) if any(r.push is not None for r in g) else [len(g)]
        if len(sizes) == 1:
            out.append(g)
            info[gid] = (gid, 0, 1)
            continue
        i = 0
        for k, n in enumerate(sizes):
            sid = f"{gid}{SUB}{k}"
            out.append([dataclasses.replace(r, group=sid) for r in g[i:i + n]])
            info[sid] = (gid, k, len(sizes))
            i += n
    return out, info


def snap(caches, rows: Sequence[int]):
    """Independent copies of `rows` of every layer cache: a shallow copy of each cache object, then the same filter
    (gather: BatchKVCache keys[idx] / values[idx], ArraysCache c[idx]; mlx_vlm models/cache.py) the Engine's fork uses.
    filter rebinds every array attribute of the COPY (and ArraysCache's list), so the source keeps its arrays and later
    in-place slice writes into either never reach the other."""
    import mlx.core as mx
    ia = mx.array(np.asarray(list(rows), np.int32))
    out = []
    for c in caches:
        n = copy.copy(c)
        n.filter(ia)
        out.append(n)
    return out


# ------------------------------------------------------------------------------------------------- engine
class Q35EngineX(QM.Q35Engine):
    """q35_mlx.Q35Engine + kept-prefix sub-group forks, pinned-row restarts, per-row presence penalty (module
    docstring). `presence`: {"off": p, "on": p} default per mode (0 = none); RowSpec.meta["presence"] overrides."""

    # ---- rev 16 (audit rev 15 M5): admission counts the per-row GDN state on EVERY wave. bc_mlx.Engine.run sizes a
    # wave as need x glen, glen = cap_round(max(len(tokens), cur_len) + self.margin); with live rows cur_len =
    # _capacity() (KV slots + STATE_TOK), but on an EMPTY batch cur_len = 0, so the state (1,572 token-rows per 4B row)
    # was missing: the onprobe's first wave admitted 64 rows = 117k token-rows against a 37k budget. Engine.run reads
    # self.margin at every admission test, so while the batch is empty the margin also carries STATE_TOK + 255 (the
    # 255 covers cap_round's rounding: cap_round(a + st + 255) >= cap_round(a) + st). Exact: only WHICH rows a wave
    # admits changes (batch shape); keyed RNG keeps every draw.
    @property
    def margin(self):
        d = self.__dict__.get("d")
        if self.__dict__.get("_n_live", 0) == 0 and d is not None:
            return self.__dict__.get("_margin_base", 0) + int(d["state_tok"]) + 255
        return self.__dict__.get("_margin_base", 0)

    @margin.setter
    def margin(self, v):
        self.__dict__["_margin_base"] = int(v)

    def __init__(self, *a, presence: Optional[Dict[str, float]] = None, mem_soft_gib: Optional[float] = None,
                 mem_hard_gib: Optional[float] = None, mem_every: int = 64, min_budget: int = 0, **kw):
        super().__init__(*a, **kw)
        self._n_live = 0
        # rev 19-21 memory guard, every `mem_every` budget checks (= steps): it reads MLX active + cache AND the
        # current process footprint FIRST, decides on max(MLX, footprint) (rev 20: the footprint; rev 21: read
        # before mx.clear_cache(), which would hide up to --mlx-cache-gib of cache the OS still counts), then clears
        # the cache (sand_models does the same between batches). Above mem_soft_gib the budget and fail line shrink
        # x 0.8 (floor: min_budget, one pinned sub-group), so rows park / restart (exact: keyed RNG); above
        # mem_hard_gib: BC_MEM_FAIL, loudly, before the OS swaps. Scheduling only: in no key.
        self.mem_soft, self.mem_hard, self.mem_every = mem_soft_gib, mem_hard_gib, max(1, int(mem_every))
        self.min_budget = int(min_budget)
        self._mem_n = 0
        self.stats.update(mem_checks=0, mem_shrinks=0, mlx_active_max_gib=0.0, mlx_cache_max_gib=0.0)
        self.presence = {k: float(v or 0.0) for k, v in (presence or {}).items()}
        self._pfx: Dict[tuple, list] = {}
        self._uses: Counter = Counter()
        self._admitted: set = set()
        self.stats.update(restarts=0, restart_tokens=0, prefix_kept=0, prefix_forks=0, prefix_kept_max=0,
                          penalised_rows=0)
        self._pen_keys: set = set()             # rows (keys) that had a penalty applied at least once

    # ---- run: no lockstep controller (restarts and sub-groups assume independent rows)
    def run(self, groups, controller=None, on_group_done=None):
        if controller is not None:
            raise RuntimeError("BC_FAIL Q35EngineX runs without a lockstep controller")
        self._pfx, self._uses, self._admitted = {}, Counter(), set()
        self._n_live = 0
        for g in groups:
            for k in {tuple(s.tokens[:-1]) for s in g if s.pre is None}:
                self._uses[k] += 1
        try:
            return super().run(groups, controller=None, on_group_done=on_group_done)
        finally:
            self._pfx = {}

    # ---- prefill: fresh prefixes as rev 5; prefixes a later sub-group needs are kept; kept ones are forked
    def _prefill(self, specs):
        for s in specs:                         # a group's first admission uses each of its prefixes once
            if s.group not in self._admitted:
                self._admitted.add(s.group)
                for k in {tuple(x.tokens[:-1]) for x in specs if x.group == s.group}:
                    self._uses[k] -= 1
        keys = [tuple(s.tokens[:-1]) for s in specs]
        if not any(k in self._pfx for k in keys) and not any(self._uses[k] > 0 for k in keys):
            return super()._prefill(specs)       # nothing kept or to keep: q35_mlx.Q35Engine._prefill unchanged
        mx = self.mx
        from mlx_vlm.generate.ar import _make_cache
        lm = self._lm()
        fresh: Dict[tuple, int] = {}
        kept: Dict[tuple, int] = {}
        for k in keys:
            if k in self._pfx:
                kept.setdefault(k, len(kept))
            else:
                fresh.setdefault(k, len(fresh))
        if any(len(k) < 1 for k in keys):
            raise RuntimeError("BC_FAIL a row's input is shorter than 2 tokens")
        caches = None
        U = list(fresh)
        if U:                                   # q35_mlx.Q35Engine._prefill's prefill, line for line
            L = max(len(u) for u in U)
            pad = [L - len(u) for u in U]
            x = np.zeros((len(U), L), np.int32)
            for i, u in enumerate(U):
                x[i, pad[i]:] = u
            caches = _make_cache(self.b.lm, pad)
            self._clear_w()
            xa = mx.array(x)
            for s0 in range(0, L, self.prefill_step):
                lm.model(xa[:, s0:s0 + self.prefill_step], caches)
                mx.eval([c.state for c in caches])
            self.stats["prefill_tokens"] += int(sum(len(u) for u in U))
            for i, k in enumerate(U):
                if self._uses[k] > 0:           # a later sub-group of this question forks from this prefill
                    self._pfx[k] = snap(caches, [i])
                    mx.eval([c.state for c in self._pfx[k]])   # materialise: the wave's full prefill can be freed
                    self.stats["prefix_kept"] += 1
        for k in kept:                          # forks of a kept prefill row (snap: the kept copy stays untouched)
            part = snap(self._pfx[k], [0])
            if caches is None:
                caches = part
            else:
                for i_c in range(len(caches)):
                    caches[i_c].extend(part[i_c])
            self.stats["prefix_forks"] += 1
        self.stats["prefix_kept_max"] = max(self.stats["prefix_kept_max"], len(self._pfx))
        for k in list(self._pfx):
            if self._uses[k] <= 0:
                del self._pfx[k]
        idx = [fresh[k] if k in fresh else len(U) + kept[k] for k in keys]
        ia = mx.array(np.asarray(idx, np.int32))
        for c in caches:
            c.filter(ia)
        self._inject(caches, specs)             # from here on: q35_mlx.Q35Engine._prefill, line for line
        rows = [self._new_live(s) for s in specs]
        last = mx.array(np.asarray([[s.tokens[-1]] for s in specs], np.int32))
        self._set_w(rows)
        logits = lm(last, cache=caches)[:, -1, :]
        self._clear_w()
        toks = self._sample(rows, logits)
        for r, t in zip(rows, toks):
            r.push_k += 1
            self._accept(r, t)
        self.stats["final_rows"] += len(rows)
        return caches, rows

    # ---- budget: bc_mlx rule 1 for unpinned rows; pinned rows restart above the fail line instead of BC_MEM_FAIL
    def _restart_spec(self, r):
        s = r.spec
        if s.resume is not None:
            raise RuntimeError(f"BC_FAIL pinned row {s.key} carries a park resume state")
        return M.RowSpec(**{**s.__dict__, "tokens": list(s.tokens), "resume": None})

    def _enforce_budget(self, caches, live, controller):
        """Rev 9 (gate 11:15, ceiling probe 10.58 GB): the same rules, made cheaper in memory.
          * every row to drop in this check leaves in ONE filter (rev 6-8 dropped them one by one: each filter is a
            gather that holds the old AND the new KV / state copy until evaluated, so k drops = k full transients);
          * restarts anticipate the next 256-slot KV growth step: pinned rows restart while
            rows x (capacity + 256) > the fail line, so the growth that follows can never cross it.
        Which rows leave is chosen as before (unpinned: longest first, until under the budget; pinned: least progress,
        ties the latest); a parked row resumes exactly, a restarted one reruns from scratch. Only WHEN rows leave
        changes, i.e. batch composition: keyed RNG (seed, question, stream, position) keeps every draw."""
        cap = self._capacity(caches) if caches is not None else 0
        n = len(live)
        park, restart = [], []
        self.stats["max_token_rows_pre"] = max(self.stats.get("max_token_rows_pre", 0), n * cap)
        if caches is not None and n > 1 and n * cap > self.kv_budget:
            free = sorted((i for i, r in enumerate(live) if r.spec.push is None),
                          key=lambda j: (-(len(live[j].gen) + live[j].spec.n_prompt), j))
            for i in free:                      # bc_mlx rule 1 (no controller: every group is free)
                if n - len(park) <= 1 or (n - len(park)) * cap <= self.kv_budget:
                    break
                park.append(i)
        m = n - len(park)
        if caches is not None and m > 1 and m * (cap + GROW) > self.fail_tr:   # also when under the budget
            gone = set(park)
            pinned = sorted((i for i in range(n) if i not in gone and live[i].spec.push is not None),
                            key=lambda j: (len(live[j].gen), -j))
            for i in pinned:
                if m <= 1 or m * (cap + GROW) <= self.fail_tr:
                    break
                restart.append(i)
                m -= 1
        if park or restart:
            for i in park:
                self.parked.append([self._resume_spec(live[i])])
                self.parked_groups.add(live[i].spec.group)
            for i in restart:
                r = live[i]
                self.parked.append([self._restart_spec(r)])
                self.parked_groups.add(r.spec.group)
                self.stats["restart_tokens"] += int(r.n_dec)
            self.stats["parks"] += len(park)
            self.stats["restarts"] += len(restart)
            caches, live = self._drop(caches, live, park + restart)      # ONE filter
        tr = len(live) * self._capacity(caches) if caches is not None else 0
        self._n_live = len(live) if caches is not None else 0      # rev 16: the admission margin's empty-batch switch
        self.stats["max_token_rows"] = max(self.stats["max_token_rows"], tr)
        self._mem_guard(live, caches)
        if caches is not None and tr > self.kv_budget:     # pinned rows between budget and fail line, or 1 row
            if not self.stats["budget_warn"]:
                self.log(f"BC_MEM_WARN {len(live)} rows x {self._capacity(caches)} > kv budget {self.kv_budget}")
            self.stats["budget_warn"] += 1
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
        fp = phys_footprint_gib()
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

    # ---- presence penalty
    def row_presence(self, r) -> float:
        p = r.spec.meta.get("presence")
        if p is None:
            p = self.presence.get("on" if r.spec.thinking else "off", 0.0)
        return float(p or 0.0)

    @staticmethod
    def _seen_ids(r) -> np.ndarray:
        """Distinct GENERATED token ids of a row so far, in first-seen order, as an int32 view of a per-row growing
        buffer (incremental: only the tokens added since the last call are scanned, no per-step list -> array copy; a
        parked row's new Live rebuilds it from gen, a restarted row starts empty)."""
        d = r.__dict__
        if "_pp_buf" not in d or d["_pp_gen"] is not r.gen:      # rev 8: a rebound gen list (bc_mlx._clone) resets
            d["_pp_seen"], d["_pp_buf"], d["_pp_k"], d["_pp_n"] = set(), np.empty(256, np.int32), 0, 0
            d["_pp_gen"] = r.gen
        n = d["_pp_n"]
        if n < len(r.gen):
            seen, k = d["_pp_seen"], d["_pp_k"]
            for x in r.gen[n:]:
                x = int(x)
                if x not in seen:
                    seen.add(x)
                    if k == len(d["_pp_buf"]):
                        d["_pp_buf"] = np.concatenate([d["_pp_buf"], np.empty(k, np.int32)])
                    d["_pp_buf"][k] = x
                    k += 1
            d["_pp_k"], d["_pp_n"] = k, len(r.gen)
        return d["_pp_buf"][:d["_pp_k"]]

    def _sample(self, rows, logits):
        """Rev 7 (audit SHOULD-FIX 4): ONE vectorised scatter per step instead of a gather / scatter per row. The
        arithmetic is think_steer.OpenAIPresencePenalty._apply's (`logits[:, ids] -= p` in the logits dtype): a
        penalty matrix holding p (cast to the logits dtype; the card's 2.0 / 1.5 are exact in bf16) at every seen id,
        0 elsewhere, subtracted once: x - p on seen ids, x - 0 == x (bit for bit) elsewhere."""
        pens = [self.row_presence(r) for r in rows]
        if not any(pens):
            return self._sample_k(rows, logits)           # rev 5: untouched logits
        mx = self.mx
        ri, ci, pv = [], [], []
        for i, (r, p) in enumerate(zip(rows, pens)):
            if not p:
                continue
            ids = self._seen_ids(r)
            if len(ids):
                ri.append(np.full(len(ids), i, np.int32))
                ci.append(ids)
                pv.append(np.full(len(ids), p, np.float32))
                self._pen_keys.add(r.spec.key)
        if not ri:
            return self._sample_k(rows, logits)
        self.stats["penalised_rows"] = len(self._pen_keys)
        pen = mx.zeros(logits.shape, logits.dtype)
        pen[mx.array(np.concatenate(ri)), mx.array(np.concatenate(ci))] = mx.array(np.concatenate(pv)).astype(
            logits.dtype)
        return self._sample_k(rows, logits - pen)

    def _sample_k(self, rows, logits):
        """Rev 13: per-row top-k. Qwen3.5-4B's card uses top-k 40 thinking-off and 20 thinking-on, and both modes share
        a batch (base / onprobe groups). bc_mlx.Engine._sample takes one top-k per call (BC_FAIL otherwise), so rows
        are sampled in one call per top-k value and put back in batch order. Every step of sample_rows is per row
        (logsumexp, top-p, top-k, temperature, categorical with the row's OWN key), so a row's token does not depend
        on which other rows share the call. One top-k (every Qwen3.5-2B batch) -> the rev 5 call, unchanged."""
        ks = sorted({int(getattr(r.spec, "top_k", 0) or 0) for r in rows})
        if len(ks) <= 1:
            return super()._sample(rows, logits)
        mx = self.mx
        out = [None] * len(rows)
        for k in ks:
            idx = [i for i, r in enumerate(rows) if int(r.spec.top_k) == k]
            sub = super()._sample([rows[i] for i in idx], mx.take(logits, mx.array(np.asarray(idx, np.int32)), axis=0))
            for i, t in zip(idx, sub):
                out[i] = int(t)
        return out


def presence_ref_sampler(penalty: float):
    """Reference for the GPU / CPU penalty parity: a state_steer.generate_one sampler (logprobs (V,) -> id, greedy) that
    applies think_steer.OpenAIPresencePenalty exactly as mlx_vlm's decode loop calls it (process_last_token with the
    previous generated token, then argmax). For greedy decoding the per-row logsumexp shift does not move the argmax."""
    import think_steer as TS
    proc = TS.OpenAIPresencePenalty(penalty)
    last: List[int] = []

    def f(lp):
        x = np.asarray(lp, np.float32)[None]
        x = proc.process_last_token(last[-1], x) if last else proc(np.asarray([], np.int64), x)
        t = int(np.argmax(x[0]))
        last.append(t)
        return t
    return f


def peak_estimate(d: dict, weights_gb: float, kv_fail: int, max_rows: int, vocab: int, transient: float = 0.48,
                  other_gb: float = 0.6) -> dict:
    """UPPER-BOUND peak model (GB), calibrated on the 2026-12-06 11:15 gate. q35_mlx.estimate (weights 4.3 + KV /
    state at the fail line + sampling 0.38 + 0.6) predicted 9.12 for that ceiling probe; MLX measured 10.58 (+1.46):
      (1) the probe forked 34 rows on an empty batch: 341k token-rows = 4.19 GB, not the 312k line (+0.36);
      (2) drops are gathers holding the old AND new KV / state until evaluated; rev 6-8 dropped rows one by one
          (4 parks + 4 restarts) and the 256-slot growth concatenates per layer (old + new) (~ +0.8-1.0);
      (3) a restarted row re-prefills ~8.3k tokens (cache + chunk activations) while 30 rows are live (~ +0.2).
    Model: weights + KV_fail x (1 + transient) + max_rows x vocab x 24 B + other. transient 0.48 is fitted to the
    gate's 34-row fork, which held 4.19 GB of KV: 4.3 + 4.19 x 1.48 + 0.38 + 0.6 = 11.48, an UPPER bound on the
    10.58 measured (the KV term in the gate was the 341k fork, above the line). Rev 9's single filter per check only
    lowers the real transient; this is not modelled (no GPU measurement yet), so the formula stays an upper bound.
    Defaults 64 rows, vocab 248,320, 12,288 B per token-row (decimal GB): 312k -> 10.96, 270k -> 10.19, 230k -> 9.46
    (= 8.81 GiB; the gate is 10.5 GiB)."""
    kv = kv_fail * d["kv_token_bytes"] / 1e9
    samp = max_rows * vocab * 4 * 6 / 1e9
    tot = weights_gb + kv * (1 + transient) + samp + other_gb
    # every *_gb term is DECIMAL GB (bytes / 1e9; the 4.3 / 0.6 constants were fitted in that unit); total_gib is the
    # same total in GiB (bytes / 2**30), the unit of the gate (rev 11)
    return dict(units="*_gb: decimal GB (bytes/1e9); total_gib: GiB (bytes/2**30)", weights_gb=weights_gb,
                kv_state_fail_line_gb=round(kv, 3), transient_gb=round(kv * transient, 3), sampling_gb=round(samp, 3),
                other_gb=other_gb, total_gb=round(tot, 2), total_gib=round(tot * 1e9 / 2 ** 30, 2),
                transient_factor=transient)


# ------------------------------------------------------------------------------------------------- divergence evidence
def decision_margin(logits_row, tok_a: int, tok_b: int, temp: float, top_p: float, top_k: int, seed: int) -> dict:
    """rev 18: why two runs of the same row picked different tokens at one position. Re-creates bc_mlx.sample_rows for
    ONE row on the given (batch-1 reference) logits, in their dtype: logprobs, top-p, top-k, 1 / temperature, and the
    row's keyed Gumbel noise (mx.random.categorical(x, key) = argmax(x + gumbel(key)); `recon_ok` checks that on the
    spot). Returns the plain logit margin top1 - top2 and the DECISION margin |score_a - score_b|: how far the two
    candidates' perturbed scores were apart. For greedy rows (temp 0) it is |logit_a - logit_b|. A filtered-out
    candidate (-inf) gives an infinite margin (no rounding can pick it: a bug)."""
    import mlx.core as mx
    from mlx_vlm.sample_utils import apply_top_k, clamp_temperature
    x = logits_row if hasattr(logits_row, "dtype") and not isinstance(logits_row, np.ndarray) else mx.array(
        np.asarray(logits_row, np.float32))
    x = x.reshape(1, -1)
    xf = np.array(x.astype(mx.float32))[0]
    srt = np.sort(xf)
    top12 = float(srt[-1] - srt[-2])
    if not temp or temp <= 0:
        sa, sb = float(xf[tok_a]), float(xf[tok_b])
        return dict(top12=top12, dm=abs(sa - sb), recon_tok=int(np.argmax(xf)), recon_ok=True, sampled=False)
    lp = x - mx.logsumexp(x, axis=-1, keepdims=True)
    if 0 < top_p < 1:
        lp = M.top_p_rows(mx, lp, mx.array(np.asarray([[top_p]], np.float32)))
    if top_k and top_k > 0:
        lp = apply_top_k(lp, int(top_k))
    scaled = lp[0] * (1.0 / clamp_temperature(float(temp)))
    key = mx.random.key(int(seed))
    g = mx.random.gumbel(shape=scaled.shape, key=key)
    score = np.array((scaled + g).astype(mx.float32))
    cat = int(mx.random.categorical(scaled, key=key).item())
    sa, sb = float(score[tok_a]), float(score[tok_b])
    dm = float("inf") if not (np.isfinite(sa) and np.isfinite(sb)) else abs(sa - sb)
    return dict(top12=top12, dm=dm, recon_tok=cat, recon_ok=bool(cat == int(np.argmax(score))), sampled=True)


DRIFT_MARGIN = 1.0       # the project's rule: a divergence with margin >= 1.0 is a suspected bug


def classify_divergences(first_diffs: Sequence, margins: Sequence, n16: int = 16, n64: int = 64) -> dict:
    """rev 18: the project's rule for stored rows that diverge. Every divergence must be DRIFT (a measured decision
    margin < DRIFT_MARGIN; an unmeasured one counts as a suspected bug), and then the audited thresholds apply: rows
    identical over their first 16 tokens >= 0.75 AND over their first 64 >= 0.375. Reports the median divergence
    offset. `margins` has one entry per row (None for rows that never diverge)."""
    rows = len(first_diffs)
    div = [(fd, m) for fd, m in zip(first_diffs, margins) if fd is not None]
    bug = [m for fd, m in div if m is None or not (m < DRIFT_MARGIN)]
    f16 = float(np.mean([fd is None or fd >= n16 for fd in first_diffs])) if rows else 1.0
    f64 = float(np.mean([fd is None or fd >= n64 for fd in first_diffs])) if rows else 1.0
    offs = sorted(fd for fd, _ in div)
    med = None if not offs else float(np.median(offs))
    ok = not bug and f16 >= 0.75 and f64 >= 0.375
    return dict(ok=bool(ok), n_div=len(div), n_bug=len(bug), first16=f16, first64=f64, median_offset=med,
                rule=f"all divergences drift (decision margin < {DRIFT_MARGIN}), first-16 >= 0.75, first-64 >= 0.375")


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

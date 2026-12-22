"""rev 25 (LIVE FAILURE 2026-12-07, Gemma-4-E2B step0: BC_MEM_FAIL in the thinking-on probe with FEW rows and SMALL
token-rows, parks jumping by dozens to hundreds inside ONE decode step, MLX active 4.9 -> 9.1 GiB): the park /
re-admit storm, and its bound.

CAUSE (reproduced on CPU with a tiny Gemma-4, test_sm_park): for an engine whose per-row capacity carries a fixed
per-row state in KV-token equivalents (Gemma-4: the sliding-window KV, state_tok 1,024 on E2B; Qwen3.5: the GDN state,
1,572-1,590), bc_mlx.Engine.run admits a PARKED row with glen = cap_round(max(len(row), cur_len) + margin), i.e.
WITHOUT the row's own state, while the budget check right after the admission (sm_mlx.RestartMixin._enforce_budget)
counts rows x (slots + state + 256). mlx_vlm's BatchKVCache.filter trims the common left padding when a row leaves, so
once the longest row is parked the remaining rows' slots (cur_len) drop below the parked row's length: the next
admission passes (state not counted), the check fails by the state, the same row is parked again, and the loop
repeats WITHOUT a decode step in between -- every turn a full re-prefill of the parked row (prompt + every generated
token) plus a cache extend / filter whose lazy graph is never evaluated, so MLX active memory climbs until the guard /
BC_MEM_FAIL. Qwen3 / MiniCPM5 (no per-row state: admission and check agree) cannot loop; Qwen3.5 and Gemma can
(Qwen3-0.6B ran fine). Prefill chunks run the decoder only (no LM head: no full-sequence logits); logits are computed
for the final column only.

BOUND (ParkBoundMixin, mixed in before the engine):
  1. the admission margin covers a parked row's REAL post-prefill capacity (slots by the engine's own rule + the
     state) plus one growth step, and the state for any row into an empty batch: admission and the budget check
     agree, so a re-admitted row is not parked again for its own size (rev 26, audit M2: Qwen3.5 slots are n + 255
     after a prefill, not cap_round(n); rev 25 re-prefilled such a row on every decode step);
  2. after any park / restart, NO admission (into a non-empty batch) until the next decode step: at most one
     admission wave -- one re-prefill -- per decode step, and every turn of the loop makes decode progress;
  3. after a park the trimmed caches are evaluated (mx.eval), so no lazy chain of extend / filter copies survives.
Scheduling only: which rows share a forward changes, the keyed per-row RNG keeps every draw (tokens equal the
unparked run up to bf16 batch-shape noise; exact on CPU float32 in the tests). Stats: parks_max_per_step,
admits_blocked, admit_waves.
"""
from __future__ import annotations


class ParkBoundMixin:
    GROW = 256                                          # sm_mlx.GROW: one growth step per row before the next check

    def _pred_cap(self, n: int) -> int:
        """rev 26 (audit M2): the capacity a row of n tokens has right after its prefill (KV slots + state), by the
        engine's own slot rule: Gemma (BatchKVCache) cap_round(n) slots; card Qwen3.5 overrides it (n + 255 slots,
        measured). test_sm_park checks the rule against real prefills."""
        st = int((self.__dict__.get("d") or {}).get("state_tok", 0) or 0)
        return ((int(n) + 255) // 256) * 256 + st

    @property
    def margin(self):
        d = self.__dict__
        base = d.get("_margin_base", 0)
        steps = d.get("stats", {}).get("steps", 0)
        if d.get("_n_live", 0) and d.get("_park_step") == steps:
            d["stats"]["admits_blocked"] = d["stats"].get("admits_blocked", 0) + 1
            return base + 10 ** 9                       # 2. no admission until the next decode step
        st = int((d.get("d") or {}).get("state_tok", 0) or 0)
        parked = [s for pg in d.get("parked", []) for s in pg]
        if parked:
            # 1. (rev 26) a parked row is admitted only if the batch can hold it at its REAL post-prefill capacity plus
            #    one growth step: glen = cap_round(max(len, cur) + margin) >= _pred_cap(len) + GROW for every parked row
            return max(base, max(self._pred_cap(len(s.tokens)) + self.GROW - len(s.tokens) for s in parked))
        if not d.get("_n_live", 0) and st:
            return max(base, st + 255 + self.GROW)      # 1. empty batch: the row's own state (+ slot rounding)
        return base

    @margin.setter
    def margin(self, v):
        self.__dict__["_margin_base"] = int(v)

    def _prefill(self, specs):
        self.stats["admit_waves"] = self.stats.get("admit_waves", 0) + 1
        return super()._prefill(specs)

    def _enforce_budget(self, caches, live, controller):
        p0 = self.stats.get("parks", 0) + self.stats.get("restarts", 0)
        caches, live = super()._enforce_budget(caches, live, controller)
        steps = self.stats.get("steps", 0)
        n = self.stats.get("parks", 0) + self.stats.get("restarts", 0) - p0
        per = self.__dict__.setdefault("_parks_at", {})
        if n:
            self.__dict__["_park_step"] = steps
            per[steps] = per.get(steps, 0) + n
            self.stats["parks_max_per_step"] = max(self.stats.get("parks_max_per_step", 0), per[steps])
            if caches is not None:
                self.mx.eval([c.state for c in caches])  # 3. materialise the trimmed caches
        self.__dict__["_n_live"] = len(live) if caches is not None else 0
        self.__dict__["_cap_now"] = self._capacity(caches) if (caches is not None and live) else 0
        return caches, live

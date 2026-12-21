"""branch_compare MLX decoder: K branches per question in ONE continuous batch, sharing the prompt KV.

Design (README "Decoder"):
  * Cache: mlx_vlm's own BatchKVCache per layer (models/cache.py:1560; built with generate/ar._make_cache exactly as
    BatchGenerator does), left-padded rows, per-row RoPE offsets. Operations used, all mlx_vlm public methods:
      prefill  every UNIQUE input[:-1] of the admitted rows once (left-padded batch, column chunks, no LM head)
      fork     cache.filter(index array with repeats) -> each row gets its own COPY of the shared prefix KV
               (a gather: rows never alias)
      final    one forward of every row's last input token (the answer-start column, or the last forced token of a
               rewound / cloned row) -> per-row push at that column -> first sampled token
      decode   one token per live row per step; finished rows leave with cache.filter(keep)
      clone    cache.filter(index array where dst -> src): an exact copy of src's KV row (option c)
      refill   new groups join with cache.extend (BatchKVCache.extend: right-justified, padding on the left)
    Rewind (option a) is NOT done in the cache: the rewound branch is a NEW row whose input is prompt + the kept
    prefix (re-prefilled), so its push lands at the prefix's last column exactly as AnswerStartAdd / FadingAdd do.
  * Sampling: mlx_backend.generate's sampler (make_sampler(temp, top_p, top_k): top-p, then top-k, then
    categorical(logprobs * 1/temp); sample_utils.py:30-110) per row with that row's own temperature / top-p and a
    PER-ROW KEY = key_seed(stream hash, generated position) (bc_core.key_seed). A branch's draws therefore do not
    depend on the batch, so derived options and re-prefilled continuations reproduce it (up to bf16 batch-shape
    noise, AGENTS.md "Numerics").
  * Push: the qset nudge (v_hard L11 raw = alpha 1) at the OUTPUT of decoder layer L through the backend's own
    per-layer control (mlx_backend._steerable_class); h + (v * alpha * w).astype(h.dtype) on rows with w != 0, h
    untouched elsewhere (FadingAdd's arithmetic, fu_mlx.py). Prefill chunks are never pushed.
  * Stop ids / caps / gate: the pair's final stop set (stop_tokens.json), cap = generated tokens incl. a forced
    prefix; val off rows get the 800-token loop gate (loop_gate.flag's rule at token 800).
  * Groups: the rows of one question (its branches) are admitted together and decode in LOCKSTEP; a controller
    sees each group after every step and may stop rows or clone one row into another.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import bc_core as B
from steering.interventions import Intervention

# ---------------------------------------------------------------------------------------------------- sampling
def top_p_rows(mx, logprobs, top_p):
    """mlx_vlm sample_utils.apply_top_p (l.315-333) with a per-row top_p column (B, 1) (float32)."""
    sorted_lp = mx.sort(logprobs, axis=-1)
    sorted_probs = mx.exp(sorted_lp.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total).sum(axis=-1, keepdims=True)
    thr = mx.take_along_axis(sorted_lp, num_dropped, axis=-1)
    return mx.where(logprobs < thr, -float("inf"), logprobs)


def sample_rows(mx, logits, temps: Sequence[float], top_ps: Sequence[float], top_k: int, seeds: Sequence[int]):
    """Per-row make_sampler semantics with per-row keys. logits (B, V) -> tokens (B,). temp 0 -> argmax (greedy).
    Order as make_sampler: logprobs = logits - logsumexp (ar._sample_batch_tokens), top-p (rows with 0 < p < 1),
    top-k (all rows; one k), categorical(lp * (1 / temp)) with the row's key."""
    from mlx_vlm.sample_utils import apply_top_k, clamp_temperature
    B = logits.shape[0]
    t = np.asarray(temps, np.float64)
    greedy = mx.argmax(logits, axis=-1)
    if np.all(t == 0):
        return greedy
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    p = np.asarray(top_ps, np.float64)
    use_p = (p > 0) & (p < 1)
    if use_p.any():
        pcol = mx.array(np.where(use_p, p, 1.0).astype(np.float32))[:, None]
        filt = top_p_rows(mx, lp, pcol)
        lp = filt if use_p.all() else mx.where(mx.array(use_p)[:, None], filt, lp)
    if top_k and top_k > 0:
        lp = apply_top_k(lp, int(top_k))
    inv = [1.0 / clamp_temperature(float(x)) if x > 0 else 1.0 for x in t]
    keys = mx.stack([mx.random.key(int(s)) for s in seeds])
    scaled = mx.stack([lp[i] * inv[i] for i in range(B)])      # python-float scalar per row, as make_sampler

    def one(x, k):
        return mx.random.categorical(x, key=k)
    tok = mx.vmap(one, in_axes=(0, 0))(scaled, keys)
    if np.all(t > 0):
        return tok
    return mx.where(mx.array(t > 0), tok, greedy)


# ------------------------------------------------------------------------------------------------------- push
class RowPush(Intervention):
    """alpha * w_b * v at the output of one layer, per row; W (numpy (B,)) is set by the engine before every forward
    (None / all zero = untouched)."""
    positions = "generated"

    def __init__(self, vec: np.ndarray):
        self.vec = np.asarray(vec, np.float32)
        self.W: Optional[np.ndarray] = None
        self._dev: Dict = {}

    def _v(self, mx, w: float, dtype):
        key = (float(w), dtype)
        if key not in self._dev:
            if len(self._dev) > 256:
                self._dev.clear()
            self._dev[key] = (mx.array(self.vec) * float(w)).astype(dtype)
        return self._dev[key]

    def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
        import mlx.core as mx
        W = self.W
        if W is None or not np.any(W):
            return h
        if len(W) != h.shape[0]:
            raise RuntimeError(f"BC_PUSH_FAIL push weights for {len(W)} rows, batch has {h.shape[0]}")
        V = mx.stack([self._v(mx, w, h.dtype) if w != 0 else mx.zeros((h.shape[-1],), h.dtype) for w in W])
        on = mx.array(np.asarray(W) != 0)
        return mx.where(on[:, None, None], h + V[:, None, :], h)


# ------------------------------------------------------------------------------------------------------- rows
@dataclass
class RowSpec:
    key: str                     # unique row key
    group: str                   # question id (rows of a group decode in lockstep)
    branch: int                  # index within the group
    tokens: List[int]            # prompt + forced generated prefix
    n_prompt: int
    stream: str                  # RNG stream name
    temp: float
    top_p: float
    top_k: int
    cap: int                     # max generated tokens (forced prefix included)
    push: Optional[Tuple[float, Optional[float]]] = None   # (alpha, fade D | None = push position only)
    gate: Optional[Tuple[int, int, int]] = None            # (at, n, min_repeats)
    thinking: bool = False
    pre: Optional[dict] = None   # a finished record: never decoded, only seen by the controller
    meta: dict = field(default_factory=dict)
    resume: Optional[dict] = None   # a PARKED row re-admitted: {n_dec, push_k, n_forced} carried over


@dataclass
class Live:
    spec: RowSpec
    gen: List[int]
    h: int                       # stream hash
    text: B.IncText
    push_k: int = 0
    n_dec: int = 0               # tokens THIS row decoded (fair cost; a clone copies tokens without decoding them)
    next_tok: Optional[int] = None
    finish: Optional[str] = None
    record: Optional[dict] = None


class Engine:
    """See the module docstring. `b`: an MLXBackend (lm, layers, _control, tokenizer); `piece`: bc_core.PieceBytes;
    `make_rec(live) -> dict` scores a finished row; `controller(group_rows, now) -> [actions]` with actions
    ("stop", branch, reason) and ("clone", dst branch, src branch)."""

    def __init__(self, b, piece, stop_ids, seed: int, make_rec: Callable, push_layer: Optional[int] = None,
                 push_vec: Optional[np.ndarray] = None, max_rows: int = 48, kv_budget: int = 40000,
                 prefill_step: int = 512, admit_rows: int = 24, admit_margin: int = 256, fail_factor: float = 1.3,
                 fail_token_rows: Optional[int] = None, log: Callable = print, clock=time.time):
        import mlx.core as mx
        self.mx, self.b, self.piece = mx, b, piece
        self.stop = set(int(x) for x in stop_ids)
        self.seed = int(seed)
        self.make_rec = make_rec
        self.max_rows, self.kv_budget, self.prefill_step, self.admit_rows = max_rows, kv_budget, prefill_step, admit_rows
        self.margin = int(admit_margin)        # growth headroom per row assumed at admission
        # rows x KV capacity above this -> BC_MEM_FAIL. ABSOLUTE (review rev 3 S3): a retry with a smaller budget does
        # not lower it; default fail_factor x budget
        self.fail_tr = int(fail_token_rows) if fail_token_rows else int(fail_factor * kv_budget)
        self.log, self.clock = log, clock
        self.push = None
        self.push_layer = push_layer
        if push_vec is not None:
            self.push = RowPush(push_vec)
        self.parked_groups: set = set()        # groups that had a row (or all rows) parked at least once
        self.stats = dict(steps=0, decode_tokens=0, prefill_tokens=0, final_rows=0, clones=0, stops=0, peak_rows=0,
                          wall=0.0, admits=0, peak_gb=0.0, parks=0, group_parks=0, budget_warn=0,
                          max_token_rows=0)

    # ------------------------------------------------------------------ helpers
    def _lm(self):
        return self.b.lm

    def _install(self):
        if self.push is not None:
            self.b._clear_controls()
            self.b._control(int(self.push_layer)).intervention = self.push

    def _uninstall(self):
        self.b._clear_controls()

    def _set_w(self, rows: Sequence[Live]):
        if self.push is None:
            return
        W = np.zeros(len(rows), np.float64)
        for i, r in enumerate(rows):
            if r.spec.push is not None:
                alpha, fade = r.spec.push
                W[i] = float(alpha) * B.push_weight(r.push_k, fade)
        self.push.W = W

    def _clear_w(self):
        if self.push is not None:
            self.push.W = None

    def _sample(self, rows: Sequence[Live], logits):
        if len({r.spec.top_k for r in rows}) > 1:
            raise RuntimeError("BC_FAIL rows with different top_k in one batch")
        seeds = [B.key_seed(r.h, len(r.gen)) for r in rows]
        tok = sample_rows(self.mx, logits, [r.spec.temp for r in rows], [r.spec.top_p for r in rows],
                          rows[0].spec.top_k if rows else 0, seeds)
        self.mx.eval(tok)
        return tok.tolist()

    def _accept(self, r: Live, tok: int) -> None:
        """Append one sampled token (mlx_vlm GenerationBatch.next order: stop first, then the cap) + the gate."""
        if tok in self.stop:
            r.finish = "stop"
            return
        r.gen.append(int(tok))
        r.text.append(int(tok))
        r.next_tok = int(tok)
        r.n_dec += 1
        if len(r.gen) >= r.spec.cap:
            r.finish = "length"
            return
        g = r.spec.gate
        if g is not None and len(r.gen) == g[0] and B.gate_flag(r.gen, g[0], g[1], g[2]):
            r.finish = "loop_gate"

    def _new_live(self, s: RowSpec) -> Live:
        gen = list(s.tokens[s.n_prompt:])
        t = B.IncText(self.piece)
        for x in gen:
            t.append(x)
        lv = Live(s, gen, B.stream_hash(self.seed, s.group, s.stream), t)
        if s.resume is not None:
            lv.n_dec, lv.push_k = int(s.resume["n_dec"]), int(s.resume["push_k"])
        return lv

    # ------------------------------------------------------------------ prefill
    def _prefill(self, specs: Sequence[RowSpec]):
        """-> (caches for these rows, Live rows with their first token sampled)."""
        mx = self.mx
        from mlx_vlm.generate.ar import _make_cache
        lm = self._lm()
        uniq: Dict[Tuple[int, ...], int] = {}
        idx = []
        for s in specs:
            if len(s.tokens) < 2:
                raise RuntimeError(f"BC_FAIL row {s.key}: input shorter than 2 tokens")
            k = tuple(s.tokens[:-1])
            idx.append(uniq.setdefault(k, len(uniq)))
        U = list(uniq)
        L = max(len(u) for u in U)
        pad = [L - len(u) for u in U]
        x = np.zeros((len(U), L), np.int32)
        for i, u in enumerate(U):
            x[i, pad[i]:] = u
        caches = _make_cache(lm, pad)
        self._clear_w()
        xa = mx.array(x)
        for s0 in range(0, L, self.prefill_step):
            lm.model(xa[:, s0:s0 + self.prefill_step], caches)
            mx.eval([c.state for c in caches])
        self.stats["prefill_tokens"] += int(sum(len(u) for u in U))
        ia = mx.array(np.asarray(idx, np.int32))
        for c in caches:
            c.filter(ia)
        rows = [self._new_live(s) for s in specs]
        last = mx.array(np.asarray([[s.tokens[-1]] for s in specs], np.int32))
        self._set_w(rows)
        out = lm(last, cache=caches)
        logits = (out.logits if hasattr(out, "logits") else out)[:, -1, :]
        self._clear_w()
        toks = self._sample(rows, logits)
        for r, t in zip(rows, toks):
            r.push_k += 1
            self._accept(r, t)
        self.stats["final_rows"] += len(rows)
        return caches, rows

    # ------------------------------------------------------------------ run
    def run(self, groups: Sequence[Sequence[RowSpec]], controller: Optional[Callable] = None,
            on_group_done: Optional[Callable] = None) -> Dict[str, List[dict]]:
        """Decode every group; returns {group: [record per branch]} (pre rows keep their record). Groups are admitted
        in the given order (the caller length-sorts them)."""
        mx = self.mx
        t0 = self.clock()
        pending = list(groups)
        self.parked: List[List[RowSpec]] = []      # parked rows / whole lockstep groups, re-admitted as units
        live: List[Live] = []
        caches = None
        gstate: Dict[str, Dict[int, Live]] = {}        # group -> branch -> Live (finished ones keep their record)
        done: Dict[str, List[dict]] = {}
        events: Dict[str, List[dict]] = {}
        self._install()
        try:
            while pending or live or self.parked:
                # ---- admission (whole groups; KV budget on the padded length). Parked rows first, when they fit
                cur_len = self._capacity(caches) if (caches is not None and live) else 0   # allocated KV slots
                adm: List[RowSpec] = []
                for pg in list(self.parked):
                    need = len(live) + len(adm) + len(pg)
                    glen = _cap_round(max([len(s.tokens) for s in pg] + [cur_len]) + self.margin)
                    if (live or adm) and (need > self.max_rows or need * glen > self.kv_budget):
                        continue
                    self.parked.remove(pg)
                    adm.extend(pg)
                    cur_len = max(cur_len, glen - self.margin)
                while pending:
                    g = pending[0]
                    dec = [s for s in g if s.pre is None]
                    need = len(live) + len(adm) + len(dec)
                    glen = _cap_round(max([len(s.tokens) for s in dec] + [cur_len]) + self.margin)
                    if (live or adm) and (need > self.max_rows or need * glen > self.kv_budget
                                          or len(adm) + len(dec) > self.admit_rows):
                        break
                    pending.pop(0)
                    gid = g[0].group
                    gstate[gid] = {}
                    events[gid] = []
                    for s in g:
                        if s.pre is not None:
                            # a pre row's spec carries its REAL sampling / cap / gate (a clone may revive it)
                            lv = Live(s, list(s.pre["token_ids"]), B.stream_hash(self.seed, s.group, s.stream),
                                      B.IncText(self.piece), finish="pre", record=dict(s.pre))
                            for x in lv.gen:
                                lv.text.append(x)
                            gstate[gid][s.branch] = lv
                    adm.extend(dec)
                    cur_len = max(cur_len, glen - self.margin)
                    if not dec:
                        self._finish_group(gid, gstate, done, events, on_group_done)
                if adm:
                    nc, nrows = self._prefill(adm)
                    self.stats["admits"] += 1
                    for r in nrows:
                        gstate[r.spec.group][r.spec.branch] = r
                    if caches is None or not live:
                        caches, live = nc, nrows
                    else:
                        for i_c in range(len(caches)):      # no loop variable keeps a layer of the wave alive
                            caches[i_c].extend(nc[i_c])
                        live = live + nrows
                    del nc                                  # the merged copy is all that stays allocated
                    caches, live = self._after_step(caches, live, gstate, done, events, controller, on_group_done)
                    caches, live = self._enforce_budget(caches, live, controller)
                    continue
                if not live:
                    continue
                # ---- one decode step
                self.stats["peak_rows"] = max(self.stats["peak_rows"], len(live))
                inp = mx.array(np.asarray([[r.next_tok] for r in live], np.int32))
                self._set_w(live)
                out = self._lm()(inp, cache=caches)
                logits = (out.logits if hasattr(out, "logits") else out)[:, -1, :]
                self._clear_w()
                toks = self._sample(live, logits)
                for r, t in zip(live, toks):
                    r.push_k += 1
                    self._accept(r, t)
                self.stats["steps"] += 1
                self.stats["decode_tokens"] += len(live)
                caches, live = self._after_step(caches, live, gstate, done, events, controller, on_group_done)
                caches, live = self._enforce_budget(caches, live, controller)
                if self.stats["steps"] % 256 == 0:
                    self.stats["peak_gb"] = max(self.stats["peak_gb"], peak_gb(mx))
        finally:
            self._clear_w()
            self._uninstall()
            self.stats["wall"] += self.clock() - t0
            self.stats["peak_gb"] = max(self.stats["peak_gb"], peak_gb(mx))
        self.events = events
        return done

    def _after_step(self, caches, live, gstate, done, events, controller, on_group_done):
        """Controller actions, then finished rows leave the batch; finished groups are reported."""
        if controller is not None:
            touched = sorted({r.spec.group for r in live})
            last = self.__dict__.setdefault("_last_seen", {})
            for gid in touched:
                rows = gstate[gid]
                sig = tuple((b, len(r.gen), r.finish) for b, r in sorted(rows.items()))
                if last.get(gid) == sig:            # no new token / finish for this group (an admission step of
                    continue                        # another group): the controller acts once per lockstep time
                last[gid] = sig
                now = max(len(r.gen) for r in rows.values() if r.finish is None) if any(
                    r.finish is None for r in rows.values()) else max(len(r.gen) for r in rows.values())
                for act in controller(gid, rows, now) or []:
                    events[gid].append(dict(t=now, act=list(act)))
                    if act[0] == "stop":
                        r = rows[act[1]]
                        if r.finish is None:
                            r.finish = "stopped"
                            self.stats["stops"] += 1
                    elif act[0] == "clone":
                        caches, live = self._clone(caches, live, rows, int(act[1]), int(act[2]))
                    else:
                        raise RuntimeError(f"BC_FAIL unknown controller action {act!r}")
        keep = [i for i, r in enumerate(live) if r.finish is None]
        gone = [r for r in live if r.finish is not None]
        for r in gone:
            if r.record is None:
                r.record = self.make_rec(r)
        if len(keep) < len(live):
            if keep:
                ka = self.mx.array(np.asarray(keep, np.int32))
                for c in caches:
                    c.filter(ka)
                live = [live[i] for i in keep]
            else:
                live, caches = [], None
        for gid in {r.spec.group for r in gone}:
            if all(x.finish is not None for x in gstate[gid].values()) and gid not in done:
                self._finish_group(gid, gstate, done, events, on_group_done)
        return caches, live

    def _capacity(self, caches) -> int:
        """ALLOCATED KV slots per row (BatchKVCache grows in steps of 256; review S1), not the logical length."""
        c = caches[0]
        k = getattr(c, "keys", None)
        return int(k.shape[2]) if k is not None else int(c.size())

    def _resume_spec(self, r: "Live") -> RowSpec:
        s = r.spec
        n_forced = s.resume["n_forced"] if s.resume is not None else len(s.tokens) - s.n_prompt
        return RowSpec(**{**s.__dict__, "tokens": list(s.tokens[:s.n_prompt]) + list(r.gen),
                          "resume": dict(n_dec=r.n_dec, push_k=r.push_k, n_forced=n_forced)})

    def _drop(self, caches, live, idx):
        keep = [j for j in range(len(live)) if j not in set(idx)]
        ka = self.mx.array(np.asarray(keep, np.int32))
        for c in caches:
            c.filter(ka)
        return caches, [live[j] for j in keep]

    def _enforce_budget(self, caches, live, controller):
        """rows x ALLOCATED KV capacity <= kv_budget at every step (BatchKVCache pads every row to the longest one):
          1. park the longest UNPUSHED row of a FREE group (no controller, or controller.free(gid): no lockstep decision
             pending). A pushed row is never parked: the re-prefill would not re-apply pushes inside its prefix.
          2. else park a whole LOCKSTEP group whose live rows are all unpushed (option c): its rows leave together and
             come back together (same length, so lockstep holds), if another group stays in the batch.
          3. else, above fail_factor x budget: BC_MEM_FAIL (loud stop before the memory fail line; review S2).
        A parked row / group is re-admitted as prompt + its tokens (re-prefilled; keyed RNG, push offset and decoded
        count carry over, so its continuation is the same up to bf16 noise)."""
        free_fn = getattr(controller, "free", lambda g: True) if controller is not None else (lambda g: True)

        def tr():
            return len(live) * self._capacity(caches) if caches is not None else 0
        while caches is not None and len(live) > 1 and tr() > self.kv_budget:
            free = [i for i, r in enumerate(live) if r.spec.push is None and free_fn(r.spec.group)]
            if free:
                i = max(free, key=lambda j: len(live[j].gen) + live[j].spec.n_prompt)
                self.parked.append([self._resume_spec(live[i])])
                self.parked_groups.add(live[i].spec.group)
                caches, live = self._drop(caches, live, [i])
                self.stats["parks"] += 1
                continue
            groups: Dict[str, List[int]] = {}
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
            break
        self.stats["max_token_rows"] = max(self.stats["max_token_rows"], tr())
        if caches is not None and tr() > self.kv_budget:
            if len(live) > 1 and tr() > self.fail_tr:
                raise RuntimeError(f"BC_MEM_FAIL {len(live)} rows x KV capacity {self._capacity(caches)} = {tr()} token-"
                                   f"rows > the fail line {self.fail_tr} (kv budget {self.kv_budget}); no row or group "
                                   f"can be parked (pushed undecided lockstep rows)")
            if not self.stats["budget_warn"]:
                self.log(f"BC_MEM_WARN {len(live)} rows x {self._capacity(caches)} > kv budget {self.kv_budget}")
            self.stats["budget_warn"] += 1
        return caches, live

    def _finish_group(self, gid, gstate, done, events, on_group_done):
        rows = gstate[gid]
        recs = []
        for br in sorted(rows):
            r = rows[br]
            if r.record is None:
                r.record = self.make_rec(r)
            recs.append(r.record)
        done[gid] = recs
        if on_group_done is not None:
            on_group_done(gid, recs, events.get(gid, []))
        del gstate[gid]

    def _clone(self, caches, live, rows: Dict[int, Live], dst: int, src: int):
        """Row `dst` becomes an exact copy of row `src` (tokens, text, push state, KV row); it keeps its own stream.
        src finished -> dst becomes a finished copy of its record (re-keyed). dst finished and src live -> dst
        re-enters the batch as a copy of src."""
        S, D = rows[src], rows[dst]
        self.stats["clones"] += 1
        if S.finish is not None:
            rec = dict(S.record if S.record is not None else self.make_rec(S))
            rec.update(key=D.spec.key, branch=D.spec.branch, stream=D.spec.stream, cloned_from=S.spec.branch,
                       n_dec=D.n_dec)
            if D.finish is None:
                D.finish = "cloned_finished"
            D.gen, D.record = list(S.gen), rec
            D.text = B.IncText(self.piece)          # the controller reads views from the text: rebuild it
            for x in D.gen:
                D.text.append(x)
            D.push_k = S.push_k
            return caches, live
        si = next(i for i, r in enumerate(live) if r is S)
        if D.finish is None:
            di = next(i for i, r in enumerate(live) if r is D)
            idx = list(range(len(live)))
            idx[di] = si
        else:
            idx = list(range(len(live))) + [si]
            D.finish, D.record = None, None
            live = live + [D]
        ia = self.mx.array(np.asarray(idx, np.int32))
        for c in caches:
            c.filter(ia)
        D.gen = list(S.gen)
        D.text = B.IncText(self.piece)
        for x in D.gen:
            D.text.append(x)
        D.push_k, D.next_tok = S.push_k, S.next_tok
        # dst keeps its own sampling / cap / gate / stream (its real spec) and takes src's push and prompt+tokens
        D.spec = RowSpec(**{**D.spec.__dict__, "push": S.spec.push, "pre": None,
                            "tokens": list(S.spec.tokens[:S.spec.n_prompt]) + list(S.gen),
                            "n_prompt": S.spec.n_prompt, "resume": None})
        if D.spec.top_k != S.spec.top_k or D.spec.cap <= 0:
            raise RuntimeError(f"BC_FAIL clone {S.spec.key} -> {D.spec.key}: destination spec is not a real row")
        return caches, live


def _cap_round(n: int, step: int = 256) -> int:
    """KV slots BatchKVCache allocates for n tokens (models/cache.py: grows in steps of 256)."""
    return ((int(n) + step - 1) // step) * step


def peak_gb(mx) -> float:
    f = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
    try:
        return float(f()) / 1e9 if f else 0.0
    except Exception:                    # noqa: BLE001
        return 0.0


def reset_peak(mx) -> None:
    f = getattr(mx, "reset_peak_memory", None) or getattr(getattr(mx, "metal", None), "reset_peak_memory", None)
    if f:
        f()


# ------------------------------------------------------------------------------------------------- controllers
def views_of(rows: Dict[int, Live], cmp: B.Cmp, live_final: Callable[[Live], Optional[object]]) -> List[B.BranchView]:
    """Partial views of a group's branches (finished rows: complete, with their final value)."""
    out = []
    for br in sorted(rows):
        r = rows[br]
        fin = r.finish is not None
        final = None
        if fin:
            rec = r.record if r.record is not None else None
            final = live_final(r) if rec is None else B.rec_final(rec)
        out.append(B.text_view(r.text.text, r.text.ends, cmp.view_rule, final, fin))
    return out


class MajorityController:
    """Option (c): at every event, the majority clique continues and each minority branch becomes a clone of the
    clique's lowest branch (a tie keeps branch 0 and clones it into the others). Logs events / ties."""

    def __init__(self, cmp: B.Cmp, make_rec: Callable, max_events: int = 64):
        self.cmp, self.make_rec, self.max_events = cmp, make_rec, max_events
        self.log: Dict[str, List[dict]] = {}

    def free(self, gid: str) -> bool:              # every later checkpoint is compared in lockstep: never park
        return False

    def __call__(self, gid: str, rows: Dict[int, Live], now: int):
        for r in rows.values():                    # finished rows need their record for the final value
            if r.finish is not None and r.record is None:
                r.record = self.make_rec(r)
        vs = views_of(rows, self.cmp, lambda r: None)
        ev = B.detect(vs, self.cmp)
        if ev is None:
            return []
        lg = self.log.setdefault(gid, [])
        if len(lg) >= self.max_events:
            return []
        kind, clique, tie = B.resolve_majority(vs, ev, self.cmp)
        if kind != "clone":                        # wait for evidence, or every branch finished (the vote decides)
            return []
        brs = sorted(rows)
        src = brs[clique[0]]
        acts = [("clone", brs[i], src) for i in range(len(brs)) if i not in clique]
        lg.append(dict(t=ev.t, now=now, tie=tie, clique=[brs[i] for i in clique], finals_only=ev.finals_only))
        return acts


class DController:
    """Option (d) live: rows = branch 0 off, 1 nudge, 2 on. Variants as bc_core.derive_d; "full" stops nothing."""

    def __init__(self, variant: str, cmp: B.Cmp, piece, make_rec: Callable):
        if variant not in B.D_VARIANTS + ("full",):
            raise ValueError(f"unknown (d) variant {variant!r}")
        self.v, self.piece, self.make_rec = variant, piece, make_rec
        self.cmp = B.Cmp("end", "end", 0) if variant in ("d2e", "d2s", "d2v") else cmp
        self.decided: Dict[str, dict] = {}

    def free(self, gid: str) -> bool:              # nothing left to compare in lockstep
        return self.v in ("full", "d1") or gid in self.decided

    def __call__(self, gid: str, rows: Dict[int, Live], now: int):
        if self.v in ("full", "d1") or gid in self.decided:
            return []
        for r in rows.values():
            if r.finish is not None and r.record is None:
                r.record = self.make_rec(r)
        if self.v == "d2s":                         # raw prediction strings (the reviewer's reference definition)
            if rows[0].finish is not None and rows[1].finish is not None:
                p0, p1 = rows[0].record.get("pred"), rows[1].record.get("pred")
                agree = p0 is not None and p0 == p1
                self.decided[gid] = dict(kind="agree" if agree else "event", t=now)
                return [("stop", 2, "agree")] if agree else []
            return []
        pair = views_of({0: rows[0], 1: rows[1]}, self.cmp, lambda r: None)
        ev = B.detect(pair, self.cmp)
        if ev is None:
            if rows[0].finish is not None and rows[1].finish is not None:
                self.decided[gid] = dict(kind="agree", t=now)
                return [("stop", 2, "agree")]
            return []
        if self.v in ("d2", "d2e", "d2v"):
            self.decided[gid] = dict(kind="event", t=ev.t)
            return [("stop", 0, "event"), ("stop", 1, "event")] if self.v == "d2" else []
        # d3: lookahead on on's numbers known so far
        on = rows[2]
        known = [(v, B.known_at(c, on.text.ends)) for v, c in B.checkpoints(on.text.text, "any",
                                                                             closed_all=on.finish is not None)]
        cand = B._event_values(pair, ev)
        hits = [i for i, v in enumerate(cand) if v is not None and any(kv == v and kt <= ev.t for kv, kt in known)]
        if len(hits) == 1:
            self.decided[gid] = dict(kind="lookahead", t=ev.t, winner=hits[0])
            return [("stop", 1 - hits[0], "lookahead"), ("stop", 2, "lookahead")]
        self.decided[gid] = dict(kind="event", t=ev.t)
        return [("stop", 0, "event"), ("stop", 1, "event")]
# BC_SPEEDUP_BEGIN rev 5: views_of on the incremental parse (bc_core.inc_text_view). Exact; outside the content keys.
#     Knob BC_VIEW_CACHE (environment; not in any key): "1" (default) cached, "0" rev 4's full re-parse every call,
#     "check:N" cached AND compared with the full re-parse (views and the nums index) on every N-th call (BC_FAIL on any
#     difference). Parsed by bc_core.view_cache_mode.


def _view_mode():
    return B.view_cache_mode()


_VIEW_CALLS = [0]


def views_of(rows: Dict[int, Live], cmp: B.Cmp, live_final: Callable[[Live], Optional[object]]) -> List[B.BranchView]:
    """Partial views of a group's branches (finished rows: complete, with their final value). Rev 5: the same views
    as rev 4's views_of (bc_core.text_view on the full text), parsed incrementally per row text."""
    mode, every = _view_mode()
    out = []
    for br in sorted(rows):
        r = rows[br]
        fin = r.finish is not None
        final = None
        if fin:
            rec = r.record if r.record is not None else None
            final = live_final(r) if rec is None else B.rec_final(rec)
        if mode == "0":
            out.append(B.text_view(r.text.text, r.text.ends, cmp.view_rule, final, fin))
            continue
        v = B.inc_text_view(r.text, cmp.view_rule, final, fin)
        if mode == "check":
            _VIEW_CALLS[0] += 1
            if _VIEW_CALLS[0] % every == 0:
                ref = B.text_view(r.text.text, r.text.ends, cmp.view_rule, final, fin)
                if v != ref or v._bc_first != B.ViewCache().index(v.nums):
                    raise RuntimeError(f"BC_FAIL view cache (views or nums index) differs from the full parse: row "
                                       f"{r.spec.key} "
                                       f"rule {cmp.view_rule} n_gen {len(r.text.ends)}")
        out.append(v)
    return out
# BC_SPEEDUP_END

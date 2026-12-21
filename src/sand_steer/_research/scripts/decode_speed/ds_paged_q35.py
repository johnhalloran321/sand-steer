"""decode_speed q35paged: the paged KV engine for Qwen3.5 (0.8B / 2B: 24 layers, attention at 3, 7, ..., 23, the other
18 Gated DeltaNet layers). Design: research-notes/patches/decode_speed/q35_paged_dd/REPORT.md, sec. Q4 / Q6.

ADDS ONLY. ds_paged.py, ds_speedups.py, sm_park.py, q35_mlx.py, sm_mlx.py and sm_q35.py are NOT edited (their shas, and
every key that hashes them, stay as they are). Everything below extends them by subclassing, and by module-attribute
patches that exist only inside the context managers of this module (restored on exit; every wrapped function carries
__wrapped__, so inspect.getsource -- which stage keys hash -- still sees the original).

WHAT IT IS
  * caches: ONE list in model layer order, two kinds (HybridCaches):
      GDN layer       -> mlx_vlm ArraysCache(size=2): conv window (B, 3, C) + S (B, Hv, Dv, Dk) fp32, in BATCH order;
      attention layer -> ds_paged.PagedLayerCache, ordinal 0..5 into a 6-layer ds_paged.PagedPool (D 256, Hq 8, Hkv 2).
    The GDN kernel reads / writes S in batch order, so the state stays in mlx_vlm's batch arrays (filter = gather,
    extend = concatenate). Only the attention KV is paged.
  * prefill (PagedQ35Mixin._prefill = q35_mlx.Q35Engine._prefill with the copy into blocks): unique prompts in
    sub-waves (ds_paged's padded-slot bound, and q35prof / q35xl's admission cap when that is active), padded mlx_vlm
    prefill (BatchKVCache + ArraysCache), then the attention KV is copied into pool blocks (ds_paged load_batch) and the
    ArraysCaches are kept as the state (their left padding / lengths cleared: decode is unpadded); a single prompt whose
    padded prefill would exceed paged_prefill_tokens goes STRAIGHT into the pool in chunks (ds_paged's chunk path, with a
    fresh batch-1 ArraysCache per GDN layer); fork (filter with repeats: blocks shared, state gathered), GDN injection
    (q35_mlx.Q35Engine._inject, unchanged), answer-start column.
  * final + decode forwards: attention through ds_paged's dispatcher (qwen3_5.language's module-global
    scaled_dot_product_attention); RoPE offset = PagedLayerCache.offset = each row's length; GDN layers unchanged.
  * check_rows after EVERY row operation (prefill fork, admit, retire, clone, park, restart): every state array's
    batch == the view's rows (a GDN layer whose conv window has the wrong batch silently restarts from zeros,
    qwen3_5/language.py:1191-1195), every attention layer on the same view with the right ordinal, no half-applied op.
  * capacity (Engine._capacity, all budget rules): ceil(pool tokens held / rows) + state_tok (1,590 on 0.8B / 2B):
    blocks + the per-row state in KV-token equivalents. Pool: kv_budget - state_tok + 2 blocks per row by default (the
    rows' state is in the budget but not in the pool).
  * parking: re-prefill as today (a saved GDN state would need its KV too); pinned rows never park; ds_paged's pool
    relief (park a free row, else restart the least-progressed pinned row) where the pool runs short.
  * PrefixHandle: a refcounted block table + length + the GDN state at batch 1, valid at exactly that position;
    fork(n) = n rows sharing the blocks (copy-on-write of the partial block) with their own state copies. NOT yet safe
    inside a run: PagedPool.compact keeps only blocks some VIEW references (a handle's blocks would be dropped) and
    pool.gc releases every view but the engine's (an unmerged fork view would be released). Wire it in only with a
    handle-aware compact and with forks merged before the next gc.
  * F2 (ds_q35_plan.uniform_plan) under paged35: inert in DECODE (the left-padded decode path is never taken), but a
    padded prefill chunk of exactly ONE token (B > 1, left padding, Lmax % prefill_step == 1) still takes mlx_vlm's
    "left_padded_decode" path and F2's plan (numerics only). So f2+paged35 is its own variant (ds:f2+paged35) with its
    own parity file; it is not the same as paged35.
  * the park-storm bound (sm_park.ParkBoundMixin) re-derived for blocks + state: PagedParkRuleMixin._pred_cap =
    ceil(n / BS) * BS + state_tok (a row of n tokens holds exactly that after its prefill + answer-start column) and
    GROW = BS. Admission then never admits a parked row the next budget check would park again: glen =
    cap_round(max(len, cur) + margin) >= _pred_cap(len) + BS >= every row's post-admission average capacity + BS (the
    average of rows already <= cur, the new row's = _pred_cap), the projection RestartMixin checks under the paged
    engine (sm_mlx.GROW scoped to BS). Applied only by the switch (paged35_engine), in front of sm_q35's card engine,
    whose own _pred_cap (n + 255 + state, BatchKVCache's slot rule) would otherwise shadow it.

SWITCH (opt-in): register() adds `paged35` (family qwen3.5, an ENGINE switch = a table variant) to ds_speedups at
runtime: SWITCH_FAMILY / ENGINE_SWITCHES / FP_FILES entries, and wrappers of ds_speedups.applied (enters
paged35_engine), check_result / gate_global (paged35 also needs OUT/kernel35.json + OUT/engine35.json under the
current fingerprint). Nothing calls register(): `python ds_paged_q35.py launch <ds_launch args>` is ds_launch with
the switch registered. Not wired into any stage or queue.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import sys
from contextlib import ExitStack, contextmanager
from typing import Dict, List, Optional, Sequence

import numpy as np

# rev 2 (audit M1): the entry points run as `python -I` (no script dir, no PYTHONPATH): this directory first, then
# ds_paths.bootstrap (the stage dirs: qwen35_gdn, sand_models, branch_compare, src, ...), as ds_launch._paths does.
# DS_ROOT (tests from the patch tree) names the repo holding ds_paths.py and the stage code.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("DS_ROOT") or os.path.abspath(os.path.join(HERE, "..", ".."))


def _bootstrap() -> None:
    for p in (HERE, os.path.join(ROOT, "scripts", "decode_speed"), os.path.join(ROOT, "scripts", "sand_models")):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0 if p == HERE else 1, p)
    import ds_paths
    ds_paths.bootstrap(ROOT)
    if sys.path[0] != HERE:                      # ds_paths puts ITS directory first; this file's directory stays first
        if HERE in sys.path:
            sys.path.remove(HERE)
        sys.path.insert(0, HERE)


_bootstrap()
import ds_paged as DP                            # noqa: E402

Q35_ATTN = "mlx_vlm.models.qwen3_5.language"
SWITCH = "paged35"
FAMILY = "qwen3.5"
MODELS = ("qwen3.5-0.8b",)              # user decision 2026-12-13: the switch is for Qwen3.5-0.8B only
GATE_FILES = ("kernel35.json", "engine35.json")
HERE_FILE = os.path.abspath(__file__)


def fp_files() -> tuple:
    """What paged35's fingerprint hashes: ds_paged.py (by name, next to ds_speedups.py), THIS file, and the code this
    module re-implements / extends -- q35_mlx.py (Q35Engine._prefill / _inject) and sm_park.py (the park bound) --
    by absolute path (os.path.join keeps an absolute second part)."""
    import q35_mlx
    import sm_park
    # rev 2 (review): + the check driver, so a changed driver stales kernel35 / engine35 / parity files
    return ("ds_paged.py", HERE_FILE, os.path.join(HERE, "ds_check_q35paged.py"), os.path.abspath(q35_mlx.__file__),
            os.path.abspath(sm_park.__file__))


def fingerprint() -> dict:
    """ds_speedups.fingerprint('paged35') (registered): sha1 of 'paged35' + ds_paged.py + this file, + MLX versions."""
    return register().fingerprint(SWITCH)


# ================================================================================================ attention routing
def attn_modules_hybrid(layers) -> List[str]:
    """ds_paged._attn_modules for hybrid stacks: GDN layers (is_linear) carry no self_attn and are skipped; every
    other layer must have a self_attn from an allowed module (ds_paged.ALLOWED_ATTN_MODULES, read at call time). For a
    stack without is_linear it is ds_paged's rule exactly."""
    mods = []
    for ly in layers:
        if getattr(ly, "is_linear", False):
            continue
        a = getattr(ly, "self_attn", None)
        if a is None:
            raise DP.PagedFail("DS_PAGED_FAIL a decoder layer has no self_attn")
        m = type(a).__module__
        if m not in DP.ALLOWED_ATTN_MODULES:
            raise DP.PagedFail(f"DS_PAGED_FAIL paged KV supports {DP.ALLOWED_ATTN_MODULES} only, not {m}")
        if m not in mods:
            mods.append(m)
    if not mods:
        raise DP.PagedFail("DS_PAGED_FAIL no attention layer to page")
    return mods


attn_modules_hybrid._ds_q35 = True


@contextmanager
def q35_allowed():
    """For the duration: qwen3_5.language joins ds_paged.ALLOWED_ATTN_MODULES and ds_paged._attn_modules (looked up
    as a module global by paged_attention_installed) skips GDN layers. Restored on exit; nesting is a no-op."""
    if getattr(DP._attn_modules, "_ds_q35", False):
        yield
        return
    old_mods, old_fn = DP.ALLOWED_ATTN_MODULES, DP._attn_modules
    DP.ALLOWED_ATTN_MODULES = tuple(old_mods) + ((Q35_ATTN,) if Q35_ATTN not in old_mods else ())
    DP._attn_modules = attn_modules_hybrid
    try:
        yield
    finally:
        DP.ALLOWED_ATTN_MODULES, DP._attn_modules = old_mods, old_fn


# ================================================================================================== hybrid caches
def _arrays_cache_cls():
    from mlx_vlm.models.cache import ArraysCache
    return ArraysCache


class HybridCaches:
    """The layout of one engine `caches` list: model layer index -> GDN ArraysCache or PagedLayerCache (ordinal = its
    rank among the attention layers). Host bookkeeping only; the list itself is a plain list (the engine and mlx_vlm
    index it)."""

    def __init__(self, n_layers: int, gdn: Sequence[int], attn: Sequence[int]):
        self.n, self.gdn, self.attn = int(n_layers), [int(i) for i in gdn], [int(i) for i in attn]
        if sorted(self.gdn + self.attn) != list(range(self.n)):
            raise DP.PagedFail(f"DS_PAGED_FAIL layout gdn {self.gdn} + attn {self.attn} is not 0..{self.n - 1}")
        self.ordinal = {li: o for o, li in enumerate(self.attn)}

    @classmethod
    def of_layers(cls, layers) -> "HybridCaches":
        gdn = [i for i, ly in enumerate(layers) if getattr(ly, "is_linear", False)]
        return cls(len(layers), gdn, [i for i in range(len(layers)) if i not in set(gdn)])

    def build(self, view: "DP.PagedView", gdn_caches: Dict[int, object]) -> list:
        out = [None] * self.n
        for li in self.gdn:
            out[li] = gdn_caches[li]
        for li in self.attn:
            out[li] = view.layers[self.ordinal[li]]
        return out

    def view(self, caches) -> "DP.PagedView":
        return caches[self.attn[0]].view

    def fresh_state(self) -> Dict[int, object]:
        AC = _arrays_cache_cls()
        return {li: AC(size=2) for li in self.gdn}


def check_rows(caches, n: Optional[int] = None, where: str = "") -> int:
    """Every cache of a hybrid list describes the SAME rows: every GDN state array's batch == the paged view's rows
    (== n if given); every attention layer is a PagedLayerCache on one view with ordinals 0, 1, ... in layer order; no
    row operation stopped half-way (ds_paged's per-layer dedupe) and no forward is pending. -> rows. DS_PAGED_FAIL
    otherwise (a missed filter / extend would silently restart a GDN layer from zero state)."""
    AC = _arrays_cache_cls()
    view, rows, k = None, None, 0
    for li, c in enumerate(caches):
        if isinstance(c, DP.PagedLayerCache):
            if view is None:
                view = c.view
            elif c.view is not view:
                raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: layer {li} is on another paged view")
            if c.layer != k:
                raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: layer {li} has ordinal {c.layer}, expected {k}")
            k += 1
    if view is None:
        raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: no paged attention cache in the list")
    if k != view.pool.L:
        raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: {k} attention caches for a {view.pool.L}-layer pool")
    if view._in_fwd >= 0 or (view._op is not None and view._op[2] != view.pool.L):
        raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: a paged operation is incomplete")
    rows = len(view.tables)
    if len(view.lens) != rows:
        raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: {rows} tables but {len(view.lens)} lengths")
    if n is not None and rows != int(n):
        raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: the paged view has {rows} rows, the batch {n}")
    for li, c in enumerate(caches):
        if isinstance(c, DP.PagedLayerCache):
            continue
        if not isinstance(c, AC):
            raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: layer {li} is a {type(c).__name__}")
        for j, a in enumerate(c.cache):
            if a is None:
                raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: GDN layer {li} state {j} is empty")
            if int(a.shape[0]) != rows:
                raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: GDN layer {li} state {j} has batch "
                                   f"{int(a.shape[0])}, the paged view {rows} rows")
        for name in ("left_padding", "lengths"):
            x = getattr(c, name, None)
            if x is not None:
                raise DP.PagedFail(f"DS_PAGED_FAIL check_rows{where}: GDN layer {li} carries {name} (decode is "
                                   f"unpadded)")
    return rows


def _clear_padding(c) -> None:
    c.left_padding = None
    c.lengths = None


# ===================================================================================================== prefix handle
class PrefixHandle:
    """One row's prefix of a hybrid list, kept for later forks: its block table (one extra reference per block), its
    length, and its GDN state at batch 1 (an independent copy). Valid at exactly that position. fork(n) -> a new
    hybrid list of n rows (a new view on the same pool, blocks shared, state gathered n times); release() drops the
    references (call it before the pool's run ends: a held handle counts as leaked blocks)."""

    def __init__(self, caches, row: int, layout: HybridCaches):
        v = layout.view(caches)
        check_rows(caches, where=" (prefix handle)")
        self.layout, self.pool = layout, v.pool
        mx = self.pool.mx
        self.table = [int(b) for b in v.tables[int(row)]]
        self.length = int(v.lens[int(row)])
        self.pool.incref(self.table)
        ia = mx.array(np.asarray([int(row)], np.int32))
        self.state = {li: [a[ia] for a in caches[li].cache] for li in layout.gdn}
        mx.eval([s for st in self.state.values() for s in st])
        self.live = True

    def fork(self, n: int) -> list:
        if not self.live:
            raise DP.PagedFail("DS_PAGED_FAIL fork of a released prefix handle")
        mx, P = self.pool.mx, self.pool
        v = P.new_view()
        v.tables = [list(self.table) for _ in range(int(n))]
        v.lens = [self.length] * int(n)
        for t in v.tables:
            P.incref(t)
        ia = mx.array(np.zeros(int(n), np.int32))
        st = self.layout.fresh_state()
        for li in self.layout.gdn:
            st[li].cache = [a[ia] for a in self.state[li]]
        out = self.layout.build(v, st)
        check_rows(out, int(n), " (prefix fork)")
        return out

    def release(self) -> None:
        if self.live:
            self.pool.decref(self.table)
            self.state, self.live = {}, False


# ======================================================================================================= the engine
def _admission_k() -> Optional[int]:
    """q35prof / q35xl's admission cap (ds_speedups.admission_cap patches q35_mlx.Q35Engine._prefill with a function
    carrying _ds_cap = k), or None."""
    QM = sys.modules.get("q35_mlx")
    f = QM.Q35Engine.__dict__.get("_prefill") if QM is not None else None
    k = getattr(f, "_ds_cap", None)
    return int(k) if k else None


class PagedQ35Mixin(DP.PagedKVMixin):
    """Mix in FIRST, before a q35_mlx.Q35Engine subclass whose _prefill is Q35Engine's (Q35Engine, sm_mlx's
    SandQ35Engine, sm_q35's card engine through paged35_engine). Knobs as ds_paged.PagedKVMixin (paged_block_size,
    paged_pool_tokens, paged_impl, paged_nblk, paged_prefill_tokens, paged_chunk_tokens); SPEEDUP, in no content key."""

    def __init__(self, *a, paged_block_size: int = DP.DEFAULT_BLOCK, paged_pool_tokens: Optional[int] = None,
                 paged_impl: str = "auto", paged_nblk: int = DP.DEFAULT_NBLK, paged_prefill_tokens: int = 2048,
                 paged_chunk_tokens: int = 512, **kw):
        # ds_paged.PagedKVMixin.__init__ refuses any _prefill but bc_mlx.Engine's; this mixin replaces Q35Engine's, so
        # it runs the engine's __init__ itself and sets the same attributes
        super(DP.PagedKVMixin, self).__init__(*a, **kw)
        import q35_mlx as QM
        mro = type(self).__mro__
        nxt = next(k for k in mro[mro.index(DP.PagedKVMixin) + 1:] if "_prefill" in k.__dict__)
        if nxt is not QM.Q35Engine:
            raise DP.PagedFail(f"DS_PAGED_FAIL the next _prefill after PagedQ35Mixin is {nxt.__name__}, not "
                               f"q35_mlx.Q35Engine's (this mixin replaces it; unsupported engine)")
        self.layout = HybridCaches.of_layers(self.b.layers)
        if self.layout.gdn != list(self.d["gdn"]) or self.layout.attn != list(self.d["attn"]):
            raise DP.PagedFail("DS_PAGED_FAIL layer layout differs from q35_mlx.dims_of")
        with q35_allowed():
            DP._attn_modules(self.b.layers)
        self.state_tok = int(self.d["state_tok"])
        self.paged_bs, self.paged_impl, self.paged_nblk = int(paged_block_size), paged_impl, int(paged_nblk)
        self.paged_prefill_tokens = int(paged_prefill_tokens)
        self.paged_chunk_tokens = int(paged_chunk_tokens)
        self.paged_pool_tokens = int(paged_pool_tokens) if paged_pool_tokens else self._pool_target_tokens()
        self.pool: Optional[DP.PagedPool] = None
        self.stats.update(paged=1, paged35=1, paged_block_size=self.paged_bs, paged_cow=0, paged_peak_blocks=0,
                          paged_pool_tokens=self.paged_pool_tokens, paged_impl=None, paged_check_rows=0)

    # ---- sizes
    def _pool_target_tokens(self) -> int:
        """The rows' KV is at most kv_budget - state_tok (one row's state is always in the budget) + 2 blocks per row
        of slack (ds_paged's rule)."""
        slack = 2 * int(self.max_rows) * self.paged_bs
        return max(int(self.kv_budget) - self.state_tok, self.paged_bs) + slack

    def _dims(self):
        a = self.b.layers[self.layout.attn[0]].self_attn
        return len(self.layout.attn), int(a.num_key_value_heads), int(a.head_dim)

    def _pv(self, caches):
        return self.layout.view(caches) if caches else None

    def _check(self, caches, n, where):
        if caches is not None:
            check_rows(caches, n, where)
            self.stats["paged_check_rows"] += 1

    def run(self, groups, controller=None, on_group_done=None):
        with q35_allowed():
            return super().run(groups, controller=controller, on_group_done=on_group_done)

    # ---- prefill
    def _waves(self, U) -> List[list]:
        k = _admission_k()
        waves, cur = [], []
        for u in U:
            if cur and ((len(cur) + 1) * DP.prefill_slots(max(len(x) for x in cur + [u])) > self.paged_prefill_tokens
                        or (k is not None and len(cur) >= k)):
                waves.append(cur)
                cur = []
            cur.append(u)
        waves.append(cur)
        return waves

    def _cache_limit_check(self) -> None:
        """ds_speedups.admission_cap's first-prefill assertion (this _prefill replaces the Q35Engine._prefill it wraps)."""
        DSS = sys.modules.get("ds_speedups")
        if DSS is None or _admission_k() is None or DSS._CACHE["target"] is None or self.__dict__.get("_ds_cache_checked"):
            return
        self.__dict__["_ds_cache_checked"] = True
        lim = DSS.current_cache_limit()
        if lim != DSS._CACHE["target"]:
            raise DSS.SpeedupFail(f"DS_FAIL q35prof cache limit is {lim} B, not the intended {DSS._CACHE['target']} B "
                                  f"(something reset mx.set_cache_limit outside the clamp)")
        print(f"DS_CACHE_LIMIT {lim} B ok (q35prof, paged35)", flush=True)
        self.stats["ds_cache_limit"] = lim

    def _prefill_wave(self, W) -> list:
        """One sub-wave of unique prompts -> a hybrid list of len(W) rows on a new view."""
        mx, lay = self.mx, self.layout
        lm = self._lm()
        Lmax = max(len(u) for u in W)
        if len(W) == 1 and DP.prefill_slots(Lmax) > self.paged_prefill_tokens:
            v = self.pool.new_view()                # rev 12 of ds_paged: one long row straight into the pool
            v.tables, v.lens = [[]], [0]
            v._chunk_ok = True
            hc = lay.build(v, lay.fresh_state())
            xa = mx.array(np.asarray(W[0], np.int32)[None])
            try:
                for s0 in range(0, Lmax, self.paged_chunk_tokens):
                    lm.model(xa[:, s0:s0 + self.paged_chunk_tokens], hc)
                    mx.eval([c.state for c in hc])
            finally:
                v._chunk_ok = False
                v._invalidate()
            for li in lay.gdn:
                _clear_padding(hc[li])
            self.stats["paged_chunked_rows"] = self.stats.get("paged_chunked_rows", 0) + 1
            del xa
            mx.clear_cache()
            return hc
        from mlx_vlm.generate.ar import _make_cache
        self.stats["paged_max_padded_slots"] = max(self.stats.get("paged_max_padded_slots", 0),
                                                   DP.wave_slots(len(u) for u in W))
        pad = [Lmax - len(u) for u in W]
        x = np.zeros((len(W), Lmax), np.int32)
        for i, u in enumerate(W):
            x[i, pad[i]:] = u
        caches = _make_cache(self.b.lm, pad)
        xa = mx.array(x)
        for s0 in range(0, Lmax, self.prefill_step):
            lm.model(xa[:, s0:s0 + self.prefill_step], caches)
            mx.eval([c.state for c in caches])
        v = self.pool.new_view()
        v.load_batch([caches[li] for li in lay.attn])
        st = {li: caches[li] for li in lay.gdn}
        for c in st.values():
            _clear_padding(c)
        del caches, xa
        mx.clear_cache()
        return lay.build(v, st)

    def _prefill(self, specs):
        """q35_mlx.Q35Engine._prefill with the prefill copied into pool blocks (sub-waves, chunked long rows), then the
        fork, the GDN injection and the answer-start column on the hybrid list."""
        mx = self.mx
        lm = self._lm()
        self._cache_limit_check()
        uniq: Dict[tuple, int] = {}
        idx = []
        for s in specs:
            if len(s.tokens) < 2:
                raise RuntimeError(f"BC_FAIL row {s.key}: input shorter than 2 tokens")
            idx.append(uniq.setdefault(tuple(s.tokens[:-1]), len(uniq)))
        U = list(uniq)
        self._clear_w()
        waves = self._waves(U)
        self.stats["paged_prefill_waves"] = self.stats.get("paged_prefill_waves", 0) + len(waves)
        if _admission_k() is not None:
            self.stats["ds_prefill_chunks"] = self.stats.get("ds_prefill_chunks", 0) + len(waves)
        hc = None
        for W in waves:
            part = self._prefill_wave(W)
            self._check(part, len(W), " (prefill wave)")
            if hc is None:
                hc = part
            else:
                pv = self.layout.view(part)
                for i_c in range(len(hc)):
                    hc[i_c].extend(part[i_c])
                pv.release()
                del part
                mx.eval([hc[li].cache for li in self.layout.gdn])
        self.stats["prefill_tokens"] += int(sum(len(u) for u in U))
        ia = mx.array(np.asarray(idx, np.int32))
        for c in hc:                                    # the fork: blocks shared (refcounts), state gathered
            c.filter(ia)
        mx.eval([hc[li].cache for li in self.layout.gdn])   # evaluate at the fork (no lazy gather chain survives)
        self._check(hc, len(specs), " (prefill fork)")
        self._inject(hc, specs)                         # q35_mlx.Q35Engine._inject, unchanged (S of GDN layers)
        rows = [self._new_live(s) for s in specs]
        last = mx.array(np.asarray([[s.tokens[-1]] for s in specs], np.int32))
        self._set_w(rows)
        out = lm(last, cache=hc)
        logits = (out.logits if hasattr(out, "logits") else out)[:, -1, :]
        self._clear_w()
        toks = self._sample(rows, logits)
        for r, t in zip(rows, toks):
            r.push_k += 1
            self._accept(r, t)
        self.stats["final_rows"] += len(rows)
        self._check(hc, len(rows), " (answer-start column)")
        return hc, rows

    # ---- budget
    def _capacity(self, caches) -> int:
        v = self._pv(caches)
        n = len(v.tables) if v is not None else 0
        return (-(-v.alloc_tokens() // n) + self.state_tok) if n else 0

    def _pred_cap(self, n: int) -> int:
        """Capacity of a row of n tokens right after its admission (n - 1 prefilled + the answer-start column): its
        blocks + the state. The switch puts this rule in front of sm_park / sm_q35's (PagedParkRuleMixin)."""
        return -(-int(n) // self.paged_bs) * self.paged_bs + self.state_tok

    def _after_step(self, caches, live, gstate, done, events, controller, on_group_done):
        self._check(caches, len(live), " (admit / decode)")
        caches, live = super(DP.PagedKVMixin, self)._after_step(caches, live, gstate, done, events, controller,
                                                                on_group_done)
        self._check(caches, len(live), " (retire / clone)")
        if self.pool is not None:
            self.pool.gc(self._pv(caches) if caches is not None else None)
        return caches, live

    def _drop(self, caches, live, idx):
        caches, live = super()._drop(caches, live, idx)
        self._check(caches, len(live), " (park / restart)")
        return caches, live

    def _enforce_budget(self, caches, live, controller):
        """ds_paged.PagedKVMixin._enforce_budget with the view found in the hybrid list and the pool target of
        _pool_target_tokens (the state is in the budget, not in the pool)."""
        SMm = sys.modules.get("sm_mlx")
        old = getattr(SMm, "GROW", None) if SMm is not None else None
        if old is not None:
            SMm.GROW = self.paged_bs
        try:
            caches, live = super(DP.PagedKVMixin, self)._enforce_budget(caches, live, controller)
        finally:
            if old is not None:
                SMm.GROW = old
        caches, live = self._pool_relief(caches, live, controller)
        if self.pool is not None:
            self.pool.gc(self._pv(caches) if caches is not None else None)
            target = -(-self._pool_target_tokens() // self.paged_bs)
            if target < 0.9 * self.pool.NB and self.pool.used_blocks() + len(live) <= target:
                if self.pool.compact(target):
                    self.stats["paged_compactions"] = self.stats.get("paged_compactions", 0) + 1
                    self.stats["paged_pool_tokens_now"] = self.pool.NB * self.paged_bs
            self.stats["paged_peak_blocks"] = max(self.stats["paged_peak_blocks"], self.pool.stats["peak_blocks"])
        self._check(caches if caches is not None and live else None, len(live), " (budget)")
        return caches, live


def paged_q35_class(engine_cls):
    """PagedQ35Mixin + engine_cls (a new class; engine_cls itself is unchanged)."""
    return type(f"PagedQ35{engine_cls.__name__}", (PagedQ35Mixin, engine_cls), {})


class PagedParkRuleMixin:
    """sm_park's storm bound for the paged engine (module docstring): put FIRST, so this rule wins over sm_park's
    BatchKVCache rule and sm_q35's own (n + 255 + state)."""

    @property
    def GROW(self):                                     # one block per row per forward (sm_park: 256 slots)
        return int(self.paged_bs)

    def _pred_cap(self, n: int) -> int:
        return PagedQ35Mixin._pred_cap(self, n)


def park_rule_class(engine_cls):
    if not issubclass(engine_cls, PagedQ35Mixin):
        raise DP.PagedFail(f"DS_PAGED_FAIL the paged park rule needs a paged Qwen3.5 engine, not {engine_cls.__name__}")
    return type(f"PagedPark{engine_cls.__name__}", (PagedParkRuleMixin, engine_cls), {})


# ============================================================================================================ switch
@contextmanager
def paged35_engine():
    """For the duration: sm_mlx.engine_class('qwen3.5') -> paged_q35_class(<its class>) (every other family
    unchanged), and sm_q35.engine_class() -> park_rule_class(<its card engine on that base>). Both wrappers carry
    __wrapped__ (inspect.getsource: the original). Refuses to nest inside another qwen3.5 paged switch."""
    import sm_mlx as SM
    orig = SM.engine_class
    if getattr(orig, "_ds_paged35", False):
        raise DP.PagedFail("DS_PAGED_FAIL paged35 switch nested")

    @functools.wraps(orig)
    def engine_class(family: str):
        c = orig(family)
        return paged_q35_class(c) if family == FAMILY else c
    engine_class._ds_paged35 = True
    try:
        import sm_q35 as SQ
    except ImportError:                                 # noqa: no card module on the path: nothing to wrap there
        SQ = None
    orig_sq = SQ.engine_class if SQ is not None else None

    if SQ is not None:
        @functools.wraps(orig_sq)
        def sq_engine_class():
            return park_rule_class(orig_sq())
        sq_engine_class._ds_paged35 = True
        SQ.engine_class = sq_engine_class
    SM.engine_class = engine_class
    try:
        yield
    finally:
        SM.engine_class = orig
        if SQ is not None:
            SQ.engine_class = orig_sq


def _load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:                                   # noqa: BLE001
        return None


def global_why(ds_out: str) -> Optional[str]:
    """paged35's model-independent prerequisites: OUT/kernel35.json (0 failed: D 256 / G 4, bf16 + fp32) and
    OUT/engine35.json (ok: engine parity vs padded + F2), both under the current paged35 fingerprint. None = ok."""
    fp = fingerprint()
    for f, test in (("kernel35.json", lambda d: d.get("failed", 1) == 0), ("engine35.json", lambda d: d.get("ok") is True)):
        d = _load(os.path.join(ds_out, f))
        if d is None:
            return f"{f} missing (README q35paged GPU checks 1-2 not run)"
        if not (isinstance(d, dict) and d.get("fingerprint") == fp):
            return f"{f} was written for other paged35 code / MLX (stale fingerprint)"
        if not test(d):
            return f"{f}: failed"
    return None


def register():
    """Add the paged35 switch to ds_speedups for this process (idempotent) -> the ds_speedups module. The wrappers
    carry __wrapped__ and _ds_paged35; unregister() restores everything."""
    import ds_speedups as DS
    if getattr(DS.applied, "_ds_paged35", False):
        return DS
    saved = dict(applied=DS.applied, check_result=DS.check_result, gate_global=DS.gate_global,
                 engine_switches=DS.ENGINE_SWITCHES, family=DS.SWITCH_FAMILY.get(SWITCH, None),
                 fp=DS.FP_FILES.get(SWITCH, None))
    DS.SWITCH_FAMILY[SWITCH] = FAMILY
    DS.FP_FILES[SWITCH] = fp_files()
    if SWITCH not in DS.ENGINE_SWITCHES:
        DS.ENGINE_SWITCHES = tuple(DS.ENGINE_SWITCHES) + (SWITCH,)
    o_applied, o_check, o_global = saved["applied"], saved["check_result"], saved["gate_global"]

    @functools.wraps(o_applied)
    @contextmanager
    def applied(switches, family, model=None):
        sw = list(switches)
        with ExitStack() as st:
            a = list(st.enter_context(o_applied([s for s in sw if s != SWITCH], family, model)))
            if SWITCH in sw and family == FAMILY:
                st.enter_context(paged35_engine())
                a = sorted(a + [SWITCH])
            yield a

    @functools.wraps(o_check)
    def check_result(switch, model, stage, ds_out="outputs/decode_speed"):
        if switch == SWITCH:
            if model not in MODELS:
                return dict(ok=False, why=f"{SWITCH} is for {MODELS} only (user decision), not {model}")
            why = global_why(ds_out)
            if why:
                return dict(ok=False, why=why)
        return o_check(switch, model, stage, ds_out)

    @functools.wraps(o_global)
    def gate_global(switches, families, ds_out="outputs/decode_speed"):
        bad = list(o_global([s for s in switches if s != SWITCH], families, ds_out))
        if SWITCH in switches and FAMILY in families:
            why = global_why(ds_out)
            if why:
                bad.append(f"DS_FAIL speedup {SWITCH}: {why}")
        return bad

    for f in (applied, check_result, gate_global):
        f._ds_paged35 = True
    DS.applied, DS.check_result, DS.gate_global = applied, check_result, gate_global
    DS._ds_paged35_saved = saved
    return DS


def unregister() -> None:
    import ds_speedups as DS
    saved = getattr(DS, "_ds_paged35_saved", None)
    if saved is None:
        return
    DS.applied, DS.check_result, DS.gate_global = saved["applied"], saved["check_result"], saved["gate_global"]
    DS.ENGINE_SWITCHES = saved["engine_switches"]
    for d, key in ((DS.SWITCH_FAMILY, "family"), (DS.FP_FILES, "fp")):
        if saved[key] is None:
            d.pop(SWITCH, None)
        else:
            d[SWITCH] = saved[key]
    del DS._ds_paged35_saved


# ======================================================================================================= GPU check 1
KERNEL_CASES = dict(D=256, Hq=8, Hkv=2, block_sizes=(16, 32), lens=(1, 31, 33, 1023, 1025, 4095, 4097, 9000),
                    dtypes=("bfloat16", "float32"), nblk=DP.DEFAULT_NBLK)


def kernel_check(mx, attend=None, cases: Optional[dict] = None, seed: int = 0) -> dict:
    """README GPU check 1: ds_paged's two-pass Metal kernel (attend, default DP.paged_attention_metal) vs the pure-MLX
    reference (per-row gather + MLX SDPA, fp32 accumulation) at Qwen3.5's D 256 / Hq 8 / Hkv 2 (G 4), ragged rows
    crossing 1,024 and 4,096 keys, shuffled blocks, bf16 and fp32. Pass: max |diff| / max(1, |ref|) <= tol (bf16
    1e-2 ~ 2-3 bf16 ulps, fp32 1e-5). -> {cases, failed, rows, fingerprint} (kernel35.json)."""
    c = dict(KERNEL_CASES, **(cases or {}))
    attend = attend or DP.paged_attention_metal
    rng = np.random.default_rng(seed)
    out, failed = [], 0
    D, Hq, Hkv = int(c["D"]), int(c["Hq"]), int(c["Hkv"])
    lens = [int(n) for n in c["lens"]]
    for dt in c["dtypes"]:
        dtype = getattr(mx, dt)
        tol = 1e-2 if dt == "bfloat16" else 1e-5
        for bs in c["block_sizes"]:
            nb = sum(-(-n // bs) for n in lens) + 4
            P = DP.PagedPool(mx, 1, Hkv, D, n_blocks=nb, block_size=bs, impl="ref", nblk=int(c["nblk"]))
            rng.shuffle(P.free)
            P.ensure(0, dtype)
            tables = [[P.alloc() for _ in range(-(-n // bs))] for n in lens]
            slots = np.concatenate([P.slots(t)[:n] for t, n in zip(tables, lens)]).astype(np.int32)
            P.k[0][mx.array(slots)] = mx.array(rng.standard_normal((len(slots), Hkv, D)).astype(np.float32)).astype(dtype)
            P.v[0][mx.array(slots)] = mx.array(rng.standard_normal((len(slots), Hkv, D)).astype(np.float32)).astype(dtype)
            q = mx.array(rng.standard_normal((len(lens), Hq, 1, D)).astype(np.float32)).astype(dtype)
            table = np.zeros((len(lens), max(len(t) for t in tables)), np.int32)
            for r, t in enumerate(tables):
                table[r, :len(t)] = t
            scale = D ** -0.5
            ref = DP.paged_attention_ref(mx, q, P.k[0], P.v[0], [P.slots(t)[:n] for t, n in zip(tables, lens)], scale)
            got = attend(mx, q, P.k[0], P.v[0], mx.array(table), mx.array(np.asarray(lens, np.int32)), scale, bs,
                         int(c["nblk"]))
            g32, r32 = np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32))
            d = float(np.max(np.abs(g32 - r32) / np.maximum(1.0, np.abs(r32))))      # relative above |o| = 1
            ok = d <= tol
            failed += 0 if ok else 1
            out.append(dict(dtype=dt, block_size=bs, lens=lens, max_abs_diff=d, tol=tol, ok=ok))
            P.drop()
    return dict(cases=len(out), failed=failed, rows=out, shape=dict(D=D, Hq=Hq, Hkv=Hkv), fingerprint=fingerprint())


def main(argv=None) -> int:
    """`launch <ds_launch args>`: ds_launch.main with paged35 registered.  `kernel --out OUT/kernel35.json`: GPU
    check 1 (Metal; refuses on CPU)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("launch", "kernel"):
        print("usage: ds_paged_q35.py launch <ds_launch args> | kernel --out <kernel35.json>", flush=True)
        return 2
    if argv[0] == "launch":
        register()
        import ds_launch
        return int(ds_launch.main(argv[1:]) or 0)
    import argparse
    import mlx.core as mx
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv[1:])
    if mx.default_device().type != mx.gpu:
        print("DS_FAIL kernel35 check needs the GPU", flush=True)
        return 2
    r = kernel_check(mx)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(r, fh, indent=1, sort_keys=True)
    os.replace(tmp, a.out)
    print(f"DS_KERNEL35 cases={r['cases']} failed={r['failed']}", flush=True)
    return 0 if r["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

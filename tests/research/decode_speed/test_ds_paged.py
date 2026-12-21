"""decode_speed A2 (CPU, float32, tiny random Qwen3, no real model): paged KV == the current engine.

* bookkeeping: block alloc / refcounts / fork sharing / copy-on-write / release, per-layer call dedupe;
* attention: the pure-MLX paged reference == MLX SDPA on the padded, masked batch (what the engine runs now), on
  shuffled (non-contiguous) blocks; the numpy transcription of the Metal kernel's indexing == the reference;
* engine: PagedSandEngine == SandEngine record for record (greedy and sampled, forks, pushes at a layer output, parks,
  restarts, clones, the memory guard), logits within 1e-4; prefill chunks never see a paged cache; final + decode
  forwards always do; the attention global is restored; no block leaks; non-Qwen3 models are refused."""
from __future__ import annotations

import dataclasses
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import _paths  # noqa: F401
from _paths import TT, mx
import bc_mlx as M            # noqa: E402
import sm_mlx as SM           # noqa: E402
import sm_memguard as MG      # noqa: E402
import sm_parity as PY        # noqa: E402
import ds_paged as DP         # noqa: E402

mx.set_cache_limit(0)
QMOD = sys.modules.get("mlx_vlm.models.qwen3.language") or __import__("mlx_vlm.models.qwen3.language",
                                                                      fromlist=["x"])
ORIG_SDPA = QMOD.scaled_dot_product_attention


# ------------------------------------------------------------------------------------------------- bookkeeping
def fake_batch(lens, H=2, D=8, L=2, seed=0, dtype=mx.float32):
    """BatchKVCache-shaped stand-ins (keys (U, H, cap, D), left padding, _idx) for L layers."""
    rng = np.random.default_rng(seed)
    end = max(lens)
    cap = ((end + 255) // 256) * 256
    pads = [end - n for n in lens]
    out = []
    for _ in range(L):
        k = rng.standard_normal((len(lens), H, cap, D)).astype(np.float32)
        v = rng.standard_normal((len(lens), H, cap, D)).astype(np.float32)
        for u, p in enumerate(pads):
            k[u, :, :p] = 0.0
            v[u, :, :p] = 0.0
        out.append(NS(keys=mx.array(k).astype(dtype), values=mx.array(v).astype(dtype), _idx=end,
                      left_padding=mx.array(pads)))
    return out, pads


def test_blocks_fork_cow_release():
    P = DP.PagedPool(mx, 2, 2, 8, n_blocks=64, block_size=4, impl="ref")
    v = P.new_view()
    bc, _ = fake_batch([6, 9], L=2)
    v.load_batch(bc)
    assert [len(t) for t in v.tables] == [2, 3] and v.lens == [6, 9]
    assert P.used_blocks() == 5
    ia = mx.array(np.asarray([0, 0, 1], np.int32))
    for c in v.layers:                                 # the engine calls filter once per layer with ONE index array
        c.filter(ia)
    assert v.tables[0] == v.tables[1] and P.used_blocks() == 5
    assert all(P.ref[b] == 2 for b in v.tables[0])
    # one forward: rows 0 and 1 share a PARTIAL last block (6 % 4 = 2) -> both copy-on-write... the first to write
    # copies, the second then owns the original
    keys = mx.array(np.random.default_rng(1).standard_normal((3, 2, 1, 8)).astype(np.float32))
    for c in v.layers:
        c.update_and_fetch(keys, keys)
    assert v.lens == [7, 7, 10]
    assert v.tables[0][0] == v.tables[1][0] and v.tables[0][1] != v.tables[1][1]
    assert P.stats["cow"] == 1
    # row 2 (9 tokens, 3 blocks of 4: the 10th token lands in block 2, slot 1) allocated nothing new
    assert len(v.tables[2]) == 3
    # the shared full block is still shared; the written rows read their own data
    s0 = v._cur["row_slots"][0]
    s1 = v._cur["row_slots"][1]
    k0 = np.array(P.k[0][mx.array(s0.astype(np.int32))])
    k1 = np.array(P.k[0][mx.array(s1.astype(np.int32))])
    assert np.array_equal(k0[:6], k1[:6])
    assert np.array_equal(k0[6], np.array(keys)[0, :, 0]) and np.array_equal(k1[6], np.array(keys)[1, :, 0])
    v.release()
    assert P.used_blocks() == 0 and not P.ref.any()


def test_layer_calls_must_repeat_layer0():
    P = DP.PagedPool(mx, 3, 2, 8, n_blocks=32, block_size=4, impl="ref")
    v = P.new_view()
    v.load_batch(fake_batch([5, 3], L=3)[0])
    a, b = mx.array(np.asarray([1], np.int32)), mx.array(np.asarray([1], np.int32))
    v.layers[0].filter(a)
    with pytest.raises(DP.PagedFail):
        v.layers[1].filter(b)                         # another index object: not the same engine call
    with pytest.raises(DP.PagedFail):
        v.layers[0].filter(a)                         # layer 0 again before layers 1-2 finished
    keys = mx.zeros((1, 2, 2, 8))
    with pytest.raises(DP.PagedFail):                 # paged forwards take one token per row
        DP.PagedView(P).layers[0].update_and_fetch(keys, keys)


def test_pool_full_is_loud():
    P = DP.PagedPool(mx, 1, 2, 8, n_blocks=2, block_size=4, impl="ref")
    with pytest.raises(DP.PagedFail, match="POOL_FULL"):
        P.new_view().load_batch(fake_batch([9], L=1)[0])


# --------------------------------------------------------------------------------------------------- attention
@pytest.mark.parametrize("bs", [4, 16])
def test_reference_and_kernel_indexing_equal_padded_sdpa(bs):
    rng = np.random.default_rng(3)
    lens, H, Hq, D = [13, 40, 7, 33], 2, 4, 32
    bc, pads = fake_batch(lens, H=H, D=D, L=1, seed=3)
    P = DP.PagedPool(mx, 1, H, D, n_blocks=64, block_size=bs, impl="ref")
    rng.shuffle(P.free)                                # non-contiguous, out-of-order blocks
    v = P.new_view()
    v.load_batch(bc)
    q = mx.array(rng.standard_normal((len(lens), Hq, 1, D)).astype(np.float32))
    scale = D ** -0.5
    end = max(lens)
    mask = mx.array((np.arange(end)[None, :] >= np.asarray(pads)[:, None])[:, None, None, :])
    padded = mx.fast.scaled_dot_product_attention(q, bc[0].keys[:, :, :end], bc[0].values[:, :, :end], scale=scale,
                                                  mask=mask)
    slots = [P.slots(t)[:n] for t, n in zip(v.tables, v.lens)]
    ref = DP.paged_attention_ref(mx, q, P.k[0], P.v[0], slots, scale)
    assert np.max(np.abs(np.array(ref) - np.array(padded))) < 2e-6
    table = np.zeros((len(lens), max(len(t) for t in v.tables)), np.int32)
    for r, t in enumerate(v.tables):
        table[r, :len(t)] = t
    for nblk in (1, 3, 64):
        emu = DP.emulate_kernel_np(np.array(q)[:, :, 0], np.array(P.k[0]), np.array(P.v[0]), table, lens, scale, bs,
                                   nblk)
        assert np.max(np.abs(emu - np.array(ref)[:, :, 0])) < 2e-6, nblk


def test_metal_source_compiles_names():
    """CPU cannot compile Metal; check the source uses exactly the declared names and the 32-lane layout."""
    for name in ("q", "kpool", "vpool", "table", "lens", "scale", "part", "sums", "maxs", "table_shape", "simd_sum",
                 "NBLK", "BS", "HKV", "HQ", "G", "D"):
        assert name in DP._PASS1
    for name in ("part", "sums", "maxs", "out", "NBLK", "D", "T"):
        assert name in DP._PASS2


# ------------------------------------------------------------------------------------------------------ engines
def specs(seed=0, n=4, branches=(1, 3, 2, 1), temp=0.0, cap=24, resid=None, lens=(5, 40)):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        L = int(rng.integers(*lens))
        p = [int(x) for x in rng.integers(1, 60, L)]
        g = []
        for j in range(branches[i % len(branches)]):
            g.append(M.RowSpec(key=f"q{i}|b{j}", group=f"q{i}", branch=j, tokens=p, n_prompt=L, stream=f"s{j}",
                               temp=temp, top_p=0.95 if temp else 1.0, top_k=20, cap=cap,
                               push=(1.0, None) if resid else None,
                               meta=dict(qid=f"q{i}", cfg=f"b{j}", resid=resid)))
        out.append(g)
    return out


def run(cls, b, groups, vecs=None, **kw):
    a = dict(max_rows=16, admit_rows=16, kv_budget=10 ** 6, fail_token_rows=2 * 10 ** 6)
    if issubclass(cls, DP.PagedKVMixin):
        a["paged_pool_tokens"] = 8192                 # RSS: the default pool would be the (huge) test fail line
    a.update(kw)
    e = cls(b, TT.piece, [TT.EOS], 7, TT.rec_fn, vecs=vecs, **a)
    cap = PY.capture(e, lambda k, t, v: v.copy())
    res = e.run(groups)
    toks = {r["key"]: r["token_ids"] for g in res.values() for r in g}
    fins = {r["key"]: r["finish_reason"] for g in res.values() for r in g}
    return e, toks, fins, cap


def same(a, b, tol=1e-4):
    _, ta, fa, ca = a
    _, tb, fb, cb = b
    assert ta == tb and fa == fb
    for k in ca:
        if k.startswith("_"):
            continue
        for x, y in zip(ca[k], cb[k]):
            assert np.max(np.abs(x - y)) < tol, k


@pytest.mark.parametrize("temp", [0.0, 0.7])
def test_paged_equals_engine(temp):
    b = TT.tiny3()
    G = specs(temp=temp)
    base = run(SM.SandEngine, b, G)
    paged = run(DP.paged_class(SM.SandEngine), b, G)
    same(base, paged)
    e = paged[0]
    assert e.stats["paged"] == 1 and e.stats["paged_impl"] == "ref" and e.stats["paged_leak_blocks"] == 0
    assert QMOD.scaled_dot_product_attention is ORIG_SDPA


def test_paged_with_push_equals_engine():
    b = TT.tiny3()
    vec = np.random.default_rng(5).standard_normal(32).astype(np.float32)
    G = specs(seed=2, resid=(1, 3.0), temp=0.7)
    base = run(SM.SandEngine, b, G, vecs={1: vec})
    paged = run(DP.paged_class(SM.SandEngine), b, G, vecs={1: vec})
    same(base, paged)
    plain = run(SM.SandEngine, b, specs(seed=2, temp=0.7))
    assert plain[1] != paged[1]                         # the push did act


def test_paged_parks_restarts_equal_unconstrained():
    b = TT.tiny3()
    G = specs(seed=4, branches=(1,), n=6, temp=0.7, cap=70, lens=(150, 200))
    free = run(SM.SandEngine, b, G)
    tight = run(DP.paged_class(SM.SandEngine), b, G, kv_budget=600, fail_token_rows=800, max_rows=6, admit_rows=6,
                admit_margin=0)
    assert tight[0].stats["parks"] > 0
    assert tight[1] == free[1] and tight[2] == free[2]
    assert tight[0].stats["paged_leak_blocks"] == 0
    # pinned rows (pushed) cannot park: restarts above the fail line
    vec = np.zeros(32, np.float32)
    Gp = specs(seed=4, branches=(1,), n=4, temp=0.7, cap=70, resid=(1, 0.0), lens=(150, 200))
    freep = run(SM.SandEngine, b, Gp, vecs={1: vec})
    rs = run(DP.paged_class(SM.SandEngine), b, Gp, vecs={1: vec}, kv_budget=512, fail_token_rows=520, max_rows=4,
             admit_rows=4, admit_margin=0)
    assert rs[0].stats["restarts"] > 0
    assert rs[1] == freep[1] and rs[0].stats["paged_leak_blocks"] == 0
    # the projection inside the paged engine used the block size, not BatchKVCache's 256, and the global is restored
    assert SM.GROW == 256 and rs[0].stats["max_proj_token_rows"] <= rs[0].stats["max_alloc_token_rows"] + 4 * 32


class CloneAt:
    """Clone branch 0 into every other branch at generated length 6 (once per group); a branch with cap 3 has
    FINISHED by then and re-enters the batch as a copy (bc_mlx.Engine._clone's re-entry path)."""

    def __init__(self):
        self.done = set()

    def free(self, gid):
        return False

    def __call__(self, gid, rows, now):
        if gid in self.done or now < 6 or len(rows) < 2:
            return []
        self.done.add(gid)
        return [("clone", b, 0) for b in sorted(rows) if b != 0 and rows[0].finish is None]


def test_paged_clone_equals_engine():
    b = TT.tiny3()
    G = specs(seed=6, branches=(3, 2), n=3, temp=0.7, cap=20)
    G = [[dataclasses.replace(r, cap=3) if r.branch == 2 else r for r in g] for g in G]

    def go(cls):
        kw = dict(paged_pool_tokens=8192) if issubclass(cls, DP.PagedKVMixin) else {}
        e = cls(b, TT.piece, [TT.EOS], 7, TT.rec_fn, max_rows=16, admit_rows=16, kv_budget=10 ** 6,
                fail_token_rows=2 * 10 ** 6, **kw)
        res = e.run(G, controller=CloneAt())
        return e, {r["key"]: r["token_ids"] for g in res.values() for r in g}
    e0, t0 = go(M.Engine)
    e1, t1 = go(DP.paged_class(M.Engine))
    assert t0 == t1 and e1.stats["clones"] == e0.stats["clones"] > 0
    for i in (0, 2):                                    # b2 (cap 3) had finished, re-entered as b0's copy, grew
        assert len(t0[f"q{i}|b2"]) > 3 and t0[f"q{i}|b2"][:6] == t0[f"q{i}|b0"][:6]
    assert e1.stats["paged_leak_blocks"] == 0


def test_phases_prefill_unpaged_final_decode_paged():
    b = TT.tiny3()
    G = specs(seed=8, temp=0.0, cap=10)
    calls = dict(paged=0, other=0, paged_q=set(), other_q=set())
    orig_attend = DP.PagedLayerCache.attend

    def spy_orig(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None):
        calls["other"] += 1
        calls["other_q"].add(type(cache).__name__)
        return ORIG_SDPA(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    QMOD.scaled_dot_product_attention = spy_orig

    def spy_attend(self, q, scale):
        calls["paged"] += 1
        calls["paged_q"].add(int(q.shape[2]))
        return orig_attend(self, q, scale)
    DP.PagedLayerCache.attend = spy_attend
    try:
        e, toks, _, _ = run(DP.paged_class(SM.SandEngine), b, G, prefill_step=4)
    finally:
        DP.PagedLayerCache.attend = orig_attend
        QMOD.scaled_dot_product_attention = ORIG_SDPA
    n_fwd = e.stats["steps"] + e.stats["admits"]       # one final forward per admission wave + one per decode step
    assert calls["paged"] == 4 * n_fwd and calls["paged_q"] == {1}
    # every prefill chunk went to the ORIGINAL attention, always on mlx_vlm's BatchKVCache
    assert calls["other"] > 0 and calls["other_q"] == {"BatchKVCache"}


def test_guard_composes_and_dispatch_restored_on_error():
    b = TT.tiny3()

    class Guarded(MG.MemGuardMixin, SM.SandEngine):
        pass
    G = specs(seed=9, temp=0.7, cap=16)
    gk = dict(mem_every=4, mem_soft_gib=0.0, min_budget=5 * 10 ** 5)   # the guard runs and shrinks (never below 5e5)
    base = run(Guarded, b, G, **gk)
    paged = run(DP.paged_class(Guarded), b, G, **gk)
    same(base, paged)
    assert paged[0].stats["mem_checks"] > 0 and paged[0].stats["mem_shrinks"] > 0

    class Boom(DP.PagedKVMixin, SM.SandEngine):
        def _sample(self, rows, logits):
            raise RuntimeError("boom")
    e = Boom(b, TT.piece, [TT.EOS], 7, TT.rec_fn, max_rows=4, admit_rows=4, kv_budget=10 ** 6,
             fail_token_rows=2 * 10 ** 6, paged_pool_tokens=4096)
    with pytest.raises(RuntimeError, match="boom"):
        e.run(G)
    assert QMOD.scaled_dot_product_attention is ORIG_SDPA


def test_refuses_other_families_and_engines():
    with pytest.raises(DP.PagedFail):
        DP.paged_class(SM.SandEngine)(TT.tiny35(), TT.piece, [TT.EOS], 7, TT.rec_fn, max_rows=4, admit_rows=4,
                                       kv_budget=1000, fail_token_rows=2000)

    class OwnPrefill(SM.SandEngine):
        def _prefill(self, specs):
            return super()._prefill(specs)
    with pytest.raises(DP.PagedFail, match="next _prefill"):
        DP.paged_class(OwnPrefill)(TT.tiny3(), TT.piece, [TT.EOS], 7, TT.rec_fn, max_rows=4, admit_rows=4,
                                   kv_budget=1000, fail_token_rows=2000)


def test_capacity_is_real_allocation_not_longest_row():
    """One long row and several short ones: the paged capacity is the mean allocation, so rows x capacity is the sum
    of the rows' blocks, far below rows x longest (the padded engine's token-rows)."""
    b = TT.tiny3()
    e = DP.paged_class(SM.SandEngine)(b, TT.piece, [TT.EOS], 7, TT.rec_fn, max_rows=8, admit_rows=8,
                                      kv_budget=10 ** 6, fail_token_rows=2 * 10 ** 6, paged_block_size=8,
                                      paged_pool_tokens=4096)
    L, H, D = e._dims()
    e.pool = DP.PagedPool(mx, L, H, D, 512, 8, "ref")
    with DP.paged_attention_installed(b.layers):
        rows = [M.RowSpec(key=f"r{i}", group=f"r{i}", branch=0, tokens=list(range(1, n)), n_prompt=n - 1, stream="s",
                          temp=0.0, top_p=1.0, top_k=20, cap=4, meta=dict(qid=f"r{i}", cfg="c", resid=None))
                for i, n in enumerate([200, 10, 10, 10])]
        caches, _ = e._prefill(rows)
    alloc = e.pool.used_blocks() * 8
    assert len(rows) * e._capacity(caches) >= alloc
    assert len(rows) * e._capacity(caches) < 0.5 * len(rows) * 200
    e.pool.gc(None)
    assert e.pool.used_blocks() == 0


# ------------------------------------------------------------------------- rev 2: pool relief + restart-safe capture
def relief_runs(b, capture_fn):
    """Pinned rows (zero push: never parked) of 150-200 prompt tokens + 220 generated (a stop id the toy vocabulary never produces), 2 admitted at once (budget
    512, admit margin 0), fail line out of reach (the padded engine would just run on); the paged pool (512 + 2 x 4 x 32
    = 768 tokens = 24 blocks) runs short and RESTARTS the row with the least progress instead of failing."""
    vec = np.zeros(32, np.float32)
    G = specs(seed=11, branches=(1,), n=3, temp=0.0, cap=220, resid=(1, 0.0), lens=(150, 200))
    ref = SM.SandEngine(b, TT.piece, [10 ** 6], 7, TT.rec_fn, vecs={1: vec}, max_rows=4, admit_rows=4,
                        kv_budget=10 ** 6, fail_token_rows=2 * 10 ** 6)
    cr = capture_fn(ref, PY._top)
    rr = ref.run(G)
    alone = {k: v for k, v in cr.items() if not k.startswith("_")}

    def at(key, t, v):
        la = alone.get(key, [])
        return v[la[t][0]].astype(np.float32) if t < len(la) else None
    e = DP.paged_class(SM.SandEngine)(b, TT.piece, [10 ** 6], 7, TT.rec_fn, vecs={1: vec}, max_rows=4, admit_rows=4,
                                      kv_budget=512, fail_token_rows=10 ** 6, admit_margin=0)
    cp = capture_fn(e, at)
    rp = e.run(G)
    return G, rr, rp, alone, cp, e


def test_pool_relief_restarts_instead_of_failing_and_capture_is_positional():
    import ds_check as DC
    b = TT.tiny3()
    G, rr, rp, alone, cp, e = relief_runs(b, DC.capture_restart_safe)
    assert e.stats["paged_relief_restarts"] > 0 and e.stats["paged_leak_blocks"] == 0
    for g in G:
        k, gid = g[0].key, g[0].group
        t0, t1 = rr[gid][0]["token_ids"], rp[gid][0]["token_ids"]
        assert t0 == t1
        n_samples = len(t1) + (1 if rp[gid][0]["finish_reason"] == "stop" else 0)
        assert len(alone[k]) == n_samples and len(cp[k]) == n_samples      # one entry per position of the final attempt
        v = PY.row_verdict(t0, t1, alone[k], [x for x in cp[k] if x is not None], PY.EPS["float32"])
        assert v["ok"] and v["worst_over_tol"] <= 1.0, (k, v)
        # by position: entry t of the paged capture is the logits at the alone run's top ids at position t
        for t in range(n_samples):
            assert np.max(np.abs(cp[k][t] - alone[k][t][1])) < 1e-4, (k, t)


def test_plain_capture_misaligns_after_a_restart():
    """Without the restart reset (rev 1's parity), a restarted row's capture holds the aborted attempt too, so entries
    stop lining up with positions: the audit's M1, shown on CPU."""
    b = TT.tiny3()
    G, rr, rp, alone, cp, e = relief_runs(b, PY.capture)
    assert e.stats["paged_relief_restarts"] > 0
    longer = [g[0].key for g in G if len(cp[g[0].key]) > len(alone[g[0].key])]
    assert longer, "a restarted row's plain capture must be longer than its final attempt"


def test_guard_shrink_compacts_the_pool_and_tokens_stay_equal():
    """rev 3 (review #8): sm_memguard shrinks kv_budget; the paged pool is rebuilt at the new budget (+ slack) once the
    rows fit, with exact block copies and remapped tables; tokens equal the baseline guarded engine."""
    b = TT.tiny3()

    class Guarded(MG.MemGuardMixin, SM.SandEngine):
        pass
    G = specs(seed=12, temp=0.7, cap=24)
    gk = dict(mem_every=2, mem_soft_gib=0.0, min_budget=600, kv_budget=4000, fail_token_rows=8000)
    base = run(Guarded, b, G, **gk)
    e = DP.paged_class(Guarded)(b, TT.piece, [TT.EOS], 7, TT.rec_fn, max_rows=16, admit_rows=16, **gk)
    cap = PY.capture(e, lambda k, t, v: v.copy())
    res = e.run(G)
    toks = {r["key"]: r["token_ids"] for g in res.values() for r in g}
    assert toks == base[1]
    assert e.stats["mem_shrinks"] > 0 and e.stats["paged_compactions"] > 0
    assert e.stats["paged_pool_tokens_now"] < e.paged_pool_tokens and e.stats["paged_leak_blocks"] == 0
    for k in cap:
        if not k.startswith("_"):
            for x, y in zip(cap[k], base[3][k]):
                assert np.max(np.abs(x - y)) < 1e-4


def test_rev10_prefill_sub_waves_and_release_frees_the_view():
    """rev 10 (memory review): an admission's padded prefill is built in sub-waves of <= paged_prefill_tokens padded
    token-rows (here 64: every prompt alone or in pairs), tokens equal the current engine; a released view leaves
    pool.views (no pool <-> view cycle keeping a dropped pool alive)."""
    b = TT.tiny3()
    G = specs(seed=21, temp=0.7, cap=16)
    base = run(SM.SandEngine, b, G)
    paged = run(DP.paged_class(SM.SandEngine), b, G, paged_prefill_tokens=64)
    same(base, paged)
    assert paged[0].stats["paged_prefill_waves"] > paged[0].stats["admits"]
    P = DP.PagedPool(mx, 1, 2, 8, n_blocks=16, block_size=4, impl="ref")
    v = P.new_view()
    v.load_batch(fake_batch([5], L=1)[0])
    assert v in P.views
    v.release()
    assert v not in P.views and P.used_blocks() == 0


def test_rev11_dropped_pool_is_freed_without_the_cyclic_gc():
    """rev 11 (audit M1): with the cyclic GC disabled, a pool and its K / V buffers are freed by refcounting alone:
    (a) a bare pool after view.release() + del; (b) an engine's pool after run() + del engine."""
    import gc
    import weakref
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        P = DP.PagedPool(mx, 2, 2, 8, n_blocks=16, block_size=4, impl="ref")
        v = P.new_view()
        v.load_batch(fake_batch([5, 3], L=2)[0])
        assert all(x is not None for x in P.k + P.v)
        wp = weakref.ref(P)
        v.release()
        del v, P
        assert wp() is None                                   # (a) no cycle keeps the pool (and its arrays) alive

        made = []
        orig = DP.PagedPool

        class Rec(orig):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                made.append(weakref.ref(self))
        DP.PagedPool = Rec
        try:
            b = TT.tiny3()
            e = DP.paged_class(SM.SandEngine)(b, TT.piece, [TT.EOS], 7, TT.rec_fn, vecs=None, max_rows=16,
                                               admit_rows=16, kv_budget=10 ** 6, fail_token_rows=2 * 10 ** 6,
                                               paged_pool_tokens=1024)
            e.run(specs(seed=3, temp=0.7, cap=12))
        finally:
            DP.PagedPool = orig
        assert len(made) == 1
        pool = made[0]()
        assert pool is None or all(x is None for x in pool.k + pool.v)   # buffers dropped deterministically in run()
        del pool, e
        assert made[0]() is None                              # (b) and the pool object itself is gone
    finally:
        if was:
            gc.enable()


def test_rev11_prefill_wave_rule_counts_allocated_slots():
    """rev 11 (audit M2): the sub-wave rule counts rows x ceil(Lmax / 256) x 256 (the BatchKVCache allocation)."""
    assert DP.prefill_slots(1) == 256 and DP.prefill_slots(256) == 256 and DP.prefill_slots(257) == 512
    assert DP.wave_slots([47, 129, 100]) == 3 * 256 and DP.wave_slots([300, 5]) == 2 * 512
    # 15 GSM8K-length prompts: 1,935 logical but 3,840 allocated -> waves of <= 8 rows under the 2,048 cap
    b = TT.tiny3()
    G = specs(seed=5, n=6, branches=(1, 1, 1, 1, 1, 1), temp=0.7, cap=8, lens=(40, 120))
    base = run(SM.SandEngine, b, G)
    paged = run(DP.paged_class(SM.SandEngine), b, G, paged_prefill_tokens=512)      # 2 rows per sub-wave
    same(base, paged)
    assert paged[0].stats["paged_prefill_waves"] >= 3


def test_rev12_long_rows_prefill_in_chunks_into_the_pool():
    """rev 12 (audit N1): a prompt whose padded prefill would allocate more than paged_prefill_tokens slots (a
    re-admitted parked row: prompt + generated) is chunk-prefilled straight into the pool -- no padded cache larger
    than the cap is ever built -- and tokens equal the current engine; also through real park / re-admit cycles."""
    b = TT.tiny3()
    G = specs(seed=31, n=3, branches=(1, 2, 1), temp=0.7, cap=10, lens=(300, 700))
    base = run(SM.SandEngine, b, G)
    paged = run(DP.paged_class(SM.SandEngine), b, G, paged_prefill_tokens=256, paged_chunk_tokens=128)
    same(base, paged)
    st = paged[0].stats
    assert st.get("paged_chunked_rows", 0) >= 1                      # rev 11: a 700-token row built a 768-slot cache
    assert st.get("paged_max_padded_slots", 0) <= 256
    # parks + re-admits (prompt + generated re-prefilled): a tight budget forces them
    G2 = specs(seed=4, branches=(1,), n=6, temp=0.7, cap=70, lens=(150, 200))
    free = run(SM.SandEngine, b, G2)
    tight = run(DP.paged_class(SM.SandEngine), b, G2, kv_budget=600, fail_token_rows=800, max_rows=6, admit_rows=6,
                admit_margin=0, paged_prefill_tokens=128, paged_chunk_tokens=64)
    st2 = tight[0].stats
    assert st2["parks"] > 0 and st2.get("paged_chunked_rows", 0) > 6        # re-admits went through the chunk path
    assert tight[1] == free[1] and tight[2] == free[2]
    assert st2.get("paged_max_padded_slots", 0) <= 128 and st2["paged_leak_blocks"] == 0

"""decode_speed q35paged (CPU, float32, the tiny random mlx_vlm Qwen3.5 of tests/qwen35_gdn/_tiny35.py: 8 layers, GDN at
0,1,2,4,5,6, attention at 3,7; no real model). The paged Qwen3.5 engine (scripts/decode_speed/ds_paged_q35.py) ==
the padded engine record for record; the 9 tests of q35_paged_dd/REPORT.md Q6, plus the switch's scoping / no-rekey
test and the paged park rule.

1 greedy / sampled paged == padded (one row, ragged batches, several waves; same prefill chunking)
2 fork: K drafts == K independent rows; blocks shared, state per row; PrefixHandle fork == the engine's fork
3 retire / admit / clone mixed: check_rows runs at every row op and never fires; tokens equal
4 park / re-admit (unpinned) == unparked
5 pinned rows under a tight budget / pool: restart paths, tokens equal
6 chunked straight-to-pool prefill == padded prefill (same chunking)
7 GDN-state injection + residual push on forked rows == q35_mlx.Q35Engine
8 kernel algorithm (numpy emulation) == reference == padded SDPA at D 256, Hq 8, Hkv 2, blocks 16 / 32
9 negative controls: a missed filter raises; missing / stale gate files refuse the switch
10 the switch is scoped and re-keys nothing (fingerprints, getsource of wrapped functions, module shas)
11 the paged park rule (_pred_cap == the real post-admission capacity) and the card engine under the switch
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.environ.get("Q35_REPO") or os.environ["SAND_TEST_ROOT"]
os.environ.setdefault("DS_ROOT", LIVE)       # rev 2: ds_paged_q35 bootstraps ds_paths from the repo holding it


def _tree_root():
    """The tree that holds ds_paged_q35.py: the repo (tests/decode_speed/ -> ../..) or the patch dir (tests/ -> ../tree)."""
    for r in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "tree"), LIVE):
        r = os.path.abspath(r)
        if os.path.exists(os.path.join(r, "scripts", "decode_speed", "ds_paged_q35.py")):
            return r
    raise RuntimeError("ds_paged_q35.py not found")


ROOT = _tree_root()
sys.path.insert(0, os.path.join(ROOT, "scripts", "decode_speed"))
for _d in (os.path.join(LIVE, "scripts", "decode_speed"), os.path.join(LIVE, "scripts", "sand_models"),
           os.path.join(LIVE, "tests", "qwen35_gdn")):
    if _d not in sys.path:
        sys.path.append(_d)
if not os.environ.get("DS_GATE_LOG"):
    import tempfile
    os.environ["DS_GATE_LOG"] = os.path.join(tempfile.mkdtemp(prefix="ds_gate_log_"), "stage_gate.log")

from _tiny35 import EOS, full_greedy, mx, piece, tiny     # noqa: E402  (paths, MLX on CPU, cache limit 0)
import bc_mlx as M            # noqa: E402
import q35_mlx as QM          # noqa: E402
import sm_mlx as SM           # noqa: E402
import sm_park as PK          # noqa: E402
import sm_parity as PY        # noqa: E402
import ds_paged as DP         # noqa: E402
import ds_paged_q35 as PQ     # noqa: E402

mx.set_default_device(mx.cpu)
mx.set_cache_limit(0)
Q35MOD = __import__(PQ.Q35_ATTN, fromlist=["x"])
ORIG_SDPA = Q35MOD.scaled_dot_product_attention
assert os.path.dirname(os.path.abspath(PQ.__file__)) == os.path.join(ROOT, "scripts", "decode_speed")


def rec_fn(live):
    return dict(key=live.spec.key, cfg=live.spec.meta.get("cfg"), stream=live.spec.stream, token_ids=list(live.gen),
                n_gen=len(live.gen), finish_reason=live.finish, n_dec=live.n_dec)


def Base():
    return SM.engine_class("qwen3.5")              # SandQ35Engine (RestartMixin, q35_mlx.Q35Engine)


def prompts(n, seed=0, lens=(5, 40)):
    rng = np.random.default_rng(seed)
    return [[int(x) for x in rng.integers(1, 60, int(rng.integers(*lens)))] for _ in range(n)]


def specs(seed=0, n=4, branches=(1, 3, 2, 1), temp=0.0, cap=20, resid=None, state=None, lens=(5, 40), qid=None):
    out = []
    for i, p in enumerate(prompts(n, seed, lens)):
        g = []
        for j in range(branches[i % len(branches)]):
            pinned = resid is not None or bool(state)
            g.append(M.RowSpec(key=f"q{i}|b{j}", group=f"q{i}", branch=j, tokens=p, n_prompt=len(p), stream=f"s{j}",
                               temp=temp, top_p=0.95 if temp else 1.0, top_k=20, cap=cap,
                               push=(0.0, None) if pinned else None,
                               meta=dict(qid=qid or f"q{i}", cfg=f"b{j}", resid=resid, state=state)))
        out.append(g)
    return out


KW = dict(max_rows=16, admit_rows=16, kv_budget=10 ** 6, fail_token_rows=2 * 10 ** 6, prefill_step=64)


def run(cls, b, groups, controller=None, stop=(EOS,), **kw):
    a = dict(KW)
    if issubclass(cls, DP.PagedKVMixin):
        a["paged_pool_tokens"] = 8192               # RSS: the default pool would be the (huge) test budget
    a.update(kw)
    e = cls(b, piece, list(stop), 7, rec_fn, **a)
    cap = PY.capture(e, lambda k, t, v: v.copy())
    res = e.run(groups, controller=controller)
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
        assert len(ca[k]) == len(cb[k]), k
        for x, y in zip(ca[k], cb[k]):
            assert np.max(np.abs(x - y)) < tol, k


def clean(e):
    assert e.stats["paged35"] == 1 and e.stats["paged_impl"] == "ref" and e.stats["paged_leak_blocks"] == 0
    assert e.stats["paged_check_rows"] > 0
    assert Q35MOD.scaled_dot_product_attention is ORIG_SDPA
    assert PQ.Q35_ATTN not in DP.ALLOWED_ATTN_MODULES and not getattr(DP._attn_modules, "_ds_q35", False)


# ------------------------------------------------------------------------------------------------------------ 1
@pytest.mark.parametrize("temp", [0.0, 0.7])
def test_1_paged_equals_padded_ragged_waves(temp):
    b = tiny()
    G = specs(seed=1, branches=(1,), n=5, temp=temp, cap=16)
    base = run(Base(), b, G, admit_rows=2)
    paged = run(PQ.paged_q35_class(Base()), b, G, admit_rows=2)
    same(base, paged)
    clean(paged[0])
    assert paged[0].stats["admits"] >= 2
    if temp == 0.0:                                     # and both == the no-cache full-recompute reference
        for g in G:
            s = g[0]
            assert paged[1][s.key] == full_greedy(b, s.tokens, 16)[:len(paged[1][s.key])]


def test_1b_one_row_equals_full_recompute():
    b = tiny()
    G = specs(seed=2, branches=(1,), n=1, cap=24)
    e, toks, _, _ = run(PQ.paged_q35_class(Base()), b, G)
    s = G[0][0]
    assert toks[s.key] == full_greedy(b, s.tokens, 24)[:len(toks[s.key])]
    clean(e)


# ------------------------------------------------------------------------------------------------------------ 2
def test_2_fork_drafts_equal_independent_rows_and_share_blocks():
    b = tiny()
    p = prompts(1, seed=3, lens=(40, 41))[0]          # 39 prefilled tokens: one full block of 32 + a partial one
    K = 4
    forked = [[M.RowSpec(key=f"f|{j}", group="f", branch=j, tokens=p, n_prompt=len(p), stream=f"s{j}", temp=0.8,
                         top_p=0.95, top_k=20, cap=12, meta=dict(qid="Q", cfg=f"b{j}")) for j in range(K)]]
    indep = [[M.RowSpec(key=f"i{j}|0", group=f"i{j}", branch=0, tokens=p, n_prompt=len(p), stream=f"s{j}", temp=0.8,
                        top_p=0.95, top_k=20, cap=12, meta=dict(qid="Q", cfg=f"b{j}"))] for j in range(K)]
    cls = PQ.paged_q35_class(Base())
    seen = {}
    orig = cls._prefill

    def spy(self, sp):
        hc, rows = orig(self, sp)
        v = self.layout.view(hc)
        if len(sp) == K and "ref" not in seen:
            seen["ref"] = [int(self.pool.ref[t[0]]) for t in v.tables]
            seen["same_first_block"] = len({t[0] for t in v.tables}) == 1
            seen["batch"] = {li: [int(a.shape[0]) for a in hc[li].cache] for li in self.layout.gdn}
        return hc, rows
    cls._prefill = spy
    ef, tf, _, _ = run(cls, b, forked)
    ei, ti, _, _ = run(PQ.paged_q35_class(Base()), b, indep, admit_rows=1)    # K separate prefills
    for j in range(K):
        assert tf[f"f|{j}"] == ti[f"i{j}|0"]
    assert len({tuple(tf[f"f|{j}"]) for j in range(K)}) > 1      # different streams did diverge
    assert seen["same_first_block"] and seen["ref"] == [K] * K       # prompt blocks shared by the K drafts
    assert all(v == [K, K] for v in seen["batch"].values())          # each draft its own conv window and S row
    assert ef.stats["paged_cow"] >= K - 1                             # the shared partial block was copied on write
    clean(ef)


def test_2b_prefix_handle_fork_equals_engine_fork():
    b = tiny()
    cls = PQ.paged_q35_class(Base())
    e = cls(b, piece, [EOS], 7, rec_fn, paged_pool_tokens=4096, **KW)
    p = prompts(1, seed=4, lens=(30, 31))[0]
    sp = [M.RowSpec(key=f"x|{j}", group="x", branch=j, tokens=p, n_prompt=len(p), stream=f"s{j}", temp=0.0,
                    top_p=1.0, top_k=20, cap=8, meta=dict(qid="x")) for j in range(3)]
    with PQ.q35_allowed(), DP.paged_attention_installed(b.layers):
        e.pool = DP.PagedPool(mx, *e._dims(), n_blocks=128, block_size=e.paged_bs, impl="ref")
        hc, rows = e._prefill(sp)                       # the engine fork: 3 rows, then the answer-start column
        lay = e.layout
        one = e._prefill(sp[:1])[0]                     # one row at the same position
        h = PQ.PrefixHandle(one, 0, lay)
        blk = h.table
        assert all(int(e.pool.ref[x]) == 2 for x in blk)               # the row + the handle
        fk = h.fork(3)
        assert all(int(e.pool.ref[x]) == 5 for x in blk)
        for li in lay.gdn:
            for a, c in zip(fk[li].cache, hc[li].cache):
                assert np.max(np.abs(np.array(a) - np.array(c))) < 1e-6  # == the engine fork's (batch 3 vs 1)
        # the forked state is a copy: changing it leaves the handle untouched
        before = np.array(h.state[lay.gdn[0]][1])
        fk[lay.gdn[0]][1] = fk[lay.gdn[0]][1] + 1.0
        assert np.array_equal(np.array(h.state[lay.gdn[0]][1]), before)
        fk[lay.gdn[0]][1] = fk[lay.gdn[0]][1] - 1.0
        # one decode step from both lists: identical logits
        inp = mx.array(np.asarray([[r.next_tok] for r in rows], np.int32))
        la = e._lm()(inp, cache=hc)
        lb = e._lm()(inp, cache=fk)
        assert np.max(np.abs(np.array(la) - np.array(lb))) < 1e-5
        PQ.check_rows(fk, 3)
        lay.view(fk).release()
        h.release()
        assert all(int(e.pool.ref[x]) == 1 for x in blk)
        with pytest.raises(DP.PagedFail, match="released"):
            h.fork(1)
        e.pool.drop()


# ------------------------------------------------------------------------------------------------------------ 3
class CloneAt:
    """Clone branch 0 into every other branch at generated length 6 (once per group); a cap-3 branch has finished by
    then and re-enters as a copy."""

    def __init__(self):
        self.done = set()

    def free(self, gid):
        return False

    def __call__(self, gid, rows, now):
        if gid in self.done or now < 6 or len(rows) < 2:
            return []
        self.done.add(gid)
        return [("clone", br, 0) for br in sorted(rows) if br != 0 and rows[0].finish is None]


def test_3_retire_admit_clone_mixed():
    b = tiny()
    G = specs(seed=6, branches=(3, 2, 1), n=5, temp=0.7, cap=18)
    G = [[dataclasses.replace(r, cap=3) if r.branch == 2 else r for r in g] for g in G]
    G[1] = [dataclasses.replace(r, cap=9) for r in G[1]]               # rows retiring at different times
    base = run(QM.Q35Engine, b, G, controller=CloneAt(), admit_rows=3)
    paged = run(PQ.paged_q35_class(QM.Q35Engine), b, G, controller=CloneAt(), admit_rows=3)
    same(base, paged)
    e = paged[0]
    assert e.stats["clones"] == base[0].stats["clones"] > 0 and e.stats["admits"] >= 2
    assert len(paged[1]["q0|b2"]) > 3                                  # the finished b2 re-entered as b0's copy
    clean(e)


# ------------------------------------------------------------------------------------------------------------ 4
def test_4_park_readmit_unpinned_equals_unparked():
    b = tiny()
    never = (10 ** 6,)                                   # rows run to cap: the park is deterministic
    G = specs(seed=8, branches=(1,), n=6, temp=0.7, cap=60, lens=(60, 90))
    free = run(Base(), b, G, stop=never)
    tight = run(PQ.paged_q35_class(Base()), b, G, kv_budget=840, fail_token_rows=1200, max_rows=6, admit_rows=6,
                admit_margin=0, stop=never, paged_pool_tokens=None)     # rev 2 (audit S2): the DEFAULT pool
    assert tight[0].stats["parks"] > 0
    assert tight[0].paged_pool_tokens == 840 - 114 + 2 * 6 * 32               # kv_budget - state_tok + 2 blocks / row
    assert not tight[0].stats.get("paged_relief_parks") and not tight[0].stats.get("paged_relief_restarts")
    assert tight[1] == free[1] and tight[2] == free[2]
    assert SM.GROW == 256                                                # the scoped projection global is restored
    clean(tight[0])


# ------------------------------------------------------------------------------------------------------------ 5
def test_5_pinned_rows_restart_under_tight_budget_and_pool():
    b = tiny()
    vec = {3: np.zeros(64, np.float32)}
    never = (10 ** 6,)                                   # a stop id the toy vocabulary never produces: rows run to cap
    G = specs(seed=9, branches=(1,), n=3, temp=0.0, cap=200, resid=(3, 0.0), lens=(60, 90))
    free = run(Base(), b, G, vecs=vec, stop=never)
    # (a) the budget: RestartMixin restarts the least-progressed pinned row above the fail line
    rs = run(PQ.paged_q35_class(Base()), b, G, vecs=vec, kv_budget=700, fail_token_rows=720, max_rows=4, admit_rows=4,
             admit_margin=0, stop=never)
    assert rs[0].stats["restarts"] > 0 and rs[0].stats["parks"] == 0
    assert rs[1] == free[1]
    clean(rs[0])
    # (b) the pool: a budget that never binds, a pool that does -> ds_paged's relief restarts instead of failing
    rp = run(PQ.paged_q35_class(Base()), b, G, vecs=vec, kv_budget=700, fail_token_rows=10 ** 6, max_rows=4,
             admit_rows=4, admit_margin=0, paged_pool_tokens=512, stop=never)      # 16 blocks < 2 rows x 9 + 2
    assert rp[0].stats.get("paged_relief_restarts", 0) > 0
    assert rp[1] == free[1]
    clean(rp[0])


# ------------------------------------------------------------------------------------------------------------ 6
def test_6_chunked_straight_to_pool_prefill_equals_padded():
    b = tiny()
    G = specs(seed=10, branches=(1, 2), n=4, temp=0.0, cap=12, lens=(50, 80))
    step = 16
    base = run(Base(), b, G, prefill_step=step, admit_rows=1)          # one prompt per prefill: same chunk starts
    paged = run(PQ.paged_q35_class(Base()), b, G, prefill_step=step, admit_rows=1, paged_prefill_tokens=1,
                paged_chunk_tokens=step)
    same(base, paged)
    assert paged[0].stats["paged_chunked_rows"] == 4
    clean(paged[0])


# ------------------------------------------------------------------------------------------------------------ 7
def test_7_state_injection_and_push_on_forked_rows():
    b = tiny()
    d = QM.dims_of(b)
    rng = np.random.default_rng(11)
    dS = {l: (rng.normal(size=(d["Hv"], d["Dv"], d["Dk"])) * 0.5).astype(np.float32) for l in d["gdn"]}
    vecs = {3: rng.normal(size=64).astype(np.float32), 5: rng.normal(size=64).astype(np.float32)}
    G = []
    for i, p in enumerate(prompts(3, seed=12, lens=(10, 30))):
        rows = [dict(), dict(state={l: 1.0 for l in d["gdn"]}), dict(resid=(5, 2.0)),
                dict(state={d["gdn"][0]: 0.5}, resid=(3, 1.0))]
        G.append([M.RowSpec(key=f"q{i}|{j}", group=f"q{i}", branch=j, tokens=p, n_prompt=len(p), stream=f"s{j}",
                            temp=0.7, top_p=0.95, top_k=20, cap=14, push=(0.0, None) if r else None,
                            meta=dict(qid=f"q{i}", cfg=f"c{j}", resid=r.get("resid"), state=r.get("state")))
                  for j, r in enumerate(rows)])
    base = run(QM.Q35Engine, b, G, vecs=vecs, dS=dS)
    paged = run(PQ.paged_q35_class(QM.Q35Engine), b, G, vecs=vecs, dS=dS)
    same(base, paged)
    assert paged[0].stats["injected_rows"] == base[0].stats["injected_rows"] == 6
    zero = run(PQ.paged_q35_class(QM.Q35Engine), b, G, vecs={k: 0 * v for k, v in vecs.items()},
               dS={k: 0 * v for k, v in dS.items()})
    assert zero[1]["q0|0"] == paged[1]["q0|0"]                       # the unsteered row is unchanged
    assert any(zero[1][f"q{i}|{j}"] != paged[1][f"q{i}|{j}"] for i in range(3) for j in (1, 2, 3))   # steering acted
    clean(paged[0])


# ------------------------------------------------------------------------------------------------------------ 8
@pytest.mark.parametrize("bs", [16, 32])
def test_8_kernel_algorithm_at_qwen35_shape(bs):
    rng = np.random.default_rng(13)
    lens, Hkv, Hq, D = [5, 70, 33, 1], 2, 8, 256
    end = max(lens)
    keys = rng.standard_normal((len(lens), Hkv, end, D)).astype(np.float32)
    vals = rng.standard_normal((len(lens), Hkv, end, D)).astype(np.float32)
    P = DP.PagedPool(mx, 1, Hkv, D, n_blocks=64, block_size=bs, impl="ref")
    rng.shuffle(P.free)
    P.ensure(0, mx.float32)
    tables = [[P.alloc() for _ in range(-(-n // bs))] for n in lens]
    for r, (t, n) in enumerate(zip(tables, lens)):
        sl = mx.array(P.slots(t)[:n].astype(np.int32))
        P.k[0][sl] = mx.array(keys[r, :, end - n:].transpose(1, 0, 2))
        P.v[0][sl] = mx.array(vals[r, :, end - n:].transpose(1, 0, 2))
    q = mx.array(rng.standard_normal((len(lens), Hq, 1, D)).astype(np.float32))
    scale = D ** -0.5
    pads = [end - n for n in lens]
    mask = mx.array((np.arange(end)[None, :] >= np.asarray(pads)[:, None])[:, None, None, :])
    padded = mx.fast.scaled_dot_product_attention(q, mx.array(keys), mx.array(vals), scale=scale, mask=mask)
    ref = DP.paged_attention_ref(mx, q, P.k[0], P.v[0], [P.slots(t)[:n] for t, n in zip(tables, lens)], scale)
    assert np.max(np.abs(np.array(ref) - np.array(padded))) < 2e-6
    table = np.zeros((len(lens), max(len(t) for t in tables)), np.int32)
    for r, t in enumerate(tables):
        table[r, :len(t)] = t
    for nblk in (1, 7, 64):
        emu = DP.emulate_kernel_np(np.array(q)[:, :, 0], np.array(P.k[0]), np.array(P.v[0]), table, lens, scale, bs,
                                   nblk)
        assert np.max(np.abs(emu - np.array(ref)[:, :, 0])) < 2e-6, nblk


def test_8b_kernel_check_harness_on_cpu():
    """GPU check 1's harness, with the numpy emulation standing in for the Metal kernel (small shapes)."""
    def emu(mx_, q, kp, vp, table, lens, scale, bs, nblk):
        o = DP.emulate_kernel_np(np.array(q.astype(mx_.float32))[:, :, 0], np.array(kp.astype(mx_.float32)),
                                 np.array(vp.astype(mx_.float32)), np.array(table), np.array(lens), scale, bs, nblk)
        return mx_.array(o[:, :, None, :]).astype(q.dtype)
    PQ.register()
    try:
        r = PQ.kernel_check(mx, attend=emu, cases=dict(D=64, lens=(1, 33, 40), block_sizes=(16,), nblk=4))
    finally:
        PQ.unregister()
    assert r["cases"] == 2 and r["failed"] == 0, r
    bad = PQ.kernel_check(mx, attend=lambda *a: emu(*a) * 0.5, cases=dict(D=64, lens=(33,), block_sizes=(16,),
                                                                         dtypes=("float32",), nblk=4))
    PQ.unregister()
    assert bad["failed"] == 1


# ------------------------------------------------------------------------------------------------------------ 9
def test_9a_missed_filter_raises():
    b = tiny()
    cls = PQ.paged_q35_class(Base())
    AC = PQ._arrays_cache_cls()
    lay = PQ.HybridCaches.of_layers(b.layers)
    target = {}
    orig = cls._prefill

    def spy(self, sp):
        hc, rows = orig(self, sp)
        target["c"] = hc[lay.gdn[2]]                    # this ONE GDN cache will miss the next filter
        return hc, rows
    cls._prefill = spy
    orig_filter = AC.filter

    def lossy(self, idx):
        if self is target.get("c"):
            return None
        return orig_filter(self, idx)
    AC.filter = lossy
    try:
        G = specs(seed=14, branches=(2,), n=2, temp=0.0, cap=10)
        G = [[dataclasses.replace(r, cap=3) if r.branch == 1 else r for r in g] for g in G]   # a retire = a filter
        with pytest.raises(DP.PagedFail, match="check_rows"):
            run(cls, b, G)
    finally:
        AC.filter = orig_filter
    assert Q35MOD.scaled_dot_product_attention is ORIG_SDPA and not getattr(DP._attn_modules, "_ds_q35", False)
    # the same on a hand-built list: the state array keeps 2 rows, the view has 1
    with PQ.q35_allowed(), DP.paged_attention_installed(b.layers):
        e = cls(b, piece, [EOS], 7, rec_fn, paged_pool_tokens=2048, **KW)
        e.pool = DP.PagedPool(mx, *e._dims(), n_blocks=64, block_size=32, impl="ref")
        hc, _ = orig(e, specs(seed=15, branches=(2,), n=1)[0])
        ia = mx.array(np.asarray([0], np.int32))
        for li, c in enumerate(hc):
            if li != lay.gdn[0]:
                c.filter(ia)
        with pytest.raises(DP.PagedFail, match=f"GDN layer {lay.gdn[0]} state 0 has batch 2"):
            PQ.check_rows(hc)
        e.pool.drop()


def test_9b_switch_refused_without_its_gate_files(tmp_path):
    import ds_speedups as DS
    PQ.unregister()
    with pytest.raises(DS.SpeedupFail):
        DS.parse("paged35")                              # unknown until registered
    PQ.register()
    try:
        assert DS.parse("paged35,f2") == ["f2", "paged35"]
        out = str(tmp_path)
        models = {"qwen3.5-0.8b": "qwen3.5"}
        r = DS.check_result("paged35", "qwen3.5-0.8b", "sand_models", out)
        assert not r["ok"] and "kernel35.json missing" in r["why"]
        assert DS.gate(["paged35"], models, "sand_models", out)[0].startswith("DS_FAIL speedup paged35")
        assert DS.gate_global(["paged35"], ["qwen3.5"], out)[0].startswith("DS_FAIL speedup paged35")
        assert DS.gate_global(["paged35"], ["qwen3"], out) == []           # other families: not its business
        fp = DS.fingerprint("paged35")
        assert fp == PQ.fingerprint()
        json.dump(dict(failed=0, fingerprint=fp), open(os.path.join(out, "kernel35.json"), "w"))
        json.dump(dict(ok=True, fingerprint=dict(fp, code="stale")), open(os.path.join(out, "engine35.json"), "w"))
        assert "stale" in DS.check_result("paged35", "qwen3.5-0.8b", "sand_models", out)["why"]
        json.dump(dict(ok=True, fingerprint=fp), open(os.path.join(out, "engine35.json"), "w"))
        assert DS.gate_global(["paged35"], ["qwen3.5"], out) == []
        r = DS.check_result("paged35", "qwen3.5-0.8b", "sand_models", out)
        assert not r["ok"] and "parity_paged35_sand_models_qwen3.5-0.8b.json missing" in r["why"]
        json.dump(dict(ok=True, switch_live=True, fingerprint=fp),
                  open(DS.parity_file("paged35", "sand_models", "qwen3.5-0.8b", out), "w"))
        assert DS.gate(["paged35"], models, "sand_models", out) == []
        assert DS.gate(["paged35"], models, "sand_math500_models", out) != []   # per stage
    finally:
        PQ.unregister()
    assert "paged35" not in DS.SWITCH_FAMILY and "paged35" not in DS.ENGINE_SWITCHES


# ----------------------------------------------------------------------------------------------------------- 10
def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def test_10_switch_scoped_and_rekeys_nothing():
    import ds_speedups as DS
    import sm_q35 as SQ
    PQ.unregister()
    others = ("paged", "f1", "f2", "q35prof", "q35xl")
    fps = {s: DS.fingerprint(s) for s in others}
    funcs = dict(sm_engine=SM.engine_class, sq_engine=SQ.engine_class, applied=DS.applied,
                 check=DS.check_result, gate_global=DS.gate_global)
    srcs = {k: inspect.getsource(f) for k, f in funcs.items()}
    tables = (dict(DS.SWITCH_FAMILY), tuple(DS.ENGINE_SWITCHES), dict(DS.FP_FILES))
    mods = [DP, DS, PK, SM, SQ, QM]
    shas = {m.__name__: _sha(m.__file__) for m in mods}
    assert DS.variant(["f2"], "qwen3.5") == "ds:f2"
    PQ.register()
    try:
        assert DS.variant(["f2"], "qwen3.5") == "ds:f2" and DS.variant(["paged"], "qwen3") == "ds:paged"
        assert DS.variant(["paged35", "f2"], "qwen3.5") == "ds:f2+paged35"
        assert DS.variant(["paged35"], "qwen3") == "baseline"
        with DS.applied(["paged35"], "qwen3.5", "qwen3.5-0.8b") as a:
            assert a == ["paged35"]
            assert issubclass(SM.engine_class("qwen3.5"), PQ.PagedQ35Mixin)
            assert not issubclass(SM.engine_class("qwen3"), DP.PagedKVMixin)
            card = SQ.engine_class()
            assert card.__mro__[1] is PQ.PagedParkRuleMixin and issubclass(card, PQ.PagedQ35Mixin)
            for k, f in dict(sm_engine=SM.engine_class, sq_engine=SQ.engine_class, applied=DS.applied,
                             check=DS.check_result, gate_global=DS.gate_global).items():
                assert inspect.getsource(f) == srcs[k], k              # stage keys hash getsource: unchanged
            assert {s: DS.fingerprint(s) for s in others} == fps
            with pytest.raises(DP.PagedFail, match="nested"):
                with PQ.paged35_engine():
                    pass
        with DS.applied(["paged35"], "qwen3", "qwen3-1.7b") as a:     # another family: nothing applied
            assert a == [] and SM.engine_class is funcs["sm_engine"]
        assert SM.engine_class is funcs["sm_engine"] and SQ.engine_class is funcs["sq_engine"]
    finally:
        PQ.unregister()
    assert (DS.applied, DS.check_result, DS.gate_global) == (funcs["applied"], funcs["check"], funcs["gate_global"])
    assert (dict(DS.SWITCH_FAMILY), tuple(DS.ENGINE_SWITCHES), dict(DS.FP_FILES)) == tables
    assert {s: DS.fingerprint(s) for s in others} == fps
    assert {m.__name__: _sha(m.__file__) for m in mods} == shas
    assert DP.ALLOWED_ATTN_MODULES == ("mlx_vlm.models.qwen3.language",)


# ----------------------------------------------------------------------------------------------------------- 11
def test_11_paged_park_rule_and_card_engine_under_the_switch():
    b = tiny()
    cls = PQ.park_rule_class(type("E", (PK.ParkBoundMixin, PQ.paged_q35_class(Base())), {}))
    assert cls._pred_cap is not PK.ParkBoundMixin._pred_cap
    caps = []
    orig = cls._prefill

    def spy(self, sp):
        hc, rows = orig(self, sp)
        if len(sp) == 1:
            caps.append((self._capacity(hc), self._pred_cap(len(sp[0].tokens)), self.GROW))
        return hc, rows
    cls._prefill = spy
    parked_at = []
    orig_rs = cls._resume_spec

    def rs_spy(self, r):
        parked_at.append((r.spec.key, self.stats["steps"]))
        return orig_rs(self, r)
    cls._resume_spec = rs_spy
    never = (10 ** 6,)
    G = specs(seed=16, branches=(1,), n=6, temp=0.7, cap=120, lens=(40, 90))
    free = run(Base(), b, G, stop=never)
    tight = run(cls, b, G, kv_budget=600, fail_token_rows=1200, max_rows=6, admit_rows=1, paged_block_size=16,
                admit_margin=0, stop=never)
    assert caps and all(c == p and g == 16 for c, p, g in caps), caps   # the rule == the real capacity, GROW = BS
    assert tight[1] == free[1] and tight[0].stats["parks"] > 0
    assert len(parked_at) == len(set(parked_at)) == tight[0].stats["parks"]   # no row parked twice in one step (storm)
    clean(tight[0])
    # sm_q35's card engine (memory guard + bounded parks + presence penalty) on the paged base, under the switch
    import sm_q35 as SQ
    import ds_speedups as DS
    PQ.register()
    try:
        kw = dict(KW, paged_pool_tokens=8192, presence={"off": 1.5, "on": 1.5}, mem_soft_gib=None, mem_hard_gib=None)
        Gc = specs(seed=17, branches=(2, 1), n=3, temp=0.7, cap=14)
        padded = SQ.make_engine(b, piece, [EOS], 7, rec_fn, **{k: v for k, v in kw.items() if k != "paged_pool_tokens"})
        rp = padded.run(Gc)
        with DS.applied(["paged35"], "qwen3.5", "qwen3.5-0.8b"):
            pe = SQ.make_engine(b, piece, [EOS], 7, rec_fn, **kw)
            assert isinstance(pe, PQ.PagedQ35Mixin) and type(pe).__mro__[1] is PQ.PagedParkRuleMixin
            rq = pe.run(Gc)
        assert {r["key"]: r["token_ids"] for g in rp.values() for r in g} == \
               {r["key"]: r["token_ids"] for g in rq.values() for r in g}
        assert pe.stats["penalised_rows"] == padded.stats["penalised_rows"] > 0
        clean(pe)
    finally:
        PQ.unregister()

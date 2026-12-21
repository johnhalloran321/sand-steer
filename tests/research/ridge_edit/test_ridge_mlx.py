"""CPU parity tests of scripts/think_edit/te_ridge_mlx.py (tiny random-weight Qwen3, MLX CPU device, no weights
downloaded, no GPU)."""
from __future__ import annotations

import numpy as np
import pytest

from ridge_helpers import D, F, NL, V, M, full_states, make_cache, mx, rows_for, tiny  # noqa: E402

import te_ridge as RG          # noqa: E402
import te_ridge_mlx as RM      # noqa: E402

KW = dict(tok_budget=64, max_rows=4, chunk_tokens=8, make_cache=make_cache)


def all_pos(rows):
    want = {i: np.arange(r.n) for i, r in enumerate(rows)}
    slot, q = {}, 0
    for i, r in enumerate(rows):
        for j in range(r.n):
            slot[(i, j)] = q
            q += 1
    return want, slot, q


def last_np(b, rows, edits=None, **kw):
    want, slot, n = all_pos(rows)
    return np.array(RM.last_states(b, rows, want, slot, n, edits=edits, fw=dict(KW, **kw)).astype(mx.float32))


def factors(rng, Fk, k):
    return dict(kind="factors", U=rng.normal(size=(D, k)).astype(np.float32),
                V=rng.normal(size=(Fk, k)).astype(np.float32))


def test_zero_edit_is_bit_exact_unedited():
    b = tiny(mx.bfloat16)
    rows = rows_for(np.random.default_rng(1))
    base = last_np(b, rows)
    zeros = [
        [(0, RM.RidgeDelta(dict(kind="dense", W=np.zeros((D, F), np.float32)), 1.0, "down")),
         (1, RM.RidgeDelta(dict(kind="factors", U=np.zeros((D, 3), np.float32), V=np.ones((F, 3), np.float32)),
                           2.0, "down"))],
        [(1, RM.RidgeDelta(dict(kind="dense", W=np.zeros((D, D), np.float32)), 1.0, "resid")),
         (NL - 1, RM.RidgeDelta(factors(np.random.default_rng(2), D, 4), 0.0, "resid"))],
        [(2, RM.RidgeDelta(dict(kind="factors", U=np.zeros((D, 1), np.float32), V=np.ones((F, 1), np.float32)),
                           1.0, "down"))],
    ]
    for ed in zeros:
        assert np.array_equal(base, last_np(b, rows, edits=ed))
    ne = last_np(b, rows, edits=[(1, RM.RidgeDelta(factors(np.random.default_rng(3), D, 2), 0.5, "resid"))])
    assert not np.array_equal(base, ne)


def test_tf_forward_multi_equals_te_mlx_tf_forward():
    """One edit, no early stop: tf_forward_multi == te_mlx.tf_forward bit for bit (bf16)."""
    b = tiny(mx.bfloat16)
    rows = rows_for(np.random.default_rng(4))
    rng = np.random.default_rng(5)
    u, v = rng.normal(size=D).astype(np.float32), rng.normal(size=F).astype(np.float32)
    for edit in (None, (1, M.LPDelta(u, v, 0.3)), (NL - 1, M.ConstDelta(u, 0.7))):
        got = {}
        ref = {}
        want, slot, n = all_pos(rows)

        def ch(store):
            def f(idx, s, e, H, A):
                hs = M.chunk_hits(rows, idx, s, e, want)
                if hs:
                    X = np.array(M.gather(H[NL - 1], hs).astype(mx.float32))
                    for q, (_, i, j, _) in enumerate(hs):
                        store[(i, j)] = X[q]
            return f
        M.tf_forward(b, rows, ch(ref), edit=edit, **KW)
        RM.tf_forward_multi(b, rows, ch(got), edits=[edit] if edit else None, **KW)
        assert set(got) == set(ref) and all(np.array_equal(got[k], ref[k]) for k in ref)


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_rank1_down_reproduces_lpdelta_exactly(dtype):
    dt = getattr(mx, dtype)
    rng = np.random.default_rng(6)
    u, v, scale = rng.normal(size=D).astype(np.float32), rng.normal(size=F).astype(np.float32), 0.37
    x = mx.array(rng.normal(size=(2, 5, F)).astype(np.float32)).astype(dt)
    h = mx.array(rng.normal(size=(2, 5, D)).astype(np.float32)).astype(dt)
    lp = M.LPDelta(u, v, scale)
    rd = RM.RidgeDelta(dict(kind="factors", U=u[:, None], V=v[:, None]), scale, "down")
    lp.tap(x)
    rd.tap(x)
    for hh in (h, h[:, -1:]):
        assert np.array_equal(np.array(lp.delta(hh).astype(mx.float32)), np.array(rd.delta(hh).astype(mx.float32)))
    # through the model (teacher-forced, mid layer)
    b = tiny(dt)
    rows = rows_for(np.random.default_rng(7))
    a1 = last_np(b, rows, edits=[(1, M.LPDelta(u, v, scale))])
    a2 = last_np(b, rows, edits=[(1, RM.RidgeDelta(dict(kind="factors", U=u[:, None], V=v[:, None]), scale, "down"))])
    assert np.array_equal(a1, a2)


def test_resid_rank1_tied_reproduces_projection():
    """resid rank-1 with v = u: h -> h + s (u . h) u (the tied projection form); and == the dense s u u^T edit."""
    rng = np.random.default_rng(8)
    u = rng.normal(size=D)
    u = (u / np.linalg.norm(u)).astype(np.float32)
    s = 1.7
    h = rng.normal(size=(3, 4, D)).astype(np.float32)
    rd = RM.RidgeDelta(dict(kind="factors", U=u[:, None], V=u[:, None]), s, "resid")
    got = np.array(mx.array(h) + rd.delta(mx.array(h)))
    proj = h + s * (h @ u)[..., None] * u
    assert np.allclose(got, proj, atol=1e-5)
    dense = RM.RidgeDelta(dict(kind="dense", W=np.outer(u, u).astype(np.float32)), s, "resid")
    assert np.allclose(np.array(mx.array(h) + dense.delta(mx.array(h))), proj, atol=1e-5)
    # a resid edit reads exactly the tensor the layer-output hook receives (the layer's output before the edit)
    b = tiny(mx.float32)
    seq = [int(x) for x in rng.integers(1, 59, size=11)]
    W = rng.normal(size=(D, D)).astype(np.float32) * 0.1
    pre = full_states(b, seq, 1)
    post = full_states(b, seq, 1, {1: M.GenEdit(provider=RM.RidgeDelta(dict(kind="dense", W=W), 0.5, "resid"),
                                                 positions="all")})
    assert np.allclose(post, pre + 0.5 * pre @ W.T, atol=1e-4)


@pytest.mark.parametrize("k", [3, "full"])
def test_down_edit_equals_weight_edit(k):
    """push = s dW a_l(t) at layer l's output == W_down += s dW (all positions; downstream layers included)."""
    b = tiny(mx.float32)
    rng = np.random.default_rng(9)
    seq = [int(x) for x in rng.integers(1, 59, size=13)]
    e = factors(rng, F, 3) if k == 3 else dict(kind="dense", W=rng.normal(size=(D, F)).astype(np.float32))
    dW = RG.dense_of(e).astype(np.float32)
    s = 0.05
    for layer in (1, NL - 1):
        prov = RM.RidgeDelta(e, s, "down")
        M.add_tap(b, layer, prov.tap)
        try:
            hooked = full_states(b, seq, NL - 1, {layer: M.GenEdit(provider=prov, positions="all")})
        finally:
            M.clear_taps(b)
        lin = b.layers[layer].mlp.down_proj
        W0 = lin.weight
        lin.weight = W0 + mx.array(s * dW)
        try:
            weighted = full_states(b, seq, NL - 1)
        finally:
            lin.weight = W0
        assert np.allclose(hooked, weighted, atol=1e-3, rtol=1e-4)


def test_cached_push_equals_forward_at_last_layer():
    """ridge_b's cached screening path == a teacher-forced forward with the edit at the last layer (bf16, exact)."""
    b = tiny(mx.bfloat16)
    rows = rows_for(np.random.default_rng(10), n=4)
    want, slot, n = all_pos(rows)
    fw = dict(tok_budget=64, max_rows=4, chunk_tokens=64, make_cache=make_cache)
    bits = RM.capture_bits(b, rows, want, slot, n, h_layers=[NL - 1], a_layers=[NL - 1], fw=fw)
    Hb = mx.array(RG.bits_f32(bits[f"h{NL - 1}"])).astype(mx.bfloat16)
    rng = np.random.default_rng(11)
    for key, e in (("down", factors(rng, F, 2)), ("resid", factors(rng, D, 2)),
                   ("down", dict(kind="factors", U=rng.normal(size=(D, 1)).astype(np.float32),
                                 V=rng.normal(size=(F, 1)).astype(np.float32)))):
        prov = RM.RidgeDelta(e, 0.01, key)
        cached = np.array(RM.cached_push_states(Hb, bits[f"a{NL - 1}"], prov).astype(mx.float32))
        fwd = np.array(RM.last_states(b, rows, want, slot, n, edits=[(NL - 1, RM.RidgeDelta(e, 0.01, key))],
                                      fw=fw).astype(mx.float32))
        assert np.allclose(cached, fwd, atol=0.05, rtol=1e-2)
        assert np.mean(cached == fwd) > 0.95                      # bf16 rounding of the f32 push may differ rarely


def test_early_stop_captures_equal_full_run():
    b = tiny(mx.bfloat16)
    rows = rows_for(np.random.default_rng(12))
    want, slot, n = all_pos(rows)
    fw = dict(KW)
    rng = np.random.default_rng(13)
    ed = [(0, RM.RidgeDelta(factors(rng, F, 2), 0.1, "down"))]
    full = RM.capture_bits(b, rows, want, slot, n, h_layers=[1], a_layers=[1], edits=ed, fw=fw)
    early = RM.capture_bits(b, rows, want, slot, n, h_layers=[1], a_layers=[1], edits=ed, stop_at=1, fw=fw)
    assert np.array_equal(full["h1"], early["h1"]) and np.array_equal(full["a1"], early["a1"])
    with pytest.raises(ValueError):
        RM.capture_bits(b, rows, want, slot, n, h_layers=[2], stop_at=1, fw=fw)


def test_capture_bits_fails_loudly_on_unreached_positions():
    b = tiny(mx.bfloat16)
    rows = rows_for(np.random.default_rng(14), n=2)
    want, slot, n = all_pos(rows)
    with pytest.raises(RuntimeError):
        RM.capture_bits(b, rows, want, slot, n + 1, h_layers=[1], fw=dict(KW))


def test_margin_grad_matches_te_mlx_lens_linearisation():
    """ridge_b's target linearisation == think_edit E3's lens_margin_change with J = I (final norm + unembedding)."""
    b = tiny(mx.float32, tied=False)
    rng = np.random.default_rng(15)
    H = rng.normal(size=(6, D)).astype(np.float32) * 3
    a_, b_ = rng.integers(0, V, size=6), rng.integers(0, V, size=6)
    Wd = np.array(M.lens_grad_rows(b.lm, a_, b_))
    g = RG.margin_grad(H, Wd, 1e-6)
    dH = rng.normal(size=(6, D)).astype(np.float32)
    ref = M.lens_margin_change(b.lm, mx.array(np.eye(D, dtype=np.float32)), mx.array(H), mx.array(dH), a_, b_, "Jh")
    assert np.allclose(np.sum(g * dH, axis=1), ref, rtol=1e-4, atol=1e-5)


def test_generated_positions_policy():
    rng = np.random.default_rng(16)
    prov = RM.RidgeDelta(factors(rng, D, 2), 1.0, "resid")
    iv = M.GenEdit(provider=prov, positions="generated")
    h = mx.array(rng.normal(size=(2, 5, D)).astype(np.float32))
    hn = np.array(h)
    assert np.array_equal(np.array(iv.steer_mlx(h, phase="chunk")), hn)
    fin = np.array(iv.steer_mlx(h, phase="final"))
    assert np.array_equal(fin[:, :-1], hn[:, :-1]) and not np.allclose(fin[:, -1], hn[:, -1])
    dec = np.array(iv.steer_mlx(h[:, :1], phase="decode"))
    assert not np.allclose(dec, hn[:, :1])

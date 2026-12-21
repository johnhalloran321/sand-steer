"""CPU tests for scripts/think_edit (no real model: a tiny random-weight mlx_vlm Qwen3 built in-test, ~100 KB; MLX on
its CPU device only)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "scripts", "think_edit"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "think"))

import te_core as K   # noqa: E402

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import te_mlx as M     # noqa: E402

D, NL, F, V = 32, 3, 48, 64


class Tok:
    pad_token_id = 0
    all_special_ids = [60, 61, 62, 63]

    def convert_tokens_to_ids(self, s):
        return {"<think>": 60, "</think>": 61, "<|im_start|>": 62, "<|im_end|>": 63}.get(s, 1)


def tiny(dtype, seed=0, tied=True, d=None, nl=None, v=None):
    from mlx_vlm.models.qwen3.language import LanguageModel
    from mlx_vlm.models.qwen3.config import ModelConfig
    from steering.backends import mlx_backend as MB
    mx.random.seed(seed)
    d, nl, v = d or D, nl or NL, v or V
    lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=d, num_hidden_layers=nl, intermediate_size=F,
                                   num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=v, num_key_value_heads=2,
                                   max_position_embeddings=512, rope_theta=10000.0, head_dim=8,
                                   tie_word_embeddings=tied))
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    b = object.__new__(MB.MLXBackend)
    b.mx, b.lm, b.layers = mx, lm, lm.model.layers
    b.num_layers, b.hidden_size, b._controls, b.segment_log = nl, d, {}, []
    b.tokenizer = Tok()
    return b


def rows_for(rng, n=5, lo=6, hi=20):
    out = []
    for _ in range(n):
        L = int(rng.integers(lo, hi))
        seq = [int(x) for x in rng.integers(1, 59, size=L)]
        st = int(rng.integers(1, L - 3))
        out.append(M.TFRow(seq, st, int(rng.integers(1, L - st - 1))))
    return out


def collect_last(b, rows, edit=None, **kw):
    """-> {(row, j): last-layer state} at every forced position."""
    want = {i: np.arange(r.n) for i, r in enumerate(rows)}
    got = {}

    def ch(idx, s, e, H, A):
        hs = M.chunk_hits(rows, idx, s, e, want)
        if hs:
            X = np.array(M.gather(H[NL - 1], hs).astype(mx.float32))
            for q, (_, i, j, _) in enumerate(hs):
                got[(i, j)] = X[q]

    M.tf_forward(b, rows, ch, edit=edit, make_cache=_cache, **kw)
    return got


def _cache(lm):
    from mlx_vlm.models.cache import make_prompt_cache
    return make_prompt_cache(lm)


def full_last(b, seq, iv_layer=None, iv=None):
    """One no-cache forward of a single sequence -> last-layer output (L, D), optional intervention."""
    from steering.backends import mlx_backend as MB
    st = {}
    b._clear_controls()
    if iv is not None:
        b._control(iv_layer).intervention = iv
    b._control(NL - 1).capture = {"store": st, "idx": NL - 1, "stop": True}
    try:
        b.lm(mx.array([seq]))
    except MB._StopForward:
        pass
    finally:
        b._clear_controls()
    return np.array(st[NL - 1][0].astype(mx.float32))


# ------------------------------------------------------------------------------------------------ te_core
def test_label_masks_disjoint_and_control_excluded():
    tg = np.array([5, 6, 63, 7, 8, 9])
    t1 = np.array([5, 1, 63, 63, 8, 2])
    d, a, ex = K.label_masks(tg, t1, {60, 61, 62, 63})
    assert not (d & a).any() and not (d & ex).any() and not (a & ex).any()
    assert d.tolist() == [False, True, False, False, False, True]
    assert a.tolist() == [True, False, False, False, True, False]
    assert ex.tolist() == [False, False, True, True, False, False]


def test_control_ids_and_sampling():
    from types import SimpleNamespace
    c = K.control_ids(Tok(), SimpleNamespace(open_id=60, end_id=61), [99])
    assert {60, 61, 62, 63, 99} <= c
    rng = np.random.default_rng(0)
    div = np.zeros(100, bool)
    div[::3] = True
    agree = ~div
    agree[50:] = False
    d, a = K.sample_positions(div, agree, rng, 8, 8, 4)
    assert len(d) == 8 and len(a) == 8 and div[d].all() and agree[a].all() and not set(d) & set(a)
    d2, _ = K.sample_positions(div, agree, K.item_rng(0, "x"), 8, 8, 4)
    d3, _ = K.sample_positions(div, agree, K.item_rng(0, "x"), 8, 8, 4)
    assert (d2 == d3).all()


def test_lp_feasible_sparse():
    rng = np.random.default_rng(0)
    Fc = 40
    Ad = rng.normal(size=(60, Fc)) * 0.2
    Aa = rng.normal(size=(80, Fc)) * 0.2
    Ad[:, 3] += 2.0                    # column 3 fires on change tokens only
    Ad[:, 7] += 1.0
    v, info = K.lp_fit(Ad, Aa, 1.0, 0.5, 100.0, prefilter=20, k=4)
    assert v is not None and (np.abs(v) > 0).sum() <= 4
    assert info["stage2"]["div_satisfied"] > 0.9 and info["stage2"]["agree_within"] > 0.9
    assert 3 in info["columns"]
    v0, i0 = K.solve_lp(Ad, Aa, 0.0, 0.5, 10.0)          # delta 0: v = 0 is optimal
    assert np.abs(v0).sum() < 1e-8 and i0["div_satisfied"] == 1.0


def test_select_val_must_beat_base_and_screen_order():
    rows = [dict(name="a", acc=0.70, mean_gen_tokens=300), dict(name="b", acc=0.72, mean_gen_tokens=500)]
    pick, info = K.select_val(rows, 0.69, 300, 1.15)
    assert pick["name"] == "a" and info["within_budget"]           # b over the token budget
    pick, info = K.select_val(rows, 0.70, 300, 1.15)
    assert pick is None and not info["beats_base"]
    pick, info = K.select_val(rows, 0.10, 100, 1.15)                # no finalist within budget -> base (no edit)
    assert pick is None and info["reason"] == "no finalist within the token budget"
    s = K.screen_order([dict(name="x", tf=dict(tf_score=0.1, kl_agree=0.2)),
                        dict(name="y", tf=dict(tf_score=0.1, kl_agree=0.1)), dict(name="z", tf=dict(tf_score=None))])
    assert [r["name"] for r in s] == ["y", "x", "z"]


def test_tf_metrics():
    m = K.tf_metrics(np.array([1, 2, 3, 4]), np.array([1, 0, 3, 0]), np.array([True, True, False, False]),
                     np.array([0, 0, 0.5, 1.5]), np.array([1.0, 2.0, 0, 0]))
    assert m["flip_div"] == 0.5 and m["keep_agree"] == 0.5 and m["kl_agree"] == 1.0 and m["tf_score"] == 0.0


def test_parse_jlens_variants():
    J = {"lens.layers.3.weight": np.eye(4), "lens.layers.0.weight": np.eye(4) * 2}
    out, info = K.parse_jlens(J, 5, 4)
    assert sorted(out) == [0, 3] and info["kind"] == "per_layer"
    out, info = K.parse_jlens({"J": np.zeros((6, 4, 4))}, 5, 4)
    assert info["offset"] == 1 and len(out) == 5
    with pytest.raises(ValueError):
        K.parse_jlens({"a": np.zeros((4, 4)), "b": np.zeros((3, 4, 4))}, 5, 4)
    with pytest.raises(ValueError):
        K.parse_jlens({"a.1.b.2": np.zeros((4, 4))}, 5, 4)
    assert K.jlens_band(28) == list(range(10, 25))


def test_secant_and_ledger(tmp_path):
    c, info = K.secant_update(np.ones(4), np.array([1.0, 2.0, 0.0, 1.0]), np.array([2.0, 2.0, 5.0, 10.0]))
    assert np.allclose(c, [2.0, 1.0, 2.0, 3.0]) and info["n_valid"] == 3
    p = str(tmp_path / "l.jsonl")
    L1 = K.Ledger(p)
    with L1.stage("e1.x", "gpu"):
        pass
    L1.add("e1.y", 3600, "cpu")
    L2 = K.Ledger(p)                                    # a resumed run keeps the earlier rows
    assert len(L2.rows) == 2 and L2.totals()["held_gpu_h"] >= 1.0 and L2.totals()["gpu_h"] < 0.01
    assert K.Ledger(p, tag="other-settings").rows == []        # new settings: no inherited hours


# ------------------------------------------------------------------------------------------------- te_mlx
def test_chunked_cached_forward_equals_full_forward():
    b = tiny(mx.float32)
    rows = rows_for(np.random.default_rng(1))
    got = collect_last(b, rows, tok_budget=48, max_rows=3, chunk_tokens=5, prefill_chunk=4)
    for i, r in enumerate(rows):
        ref = full_last(b, r.seq)
        for j in range(r.n):
            assert np.allclose(got[(i, j)], ref[r.start + j], atol=1e-4)


def test_zero_edit_is_bit_exact_unsteered():
    b = tiny(mx.bfloat16)
    rows = rows_for(np.random.default_rng(2))
    kw = dict(tok_budget=64, max_rows=4, chunk_tokens=8)
    base = collect_last(b, rows, **kw)
    z1 = collect_last(b, rows, edit=(1, M.ConstDelta(np.zeros(D), 1.0)), **kw)
    z2 = collect_last(b, rows, edit=(1, M.LPDelta(np.ones(D), np.zeros(F), 3.0)), **kw)
    z3 = collect_last(b, rows, edit=(NL - 1, M.ConstDelta(np.ones(D), 0.0)), **kw)
    for k in base:
        assert np.array_equal(base[k], z1[k]) and np.array_equal(base[k], z2[k]) and np.array_equal(base[k], z3[k])
    ne = collect_last(b, rows, edit=(1, M.ConstDelta(np.ones(D), 0.5)), **kw)
    assert any(not np.array_equal(base[k], ne[k]) for k in base)


def test_masked_edit_matches_positions_ge_start():
    """An edit at a mid layer in teacher forcing == a full forward whose intervention edits positions >= start."""
    from steering.interventions import Intervention
    b = tiny(mx.float32)
    rows = rows_for(np.random.default_rng(3), n=3)
    vec = np.random.default_rng(4).normal(size=D).astype(np.float32)
    got = collect_last(b, rows, edit=(1, M.ConstDelta(vec, 0.7)), tok_budget=64, max_rows=3, chunk_tokens=4)
    for i, r in enumerate(rows):
        class Iv(Intervention):
            def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
                m = mx.array((np.arange(h.shape[1]) >= r.start)[None, :, None])
                return mx.where(m, h + mx.array(vec * 0.7), h)
        ref = full_last(b, r.seq, 1, Iv())
        for j in range(r.n):
            assert np.allclose(got[(i, j)], ref[r.start + j], atol=1e-4)


def test_lp_tap_push_equals_rank1_weight_edit():
    """LPDelta at layer l == W_down += scale * u v^T at that layer (the weight-space reading of the LP edit)."""
    b = tiny(mx.float32)
    rows = rows_for(np.random.default_rng(5), n=2)
    rng = np.random.default_rng(6)
    u, v = rng.normal(size=D).astype(np.float32), rng.normal(size=F).astype(np.float32)
    # exact single-position check at the LAST layer (no downstream mixing): tap push == weight edit
    seq = rows[0].seq
    base = full_last(b, seq)
    taps = {}
    M.add_tap(b, NL - 1, lambda x: taps.__setitem__("x", x))
    full_last(b, seq)
    M.clear_taps(b)
    x = np.array(taps["x"][0].astype(mx.float32))
    pred = base + 0.3 * (x @ v)[:, None] * u[None]
    W = b.layers[NL - 1].mlp.down_proj.weight
    b.layers[NL - 1].mlp.down_proj.weight = W + mx.array(0.3 * np.outer(u, v))
    try:
        assert np.allclose(full_last(b, seq), pred, atol=1e-3)
    finally:
        b.layers[NL - 1].mlp.down_proj.weight = W


def test_rdo_cached_path_equals_full_forward_addvector():
    from steering.interventions import AddVector
    b = tiny(mx.float32, tied=False)
    seq = [int(x) for x in np.random.default_rng(7).integers(1, 59, size=12)]
    r = np.random.default_rng(8).normal(size=D).astype(np.float32)
    alpha = 1.7
    rh = r / np.linalg.norm(r)
    from steering.backends import mlx_backend as MB
    b._control(NL - 1).intervention = AddVector(rh, alpha, "all")
    full = np.array(b.lm(mx.array([seq])).logits[0].astype(mx.float32))
    b._clear_controls()
    h = mx.array(full_last(b, seq))
    W, g, eps = M.head_f32(b.lm)
    cached = np.array(M.rmsnorm32(mx, h + alpha * mx.array(rh), g, eps) @ W.T)
    assert np.allclose(full, cached, atol=1e-4)
    assert isinstance(MB._StopForward(), Exception)


def _fd_check(f, r, dirs, h=1e-3, rtol=1e-2, atol=1e-4, min_abs=1e-2):
    """Central differences along unit directions vs the autodiff directional derivative; every tested derivative must
    be large enough (>= min_abs) for the relative tolerance to mean something."""
    g = np.array(mx.grad(f)(r))
    n = 0
    for e in dirs:
        e = (e / np.linalg.norm(e)).astype(np.float32)
        ad = float(g @ e)
        fd = (f(r + h * mx.array(e)).item() - f(r - h * mx.array(e)).item()) / (2 * h)
        assert abs(ad) >= min_abs, f"derivative {ad} too small to test"
        assert abs(fd - ad) <= atol + rtol * abs(ad), (fd, ad)
        n += 1
    return g, n


def _rdo_setup(seed):
    b = tiny(mx.float32)
    W, g, eps = M.head_f32(b.lm)
    W = W * 30.0                     # tiny random heads give near-flat logits: scale so derivatives are O(0.1-1)
    rng = np.random.default_rng(seed)
    hd = mx.array(rng.normal(size=(6, D)).astype(np.float32))
    ha = mx.array(rng.normal(size=(5, D)).astype(np.float32))
    td = mx.array(rng.integers(0, V, size=6).astype(np.int32))
    r = mx.array(rng.normal(size=D).astype(np.float32))
    return W, g, eps, hd, ha, td, r, rng


def test_rdo_gradient_finite_difference():
    W, g, eps, hd, ha, td, r, rng = _rdo_setup(9)
    f = lambda rr: M.rdo_loss(mx, rr, 2.0, hd, td, ha, W, g, eps, 3.0)[0]       # noqa: E731
    gr = np.array(mx.grad(f)(r))
    rn = np.array(r) / np.linalg.norm(np.array(r))
    gt = gr - (gr @ rn) * rn                          # tangent part: the directions the loss responds to
    dirs = [gt] + [gt + 0.5 * np.linalg.norm(gt) * (q - (q @ rn) * rn) / np.linalg.norm(q)
                   for q in rng.normal(size=(3, D))]
    _, n = _fd_check(f, r, dirs)
    assert n == 4
    # the loss sees r / ||r||: its gradient is tangent to the sphere
    assert abs(float(gr @ rn)) / np.linalg.norm(gr) < 1e-3


def test_rdo_kl_only_gradient_finite_difference():
    W, g, eps, hd, ha, td, r, rng = _rdo_setup(19)
    f = lambda rr: M.rdo_loss(mx, rr, 2.0, hd, td, ha, W, g, eps, 1.0)[2]       # the KL(steered || base) term alone
    gr = np.array(mx.grad(f)(r))
    rn = np.array(r) / np.linalg.norm(np.array(r))
    gt = gr - (gr @ rn) * rn
    _fd_check(f, r, [gt, gt + 0.5 * np.linalg.norm(gt) * rng.normal(size=D) / np.sqrt(D)])


def test_lens_linearisation_with_radial_term_matches_finite_differences():
    b = tiny(mx.float32, tied=False)
    rng = np.random.default_rng(21)
    J = (np.eye(D) + 0.3 * rng.normal(size=(D, D)) / np.sqrt(D)).astype(np.float32)
    H = rng.normal(size=(6, D)).astype(np.float32)
    a_, b_ = rng.integers(0, V, size=6), rng.integers(0, V, size=6)
    W = np.array(b.lm.lm_head.weight).astype(np.float64)
    gm = np.array(b.lm.model.norm.weight).astype(np.float64)

    def margin(Hx):
        x = Hx.astype(np.float64) @ J.T.astype(np.float64)
        z = (x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * gm) @ W.T
        return z[np.arange(6), a_] - z[np.arange(6), b_]
    dH = (H * 0.7 + rng.normal(size=H.shape)).astype(np.float32)     # partly radial: the dropped term matters
    h = 1e-3
    fd = (margin(H + h * dH) - margin(H - h * dH)) / (2 * h)
    full = M.lens_margin_change(b.lm, mx.array(J), mx.array(H), mx.array(dH), a_, b_, "Jh")
    nora = M.lens_margin_change(b.lm, mx.array(J), mx.array(H), mx.array(dH), a_, b_, "Jh", radial=False)
    assert np.allclose(full, fd, rtol=1e-2, atol=1e-4)
    assert not np.allclose(nora, fd, rtol=1e-2, atol=1e-4)


def test_jlens_offset_check_majority(tmp_path):
    """Correct indexing passes; a lens whose matrices sit one index too high fails loudly."""
    import types
    import think_edit as TE
    b = tiny(mx.float32, nl=8)
    rng = np.random.default_rng(23)
    P_ = 200
    Xs = rng.normal(size=(P_, 8, D)).astype(np.float32)
    E2off = np.stack([TE.to_bits(mx.array(Xs[:, l])) for l in range(8)], axis=1)
    a = types.SimpleNamespace(jlens_min_agree=0.0, jlens_offset_margin=0.02)
    def tg_for(l):                   # J = I reads "the model's" top-1 exactly
        return M.lens_top1(b.lm, mx.eye(D), mx.array(Xs[:, l]), "Jh")
    good = {l: np.eye(D, dtype=np.float32) if l in (3, 4, 5) else rng.normal(size=(D, D)).astype(np.float32)
            for l in range(8)}
    good.update({l: rng.normal(size=(D, D)).astype(np.float32) for l in (2, 6)})
    o, info = TE.jlens_orientation(b, good, E2off, tg_for(5), [5], a)
    assert info["offset_check"]["wins"][0] == 1
    shifted = {l: rng.normal(size=(D, D)).astype(np.float32) for l in range(8)}
    shifted[6] = np.eye(D, dtype=np.float32)                        # layer 5's lens stored at index 6
    with pytest.raises(SystemExit, match="layer offset"):
        TE.jlens_orientation(b, shifted, E2off, tg_for(5), [5], types.SimpleNamespace(jlens_min_agree=0.0,
                                                                                      jlens_offset_margin=0.02))


def test_ro_store_never_rewrites_torn_file(tmp_path):
    import think_edit as TE
    p = tmp_path / "val_x.jsonl"
    txt = '{"header": {"arm": "x"}}\n{"id": "a", "sample": 0, "correct": true}\n{"id": "b", "sampl'
    p.write_text(txt)
    m0 = os.stat(p).st_mtime_ns
    st = TE.ROStore(str(p))
    assert list(st.records) == [("a", 0)] and st.spec == {"arm": "x"} and st.missing([("b", 0)]) == [("b", 0)]
    assert p.read_text() == txt and os.stat(p).st_mtime_ns == m0


def test_rdo_zero_alpha_is_unmodified_and_kl_direction():
    b = tiny(mx.float32)
    W, g, eps = M.head_f32(b.lm)
    rng = np.random.default_rng(10)
    ha = mx.array(rng.normal(size=(4, D)).astype(np.float32))
    hd = mx.array(rng.normal(size=(3, D)).astype(np.float32))
    td = mx.array(np.array([1, 2, 3], np.int32))
    r = mx.array(rng.normal(size=D).astype(np.float32))
    tot, ce, kl = M.rdo_loss(mx, r, 0.0, hd, td, ha, W, g, eps, 1.0)
    assert abs(kl.item()) < 1e-6
    tot, ce, kl = M.rdo_loss(mx, r, 3.0, hd, td, ha, W, g, eps, 1.0)
    zs = np.array(M.rmsnorm32(mx, ha + 3.0 * r / mx.sqrt(mx.sum(r * r)), g, eps) @ W.T)
    zb = np.array(M.rmsnorm32(mx, ha, g, eps) @ W.T)
    ls = zs - np.log(np.exp(zs).sum(-1, keepdims=True))
    lb = zb - np.log(np.exp(zb).sum(-1, keepdims=True))
    assert np.isclose(kl.item(), np.mean((np.exp(ls) * (ls - lb)).sum(-1)), atol=1e-5)   # KL(steered || base)


def test_train_rdo_improves_and_selects_by_eval():
    b = tiny(mx.float32)
    rng = np.random.default_rng(11)
    Hd = rng.normal(size=(40, D)).astype(np.float32)
    Td = np.full(40, 5)
    Ha = rng.normal(size=(40, D)).astype(np.float32)
    calls = []

    def ev(ru):
        calls.append(ru)
        return dict(tf_score=float(-len(calls)))         # earliest checkpoint is best on "val"
    out = M.train_rdo(b.lm, Hd, Td, Ha, 3.0, 1.0, 20, 5e-2, 16, 0, ev, 5, log=lambda *_: None)
    assert out["best"]["step"] == 5 and len(out["history"]) == 4
    assert abs(np.linalg.norm(out["final"]) - 1) < 1e-5
    assert out["history"][-1]["train_loss"] < out["history"][0]["train_loss"] + 1.0


def test_eval_cached_last_layer_equals_forward_edit():
    """E1's cached path (head(h + delta)) == a teacher-forced forward with the edit at the last layer."""
    import think_edit as TE
    b = tiny(mx.bfloat16)
    rows = rows_for(np.random.default_rng(12), n=4)
    kw = dict(tok_budget=64, max_rows=4, chunk_tokens=64)
    base = collect_last(b, rows, **kw)
    vec = np.random.default_rng(13).normal(size=D).astype(np.float32)
    ed = collect_last(b, rows, edit=(NL - 1, M.ConstDelta(vec, 0.4)), **kw)
    keys = sorted(base)
    Hb = mx.array(np.stack([base[k] for k in keys])).astype(mx.bfloat16)
    He = Hb + M.ConstDelta(vec, 0.4).delta(Hb)
    assert np.allclose(np.array(He.astype(mx.float32)), np.stack([ed[k] for k in keys]), atol=0)
    sel = dict(target=np.array([rows[i].seq[rows[i].start + j + 1] for i, j in keys]),
               div=np.array([k % 2 == 0 for k in range(len(keys))]))
    m = TE.eval_cached(b, Hb, None, sel, np.arange(len(keys)), dict(kind="const", vec=vec, alpha=0.0))
    assert m["kl_agree"] == 0.0 and m["keep_agree"] is not None


def test_jlens_readout_matches_manual():
    b = tiny(mx.float32, tied=False)
    rng = np.random.default_rng(14)
    J = rng.normal(size=(D, D)).astype(np.float32) / np.sqrt(D)
    H = rng.normal(size=(7, D)).astype(np.float32)
    W = np.array(b.lm.lm_head.weight)
    g = np.array(b.lm.model.norm.weight)
    eps = 1e-6
    for orient, JH in (("Jh", H @ J.T), ("hJ", H @ J)):
        z = (JH / np.sqrt((JH ** 2).mean(-1, keepdims=True) + eps) * g) @ W.T
        assert (M.lens_top1(b.lm, mx.array(J), mx.array(H), orient) == z.argmax(-1)).all()
    a_, b_ = rng.integers(0, V, size=7), rng.integers(0, V, size=7)
    dH = rng.normal(size=(7, D)).astype(np.float32) * 1e-3
    got = M.lens_margin_change(b.lm, mx.array(J), mx.array(H), mx.array(dH), a_, b_, "Jh", radial=False)
    JH = H @ J.T
    rms = np.sqrt((JH ** 2).mean(-1) + eps)
    man = (((W[a_] - W[b_]) * g) * (dH @ J.T)).sum(-1) / rms
    assert np.allclose(got, man, atol=1e-5)


def test_entropy_gate_zero_and_full():
    b = tiny(mx.float32)
    H = mx.array(np.random.default_rng(15).normal(size=(5, D)).astype(np.float32))
    vec = np.ones(D, np.float32)
    assert np.allclose(np.array(M.EntropyGated(M.ConstDelta(vec, 1.0), b.lm, 1e9).delta(H)), 0)
    assert np.allclose(np.array(M.EntropyGated(M.ConstDelta(vec, 1.0), b.lm, -1.0).delta(H)), 1.0)
    assert M.entropy_of(b.lm, H).shape == (5,)


# ------------------------------------------------------------------------------------- pipeline (fake pair + tiny)
def test_pipeline_cache_e1_e4_e2_e3_report(tmp_path, monkeypatch):
    """End to end on CPU: a think_steer pair made by think_steer itself with the FAKE backend (stages 0-1), then every
    think_edit step on a hybrid backend (the fake's tokenizer / templates / generation + a tiny random Qwen3 for the
    teacher-forced forwards). LP / gated edits are generated unsteered by the fake (it only knows AddVector)."""
    import types
    sys.path.insert(0, os.path.join(ROOT, "tests", "think"))
    from fake_think_backend import FakeBackend, args_for, write_gsm8k
    import think_steer as TS
    import think_edit as TE
    from steering.backends import mlx_backend as MB
    from steering.interventions import AddVector
    tmp = str(tmp_path)
    write_gsm8k(os.path.join(tmp, "train.jsonl"), 40, offset=0)
    write_gsm8k(os.path.join(tmp, "test.jsonl"), 20, offset=1000)
    base = args_for(tmp)
    fb = FakeBackend()
    assert TS.main(base + ["--stages", "0,1", "--ignore-gate"], backend=fb) == 0
    t = tiny(mx.bfloat16, d=64, nl=8, v=256)
    fb.lm, fb.layers, fb.mx, fb._controls = t.lm, t.layers, mx, {}
    fb._control = types.MethodType(MB.MLXBackend._control, fb)
    fb._clear_controls = types.MethodType(MB.MLXBackend._clear_controls, fb)
    orig = TS.run_arm

    def run_arm(ctx, arm, split, ids, on, spec, steering=None, *a, **k):
        if steering is not None:
            st = steering(None)
            if not isinstance(st.intervention, AddVector):
                steering = None
        return orig(ctx, arm, split, ids, on, spec, steering, *a, **k)
    monkeypatch.setattr(TS, "run_arm", run_arm)
    rng = np.random.default_rng(0)
    jl = os.path.join(tmp, "jl.npz")
    np.savez(jl, meta=np.array("{}"), **{f"L{l}": (np.eye(64) + 0.01 * rng.normal(size=(64, 64))).astype(np.float32)
                                          for l in range(8)})
    te = base + ["--te-out-root", os.path.join(tmp, "te"), "--max-answer", "16", "--rdo-steps", "4",
                 "--rdo-eval-every", "2", "--rdo-batch", "8", "--lp-ks", "4", "--lp-eps-fracs", "0.3,1.0",
                 "--lp-prefilter", "16", "--lp-strengths", "0.05", "--e1-strengths", "raw,0.1", "--rdo-lams", "1",
                 "--rdo-scales", "1", "--screen-items", "4", "--test-tf-items", "4", "--finalists", "1",
                 "--e4-finalists", "1", "--jlens", jl, "--jlens-min-agree", "0", "--e3-layers", "1",
                 "--e3-deltas", "1", "--e3-scales", "1", "--e3-resolve", "1", "--e3-verify-items", "4",
                 "--e3-k", "4", "--e1-entropy-arm", "--chunk-tokens", "16", "--tok-budget", "256",
                 "--ignore-gate", "--jlens-offset-margin", "1.0"]
    for step in ("cache", "e1", "e4", "e2", "e3", "report"):
        assert TE.main(te + ["--step", step], backend=fb) == 0, step
    d = os.path.join(tmp, "te", "qwen3.5-2b", "gsm8k")
    c = json.load(open(os.path.join(d, "cache.json")))
    assert c["splits"]["fit"]["n_items"] > 0 and c["compute"]["totals"]["gpu_h"] >= 0
    e1 = json.load(open(os.path.join(d, "e1.json")))
    assert set(e1["test"]) == {"dim", "lp", "rdo", "dim_entropy", "lp_barry"}
    assert all("tf" in r for r in e1["screen"])
    # rev 4: eps = 1.0 x delta is a grid point; finalists stay per arm (not per eps); E3 solves both eps fracs
    lp = [r for r in e1["screen"] if r.get("arm") == "lp"]
    assert {r["eps_frac"] for r in lp} == {0.3, 1.0} and len({r["name"] for r in lp}) == len(lp)
    assert len([f for f in e1["finalists"] if f.startswith("lp_")]) <= 1
    e4j = json.load(open(os.path.join(d, "e4.json")))
    assert {r["eps_frac"] for r in e4j["screen"] if r.get("kind") == "lp"} == {0.3, 1.0} and len(e4j["finalists"]) <= 1
    e3j = json.load(open(os.path.join(d, "e3.json")))
    assert sorted((s["variant"], s["eps_frac"]) for ss in e3j["solves"].values() for s in ss) == \
        [("barry", 0.25), ("barry", 1.0), ("ours", 0.25), ("ours", 1.0)]
    assert len(e3j["finalists"]) <= 1
    # rev 5: LP column-selection ablation, own finalists / pick / test per variant, Barry rows with k = barry_k
    lpb = [r for r in e1["screen"] if r.get("arm") == "lp_barry"]
    assert lpb and all(r["k"] == 8 and r["lp_nnz"] <= 8 and r["name"].startswith("lpb_") for r in lpb)
    assert set(e1["lp_solve_s"]) == {"ours", "barry"}
    assert len([f for f in e1["finalists"] if f.startswith("lpb_")]) <= 1
    for j in (e4j, e3j):
        assert set(j["variants"]) == {"ours", "barry"} and j["pick"] == j["variants"]["ours"]["pick"]
        for var, vr in j["variants"].items():
            assert len(vr["finalists"]) <= 1 and vr["lp_solve_s"] >= 0 and "test" in vr
            assert all(("lpb_" in f or "jlpb_" in f) == (var == "barry") for f in vr["finalists"])
    md = open(os.path.join(d, "summary.md")).read()
    assert "E4 [barry]" in md and "E3 [ours]" in md and "LP solve time" in md
    for e in ("e4", "e2", "e3"):
        j = json.load(open(os.path.join(d, f"{e}.json")))
        assert j["complete"] and "compute" in j
    assert os.path.exists(os.path.join(d, "summary.md"))
    # resume: a finished step loads no model
    assert TE.main(te + ["--step", "e1"], backend=None) == 0
    # the pair dir is read only: nothing new written there by think_edit
    pair = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    assert not any("think_edit" in f or f.startswith("e1") for f in os.listdir(pair))

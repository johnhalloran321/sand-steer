"""CPU tests of scripts/qk_backprop/qk_mlx.py (follow-ups item 5b): zero deltas == nosteer bit-exact, item 5's code
paths unchanged (bit-identical, also after install / uninstall), the h_{L0-1} forward, gradients vs finite
differences, K/V-cache consistency of generation with teacher forcing, the generation phase semantics, training.
No real model: a tiny random-weight mlx_vlm Qwen3 is built in-test; MLX runs on its CPU device only."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for _p in ("qk_backprop", "think_followups", "think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", _p))

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import fu_core as F    # noqa: E402
import fu_mlx as FM    # noqa: E402
import qk_mlx as QM    # noqa: E402

D, NL, FF, V = 32, 4, 48, 64


class Tok:
    pad_token_id = 0


def tiny(dtype=mx.float32, seed=0):
    from mlx_vlm.models.qwen3.language import LanguageModel
    from mlx_vlm.models.qwen3.config import ModelConfig
    from steering.backends import mlx_backend as MB
    mx.random.seed(seed)
    lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=D, num_hidden_layers=NL, intermediate_size=FF,
                                   num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=V, num_key_value_heads=2,
                                   max_position_embeddings=512, rope_theta=10000.0, head_dim=8,
                                   tie_word_embeddings=True))
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    b = object.__new__(MB.MLXBackend)
    b.mx, b.lm, b.layers = mx, lm, lm.model.layers
    b.num_layers, b.hidden_size, b._controls, b.segment_log = NL, D, {}, []
    b.tokenizer = Tok()
    return b


def rows_for(rng, n=4, lo=8, hi=18):
    out = []
    for _ in range(n):
        L = int(rng.integers(lo, hi))
        seq = [int(x) for x in rng.integers(1, V, size=L)]
        st = int(rng.integers(2, L - 3))
        out.append(FM.TFRow(seq, st, int(rng.integers(1, L - st - 1))))
    return out


def same(a, b):
    return bool(np.array_equal(np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))))


def rand_state(b, layers, projs, rank=3, seed=0, scale=0.3):
    st = QM.init_factors(b, layers, projs, rank, seed)
    rng = np.random.default_rng(seed + 100)
    for lk in st["B"]:
        for p in st["B"][lk]:
            st["B"][lk][p] = (rng.standard_normal(st["B"][lk][p].shape) * scale).astype(np.float32)
    return st


def batch(rows, sched):
    L = max(len(r.seq) for r in rows)
    toks = np.zeros((len(rows), L), np.int32)
    for k, r in enumerate(rows):
        toks[k, :len(r.seq)] = r.seq
    return toks, mx.array(FM.weight_matrix(rows, list(range(len(rows))), L, sched))


def logits(o):
    return o.logits if hasattr(o, "logits") else o


# ------------------------------------------------------------------------------------- zero deltas / item 5 unchanged
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_zero_deltas_are_nosteer_bit_exact_teacher_forced(dtype):
    b = tiny(getattr(mx, dtype))
    rng = np.random.default_rng(1)
    rows = rows_for(rng)
    v = rng.normal(size=D).astype(np.float32)
    st0 = QM.init_factors(b, [1, 2], QM.PROJS, 4, seed=3)            # B = 0
    for sched in (F.schedule("answer_start"), F.schedule("fading", 3)):
        for ent in ([], [(2, v, 0.7)]):
            ref = FM.tf_scores(b, rows, ent, sched, tok_budget=4096, max_rows=8)
            got = QM.tf_scores_attn(b, rows, ent, QM.sites_from_state(st0), sched, tok_budget=4096, max_rows=8)
            assert np.array_equal(ref, got)
    # full forward with zero sites == unedited, every layer's output
    toks, W = batch(rows, F.schedule("fading", 3))
    sites = QM.sites_from_state(st0)
    with QM.installed(b, sites):
        QM.set_tf(sites, W)
        h1 = FM.forward_capture(b, toks, {}, [NL - 1])[NL - 1]
    h0 = FM.forward_capture(b, toks, {}, [NL - 1])[NL - 1]
    assert same(h0, h1)


def _item5_outputs(b, rows, seed=5):
    rng = np.random.default_rng(seed)
    sched = F.schedule("fading", 3)
    toks, W = batch(rows, sched)
    layers = [1, 3]
    U = mx.array(rng.normal(size=(2, D)).astype(np.float32))
    r = mx.array(np.array([0.3, 0.5], np.float32))
    P = FM.pushes_of(mx, U, r, layers, [2.0, 3.0])
    h0 = FM.forward_capture(b, toks, {}, [1])[1]
    ff = FM.forward_from(b, h0, 1, P, W)
    sc = FM.tf_scores(b, rows, [(1, rng.normal(size=D).astype(np.float32), 0.5)], sched)
    top1, _ = FM.base_labels(b, rows)
    data = []
    for i, rw in enumerate(rows):
        tg = np.asarray(rw.seq[rw.start + 1:rw.start + 1 + rw.n])
        dv, ag = np.flatnonzero(top1[i] != tg), np.flatnonzero(top1[i] == tg)
        if len(ag) == 0:
            ag, dv = np.array([0]), dv[dv != 0]
        data.append(FM.TrainRow(rw, dv, ag))
    tr = FM.train_pushes(b, data, layers, [2.0, 3.0], rng.normal(size=(2, D)), np.array([0.2, 0.1]), sched, 1.0, 6,
                         5e-2, 4096, 4, 0, lambda U_, r_: dict(tf_score=float(r_.sum())), 3, mem_limit_gb=0.0,
                         log=lambda *x: None)
    return np.array(ff.astype(mx.float32)), sc, tr["final"]["U"], tr["final"]["r"]


def test_item5_paths_bit_identical_after_install_and_uninstall():
    """item 5 (fu_mlx.forward_from / tf_scores / train_pushes) on a model whose attention classes were swapped,
    used with nonzero deltas and uninstalled == the same on a never-touched model, bit for bit."""
    rows = rows_for(np.random.default_rng(2))
    ref = _item5_outputs(tiny(mx.float32, 7), rows)
    b = tiny(mx.float32, 7)
    st = rand_state(b, [1, 3], QM.PROJS)
    QM.tf_scores_attn(b, rows, [], QM.sites_from_state(st), F.schedule("answer_start"))
    QM.install(b, QM.sites_from_state(st))
    QM.uninstall(b)
    assert type(b.layers[1].self_attn).__name__.startswith("QKSite")      # still swapped, no state
    got = _item5_outputs(b, rows)
    for x, y in zip(ref, got):
        assert np.array_equal(x, y)


def test_patch_touches_no_existing_file():
    """item 5 stays bit-identical by construction: the patch only ADDS files (scripts/qk_backprop, tests/qk_backprop,
    logs/queue_qk_backprop.sh); fu_mlx.py / think_followups.py are untouched."""
    pp = os.environ.get("QK_PATCH", "") or os.path.join(ROOT, "..", "qk_backprop.patch")
    if not os.path.exists(pp):
        pp = os.path.join(os.environ["SAND_TEST_ROOT"], "patches", "qk_backprop", "qk_backprop.patch")
    if not pp or not os.path.exists(pp):
        pytest.skip("patch file not next to the tree")
    txt = open(pp).read().splitlines()
    heads = [l for l in txt if l.startswith("diff --git")]
    assert heads and all(l.split()[2][2:].startswith(("scripts/qk_backprop/", "tests/qk_backprop/",
                                                      "logs/queue_qk_backprop.sh")) for l in heads)
    olds = [l for l in txt if l.startswith("--- ")]
    assert all(l == "--- /dev/null" for l in olds)


# ------------------------------------------------------------------------------------------------ forward from h_{L0-1}
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("L0", [0, 1, 2])
def test_forward_from_attn_zero_deltas_equals_item5_forward_from(dtype, L0):
    b = tiny(getattr(mx, dtype))
    rng = np.random.default_rng(3)
    rows = rows_for(rng)
    toks, W = batch(rows, F.schedule("fading", 4))
    layers = sorted({L0, 3})
    U = mx.array(rng.normal(size=(len(layers), D)).astype(np.float32))
    r = mx.array(np.linspace(0.2, 0.6, len(layers)).astype(np.float32))
    P = FM.pushes_of(mx, U, r, layers, [2.0] * len(layers))
    ref = FM.forward_from(b, FM.forward_capture(b, toks, {}, [L0])[L0], L0, P, W)
    sites = QM.sites_from_state(QM.init_factors(b, layers, QM.PROJS, 4, 0))
    with QM.installed(b, sites):
        got = QM.forward_from_attn(b, QM.capture_input(b, toks, L0), L0, P, W, sites)
    assert same(ref, got)


def test_forward_from_attn_with_deltas_equals_full_forward():
    b = tiny(mx.float32)
    rng = np.random.default_rng(4)
    rows = rows_for(rng)
    toks, W = batch(rows, F.schedule("fading", 3))
    layers = [1, 2]
    st = rand_state(b, layers, QM.PROJS)
    U = mx.array(rng.normal(size=(2, D)).astype(np.float32))
    P = FM.pushes_of(mx, U, mx.array(np.array([0.3, 0.4], np.float32)), layers, [2.0, 2.0])
    sites = QM.sites_from_state(st)
    with QM.installed(b, sites):
        got = QM.forward_from_attn(b, QM.capture_input(b, toks, 1), 1, P, W, sites)
        QM.set_tf(sites, W)
        ref = FM.forward_capture(b, toks, {l: FM.PosAdd(np.array(P[l]), 1.0, W) for l in layers}, [NL - 1])[NL - 1]
    base = FM.forward_capture(b, toks, {l: FM.PosAdd(np.array(P[l]), 1.0, W) for l in layers}, [NL - 1])[NL - 1]
    assert np.allclose(np.array(got), np.array(ref), atol=1e-5)
    assert not np.allclose(np.array(got), np.array(base), atol=1e-3)         # the deltas do something
    # prompt positions before the earliest answer start are untouched by deltas and pushes (causal)
    s0 = min(r.start for r in rows)
    assert np.allclose(np.array(got[:, :s0]), np.array(base[:, :s0]), atol=1e-6)


# --------------------------------------------------------------------------------------------------------- gradients
def _loss_setup(seed, push=True, projs=QM.PROJS, layers=(1, 3)):
    b = tiny(mx.float32, seed)
    rng = np.random.default_rng(seed)
    rows = rows_for(rng, n=3, lo=10, hi=15)
    sched = F.schedule("fading", 4)
    toks, W = batch(rows, sched)
    L0 = min(layers)
    h_in = QM.capture_input(b, toks, L0)
    dk, dt, dg, ak, at = [], [], [], [], []
    for k, r in enumerate(rows):
        for j in range(r.n):
            (dk if j % 2 == 0 else ak).append(k)
            (dt if j % 2 == 0 else at).append(r.start + j)
            if j % 2 == 0:
                dg.append(r.seq[r.start + j + 1])
    dkt = (mx.array(np.array(dk, np.int32)), mx.array(np.array(dt, np.int32)))
    akt = (mx.array(np.array(ak, np.int32)), mx.array(np.array(at, np.int32)))
    Hb = FM.forward_from(b, FM.forward_capture(b, toks, {}, [L0])[L0], L0, {}, W)
    zb = FM.head_logits(b.lm, Hb[akt[0], akt[1]]).astype(mx.float32) if ak else None
    lb = None if zb is None else zb - mx.logsumexp(zb, axis=-1, keepdims=True)
    st = rand_state(b, list(layers), projs, rank=3, seed=seed, scale=0.2)
    params = {"A": {lk: {p: mx.array(x) for p, x in d.items()} for lk, d in st["A"].items()},
              "B": {lk: {p: mx.array(x) for p, x in d.items()} for lk, d in st["B"].items()}}
    if push:
        params["U"] = mx.array(rng.normal(size=(len(layers), D)).astype(np.float32))
        params["r"] = mx.array(np.array([0.3, 0.2], np.float32)[:len(layers)])
    sites = {l: QM.AttnSite(l, projs=projs) for l in layers}
    return b, params, sites, L0, list(layers), h_in, W, dkt, mx.array(np.array(dg, np.int32)), akt, lb


def test_qk_loss_gradient_matches_finite_differences():
    b, params, sites, L0, layers, h_in, W, dkt, dtg, akt, lb = _loss_setup(11)
    hn = [2.0, 3.0]

    def f(p):
        with QM.installed(b, sites):
            return QM.qk_loss(mx, b, p, sites, L0, layers, hn, h_in, W, dkt, dtg, akt, lb, 2.0)[0]

    g = mx.grad(f)(params)
    from mlx.utils import tree_flatten, tree_unflatten
    flat = tree_flatten(params)
    gflat = dict(tree_flatten(g))
    rng = np.random.default_rng(0)
    eps = 1e-3
    checked = nonzero = 0
    for k, v in flat:
        d = rng.normal(size=v.shape).astype(np.float32)
        plus = tree_unflatten([(kk, vv + eps * mx.array(d) if kk == k else vv) for kk, vv in flat])
        minus = tree_unflatten([(kk, vv - eps * mx.array(d) if kk == k else vv) for kk, vv in flat])
        fd = (f(plus).item() - f(minus).item()) / (2 * eps)
        an = float(mx.sum(gflat[k] * mx.array(d)).item())
        assert np.isclose(fd, an, rtol=3e-2, atol=2e-4), (k, fd, an)
        checked += 1
        nonzero += abs(an) > 1e-3
    assert checked == 2 * 2 * 4 + 2                   # A and B of 4 projections at 2 layers, U, r
    assert nonzero == checked                         # no vacuous pass: every parameter moves the loss


def test_gradient_reaches_the_lowest_layers_attention():
    """The graph starts at h_{L0-1}: the delta factors of layer L0 itself get a nonzero gradient (B = 0 init:
    d/dB != 0), which a forward from h_L0 (item 5's start) could never give."""
    b, params, sites, L0, layers, h_in, W, dkt, dtg, akt, lb = _loss_setup(12, push=False, projs=("q", "k"))
    for lk in params["B"]:
        for p in params["B"][lk]:
            params["B"][lk][p] = mx.zeros_like(params["B"][lk][p])

    def f(p):
        with QM.installed(b, sites):
            return QM.qk_loss(mx, b, p, sites, L0, layers, [], h_in, W, dkt, dtg, akt, lb, 1.0)[0]

    g = mx.grad(f)(params)
    for p in ("q", "k"):
        assert float(mx.max(mx.abs(g["B"][f"L{L0}"][p])).item()) > 0, p
        assert float(mx.max(mx.abs(g["A"][f"L{L0}"][p])).item()) == 0.0, p      # B = 0 -> no signal to A yet


# ------------------------------------------------------------------------------------------- generation / KV cache
def _gen_forward(b, toks, phase, rows, cache):
    from steering.backends import mlx_backend as MB
    prev = MB._CURRENT_PHASE, MB._CURRENT_ROWS
    MB._CURRENT_PHASE, MB._CURRENT_ROWS = phase, rows
    try:
        return logits(b.lm(mx.array(toks), cache=cache))
    finally:
        MB._CURRENT_PHASE, MB._CURRENT_ROWS = prev


def _cached_run(b, seq, P, n, sites):
    """mlx_vlm's generation pattern on equal-length rows: prefill chunk (prompt[:P-3], phase "chunk"), the remaining
    3 prompt columns (phase "final"), then one decode forward per forced token (phase "decode"); KV cache throughout.
    Returns logits at positions P-1 .. P-1+n-1 (the answer start and the decode positions)."""
    from mlx_vlm.models.cache import KVCache
    cache = [KVCache() for _ in range(NL)]
    rows = list(range(seq.shape[0]))
    with QM.installed(b, sites):
        _gen_forward(b, seq[:, :P - 3], "chunk", rows, cache)
        out = [_gen_forward(b, seq[:, P - 3:P], "final", rows, cache)[:, -1]]
        for k in range(1, n):
            out.append(_gen_forward(b, seq[:, P - 1 + k:P + k], "decode", rows, cache)[:, -1])
    return np.stack([np.array(o.astype(mx.float32)) for o in out], axis=1)


def _tf_run(b, seq, P, n, sites, sched):
    rows = [FM.TFRow([int(x) for x in s], P - 1, n) for s in seq]
    W = mx.array(FM.weight_matrix(rows, list(range(len(rows))), seq.shape[1], sched))
    with QM.installed(b, sites):
        QM.set_tf(sites, W)
        lg = logits(b.lm(mx.array(seq)))
    return np.array(lg[:, P - 1:P - 1 + n].astype(mx.float32))


@pytest.mark.parametrize("policy,decay", [("answer_start", None), ("fading", 3), ("fading", 50)])
def test_cached_generation_equals_teacher_forcing_with_deltas(policy, decay):
    """K/V cache consistency: the cached chunk / final / decode run (each position's key and value computed ONCE,
    with its own weight; prompt keys unedited) gives the same logits as the teacher-forced full forward with the
    same per-position weights. A wrong cache policy (prompt keys edited too) is detected."""
    b = tiny(mx.float32, 3)
    rng = np.random.default_rng(5)
    P, n = 9, 7
    seq = rng.integers(1, V, size=(2, P + n)).astype(np.int32)
    st = rand_state(b, [1, 2], QM.PROJS, rank=3, seed=1, scale=0.5)
    wfn = QM.weight_fn(policy, decay)
    sched = F.schedule(policy, decay)
    gen = _cached_run(b, seq, P, n, QM.sites_from_state(st, wfn=wfn, mode="gen"))
    tf = _tf_run(b, seq, P, n, QM.sites_from_state(st), sched)
    assert np.allclose(gen, tf, atol=2e-5), np.abs(gen - tf).max()
    unedited = _tf_run(b, seq, P, n, {}, sched)
    assert not np.allclose(gen, unedited, atol=1e-3)
    # negative control: editing every prompt key / value too (all positions at weight 1) is NOT what generation does
    rows = [FM.TFRow([int(x) for x in s], 0, P + n - 1) for s in seq]
    Wall = mx.array(FM.weight_matrix(rows, [0, 1], seq.shape[1], np.ones(64, np.float32)))
    sites = QM.sites_from_state(st)
    with QM.installed(b, sites):
        QM.set_tf(sites, Wall)
        wrong = np.array(logits(b.lm(mx.array(seq)))[:, P - 1:P - 1 + n].astype(mx.float32))
    assert not np.allclose(gen, wrong, atol=1e-3)


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_zero_deltas_generation_bit_exact(dtype):
    b = tiny(getattr(mx, dtype), 4)
    seq = np.random.default_rng(6).integers(1, V, size=(2, 14)).astype(np.int32)
    st0 = QM.init_factors(b, [0, 2], QM.PROJS, 4, 0)
    a = _cached_run(b, seq, 8, 6, QM.sites_from_state(st0, wfn=QM.weight_fn("fading", 3), mode="gen"))
    z = _cached_run(b, seq, 8, 6, {})
    assert np.array_equal(a, z)


def test_gen_site_phase_semantics_and_continuous_batching():
    from steering.backends import mlx_backend as MB
    st = QM.AttnSite(1, {}, wfn=QM.weight_fn("fading", 4), mode="gen")

    def begin(shape, phase, rows):
        prev = MB._CURRENT_PHASE, MB._CURRENT_ROWS
        MB._CURRENT_PHASE, MB._CURRENT_ROWS = phase, rows
        try:
            st.begin(mx.zeros(shape + (D,)))
            return None if st.cur is None else np.array(st.cur)
        finally:
            MB._CURRENT_PHASE, MB._CURRENT_ROWS = prev

    assert begin((2, 5), "chunk", [10, 11]) is None
    w = begin((2, 3), "final", [10, 11])
    assert w.shape == (2, 3) and (w[:, :-1] == 0).all() and (w[:, -1] == 1).all()
    assert np.allclose(begin((2, 1), "decode", [10, 11])[:, 0], [0.75, 0.75])
    w = begin((1, 4), "final", [12])                            # row 12 joins mid-run
    assert w[0, -1] == 1
    assert np.allclose(begin((3, 1), "decode", [10, 11, 12])[:, 0], [0.5, 0.5, 0.75])
    assert np.allclose(begin((2, 1), "decode", [11, 12])[:, 0], [0.25, 0.5])     # row 10 left
    assert begin((1, 1), "decode", [11]) is None                # 11 at k = 4: weight 0 -> untouched
    with pytest.raises(ValueError, match="without its answer-start"):
        begin((1, 1), "decode", [99])
    with pytest.raises(ValueError, match="generation phase"):
        begin((1, 1), None, [10])
    st2 = QM.AttnSite(1, {}, wfn=QM.weight_fn("answer_start"), mode="gen")
    st = st2
    assert begin((1, 3), "final", [1])[0, -1] == 1 and begin((1, 1), "decode", [1]) is None


def test_weight_fn_matches_teacher_forced_schedule():
    for pol, dec in (("answer_start", None), ("fading", 20), ("fading", 3)):
        s = F.schedule(pol, dec, n=60)
        f = QM.weight_fn(pol, dec)
        assert all(s[k] == np.float32(f(k)) for k in range(60))     # the site casts to float32, as schedule does
    bk = [[0, 1, 1.0], [1, 2, 0.5], [2, 4, 0.25]]
    s = F.schedule("pw", n=8, buckets=bk)
    assert all(s[k] == np.float32(QM.weight_fn("pw", buckets=bk)(k)) for k in range(8))


# ------------------------------------------------------------------------------------------------------- training
def _train_data(b, rows):
    top1, _ = FM.base_labels(b, rows)
    data = []
    for i, rw in enumerate(rows):
        tg = np.asarray(rw.seq[rw.start + 1:rw.start + 1 + rw.n])
        dv, ag = np.flatnonzero(top1[i] != tg), np.flatnonzero(top1[i] == tg)
        if len(ag) == 0:
            ag, dv = np.array([0]), dv[dv != 0]
        data.append(FM.TrainRow(rw, dv, ag))
    return data


@pytest.mark.parametrize("layers,clip", [([1, 3], 1e9), ([3, 1], 1e9), ([3, 1], 10.0), ([2, 0, 3], 0.05)])
def test_push_arm_with_frozen_factors_reproduces_item5_training(layers, clip):
    """qkvo_push with the factor lr at 0 (B stays 0) == item 5's train_pushes: same batches, same AMSGrad, same
    per-group clip, same loss -> the same pushes (fp32; the graph starts one layer lower, so equal up to rounding).
    Review rev 1: M2 (layer sets in item 3(c)'s rank order, NOT sorted) and the per-group clip (a tight clip binds)."""
    b = tiny(mx.float32, 9)
    rng = np.random.default_rng(9)
    rows = rows_for(rng, n=5, lo=10, hi=16)
    data = _train_data(b, rows)
    sched = F.schedule("fading", 3)
    n = len(layers)
    U0 = rng.normal(size=(n, D)).astype(np.float32)
    r0, hn = np.linspace(0.2, 0.1, n).astype(np.float32), [2.0 + q for q in range(n)]
    ref = FM.train_pushes(b, data, layers, hn, U0, r0, sched, 1.0, 6, 5e-2, 30, 2, 0,
                          lambda U, r: dict(tf_score=0.0), 3, clip=clip, log=lambda *x: None)
    got = QM.train_attn(b, data, layers, QM.PROJS, 4, sched, 1.0, 6, 5e-2, 0.0, 30, 2, 0,
                        lambda s: dict(tf_score=0.0), 3, push=(U0, r0, hn), clip=clip, log=lambda *x: None)
    assert np.allclose(ref["final"]["U"], got["final"]["U"], atol=1e-5)
    assert np.allclose(ref["final"]["r"], got["final"]["r"], atol=1e-5)
    assert all(np.array_equal(x, 0 * x) for d in got["final"]["B"].values() for x in d.values())
    assert [h["train_loss"] for h in ref["history"]] == pytest.approx([h["train_loss"] for h in got["history"]],
                                                                       rel=1e-4)


def test_eval_inside_training_does_not_detach_the_training_sites():
    """Review rev 1, M1: the checkpoint eval (tf_scores_attn = a nested install at the same layers) must leave the
    training sites attached: the factors keep a nonzero gradient after every eval, and the outer sites are restored."""
    b = tiny(mx.float32, 14)
    rng = np.random.default_rng(14)
    rows = rows_for(rng, n=4, lo=10, hi=16)
    data = _train_data(b, rows)
    sched = F.schedule("fading", 3)
    attached = []

    def ev(st):
        sc = QM.tf_scores_attn(b, rows, [], QM.sites_from_state(st), sched)
        attached.append(b.layers[1].self_attn.__dict__.get("_qk_site") is not None)
        return dict(tf_score=float(sc.mean()))

    tr = QM.train_attn(b, data, [1, 2], ("q", "k", "v", "o"), 3, sched, 1.0, 9, 0.0, 5e-2, 4096, 2, 0, ev, 2,
                       log=lambda *x: None)
    assert attached and all(attached)
    assert all(h["grad_norm_factors"] > 0 for h in tr["history"]), [h["grad_norm_factors"] for h in tr["history"]]
    assert b.layers[1].self_attn.__dict__.get("_qk_site") is None          # everything detached at the end
    # nested installs restore the outer sites exactly
    outer = QM.sites_from_state(rand_state(b, [1], ("q",)))
    with QM.installed(b, outer):
        with QM.installed(b, QM.sites_from_state(rand_state(b, [1], ("k",)))):
            assert b.layers[1].self_attn.q_proj.__dict__.get("_qk_proj") is None
        assert b.layers[1].self_attn.__dict__["_qk_site"] is outer[1]
        assert b.layers[1].self_attn.q_proj.__dict__["_qk_proj"][0] is outer[1]
        assert b.layers[1].self_attn.k_proj.__dict__.get("_qk_proj") is None


def test_train_attn_improves_keeps_best_and_checkpoints():
    b = tiny(mx.float32, 12)
    rng = np.random.default_rng(12)
    rows = rows_for(rng, n=4, lo=10, hi=16)
    data = _train_data(b, rows)
    sched = F.schedule("answer_start")

    def ev(st):
        return dict(tf_score=float(QM.tf_scores_attn(b, rows, [], QM.sites_from_state(st), sched).mean()))

    s0 = float(FM.tf_scores(b, rows, [], sched).mean())
    tr = QM.train_attn(b, data, [1, 2], ("q", "k"), 4, sched, 1.0, 12, 0.0, 5e-2, 4096, 4, 0, ev, 4,
                       log=lambda *x: None)
    assert len(tr["history"]) == 3 and tr["best"]["tf_score"] >= max(h["tf_score"] for h in tr["history"]) - 1e-12
    assert tr["best"]["tf_score"] > s0
    h = tr["history"][-1]
    assert set(h["rel_norm"]) == {"L1.q", "L1.k", "L2.q", "L2.k"} and all(x > 0 for x in h["rel_norm"].values())
    # round trip of a checkpoint state
    z = QM.flat_state(tr["best"]["state"])
    back = QM.unflat_state(z)
    assert QM.state_sha(back) == QM.state_sha(tr["best"]["state"])


def test_train_mem_limit_is_loud(monkeypatch):
    b = tiny(mx.float32, 13)
    rows = rows_for(np.random.default_rng(13), n=3, lo=10, hi=14)
    data = _train_data(b, rows)
    monkeypatch.setattr(FM, "peak_gb", lambda: 99.0)
    with pytest.raises(QM.MemLimit, match="QK_MEM_FAIL"):
        QM.train_attn(b, data, [1], ("q", "k"), 2, F.schedule("answer_start"), 1.0, 3, 1e-2, 1e-3, 4096, 4, 0,
                      lambda s: dict(tf_score=0.0), 1, mem_limit_gb=10.5, log=lambda *x: None)


def test_factor_helpers():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(3, 10)), rng.normal(size=(7, 3))
    assert np.isclose(QM.delta_fro(A, B), np.linalg.norm(B @ A))
    st = {"A": {"L1": {"q": A.astype(np.float32)}}, "B": {"L1": {"q": B.astype(np.float32)}},
          "U": np.ones((1, 4), np.float32), "r": np.ones(1, np.float32)}
    rnd = QM.random_like(st, 5)
    assert np.isclose(QM.delta_fro(rnd["A"]["L1"]["q"], rnd["B"]["L1"]["q"]), QM.delta_fro(A, B), rtol=1e-4)
    assert np.array_equal(rnd["U"], st["U"]) and QM.state_sha(rnd) != QM.state_sha(st)
    z = {"A": {"L1": {"q": A.astype(np.float32)}}, "B": {"L1": {"q": np.zeros((7, 3), np.float32)}}}
    rz = QM.random_like(z, 1)
    assert QM.delta_fro(rz["A"]["L1"]["q"], rz["B"]["L1"]["q"]) == 0.0
    with pytest.raises(ValueError):
        QM.AttnSite(1, {"x": (None, None)})
    with pytest.raises(ValueError, match="not wired"):
        QM.AttnSite(1, {"q": (None, None)}, projs=("k",))


def test_install_wires_projections_even_before_deltas_are_set():
    """(rev-0 bug caught by the gradient test: a site created with no deltas wired nothing, so training saw no
    effect.) The site's projs are wired at install; deltas set later (as the trainer does) take effect."""
    b = tiny(mx.float32, 2)
    toks, W = batch(rows_for(np.random.default_rng(3)), F.schedule("fading", 3))
    site = QM.AttnSite(1, {}, projs=("q", "v"))
    h0 = FM.forward_capture(b, toks, {}, [NL - 1])[NL - 1]
    with QM.installed(b, {1: site}):
        assert b.layers[1].self_attn.q_proj.__dict__.get("_qk_proj") is not None
        assert b.layers[1].self_attn.k_proj.__dict__.get("_qk_proj") is None
        st = rand_state(b, [1], ("q", "v"))
        site.deltas = QM.sites_from_state(st)[1].deltas
        QM.set_tf({1: site}, W)
        h1 = FM.forward_capture(b, toks, {}, [NL - 1])[NL - 1]
    assert not np.allclose(np.array(h0), np.array(h1), atol=1e-4)


def test_checkpoint_eval_peak_above_the_limit_is_loud(monkeypatch):
    """rev 3 (audit 3): the checkpoint eval (teacher-forced scoring) has the same 10.5 GB stop line as training."""
    b = tiny(mx.float32, 15)
    rows = rows_for(np.random.default_rng(15), n=3, lo=10, hi=14)
    data = _train_data(b, rows)
    state = {"in_eval": False}
    monkeypatch.setattr(FM, "peak_gb", lambda: 99.0 if state["in_eval"] else 1.0)

    def ev(st):
        state["in_eval"] = True
        return dict(tf_score=0.0)

    with pytest.raises(QM.MemLimit, match="QK_MEM_FAIL checkpoint-eval peak"):
        QM.train_attn(b, data, [1], ("q", "k"), 2, F.schedule("answer_start"), 1.0, 3, 1e-2, 1e-3, 4096, 4, 0, ev, 1,
                      mem_limit_gb=10.5, log=lambda *x: None)


# ------------------------------------------------------------------------------------- GPU-check criteria (rev 5)
def _qg():
    import qk_gpu_checks as QG
    return QG


def _att(agree, off, tokens=384, flips=12, changed=1, diff=0.3, min_agree=0.9):
    QG = _qg()
    return dict(consistent=QG.q3_consistent(agree, off, tokens, diff, min_agree),
                powered=QG.q3_powered(agree, off, tokens, flips, changed))


def test_q3_rev5_rule_tolerates_a_bf16_near_tie_needs_power_and_catches_no_op_edits():
    """rev 5: the first real run (scale 0.05: 382 vs 383 of 384 agreeing tokens, 1 changed row, ~1 flip) failed rev 3's
    strict 'agree > agree_unedited'. The new rule: every attempted scale CONSISTENT (floor, TF edit not a no-op,
    <= q3_slack extra mismatches), and the last POWERED (changed rows >= 1, >= 2 slack + 1 TF argmax flips, the
    edited forward ahead by >= slack). The observed run is consistent but NOT powered: the ladder goes on."""
    QG = _qg()
    assert QG.q3_slack(384) == 4 and QG.q3_slack(100) == 3 and QG.q3_slack(1000) == 10 and QG.q3_min_flips(384) == 9
    first = _att(382, 383, flips=1)
    assert first == dict(consistent=True, powered=False)                     # the observed GPU numbers
    assert not QG.q3_verdict([first])                                        # underpowered alone: fail
    assert QG.q3_verdict([first, _att(380, 340, flips=45)])                  # a powered, consistent larger scale
    assert QG.q3_verdict([_att(379, 383, flips=0), _att(380, 376, flips=9)])  # 4 extra mismatches = slack; 4 ahead
    assert not QG.q3_verdict([_att(378, 383, flips=0)])                      # 5 extra: a cache inconsistency
    assert not QG.q3_verdict([first, _att(370, 340, flips=45, diff=0.3), _att(300, 250, flips=90)])  # below floor
    assert not QG.q3_verdict([_att(383, 383, flips=40, diff=0.0)])          # TF edit is a no-op
    assert not QG.q3_verdict([_att(384, 340, flips=40, changed=0)])         # generation edit is a no-op
    assert not QG.q3_verdict([_att(380, 377, flips=40)])                     # edited ahead by 3 < slack 4
    assert not QG.q3_verdict([_att(380, 340, flips=8)])                      # 8 flips < 9
    assert not QG.q3_verdict([]) and not QG.q3_verdict([_att(0, 0, tokens=0, min_agree=0.0)])


def test_explicit_sdpa_matches_mx_fast_forward():
    QG = _qg()
    rng = np.random.default_rng(3)
    q, k, v = (mx.array(rng.standard_normal(s).astype(np.float32)) for s in ((2, 4, 6, 8), (2, 2, 9, 8), (2, 2, 9, 8)))
    sc = 8 ** -0.5
    for mask in ("causal", None):
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask=mask)
        assert np.allclose(np.array(QG.explicit_sdpa(q, k, v, scale=sc, mask=mask)), np.array(ref), atol=1e-5)
    keep = mx.array(rng.random((6, 9)) > 0.3) | mx.eye(6, 9, k=3).astype(mx.bool_)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask=keep)
    assert np.allclose(np.array(QG.explicit_sdpa(q, k, v, scale=sc, mask=keep)), np.array(ref), atol=1e-5)
    add = mx.where(keep, 0.0, -1e9).astype(mx.float32)
    assert np.allclose(np.array(QG.explicit_sdpa(q, k, v, scale=sc, mask=add)), np.array(ref), atol=1e-5)


def test_q5_rev5_passes_on_cpu_and_explains_the_rev4_failure():
    """The rev-4 GPU failure (A.L2.q, rel err 0.15) was an FD measurement artifact: its random direction is nearly
    orthogonal to the gradient (|cos| ~ 0.002), so |<g, d>| ~ 1.6e-3 and 1 fp32 ulp of the loss (~4.8e-7 at 5.2)
    is ~2.4e-4 of FD error at eps 1e-3, the old atol. The rev-5 check is scale-normalised and passes with margin."""
    QG = _qg()
    r = QG.q5(mx, FM, QM)                                                  # rev 5 default: head_dim 64, 4 random dirs
    assert r["ok"] and not r["failed"] and r["params"] == 16 and r["head_dim"] == 64, r["failed"]
    assert r["min_grad_norm"] > 1e-2                                       # nonzero factors: no ~0 gradient
    assert r["worst_ref_rel"] <= 1e-5 and r["worst_fd_err"] <= 1e-3      # tolerances 1e-3 / 1e-2
    assert r["worst_cpu_rel"] == 0.0                                       # on the CPU both are the CPU stream
    # rev 4's exact model (head_dim 8) and direction stream (n_random 1): A.L2.q's random direction is ~orthogonal
    r4 = QG.q5(mx, FM, QM, head_dim=8, n_random=1)
    assert r4["ok"] and abs(r4["per_factor"]["A.L2.q"]["cos_random_dir"]) < 0.01


def test_q5_catches_a_wrong_factor_gradient():
    QG = _qg()
    r = QG.q5(mx, FM, QM, grad_hook=lambda g: {k: (v * 1.05 if k == "A.L2.q" else v) for k, v in g.items()})
    assert r["failed"] == ["A.L2.q"] and not r["ok"]


def test_q5_catches_a_small_gradient_error_shared_with_the_explicit_reference():
    """review rev 5: a Metal bug outside SDPA (rms_norm / rope / matmul VJP) is shared by g and g_ref, and a 5% error
    ORTHOGONAL to the gradient is below the FD tolerance; the CPU-stream comparator catches it."""
    QG = _qg()

    def hook(g):
        v = g["A.L2.q"]
        e = mx.array(np.random.default_rng(7).standard_normal(v.shape).astype(np.float32))
        e = e - mx.sum(e * v) / mx.sum(v * v) * v                          # orthogonal to the gradient
        e = e * (0.05 * QG._norm(mx, v) / QG._norm(mx, e))
        return {k: (x + e if k == "A.L2.q" else x) for k, x in g.items()}

    r = QG.q5(mx, FM, QM, grad_hook=hook)
    assert r["failed"] == ["A.L2.q"] and r["per_factor"]["A.L2.q"]["cpu_rel"] > 1e-2
    assert r["per_factor"]["A.L2.q"]["ref_rel"] < 1e-5                    # invisible to the explicit reference


def _bad_sdpa(QG):
    """mx.fast SDPA stand-in with an exact forward and a WRONG VJP (dq x 1.1): what a broken Metal kernel would do."""
    @mx.custom_function
    def bad(q, k, v, sc):
        return QG.explicit_sdpa(q, k, v, scale=sc.item(), mask="causal")

    @bad.vjp
    def bad_vjp(primals, cot, out):
        q, k, v, sc = primals
        _, g = mx.vjp(lambda a, b_, c: QG.explicit_sdpa(a, b_, c, scale=sc.item(), mask="causal"), [q, k, v], [cot])
        return (g[0] * 1.1, g[1], g[2], mx.zeros_like(sc))

    def fn(q, k, v, scale=None, mask=None, sinks=None):
        assert mask == "causal" and sinks is None
        return bad(q, k, v, mx.array(scale))
    return fn


def test_q5_and_q5b_catch_a_wrong_sdpa_vjp(monkeypatch):
    QG = _qg()
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _bad_sdpa(QG))
    r = QG.q5(mx, FM, QM)
    assert not r["ok"] and r["worst_ref_rel"] > 1e-2 and r["worst_fd_err"] > 1e-2
    r5b = QG.q5b(mx, 4, 2, 8, [16])
    assert not r5b["ok"] and not r5b["L16"]["float32"]["ok"] and not r5b["L16"]["bfloat16"]["ok"]


def test_q5b_real_attention_shapes_pass_on_cpu():
    """Qwen3-1.7B's attention shapes (16 / 8 heads, head_dim 128), short length; on the CPU mx.fast SDPA is MLX's
    composed fallback, so fp32 matches the explicit reference and bf16 sits at the explicit bf16 yardstick."""
    QG = _qg()
    r = QG.q5b(mx, 16, 8, 128, [37, 70])                                   # batch 2, lengths off the tile grid
    assert r["ok"] and r["batch"] == 2
    for L in ("L37", "L70"):
        assert max(r[L]["float32"]["fused_rel_err"].values()) <= 1e-5
        assert max(r[L]["bfloat16"]["fused_rel_err"].values()) <= 2e-2

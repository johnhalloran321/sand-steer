"""CPU tests of scripts/think_followups/fu_mlx.py: parity of the new position policies with the existing paths, the
teacher-forced score, the differentiable layer-range forward and the item-5 gradients. No real model: a tiny
random-weight mlx_vlm Qwen3 is built in-test; MLX runs on its CPU device only."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "scripts", "think_followups"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "think_edit"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "think"))

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import fu_core as F    # noqa: E402
import fu_mlx as FM    # noqa: E402
from steering.interventions import AddVector, PerRowAddVector, Steering   # noqa: E402

D, NL, FF, V = 32, 4, 48, 64


class Tok:
    pad_token_id = 0


def tiny(dtype, seed=0):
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


def rows_for(rng, n=5, lo=8, hi=20):
    out = []
    for _ in range(n):
        L = int(rng.integers(lo, hi))
        seq = [int(x) for x in rng.integers(1, V, size=L)]
        st = int(rng.integers(2, L - 3))
        out.append(FM.TFRow(seq, st, int(rng.integers(1, L - st - 1))))
    return out


def same(a, b):
    return bool(np.array_equal(np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))))


# ------------------------------------------------------------------------------------------- generation policies
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_zero_intervention_is_nosteer(dtype):
    dt = getattr(mx, dtype)
    h = mx.random.normal((3, 5, D)).astype(dt)
    v = np.random.default_rng(0).normal(size=D).astype(np.float32)
    for iv in (FM.AnswerStartAdd(v, 0.0, "generated"), FM.FadingAdd(v, 0.0, "generated", decay=20)):
        assert same(iv.steer_mlx(h, ["a", "b", "c"], "final"), h)
        assert same(iv.steer_mlx(h[:, :1], ["a", "b", "c"], "decode"), h[:, :1])
    assert FM.build_steering([(2, v, 0.0), (3, v, 0.0)], "answer_start") == []
    assert FM.build_steering([(2, v, 0.0)], "fading", 20) == []


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_answer_start_equals_think_steer_oracle_answer_start_path(dtype):
    """AnswerStartAdd(v, s) == think_steer.AnswerStartRowAdd({id: v for every row}, s), bit for bit, every phase."""
    import think_steer as TS
    dt = getattr(mx, dtype)
    rng = np.random.default_rng(1)
    v = rng.normal(size=D).astype(np.float32)
    alpha = 0.37
    rows = ["x", "y", "z"]
    ours = FM.AnswerStartAdd(v, alpha, "generated")
    ref = TS.AnswerStartRowAdd({r: v for r in rows}, alpha, "generated")
    for shape, phase in (((3, 6, D), "final"), ((3, 1, D), "final"), ((3, 1, D), "decode"), ((3, 4, D), "chunk"),
                         ((3, 6, D), None), ((3, 1, D), None)):
        h = mx.array(rng.normal(size=shape).astype(np.float32)).astype(dt)
        assert same(ours.steer_mlx(h, rows, phase), ref.steer_mlx(h, rows, phase)), (shape, phase)
    # final: only the last column moved
    h = mx.array(rng.normal(size=(3, 6, D)).astype(np.float32)).astype(dt)
    o = ours.steer_mlx(h, rows, "final")
    assert same(o[:, :-1], h[:, :-1]) and not same(o[:, -1:], h[:, -1:])


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_fading_infinite_decay_equals_constant_generated(dtype):
    """FadingAdd(decay=None) == AddVector(positions="generated") bit for bit over a continuous-batching phase
    sequence (rows joining and leaving)."""
    dt = getattr(mx, dtype)
    rng = np.random.default_rng(2)
    v = rng.normal(size=D).astype(np.float32)
    fa, av = FM.FadingAdd(v, 1.7, "generated", decay=None), AddVector(v, 1.7, "generated")
    seq = [((2, 7, D), ["a", "b"], "chunk"), ((2, 3, D), ["a", "b"], "final"), ((2, 1, D), ["a", "b"], "decode"),
           ((1, 5, D), ["c"], "final"), ((3, 1, D), ["a", "b", "c"], "decode"), ((2, 1, D), ["b", "c"], "decode")]
    for shape, rows, phase in seq:
        h = mx.array(rng.normal(size=shape).astype(np.float32)).astype(dt)
        assert same(fa.steer_mlx(h, rows, phase), av.steer_mlx(h, rows, phase)), (rows, phase)


def test_fading_linear_per_row_offsets():
    rng = np.random.default_rng(3)
    v = rng.normal(size=D).astype(np.float32)
    alpha, decay = 2.0, 4
    fa = FM.FadingAdd(v, alpha, "generated", decay=decay)
    h = mx.zeros((2, 3, D), dtype=mx.float32)
    o = fa.steer_mlx(h, ["a", "b"], "final")
    assert np.allclose(np.array(o[:, -1]), alpha * v) and np.allclose(np.array(o[:, :-1]), 0)
    # a advances 2 steps alone, then c joins (final) and both decode
    fa.steer_mlx(mx.zeros((1, 1, D)), ["a"], "decode")                     # a: k=1
    fa.steer_mlx(mx.zeros((1, 1, D)), ["a"], "decode")                     # a: k=2
    fa.steer_mlx(mx.zeros((1, 2, D)), ["c"], "final")                      # c: k=0
    o = fa.steer_mlx(mx.zeros((3, 1, D)), ["a", "b", "c"], "decode")        # a: 3, b: 1, c: 1
    want = [F.fade_weight(3, decay), F.fade_weight(1, decay), F.fade_weight(1, decay)]
    for q, w in enumerate(want):
        assert np.allclose(np.array(o[q, 0]), (v * np.float32(alpha * w)).astype(np.float32), atol=1e-6)
    o = fa.steer_mlx(mx.ones((1, 1, D)), ["a"], "decode")                   # a: k=4 -> weight 0 -> untouched
    assert np.array_equal(np.array(o), np.ones((1, 1, D), np.float32))
    with pytest.raises(ValueError):
        fa.steer_mlx(mx.zeros((1, 1, D)), ["new"], "decode")              # decode before its answer start
    with pytest.raises(ValueError):
        fa.steer_mlx(mx.zeros((1, 1, D)), ["a"], None)                     # no phase -> loud


def test_multilayer_one_nonzero_is_the_single_layer_intervention():
    rng = np.random.default_rng(4)
    v, u = rng.normal(size=D).astype(np.float32), rng.normal(size=D).astype(np.float32)
    for pol, dec in (("answer_start", None), ("fading", 20)):
        m = FM.build_steering([(3, u, 0.0), (1, v, 0.5), (2, u, 0.0)], pol, dec)
        s = FM.build_steering([(1, v, 0.5)], pol, dec)
        assert len(m) == len(s) == 1 and m[0].layer == s[0].layer == 1 and type(m[0].intervention) is type(s[0].intervention)
        assert m[0].intervention.alpha == s[0].intervention.alpha and np.array_equal(m[0].intervention.vector, v)
    # both subclass AddVector (think_steer's CPU fake and AddVector-only code paths see the vector)
    assert isinstance(m[0].intervention, AddVector)


def test_one_over_k_scaling_exact():
    rng = np.random.default_rng(5)
    v = rng.normal(size=D).astype(np.float32)
    alpha, k = 1.37, 3
    iv = FM.build_steering([(1, v, alpha / k)], "answer_start")[0].intervention
    h = mx.zeros((1, 2, D), dtype=mx.float32)
    o = np.array(iv.steer_mlx(h, ["a"], "final")[0, -1])
    assert np.array_equal(o, np.array(mx.array(v) * (alpha / k)))
    assert np.isclose(np.linalg.norm(o), np.linalg.norm(alpha * v) / k, rtol=1e-6)


def test_generation_through_mlx_backend_phases_answer_start_vs_oracle():
    """Through the real steerable layer class + phase wrapper semantics: a forward of the prompt in phase "final"
    with AnswerStartAdd equals the same with AnswerStartRowAdd (const vector); decode steps are untouched."""
    import think_steer as TS
    from steering.backends import mlx_backend as MB
    b = tiny(mx.bfloat16)
    rng = np.random.default_rng(6)
    v = rng.normal(size=D).astype(np.float32)
    toks = mx.array(rng.integers(1, V, size=(2, 9)).astype(np.int32))

    def run(iv, phase, t):
        st = {}
        b._clear_controls()
        b._control(1).intervention = iv
        b._control(NL - 1).capture = {"store": st, "idx": NL - 1, "stop": True}
        prev = MB._CURRENT_PHASE, MB._CURRENT_ROWS
        MB._CURRENT_PHASE, MB._CURRENT_ROWS = phase, [0, 1]
        try:
            b.lm(t)
        except MB._StopForward:
            pass
        finally:
            MB._CURRENT_PHASE, MB._CURRENT_ROWS = prev
            b._clear_controls()
        return st[NL - 1]

    a1 = run(FM.AnswerStartAdd(v, 0.8, "generated"), "final", toks)
    a2 = run(TS.AnswerStartRowAdd({0: v, 1: v}, 0.8, "generated"), "final", toks)
    a0 = run(None, "final", toks)
    assert same(a1, a2) and not same(a1, a0)
    d1 = run(FM.AnswerStartAdd(v, 0.8, "generated"), "decode", toks[:, :1])
    d0 = run(None, "decode", toks[:, :1])
    assert same(d1, d0)


# --------------------------------------------------------------------------------------------- teacher forcing
def test_tf_scores_unsteered_match_direct_logprobs_and_are_batch_invariant():
    b = tiny(mx.float32)
    rows = rows_for(np.random.default_rng(7), n=5)
    sc = FM.tf_scores(b, rows, [], F.schedule("answer_start"), tok_budget=4096, max_rows=8)
    one = np.array([FM.tf_scores(b, [r], [], F.schedule("answer_start"))[0] for r in rows])
    assert np.allclose(sc, one, atol=1e-5)
    for r, s in zip(rows, sc):
        lg = b.lm(mx.array([r.seq])).logits if hasattr(b.lm(mx.array([r.seq])), "logits") else b.lm(mx.array([r.seq]))
        lg = np.array(lg[0].astype(mx.float32))
        lp = lg - np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1, keepdims=True)) - lg.max(-1, keepdims=True)
        want = np.mean([lp[r.start + j, r.seq[r.start + j + 1]] for j in range(r.n)])
        assert np.isclose(s, want, atol=1e-4)


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_tf_push_at_start_equals_answer_start_forward(dtype):
    """PosAdd with a one-hot weight at the answer start == AnswerStartAdd on the prompt (last column), bitwise."""
    b = tiny(getattr(mx, dtype))
    rng = np.random.default_rng(8)
    v = rng.normal(size=D).astype(np.float32)
    r = rows_for(rng, n=1)[0]
    pre = np.array([r.seq[:r.start + 1]], np.int32)
    W = mx.array(FM.weight_matrix([FM.TFRow(r.seq[:r.start + 1], r.start, 0)], [0], r.start + 1,
                                  F.schedule("answer_start")))
    for L in (0, 2):
        h1 = FM.forward_capture(b, pre, {L: FM.PosAdd(v, 0.9, W)}, [NL - 1])[NL - 1]
        h2 = FM.forward_capture(b, pre, {L: FM.AnswerStartAdd(v, 0.9, "generated")}, [NL - 1])[NL - 1]
        assert same(h1, h2)


def test_tf_score_moves_with_push_and_zero_push_is_base():
    b = tiny(mx.float32)
    rng = np.random.default_rng(9)
    rows = rows_for(rng, n=3)
    v = rng.normal(size=D).astype(np.float32) * 3
    s0 = FM.tf_scores(b, rows, [], F.schedule("answer_start"))
    sz = FM.tf_scores(b, rows, [(1, v, 0.0)], F.schedule("answer_start"))
    s1 = FM.tf_scores(b, rows, [(1, v, 1.0)], F.schedule("answer_start"))
    s2 = FM.tf_scores(b, rows, [(1, v, 1.0)], F.schedule("fading", 3))
    assert np.array_equal(s0, sz) and not np.allclose(s0, s1) and not np.allclose(s1, s2)


# ----------------------------------------------------------------------------------------------------- training
def _train_setup(seed, dtype=mx.float32, layers=(1, 3)):
    b = tiny(dtype, seed)
    rng = np.random.default_rng(seed)
    rows = rows_for(rng, n=4, lo=10, hi=16)
    top1, _ = FM.base_labels(b, rows)
    data = []
    keep = {}
    for i, r in enumerate(rows):
        tg = np.asarray(r.seq[r.start + 1:r.start + 1 + r.n])
        dv = np.flatnonzero(top1[i] != tg)
        ag = np.flatnonzero(top1[i] == tg)
        if len(ag) == 0:
            ag = np.array([0])                    # tiny random model: keep the KL term exercised
            dv = dv[dv != 0]
        keep[i] = ag
        data.append((r, dv, ag))
    _, hb = FM.base_labels(b, rows, keep=keep)
    data = [FM.TrainRow(r, dv, ag, hb[i]) for i, (r, dv, ag) in enumerate(data)]
    return b, data, list(layers), rng


def _batch_inputs(b, data, layers, sched):
    L = max(len(d.row.seq) for d in data)
    toks = np.zeros((len(data), L), np.int32)
    for k, d in enumerate(data):
        toks[k, :len(d.row.seq)] = d.row.seq
    L0 = min(layers)
    h0 = FM.forward_capture(b, toks, {}, [L0])[L0]
    W = mx.array(FM.weight_matrix([d.row for d in data], list(range(len(data))), L, sched))
    dk, dt, dg, ak, at, hb = [], [], [], [], [], []
    for k, d in enumerate(data):
        for j in d.div_j:
            dk.append(k); dt.append(d.row.start + int(j)); dg.append(d.row.seq[d.row.start + int(j) + 1])
        for j in d.agr_j:
            ak.append(k); at.append(d.row.start + int(j))
        hb.append(FM.bits_to_mx(d.hb_agr))
    zb = FM.head_logits(b.lm, mx.concatenate(hb, 0)).astype(mx.float32)
    lb = zb - mx.logsumexp(zb, axis=-1, keepdims=True)
    return toks, h0, W, (mx.array(np.array(dk, np.int32)), mx.array(np.array(dt, np.int32))), \
        mx.array(np.array(dg, np.int32)), (mx.array(np.array(ak, np.int32)), mx.array(np.array(at, np.int32))), lb


@pytest.mark.parametrize("sched_kind", ["answer_start", "fading"])
def test_forward_from_equals_full_forward_with_pushes(sched_kind):
    b, data, layers, rng = _train_setup(10)
    sched = F.schedule(sched_kind, 3)
    toks, h0, W, *_ = _batch_inputs(b, data, layers, sched)
    U = mx.array(rng.normal(size=(len(layers), D)).astype(np.float32))
    r = mx.array(np.array([0.3, 0.7], np.float32))
    hn = [2.0, 5.0]
    P = FM.pushes_of(mx, U, r, layers, hn)
    got = FM.forward_from(b, h0, min(layers), P, W)
    ref = FM.forward_capture(b, toks, {l: FM.PosAdd(np.array(P[l]), 1.0, W) for l in layers}, [NL - 1])[NL - 1]
    assert np.allclose(np.array(got), np.array(ref), atol=1e-6)
    # zero strengths: the unsteered forward
    P0 = FM.pushes_of(mx, U, mx.zeros(2), layers, hn)
    base = FM.forward_capture(b, toks, {}, [NL - 1])[NL - 1]
    assert np.allclose(np.array(FM.forward_from(b, h0, min(layers), P0, W)), np.array(base), atol=1e-6)


def test_steer_loss_gradient_finite_difference():
    b, data, layers, rng = _train_setup(11)
    sched = F.schedule("fading", 4)
    _, h0, W, dkt, dtg, akt, lb = _batch_inputs(b, data, layers, sched)
    hn = [2.0, 4.0]
    U = mx.array(rng.normal(size=(2, D)).astype(np.float32))
    r = mx.array(np.array([0.4, 0.2], np.float32))

    def f(U_, r_):
        return FM.steer_loss(mx, b, U_, r_, layers, hn, h0, W, dkt, dtg, akt, lb, 2.0)[0]

    (gU, gr) = mx.grad(f, argnums=(0, 1))(U, r)
    eps = 1e-3
    for q in range(2):
        dr = np.zeros(2, np.float32)
        dr[q] = eps
        fd = (f(U, r + mx.array(dr)).item() - f(U, r - mx.array(dr)).item()) / (2 * eps)
        assert np.isclose(fd, float(gr[q].item()), rtol=2e-2, atol=1e-4), (q, fd, gr[q].item())
    d = rng.normal(size=(2, D)).astype(np.float32)
    fd = (f(U + eps * mx.array(d), r).item() - f(U - eps * mx.array(d), r).item()) / (2 * eps)
    an = float(mx.sum(gU * mx.array(d)).item())
    assert np.isclose(fd, an, rtol=2e-2, atol=1e-4), (fd, an)
    # KL term vanishes at zero push (steered == base at agreeing positions)
    _, ce, kl = FM.steer_loss(mx, b, U, mx.zeros(2), layers, hn, h0, W, dkt, dtg, akt, lb, 2.0)
    assert abs(kl.item()) < 1e-5


def test_train_pushes_improves_and_keeps_best():
    b, data, layers, rng = _train_setup(12)
    sched = F.schedule("answer_start")
    U0 = rng.normal(size=(2, D)).astype(np.float32)
    r0 = np.array([0.2, 0.0], np.float32)
    seen = []

    def ev(U, r):
        _, h0, W, dkt, dtg, akt, lb = _batch_inputs(b, data, layers, sched)
        l = FM.steer_loss(mx, b, mx.array(U), mx.array(r), layers, [2.0, 3.0], h0, W, dkt, dtg, akt, lb, 1.0)[0].item()
        seen.append(l)
        return dict(tf_score=-l)

    l0 = ev(U0 / np.linalg.norm(U0, axis=1, keepdims=True), r0)["tf_score"]
    tr = FM.train_pushes(b, data, layers, [2.0, 3.0], U0, r0, sched, 1.0, steps=12, lr=5e-2, tok_budget=4096,
                         max_rows=4, seed=0, eval_fn=ev, eval_every=4, mem_limit_gb=0.0, log=lambda *x: None)
    assert tr["best"] is not None and tr["best"]["tf_score"] >= max(h["tf_score"] for h in tr["history"]) - 1e-9
    assert tr["best"]["tf_score"] > l0
    assert np.allclose(np.linalg.norm(tr["best"]["U"], axis=1), 1, atol=1e-5) and (tr["best"]["r"] >= 0).all()
    assert len(tr["history"]) == 3


def test_train_mem_limit_is_loud(monkeypatch):
    b, data, layers, rng = _train_setup(13)
    monkeypatch.setattr(FM, "peak_gb", lambda: 99.0)
    with pytest.raises(FM.MemLimit, match="FU_MEM_FAIL"):
        FM.train_pushes(b, data, layers, [1.0, 1.0], rng.normal(size=(2, D)), np.zeros(2), F.schedule("answer_start"),
                        1.0, 3, 1e-2, 4096, 4, 0, lambda U, r: dict(tf_score=0.0), 1, mem_limit_gb=10.5,
                        log=lambda *x: None)

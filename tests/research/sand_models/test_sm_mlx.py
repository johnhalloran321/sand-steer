"""CPU tests of scripts/sand_models/sm_mlx.py on tiny random-weight mlx_vlm Qwen3 / Qwen3.5 models (MLX default device
CPU; no real model, no GPU): the push == think_steer.AnswerStartRowAdd bit for bit, zero nudge == unsteered bit for bit,
the engine's pushed row == a manual forward with AnswerStartRowAdd, per-row keyed RNG independent of the batch, the
pinned-row RESTART == the uninterrupted decode (both families), restarts only above the fail line, unpinned parking
unchanged, the capture, and the bf16 -> numpy regression."""
from __future__ import annotations

import numpy as np
import pytest

import _tiny as TT            # noqa: E402  (paths, CPU)
from _tiny import mx          # noqa: E402
import bc_mlx as M            # noqa: E402
import sm_mlx as SM           # noqa: E402
import think_steer as TS      # noqa: E402


def spec(q, cfg, prompt, temp=0.0, cap=16, stream="nudge", resid=None, pinned=False, top_p=0.8):
    return M.RowSpec(key=f"{q}|{cfg}", group=q, branch=0, tokens=list(prompt), n_prompt=len(prompt), stream=stream,
                     temp=temp, top_p=top_p, top_k=20, cap=cap,
                     push=(0.0, None) if (resid is not None or pinned) else None,
                     meta=dict(qid=q, cfg=cfg, resid=resid))


def prompts(n=3, seed=0, lo=5, hi=12):
    rng = np.random.default_rng(seed)
    return [[int(x) for x in rng.integers(1, 60, size=int(rng.integers(lo, hi)))] for _ in range(n)]


def eng(b, family="qwen3", vecs=None, **kw):
    a = dict(max_rows=64, kv_budget=10 ** 7, admit_rows=64, fail_token_rows=10 ** 8)
    a.update(kw)
    return SM.make_engine(family, b, TT.piece, [TT.EOS], 7, TT.rec_fn, vecs=vecs, **a)


def same(a, b):
    return bool(np.array_equal(SM.host_np(a), SM.host_np(b)))


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_rowpush_equals_answer_start_row_add(dtype):
    dt = getattr(mx, dtype)
    v = np.random.default_rng(1).normal(size=32).astype(np.float32) * 5
    al = 0.6293394367071443
    rp = M.RowPush(v)
    rp.W = np.asarray([al], np.float64)
    ts = TS.AnswerStartRowAdd({0: v}, al, "generated")
    h1 = (mx.random.normal((1, 1, 32)) * 40).astype(dt)        # the engine's answer-start forward: one column
    assert same(rp.steer_mlx(h1), ts.steer_mlx(h1, [0], "final"))
    h5 = (mx.random.normal((1, 5, 32)) * 40).astype(dt)        # the backend's final prefill call: last column only
    assert same(rp.steer_mlx(h5[:, -1:]), ts.steer_mlx(h5, [0], "final")[:, -1:])
    assert same(ts.steer_mlx(h5, [0], "final")[:, :-1], h5[:, :-1])


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_zero_nudge_bit_exact_and_push_changes(dtype):
    b = TT.tiny3(getattr(mx, dtype))
    v = np.random.default_rng(2).normal(size=32).astype(np.float32) * 3
    p = prompts(1)[0]
    e = eng(b, vecs={2: v})
    first = {}
    orig = e._sample

    def grab(rows, logits):
        first.setdefault("x", SM.host_np(logits.astype(mx.float32)))
        return orig(rows, logits)
    e._sample = grab
    out = {r["cfg"]: r for r in e.run([[spec("q", "none", p), spec("q", "zero", p, resid=(2, 0.0)),
                                         spec("q", "st", p, resid=(2, 1.0))]])["q"]}
    X = first["x"]
    assert np.array_equal(X[0], X[1]) and not np.array_equal(X[0], X[2])
    assert out["none"]["token_ids"] == out["zero"]["token_ids"]


def manual_greedy(b, ids, n, layer=None, iv=None):
    """Reference: MLXBackend._prefill_cache(ids[:-1]); the last prompt token with `iv` at `layer`; greedy decode."""
    cache = b._prefill_cache(list(ids[:-1]))
    out, x = [], int(ids[-1])
    for k in range(n):
        if k == 0 and iv is not None:
            b._control(layer).intervention = iv
        lg = SM.logits_of(b.lm(mx.array([[x]]), cache=cache))[:, -1, :]
        b._clear_controls()
        x = int(mx.argmax(lg, axis=-1).item())
        if x == TT.EOS:
            break
        out.append(x)
    return out


class AtFinal:
    positions = "generated"

    def __init__(self, iv):
        self.iv = iv

    def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
        return self.iv.steer_mlx(h, [0] * h.shape[0], "final")


def test_engine_push_equals_manual_answer_start_row_add():
    b = TT.tiny3()
    v = np.random.default_rng(3).normal(size=32).astype(np.float32) * 4
    for p in prompts(3, seed=4):
        ref = manual_greedy(b, p, 12, 1, AtFinal(TS.AnswerStartRowAdd({0: v}, 1.5, "generated")))
        unst = manual_greedy(b, p, 12)
        got = eng(b, vecs={1: v}).run([[spec("q", "st", p, cap=12, resid=(1, 1.5))]])["q"][0]["token_ids"]
        assert got == ref
        assert eng(b).run([[spec("q", "pl", p, cap=12)]])["q"][0]["token_ids"] == unst


def test_rng_keyed_by_question_not_group():
    b = TT.tiny3()
    ps = prompts(3, seed=5)
    alone = eng(b).run([[spec("q1", "x", ps[0], temp=0.7, cap=20, stream="nudge")]])["q1"][0]["token_ids"]
    rows = [spec("q1", "x", ps[0], temp=0.7, cap=20, stream="nudge")]
    rows[0] = M.RowSpec(**{**rows[0].__dict__, "group": "other-group"})
    mixed = eng(b).run([rows, [spec("q2", "y", ps[1], temp=0.7, cap=20)], [spec("q3", "z", ps[2], temp=0.7)]])
    assert mixed["other-group"][0]["token_ids"] == alone


@pytest.mark.parametrize("family", ["qwen3", "qwen3.5"])
def test_restart_equals_uninterrupted(family):
    b = TT.tiny3() if family == "qwen3" else TT.tiny35()
    D = 32 if family == "qwen3" else 64
    v = np.random.default_rng(6).normal(size=D).astype(np.float32) * 2
    ps = prompts(2, seed=7)
    groups = [[spec(f"q{i}", f"c{j}", p, temp=0.7 if j else 0.0, cap=14, resid=(1, 0.5 * j), pinned=True)
               for j in range(3)] for i, p in enumerate(ps)]
    ref = eng(b, family, vecs={1: v}).run(groups)
    e = eng(b, family, vecs={1: v}, kv_budget=1, fail_token_rows=1)
    got = e.run(groups)
    assert e.stats["restarts"] > 0 and e.stats["parks"] == 0
    for q in ref:
        for a, c in zip(ref[q], got[q]):
            assert a["token_ids"] == c["token_ids"] and a["cfg"] == c["cfg"]
            assert c["n_dec"] == c["n_gen"]                       # the final decode's own tokens


def test_restart_only_above_fail_line_and_unpinned_parking_unchanged():
    b = TT.tiny3()
    ps = prompts(3, seed=8)
    pinned = [[spec(f"q{i}", "c", p, cap=14, pinned=True)] for i, p in enumerate(ps)]
    e = eng(b, kv_budget=1, fail_token_rows=10 ** 8)          # over the budget, under the fail line: warn only
    ref = eng(b).run(pinned)
    got = e.run(pinned)
    assert e.stats["restarts"] == 0 and e.stats["budget_warn"] > 0
    assert all(ref[q][0]["token_ids"] == got[q][0]["token_ids"] for q in ref)
    unp = [[M.RowSpec(**{**spec(f"q{i}", f"c{i}", p, cap=14, temp=0.7, stream="on").__dict__, "group": "g"})
            for i, p in enumerate(ps)]]
    ref = eng(b).run(unp)
    e = eng(b, kv_budget=40, fail_token_rows=10 ** 8)
    got = e.run(unp)
    assert e.stats["restarts"] == 0 and e.stats["parks"] > 0
    assert [r["token_ids"] for r in ref["g"]] == [r["token_ids"] for r in got["g"]]


def test_restart_never_drops_the_longest_row():
    b = TT.tiny3()
    p = prompts(1, seed=9)[0]
    long_ = M.RowSpec(**{**spec("q", "long", p, cap=30, pinned=True).__dict__,
                         "tokens": p + [5] * 40, "n_prompt": len(p)})
    rows = [long_, spec("q", "s1", p, cap=10, pinned=True), spec("q", "s2", p, cap=10, pinned=True)]
    e = eng(b, kv_budget=1, fail_token_rows=1)
    seen = []
    orig = e._restart_spec

    def spy(r):
        seen.append(r.spec.meta["cfg"])
        return orig(r)
    e._restart_spec = spy
    out = e.run([rows])
    assert seen and "long" not in seen and len(out["q"]) == 3


def test_resid_at_last_matches_full_forward():
    b = TT.tiny3()
    p = prompts(1, seed=10)[0]
    got = SM.resid_at_last(b, p, [1, 3])
    store = {}
    for L in (1, 3):
        b._control(L).capture = {"store": store, "idx": L, "stop": False}
    b.lm(mx.array([p]))
    b._clear_controls()
    for L in (1, 3):
        np.testing.assert_allclose(got[L], np.array(store[L][0, -1].astype(mx.float32)), rtol=1e-4, atol=1e-4)


def test_bf16_to_numpy_regression():
    """np.array on an MLX bf16 array raises the PEP 3118 error (the qwen35_gdn rev 4 GPU-check crash); host_np widens
    to float32 exactly, and every host conversion in this stage goes through it."""
    x = (mx.random.normal((3, 5)) * 7).astype(mx.bfloat16)
    with pytest.raises((ValueError, TypeError, RuntimeError)) as ei:
        np.array(x)
    assert "PEP 3118" in str(ei.value) or "bfloat16" in str(ei.value)
    y = SM.host_np(x)
    assert y.dtype == np.float32 and np.array_equal(y, np.array(x.astype(mx.float32)))
    z = SM.host_np(mx.ones((2,), mx.float32))
    assert z.dtype == np.float32
    import inspect
    import sand_models as SG
    src = inspect.getsource(SG)
    for line in src.splitlines():                    # no raw np.array( on an MLX array in the stage's GPU checks
        s = line.strip()
        if s.startswith("#") or "np.array(" not in s:
            continue
        assert "astype(mx.float32)" in s or "host_np" in s, s


def test_growth_never_allocates_past_the_fail_line():
    """review rev 1 #2: rows sit just below a 256-slot step with rows x (c + 256) <= the fail line; decoding past the
    step must restart pinned rows BEFORE the growth (projected token-rows), so the allocation never passes the line,
    and the restarted rows still reproduce the uninterrupted tokens."""
    b = TT.tiny3()
    p = prompts(1, seed=11)[0]
    fill = (p * 40)[:250]
    rows = [M.RowSpec(**{**spec("q", f"c{j}", p, temp=0.7, cap=290, pinned=True).__dict__, "tokens": fill,
                         "n_prompt": len(p), "stream": f"s{j}"}) for j in range(4)]
    ref = eng(b).run([rows])
    e = eng(b, kv_budget=1500, fail_token_rows=2100)          # 4 x 512 = 2048 <= 2100 < 4 x 768
    got = e.run([rows])
    assert e.stats["restarts"] > 0
    assert e.stats["max_alloc_token_rows"] <= 2100, e.stats
    assert [r["token_ids"] for r in ref["q"]] == [r["token_ids"] for r in got["q"]]


@pytest.mark.parametrize("bug", [None, "rng_position", "nudge_not_reapplied"])
def test_restart_verdict_catches_real_restart_bugs(bug):
    """rev 5: restarted rows must equal the same rows decoded ALONE; a restart that shifts the keyed RNG position or
    drops the re-applied answer-start nudge fails sm_core.restart_verdict, the correct restart passes."""
    import sm_core as SC
    b = TT.tiny3()
    v = np.random.default_rng(12).normal(size=32).astype(np.float32) * 3
    ps = prompts(3, seed=13)
    rows = [[spec(f"q{i}", f"c{j}", p, temp=0.7, cap=40, resid=(1, 1.0 + j)) for j in range(3)]
            for i, p in enumerate(ps)]

    def tok(R):
        return {r["key"]: r["token_ids"] for g in R.values() for r in g}
    ref = tok(eng(b, vecs={1: v}).run(rows))
    solo = {}
    for g in rows:
        for r in g:
            solo.update(tok(eng(b, vecs={1: v}).run([[r]])))
    e = eng(b, vecs={1: v}, kv_budget=1, fail_token_rows=2)
    orig = e._restart_spec

    def buggy(r):
        s = orig(r)
        if bug == "rng_position":               # the re-entered row samples at shifted key positions
            import dataclasses
            return dataclasses.replace(s, tokens=list(s.tokens), resume=dict(n_dec=0, push_k=0, n_forced=0),
                                       stream=s.stream + "+1")
        if bug == "nudge_not_reapplied":        # push_k carried over: the answer-start nudge is skipped
            import dataclasses
            return dataclasses.replace(s, resume=dict(n_dec=0, push_k=1, n_forced=0))
        return s
    e._restart_spec = buggy
    got = tok(e.run(rows))
    rv = SC.restart_verdict(got, solo, ref, e.restart_log, greedy=False)
    assert e.stats["restarts"] > 0 and rv["restarted"] > 0
    if bug is None:
        assert rv["ok"] and rv["restarted_exact_vs_alone"] == 1.0, rv
    else:
        assert not rv["ok"] and rv["restarted_exact_vs_alone"] < 1.0, rv


@pytest.mark.parametrize("family", ["qwen3", "qwen3.5"])
def test_quantized_8bit_hooks_push_and_capture(family):
    """rev 10: on an 8-bit quantized model (QuantizedLinear / QuantizedEmbedding, as the MLX 8-bit checkpoints) the
    decoder-layer hooks still see the bf16 residual stream: zero nudge == unsteered bit-exact, the engine's push ==
    think_steer.AnswerStartRowAdd in the same manual forward, the push changes tokens, and the capture works."""
    import mlx.nn as nn
    b = TT.quantize8(TT.tiny3w(mx.bfloat16) if family == "qwen3" else TT.tiny35(mx.bfloat16))
    assert any(isinstance(m, nn.QuantizedLinear) for _, m in b.lm.named_modules())
    D = 64
    v = np.random.default_rng(14).normal(size=D).astype(np.float32) * 4
    p = prompts(1, seed=15)[0]
    seen = {}
    b._control(1).capture = {"store": seen, "idx": 1, "stop": False}
    b.lm(mx.array([p]))
    b._clear_controls()
    assert seen[1].dtype == mx.bfloat16                       # the residual stream stays bf16
    e = eng(b, family, vecs={1: v})
    first = {}
    orig = e._sample

    def grab(rows, logits):
        first.setdefault("x", SM.host_np(logits.astype(mx.float32)))
        return orig(rows, logits)
    e._sample = grab
    out = {r["cfg"]: r for r in e.run([[spec("q", "none", p), spec("q", "zero", p, resid=(1, 0.0)),
                                         spec("q", "st", p, resid=(1, 1.0))]])["q"]}
    X = first["x"]
    assert np.array_equal(X[0], X[1]) and not np.array_equal(X[0], X[2])
    assert out["none"]["token_ids"] == out["zero"]["token_ids"]
    h = SM.resid_at_last(b, p, [1, 2])
    assert h[1].shape == (D,) and np.isfinite(h[1]).all()
    if family == "qwen3":
        ref = manual_greedy(b, p, 8, 1, AtFinal(TS.AnswerStartRowAdd({0: v}, 1.0, "generated")))
        got = eng(b, vecs={1: v}).run([[spec("q", "st", p, cap=8, resid=(1, 1.0))]])["q"][0]["token_ids"]
        assert got == ref

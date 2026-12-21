"""CPU tests of scripts/branch_compare/bc_mlx.py on a tiny random-weight mlx_vlm Qwen3 (no real model, no GPU: MLX's
default device is set to CPU). Fork / clone / rewind exactness, per-row RNG independence of the batch, the sampler vs
mlx_vlm's own top-p / top-k / categorical, zero nudge == no nudge, K=1 == plain decode, the push arithmetic, the
loop gate, the stop / cap rules and the controllers."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for _p in ("branch_compare", "think_followups", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", _p))
sys.path.insert(0, os.path.join(ROOT, "src"))

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import bc_core as B    # noqa: E402
import bc_mlx as M     # noqa: E402

D, NL, FF, V = 32, 4, 48, 64
DIGITS = {i: str(i - 1).encode() for i in range(1, 11)}      # ids 1..10 -> "0".."9"
EXTRA = {11: b"=", 12: b" ", 13: b"\n", 14: b"+", 15: b"x"}


def piece(t):
    t = int(t)
    if t in DIGITS:
        return DIGITS[t]
    if t in EXTRA:
        return EXTRA[t]
    return b"a"


class Tok:
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return b"".join(piece(i) for i in ids).decode()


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


def rec_fn(live):
    return dict(key=live.spec.key, branch=live.spec.branch, token_ids=list(live.gen), n_gen=len(live.gen),
                finish_reason=live.finish, pred=None, correct=False, loop=live.finish == "loop_gate",
                cap_hit=live.finish in ("length", "loop_gate"), n_new=len(live.gen) - (len(live.spec.tokens) -
                                                                                       live.spec.n_prompt))


def engine(b, vec=None, layer=2, seed=7, stop_ids=(63,), **kw):
    return M.Engine(b, piece, stop_ids=list(stop_ids), seed=seed, make_rec=rec_fn, push_layer=layer, push_vec=vec, **kw)


def spec(g, br, prompt, temp=0.7, cap=24, stream=None, forced=(), push=None, gate=None):
    return M.RowSpec(key=f"{g}|{br}", group=g, branch=br, tokens=list(prompt) + list(forced), n_prompt=len(prompt),
                     stream=stream or f"b{br}", temp=temp, top_p=0.8, top_k=20, cap=cap, push=push, gate=gate)


def prompts(n=3, seed=0, lo=5, hi=12):
    rng = np.random.default_rng(seed)
    return [[int(x) for x in rng.integers(1, 62, size=int(rng.integers(lo, hi)))] for _ in range(n)]


def full_greedy(b, seq, n):
    """Reference: greedy by repeated no-cache full forwards."""
    seq = list(seq)
    out = []
    for _ in range(n):
        o = b.lm(mx.array([seq]))
        t = int(mx.argmax((o.logits if hasattr(o, "logits") else o)[0, -1]).item())
        if t == 63:
            break
        out.append(t)
        seq.append(t)
    return out


# ---------------------------------------------------------------------------------------------------- sampler
def test_sampler_matches_mlx_vlm_composition():
    from mlx_vlm.sample_utils import apply_top_k, apply_top_p
    rng = np.random.default_rng(0)
    for dt in (mx.float32, mx.bfloat16):
        logits = mx.array(rng.normal(size=(4, 200)).astype(np.float32) * 3).astype(dt)
        temps, tps, seeds = [0.7, 0.6, 0.7, 1.0], [0.8, 0.95, 1.0, 0.8], [11, 22, 33, 44]
        got = M.sample_rows(mx, logits, temps, tps, 20, seeds).tolist()
        for i in range(4):
            lp = logits[i:i + 1] - mx.logsumexp(logits[i:i + 1], axis=-1, keepdims=True)
            if 0 < tps[i] < 1:
                lp = apply_top_p(lp, tps[i])
            lp = apply_top_k(lp, 20)
            ref = mx.random.categorical(lp[0] * (1 / temps[i]), key=mx.random.key(seeds[i])).item()
            assert got[i] == ref
    g = M.sample_rows(mx, logits, [0, 0, 0, 0], tps, 20, seeds).tolist()
    assert g == mx.argmax(logits, axis=-1).tolist()


def test_top_p_rows_equals_apply_top_p():
    from mlx_vlm.sample_utils import apply_top_p
    rng = np.random.default_rng(1)
    lp = mx.array(rng.normal(size=(3, 100)).astype(np.float32))
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    ps = [0.8, 0.95, 0.5]
    got = M.top_p_rows(mx, lp, mx.array(np.asarray(ps, np.float32))[:, None])
    for i, p in enumerate(ps):
        assert np.array_equal(np.array(got[i]), np.array(apply_top_p(lp[i:i + 1], p)[0]))


# ---------------------------------------------------------------------------------------------------- decode
def test_k1_greedy_equals_full_recompute():
    b = tiny()
    P = prompts(3)
    e = engine(b)
    out = e.run([[spec(f"q{i}", 0, p, temp=0.0, cap=20)] for i, p in enumerate(P)])
    for i, p in enumerate(P):
        assert out[f"q{i}"][0]["token_ids"] == full_greedy(b, p, 20)


def test_fork_rows_identical_and_equal_fresh_prefill():
    b = tiny()
    P = prompts(2, seed=3)
    e = engine(b)
    out = e.run([[spec(f"q{i}", k, p, temp=0.0, cap=16, stream="s") for k in range(3)] for i, p in enumerate(P)])
    fresh = engine(b).run([[spec(f"q{i}", 0, p, temp=0.0, cap=16)] for i, p in enumerate(P)])
    for i in range(2):
        t = [r["token_ids"] for r in out[f"q{i}"]]
        assert t[0] == t[1] == t[2] == fresh[f"q{i}"][0]["token_ids"]
    assert e.stats["prefill_tokens"] == sum(len(p) - 1 for p in P)      # prompt KV computed ONCE per question


def test_branches_differ_and_rng_is_batch_independent():
    """Same stream -> same tokens whatever else shares the batch (fp32 CPU); different streams diverge."""
    b = tiny()
    P = prompts(3, seed=5)
    big = engine(b).run([[spec(f"q{i}", k, p, cap=24) for k in range(3)] for i, p in enumerate(P)])
    alone = engine(b).run([[spec("q1", 1, P[1], cap=24)]])
    assert alone["q1"][0]["token_ids"] == big["q1"][1]["token_ids"]
    assert len({tuple(r["token_ids"]) for r in big["q0"]}) > 1


def test_rewind_continuation_reproduces_branch_same_stream():
    """Re-prefill prompt + prefix[:e] with the branch's own stream == the original continuation (no push)."""
    b = tiny()
    p = prompts(1, seed=9)[0]
    orig = engine(b).run([[spec("q", 0, p, cap=30)]])["q"][0]["token_ids"]
    for e in (0, 5, 17):
        if e > len(orig):
            continue
        cont = engine(b).run([[spec("q", 0, p, cap=30, forced=orig[:e])]])["q"][0]["token_ids"]
        assert cont == orig


def test_zero_nudge_equals_no_nudge_and_push_changes_tokens():
    b = tiny()
    p = prompts(1, seed=2)[0]
    v = np.random.default_rng(0).normal(size=D).astype(np.float32) * 5
    none = engine(b, vec=v).run([[spec("q", 0, p, temp=0.0, cap=20)]])["q"][0]["token_ids"]
    zero = engine(b, vec=v).run([[spec("q", 0, p, temp=0.0, cap=20, push=(0.0, 20.0))]])["q"][0]["token_ids"]
    nov = engine(b).run([[spec("q", 0, p, temp=0.0, cap=20)]])["q"][0]["token_ids"]
    assert none == zero == nov
    pushed = engine(b, vec=v * 20).run([[spec("q", 0, p, temp=0.0, cap=20, push=(1.0, 50.0))]])["q"][0]["token_ids"]
    assert pushed != none


def test_push_arithmetic_matches_fadingadd():
    """RowPush at weight w == FadingAdd's (v * alpha * w).astype(dtype) added to h (fu_mlx.FadingAdd._vec)."""
    import fu_mlx as FM
    v = np.random.default_rng(1).normal(size=D).astype(np.float32)
    h = mx.array(np.random.default_rng(2).normal(size=(3, 1, D)).astype(np.float32)).astype(mx.bfloat16)
    rp = M.RowPush(v)
    rp.W = np.array([1.0, 0.0, 0.35])
    got = rp.steer_mlx(h)
    fa = FM.FadingAdd(v, 1.0, "generated", decay=20.0)
    for i, w in enumerate([1.0, 0.0, 0.35]):
        ref = h[i] + fa._vec(w, h.dtype) if w else h[i]
        assert np.array_equal(np.array(got[i].astype(mx.float32)), np.array(ref.astype(mx.float32)))


def test_fade_weights_follow_positions():
    seen = []

    class Rec(M.RowPush):
        def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
            if self.W is not None:
                seen.append(list(self.W))
            return h
    b = tiny()
    p = prompts(1)[0]
    e = engine(b, vec=np.ones(D, np.float32))
    e.push = Rec(np.ones(D, np.float32))
    e.run([[spec("q", 0, p, temp=0.0, cap=6, push=(2.0, 4.0))]])
    assert [s[0] for s in seen[:5]] == [2.0, 1.5, 1.0, 0.5, 0.0]


def test_cap_stop_and_gate():
    b = tiny()
    p = prompts(1)[0]
    r = engine(b).run([[spec("q", 0, p, temp=0.0, cap=7)]])["q"][0]
    assert r["n_gen"] <= 7 and (r["finish_reason"] in ("length", "stop"))
    # a gate that always flags at token 5 (n=1, min_repeats 1 is refused by loop_gate.gate_spec; here the raw rule)
    e = engine(b)
    orig = B.gate_flag
    B.gate_flag = lambda ids, at, n, m: True
    try:
        r = e.run([[spec("q", 0, p, temp=0.0, cap=50, gate=(5, 20, 3))]])["q"][0]
    finally:
        B.gate_flag = orig
    assert r["finish_reason"] in ("loop_gate", "stop") and r["n_gen"] <= 5


def test_refill_many_groups_small_batch():
    b = tiny()
    P = prompts(7, seed=4)
    ref = engine(b).run([[spec(f"q{i}", k, p, cap=12) for k in range(2)] for i, p in enumerate(P)])
    small = engine(b, max_rows=4, admit_rows=4).run([[spec(f"q{i}", k, p, cap=12) for k in range(2)]
                                                     for i, p in enumerate(P)])
    for g in ref:
        assert [r["token_ids"] for r in ref[g]] == [r["token_ids"] for r in small[g]]


def test_clone_is_exact_copy_and_keeps_own_stream():
    b = tiny()
    P = prompts(1, seed=6)

    state = {"done": False}

    def ctl(gid, rows, now):
        if now == 6 and not state["done"]:
            state["done"] = True
            state["src"] = list(rows[0].gen)
            return [("clone", 1, 0)]
        return []
    e = engine(b)
    out = e.run([[spec("q", k, P[0], cap=20) for k in range(2)]], controller=ctl)
    r0, r1 = out["q"]
    assert r1["token_ids"][:6] == state["src"] == r0["token_ids"][:6]
    # after the clone: branch 1 continues with ITS stream from position 6 -> equals a re-prefill of src's prefix
    ref = engine(b).run([[spec("q", 1, P[0], cap=20, forced=state["src"])]])["q"][0]
    assert ref["token_ids"] == r1["token_ids"]
    assert e.stats["clones"] == 1


def test_clone_kv_bitwise():
    """After a clone the two rows produce bitwise identical logits for the same input token."""
    from mlx_vlm.generate.ar import _make_cache
    b = tiny(mx.bfloat16)
    P = prompts(2, seed=8, lo=6, hi=7)
    L = max(len(p) for p in P)
    pad = [L - len(p) for p in P]
    x = np.zeros((2, L), np.int32)
    for i, p in enumerate(P):
        x[i, pad[i]:] = p
    c = _make_cache(b.lm, pad)
    b.lm(mx.array(x), cache=c)
    for cc in c:
        cc.filter(mx.array([0, 0], dtype=mx.int32))
    o = b.lm(mx.array([[5], [5]]), cache=c).logits
    assert np.array_equal(np.array(o[0].astype(mx.float32)), np.array(o[1].astype(mx.float32)))


def test_prune_free_controller_stop_and_d_controller():
    b = tiny()
    P = prompts(1, seed=11)
    piece_ = piece
    cmp = B.parse_cmp("contain-eq-100")
    dc = M.DController("d2", cmp, piece_, rec_fn)
    rows = [spec("q", 0, P[0], cap=15), spec("q", 1, P[0], cap=15, stream="n"), spec("q", 2, P[0], cap=40, stream="o")]
    out = engine(b).run([rows], controller=dc)
    assert "q" in dc.decided
    rec = out["q"]
    if dc.decided["q"]["kind"] == "agree":
        assert rec[2]["finish_reason"] in ("stopped", "stop", "length")
        assert rec[2]["n_gen"] <= max(rec[0]["n_gen"], rec[1]["n_gen"]) + 1


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_k1_greedy_equals_existing_generator(dtype, monkeypatch):
    """Parity 1 on CPU: the branch decoder at K = 1, temperature 0 == steering.backends.mlx_backend.MLXBackend.generate
    (mlx_vlm BatchGenerator) token for token, same rows in one batch. (Sampled runs cannot be token-identical: see
    README "GPU check 1".)"""
    import contextlib
    from mlx_vlm.generate import ar
    from mlx_vlm.utils import StoppingCriteria
    from steering.backends.base import SamplingConfig
    monkeypatch.setattr(ar, "wired_limit", lambda *a, **k: contextlib.nullcontext())   # Metal-only memory wiring
    b = tiny(getattr(mx, dtype))

    class PT(Tok):
        eos_token_id = 63

        def convert_tokens_to_ids(self, x):
            return x
    pt = PT()
    pt.stopping_criteria = StoppingCriteria([63], pt)
    b.processor = type("Proc", (), {})()
    b.processor.tokenizer = pt
    b.tokenizer = pt
    b.model, b.prefill_batch_size, b.completion_batch_size, b.prefill_step_size = b.lm, 8, 8, None
    b.stop_tokens, b.model_id, b.enable_thinking = {63}, "tiny", False
    b.chat_tokens = lambda c: c
    b._prompt_kwargs = lambda ids: {"inputs_embeds": b.lm.model.embed_tokens(mx.array([ids]))}
    P = prompts(6, seed=1, lo=5, hi=14)
    outs = b.generate(P, SamplingConfig(temperature=0.0, top_p=1.0, top_k=0, max_new_tokens=30, seed=1),
                      show_progress=False)
    mine = engine(b).run([[spec(f"q{i}", 0, p, temp=0.0, cap=30)] for i, p in enumerate(P)])
    for i, o in enumerate(outs):
        assert list(o.token_ids) == mine[f"q{i}"][0]["token_ids"]


def test_parking_under_kv_budget_keeps_tokens_push_and_cost():
    """A tiny KV budget forces rows out of the batch and back in (re-prefilled): tokens, the fade push offset and the
    decoded-token count are those of the unparked run (fp32 CPU)."""
    b = tiny()
    v = np.random.default_rng(3).normal(size=D).astype(np.float32) * 4
    P = prompts(4, seed=12, lo=5, hi=9)
    grp = [[spec(f"q{i}", k, p, cap=300, push=(1.0, 30.0) if k == 0 else None) for k in range(2)]
           for i, p in enumerate(P)]
    ref = engine(b, vec=v, stop_ids=(999,)).run(grp)
    e = engine(b, vec=v, kv_budget=4 * 256, admit_margin=0, stop_ids=(999,))
    got = e.run(grp)
    assert e.stats["parks"] > 0
    for g in ref:
        assert [r["token_ids"] for r in ref[g]] == [r["token_ids"] for r in got[g]]


def test_lockstep_groups_park_as_a_group_and_match_unparked():
    """Review S2: lockstep (c) groups are parked WHOLE (never row by row) when over budget, and the result equals the
    unparked run (fp32 CPU)."""
    b = tiny()
    P = prompts(4, seed=13)
    cmp = B.parse_cmp("contain-eq-3")
    grp = [[spec(f"q{i}", k, p, cap=300) for k in range(3)] for i, p in enumerate(P)]
    ref = engine(b, stop_ids=(999,)).run(grp, controller=M.MajorityController(cmp, rec_fn))
    e = engine(b, kv_budget=6 * 256, admit_margin=0, fail_token_rows=10 ** 9, stop_ids=(999,))
    got = e.run(grp, controller=M.MajorityController(cmp, rec_fn))
    assert e.stats["group_parks"] > 0
    for g in ref:
        assert [r["token_ids"] for r in ref[g]] == [r["token_ids"] for r in got[g]]


def test_unparkable_over_budget_fails_loudly():
    """One lockstep group alone above fail_factor x budget -> BC_MEM_FAIL (no silent growth)."""
    b = tiny()
    P = prompts(1, seed=14)
    e = engine(b, kv_budget=256, admit_margin=0)
    with pytest.raises(RuntimeError, match="BC_MEM_FAIL"):
        e.run([[spec("q", k, P[0], cap=60) for k in range(3)]],
              controller=M.MajorityController(B.parse_cmp("contain-eq-3"), rec_fn))


def test_budget_counts_allocated_capacity():
    """Review S1: the budget uses BatchKVCache's allocated slots (256-token steps), not the logical length."""
    b = tiny()
    P = prompts(2, seed=15)
    e = engine(b, kv_budget=2 * 256, admit_margin=0)
    e.run([[spec(f"q{i}", 0, p, cap=20)] for i, p in enumerate(P)])
    assert e.stats["max_token_rows"] % 256 == 0 and e.stats["max_token_rows"] >= 256



def test_clone_revives_finished_pre_row_with_its_own_spec_and_stream():
    """Review MUST-FIX 1: a finished pre row (real spec attached) brought back by a clone decodes with its own
    sampling / cap and its own stream (not h = 0), continuing src's prefix."""
    import dataclasses
    b = tiny()
    p = prompts(1, seed=21)[0]
    done = engine(b).run([[spec("q", 1, p, cap=6)]])["q"][0]
    pre = dataclasses.replace(spec("q", 1, p, cap=30), pre=dict(done, n_dec=0))
    state = {}

    def ctl(gid, rows, now):
        if now == 8 and "x" not in state:
            state["x"] = list(rows[0].gen)
            return [("clone", 1, 0)]
        return []
    e = engine(b)
    out = e.run([[spec("q", 0, p, cap=30), pre]], controller=ctl)
    r1 = out["q"][1]
    assert r1["token_ids"][:8] == state["x"]
    ref = engine(b).run([[spec("q", 1, p, cap=30, forced=state["x"])]])["q"][0]
    assert r1["token_ids"] == ref["token_ids"]          # its own stream b1 from position 8, cap 30



def test_clone_from_finished_source_rebuilds_text():
    """Review rev 3 M1 / audit SF1 (discriminating: a piece with a DISTINCT char per id, so different tokens give
    different text; fails with the fix reverted): after a clone from a FINISHED source, the destination's text (what
    the controller's views read) equals the source's, over several prompts."""
    distinct = lambda t: chr(48 + int(t) % 64).encode()
    b = tiny()
    res = []
    for sd in range(5):
        p = prompts(1, seed=31 + sd)[0]
        seen = {}

        def ctl(gid, rows, now):
            if rows[0].finish is not None and rows[1].finish is None and "x" not in seen:
                seen["x"] = 1
                return [("clone", 1, 0)]
            if "x" in seen and "v" not in seen and rows[1].finish is not None:   # row 2 still runs -> called again
                seen["v"] = (rows[0].text.text == rows[1].text.text,
                             rows[1].text.text == b"".join(distinct(t) for t in rows[1].gen).decode())
            return []
        M.Engine(b, distinct, [999], 7, rec_fn).run([[spec("q", 0, p, cap=5), spec("q", 1, p, cap=40),
                                                     spec("q", 2, p, cap=40)]], controller=ctl)
        res.append(seen.get("v"))
    assert res == [(True, True)] * 5


def test_controller_called_once_per_lockstep_state():
    """Review rev 3 S1: admissions of other groups do not re-call a group's controller at the same state."""
    b = tiny()
    P = prompts(6, seed=32)
    calls = []

    def ctl(gid, rows, now):
        calls.append((gid, tuple((k, len(r.gen), r.finish) for k, r in sorted(rows.items()))))
        return []
    engine(b, admit_rows=2, max_rows=4).run([[spec(f"q{i}", k, p, cap=20) for k in range(2)]
                                             for i, p in enumerate(P)], controller=ctl)
    assert len(calls) == len(set(calls)) and len(calls) > 10


def test_fail_line_is_absolute():
    e = M.Engine(tiny(), piece, [63], 1, rec_fn, kv_budget=1000, fail_token_rows=52000)
    assert e.fail_tr == 52000
    assert M.Engine(tiny(), piece, [63], 1, rec_fn, kv_budget=1000).fail_tr == 1300

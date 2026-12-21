"""answer_start position mode on a tiny random-weight mlx_vlm Llama on MLX's CPU device, through the REAL
MLXBackend.generate (BatchGenerator, phases chunk / final / decode, per-layer controls, down_proj taps) and a stepwise
phase-tagged forward (te_answer_start.step_logits). Edit kinds: LP (te_mlx.LPDelta), ridge 'down' factors, ridge
'resid' dense, multi-layer rank-1 'down' (the J-lens LP's layout). Checks:
  * mode "generated" == the original stages' objects (think_edit.gen_arm / ridge_edit.steering_for), token-identical;
  * m = 0 at the answer start == nosteer, token-identical;
  * the answer-start first token == the every-position first token (real generate, max_new_tokens 1);
  * logits: answer start == every position at index 0 (bit-exact); afterwards the answer-start run == a no-cache
    teacher-forced forward with the edit at the answer-start position ONLY (float32 allclose), i.e. it differs from
    every-position only through the edit's absence; last-layer edits: later logits == nosteer's, bit-exact;
  * step_logits reproduces the real generate path (greedy tokens == argmax chain);
  * a constant vector: AnswerStartEdit(ConstDelta) == fu_mlx.AnswerStartAdd == think_steer.AnswerStartRowAdd.
No real weights."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_UP2 = os.environ["SAND_TEST_ROOT"]
_APPLIED = os.path.exists(os.path.join(_UP2, "scripts", "think", "think_steer.py"))
TREE = os.environ.get("ASE_TREE", _UP2 if os.path.exists(os.path.join(_UP2, "scripts", "think_edit",
                                                                        "answer_start_edits.py"))
                      else os.path.join(os.path.dirname(HERE), "tree"))
ROOT = os.environ.get("ASE_REPO", _UP2 if _APPLIED else os.environ["SAND_TEST_ROOT"])
for p in (os.path.join(ROOT, "scripts", "think"), os.path.join(ROOT, "scripts", "think_followups"),
          os.path.join(ROOT, "scripts", "think_edit"), os.path.join(TREE, "scripts", "think_edit")):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

import te_answer_start as A    # noqa: E402
import te_mlx as M             # noqa: E402
import te_onpolicy_mlx as OM   # noqa: E402
import think_steer as TS       # noqa: E402
import ridge_edit as RE        # noqa: E402
import fu_mlx as FM            # noqa: E402
import te_stack as SK          # noqa: E402

NL, H, F, BOS, EOS = 4, 32, 64, 2, 1


class Tok:
    pad_token_id, eos_token_id = 0, EOS

    def encode(self, text, add_special_tokens=True):
        return ([BOS] if add_special_tokens else []) + [ord(c) if 10 <= ord(c) < 128 else 63 for c in text]

    def decode(self, toks, skip_special_tokens=True):
        return "".join(chr(t) for t in toks if t >= 10)


def _backend(dtype):
    import contextlib
    from mlx_vlm.generate import ar
    from mlx_vlm.models.llama import Model, ModelConfig
    from mlx_vlm.utils import StoppingCriteria
    from steering.backends import mlx_backend as MB
    ar.wired_limit = lambda *a, **k: contextlib.nullcontext()    # it sets a Metal limit; these tests are CPU-only
    MB._install_row_tracking()
    mx.random.seed(0)
    model = Model(ModelConfig(model_type="llama", hidden_size=H, num_hidden_layers=NL, intermediate_size=F,
                              num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=128, num_key_value_heads=2))
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    x = object.__new__(MB.MLXBackend)
    x.enable_thinking, x.mx, x.model_id, x.model = False, mx, "tiny", model
    x.lm, x.layers = MB._find_layers(model)
    x.num_layers, x.hidden_size, x._controls, x.segment_log = NL, H, {}, []
    x.prefill_batch_size, x.completion_batch_size, x.prefill_step_size = 2, 4, None
    x.tokenizer = x.processor = Tok()
    x.tokenizer.stopping_criteria = StoppingCriteria([EOS], x.tokenizer)
    x.stop_tokens = {EOS}
    x.chat_tokens = lambda msgs, add_generation_prompt=True: x.tokenizer.encode(msgs[-1]["content"])
    return x


@pytest.fixture(scope="module")
def b():
    return _backend(mx.bfloat16)


@pytest.fixture(scope="module")
def b32():
    return _backend(mx.float32)


PROMPTS = ["compute two plus three", "a longer question about the number of apples", "x", "what is 7 times 8?"]


def gen(b, sts=None, taps=(), n=16, prompts=PROMPTS, temperature=0.7):
    from steering.backends.base import SamplingConfig
    smp = SamplingConfig(temperature=temperature, top_p=0.8, top_k=20, max_new_tokens=n, seed=3)
    with SK.installed(b, taps):
        outs = b.generate([[dict(role="user", content=p)] for p in prompts], smp, steering=sts or None,
                          row_keys=list(range(len(prompts))), show_progress=False)
    return [list(o.token_ids) for o in outs]


def edits(rng, big=1.0):
    """One edit of each stored kind (tiny dims), name / key fields as the stores' rows."""
    U = np.linalg.qr(rng.normal(size=(H, 3)))[0].astype(np.float32)
    out = dict(
        lp=dict(kind="lp", name="lp_t", layer=NL - 1, u=rng.normal(size=H).astype(np.float32),
                v=(rng.normal(size=F) * 0.5).astype(np.float32), scale=3.0 * big),
        down=dict(kind="ridge", name="d_t", key="down", strength=4.0 * big, k=3, lam=0.2,
                  edits={NL - 1: dict(kind="factors", U=U, V=(rng.normal(size=(F, 3)) * 0.5).astype(np.float32))}),
        resid=dict(kind="ridge", name="r_t", key="resid", strength=4.0 * big, k="full", lam=0.2,
                   edits={NL - 1: dict(kind="dense", W=(rng.normal(size=(H, H)) * 0.3).astype(np.float32))}),
        multi=dict(kind="ridge", name="j_t", key="down", strength=2.0 * big, k=4, lam=None,
                   edits={l: OM.lp_edit(rng.normal(size=H).astype(np.float32),
                                        (rng.normal(size=F) * 0.5).astype(np.float32)) for l in (1, 2)}))
    return out


def original(e):
    from steering.interventions import Steering
    if e["kind"] == "lp":
        prov = M.LPDelta(e["u"], e["v"], e["scale"])                  # think_edit.gen_arm's objects
        return [Steering(e["layer"], M.GenEdit(provider=prov, positions="generated"))], [(e["layer"], prov.tap)]
    provs, sts = RE.steering_for(e)                                  # ridge_edit.ridge_gen's objects
    return sts, [(l, p.tap) for l, p in provs.items() if p.needs_tap]


def test_generated_mode_is_the_original_objects(b):
    for k, e in edits(np.random.default_rng(0)).items():
        g0 = gen(b)
        g_orig = gen(b, *original(e))
        assert g_orig != g0, k                                       # the test can see the edit
        assert gen(b, *A.steering_parts(A.scaled(e, 1.0), "generated")) == g_orig, k
        assert gen(b, *A.steering_parts(e, "generated")) == g_orig, k


def test_m0_answer_start_is_nosteer_and_m_moves(b):
    g0 = gen(b)
    for k, e in edits(np.random.default_rng(1), big=4.0).items():
        assert gen(b, *A.steering_parts(A.scaled(e, 0.0), "answer_start")) == g0, k
        assert gen(b, *A.steering_parts(A.scaled(e, 0.0), "generated")) == g0, k
        assert gen(b, *A.steering_parts(A.scaled(e, 8.0), "answer_start")) != g0, k
    # taps are removed after every call
    assert not any(M.down_proj(b, l).__dict__.get("_te_taps") for l in range(NL))


def test_first_token_equals_every_position_and_later_differs(b):
    for k, e in edits(np.random.default_rng(2), big=4.0).items():
        a1 = gen(b, *A.steering_parts(e, "answer_start"), n=1)
        g1 = gen(b, *A.steering_parts(e, "generated"), n=1)
        assert a1 == g1, k
        assert gen(b, *A.steering_parts(e, "answer_start")) != gen(b, *A.steering_parts(e, "generated")), k


def test_scaled_multiplies_the_fitted_push():
    e = edits(np.random.default_rng(3))
    assert A.scaled(e["lp"], 1.0)["scale"] == e["lp"]["scale"] and A.scaled(e["lp"], 4.0)["scale"] == 12.0
    assert A.scaled(e["down"], 8.0)["strength"] == 32.0 and A.scaled(e["multi"], 2.0)["strength"] == 4.0
    assert A.scaled(e["resid"], 0.0)["strength"] == 0.0 and A.scaled(e["lp"], 2.0)["mult"] == 2.0
    assert e["lp"]["scale"] == 3.0                                    # the stored row is not modified


def _tf_ref(b, prompt, cont, e):
    """No-cache full forward of prompt + cont with the edit ONLY at the answer-start position (te_mlx.MaskedEdit with a
    one-position mask): logits at the answer start and after each continuation token."""
    from steering.backends import mlx_backend as MB
    seq = list(prompt) + list(cont)
    st = len(prompt) - 1
    mask = mx.array(np.arange(len(seq))[None, :] == st)
    sts, taps = A.steering_parts(e, "answer_start")
    b._clear_controls()
    try:
        for s in sts:
            b._control(s.layer).intervention = M.MaskedEdit(provider=s.intervention.provider, mask=mask)
        with SK.installed(b, taps):
            MB._CURRENT_PHASE = None
            o = b.lm(mx.array([seq]))
            lg = (o.logits if hasattr(o, "logits") else o)[0, st:].astype(mx.float32)
            mx.eval(lg)
            return np.array(lg)
    finally:
        b._clear_controls()


def test_logits_answer_start_vs_every_position_and_reference(b32):
    rng = np.random.default_rng(4)
    E = edits(rng, big=4.0)
    for k, e in E.items():
        for n_p in (1, 6, 13):
            prompt = [BOS] + [int(x) for x in rng.integers(10, 120, size=n_p)]
            cont = [int(x) for x in rng.integers(10, 120, size=7)]
            la = A.step_logits(b32, prompt, cont, *A.steering_parts(e, "answer_start"))
            lg = A.step_logits(b32, prompt, cont, *A.steering_parts(e, "generated"))
            lb = A.step_logits(b32, prompt, cont)
            assert la.shape == (len(cont) + 1, 128)
            assert np.array_equal(la[0], lg[0]), k                     # same prefill, same push at the answer start
            assert not np.array_equal(la[0], lb[0]), k                 # the edit moves the first-token logits
            assert not np.allclose(la[1:], lg[1:], atol=1e-4), k       # later: the every-position push is absent
            ref = _tf_ref(b32, prompt, cont, e)
            assert np.allclose(la, ref, atol=2e-4), (k, np.abs(la - ref).max())
            assert np.array_equal(ref, A.tf_logits(b32, prompt, cont, e)), k      # gpu_check g2's reference
            if A.edit_layers(e) != [NL - 1]:                           # g2's required check for multi-layer edits
                assert np.abs(la[1:] - ref[1:]).max() < np.abs(lg[1:] - ref[1:]).max(), k
            if A.edit_layers(e) == [NL - 1]:                           # last-layer edit: only token 0 can change
                assert np.array_equal(la[1:], lb[1:]), k
            else:
                assert not np.allclose(la[1:], lb[1:], atol=1e-4), k  # through the KV cache of later layers
    assert not any(M.down_proj(b32, l).__dict__.get("_te_taps") for l in range(NL))


def test_step_logits_reproduces_real_generate(b32):
    """Greedy real generate (one row, float32) == the argmax chain of step_logits fed its own tokens."""
    E = edits(np.random.default_rng(5), big=4.0)
    for k in ("lp", "multi"):
        for mode in ("answer_start", "generated"):
            sts, taps = A.steering_parts(E[k], mode)
            toks = gen(b32, sts, taps, n=10, prompts=[PROMPTS[1]], temperature=0.0)[0]
            prompt = b32.chat_tokens([dict(role="user", content=PROMPTS[1])])
            lg = A.step_logits(b32, prompt, toks[:-1], *A.steering_parts(E[k], mode))
            assert [int(x) for x in lg.argmax(-1)] == toks, (k, mode)


def test_constant_vector_parity_with_think_steer_answer_start(b):
    from steering.interventions import Steering
    rng = np.random.default_rng(6)
    v = (rng.normal(size=H) * 3).astype(np.float32)
    for layer in (1, NL - 1):
        g_mine = gen(b, [Steering(layer, A.AnswerStartEdit(provider=M.ConstDelta(v, 1.5), positions="generated"))])
        g_fu = gen(b, [Steering(layer, FM.AnswerStartAdd(v, 1.5, "generated"))])
        g_ts = gen(b, [Steering(layer, TS.AnswerStartRowAdd({i: v for i in range(len(PROMPTS))}, 1.5, "generated"))])
        assert g_mine == g_fu == g_ts
        assert g_mine != gen(b)


def test_span_is_think_steer_answer_start_span():
    iv = A.AnswerStartEdit(provider=None)
    ref = FM.AnswerStartAdd(np.zeros(H, np.float32), 1.0, "generated")
    ts = TS.AnswerStartRowAdd({}, 1.0, "generated")
    for n in (1, 2, 7):
        for ph in ("chunk", "final", "decode", None):
            assert iv.span(n, ph) == ref.span(n, ph) == ts.span(n, ph)
    assert iv.span(5, "final") == "last" and iv.span(1, "decode") is None and iv.span(9, "chunk") is None
    with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL"):
        A.steering_parts(edits(np.random.default_rng(7))["lp"], "all")

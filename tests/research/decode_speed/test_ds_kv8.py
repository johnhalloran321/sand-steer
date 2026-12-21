"""rev 19: the 8-bit KV proof of concept. CPU only: a tiny Qwen3 (head_dim 64, so the 64-group quantization applies)
through the stage's engine with continuous refill vs one fixed wave under 8-bit KV; the HARD bf16 precondition on the
stored rows (read-only); the setting key / resumable store; the queue steps."""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

import _paths  # noqa: F401
from _paths import LIVE, ROOT, TT, mx

os.environ["DS_ROOT"] = LIVE
import ds_kv8 as K           # noqa: E402
import sm_mlx as SM          # noqa: E402
import sm_core as SC         # noqa: E402
from test_ds_paged import specs, run, same   # noqa: E402


def tiny64(seed=0):
    from mlx_vlm.models.qwen3.language import LanguageModel
    from mlx_vlm.models.qwen3.config import ModelConfig
    mx.random.seed(seed)
    lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=64, num_hidden_layers=4, intermediate_size=96,
                                   num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=TT.V, num_key_value_heads=1,
                                   max_position_embeddings=512, rope_theta=10000.0, head_dim=64,
                                   tie_word_embeddings=True))
    lm.set_dtype(mx.float32)
    mx.eval(lm.parameters())
    return TT._bare(lm, 4, 64)


def test_kv8_cache_types_and_restore():
    import importlib
    AR = importlib.import_module("mlx_vlm.generate.ar")
    from mlx_vlm.models import cache as C
    import bc_mlx as M
    b = tiny64()
    orig_mc, orig_cap = AR._make_cache, M.Engine._capacity
    with K.kv8_applied():
        cs = AR._make_cache(b.lm, [0, 2])
        kinds = [type(c).__name__ for c in cs]
        assert kinds[:-1] == ["BatchQuantizedKVCache"] * 3 and kinds[-1] == "BatchKVCache"   # mlx_vlm: last layer bf16
        assert cs[0].bits == 8 and cs[0].group_size == 64
    assert AR._make_cache is orig_mc and M.Engine._capacity is orig_cap


def test_kv8_continuous_refill_equals_one_fixed_wave():
    """prefill, filter (rows finish / park), extend (refill waves), decode: continuous refill under 8-bit KV gives the
    same tokens as one fixed wave of every row (quantization is per token and row: batch composition-independent);
    and 8-bit really changed the computation (logits differ from bf16)."""
    b = tiny64()
    G = specs(seed=11, n=6, branches=(1, 2, 1, 3, 1, 2), temp=0.7, cap=40, lens=(20, 90))
    with K.kv8_applied():
        refill = run(SM.SandEngine, b, G, max_rows=4, admit_rows=2)
        wave = run(SM.SandEngine, b, G, max_rows=64, admit_rows=64)
    # tokens / finish reasons identical; logits within 1e-3: the quantized kernels' fp32 reduction order follows the
    # batch shape (measured ~1.2e-4 at logit scale ~4), far below the 8-bit-vs-bf16 difference asserted below
    same(refill, wave, tol=1e-3)
    assert refill[0].stats["admits"] > 1 and wave[0].stats["admits"] == 1

    def maxdiff(x, y):
        return max(float(np.max(np.abs(np.asarray(u) - np.asarray(v)))) for k in x[3] if not k.startswith("_")
                   for u, v in zip(x[3][k], y[3][k]))
    noise = maxdiff(refill, wave)
    plain = run(SM.SandEngine, b, G, max_rows=64, admit_rows=64)
    assert maxdiff(wave, plain) > 10 * max(noise, 1e-5)                           # 8-bit was really applied


def test_kv8_park_and_resume_under_8bit():
    b = tiny64()
    # small (RSS <= 500 MB): rows cross the 256-slot step while decoding, so the tight budget parks and resumes them
    G = specs(seed=4, branches=(1,), n=3, temp=0.7, cap=48, lens=(210, 240))
    with K.kv8_applied():
        free = run(SM.SandEngine, b, G)
        tight = run(SM.SandEngine, b, G, kv_budget=600, fail_token_rows=800, max_rows=3, admit_rows=3, admit_margin=0)
    assert tight[0].stats["parks"] > 0
    assert tight[1] == free[1] and tight[2] == free[2]


def test_bf16_precondition_reproduces_the_stored_results():
    ref = K.bf16_reference(os.path.join(LIVE, SC.REF_DIR), os.path.join(LIVE, SC.PAIR_DIR))
    s = ref["summary"]
    assert len(ref["ids"]) == 300 and s["on_acc"] == pytest.approx(0.91, abs=1e-12)
    assert s["sand_acc"] == pytest.approx(0.8966666666666666, abs=1e-12)
    assert s["sand_fire_rate"] == pytest.approx(0.19666666666666666) and s["sand_cap_rate"] == pytest.approx(1 / 60)
    assert s["on_tokens"] == 670895 and s["sand_tokens"] == 400780
    # rev 20 (audit M1): both accountings, the paper's headline is LIVE / the tables' thinking-on (70%)
    assert s["sand_tokens_live"] == 471223 and s["sand_tokens_cascade"] == 400780
    assert round(s["share"]["live / thinking-on (paper 70%)"], 3) == 0.702
    assert round(s["share"]["cascade / thinking-on (paper 60%)"], 3) == 0.597
    assert s["sand_steps_live"] == round(970.8 * 300) or abs(s["sand_steps_live"] / 300 - 970.8) < 0.1
    assert abs(s["sand_steps_cascade"] / 300 - 1061.5) < 0.1
    m = ref["summary_matched"]                     # review M1: the matched bf16 thinking-on (d_full's own on stream)
    assert m["sand_acc"] == s["sand_acc"] and m["on_acc"] == pytest.approx(272 / 300)
    assert ref["header_vec"] is None or len(ref["header_vec"]) > 0


def test_bf16_precondition_is_hard(tmp_path, monkeypatch):
    good = K.stored_on(os.path.join(LIVE, SC.PAIR_DIR))
    q0 = sorted(good)[0]
    bad = dict(good)
    bad[q0] = dict(good[q0], correct=not good[q0]["correct"])
    monkeypatch.setattr(K, "stored_on", lambda d: bad)
    with pytest.raises(RuntimeError, match="DS_FAIL kv8 precondition"):
        K.bf16_reference(os.path.join(LIVE, SC.REF_DIR), os.path.join(LIVE, SC.PAIR_DIR))


def test_setting_key_store_and_helpers(tmp_path):
    k = K.setting_key(dcode="abc", seed=7, vec="v1")
    # rev 21 (review MINOR 3): the setting key holds no scheme; each store's key adds its scheme + KV_SCHEMES entry
    assert k["setting"] == "kv" and "kv_bits" not in k and k["on_cap"] == 8192
    assert k["dcode"] == "abc" and k["seed"] == 7 and k["vec"] == "v1" and "mlx-vlm" in k["versions"]
    p = str(tmp_path / "kv8" / "pass_on.jsonl")
    st = K.PassStore(p, k)
    st.add("test:1", [dict(stream="on", token_ids=[1, 2], n_gen=2, correct=True, pred="3", cap_hit=False, loop=False)])
    assert K.PassStore(p, k).done["test:1"][0]["n_gen"] == 2                    # resumes
    with pytest.raises(RuntimeError, match="another key"):
        K.PassStore(p, dict(k, kv_bits=4))                                     # never mixed
    with pytest.raises(RuntimeError, match="another key"):
        K.PassStore(p, K.setting_key(dcode="OTHER", seed=7, vec="v1"))          # a code change is refused too
    with open(p, "a") as f:                                                     # a crash's partial last line
        f.write('{"id": "test:2", "recs": [{"str')
    st2 = K.PassStore(p, k)
    assert list(st2.done) == ["test:1"]
    st2.add("test:3", [dict(stream="on", n_gen=1)])
    assert sorted(K.PassStore(p, k).done) == ["test:1", "test:3"]
    assert 0.5 < K.kv8_factor(28, 64) < 0.56
    assert K.agreement([1, 2, 3], [1, 2, 4], 3) == dict(first_diff=2, identical=False, n=3)
    ci = K.paired_ci([1, 1, 0, 1], [1, 0, 0, 1], n_boot=200)
    assert ci["diff"] == 0.25 and ci["lo"] <= ci["diff"] <= ci["hi"]


def test_queue_kv8_steps(tmp_path):
    root = tmp_path / "q"
    (root / "logs").mkdir(parents=True)
    env = dict(os.environ, DSQ_ROOT=str(root), DSQ_PGREP="true", DSQ_NO_WAIT="1",
               DSQ_STEPS="sand_base sand_opt sand_kv8_check sand_kv8 sand_kv4_check sand_kv4 sand_kv4rot_check sand_kv4rot",
               DSQ_DRY="1")
    env.pop("HF_TOKEN", None)
    r = subprocess.run(["bash", os.path.join(ROOT, "logs", "queue_decode_speed_checks.sh")], capture_output=True,
                       text=True, env=env, timeout=120, cwd=str(root))
    log = open(root / "logs" / "queue_decode_speed_checks.log").read()
    assert r.returncode == 0, r.stderr
    for arm in ("kv8", "kv4", "kv4rot"):
        assert f"DSQ_DRY sand_{arm}_check gpu=1 " in log and f"--step kv8 --kv8-phase check --kv8-arm {arm}" in log
        assert f"DSQ_DRY sand_{arm} gpu=1 " in log and f"--step kv8 --kv8-phase main --kv8-arm {arm}" in log
    assert "--kv8-phase main --kv8-arm sand_base" in log
    assert "DSQ_SKIP sand_opt" in log                                          # no paged gates in this root
    ladder = [l.split()[1] for l in log.splitlines() if l.startswith("DSQ_DRY ")]
    assert ladder == ["sand_base", "sand_kv8_check", "sand_kv8", "sand_kv4_check", "sand_kv4", "sand_kv4rot_check",
                      "sand_kv4rot"]


def test_kv8_refill_with_the_nudge_push():
    """review MINOR 8: rows carrying a residual push (the nudge) under 8-bit KV: continuous refill == one fixed wave."""
    b = tiny64()
    vec = np.random.default_rng(1).standard_normal(64).astype(np.float32)
    G = specs(seed=12, n=4, branches=(2, 1), temp=0.7, cap=32, lens=(20, 70), resid=(2, 1.0))
    with K.kv8_applied():
        refill = run(SM.SandEngine, b, G, vecs={2: vec}, max_rows=3, admit_rows=2)
        wave = run(SM.SandEngine, b, G, vecs={2: vec}, max_rows=64, admit_rows=64)
    same(refill, wave, tol=1e-3)
    assert refill[0].stats["admits"] > 1



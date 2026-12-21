"""rev 22.4 phase 2: the QUANTIZED paged KV (ds_paged_q), CPU only (float32, tiny random Qwen3 with head_dim 64):
  * the numpy emulator of the BITS 8 / 4 Metal kernel == attention over mx.dequantize of mx.quantize's arrays, and a
    page split (shuffled blocks, other block sizes) changes nothing (bit-identical emulator output);
  * the pool holds exactly the padded quantized cache's bytes (load_batch) and mx.quantize of each decoded token
    (rotated first for kv4rot); per-layer formats = Block A's (kv8: last layer bf16; kv4rot: first + last bf16);
  * NO silent dense fallback: a dense prefill cache where a quantized one is expected is a DS_PAGED_FAIL, a pass that did
    not run the quantized engine is a DS_FAIL, the ladder refuses the arms without the qkernel gate;
  * the quantized paged engine == the padded quantized engine (Block A's) on greedy rows, kv8 and kv4rot;
  * the a1 queue steps and the opt summary."""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

import _paths  # noqa: F401
from _paths import ROOT, TT, mx

import bc_mlx as M            # noqa: E402
import ds_kv8 as K            # noqa: E402
import ds_paged_q as QP       # noqa: E402
try:                          # sand_steer: ds_check (the research gate / ladder driver) is not shipped
    import ds_check as DC     # noqa: E402
except ImportError:
    from types import SimpleNamespace as NS

    class _DCHelpers:
        """sand_steer: ds_check's pure test helper, copied verbatim from the decode_speed rev 22.5 tree
        (scripts/decode_speed/ds_check.py, qpaged_from_padded); the gate / ladder functions are not shipped and their
        tests are skipped by node id (tests/research/conftest.py)."""

        @staticmethod
        def qpaged_from_padded(mx, k, v, pads, bits, group, bs=32, impl="metal", nblk=64, shuffle=True):
            """rev 22.4: a one-layer QUANTIZED pool loaded from padded K / V quantized as BatchQuantizedKVCache does."""
            import ds_paged_q as QP
            R, H, ctx, D = k.shape
            n_blocks = sum(-(-(ctx - p) // bs) for p in pads) + 2 * R
            P = QP.QPagedPool(mx, 1, H, D, n_blocks, bs, impl, nblk, fmt=[dict(bits=bits, group=group, rot=False)])
            if shuffle:
                np.random.default_rng(0).shuffle(P.free)
            view = P.new_view()
            view.load_batch([NS(keys=tuple(mx.quantize(k, group_size=group, bits=bits)),
                                values=tuple(mx.quantize(v, group_size=group, bits=bits)), _idx=ctx,
                                left_padding=mx.array(pads), bits=bits, group_size=group)])
            table = np.zeros((R, max(len(t) for t in view.tables)), np.int32)
            for r, t in enumerate(view.tables):
                table[r, :len(t)] = t
            return P, view, mx.array(table), mx.array(np.asarray(view.lens, np.int32))
    DC = _DCHelpers()

STOP = [TT.EOS, 7, 9]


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


def padded(lens, H=2, D=128, seed=0):
    r = np.random.default_rng(seed)
    ctx = max(lens)
    k = r.standard_normal((len(lens), H, ctx, D)).astype(np.float32)
    v = r.standard_normal((len(lens), H, ctx, D)).astype(np.float32)
    return mx.array(k), mx.array(v), [ctx - n for n in lens]


def dense_attn(q, k, v, pads, scale):
    """numpy reference: per row, softmax(q k^T) v over its unpadded keys. q (B, Hq, D); k / v (B, Hkv, ctx, D)."""
    q, k, v = (np.asarray(x, np.float64) for x in (q, k, v))
    B, Hq, D = q.shape
    G = Hq // k.shape[1]
    out = np.zeros((B, Hq, D))
    for b in range(B):
        for h in range(Hq):
            kk, vv = k[b, h // G, pads[b]:], v[b, h // G, pads[b]:]
            s = kk @ q[b, h] * scale
            p = np.exp(s - s.max())
            out[b, h] = (p / p.sum()) @ vv
    return out


@pytest.mark.parametrize("bits", [8, 4])
def test_emulator_equals_dequantize_and_page_split_changes_nothing(bits):
    lens = [1, 37, 70, 129]
    k, v, pads = padded(lens)
    q = np.random.default_rng(5).standard_normal((len(lens), 4, 128)).astype(np.float32)
    sc = 128 ** -0.5
    kd = mx.dequantize(*mx.quantize(k, group_size=64, bits=bits), group_size=64, bits=bits)
    vd = mx.dequantize(*mx.quantize(v, group_size=64, bits=bits), group_size=64, bits=bits)
    ref = dense_attn(q, np.array(kd), np.array(vd), pads, sc)
    outs = []
    for bs, shuffle in ((32, True), (16, False), (64, True)):
        P, view, table, ln = DC.qpaged_from_padded(mx, k, v, pads, bits, 64, bs=bs, impl="ref", nblk=8,
                                                   shuffle=shuffle)
        em = QP.emulate_qkernel_np(q, [np.array(x) for x in P.k[0]], [np.array(x) for x in P.v[0]], np.array(table),
                                   np.array(ln), sc, bs, 8, bits, 64)
        assert np.max(np.abs(em - ref)) <= 1e-4 * max(1.0, np.max(np.abs(ref)))
        slots = [P.slots(t)[:n] for t, n in zip(view.tables, view.lens)]
        rf = np.array(QP.qpaged_attention_ref(mx, mx.array(q)[:, :, None, :], P.k[0], P.v[0], slots, sc, bits,
                                              64))[:, :, 0, :]
        assert np.max(np.abs(rf - ref)) <= 1e-4 * max(1.0, np.max(np.abs(ref)))
        outs.append(em)
    assert all(np.array_equal(outs[0], o) for o in outs[1:])          # the page split never changes the result


@pytest.mark.parametrize("bits", [8, 4])
def test_pool_holds_the_quantized_cache_bytes_and_decode_writes_quantize(bits):
    lens = [5, 40]
    k, v, pads = padded(lens, D=64)
    P, view, table, ln = DC.qpaged_from_padded(mx, k, v, pads, bits, 64, bs=16, impl="ref", nblk=4)
    qk = mx.quantize(k, group_size=64, bits=bits)
    for r, (t, n) in enumerate(zip(view.tables, view.lens)):
        s = mx.array(P.slots(t)[:n].astype(np.int32))
        for a_pool, a_cache in zip(P.k[0], qk):
            assert np.array_equal(np.array(a_pool[s]), np.array(a_cache[r, :, pads[r]:, :].transpose(1, 0, 2)))
    new = mx.array(np.random.default_rng(3).standard_normal((2, 2, 1, 64)).astype(np.float32))
    view.layers[0].update_and_fetch(new, new)
    qn = mx.quantize(new[:, :, 0, :], group_size=64, bits=bits)
    w = view._cur["wslot"]
    for a_pool, a_new in zip(P.k[0], qn):
        assert np.array_equal(np.array(a_pool[w]), np.array(a_new))
    assert P.stats["quant_writes"] == 2 and view.lens == [6, 41]


def test_rotated_layers_store_the_rotated_token():
    P = QP.QPagedPool(mx, 1, 2, 64, 8, 16, "ref", 4, fmt=[dict(bits=4, group=64, rot=True)])
    x = mx.array(np.random.default_rng(1).standard_normal((3, 2, 64)).astype(np.float32))
    s = mx.array(np.arange(3, dtype=np.int32))
    P.ensure(0, mx.float32)
    P.put(0, "k", s, x)
    want = mx.quantize(K.had(x), group_size=64, bits=4)
    assert all(np.array_equal(np.array(a[s]), np.array(b)) for a, b in zip(P.k[0], want))


def test_layer_formats_follow_block_a():
    f8 = QP.layer_formats("kv8", 28)
    assert f8[-1] is None and all(f == dict(bits=8, group=64, rot=False) for f in f8[:-1])
    f4 = QP.layer_formats("kv4rot", 28)
    assert f4[0] is None and f4[-1] is None and all(f == dict(bits=4, group=64, rot=True) for f in f4[1:-1])
    for bad in ("bf16", "kv8ref", "rot16"):
        with pytest.raises(QP.PagedFail):
            QP.layer_formats(bad, 28)


def test_load_batch_refuses_a_dense_or_mismatched_cache():
    from types import SimpleNamespace as NS
    k, v, pads = padded([4, 9], D=64)
    P = QP.QPagedPool(mx, 1, 2, 64, 16, 16, "ref", 4, fmt=[dict(bits=8, group=64, rot=False)])
    with pytest.raises(QP.PagedFail, match="no dense fallback"):
        P.new_view().load_batch([NS(keys=k, values=v, _idx=9, left_padding=mx.array(pads))])
    with pytest.raises(QP.PagedFail, match="bits"):
        P.new_view().load_batch([NS(keys=tuple(mx.quantize(k, group_size=64, bits=4)),
                                    values=tuple(mx.quantize(v, group_size=64, bits=4)), _idx=9,
                                    left_padding=mx.array(pads), bits=4, group_size=64)])


def _rows(n=4, cap=24):
    r = np.random.default_rng(0)
    out = []
    for i in range(n):
        pr = [int(x) for x in r.integers(10, 60, size=int(r.integers(5, 12)))]
        out.append([M.RowSpec(key=f"q{i}|0", group=f"q{i}", branch=0, tokens=pr, n_prompt=len(pr), stream="b0",
                              temp=0.0, top_p=1.0, top_k=20, cap=cap)])
    return out


KW = dict(max_rows=8, kv_budget=4096, admit_rows=8, prefill_step=5, fail_token_rows=8192)


@pytest.mark.parametrize("scheme", ["kv8", "kv4rot"])
def test_quantized_paged_engine_equals_the_padded_quantized_engine(scheme):
    b = tiny64()
    groups = _rows()
    with K.kv_applied(scheme):
        r0 = M.Engine(b, TT.piece, STOP, 11, TT.rec_fn, **KW).run([list(g) for g in groups])
    with K.kv_applied(scheme):
        e = QP.qpaged_class(M.Engine, scheme)(b, TT.piece, STOP, 11, TT.rec_fn, paged_block_size=8, **KW)
        r1 = e.run([list(g) for g in groups])
    QP.require_quantized_run(e.stats, scheme)
    assert e.stats["paged_impl"] == "ref" and not e.stats["paged_leak_blocks"]
    same = sum(r0[g[0].group][0]["token_ids"] == r1[g[0].group][0]["token_ids"] for g in groups)
    assert same == len(groups), (scheme, same)


def test_no_silent_dense_fallback():
    b = tiny64()
    e = QP.qpaged_class(M.Engine, "kv8")(b, TT.piece, STOP, 11, TT.rec_fn, **KW)
    with pytest.raises(QP.PagedFail, match="no dense fallback"):          # outside kv_applied: dense prefill caches
        e.run(_rows(2))
    with pytest.raises(RuntimeError, match="DS_FAIL qpaged kv8"):
        QP.require_quantized_run(dict(paged=1), "kv8")
    with pytest.raises(RuntimeError, match="DS_FAIL qpaged kv4rot"):
        QP.require_quantized_run(dict(qpaged="kv8", qpaged_quant_writes=5), "kv4rot")
    with pytest.raises(DC.DSFail):
        DC.require_engine_class("sand_opt_kv8", "kv8", M.Engine(b, TT.piece, STOP, 11, TT.rec_fn, **KW))
    with QP.qpaged_engine_class("kv8"):
        with pytest.raises(QP.PagedFail):
            with QP.qpaged_engine_class("kv4rot"):
                pass


def test_qkernel_gate_why(tmp_path):
    assert "missing" in QP.gate_why(str(tmp_path))
    p = tmp_path / "qkernel.json"
    p.write_text(json.dumps(dict(cases=[{}], failed=0, fingerprint=dict(QP.fingerprint(), code="0" * 16))))
    assert "stale" in QP.gate_why(str(tmp_path))
    p.write_text(json.dumps(dict(cases=[{}], failed=2, fingerprint=QP.fingerprint())))
    assert "disagreed" in QP.gate_why(str(tmp_path))
    p.write_text(json.dumps(dict(cases=[{}], failed=0, fingerprint=QP.fingerprint())))
    assert QP.gate_why(str(tmp_path)) == ""


def test_opt_arms_exist_on_a1_only_and_need_the_gates(tmp_path):
    from types import SimpleNamespace as NS
    a = NS(out=str(tmp_path / "o"), cache_gib=0.5, mem_line=8.3, prefill_tokens=2048, kv8_n=0, kv8_phase="main",
           kv8_parity_n=2, kv8_parity_tokens=8, kv8_arm="sand_opt_kv8")
    with pytest.raises(DC.DSFail):                                           # Block A's ladder: no such arm
        DC.step_kv8(a)
    a.ladder = "a1"
    with pytest.raises(DC.DSFail):                                           # a1: refused without the gates
        DC.step_kv8(a)
    assert not (tmp_path / "o").exists() or not any((tmp_path / "o").rglob("*.jsonl"))
    assert DC.opt_paged("sand_opt_kv4rot", "kv4rot") == "qpaged" and DC.opt_paged("sand_opt", "bf16") == "paged"
    assert DC.opt_paged("kv8", "kv8") == "padded"


def test_queue_phase2_steps(tmp_path):
    root = tmp_path / "q"
    (root / "logs").mkdir(parents=True)
    env = dict(os.environ, DSQ_ROOT=str(root), DSQ_PGREP="true", DSQ_NO_WAIT="1", DSQ_DRY="1",
               DSQ_STEPS="qkernel a1_sand_opt_kv8_check a1_sand_opt_kv8 a1_sand_opt_kv4rot_check a1_sand_opt_kv4rot "
                         "a1_ladder_summary_opt")
    env.pop("HF_TOKEN", None)
    r = subprocess.run(["bash", os.path.join(ROOT, "logs", "queue_decode_speed_checks.sh")], capture_output=True,
                       text=True, env=env, timeout=120, cwd=str(root))
    log = open(root / "logs" / "queue_decode_speed_checks.log").read()
    assert r.returncode == 0, r.stderr
    assert "DSQ_DRY qkernel gpu=1" in log and "--step qkernel" in log
    for x in ("sand_opt_kv8", "sand_opt_kv4rot"):                    # no paged gates in this root: checks skipped
        assert f"DSQ_SKIP a1_{x}_check: qkernel and the paged gates" in log
        assert f"DSQ_SKIP a1_{x}: a1_{x}_check must pass first" in log
    assert "--step ladder_summary --ladder a1 --summary-name ladder_summary_opt" in log
    mk = root / "outputs" / "decode_speed" / "queue_state"
    for m in ("kernel_fp", "engine_fp"):
        (mk / f"{m}.done").write_text("")
    env["DSQ_STEPS"] = "qkernel a1_sand_opt_kv8_check a1_sand_opt_kv8"
    env["DSQ_DRY"] = "1"
    subprocess.run(["bash", os.path.join(ROOT, "logs", "queue_decode_speed_checks.sh")], capture_output=True,
                   text=True, env=env, timeout=120, cwd=str(root))
    log = open(root / "logs" / "queue_decode_speed_checks.log").read()
    assert "--step kv8 --ladder a1 --kv8-phase check --kv8-arm sand_opt_kv8 --kv-mem-line 10.0" in log
    assert "--step kv8 --ladder a1 --kv8-phase main --kv8-arm sand_opt_kv8 --kv-mem-line 10.0" in log


@pytest.mark.parametrize("scheme", ["kv8", "kv4rot"])
def test_chunked_prefill_and_capped_readmits_equal_the_padded_engine(scheme):
    """review MAJOR 3: every prompt chunk-prefilled straight into the quantized pool (paged_prefill_tokens 16, chunks of
    7 tokens: the kslot attention over dequantized / rotated keys) under ds_kv8.cap_prefill(.., 2) (production's
    re-admit waves) == the padded quantized engine, token for token."""
    b = tiny64()
    groups = _rows(5)
    with K.kv_applied(scheme):
        r0 = M.Engine(b, TT.piece, STOP, 11, TT.rec_fn, **KW).run([list(g) for g in groups])
    with K.kv_applied(scheme):
        e = K.cap_prefill(QP.qpaged_class(M.Engine, scheme)(b, TT.piece, STOP, 11, TT.rec_fn, paged_block_size=8,
                                                            paged_prefill_tokens=16, paged_chunk_tokens=7, **KW), 2)
        r1 = e.run([list(g) for g in groups])
    QP.require_quantized_run(e.stats, scheme)
    assert e.stats.get("paged_chunked_rows", 0) >= len(groups) and not e.stats["paged_leak_blocks"]
    same = sum(r0[g[0].group][0]["token_ids"] == r1[g[0].group][0]["token_ids"] for g in groups)
    assert same == len(groups), (scheme, same)

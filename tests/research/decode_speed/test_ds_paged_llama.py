"""rev 22.5 (phase 3): the quantized paged engine on a LLAMA model (MiniCPM5-1B's architecture; GQA group 8 here, as
MiniCPM's 16 / 2), CPU float32 tiny random mlx_vlm llama: == the padded 8-bit engine token for token (one-wave and
chunk-prefilled under cap_prefill(2)), through sm_mlx.SandEngine as sand_models' MiniCPM engine builds it (memory guard
composed); the switch is scoped (module list / SandEngine restored) and refuses to nest; ds_paged.py is untouched."""
from __future__ import annotations

import os

import numpy as np
import pytest

import _paths  # noqa: F401
from _paths import ROOT, TT, mx

import bc_mlx as M            # noqa: E402
import sm_mlx as SM           # noqa: E402
import sm_memguard as MG      # noqa: E402
import ds_kv8 as K            # noqa: E402
import ds_paged as DP         # noqa: E402
import ds_paged_q as QP       # noqa: E402
import ds_paged_llama as PL   # noqa: E402

STOP = [TT.EOS, 7, 9]


def tiny_llama(seed=0):
    from mlx_vlm.models.llama.language import LanguageModel
    from mlx_vlm.models.llama.config import ModelConfig
    mx.random.seed(seed)
    lm = LanguageModel(ModelConfig(model_type="llama", hidden_size=128, num_hidden_layers=4, intermediate_size=192,
                                   num_attention_heads=8, rms_norm_eps=1e-6, vocab_size=TT.V, num_key_value_heads=1,
                                   head_dim=64, max_position_embeddings=512, tie_word_embeddings=True))
    lm.set_dtype(mx.float32)
    mx.eval(lm.parameters())
    return TT._bare(lm, 4, 128)


def _rows(n=5, cap=24):
    r = np.random.default_rng(0)
    out = []
    for i in range(n):
        pr = [int(x) for x in r.integers(10, 60, size=int(r.integers(5, 12)))]
        out.append([M.RowSpec(key=f"q{i}|0", group=f"q{i}", branch=0, tokens=pr, n_prompt=len(pr), stream="b0",
                              temp=0.0, top_p=1.0, top_k=20, cap=cap)])
    return out


KW = dict(max_rows=8, kv_budget=4096, admit_rows=8, prefill_step=5, fail_token_rows=8192)


def _minicpm_engine(b, **kw):
    """sand_models.py's MiniCPM engine, built at call time from sm_mlx.SandEngine (+ the memory guard)."""
    class MiniCPMEngine(MG.MemGuardMixin, SM.SandEngine):
        pass
    return MiniCPMEngine(b, TT.piece, STOP, 11, TT.rec_fn, vecs=None, mem_soft_gib=None, mem_hard_gib=None, **kw)


@pytest.mark.parametrize("chunked", [False, True])
def test_llama_quantized_paged_equals_padded_kv8(chunked):
    b = tiny_llama()
    groups = _rows()
    with K.kv_applied("kv8"):
        r0 = _minicpm_engine(b, **KW).run([list(g) for g in groups])
    extra = dict(paged_prefill_tokens=16, paged_chunk_tokens=7) if chunked else {}
    with K.kv_applied("kv8"), PL.qpaged_llama_engine("kv8"):
        e = _minicpm_engine(b, paged_block_size=8, **extra, **KW)
        e = K.cap_prefill(e, 2) if chunked else e
        assert isinstance(e, QP.QPagedKVMixin) and isinstance(e, MG.MemGuardMixin) and e.qscheme == "kv8"
        r1 = e.run([list(g) for g in groups])
    QP.require_quantized_run(e.stats, "kv8")
    assert not e.stats["paged_leak_blocks"] and e.stats["paged_impl"] == "ref"
    if chunked:
        assert e.stats.get("paged_chunked_rows", 0) >= len(groups)
    same = sum(r0[g[0].group][0]["token_ids"] == r1[g[0].group][0]["token_ids"] for g in groups)
    assert same == len(groups)


def test_switch_is_scoped_and_refuses_to_nest():
    orig_mods, orig_eng = DP.ALLOWED_ATTN_MODULES, SM.SandEngine
    with PL.qpaged_llama_engine("kv8"):
        assert PL.LLAMA_ATTN in DP.ALLOWED_ATTN_MODULES and issubclass(SM.SandEngine, QP.QPagedKVMixin)
        with pytest.raises(DP.PagedFail):
            with PL.qpaged_llama_engine("kv8"):
                pass
    assert DP.ALLOWED_ATTN_MODULES == orig_mods and SM.SandEngine is orig_eng
    b = tiny_llama()
    with pytest.raises(DP.PagedFail):                    # outside the switch a Llama model is refused by ds_paged
        QP.qpaged_class(M.Engine, "kv8")(b, TT.piece, STOP, 11, TT.rec_fn, **KW)


def test_ds_paged_untouched_and_fingerprints():
    here = os.path.join(ROOT, "scripts", "decode_speed")
    assert PL.fingerprint()["code"] != QP.fingerprint()["code"]
    assert DP.ALLOWED_ATTN_MODULES == ("mlx_vlm.models.qwen3.language",)    # the module itself lists Qwen3 only
    src = open(os.path.join(here, "ds_paged.py")).read()
    assert "llama" not in src.lower()                                            # Llama support lives outside it

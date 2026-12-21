"""decode_speed rev 22.5 (phase 3): the quantized PAGED engine for Llama-architecture models (MiniCPM5-1B: mlx_vlm
llama LanguageModel, GQA 16 / 2, head_dim 128, no KV sharing). ds_paged.py and ds_paged_q.py are NOT changed (their
fingerprints / gates stay valid); only for the duration of qpaged_llama_engine:
  * mlx_vlm.models.llama.language joins ds_paged.ALLOWED_ATTN_MODULES: its Attention calls the module-global
    scaled_dot_product_attention(queries, keys, values, cache=cache, scale=, mask=) after cache.update_and_fetch, with
    RoPE offset cache.offset -- the same contract as Qwen3's, so ds_paged's dispatcher routes it unchanged;
  * the pool's dims come from the attention's n_kv_heads / head_dim (Qwen3's k_norm does not exist on Llama);
  * sand_models' MiniCPM engine (sand_models.py: class MiniCPMEngine(MG.MemGuardMixin, SM.SandEngine), built at call
    time) gets the quantized paged SandEngine as its base, so the memory guard composes as on the baseline engine.
The kernel is ds_paged_q's (GQA group 8 is a threadgroup of 32 x 8). GPU gate: ds_eff's opt_kv8 check (row_verdict
parity vs the padded 8-bit engine) plus qkernel's GQA-8 cases."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager

import ds_paged as DP
import ds_paged_q as QP

LLAMA_ATTN = "mlx_vlm.models.llama.language"


def fingerprint() -> dict:
    from importlib.metadata import version
    h = hashlib.sha1(b"qpaged_llama")
    for fn in (os.path.abspath(__file__), os.path.abspath(QP.__file__), os.path.abspath(DP.__file__)):
        with open(fn, "rb") as f:
            h.update(f.read())
    v = {}
    for pkg in ("mlx", "mlx-vlm"):
        try:
            v[pkg] = version(pkg)
        except Exception:                    # noqa: BLE001
            v[pkg] = None
    return dict(code=h.hexdigest()[:16], **v)


class LlamaDimsMixin:
    """(layers, kv heads, head dim) from a Llama attention (no k_norm)."""

    def _dims(self):
        a = self.b.layers[0].self_attn
        return len(self.b.layers), int(a.n_kv_heads), int(a.head_dim)


@contextmanager
def llama_allowed():
    old = DP.ALLOWED_ATTN_MODULES
    if LLAMA_ATTN not in old:
        DP.ALLOWED_ATTN_MODULES = tuple(old) + (LLAMA_ATTN,)
    try:
        yield
    finally:
        DP.ALLOWED_ATTN_MODULES = old


def qpaged_llama_class(base, scheme: str):
    return type(f"QPagedLlama{scheme}{base.__name__}", (LlamaDimsMixin, QP.QPagedKVMixin, base), {"qscheme": scheme})


@contextmanager
def qpaged_llama_engine(scheme: str):
    """For the duration: sm_mlx.SandEngine -> the quantized paged (Llama dims) SandEngine, and the Llama attention
    module routed by ds_paged's dispatcher. Refuses to nest inside another paged switch."""
    import sm_mlx as SM
    orig = SM.SandEngine
    if isinstance(orig, type) and issubclass(orig, DP.PagedKVMixin):
        raise DP.PagedFail("DS_PAGED_FAIL qpaged_llama inside another paged engine switch")
    SM.SandEngine = qpaged_llama_class(orig, scheme)
    try:
        with llama_allowed():
            yield
    finally:
        SM.SandEngine = orig

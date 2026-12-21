"""decode_speed rev 22.15g (minicpm_kv4rot_dd/REPORT.md sec. 2 step 1): the rotated KV schemes (kv4rot; rot16 for the
exactness tests) on LLAMA models (MiniCPM5-1B: mlx_vlm llama, 16 q / 2 kv heads, head_dim 128, RoPE on q and k before
cache.update_and_fetch, scale head_dim ** -0.5, no q / k norm, no muP scaling in its config).

ds_kv8.rot_applied (byte-identical: rowcal hashes ds_kv8.py) is Qwen3-only in two places: its cache builder refuses a
model with make_cache (mlx_vlm's Llama has one) and it patches only mlx_vlm.models.qwen3.language's
scaled_dot_product_attention. This context, entered INSIDE ds_kv8.kv_applied of the same scheme and BEFORE the paged
dispatcher (ds_paged.paged_attention_installed wraps the module global when an engine's run starts), supplies the two
Llama pieces:
  * mlx_vlm.generate.ar._make_cache: a Llama model (decided by the module of model.layers[0].self_attn, as ds_paged
    decides) whose make_cache() is one plain KVCache per layer gets BatchKVCache for the first / last layers
    (protected) and ds_kv8's RotQuantCache (bits, group 64) -- or RotBf16Cache for rot16 -- for the rest; any other
    model goes to the outer (ds_kv8) builder unchanged;
  * mlx_vlm.models.llama.language.scaled_dot_product_attention: a cache marked _ds_rot attends with had(q) and the
    output rotated back (had is orthonormal and its own inverse), exactly ds_kv8's Qwen3 wrapper.
The paged pool's writes and attention rotate by the per-layer format for any model (ds_paged_q, unchanged), so the
paged engine's prefill (these padded caches, then load_batch) and the padded parity reference compare like with like.
Nothing here is hashed into an existing key (code_sha() goes into the new cells' key.g8.rot)."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager

LLAMA_ATTN = "mlx_vlm.models.llama.language"


def code_sha() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:16]


def scheme_params(scheme: str) -> tuple:
    """(bits, group, protect) exactly as ds_kv8.kv_applied hands them to rot_applied (its _make_cache._ds_rot)."""
    import ds_kv8 as K
    k = K.KV_SCHEMES.get(scheme)
    if not isinstance(k, dict) or k.get("scheme") != "rot":
        raise RuntimeError(f"DS_FAIL llama_rot: {scheme!r} is not a rotated scheme")
    return (k["bits"], k["group"] or 64, bool(k.get("protect")))


def is_llama(model) -> bool:
    try:
        return type(model.layers[0].self_attn).__module__ == LLAMA_ATTN
    except (AttributeError, IndexError, TypeError):
        return False


@contextmanager
def llama_rot_applied(scheme: str = "kv4rot"):
    import importlib
    import sys
    import ds_kv8 as K
    want = scheme_params(scheme)
    AR = importlib.import_module("mlx_vlm.generate.ar")
    importlib.import_module(LLAMA_ATTN)
    LL = sys.modules[LLAMA_ATTN]
    outer_mc, outer_sdpa = AR._make_cache, LL.scaled_dot_product_attention
    if getattr(outer_mc, "_ds_rot", None) != want or getattr(outer_mc, "_ds_rot_llama", False):
        raise RuntimeError("DS_FAIL llama_rot: enter inside ds_kv8.kv_applied of the same scheme, once")
    if getattr(outer_sdpa, "_ds_paged", False) or getattr(outer_sdpa, "_ds_rot_llama", False):
        raise RuntimeError("DS_FAIL llama_rot: enter before the paged dispatcher, and never nested")
    C, RQ, RB = K._ROT["classes"]
    bits, group, protect = want

    def _make_cache(model, left_padding, *a, **kw):
        if not is_llama(model):
            return outer_mc(model, left_padding, *a, **kw)    # Qwen3 and the rest: ds_kv8's own path, unchanged
        if a or kw:
            raise RuntimeError("DS_FAIL llama_rot: unexpected cache arguments for a rotated Llama cache")
        own = model.make_cache()
        if len(own) != len(model.layers) or any(type(c) is not C.KVCache for c in own):
            raise RuntimeError("DS_FAIL llama_rot: the model's caches are not one plain KVCache per layer "
                               "(sliding-window / custom caches are out of scope)")
        n = len(own)
        return [C.BatchKVCache(left_padding) if (protect and i in (0, n - 1))
                else (RQ(left_padding, group_size=int(group), bits=int(bits)) if bits else RB(left_padding))
                for i in range(n)]

    def sdpa(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None, _orig=outer_sdpa):
        if getattr(cache, "_ds_rot", False):
            return K.had(_orig(K.had(queries), keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks))
        return _orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    _make_cache._ds_rot, _make_cache._ds_rot_llama, sdpa._ds_rot_llama = want, True, True
    AR._make_cache, LL.scaled_dot_product_attention = _make_cache, sdpa
    try:
        yield
    finally:
        AR._make_cache, LL.scaled_dot_product_attention = outer_mc, outer_sdpa

"""The selected Metal attention kernels for the quantized paged KV pools (paper List B: the "revised kernel").

The research code benchmarked the v3 variants of the quantized paged decode kernel (``ds_paged_q.qpaged_attention_metal_v3``)
on the M2 Pro and selected, per bit width and per GQA group size, the fastest variant that passed every numerical check
against the reference attention. Those selections are fixed here as constants (the research code loaded them from its
benchmark outputs); nothing is benchmarked or gated at run time.

    Qwen3 (GQA group 2), 8-bit       v3a: per-lane scale / bias loads, the 8-bit unpack of the previous kernel, the
                                     partition count chosen per step from the longest row (16 up to 4,096 tokens, then 32)
    Qwen3 (GQA group 2), rotated 4-bit  v3b: as v3a, bit-field extraction for the 4-bit unpack, 16 partitions throughout
    MiniCPM5 (Llama, GQA group 8), 8-bit   v3g8-8: the query heads of a KV head spread over the SIMD group (GSUB 1),
                                     4 words per lane, tile 1; 8 partitions up to 6,144 tokens, then 32
    MiniCPM5 (Llama, GQA group 8), rotated 4-bit  v3g8-4: as v3g8-8 with the bit-field 4-bit unpack; 8 partitions

The engines route a call to its selection by bit width (``ds_paged_q.SELECTED``) and, for GQA group 8, through
``ds_paged_llama_g8.g8_routing``. On the CPU the paged engines use the pure-MLX reference attention and no kernel runs.
"""
from __future__ import annotations

import contextlib
from typing import Dict

# Qwen3 selections (by bit width); the stamps are the research run's, the bodies are re-derived from the switches by
# ds_paged_q.stamp_of in the tests (tests/test_engines_tiny.py).
QWEN3: Dict[int, dict] = {
    8: dict(bits=8, gated=True, switches=dict(MRG2=0, SHUF=0, UNP=0), vw=None, tile=None,
            nblk_policy=[[512, 16], [1024, 16], [2048, 16], [4096, 16], [None, 32]],
            stamp="v3a-s0u0m0v1f1g0-vwautotauto-n512:16-1024:16-2048:16-4096:16-inf:32"),
    4: dict(bits=4, gated=True, switches=dict(MRG2=0, SHUF=0, UNP=2), vw=None, tile=None,
            nblk_policy=[[512, 16], [1024, 16], [2048, 16], [4096, 16], [None, 16]],
            stamp="v3b-s0u2m0v1f1g0-vwautotauto-n512:16-1024:16-2048:16-4096:16-inf:16"),
}
# GQA group 8 (MiniCPM5-1B: 16 query / 2 KV heads, head_dim 128)
G8: Dict[int, dict] = {
    8: dict(bits=8, gated=True, dims=[128, 16, 2], switches=dict(GSUB=1, MRG2=0, SHUF=0, UNP=0), vw=4, tile=1,
            nblk_policy=[[1024, 8], [2048, 8], [3072, 8], [4096, 8], [6144, 8], [8192, 32], [None, 32]],
            stamp="v3g8-8-s0u0m0v1f1g1-vw4t1-n1024:8-2048:8-3072:8-4096:8-6144:8-8192:32-inf:32"),
    4: dict(bits=4, gated=True, dims=[128, 16, 2], switches=dict(GSUB=1, MRG2=0, SHUF=0, UNP=2), vw=4, tile=1,
            nblk_policy=[[1024, 8], [2048, 8], [3072, 8], [4096, 8], [6144, 8], [8192, 8], [None, 8]],
            stamp="v3g8-4-s0u2m0v1f1g1-vw4t1-n1024:8-2048:8-3072:8-4096:8-6144:8-8192:8-inf:8"),
}


def stamp(family: str, bits: int) -> str:
    """The kernel stamp a quantized paged pass runs on the GPU (recorded in the results)."""
    return (G8 if family == "llama" else QWEN3)[int(bits)]["stamp"]


@contextlib.contextmanager
def selected(family: str):
    """For the duration: the quantized paged engines run the selected v3 kernels (Qwen3 selections for every GQA group;
    for Llama models also the GQA-group-8 selections through ds_paged_llama_g8.g8_routing). Restored on exit."""
    import ds_paged_q as QP
    old, old_kv = dict(QP.SELECTED), QP.kernel_version
    QP.SELECTED.clear()
    QP.SELECTED.update({b: dict(s) for b, s in QWEN3.items()})

    def kernel_version(scheme: str, _orig=old_kv) -> str:     # the recorded stamps (the 4-bit one is "v3b-")
        import ds_kv8 as K
        bits = int((K.KV_SCHEMES.get(scheme) or {}).get("bits") or 0)
        return QWEN3[bits]["stamp"] if bits in QWEN3 else _orig(scheme)
    QP.kernel_version = kernel_version
    try:
        if family == "llama":
            import ds_paged_llama_g8 as PG8
            old8 = dict(PG8.G8_SELECTED)
            PG8.G8_SELECTED.clear()
            PG8.G8_SELECTED.update({b: dict(s) for b, s in G8.items()})
            try:
                with PG8.g8_routing():
                    yield
            finally:
                PG8.G8_SELECTED.clear()
                PG8.G8_SELECTED.update(old8)
        else:
            yield
    finally:
        QP.SELECTED.clear()
        QP.SELECTED.update(old)
        QP.kernel_version = old_kv

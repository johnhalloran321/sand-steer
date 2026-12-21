"""Decoder engines for SAND: `--engine {paged,padded}` x `--kv-cache {bf16,8bit,rot4}`.

    paged   QuickSAND (DEFAULT). The paged KV engine (decode_speed ds_paged): a block pool shared by all rows (blocks of
            32 tokens, one preallocated K and V buffer per layer), per-row block tables, forked draft rows sharing their
            prompt blocks with copy-on-write of the partial block, our Metal paged-attention kernel (the pure-MLX
            reference attention on CPU), prompt prefill in sub-waves of <= 2,048 padded slots, chunked re-admission
            (a long parked row is re-prefilled straight into its blocks, 512 tokens per forward), longest-first
            admission, and the deploy scheduling policy (sand_steer.sand.policy). Quantized pools (8bit / rot4) store
            mx.quantize's arrays per block and attend with the selected v3 kernels (sand_steer.sand.kernels).
    padded  SAND-base, kept for comparison: mlx-vlm's left-padded BatchKVCache (sm_mlx.SandEngine), the decoder of every
            stored row of the paper; 8bit = mlx-vlm's BatchQuantizedKVCache (last layer bf16), rot4 = the Hadamard-rotated
            4-bit cache (first and last layers bf16).

KV caches: bf16 (the model's dtype), 8bit (8-bit, group 64; the last layer kept in bf16), rot4 (keys and values
Hadamard-rotated, then 4-bit, group 64; the first and last layers kept in bf16). The paper's plain (unrotated) 4-bit
cache failed (0.7% validation accuracy) and is not offered.

Support matrix (anything else is refused loudly, before a model loads):

    family (models)                   paged: bf16 8bit rot4      padded: bf16 8bit rot4
    qwen3 (qwen3-1.7b, qwen3-0.6b)            yes  yes  yes               yes  yes  yes
    llama (minicpm5-1b)                       yes  yes  yes               yes  --   --
"""
from __future__ import annotations

import contextlib
import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

ENGINES = ("paged", "padded")
DEFAULT_ENGINE = "paged"
KV_CACHES = ("bf16", "8bit", "rot4")
DEFAULT_KV_CACHE = "bf16"
SCHEME = {"bf16": "bf16", "8bit": "kv8", "rot4": "kv4rot"}
BITS = {"bf16": None, "8bit": 8, "rot4": 4}
SUPPORTED = {
    ("qwen3", "paged", "bf16"), ("qwen3", "paged", "8bit"), ("qwen3", "paged", "rot4"),
    ("qwen3", "padded", "bf16"), ("qwen3", "padded", "8bit"), ("qwen3", "padded", "rot4"),
    ("llama", "paged", "bf16"), ("llama", "paged", "8bit"), ("llama", "paged", "rot4"),
    ("llama", "padded", "bf16"),
}
WHY_NOT = {("llama", "padded", "8bit"): "the padded 8-bit cache was never validated on Llama models (the research ran "
                                        "MiniCPM5's 8-bit cache on the paged engine only)",
           ("llama", "padded", "rot4"): "the padded rotated 4-bit cache was never validated on Llama models (the "
                                        "research ran MiniCPM5's rotated 4-bit cache on the paged engine only)"}


def check_supported(family: str, engine: str, kv_cache: str) -> None:
    if engine not in ENGINES:
        raise SystemExit(f"SAND_FAIL unknown --engine {engine!r}; one of {ENGINES}")
    if kv_cache not in KV_CACHES:
        raise SystemExit(f"SAND_FAIL unknown --kv-cache {kv_cache!r}; one of {KV_CACHES}")
    if (family, engine, kv_cache) not in SUPPORTED:
        why = WHY_NOT.get((family, engine, kv_cache), f"no {engine} engine for model family {family!r}")
        ok = ", ".join(f"{e}/{c}" for (f, e, c) in sorted(SUPPORTED) if f == family) or "none"
        raise SystemExit(f"SAND_FAIL --engine {engine} --kv-cache {kv_cache} is not supported for this model: {why}. "
                         f"Supported for {family}: {ok}")


@dataclass
class EngineOpts:
    engine: str = DEFAULT_ENGINE
    kv_cache: str = DEFAULT_KV_CACHE
    # sizing: None = memory-fit (sizing.plan); explicit values override it
    rows: Optional[int] = None
    fallback_rows: Optional[int] = None
    kv_budget: Optional[int] = None
    mem_line_gib: Optional[float] = None
    admit_rows: Optional[int] = None           # advanced: admission wave (default = rows; padded: the registry's)
    kv_fail_token_rows: Optional[int] = None   # advanced: absolute fail line
    paged_pool_tokens: Optional[int] = None    # advanced: pool size (default budget + 2 blocks per row)
    admit_margin: Optional[int] = None         # advanced: per-row growth headroom at admission (engine default 256)
    prefill_step: int = 512
    paged_block_size: int = 32
    paged_impl: str = "auto"                   # auto (metal on GPU, ref on CPU) | metal | ref
    # deploy policy (paged engine only)
    park: str = "youngest"
    readmit: str = "alloc"
    fallback_order: str = "draft"
    # in-process memory guard (default: on for registry models, at the sizing line + 0.5 / + 1.5 GiB)
    mem_guard: Optional[bool] = None
    mem_soft_gib: Optional[float] = None
    mem_hard_gib: Optional[float] = None
    mem_every: int = 64
    model: Optional[str] = None                # registry name (sizing, guard)
    task: str = "gsm8k"
    split: str = "test"                        # the research sizes differ by split (sizing.plan)
    explicit_policy: tuple = ()                # policy fields the user set on the command line
    ladder: bool = False                       # the tab:speeda1 ladder cell: two timed halves (pipeline.test_deploy)
    retry_scale: float = 0.75                  # one retry of a pass aborted by a memory failure at this x the budget

    def scheme(self) -> str:
        return SCHEME[self.kv_cache]

    def paged(self) -> bool:
        return self.engine == "paged"

    def label(self) -> str:
        return f"{self.engine}-{self.kv_cache}"


def pass_size(opts: EngineOpts, setup, pass_name: str) -> Dict[str, int]:
    """Engine kwargs for one pass ("drafts" / "fallback" / "live")."""
    explicit = opts.rows is not None and opts.kv_budget is not None
    if opts.model and not explicit:
        from . import sizing
        from .. import registry
        import sm_core as SC
        registry.apply_paper_profiles(SC)
        reg = SC.MODELS[opts.model]["decoder"]["main"]
        pl = sizing.plan(opts.model, opts.task, opts.engine, opts.scheme(), len(setup.b.layers),
                         int(setup.caps["on"]), rows=opts.rows, fallback_rows=opts.fallback_rows,
                         kv_budget=opts.kv_budget, line_gib=opts.mem_line_gib,
                         registry_rows=(reg["max_rows"], reg["admit_rows"]), registry_profile=reg,
                         split=opts.split)
        sz = dict(pl["fallback" if pass_name == "fallback" else "drafts"])
        sz["line_gib"] = pl["line_gib"]
        sz["source"] = pl["source"]
    else:
        if opts.rows is None or opts.kv_budget is None:
            raise SystemExit("SAND_FAIL without a registry model, --rows and --kv-budget are required")
        r = int(opts.fallback_rows if (pass_name == "fallback" and opts.fallback_rows) else opts.rows)
        b = int(opts.kv_budget)
        pool = b + 2 * r * int(opts.paged_block_size)
        sz = dict(max_rows=r, admit_rows=r, kv_budget=b,
                  kv_fail_token_rows=pool if opts.paged() else b + 2000, paged_pool_tokens=pool, predicted_gib=None,
                  line_gib=opts.mem_line_gib)
    if opts.admit_rows is not None:
        sz["admit_rows"] = min(int(opts.admit_rows), sz["max_rows"])
    if opts.kv_fail_token_rows is not None:
        sz["kv_fail_token_rows"] = int(opts.kv_fail_token_rows)
    if opts.paged_pool_tokens is not None:
        sz["paged_pool_tokens"] = int(opts.paged_pool_tokens)
    if sz["kv_budget"] > sz["kv_fail_token_rows"]:
        raise SystemExit(f"SAND_FAIL kv budget {sz['kv_budget']} must not exceed the fail line "
                         f"{sz['kv_fail_token_rows']}")
    return sz


def _guard(cls, opts: EngineOpts, line: Optional[float], cap_on: int):
    """sm_memguard.MemGuardMixin outermost (as sand_models' MiniCPM engine). Paged: on by default for registry models,
    at the sizing line + 0.5 / + 1.5 GiB (the research deploy runs' 9.5 / 10.5 on 16 GB). Padded: as the research
    decoder (sand_models), only for registry models with mem_guard (MiniCPM5), at sm_core's lines."""
    import sm_core as SC
    from .. import registry
    registry.apply_paper_profiles(SC)
    if opts.paged():
        want = opts.mem_guard if opts.mem_guard is not None else bool(opts.model)
    else:
        want = opts.mem_guard if opts.mem_guard is not None else bool(
            opts.model and SC.MODELS[opts.model].get("mem_guard"))
    if opts.mem_soft_gib is not None or opts.mem_hard_gib is not None:
        want = True
    if not want:
        return cls, {}
    import sm_memguard as MG
    from . import sizing
    g = (sizing.guard_lines(line if line else sizing.mem_line(opts.mem_line_gib)) if opts.paged()
         else dict(mem_soft_gib=SC.SOFT_GIB, mem_hard_gib=SC.HARD_GIB))
    kw = dict(mem_soft_gib=g["mem_soft_gib"] if opts.mem_soft_gib is None else opts.mem_soft_gib,
              mem_hard_gib=g["mem_hard_gib"] if opts.mem_hard_gib is None else opts.mem_hard_gib,
              mem_every=opts.mem_every, min_budget=SC._cap_round(int(cap_on) + 512))   # >= one full-cap row
    return type(f"Guarded{cls.__name__}", (MG.MemGuardMixin, cls), {}), kw


def engine_class(family: str, opts: EngineOpts):
    """(class, ExitStack): the stack holds the entered cache patch, attention routing and kernel selection; the caller
    closes it (engine() does). Nothing stays patched if building fails."""
    check_supported(family, opts.engine, opts.kv_cache)
    st = contextlib.ExitStack()
    try:
        return _engine_class(family, opts, st), st
    except BaseException:
        st.close()
        raise


def _engine_class(family: str, opts: EngineOpts, st: contextlib.ExitStack):
    import sm_mlx as SM
    base = SM.SandEngine
    sch = opts.scheme()
    if sch != "bf16":
        import ds_kv8 as K
        st.enter_context(K.kv_applied(sch))            # the padded caches (also the paged engine's prefill format)
        if family == "llama" and sch == "kv4rot":
            import ds_paged_llama_rot as LR
            st.enter_context(LR.llama_rot_applied(sch))
    if not opts.paged():
        return base
    import ds_paged as DP
    import ds_paged_llama as PL
    from . import kernels
    if family == "llama":
        st.enter_context(PL.llama_allowed())
    if sch == "bf16":
        if family == "llama":
            return type(f"PagedLlama{base.__name__}", (PL.LlamaDimsMixin, DP.PagedKVMixin, base), {})
        return DP.paged_class(base)
    import ds_paged_q as QP
    st.enter_context(kernels.selected(family))
    return PL.qpaged_llama_class(base, sch) if family == "llama" else QP.qpaged_class(base, sch)


@contextlib.contextmanager
def engine(setup, vecs: Dict[int, np.ndarray], opts: EngineOpts, size: Dict[str, int]):
    """Build the engine for one pass (inside its cache / kernel context) and yield it."""
    cls, ctx = engine_class(setup.family, opts)
    with ctx:
        cls, gkw = _guard(cls, opts, size.get("line_gib"), int(setup.caps["on"]))
        kw = {k: int(size[k]) for k in ("max_rows", "admit_rows", "kv_budget")}
        kw["fail_token_rows"] = int(size["kv_fail_token_rows"])
        kw.update(gkw)
        kw["prefill_step"] = int(opts.prefill_step)
        if opts.admit_margin is not None:
            kw["admit_margin"] = int(opts.admit_margin)
        quant = opts.scheme() != "bf16"
        if opts.paged():
            kw.update(paged_block_size=int(opts.paged_block_size), paged_pool_tokens=int(size["paged_pool_tokens"]),
                      paged_impl=opts.paged_impl)
        if quant:
            import ds_kv8 as K
            kw["prefill_step"] = min(int(opts.prefill_step), K.COMPRESSED_PREFILL_STEP)
        e = cls(setup.b, setup.piece, list(setup.stop_ids), int(setup.seed), setup.make_rec, vecs=vecs, **kw)
        if quant:
            e = K.cap_prefill(e, K.READMIT_CAP)            # the bounded quantized prefill transient
        if opts.paged():
            from . import policy
            policy.apply(e, park=opts.park, readmit=opts.readmit)
        e.stats["sand_engine"] = opts.label()
        yield e


def kernel_of(family: str, opts: EngineOpts, stats: dict) -> str:
    """The decode attention that ran: 'padded-sdpa', 'ref' (CPU reference), 'paged-bf16', or the quantized kernel's
    stamp as the engine recorded it."""
    if not opts.paged():
        return "padded-sdpa"
    if stats.get("paged_impl") == "ref":
        return "ref"
    if opts.kv_cache == "bf16":
        return "paged-bf16"
    return str(stats.get("qpaged_kernel"))


def check_after(stats: dict, opts: EngineOpts, family: str = "qwen3") -> None:
    """No silent fallback: a quantized paged pass must have run the quantized paged engine, written quantized KV and (on
    the GPU) the selected kernel; no paged pass may leak pool blocks."""
    if opts.paged() and opts.kv_cache != "bf16" and stats.get("decode_tokens", 0) > 0:
        import ds_paged_q as QP
        QP.require_quantized_run(stats, opts.scheme())
        if stats.get("paged_impl") == "metal":
            from . import kernels
            want = kernels.stamp(family, BITS[opts.kv_cache])
            if stats.get("qpaged_kernel") != want:
                raise RuntimeError(f"SAND_FAIL the pass ran kernel {stats.get('qpaged_kernel')}, not {want}")
    if opts.paged() and stats.get("paged_leak_blocks"):
        raise RuntimeError(f"SAND_FAIL the paged pool leaked {stats['paged_leak_blocks']} blocks")


def for_split(opts: EngineOpts, split: str) -> EngineOpts:
    """opts for a run on `split`. On the paper machine, a validation run of the runtime ladder's cell (GSM8K x
    Qwen3-1.7B) with no sizing flag is the tab:speeda1 cell: the ladder's sizes (sizing.plan), the engine's own
    scheduling (sizing.LADDER_POLICY) and two timed halves. Explicit --park / --readmit / --fallback-order flags are
    honoured, with a loud note that the run then differs from the paper's ladder."""
    from . import sizing
    o = dataclasses.replace(opts, split=split)
    untouched = (opts.rows is None and opts.fallback_rows is None and opts.kv_budget is None
                 and opts.mem_line_gib is None)
    if opts.model and untouched and sizing.paper_device() and sizing.ladder_cell(opts.model, opts.task, split):
        keep = {k: v for k, v in sizing.LADDER_POLICY.items() if k not in opts.explicit_policy}
        differ = {k: getattr(opts, k) for k in opts.explicit_policy if getattr(opts, k) != sizing.LADDER_POLICY.get(k)}
        if differ:
            print(f"SAND_WARN {'=' * 10} explicit policy {differ} on the tab:speeda1 ladder cell: the paper's ladder ran "
                  f"{sizing.LADDER_POLICY}; this run's timings will differ from the paper's {'=' * 10}", flush=True)
        o = dataclasses.replace(o, ladder=True, **keep)
    return o


def replace(opts: EngineOpts, **kw) -> EngineOpts:
    return dataclasses.replace(opts, **kw)

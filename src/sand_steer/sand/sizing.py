"""Memory-fit sizing: per pass, the number of concurrent rows and the KV token budget.

Paged engine (QuickSAND), a simplified form of the research deploy rule ("Rule A"): the same per-pass rows; the
budget rule is simpler and more conservative (the research sized each pass with its calibrated per-model memory model
at a 10.0 GiB line and refused any size whose refit footprint exceeded 9.2 GiB; here the refit footprint alone must stay
at or below the line, 9.0 GiB on 16 GB, which gives somewhat smaller budgets):
  * rows per pass: the draft pass and the thinking-on fallback pass have their own row counts (RULE_A_ROWS, chosen
    per task and model on the M2 Pro; other models: 48 / 32). `--rows` / `--fallback-rows` override them;
  * KV budget: the largest multiple of 500 tokens whose PREDICTED peak footprint stays at or below the memory line,
        footprint = W + (budget + 64 rows) x kv_bytes_per_token x f + C + r x rows  [+ the quantized prefill transient]
    (W weights, C fixed overhead, r per-row overhead: the research refit on the M2 Pro; f = the KV cache's bytes
    relative to bf16, e.g. 0.53 for 8-bit). `--kv-budget` overrides it;
  * pool = budget + 2 blocks per row; fail line = the pool; admission waves = rows.
Padded engine (SAND-base): the registry's rows and admission (capped by `--rows`), the largest 500-token budget whose
predicted footprint at budget + max(2,000, 256 rows) fits the line; fail line = budget + 2,000.

On the paper's machine (16 GB), with no sizing flag set, every cell the research ran uses the research run's own
per-pass sizes (RESEARCH_SIZES, copied from the stored runs: rows and KV budget per task x model x cache), and the
padded bf16 engine uses the registry's decoder profile (sm_core MODELS[...]["decoder"]["main"]) that decoded the paper's
stored rows, so that batch shapes, and with them bf16 numerics, are the paper's. The fitted rule below is used only on
other machines, for cells the research did not run, or when --rows / --kv-budget / --mem-line-gib is set.
RESEARCH_SIZES are the TEST-split deploy runs (paper tab:runtimegsm / tab:runtimemath). On the validation split, GSM8K x
Qwen3-1.7B gets the runtime ladder's sizes instead (LADDER_SIZES, paper tab:speeda1), run without the deploy policy.

The memory line defaults to 9/16 of the device's memory (9.0 GiB on the paper's 16 GB M2 Pro, which itself kept
0.2 GiB under a 9.2 GiB measured gate); `--mem-line-gib` sets it. The in-process memory guard runs at line + 0.5
(soft: shrink the budget) and line + 1.5 GiB (hard: fail loudly).
"""
from __future__ import annotations

import os
from typing import Dict, Optional

LINE_FRACTION = 9.0 / 16.0
GUARD_SOFT, GUARD_HARD = 0.5, 1.5
STEP = 500
BLOCK = 32
PADDED_FAIL_PAD = 2000
PADDED_GROW = 256
# (task, model) -> (draft-pass rows, fallback-pass rows)
RULE_A_ROWS = {("gsm8k", "qwen3-1.7b"): (48, 32), ("math", "qwen3-1.7b"): (48, 32),
               ("gsm8k", "qwen3-0.6b"): (64, 48), ("math", "qwen3-0.6b"): (64, 32),
               ("gsm8k", "minicpm5-1b"): (64, 64), ("math", "minicpm5-1b"): (64, 32)}
DEFAULT_ROWS = (48, 32)
# footprint refit (GiB): W weights, C fixed, r per row, kv bytes per cached token (all layers, K and V, bf16)
FP_FIT = {"qwen3-1.7b": dict(W=3.20, C=1.15, r=0.0085, kv=114688 / 2 ** 30),
          "qwen3-0.6b": dict(W=1.108, C=1.10, r=0.0085, kv=114688 / 2 ** 30),
          "minicpm5-1b": dict(W=2.012, C=1.20, r=0.010, kv=24576 / 2 ** 30)}
# The research deploy runs' per-pass sizes, (task, model, scheme) -> {pass: (rows, kv_budget)}; admission = rows,
# pool = fail line = budget + 2 blocks per row (the stored eff_t6d / eff_t6g8 results' keys).
RESEARCH_SIZES = {
    ("gsm8k", "qwen3-1.7b", "bf16"): dict(drafts=(48, 31500), fallback=(32, 33500)),
    ("gsm8k", "qwen3-1.7b", "kv8"): dict(drafts=(48, 56500), fallback=(32, 59500)),
    ("gsm8k", "qwen3-1.7b", "kv4rot"): dict(drafts=(48, 95500), fallback=(32, 100000)),
    ("math", "qwen3-1.7b", "bf16"): dict(drafts=(48, 31500), fallback=(32, 33500)),
    ("math", "qwen3-1.7b", "kv8"): dict(drafts=(48, 53500), fallback=(32, 56500)),
    ("math", "qwen3-1.7b", "kv4rot"): dict(drafts=(48, 90000), fallback=(32, 94500)),
    ("gsm8k", "qwen3-0.6b", "bf16"): dict(drafts=(64, 45500), fallback=(48, 49000)),
    ("gsm8k", "qwen3-0.6b", "kv8"): dict(drafts=(64, 84000), fallback=(48, 89500)),
    ("math", "qwen3-0.6b", "bf16"): dict(drafts=(64, 45500), fallback=(32, 52500)),
    ("math", "qwen3-0.6b", "kv8"): dict(drafts=(64, 81000), fallback=(32, 91500)),
    ("math", "qwen3-0.6b", "kv4rot"): dict(drafts=(64, 136500), fallback=(32, 152500)),
    ("gsm8k", "minicpm5-1b", "bf16"): dict(drafts=(64, 181000), fallback=(64, 181000)),
    ("gsm8k", "minicpm5-1b", "kv8"): dict(drafts=(64, 319000), fallback=(64, 319000)),
    ("math", "minicpm5-1b", "bf16"): dict(drafts=(64, 181000), fallback=(32, 213000)),
    ("math", "minicpm5-1b", "kv8"): dict(drafts=(64, 305500), fallback=(32, 361500)),
}
# The validation-split runtime ladder (paper tab:speeda1; research kv8_a1 / kv8_a1v3, GSM8K val x Qwen3-1.7B): one size
# for every pass, (engine, scheme) -> (rows, kv_budget, fail line); admission = the registry's 24; paged pool = budget + 2
# blocks per row; NO deploy policy (the engine's own park / re-admission, fallback by prompt length).
LADDER_SIZES = {
    ("padded", "bf16"): (48, 28000, 37000), ("padded", "kv8"): (48, 49000, 64000),
    ("padded", "kv4rot"): (48, 80500, 105000),
    ("paged", "bf16"): (48, 28000, 37000), ("paged", "kv8"): (48, 50000, 64000),
    ("paged", "kv4rot"): (48, 85000, 105000),
}
LADDER_CELL = ("gsm8k", "qwen3-1.7b")
LADDER_ADMIT = 24
LADDER_POLICY = dict(park="longest", readmit="engine", fallback_order="prompt")
PAPER_DEVICE_GIB = 16.0
N_Q_HEADS = 16                       # the quantized prefill transient's query heads (all three models)


def device_memory_gib() -> float:
    try:
        import mlx.core as mx
        return float(mx.device_info()["memory_size"]) / 2 ** 30
    except Exception:                                    # noqa: BLE001
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / 2 ** 30


def mem_line(line_gib: Optional[float] = None) -> float:
    return float(line_gib) if line_gib else round(LINE_FRACTION * device_memory_gib(), 3)


def fp_terms(model: str) -> dict:
    if model in FP_FIT:
        return dict(FP_FIT[model])
    import sm_core as SC                                 # any other registry model: weights + exact KV bytes
    m = SC.model(model)
    return dict(W=float(m["weights_bytes"]) / 2 ** 30, C=1.2, r=0.010, kv=SC.kv_token_bytes(m) / 2 ** 30)


def kv_factor(scheme: str, n_layers: int) -> float:
    if scheme == "bf16":
        return 1.0
    import ds_kv8 as K
    return float(K.kv_factor(scheme, int(n_layers)))


def quant_prefill_gib(scheme: str, on_cap: int) -> float:
    if scheme == "bf16":
        return 0.0
    import ds_kv8 as K
    return float(K.quant_prefill_gib(N_Q_HEADS, kl=int(on_cap)))


def footprint(model: str, budget: int, rows: int, fac: float = 1.0, qtr: float = 0.0) -> float:
    c = fp_terms(model)
    return round(c["W"] + (int(budget) + 64 * int(rows)) * c["kv"] * fac + c["C"] + c["r"] * int(rows) + qtr, 3)


def largest_budget(pred, line: float) -> int:
    """The largest multiple of STEP with pred(budget) <= line."""
    hi = 1000
    while pred(hi) <= line and hi < 10 ** 7:
        hi *= 2
    b = hi // STEP * STEP
    while b > STEP and pred(b) > line:
        b -= STEP
    if pred(b) > line:
        raise SystemExit(f"SAND_FAIL no KV budget fits the {line} GiB memory line (predicted {pred(b)} GiB at "
                         f"{b} tokens): lower --rows or raise --mem-line-gib")
    return int(b)


def task_key(task: str) -> str:
    return "math" if task.startswith("math") else "gsm8k"


def ladder_cell(model: str, task: str, split: str) -> bool:
    return split == "val" and (task_key(task), model) == LADDER_CELL


def paper_device(device_gib: Optional[float] = None) -> bool:
    g = device_memory_gib() if device_gib is None else float(device_gib)
    return abs(g - PAPER_DEVICE_GIB) <= 1.0


def plan(model: str, task: str, engine: str, scheme: str, n_layers: int, on_cap: int,
         rows: Optional[int] = None, fallback_rows: Optional[int] = None, kv_budget: Optional[int] = None,
         line_gib: Optional[float] = None, registry_rows: Optional[tuple] = None,
         registry_profile: Optional[dict] = None, device_gib: Optional[float] = None,
         split: str = "test") -> Dict[str, dict]:
    """{"drafts": size, "fallback": size, "line_gib": line, "source": ...}; size = engine kwargs (max_rows, admit_rows,
    kv_budget, kv_fail_token_rows, paged_pool_tokens) + predicted_gib."""
    line = mem_line(line_gib)
    fac = kv_factor(scheme, n_layers)
    qtr = quant_prefill_gib(scheme, on_cap)
    out: Dict[str, dict] = dict(line_gib=line, kv_factor=round(fac, 4), source="fit")
    untouched = rows is None and fallback_rows is None and kv_budget is None and line_gib is None
    if untouched and paper_device(device_gib) and ladder_cell(model, task, split):
        r, b, fail = LADDER_SIZES[(engine, scheme)]
        for pn in ("drafts", "fallback"):
            out[pn] = dict(max_rows=r, admit_rows=LADDER_ADMIT, kv_budget=b, kv_fail_token_rows=fail,
                           paged_pool_tokens=b + 2 * r * BLOCK, predicted_gib=footprint(model, b, r, fac, qtr))
        out["source"] = "ladder"
        return out
    if untouched and paper_device(device_gib):
        rs = RESEARCH_SIZES.get((task_key(task), model, scheme)) if (engine == "paged" and split == "test") else None
        if rs is not None:
            for pn, (r, b) in rs.items():
                pool = b + 2 * r * BLOCK
                out[pn] = dict(max_rows=r, admit_rows=r, kv_budget=b, kv_fail_token_rows=pool, paged_pool_tokens=pool,
                               predicted_gib=footprint(model, b, r, fac, qtr))
            out["source"] = "research"
            return out
        if engine == "padded" and scheme == "bf16" and registry_profile:      # the stored rows' profile, any split
            z = {k: int(registry_profile[k]) for k in ("max_rows", "admit_rows", "kv_budget", "kv_fail_token_rows")}
            for pn in ("drafts", "fallback"):
                out[pn] = dict(z, predicted_gib=None)
            out["source"] = "registry"
            return out
    if engine == "paged":
        rd, rf = RULE_A_ROWS.get((task_key(task), model), DEFAULT_ROWS)
        rd = int(rows or rd)
        rf = int(fallback_rows or (rows if rows else rf))
        for pn, r in (("drafts", rd), ("fallback", rf)):
            b = int(kv_budget) if kv_budget else largest_budget(lambda B, r=r: footprint(model, B, r, fac, qtr), line)
            pool = b + 2 * r * BLOCK
            out[pn] = dict(max_rows=r, admit_rows=r, kv_budget=b, kv_fail_token_rows=pool, paged_pool_tokens=pool,
                           predicted_gib=footprint(model, b, r, fac, qtr))
    else:
        r0, a0 = registry_rows or (48, 24)
        r = int(rows or r0)
        a = min(int(a0), r)
        for pn in ("drafts", "fallback"):
            rr = int(fallback_rows) if (pn == "fallback" and fallback_rows) else r
            aa = min(a, rr)

            def pred(B, rr=rr):
                return footprint(model, int(B) + max(PADDED_FAIL_PAD, PADDED_GROW * rr), rr, fac, qtr)
            b = int(kv_budget) if kv_budget else largest_budget(pred, line)
            out[pn] = dict(max_rows=rr, admit_rows=aa, kv_budget=b, kv_fail_token_rows=b + PADDED_FAIL_PAD,
                           predicted_gib=pred(b))
    for pn in ("drafts", "fallback"):
        if out[pn]["predicted_gib"] > line:
            print(f"SAND_WARN {pn} pass: predicted footprint {out[pn]['predicted_gib']} GiB is above the "
                  f"{line} GiB memory line (--kv-budget / --rows set by hand)", flush=True)
    return out


def guard_lines(line: float) -> dict:
    return dict(mem_soft_gib=round(line + GUARD_SOFT, 3), mem_hard_gib=round(line + GUARD_HARD, 3))

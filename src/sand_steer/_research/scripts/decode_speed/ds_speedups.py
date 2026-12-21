"""decode_speed rev 3: the exact SPEEDUP switches for the queued SAND stages (user, 2026-12-08: "Whenever the speed up
does not change the result, run it as a replacement for queued sand runs").

Switches (DS_SPEEDUPS="paged,f1,f2"; empty = nothing changes), each for ONE model family:
  paged  qwen3   ds_paged.PagedKVMixin on the family's sm_mlx engine class (sm_mlx.engine_class("qwen3"))
  f1     gemma4  MLX_SDPA_D512_MIN_KL=0: the fused D512 decode kernel with array masks
  f2     qwen3.5 ds_q35_plan.uniform_plan(): left-padded decode stays on mlx_vlm's ragged kernel
No switch enters any key: the stage code is not edited (the launcher patches module attributes at runtime; the
engine_class wrapper carries __wrapped__, so inspect.getsource -- which the stage keys hash -- sees the original).

Adoption rule (user): a switch is used for a (MODEL, STAGE) only if that pair's GPU parity check PASSED under the
sm_parity near-tie rule (greedy tokens may differ only at explained near-ties; every flip reported), with the switch
proven live, on the CURRENT speedup code and MLX (fingerprint) -- `gate()` reads outputs/decode_speed:
parity_<switch>_<stage>_<model>.json (ds_check --step parity --stage: the stage's engine, prompts and cap; the stage
queues run it before the model's gpu_check), plus kernel.json + engine.json for paged. Missing, failed or stale ->
the queue runs the model on the baseline (DS_FALLBACK) or the launcher refuses (DS_FAIL).

No mixing within a table: the engine VARIANT is recorded per STORE (think_core.RecordStore, every stage's resumable
store) in <store>.ds_variant.json -- metadata, never a key; none = baseline. Before a process first appends to a store,
`check_store` refuses (DS_VARIANT_FAIL) to resume / extend a store written under another variant, or to start a store
whose table (same directory, same decode code) already holds rows under another variant. So a switch applies only to
tables that have not started; tables under other decode keys (e.g. the 0.8B's old card-settings stores) are separate.
Read-only use of stored rows (reference rows, reports) is never affected. With DS_SPEEDUPS empty the queues refuse a
model that has any such sidecar (`marked`).
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from typing import Dict, List, Optional, Sequence

SWITCH_FAMILY = {"paged": "qwen3", "f1": "gemma4", "f2": "qwen3.5", "q35prof": "qwen3.5", "q35xl": "qwen3.5"}
PROFILE_SWITCHES = ("q35prof", "q35xl")          # rev 17: scheduling profiles (not table variants); mutually exclusive
ENGINE_SWITCHES = ("paged", "f1", "f2")          # change the engine: a table VARIANT (fresh tables only)
FP_FILES = {"paged": ("ds_paged.py",), "f2": ("ds_q35_plan.py",), "f1": (), "q35prof": (), "q35xl": ()}   # own code

# q35prof (rev 4, user priority 2026-12-08): larger decoder profiles for the Qwen3.5 2B / 0.8B. SCHEDULING ONLY: the
# same engine and kernels, more rows per batch (batch composition already varies under continuous refill / parks);
# the profile is in NO data key (pass_spec, step0_key, decode_consts, SMM mcode) -- only in the gpu_check key, so the
# model's gpu_check re-probes at the new profile. Not a table variant: it may apply to a RUNNING model at a step
# boundary. Derivation (README "q35prof"): live 2B 13.5 KB per token-row (kv_eff ~1.1), the registry's conservative
# 2.25 still predicts <= 10.08 GiB (2B) / 8.7 GiB (0.8B) at these fail lines (sm_core.memory_estimate).
Q35_PROFILES = {        # rev 7: sized by the measured two-term model below (job peak <= 8.3 GiB in every gate leg)
    "qwen3.5-2b": dict(on_rows=12, decoder=dict(
        main=dict(max_rows=12, admit_rows=2, kv_budget=150000, kv_fail_token_rows=180000),
        retry=dict(max_rows=8, admit_rows=8, kv_budget=90000, kv_fail_token_rows=120000))),     # = the registry main
    "qwen3.5-0.8b": dict(on_rows=12, decoder=dict(
        main=dict(max_rows=12, admit_rows=2, kv_budget=180000, kv_fail_token_rows=220000),
        retry=dict(max_rows=8, admit_rows=8, kv_budget=90000, kv_fail_token_rows=120000))),
}

# rev 7 (live gate MEM_ABORT, 16 rows x 180k: job 9.33 GiB + swap): the memory model, fitted on the live data
# (GiB, memguard / FootprintPoll):  peak = BASE + KV_TR * token_rows + ROW * rows + WAVE * admit_rows * longest_prompt
#   KV_TR  1.14e-5  (12.25 KB / token-row: the live 2B mlx_active slope)
#   ROW    0.042    (GDN state update double buffer 2 x 19.5 MB + sampling / presence buffers ~6 MB per row)
#   WAVE   1.49e-5  per (admitted row x prompt key): the admission wave's prefill -- MLX runs D 256 prefill UNFUSED
#                   (use_fallback, A1): bf16 scores + softmax, 8 q heads x 512-column chunk x K x 2 x 2 B per row
#   BASE   2B 4.10 / 0.8B 2.99 (footprint intercepts of the live QG_MEM lines)
# Reproduces: live 2B 4 rows / 88.7k -> 5.28 (5.26 measured); gate at-cap 5 x 32,640 in one wave -> 8.70 (8.78);
# gate 16 rows x 9.3k at 180k in one wave -> 9.05 and rising (aborted at 9.33). The term the old model missed is WAVE:
# admit_rows bounds it (2 rows per admission wave).
# rev 8 (rev 7 audit M2): + the MLX buffer CACHE (31% of live samples carry ~0.93-1.04 GiB: footprint 6.05-6.20 at
# the same load as 5.16-5.27) and a +0.3 GiB model-error margin. q35prof caps the cache at CACHE_LIMIT_GIB with
# mx.set_cache_limit (MLX v0.32.4 allocator.cpp: it only sets max_pool_size_, i.e. whether a freed buffer is pooled or
# released -- memory only, no value change; no key reads it).
MEM_MODEL = dict(kv_tr=1.14e-5, row=0.042, wave=1.49e-5, base={"qwen3.5-2b": 4.10, "qwen3.5-0.8b": 2.99},
                 cache_uncapped=1.05, margin=0.3)
CACHE_LIMIT_GIB = 0.25

# rev 17 (live: the 2B on q35prof holds only 4 rows in the long-row tail -- 4 x ~31k = ~131k of the 150k budget at
# 5.77 GiB footprint: admission is BUDGET-bound): q35xl, a SEPARATE larger-budget profile switch (own table, gate file
# q35xl_<model>.json, fingerprint; q35prof's table / functions / fingerprint are untouched). Sized with MEM_MODEL above
# in its single-phase worst case (a 2-row admission wave of cap-length prompts at the FAIL line, the cache at its
# clamp, + margin), i.e. the shape the gate's forced readmit_wave leg runs:
#   peak = BASE + 1.14e-5 * fail + 0.042 * max_rows + 1.49e-5 * 2 * 32,768 + 0.25 + 0.3        (wave term = 0.976)
#   rev 21c (user-approved: the 11.0 GiB pass line; the in-process guard's hard line 11.5 / soft 10.5 under q35xl;
#   memguard 12.5 GB + swap rule unchanged): both profiles re-sized to a worst case <= 11.0 at max_rows 16
#   rev 21e: ALSO <= 11.0 under sand_models rev 32.2's sm_core.mem_peak (13.5 KB / token-row slope, the switch's
#   admission cap 2 and cache clamp 0.25; for the 0.8B the conservative 2 x 33,024 wave): 2B 351,000 -> 10.999,
#   0.8B 461,000 -> 10.992 (the rev 21c 412k / 509k predicted 11.77 / 11.11 there). This model then gives:
#   2B  : 4.10 + 1.14e-5 * 351,000 (4.001) + 0.042 * 16 (0.672) + 0.976 + 0.55 = 10.299  (budget 345,000)
#   0.8B: 2.99 + 1.14e-5 * 461,000 (5.255) + 0.042 * 16 (0.672) + 0.976 + 0.55 = 10.443  (budget 455,000)
#   (rev 21c: 2B 412,000 / 406,000 -> 10.995; 0.8B 509,000 / 503,000 -> 10.991)
#   (history, rev 18 at the old 8.22 line:)
#   2B  : 4.10 + 1.14e-5 * 183,000 (2.086) + 0.042 * 12 (0.504) + 0.976 + 0.55 = 8.216 <= 8.22
#         (16 rows: 8.3 - 4.10 - 0.672 - 0.976 - 0.55 = 2.002 GiB -> fail <= 175.6k, below q35prof's 180k: no gain; so
#         12 rows.) Budget (review MAJOR 2: the engine's own admission rule): a row counts kv_slots + state_tok (1,590
#         GDN token-equivalents) and admission uses glen = cap_round(capacity + 256); at the cap a row reaches
#         32,768 + 256 + 1,590 = 34,614 -> glen 35,072; 5 x 35,072 = 175,360 <= 177,000 (and parking's projection
#         5 x (34,614 + 256) = 174,350 <= 177,000), where q35prof's 150k holds 4 such rows. The memory worst case is set
#         by the fail line (183k; budget 177k < fail: 5 cap rows, a 6th would need 6 x 35,072 = 210,432), so the budget
#         does not move the 8.216.
#   0.8B: 2.99 + 1.14e-5 * 265,000 (3.021) + 0.042 * 16 (0.672) + 0.976 + 0.55 = 8.209 <= 8.22  (16 rows, budget 240k)
Q35XL_PROFILES = {
    "qwen3.5-2b": dict(on_rows=16, decoder=dict(
        main=dict(max_rows=16, admit_rows=2, kv_budget=345000, kv_fail_token_rows=351000),
        retry=dict(max_rows=8, admit_rows=8, kv_budget=90000, kv_fail_token_rows=120000))),
    "qwen3.5-0.8b": dict(on_rows=16, decoder=dict(
        main=dict(max_rows=16, admit_rows=2, kv_budget=455000, kv_fail_token_rows=461000),
        retry=dict(max_rows=8, admit_rows=8, kv_budget=90000, kv_fail_token_rows=120000))),
}
Q35_WAVE_PROMPT = 32768          # the worst admission-wave prompt (a re-admitted cap-length row)


def profile_table(switch: str) -> dict:
    """rev 17: the profile table of a scheduling-profile switch (q35prof / q35xl)."""
    return {"q35prof": Q35_PROFILES, "q35xl": Q35XL_PROFILES}[switch]


def q35xl_worst_gib(model: str) -> float:
    """The single-phase worst case of the q35xl profile (see Q35XL_PROFILES)."""
    m = Q35XL_PROFILES[model]["decoder"]["main"]
    return q35_peak_gib(model, m["max_rows"], m["admit_rows"], m["kv_fail_token_rows"], Q35_WAVE_PROMPT)


def q35_peak_gib(model: str, rows: int, admit: int, token_rows: int, longest_prompt: int,
                 cache_gib: Optional[float] = None, margin: bool = True) -> float:
    """Predicted job peak (GiB). cache_gib: the MLX cache term (default: the q35prof cap); margin: + 0.3 GiB."""
    m = MEM_MODEL
    cache = CACHE_LIMIT_GIB if cache_gib is None else cache_gib
    return (m["base"][model] + m["kv_tr"] * token_rows + m["row"] * rows
            + m["wave"] * min(admit, rows) * longest_prompt + cache + (m["margin"] if margin else 0.0))


def fingerprint(switch: str = "paged") -> dict:
    """What a check result is valid for: sha1 of THIS switch's code (paged: ds_paged.py; f2: ds_q35_plan.py; f1: none,
    an env var) + the mlx / mlx_vlm versions. ds_check writes it into every gate file (kernel / engine: paged's);
    gate() requires the current one, so editing one switch's code never stales another switch's checks."""
    import hashlib
    from importlib.metadata import version
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1(switch.encode())
    if switch == "q35xl":                   # rev 17: its own table and enforcing code (q35prof's hash is unchanged)
        import inspect
        h.update(json.dumps(dict(profiles=Q35XL_PROFILES, cache_gib=CACHE_LIMIT_GIB, model=MEM_MODEL,
                                 wave_prompt=Q35_WAVE_PROMPT, parity_baseline=Q35_PROFILES,    # review MINOR 5
                                 guard=Q35XL_GUARD),
                            sort_keys=True, default=str).encode())
        for fn in (q35xl_profile, admission_cap, cache_limit, current_cache_limit, q35_peak_gib):
            h.update(inspect.getsource(fn).encode())
    if switch == "q35prof":                 # rev 9 (audit S2): the table AND the code that enforces it
        import inspect
        h.update(json.dumps(dict(profiles=Q35_PROFILES, cache_gib=CACHE_LIMIT_GIB, model=MEM_MODEL), sort_keys=True,
                            default=str).encode())
        for fn in (q35_profile, admission_cap, cache_limit, current_cache_limit, q35_peak_gib):
            h.update(inspect.getsource(fn).encode())
    for f in FP_FILES[switch]:
        with open(os.path.join(here, f), "rb") as fh:
            h.update(fh.read())
    v = {}
    for pkg in ("mlx", "mlx-vlm"):
        try:
            v[pkg] = version(pkg)
        except Exception:                    # noqa: BLE001
            v[pkg] = None
    return dict(code=h.hexdigest()[:16], **v)


class SpeedupFail(RuntimeError):
    pass


def parse(s: Optional[str]) -> List[str]:
    out = [x.strip() for x in (s or "").replace(" ", ",").split(",") if x.strip()]
    bad = [x for x in out if x not in SWITCH_FAMILY]
    if bad:
        raise SpeedupFail(f"DS_FAIL unknown speedup switch(es) {bad}; known {sorted(SWITCH_FAMILY)}")
    if len(set(out) & set(PROFILE_SWITCHES)) > 1:
        raise SpeedupFail(f"DS_FAIL q35prof and q35xl are exclusive (both replace the Qwen3.5 profile); pick one")
    return sorted(set(out))


def applicable(switches: Sequence[str], family: str) -> List[str]:
    return sorted(s for s in switches if SWITCH_FAMILY[s] == family)


def variant(switches: Sequence[str], family: str) -> str:
    a = [s for s in applicable(switches, family) if s in ENGINE_SWITCHES]   # q35prof: scheduling, not a variant
    return "ds:" + "+".join(a) if a else "baseline"


def _load(path):
    try:
        return json.load(open(path))
    except Exception:                    # noqa: BLE001
        return None


def _fp_ok(d: dict, fp: dict) -> bool:
    return isinstance(d, dict) and d.get("fingerprint") == fp


def _global_paged(ds_out: str, fp: dict) -> Optional[str]:
    """paged's model-independent prerequisites (audit M3): kernel.json (0 failed) and engine.json ok -- the multi-row
    GPU engine parity (forks / CoW, pushes, refill waves + parks under the guard, pinned restarts, clones) -- both
    under the current fingerprint. None = ok, else the reason."""
    for f, test in (("kernel.json", lambda d: d.get("failed", 1) == 0), ("engine.json", lambda d: d.get("ok") is True)):
        d = _load(os.path.join(ds_out, f))
        if d is None:
            return f"{f} missing (decode_speed's kernel_fp / engine_fp steps not run)"
        if not _fp_ok(d, fp):
            return f"{f} was written for other speedup code / MLX (stale fingerprint)"
        if not test(d):
            return f"{f}: failed"
    return None


def parity_file(switch: str, stage: str, model: str, ds_out: str = "outputs/decode_speed") -> str:
    return os.path.join(ds_out, f"parity_{switch}_{stage}_{model}.json")


def check_result(switch: str, model: str, stage: str, ds_out: str = "outputs/decode_speed") -> dict:
    """{ok, why} for `switch` on (model, STAGE) (rev 4, audit M2): parity_<switch>_<stage>_<model>.json passed (the
    stage's own engine / prompts / cap; sm_parity near-tie rule; switch proven live) under the CURRENT fingerprint;
    paged also needs the global kernel.json + engine.json (audit M3)."""
    fp = fingerprint(switch)
    if switch in PROFILE_SWITCHES:
        # rev 5 (audit S2): ONE check per model serves sand_models AND sand_math500_models (stated reuse, the cheaper
        # correct route): SMM builds the SAME state class / engine (MathMixin over Q35CardSt -> sm_q35's engine and
        # guard) from the SAME registry entry, so the profile, rows and fail line are identical; the forced memory
        # shapes fill the FAIL LINE (cap-independent: SMM's 16,384 cap only allows more, shorter rows, which the
        # max_rows / mixed shapes cover), the parity is a batch-composition check of that engine, and SMM's own
        # gpu_check re-probes at the profile (its check key holds dec / on_rows) before any SMM decode.
        if stage not in ("sand_models", "sand_math500_models"):
            return dict(ok=False, why=f"{switch} has no check for stage {stage}")
        p = os.path.join(ds_out, f"{switch}_{model}.json")
        d = _load(p)
        if model not in profile_table(switch):
            return dict(ok=False, why=f"no {switch} profile for {model}")
        if d is None:
            return dict(ok=False, why=f"{p} missing (ds_check --step {switch} --model {model})")
        if not _fp_ok(d, fp):
            return dict(ok=False, why=f"{p} was written for another profile / MLX (stale fingerprint)")
        if d.get("ok") is not True:
            return dict(ok=False, why=f"{p}: memory or parity check failed")
        return dict(ok=True, why="", flips=d.get("explained_flips"))
    if switch == "paged":
        why = _global_paged(ds_out, fp)
        if why:
            return dict(ok=False, why=why)
    p = parity_file(switch, stage, model, ds_out)
    d = _load(p)
    if d is None:
        return dict(ok=False, why=f"{p} missing (ds_check --step parity --stage {stage} --switch {switch} --model {model})")
    if not _fp_ok(d, fp):
        return dict(ok=False, why=f"{p} was written for other speedup code / MLX (stale fingerprint)")
    if d.get("ok") is not True or d.get("switch_live") is not True:
        return dict(ok=False, why=f"{p}: parity failed or the switch was not proven live")
    return dict(ok=True, why="", flips=d.get("explained_flips"))


def gate(switches: Sequence[str], models: Dict[str, str], stage: str, ds_out: str = "outputs/decode_speed") -> List[str]:
    """For every (switch, model) with the switch applicable to the model's family (`models`: model -> family): a passed,
    current check for THIS stage. Returns loud lines (empty = ok)."""
    bad = []
    for m, fam in sorted(models.items()):
        for s in applicable(switches, fam):
            r = check_result(s, m, stage, ds_out)
            if not r["ok"]:
                bad.append(f"DS_FAIL speedup {s} for {stage}/{m}: {r['why']}")
    return bad


def gate_global(switches: Sequence[str], families: Sequence[str], ds_out: str = "outputs/decode_speed") -> List[str]:
    """Queue preflight: the model-independent prerequisites (paged: kernel.json + engine.json, current)."""
    if "paged" in switches and SWITCH_FAMILY["paged"] in families:
        why = _global_paged(ds_out, fingerprint("paged"))
        if why:
            return [f"DS_FAIL speedup paged: {why}"]
    return []


def table_variants(roots: Sequence[str], model: str, code: Optional[str], other: Optional[Dict] = None):
    """{variant: [stores]} over the record-bearing stores of this model's TABLE (header code == `code`; all stores of
    the model when code is None) under the stage roots. `other` (a dict) collects {code: n_stores} of record-bearing
    stores under OTHER codes (rows orphaned by a rekey: not part of the current table)."""
    out: Dict[str, List[str]] = {}
    for r in roots:
        for dp, _, fs in os.walk(os.path.join(r, model)):
            for f in fs:
                if not f.endswith(".jsonl"):
                    continue
                q = os.path.join(dp, f)
                spec, n = _store_info(q)
                if not n:
                    continue
                c = (spec or {}).get("code")
                if code is not None and c != code:
                    if other is not None:
                        other[c] = other.get(c, 0) + 1
                    continue
                out.setdefault(stored_variant(q), []).append(q)
    return out


def effective_variant(roots: Sequence[str], model: str, code: Optional[str], wanted: str):
    """(variant to run, reason). The user's rule: a switch applies only to tables that have not started. The table is
    the stores under the CURRENT decode key (rev 4, audit M1: rows under an older key -- e.g. gemma-4-e2b's 4 step0-probe
    rows under c93a89426d7a, current key 9290f4ba15af -- are orphaned by the rekey and are NOT part of it; the reason
    then says so loudly). A table already holding baseline rows FALLS BACK to the baseline (logged, not a failure); a
    table holding rows of another speedup variant (or mixed rows) cannot be extended (DS_VARIANT_FAIL)."""
    other: Dict = {}
    tv = table_variants(roots, model, code, other)
    have = set(tv)
    stale = (f"; old-key rows ignored ({sum(other.values())} store(s) under {sorted(map(str, other))})"
             if other else "")
    if not have:
        return wanted, ("fresh under the current key" if other else "fresh table") + stale
    if have == {wanted}:
        return wanted, "resume under the same variant" + stale
    if have == {"baseline"}:
        return "baseline", f"fallback: the table already holds baseline rows ({len(tv['baseline'])} store(s))" + stale
    raise SpeedupFail(f"DS_VARIANT_FAIL {model}: the table (code {code}) holds rows under {sorted(have)}; refusing to "
                      f"run it as {wanted!r} (no mixing within a table)")


def sidecar(path: str) -> str:
    return (path[:-len(".jsonl")] if path.endswith(".jsonl") else path) + ".ds_variant.json"


def _store_info(path: str):
    """(header spec or None, number of records) of a think_core.RecordStore JSONL file."""
    spec, n = None, 0
    try:
        with open(path) as fh:
            for i, line in enumerate(fh):
                if not line.strip():
                    continue
                if i == 0 and line.startswith('{"header"'):
                    try:
                        spec = json.loads(line)["header"]
                    except Exception:            # noqa: BLE001
                        spec = None
                    continue
                n += 1
    except OSError:
        pass
    return spec, n


def stored_variant(path: str) -> str:
    d = _load(sidecar(path))
    return (d or {}).get("variant", "baseline") if os.path.exists(sidecar(path)) else "baseline"


def check_store(path: str, spec: dict, n_records: int, var: str) -> None:
    """Before the FIRST append of this process to a store (safety net under effective_variant):
      * a store that already holds records must have been written under `var` (sidecar; none = baseline);
      * a store with no records must not START a table whose other stores (same directory, same decode code
        `spec["code"]`) hold records under another variant."""
    have = stored_variant(path)
    if n_records and have != var:
        raise SpeedupFail(f"DS_VARIANT_FAIL {path}: written under engine variant {have!r}; refusing to resume or "
                          f"extend it under {var!r} (no mixing within a table)")
    if not n_records:
        code = (spec or {}).get("code")
        d = os.path.dirname(path) or "."
        for f in sorted(os.listdir(d)):
            q = os.path.join(d, f)
            if not f.endswith(".jsonl") or q == path:
                continue
            sspec, sn = _store_info(q)
            if not sn or (code is not None and (sspec or {}).get("code") != code):
                continue
            sv = stored_variant(q)
            if sv != var:
                raise SpeedupFail(f"DS_VARIANT_FAIL {path}: the same table (decode code {code}) already holds records "
                                  f"under engine variant {sv!r} ({f}); refusing to add {var!r} rows (no mixing)")


def record_store_variant(path: str, var: str, info: Optional[dict] = None) -> None:
    """After a SUCCESSFUL append (review rev 3 #7: a crash before the first record leaves no stale label): a speedup
    variant is written to <store>.ds_variant.json; a baseline store carries none (a stale one is removed)."""
    sc = sidecar(path)
    if var == "baseline":
        if os.path.exists(sc):
            os.remove(sc)
        return
    if stored_variant(path) == var:
        return
    tmp = sc + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(variant=var, store=os.path.basename(path), since=time.strftime("%F %T"),
                       fingerprints={s: fingerprint(s) for s in var[3:].split("+")}, **(info or {})), fh,
                  indent=1, sort_keys=True)
    os.replace(tmp, sc)


def sidecar_fp_warning(path: str, var: str) -> Optional[str]:
    """rev 4 (review #8): a resumed speedup store whose rows were written by OTHER speedup code / MLX than now (both
    passed their parity gates): returned as a loud warning line (the rows are still exact under the near-tie rule)."""
    d = _load(sidecar(path)) or {}
    old = d.get("fingerprints")
    if var == "baseline" or not old:
        return None
    now = {s: fingerprint(s) for s in var[3:].split("+")}
    return None if old == now else (f"DS_WARN {path}: resumed under other speedup code / MLX than its first rows "
                                    f"({old} -> {now}); both passed their gates")


@contextmanager
def store_guard(var: str, info: Optional[dict] = None):
    """think_core.RecordStore.append: check_store before the first append per store, the sidecar after it."""
    import think_core as C
    orig = C.RecordStore.append
    seen = set()

    @functools.wraps(orig)
    def append(self, recs, _orig=orig):
        first = self.path not in seen
        if first:
            check_store(self.path, self.spec, len(self.records), var)
            w = sidecar_fp_warning(self.path, var) if len(self.records) else None
            if w:
                print(w, flush=True)
        out = _orig(self, recs)
        if first:
            record_store_variant(self.path, var, info)
            seen.add(self.path)
        return out
    C.RecordStore.append = append
    try:
        yield
    finally:
        C.RecordStore.append = orig


def marked(roots: Sequence[str], model: str) -> List[str]:
    """Sidecars of a model's stores under these roots (the OFF path refuses such a model)."""
    out = []
    for r in roots:
        for dp, _, fs in os.walk(os.path.join(r, model)):
            out += [os.path.join(dp, f) for f in fs if f.endswith(".ds_variant.json")]
    return out


@contextmanager
def applied(switches: Sequence[str], family: str, model: Optional[str] = None):
    """Apply the switches that belong to `family` for the duration (process-wide; restored on exit). q35prof needs
    the model (its registry entry's decoder profiles and on_rows are replaced)."""
    a = applicable(switches, family)
    with ExitStack() as st:
        if "q35prof" in a and "q35xl" in a:
            raise SpeedupFail("DS_FAIL q35prof and q35xl are exclusive")
        if "q35prof" in a and model in Q35_PROFILES:
            st.enter_context(q35_profile(model))
        if "q35xl" in a and model in Q35XL_PROFILES:
            st.enter_context(q35xl_profile(model))
        if "f1" in a:
            old = os.environ.get("MLX_SDPA_D512_MIN_KL")
            os.environ["MLX_SDPA_D512_MIN_KL"] = "0"

            def _restore(old=old):
                if old is None:
                    os.environ.pop("MLX_SDPA_D512_MIN_KL", None)
                else:
                    os.environ["MLX_SDPA_D512_MIN_KL"] = old
            st.callback(_restore)
        if "f2" in a:
            import ds_q35_plan as QP
            st.enter_context(QP.uniform_plan())
        if "paged" in a:
            st.enter_context(paged_engine_class())
        yield a


@contextmanager
def paged_engine_class():
    """sm_mlx.engine_class("qwen3") -> ds_paged.paged_class(<its class>); every other family unchanged. The wrapper's
    __wrapped__ is the original, so inspect.getsource (stage keys) is unchanged."""
    import sm_mlx as SM
    import ds_paged as DP
    orig = SM.engine_class
    if getattr(orig, "_ds_paged", False):
        yield
        return
    cache: Dict[type, type] = {}

    @functools.wraps(orig)
    def engine_class(family: str):
        c = orig(family)
        if family != "qwen3":
            return c
        if c not in cache:
            cache[c] = DP.paged_class(c)
        return cache[c]
    engine_class._ds_paged = True
    SM.engine_class = engine_class
    try:
        yield
    finally:
        SM.engine_class = orig


@contextmanager
def q35_profile(model: str):
    """sm_core.MODELS[model]'s decoder profiles + on_rows -> Q35_PROFILES[model] (the registry dict the stage states
    read at construction); restored on exit."""
    import sm_core as SC
    m = SC.MODELS[model]
    old = dict(decoder=m["decoder"], on_rows=m.get("on_rows"))
    new = Q35_PROFILES[model]
    m["decoder"] = {k: dict(v) for k, v in new["decoder"].items()}
    m["on_rows"] = new["on_rows"]
    try:
        with admission_cap(new["decoder"]["main"]["admit_rows"]), cache_limit(CACHE_LIMIT_GIB):
            yield new
    finally:
        m["decoder"], m["on_rows"] = old["decoder"], old["on_rows"]


@contextmanager
def q35xl_profile(model: str):
    """rev 17: as q35_profile, with Q35XL_PROFILES[model] (same admission cap width and cache clamp)."""
    import sm_core as SC
    m = SC.MODELS[model]
    old = dict(decoder=m["decoder"], on_rows=m.get("on_rows"))
    new = Q35XL_PROFILES[model]
    m["decoder"] = {k: dict(v) for k, v in new["decoder"].items()}
    m["on_rows"] = new["on_rows"]
    import sm_q35 as SQ
    orig_me = SQ.make_engine

    def make_engine(*a, **kw):      # rev 21c: the in-process guard's lines under q35xl (never lowered)
        kw["mem_soft_gib"] = max(float(kw.get("mem_soft_gib") or 0.0), Q35XL_GUARD["soft"])
        kw["mem_hard_gib"] = max(float(kw.get("mem_hard_gib") or 0.0), Q35XL_GUARD["hard"])
        return orig_me(*a, **kw)
    try:
        SQ.make_engine = make_engine
        with admission_cap(new["decoder"]["main"]["admit_rows"]), cache_limit(CACHE_LIMIT_GIB):
            yield new
    finally:
        SQ.make_engine = orig_me
        m["decoder"], m["on_rows"] = old["decoder"], old["on_rows"]


Q35XL_GUARD = dict(soft=10.5, hard=11.5)      # rev 21c: GiB; the pass line the profiles are sized to is 11.0
_CACHE = dict(target=None, orig=None)


@contextmanager
def cache_limit(gib: float):
    """rev 9 (rev 8 audit M1): the MLX buffer-cache limit for the duration, ENFORCED. MLXBackend.__init__ (sand_models'
    State.load) calls mx.set_cache_limit(1 GiB) after the launcher entered q35prof; so inside this context
    mx.set_cache_limit (and the deprecated mx.metal one) is CLAMPED to the target: any later call sets
    min(request, target). The first Qwen3.5 prefill asserts the effective limit (admission_cap) and logs it.
    Restored on exit."""
    import mlx.core as mx
    orig = _CACHE["orig"] or mx.set_cache_limit
    target = int(gib * 2 ** 30)
    metal = getattr(mx, "metal", None)
    orig_metal = getattr(metal, "set_cache_limit", None) if metal is not None else None

    def clamped(limit, _o=orig):
        t = _CACHE["target"]
        return _o(int(limit) if t is None else min(int(limit), t))
    old = orig(target)
    _CACHE.update(target=target, orig=orig)
    mx.set_cache_limit = clamped
    if orig_metal is not None:
        metal.set_cache_limit = clamped
    try:
        yield target
    finally:
        mx.set_cache_limit = orig
        if orig_metal is not None:
            metal.set_cache_limit = orig_metal
        _CACHE.update(target=None, orig=None)
        orig(old)


def current_cache_limit() -> int:
    """The effective MLX cache limit in bytes (MLX 0.32.4 has no getter: set_cache_limit returns the previous value, so
    it is read by a set-and-restore through the UNclamped function)."""
    import mlx.core as mx
    o = _CACHE["orig"] or mx.set_cache_limit
    prev = o(0)
    o(prev)
    return int(prev)


@contextmanager
def admission_cap(k: int):
    """rev 8 (rev 7 audit M1): EVERY admission path of the Qwen3.5 engines -- fresh groups, parked rows re-admitted,
    restarted rows -- ends in q35_mlx.Q35Engine._prefill(adm); bc_mlx.Engine.run caps only FRESH waves by admit_rows.
    Here one admission is prefilled in chunks of at most k distinct prompt prefixes (a chunk's prefill holds its rows'
    D256 prefill buffers at once: the WAVE memory term), and the chunks' caches are merged with the caches' own extend
    (as run() merges admissions). The same rows join the batch in the same order; the keyed per-row RNG keeps their
    draws (tokens equal an uncapped run up to batch-shape noise; exact on CPU fp32, tested)."""
    import q35_mlx as QM
    orig = QM.Q35Engine._prefill
    if getattr(orig, "_ds_cap", None) is not None:
        yield
        return

    def _prefill(self, specs, _orig=orig, _k=int(k)):
        if _CACHE["target"] is not None and not self.__dict__.get("_ds_cache_checked"):
            self.__dict__["_ds_cache_checked"] = True    # rev 9: before the first forward of the engine
            lim = current_cache_limit()
            if lim != _CACHE["target"]:
                raise SpeedupFail(f"DS_FAIL q35prof cache limit is {lim} B, not the intended {_CACHE['target']} B "
                                  f"(something reset mx.set_cache_limit outside the clamp)")
            print(f"DS_CACHE_LIMIT {lim} B ok (q35prof)", flush=True)
            self.stats["ds_cache_limit"] = lim
        chunks, cur, seen = [], [], set()
        for s in specs:
            key = tuple(s.tokens[:-1])
            if key not in seen and len(seen) >= _k:
                chunks.append(cur)
                cur, seen = [], set()
            seen.add(key)
            cur.append(s)
        if cur:
            chunks.append(cur)
        self.stats["ds_prefill_chunks"] = self.stats.get("ds_prefill_chunks", 0) + len(chunks)
        if len(chunks) == 1:
            return _orig(self, specs)
        caches, rows = _orig(self, chunks[0])
        for ch in chunks[1:]:
            c2, r2 = _orig(self, ch)
            for j in range(len(caches)):
                caches[j].extend(c2[j])
            del c2
            rows = list(rows) + list(r2)
            self.mx.eval([c.state for c in caches])
        return caches, rows
    _prefill._ds_cap = int(k)
    QM.Q35Engine._prefill = _prefill
    try:
        yield
    finally:
        QM.Q35Engine._prefill = orig

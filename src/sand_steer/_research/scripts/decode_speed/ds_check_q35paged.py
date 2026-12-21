"""decode_speed q35paged rev 2: the GPU checks of the paged Qwen3.5 engine (switch `paged35`, ds_paged_q35.py).
A NEW file: ds_check.py is imported for its helpers (state, stage_state, longest_val_ids, capture_restart_safe,
top_compact, cap_cache, write_json, EPS, CloneAt) and never edited.

Steps (README q35paged "GPU checks", in this order; every step is one process, `python -I`):
  kernel35        the D 256 / G 4 kernel vs the MLX reference, bf16 + fp32           -> OUT/kernel35.json
  engine35        padded (+ F2 in bf16) vs paged35, the SAND card engine, legs (a)-(h) below, one model and dtype per
                  run, the two engines run one after the other (never resident together), paged pool <= --pool-tokens
                                                                                  -> OUT/engine35_<model>_<dtype>.json
  engine35_summary  the gate file from the run: 0.8B bf16, all legs
                                                                                  -> OUT/engine35.json
  parity          the stage's engine / prompts / cap without and with paged35      -> OUT/parity_paged35_<stage>_<model>.json
  mem             memory legs under q35prof + paged35 (at_cap, max_rows, mixed, readmit_wave) + the refit numbers
                                                                                  -> OUT/q35paged_mem_<model>.json
SCOPE (user decision 2026-12-13): Qwen3.5-0.8B ONLY. No 2B step, file or leg; no speed replay (speed is measured on
the first chunk of the real loopfix thinking-on run, engine A/B). fp32 is an optional 0.8B run, not in the gate.
Legs of engine35 (each FAILS if its event did not happen):
  (a) greedy rows crossing 1,024 and 4,096 keys (max_len recorded)   (b) sampled forks on one prompt, paged_cow > 0
  (c) a residual push of 0.1 x ||h|| that changes tokens            (d) admission waves + parks, memory guard on
  (e) chunked re-admit (prefill 256 / chunk 128)                    (f) pinned restarts above the fail line
  (g) pool relief with a small pool                                 (h) controller clones incl. a finished branch
Pass: every row passes sm_parity.row_verdict ((a), (c)-(g); flips listed), (b) / (h) no leak + their event, and in every
paged run paged_leak_blocks == 0, paged_check_rows > 0, paged_impl == "metal".

Start-up (every GPU step): path bootstrap, paged35 registered, the memory watchdog (logs/mem_watchdog.sh or
logs/memguard.sh) must be running, and the step's memory plan (ds_speedups.q35_peak_gib, + fp32 weights) must be
<= --mem-line, else DS_FAIL before any model load. --dry-run prints the plan and the watchdog state and exits (no MLX
import, no model). Never prints data text."""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("DS_ROOT") or os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (HERE, os.path.join(ROOT, "scripts", "decode_speed")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0 if _p == HERE else 1, _p)
import ds_paged_q35 as PQ                    # noqa: E402  (bootstraps ds_paths: every stage dir)
import ds_check as DC                        # noqa: E402  (helpers only; it puts the live decode_speed dir first)
import ds_speedups as DSS0                   # noqa: E402
if sys.path[0] != HERE:                      # this file's directory stays first
    if HERE in sys.path:
        sys.path.remove(HERE)
    sys.path.insert(0, HERE)

import numpy as np                           # noqa: E402

STEPS = ("kernel35", "engine35", "engine35_summary", "parity", "mem")
LEGS = "abcdefgh"
MODELS = ("qwen3.5-0.8b",)                   # user decision: the 0.8B only
# engine35_summary: the runs the gate needs (model, dtype, legs)
REQUIRED = (("qwen3.5-0.8b", "bfloat16", "abcdefgh"),)
FP32_EXTRA_GIB = {"qwen3.5-0.8b": 1.6}       # bf16 weights again (fp32 doubles them); unverified
KV_TOK_BYTES = {"bfloat16": 12288, "float32": 24576}
STATE_TOK = 1590
LONG_CAP = 4608                              # leg (a): rows past 4,096 keys


def fail(msg):
    return DC.fail(msg)


# ------------------------------------------------------------------------------------------------ start-up
def watchdog_running(ps_text: str = None) -> bool:
    """A memory watchdog process (logs/mem_watchdog.sh or logs/memguard.sh) is alive."""
    if ps_text is None:
        ps_text = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True).stdout
    return any(("mem_watchdog.sh" in l or "memguard.sh" in l) and "grep" not in l for l in ps_text.splitlines())


def plan_gib(step: str, model: str, dtype: str, pool_tokens: int, rows: int = 16, admit: int = 2,
             fail_tr: int = 180000, longest: int = 32768, cache_gib: float = 0.5) -> dict:
    """The step's predicted job peak (GiB), ds_speedups' Qwen3.5 model (q35_peak_gib), conservative:
      engine35  max(padded e0: the legs' largest kv_budget, 8 x (4,608 + 1,590 + 512); paged e1: pool + 8 rows x
                state), wave LONG_CAP;
      parity    padded at the stage's fail line (the larger of the two engines);
      mem/parity  the q35prof profile's fail line (the pool is sized from it) + rows x state, wave `longest`.
    fp32: + FP32_EXTRA_GIB (weights) and the KV terms doubled."""
    DSS = PQ.register()
    kvf = KV_TOK_BYTES[dtype] / KV_TOK_BYTES["bfloat16"]
    if step == "engine35":
        tr = max(8 * (LONG_CAP + STATE_TOK + 512), pool_tokens + 8 * STATE_TOK)
        p = DSS.q35_peak_gib(model, 8, 4, int(tr * kvf), LONG_CAP, cache_gib=cache_gib)
    else:
        p = DSS.q35_peak_gib(model, rows, admit, int((max(fail_tr, pool_tokens) + rows * STATE_TOK) * kvf), longest,
                             cache_gib=cache_gib)
    if dtype == "float32":
        p += FP32_EXTRA_GIB[model]
    return dict(step=step, model=model, dtype=dtype, predicted_gib=round(p, 2))


def preflight(a) -> dict:
    m = DSS0.Q35_PROFILES[a.model]["decoder"]["main"]          # the q35prof profile the mem / parity legs fill
    pl = plan_gib(a.step, a.model, a.dtype, a.pool_tokens, rows=max(a.rows, m["max_rows"]), admit=m["admit_rows"],
                  fail_tr=m["kv_fail_token_rows"], cache_gib=a.cache_gib)
    wd = watchdog_running()
    print(f"DSQ35_PLAN {a.step} {a.model} {a.dtype} predicted {pl['predicted_gib']} GiB (line {a.mem_line}) "
          f"watchdog {'running' if wd else 'NOT running'}", flush=True)
    if a.dry_run:
        return pl
    if not wd:
        fail("the memory watchdog (bash logs/mem_watchdog.sh) is not running; start it first")
    if pl["predicted_gib"] > a.mem_line:
        fail(f"memory plan {pl['predicted_gib']} GiB > {a.mem_line} GiB")
    return pl


def load_state(a, applied=None):
    """sand_models' state for the model (Q35CardSt: the SAND card engine), loaded, MLX cache capped; fp32: the weights
    cast to float32 (the model's own GDN state is fp32 in both)."""
    import mlx.core as mx
    if mx.default_device().type != mx.gpu:
        fail("GPU steps need the Metal device")
    if applied is not None:
        with applied():
            S = DC.state(a.out, a.model)
    else:
        S = DC.state(a.out, a.model)
    S.load()
    if a.dtype == "float32":
        S.b.lm.set_dtype(mx.float32)
        mx.eval(S.b.lm.parameters())
        gc.collect()
        mx.clear_cache()
    DC.cap_cache(a.cache_gib)
    return S, mx


def paged_ok(st: dict) -> list:
    """The paged run's own requirements (empty = ok)."""
    bad = []
    if st.get("paged_leak_blocks"):
        bad.append(f"leaked {st.get('paged_leak_blocks')} blocks")
    if not st.get("paged_check_rows"):
        bad.append("check_rows never ran")
    if st.get("paged_impl") != "metal":
        bad.append(f"impl {st.get('paged_impl')} (not metal)")
    if not st.get("paged35"):
        bad.append("not the paged35 engine")
    return bad


# ------------------------------------------------------------------------------------------------- kernel35
def step_kernel35(a):
    import mlx.core as mx
    if mx.default_device().type != mx.gpu:
        fail("kernel35 needs the Metal device")
    r = PQ.kernel_check(mx)
    r["switch"] = PQ.SWITCH
    DC.write_json(os.path.join(a.out, "kernel35.json"), r)
    print(f"DSQ35_KERNEL cases {r['cases']} failed {r['failed']}", flush=True)
    if r["failed"]:
        fail("kernel35 failed (kernel35.json)")


# ------------------------------------------------------------------------------------------------- engine35
def run_pair(S, mx, groups, kw0, kw1, ctx0, ctx1, verdict=True, vecs=None, controller=None):
    """e0 (padded, inside ctx0) then e1 (paged, inside ctx1), sequentially: e0 and its capture are freed before e1 is
    built. -> (per-row verdicts | identical flags, e0 stats, e1 stats, e1 tokens)."""
    import sm_parity as PY
    with ctx0():
        e0 = S.engine(vecs=vecs, **kw0)
        c0 = DC.capture_restart_safe(e0, DC.top_compact) if verdict else {}
        r0 = e0.run(groups, controller=controller() if controller else None)
    alone = {k: v for k, v in c0.items() if not k.startswith("_")}
    eps0, st0 = c0.get("_eps", DC.EPS["bfloat16"]), dict(e0.stats)
    del e0, c0
    gc.collect()
    mx.clear_cache()

    def at(key, t, v):
        la = alone.get(key, [])
        return v[la[t][0]].astype(np.float32) if t < len(la) else None
    with ctx1():
        e1 = S.engine(vecs=vecs, **kw1)
        if not isinstance(e1, PQ.PagedQ35Mixin):
            fail(f"the switched engine is {type(e1).__name__}, not a paged Qwen3.5 engine")
        c1 = DC.capture_restart_safe(e1, at) if verdict else {}
        r1 = e1.run(groups, controller=controller() if controller else None)
    st1 = dict(e1.stats)
    per, toks = [], {}
    for g in groups:
        for j, s in enumerate(g):
            x0, x1 = r0[s.group][j]["token_ids"], r1[s.group][j]["token_ids"]
            toks[s.key] = x1
            if verdict:
                v = PY.row_verdict(x0, x1, alone.get(s.key, []), [x for x in c1.get(s.key, []) if x is not None], eps0)
                per.append(dict(v, key_index=len(per), identical=x0 == x1, n=len(x0)))
            else:
                per.append(dict(ok=True, key_index=len(per), identical=x0 == x1, n=len(x0)))
    max_len = max(len(s.tokens) + len(toks[s.key]) for g in groups for s in g)
    del e1, c1
    gc.collect()
    mx.clear_cache()
    return per, st0, st1, toks, max_len


def step_engine35(a):
    import contextlib
    import sm_mlx as SM
    DSS = PQ.register()
    S, mx = load_state(a)
    legs = set(a.legs)
    ids = DC.longest_val_ids(S, a.model)
    bf16 = a.dtype == "bfloat16"
    ctx0 = (lambda: DSS.applied(["f2"], "qwen3.5", a.model)) if bf16 else contextlib.nullcontext
    ctx1 = lambda: DSS.applied(["paged35"], "qwen3.5", a.model)     # noqa: E731
    guard = dict(mem_soft_gib=a.mem_line - 1.0, mem_hard_gib=a.mem_line, mem_every=16)

    def rows(qs, cap, temp=0.0, resid=None, stream="on"):
        return [[dataclasses.replace(S.row(q, "val", "on", thinking=True, stream=stream, resid=resid), temp=temp,
                                     cap=cap)] for q in qs]
    res, oks = dict(model=a.model, dtype=a.dtype, legs={}, switch=PQ.SWITCH, pool_tokens=a.pool_tokens), {}

    def leg(name, groups, kw, pkw=None, need=None, verdict=True, vecs=None, controller=None):
        kw0 = dict(kw)
        kw1 = dict(kw)
        kw1["paged_pool_tokens"] = a.pool_tokens
        kw1.update(pkw or {})
        try:
            per, s0, s1, toks, max_len = run_pair(S, mx, groups, kw0, kw1, ctx0, ctx1, verdict, vecs, controller)
        except RuntimeError as ex:               # BC_MEM_FAIL / PagedFail / POOL_FULL: this leg fails, the rest run
            gc.collect()
            mx.clear_cache()
            res["legs"][name] = dict(ok=False, error=str(ex)[:400])
            oks[name] = False
            print(f"DSQ35_ENGINE {a.model} {a.dtype} {name} ERROR {str(ex)[:200]} ok=False", flush=True)
            return {}
        bad = paged_ok(s1)
        cov = need(s1, max_len) if need else None
        ok = all(x["ok"] for x in per) and not bad and not cov
        res["legs"][name] = dict(ok=ok, rows=per, problems=bad, coverage_fail=cov, max_len=max_len,
                                 explained_flips=[x["key_index"] for x in per if not x["identical"]],
                                 padded={k: s0.get(k) for k in ("parks", "restarts", "admits", "peak_rows", "decode_tokens")},
                                 paged={k: v for k, v in s1.items() if isinstance(v, (int, float, str, type(None)))})
        oks[name] = ok
        print(f"DSQ35_ENGINE {a.model} {a.dtype} {name} rows {len(per)} identical {sum(x['identical'] for x in per)} "
              f"max_len {max_len} parks {s1.get('parks')} restarts {s1.get('restarts')} relief "
              f"{s1.get('paged_relief_parks', 0)}/{s1.get('paged_relief_restarts', 0)} cow {s1.get('paged_cow')} "
              f"chunked {s1.get('paged_chunked_rows', 0)} problems {bad} coverage {cov} ok={ok}", flush=True)
        return toks
    big = dict(max_rows=8, admit_rows=4, kv_budget=8 * (LONG_CAP + STATE_TOK + 512), fail_token_rows=10 ** 7, **guard)
    lens = [len(S.row(q, "val", "on", thinking=True, stream="on").tokens) for q in ids[:24]]
    lmax = max(lens)
    glen0 = -(-(lmax + STATE_TOK + 511) // 256) * 256
    tight = dict(max_rows=4, admit_rows=4, kv_budget=3 * glen0 + 64, fail_token_rows=10 ** 7, **guard)
    res["tight_kv_budget"] = tight["kv_budget"]
    if "a" in legs:
        leg("a_long_greedy", rows(ids[:4], LONG_CAP), big,
            need=lambda s, m: None if m > 4096 else f"longest row {m} <= 4,096 keys")
    plain = None
    if "c" in legs:
        plain = leg("c0_greedy_640", rows(ids[4:8], 640), big)
        hs = SM.resid_at_last(S.b, list(S.row(ids[4], "val", "on", thinking=True, stream="on").tokens), [a.push_layer])
        hn = float(np.linalg.norm(np.asarray(hs[a.push_layer] if isinstance(hs, dict) else hs[0], np.float32)))
        vec = np.random.default_rng(0).standard_normal(int(S.b.hidden_size)).astype(np.float32)
        vec *= 0.1 * hn / np.linalg.norm(vec)
        pushed = leg("c_push", rows(ids[4:8], 640, resid=(a.push_layer, 1.0)), big, vecs={a.push_layer: vec})
        if not plain or not pushed:
            pushed = {}
        moved = sum(pushed[k] != plain.get(k) for k in pushed if k in plain)
        res["push_changed_rows"] = int(moved)
        if not moved and "error" not in res["legs"].get("c_push", {}):
            res["legs"]["c_push"]["coverage_fail"] = "the push changed no row"
            res["legs"]["c_push"]["ok"] = oks["c_push"] = False
            print("DS_FAIL c_push: the push changed no row (a lost push would pass unnoticed)", flush=True)
    if "b" in legs:
        G = [[dataclasses.replace(S.row(q, "val", "on", thinking=True, stream=f"on{j}"), branch=j, key=f"f{i}|on{j}",
                                  cap=640) for j in range(3)] for i, q in enumerate(ids[8:10])]
        leg("b_forks_sampled", G, big, verdict=False, need=lambda s, m: None if s.get("paged_cow", 0) > 0 else "no COW")
    if "d" in legs:
        leg("d_waves_parks_guard", rows(ids[10:18], 1024), tight,
            need=lambda s, m: None if s.get("parks", 0) > 0 and s.get("admits", 0) > 1 else "no park / one wave")
    if "e" in legs:
        leg("e_chunked_readmit", rows(ids[10:18], 1024), tight, pkw=dict(paged_prefill_tokens=256, paged_chunk_tokens=128),
            need=lambda s, m: None if s.get("paged_chunked_rows", 0) > 0 and s.get("parks", 0) > 0 else "no chunked re-admit")
    if "f" in legs:
        vec0 = {a.push_layer: np.zeros(int(S.b.hidden_size), np.float32)}
        leg("f_pinned_restarts", rows(ids[18:22], 1024, resid=(a.push_layer, 0.0)),
            dict(tight, max_rows=3, admit_rows=3, fail_token_rows=tight["kv_budget"] + 256), vecs=vec0,
            need=lambda s, m: None if s.get("restarts", 0) > 0 else "no restart")
    if "g" in legs:
        small = 2 * (-(-(lmax + 1024) // 32) * 32) + 4 * 64
        leg("g_pool_relief", rows(ids[10:14], 1024), dict(big, max_rows=4), pkw=dict(paged_pool_tokens=small),
            need=lambda s, m: None if s.get("paged_relief_parks", 0) + s.get("paged_relief_restarts", 0) > 0 else "no relief")
    if "h" in legs:
        G = [[dataclasses.replace(S.row(q, "val", "on", thinking=True, stream=f"on{j}"), branch=j, key=f"h{i}|on{j}",
                                  cap=(16 if j == 2 else 640)) for j in range(3)] for i, q in enumerate(ids[22:24])]
        leg("h_clones", G, big, verdict=False, controller=DC.CloneAt,
            need=lambda s, m: None if s.get("clones", 0) > 0 else "no clone")
    res["legs_run"] = "".join(sorted(legs))
    res["ok"] = bool(oks) and all(oks.values())
    # one invocation per (model, dtype) with ALL its legs: the file is overwritten, so split runs would lose legs
    name = f"engine35_{a.model}_{a.dtype}.json"
    DC.write_json(os.path.join(a.out, name), res)
    print(f"DSQ35_ENGINE {a.model} {a.dtype} legs {res['legs_run']} ok={res['ok']} -> {name}", flush=True)
    if not res["ok"]:
        fail(f"engine35 {a.model} {a.dtype} failed ({[k for k, v in oks.items() if not v]})")


def summarize_engine35(out: str, fp: dict) -> dict:
    """The gate file from the per-run files: every REQUIRED (model, dtype, legs) present, current fingerprint, ok."""
    runs, ok, why = {}, True, []
    for m, dt, need in REQUIRED:
        p = os.path.join(out, f"engine35_{m}_{dt}.json")
        d = DSS0._load(p) if os.path.exists(p) else None
        if not d:
            ok = False
            why.append(f"{os.path.basename(p)} missing")
            continue
        good = d.get("ok") is True and d.get("fingerprint") == fp and set(need) <= set(d.get("legs_run", ""))
        runs[f"{m}_{dt}"] = dict(ok=good, legs_run=d.get("legs_run"))
        if not good:
            ok = False
            why.append(f"{os.path.basename(p)}: not ok / stale / legs {d.get('legs_run')} < {need}")
    return dict(ok=ok, runs=runs, why=why, switch=PQ.SWITCH)


def step_engine35_summary(a):
    DSS = PQ.register()
    r = summarize_engine35(a.out, DSS.fingerprint(PQ.SWITCH))
    DC.write_json(os.path.join(a.out, "engine35.json"), r)
    print(f"DSQ35_ENGINE35_SUMMARY ok={r['ok']} {r['why']}", flush=True)
    if not r["ok"]:
        fail("engine35 gate incomplete (engine35.json)")


# ------------------------------------------------------------------------------------------------- parity
def step_parity(a):
    """ds_check.step_parity for paged35: the stage's engine / prompts / cap, without and with the switch (bf16: both
    with F2 when --f2, the stage's production combination), one batch of --parity-rows greedy thinking-on rows.
    live = the switched engine is a PagedQ35Mixin on the Metal kernel and check_rows ran."""
    import sm_parity as PY
    DSS = PQ.register()
    import mlx.core as mx
    if mx.default_device().type != mx.gpu:
        fail("GPU steps need the Metal device")
    S, ids, split = DC.stage_state(a)
    if S.m["family"] != PQ.FAMILY:
        fail(f"{a.model} is not a Qwen3.5 model")
    S.load()
    DC.cap_cache(a.cache_gib)
    groups = [[dataclasses.replace(S.row(q, split, "on", thinking=True, stream="on"), temp=0.0)] for q in ids[:a.parity_rows]]
    nr = min(int(S.m.get("on_rows", S.dec["max_rows"])), S.dec["max_rows"])
    kw = dict(max_rows=nr, admit_rows=min(nr, S.dec["admit_rows"]))
    base = ["f2"] if a.f2 else []
    sw = base + [PQ.SWITCH]
    per, s0, s1, toks, max_len = run_pair(S, mx, groups, kw, kw, lambda: DSS.applied(base, "qwen3.5", a.model),
                                          lambda: DSS.applied(sw, "qwen3.5", a.model))
    live = s1.get("paged35") == 1 and s1.get("paged_impl") == "metal" and s1.get("paged_check_rows", 0) > 0
    leak = s1.get("paged_leak_blocks", 0)
    ok = all(x["ok"] for x in per) and not leak and live
    res = dict(switch=PQ.SWITCH, with_f2=bool(a.f2), stage=a.stage, model=a.model, ok=ok, switch_live=live, rows=per,
               explained_flips=[x["key_index"] for x in per if not x["identical"]], max_len=max_len, leak=leak,
               identical=sum(x["identical"] for x in per), evidence={k: s1.get(k) for k in
                                                                     ("paged35", "paged_impl", "paged_check_rows")})
    # the gate reads parity_paged35_<stage>_<model>.json; an f2+paged35 run is a DIFFERENT variant (audit S3) and gets
    # its own file name, never the paged35 gate's
    name = f"parity_{PQ.SWITCH}_{a.stage}_{a.model}.json" if not a.f2 else f"parity_f2+{PQ.SWITCH}_{a.stage}_{a.model}.json"
    DC.write_json(os.path.join(a.out, name), res)
    print(f"DSQ35_PARITY {a.stage} {a.model} rows {len(per)} max_len {max_len} identical {res['identical']} "
          f"flips {len(res['explained_flips'])} live {live} ok={ok}", flush=True)
    if not ok:
        fail(f"parity paged35 {a.stage}/{a.model} failed ({name})")


# ------------------------------------------------------------------------------------------------- mem
def mem_shapes(fail_tr: int, nmax: int, cap_on: int, st_tok: int, bs: int = 32):
    """ds_check.step_q35prof's four legs, sized by the PAGED capacity (blocks + state) instead of padded slots."""
    def glen(L):                              # bc_mlx admission: cap_round(capacity after 128 decode tokens + margin)
        return -(-(-(-(L + 128) // bs) * bs + st_tok + 256) // 256) * 256
    per = fail_tr // nmax - st_tok - 2 * bs
    while per > 512 and nmax * glen(per) > fail_tr - 1:     # rev 2 review: all nmax rows must be admitted and stay
        per -= bs
    at_cap = max(1, fail_tr // (cap_on + bs + st_tok))
    mixed = [max(512, int(cap_on * (1 - i / nmax)) - 256) for i in range(nmax)]
    while len(mixed) > 2 and sum(-(-L // bs) * bs + st_tok + bs for L in mixed) > fail_tr:
        mixed = mixed[:-1]
    return [("at_cap", at_cap, [cap_on - 128]), ("max_rows", nmax, [max(512, per)]), ("mixed", len(mixed), mixed),
            ("readmit_wave", at_cap, [cap_on - 128])]


def step_mem(a):
    import bc_mlx as M
    import sm_mlx as SM
    import ds_paged as DP
    DSS = PQ.register()
    ctx = lambda: DSS.applied(["q35prof", PQ.SWITCH], "qwen3.5", a.model)   # noqa: E731
    S, mx = load_state(a, applied=ctx)
    new = DSS.Q35_PROFILES[a.model]["decoder"]["main"]
    fail_tr, nmax = new["kv_fail_token_rows"], new["max_rows"]
    base = list(S.prompt(S.ids("test")[0], True))
    cap_on = int(S.row(S.ids("test")[0], "test", "on", thinking=True, stream="on").cap)
    res = dict(model=a.model, switch=PQ.SWITCH, profile=new, memory=[])
    ok_all = True
    with ctx():
        for tag, n, Ls in mem_shapes(fail_tr, nmax, cap_on, STATE_TOK):
            rows = []
            for i in range(n):
                L = int(Ls[i % len(Ls)])
                src = base[i % len(base):] + base[:i % len(base)]
                toks = (src * (L // len(src) + 1))[:L]
                rows.append([M.RowSpec(key=f"mem{i}|on", group=f"mem{i}", branch=0, tokens=list(toks), n_prompt=L,
                                       stream="on", temp=0.0, top_p=1.0, top_k=20, cap=128, push=(0.0, None),
                                       thinking=True, meta=dict(qid=S.ids("test")[i % len(S.ids("test"))], cfg="mem",
                                                                resid=None))])
            L = max(int(x) for x in Ls)
            e = S.engine(max_rows=n, admit_rows=min(n, new["admit_rows"]), kv_budget=fail_tr - 1, fail_token_rows=fail_tr)
            M.reset_peak(mx)
            err = None
            with SM.FootprintPoll(0.25) as fp:
                try:
                    if tag == "readmit_wave":           # one _prefill of n long rows, as a re-admitted wave
                        with PQ.q35_allowed(), DP.paged_attention_installed(S.b.layers):
                            Ld, H, D = e._dims()
                            e.pool = DP.PagedPool(mx, Ld, H, D, -(-e.paged_pool_tokens // e.paged_bs), e.paged_bs)
                            try:
                                e._prefill([g[0] for g in rows])
                            finally:
                                e.pool.drop()
                                e.pool = None
                    else:
                        e.run(rows)
                except RuntimeError as ex:
                    err = str(ex)[:300]
            ok = err is None and fp.peak_gib is not None and fp.peak_gib <= a.mem_pass
            if tag == "readmit_wave":           # q35prof's admission cap split the one call (ds_check.py:1862-1863)
                ok = ok and e.stats.get("ds_prefill_chunks", 0) >= -(-n // new["admit_rows"])
            elif tag in ("at_cap", "max_rows"):  # the leg held the shape it was sized for
                ok = ok and e.stats.get("peak_rows") == n
            ok_all &= ok
            tr = e.paged_pool_tokens + n * STATE_TOK
            pred = DSS.q35_peak_gib(a.model, n, new["admit_rows"], tr, L)
            res["memory"].append(dict(shape=tag, rows=n, tokens=L, peak_footprint_gib=fp.peak_gib,
                                      predicted_gib=round(pred, 2), pool_tokens=e.paged_pool_tokens,
                                      peak_blocks=e.stats.get("paged_peak_blocks"), chunked=e.stats.get("paged_chunked_rows"),
                                      mlx_peak_gb=SM.active_gb(mx), error=err, ok=ok))
            print(f"DSQ35_MEM {a.model} {tag} rows {n} x {L} peak_gib {fp.peak_gib} predicted {pred:.2f} ok={ok}", flush=True)
            del e
            gc.collect()
            mx.clear_cache()
    # refit inputs (README): peak vs (pool tokens, rows) per leg; KV_TR / ROW are refitted offline from these rows
    res["ok"] = bool(ok_all)
    res["fingerprint"] = PQ.fingerprint()
    DC.write_json(os.path.join(a.out, f"q35paged_mem_{a.model}.json"), res)
    if not res["ok"]:
        fail(f"q35paged mem on {a.model} failed")


# ------------------------------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--model", default="qwen3.5-0.8b", choices=MODELS)
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--legs", default=LEGS, help="engine35: subset of abcdefgh")
    ap.add_argument("--out", default="outputs/decode_speed")
    ap.add_argument("--pool-tokens", type=int, default=24576, help="engine35: the paged pool (tokens)")
    ap.add_argument("--push-layer", type=int, default=12)
    ap.add_argument("--stage", choices=DC.STAGES, default="sand_models")
    ap.add_argument("--parity-rows", type=int, default=6)
    ap.add_argument("--f2", action="store_true", help="parity: both engines with F2 (writes the f2+paged35 file)")
    ap.add_argument("--rows", type=int, default=12, help="the plan's rows (mem / parity)")
    ap.add_argument("--mem-line", type=float, default=10.5, help="the plan's predicted-peak line (GiB)")
    ap.add_argument("--mem-pass", type=float, default=10.5, help="mem: polled footprint pass line (GiB)")
    ap.add_argument("--cache-gib", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the watchdog state; no MLX, no model")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if set(a.legs) - set(LEGS):
        print(f"DS_FAIL unknown legs {a.legs}", flush=True)
        return 2
    PQ.register()
    os.chdir(ROOT)
    try:
        if a.step in ("engine35", "parity", "mem"):
            preflight(a)
            if a.dry_run:
                print("DSQ35_DRY_RUN_OK", flush=True)
                return 0
        elif a.dry_run:
            print("DSQ35_DRY_RUN_OK", flush=True)
            return 0
        elif a.step == "kernel35" and not watchdog_running():
            fail("the memory watchdog (bash logs/mem_watchdog.sh) is not running; start it first")
        dict(kernel35=step_kernel35, engine35=step_engine35, engine35_summary=step_engine35_summary,
             parity=step_parity, mem=step_mem)[a.step](a)
    except DC.DSFail:
        return 1
    print(f"DS_STEP_OK {a.step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

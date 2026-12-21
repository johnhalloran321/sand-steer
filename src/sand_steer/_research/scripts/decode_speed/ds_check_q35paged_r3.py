"""decode_speed q35paged rev 3: ds_check_q35paged.py (rev 2, live, UNCHANGED) with rev 3's engine hardening installed
(ds_paged_q35_r3.install: explicit pools below the default refused, pool-aware capacity, the prompt-limit rule) and a
rewritten engine35:
  * every leg runs the DEFAULT (production-sized) pool unless --pool-tokens is given; a pool below the default sizing
    is a leg problem;
  * leg (g) exercises relief where it belongs (legg_dd fix 1): the DEFAULT pool, 4 pinned rows (zero push), kv_budget
    = 4 x glen0, fail line 10^7, cap 2,560 -> the rows run past the budget until the budget-sized pool runs short ->
    paged_relief_restarts > 0 (rev 2's leg g overcommitted: kv_budget 53,680 vs a 2,688-token pool, see r3's DIAGNOSIS);
  * after the model load, every production profile of the model (registry main / retry, q35prof, q35xl) must hold the
    loaded prompts at the default sizing (ds_paged_q35_r3.sizing_problems: prompt_limit >= the longest prompt), else
    DS_FAIL; the limits are recorded;
  * a leg's RuntimeError is a failed leg ONLY if it is one of the engines' own loud failures (BC_MEM_FAIL, BC_FAIL,
    DS_PAGED_FAIL, ...); anything else (a Metal / MLX error) stops the step with its traceback (audit optimize item).
Every other step (kernel35, engine35_summary, parity, mem) is rev 2's, run with rev 3 installed (fingerprint includes
ds_paged_q35_r3.py). Same arguments as rev 2."""
from __future__ import annotations

import dataclasses
import gc
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# python -I from the repo or from the patch tree: this directory first, then $DS_ROOT's (the live repo's) decode_speed
_ROOT = os.environ.get("DS_ROOT") or os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (os.path.join(_ROOT, "scripts", "decode_speed"), HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import ds_check_q35paged as D2              # noqa: E402  (rev 2 driver: bootstrap, helpers, other steps)
import ds_paged_q35_r3 as R3                # noqa: E402

import numpy as np                           # noqa: E402

PQ, DC = D2.PQ, D2.DC
LONG_CAP, STATE_TOK = D2.LONG_CAP, D2.STATE_TOK
load_state, paged_ok, fail = D2.load_state, D2.paged_ok, D2.fail
ENGINE_ERRORS = ("BC_MEM_FAIL", "BC_FAIL", "BC_PUSH_FAIL", "DS_PAGED_FAIL", "DS_FAIL", "QG_MEM", "DSQ_REPLAY_MEM_FAIL")


def engine_error(ex: BaseException) -> bool:
    """True iff ex is one of the engines' own loud failures (message starts with an engine code)."""
    return isinstance(ex, RuntimeError) and str(ex).lstrip().startswith(ENGINE_ERRORS)


def run_pair(S, mx, groups, kw0, kw1, ctx0, ctx1, verdict=True, vecs=None, controller=None, verdict_key=None,
             no_stop=False):
    """rev 2's run_pair (e0 padded then e1 paged, never resident together) + rev 3.1: verdict_key(spec) picks the rows
    row_verdict judges (others: identical tokens reported, ok); no_stop=True empties both engines' stop sets, so every
    row runs to its cap (leg g: an early EOS cannot starve the event)."""
    import sm_parity as PY
    pick = verdict_key or (lambda s: True)
    with ctx0():
        e0 = S.engine(vecs=vecs, **kw0)
        if no_stop:
            e0.stop = set()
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
        if no_stop:
            e1.stop = set()
        c1 = DC.capture_restart_safe(e1, at) if verdict else {}
        r1 = e1.run(groups, controller=controller() if controller else None)
    st1 = dict(e1.stats)
    per, toks = [], {}
    for g in groups:
        for j, s in enumerate(g):
            x0, x1 = r0[s.group][j]["token_ids"], r1[s.group][j]["token_ids"]
            toks[s.key] = x1
            if verdict and pick(s):
                v = PY.row_verdict(x0, x1, alone.get(s.key, []), [x for x in c1.get(s.key, []) if x is not None], eps0)
                per.append(dict(v, key_index=len(per), identical=x0 == x1, n=len(x0), judged=True))
            else:
                per.append(dict(ok=True, key_index=len(per), identical=x0 == x1, n=len(x0), judged=False))
    max_len = max(len(s.tokens) + len(toks[s.key]) for g in groups for s in g)
    del e1, c1
    gc.collect()
    mx.clear_cache()
    return per, st0, st1, toks, max_len


def production_profiles(model: str):
    """(name, kv_budget, max_rows, admit width) of every decoder profile the model runs: the registry's main / retry,
    q35prof, q35xl. Under q35prof / q35xl the admission cap (the profile's MAIN admit_rows) narrows every wave, so the
    width is min(admit_rows, cap) (loopfix's retry profile: 2, limit 1,024)."""
    import sm_core as SC
    import ds_speedups as DSS
    m = SC.MODELS[model]
    out = [(f"registry_{k}", v["kv_budget"], v["max_rows"], v["admit_rows"]) for k, v in m["decoder"].items()]
    for name, tab in (("q35prof", DSS.Q35_PROFILES), ("q35xl", DSS.Q35XL_PROFILES)):
        if model in tab:
            cap = tab[model]["decoder"]["main"]["admit_rows"]
            for k, v in tab[model]["decoder"].items():
                out.append((f"{name}_{k}", v["kv_budget"], v["max_rows"], min(v["admit_rows"], cap)))
    return out


def production_check(model: str, max_prompt: int) -> dict:
    """{profile: sizing + problems} for every production profile at the default pool (legg_dd item 4)."""
    out = {}
    for name, kv, rows_, admit in production_profiles(model):
        out[name] = dict(R3.sizing(kv, rows_, admit), problems=R3.sizing_problems(kv, rows_, admit, max_prompt))
    return out


def step_engine35(a):
    import contextlib
    import sm_mlx as SM
    DSS = R3.install()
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
    res, oks = dict(model=a.model, dtype=a.dtype, legs={}, switch=PQ.SWITCH, pool_tokens=a.pool_tokens, rev=3), {}

    def leg(name, groups, kw, pkw=None, need=None, verdict=True, vecs=None, controller=None, verdict_key=None,
            no_stop=False):
        kw0 = dict(kw)
        kw1 = dict(kw)
        if a.pool_tokens:                        # rev 3: the DEFAULT pool (production sizing) unless overridden
            kw1["paged_pool_tokens"] = a.pool_tokens
        kw1.update(pkw or {})
        try:
            per, s0, s1, toks, max_len = run_pair(S, mx, groups, kw0, kw1, ctx0, ctx1, verdict, vecs, controller,
                                                  verdict_key, no_stop)
        except RuntimeError as ex:               # rev 3 (audit): ONLY the engines' own loud failures are a failed leg
            if not engine_error(ex):             # a Metal / MLX / Python runtime error stops the step (re-raised)
                raise
            gc.collect()
            mx.clear_cache()
            res["legs"][name] = dict(ok=False, error=str(ex)[:400])
            oks[name] = False
            print(f"DSQ35_ENGINE {a.model} {a.dtype} {name} ERROR {str(ex)[:200]} ok=False", flush=True)
            return {}
        bad = paged_ok(s1)
        if s1.get("paged_pool_below_target"):
            bad.append(f"pool {s1.get('paged_pool_tokens')} below the default sizing")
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
    res["production_sizing"] = prod = production_check(a.model, lmax)   # legg_dd item 4: lean's default sizing
    bad_prod = {k: v["problems"] for k, v in prod.items() if v["problems"]}
    print(f"DSQ35_SIZING {a.model} longest prompt {lmax} limits " +
          " ".join(f"{k}={v['prompt_limit']}" for k, v in prod.items()), flush=True)
    if bad_prod:
        fail(f"default paged pool sizing of {a.model} cannot hold these prompts: {bad_prod}")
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
        # rev 3.1: the forks are GREEDY so every row is a real row_verdict parity check (sampled rows have no near-tie
        # rule: sm_parity's flip test is the greedy top-2 margin); the fork / COW path is the same
        G = [[dataclasses.replace(S.row(q, "val", "on", thinking=True, stream=f"on{j}"), branch=j, key=f"f{i}|on{j}",
                                  cap=640, temp=0.0) for j in range(3)] for i, q in enumerate(ids[8:10])]
        leg("b_forks", G, big, need=lambda s, m: None if s.get("paged_cow", 0) > 0 else "no COW")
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
        # rev 3 (legg_dd fix 1): relief's real job at the DEFAULT pool. 4 pinned rows (zero push: never parked), kv_budget
        # 4 x glen0 (~9,216 on the 0.8B), fail line 10^7, cap 2,560: they run on above kv_budget (BC_MEM_WARN, as padded
        # does) until the budget-sized pool (kv_budget - 1,590 + 4 x 64) runs short; relief then RESTARTS the
        # least-progressed pinned row instead of failing
        # rev 3.1 (audit O-b): no stop ids in this leg (both engines), so every row runs to its cap and the pool MUST
        # run short: a missing relief restart is then an engine failure, never an early EOS
        vec0 = {a.push_layer: np.zeros(int(S.b.hidden_size), np.float32)}
        g_cap = 2560
        leg("g_pool_relief", rows(ids[10:14], g_cap, resid=(a.push_layer, 0.0)),
            dict(guard, max_rows=4, admit_rows=4, kv_budget=4 * glen0, fail_token_rows=10 ** 7), vecs=vec0, no_stop=True,
            need=lambda s, m: None if s.get("paged_relief_restarts", 0) > 0 else
            f"no relief restart (longest row {m}; every row ran to cap {g_cap} without stop ids)")
    if "h" in legs:
        G = [[dataclasses.replace(S.row(q, "val", "on", thinking=True, stream=f"on{j}"), branch=j, key=f"h{i}|on{j}",
                                  cap=(16 if j == 2 else 640), temp=0.0) for j in range(3)]
             for i, q in enumerate(ids[22:24])]
        # rev 3.1: row_verdict on the clone SOURCES (branch 0); a clone destination's history is rewritten by
        # bc_mlx._clone (tokens copied, not sampled), so its per-position capture cannot align: tokens reported only
        leg("h_clones", G, big, controller=DC.CloneAt, verdict_key=lambda s: s.branch == 0,
            need=lambda s, m: None if s.get("clones", 0) > 0 else "no clone")
    res["legs_run"] = "".join(sorted(legs))
    res["ok"] = bool(oks) and all(oks.values())
    # one invocation per (model, dtype) with ALL its legs: the file is overwritten, so split runs would lose legs
    name = f"engine35_{a.model}_{a.dtype}.json"
    DC.write_json(os.path.join(a.out, name), res)
    print(f"DSQ35_ENGINE {a.model} {a.dtype} legs {res['legs_run']} ok={res['ok']} -> {name}", flush=True)
    if not res["ok"]:
        fail(f"engine35 {a.model} {a.dtype} failed ({[k for k, v in oks.items() if not v]})")




_BP = D2.build_parser


def build_parser():
    """rev 2's parser; --pool-tokens defaults to 0 = the engine's default (production) pool."""
    ap = _BP()
    ap.set_defaults(pool_tokens=0)
    return ap


_MEM = D2.step_mem


def step_mem(a):
    """rev 2's mem step with rev 3 installed; rule 3 (the fresh-prompt limit) is off for its synthetic cap-length rows."""
    with R3.prompt_rule_off("mem step: synthetic cap-length rows"):
        return _MEM(a)


def main(argv=None) -> int:
    R3.install()
    D2.step_engine35 = step_engine35          # rev 2's main dispatches through module globals (this process only)
    D2.step_mem = step_mem
    D2.build_parser = build_parser
    return D2.main(argv)


if __name__ == "__main__":
    sys.exit(main())

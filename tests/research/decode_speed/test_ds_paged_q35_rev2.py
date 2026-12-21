"""decode_speed q35paged rev 2 (CPU, float32, tiny Qwen3.5; no real model; nothing runs `kernel` or a GPU step).

S2 (audit): relief PARK (unpinned rows, small pool); the guard lowers kv_budget -> pool.compact, tokens equal;
q35prof + paged35 composed (admission-cap waves <= k, the cache-limit assertion, tokens == padded).
M1: entry points under `python -I` in a subprocess -- the module's usage message (rc 2), fp_files(), the check
driver's --help and --dry-run (no MLX import, no model).
S1: the check driver's pure pieces -- watchdog detection, memory plans, the paged memory shapes, the engine35 gate
summary, and write_json stamping paged35's fingerprint on kernel35 / engine35 files.
(The default-pool case is test_4 of test_ds_paged_q35.py.)"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_ds_paged_q35 as T1               # noqa: E402  (paths, tiny model, helpers)
from test_ds_paged_q35 import Base, EOS, PQ, SM, clean, mx, run, specs, tiny   # noqa: E402,F401

import sm_memguard as MG                     # noqa: E402

PY = sys.executable
DSDIR = os.path.join(T1.ROOT, "scripts", "decode_speed")
ENV = dict({k: v for k, v in os.environ.items() if k != "HF_TOKEN"}, DS_ROOT=T1.LIVE)


# ------------------------------------------------------------------------------------------------ S2 engine cases
def test_relief_parks_unpinned_rows_with_a_small_pool():
    """A pool smaller than the budget implies: ds_paged's relief PARKS an unpinned row. With sm_park's bound (the
    production card engine's composition: ParkBoundMixin + the paged park rule) it parks once and the tokens equal the
    unconstrained run. Without the bound (a bare SandQ35Engine) relief-park and budget re-admission alternate with no
    decode step in between -- a storm (or DS_PAGED_POOL_FULL); that is why the default pool is budget-sized and why
    only ParkBound engines should run a small pool (README limitation)."""
    import sm_park as PKm
    b = tiny()
    never = (10 ** 6,)
    G = specs(seed=9, branches=(1,), n=3, temp=0.0, cap=200, lens=(60, 90))
    free = run(Base(), b, G, stop=never)
    kw = dict(kv_budget=700, fail_token_rows=10 ** 6, max_rows=4, admit_rows=4, admit_margin=0, stop=never)
    cls = PQ.park_rule_class(type("E", (PKm.ParkBoundMixin, PQ.paged_q35_class(Base())), {}))
    rp = run(cls, b, G, paged_pool_tokens=320, **kw)
    assert rp[0].stats.get("paged_relief_parks", 0) > 0 and rp[0].stats["parks"] <= 3
    assert rp[1] == free[1]
    clean(rp[0])
    bare = run(PQ.paged_q35_class(Base()), b, G, paged_pool_tokens=384, **kw)        # the documented storm
    assert bare[1] == free[1] and bare[0].stats.get("paged_relief_parks", 0) > 20


def test_guard_shrink_compacts_the_pool():
    b = tiny()

    class Guarded(MG.MemGuardMixin, Base()):
        pass
    G = specs(seed=12, temp=0.7, cap=24)
    gk = dict(mem_every=2, mem_soft_gib=0.0, min_budget=600, kv_budget=4000, fail_token_rows=8000)
    base = run(Guarded, b, G, **gk)
    paged = run(PQ.paged_q35_class(Guarded), b, G, paged_pool_tokens=None, **gk)
    e = paged[0]
    assert paged[1] == base[1]
    assert e.stats["mem_shrinks"] > 0 and e.stats.get("paged_compactions", 0) > 0
    assert e.stats["paged_pool_tokens_now"] < e.paged_pool_tokens
    clean(e)


def test_q35prof_and_paged35_compose():
    import ds_speedups as DSS
    b = tiny()
    G = specs(seed=20, branches=(1,), n=5, temp=0.7, cap=12)
    free = run(Base(), b, G)
    PQ.register()
    try:
        with DSS.applied(["q35prof", "paged35"], "qwen3.5", "qwen3.5-0.8b") as a:
            assert a == ["paged35", "q35prof"]
            cls = SM.engine_class("qwen3.5")
            assert issubclass(cls, PQ.PagedQ35Mixin) and PQ._admission_k() == 2
            e, toks, _, _ = run(cls, b, G, admit_rows=8)        # one admission of 5 distinct prompts
        assert toks == free[1]
        assert e.stats["ds_prefill_chunks"] >= 3 and e.stats["paged_prefill_waves"] >= 3   # waves of <= 2 prompts
        assert e.stats["ds_cache_limit"] == int(DSS.CACHE_LIMIT_GIB * 2 ** 30)
        assert PQ._admission_k() is None                                                    # restored
        clean(e)
    finally:
        PQ.unregister()
        mx.set_cache_limit(0)


# ------------------------------------------------------------------------------------------------ M1 entry points
def _py(args, timeout=120):
    return subprocess.run([PY, "-I"] + args, capture_output=True, text=True, env=ENV, cwd=T1.LIVE, timeout=timeout)


def test_module_usage_under_python_isolated():
    r = _py([os.path.join(DSDIR, "ds_paged_q35.py")])
    assert r.returncode == 2 and "usage: ds_paged_q35.py launch" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_fp_files_under_python_isolated():
    code = ("import sys, json; import mlx.core as mx; mx.set_default_device(mx.cpu); "
            f"sys.path.insert(0, {DSDIR!r}); import ds_paged_q35 as Q; print(json.dumps(Q.fp_files()))")
    r = _py(["-c", code])
    assert r.returncode == 0, r.stderr[-2000:]
    files = json.loads(r.stdout.strip().splitlines()[-1])
    assert files[0] == "ds_paged.py" and len(files) == 5
    assert [os.path.basename(f) for f in files[1:]] == ["ds_paged_q35.py", "ds_check_q35paged.py", "q35_mlx.py",
                                                        "sm_park.py"]
    assert all(os.path.exists(f) for f in files[1:])


def test_check_driver_help_and_dry_run_isolated():
    drv = os.path.join(DSDIR, "ds_check_q35paged.py")
    r = _py([drv, "--help"])
    assert r.returncode == 0 and "engine35" in r.stdout, r.stderr[-2000:]
    r = _py([drv, "--step", "engine35", "--dry-run"])
    assert r.returncode == 0 and "DSQ35_PLAN engine35 qwen3.5-0.8b bfloat16" in r.stdout and "DSQ35_DRY_RUN_OK" in r.stdout, \
        (r.stdout, r.stderr[-2000:])
    r = _py([drv, "--step", "engine35", "--legs", "xyz", "--dry-run"])
    assert r.returncode == 2
    for bad in (["--step", "engine35", "--model", "qwen3.5-2b", "--dry-run"], ["--step", "replay", "--dry-run"]):
        assert _py([drv] + bad).returncode == 2                          # 0.8B only; no replay step


# ------------------------------------------------------------------------------------------------ S1 driver pieces
def _drv():
    if DSDIR not in sys.path:
        sys.path.insert(0, DSDIR)
    import ds_check_q35paged as D
    return D


def test_watchdog_detection():
    D = _drv()
    assert D.watchdog_running("bash logs/mem_watchdog.sh 12288\n/usr/bin/other")
    assert D.watchdog_running("bash /x/logs/memguard.sh --name foo")
    assert not D.watchdog_running("grep mem_watchdog.sh\npython something")


def test_memory_plans():
    D = _drv()
    try:
        p16 = D.plan_gib("engine35", "qwen3.5-0.8b", "bfloat16", 24576)["predicted_gib"]
        p32 = D.plan_gib("engine35", "qwen3.5-0.8b", "float32", 24576)["predicted_gib"]
        pm = D.plan_gib("mem", "qwen3.5-0.8b", "bfloat16", 220000, rows=12)["predicted_gib"]
    finally:
        PQ.unregister()
    assert p16 < p32 and p32 - p16 > D.FP32_EXTRA_GIB["qwen3.5-0.8b"]
    assert p16 < 10.5 and p32 < 10.5 and pm < 10.5           # the default line holds for every planned 0.8B run                       # the default lines hold for the planned shapes


def test_mem_shapes_fit_the_fail_line():
    D = _drv()
    fail_tr, nmax, cap, st = 180000, 12, 32768, 1590
    for tag, n, Ls in D.mem_shapes(fail_tr, nmax, cap, st):
        need = sum(-(-int(Ls[i % len(Ls)]) // 32) * 32 + st for i in range(n))
        assert need <= fail_tr, tag
        if tag == "max_rows":                    # every row admitted after 128 decode tokens (bc_mlx glen rule)
            L = Ls[0]
            g = -(-(-(-(L + 128) // 32) * 32 + st + 256) // 256) * 256
            assert n == nmax and n * g <= fail_tr - 1 and need >= 0.9 * fail_tr
        if tag in ("at_cap", "readmit_wave"):
            assert n == fail_tr // (cap + 32 + st) and Ls == [cap - 128]


def test_engine35_summary_and_gate_stamps(tmp_path):
    D = _drv()
    import ds_check as DC
    out = str(tmp_path)
    DSS = PQ.register()
    try:
        fp = DSS.fingerprint("paged35")
        r = D.summarize_engine35(out, fp)
        assert not r["ok"] and len(r["why"]) == 1
        for m, dt, legs in D.REQUIRED:
            DC.write_json(os.path.join(out, f"engine35_{m}_{dt}.json"), dict(ok=True, legs_run=legs, switch="paged35"))
        assert D.summarize_engine35(out, fp)["ok"]
        DC.write_json(os.path.join(out, "engine35_qwen3.5-0.8b_bfloat16.json"), dict(ok=True, legs_run="abd",
                                                                                     switch="paged35"))
        assert not D.summarize_engine35(out, fp)["ok"]                    # a required leg missing
        # write_json stamps paged35's (not paged's) fingerprint on kernel35 / engine35: the paged35 gate accepts them
        DC.write_json(os.path.join(out, "kernel35.json"), dict(failed=0, switch="paged35"))
        DC.write_json(os.path.join(out, "engine35.json"), dict(ok=True, switch="paged35"))
        assert json.load(open(os.path.join(out, "engine35.json")))["fingerprint"] == fp != DSS.fingerprint("paged")
        assert PQ.global_why(out) is None
    finally:
        PQ.unregister()


def test_switch_is_for_the_08b_only(tmp_path):
    import ds_speedups as DSS
    PQ.register()
    try:
        r = DSS.check_result("paged35", "qwen3.5-2b", "sand_models", str(tmp_path))
        assert not r["ok"] and "qwen3.5-0.8b" in r["why"] and "only" in r["why"]
        assert DSS.gate(["paged35"], {"qwen3.5-2b": "qwen3.5"}, "sand_models", str(tmp_path))
        assert "only" not in DSS.check_result("paged35", "qwen3.5-0.8b", "sand_models", str(tmp_path))["why"]
    finally:
        PQ.unregister()

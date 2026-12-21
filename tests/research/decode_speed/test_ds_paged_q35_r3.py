"""decode_speed q35paged rev 3 (CPU, float32, tiny Qwen3.5; no real model; nothing runs a GPU step).

The engine35 failure on the 0.8B (leg g: DS_PAGED_POOL_FULL; legg_dd/REPORT.md class A) and rev 3's hardening
(ds_paged_q35_r3: explicit pools below the default refused, pool-aware capacity, the prompt-limit rule):
1 install / uninstall: the class patches, paged35's fingerprint gains ds_paged_q35_r3.py, other switches unchanged
2 the default pool is rev 2's (kv_budget - state_tok + 2 blocks / row); pool pressure never binds there (tokens equal)
3 an explicit pool below the default is refused; opted in (diagnostics), the rev 2 failure shape (bare engine, budget
  far above the pool) no longer storms or overflows
3b legg_dd item 3: the card composition, kv_budget 10^6, pool 320 -> no POOL_FULL, parks <= 3, tokens equal
4 the new leg g: 4 pinned rows, kv_budget 4 x glen0, DEFAULT pool -> relief restarts, no POOL_FULL, tokens equal
5 default sizing stress: random budgets / rows / pinned mixes / block sizes, bare and ParkBound -> never POOL_FULL
6 production safety (legg_dd item 4): every Qwen3.5-0.8B profile's default sizing and prompt limit (q35prof main:
  176,820 of a 179,200 pool -> 1,184); a fresh prompt above the limit is refused loudly
7 the driver's error filter: engine failures are failed legs, Metal / other RuntimeErrors re-raised; entry points
8 rev 3.1 (audit S1): SAMPLED forks under parks -- the case where rev 3's stress run diverged in one row. 8a (strict
  xfail) tokens equal; 8b (must pass) the near-tie probe: logits agree up to AND at the first divergent position, so
  the divergence is a sampling draw on a boundary of near-equal distributions, not corrupted state"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.environ.get("Q35_REPO") or os.environ["SAND_TEST_ROOT"]
os.environ.setdefault("DS_ROOT", LIVE)


def _r3_dir():
    for r in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "tree"), LIVE):
        d = os.path.abspath(os.path.join(r, "scripts", "decode_speed"))
        if os.path.exists(os.path.join(d, "ds_paged_q35_r3.py")):
            return d
    raise RuntimeError("ds_paged_q35_r3.py not found")


R3DIR = _r3_dir()
for _d in (os.path.join(LIVE, "tests", "decode_speed"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import test_ds_paged_q35 as T1               # noqa: E402  (live rev 2 helpers: paths, tiny model, run, specs)
from test_ds_paged_q35 import Base, PQ, PK, SM, clean, mx, run, specs, tiny   # noqa: E402,F401
sys.path.insert(0, R3DIR)
import ds_paged_q35_r3 as R3                 # noqa: E402
import ds_paged as DP                        # noqa: E402

PY = sys.executable
ENV = dict({k: v for k, v in os.environ.items() if k != "HF_TOKEN"}, DS_ROOT=LIVE)
NEVER = (10 ** 6,)


@pytest.fixture
def r3():
    DS = R3.install()
    try:
        yield DS
    finally:
        R3.uninstall()
        PQ.unregister()


def no_pool_full(fn):
    try:
        return fn()
    except DP.PagedFail as ex:
        pytest.fail(f"POOL_FULL / paged failure: {ex}")


# ------------------------------------------------------------------------------------------------------------ 1
def test_1_install_uninstall_and_fingerprint():
    import ds_speedups as DS
    others = {s: DS.fingerprint(s) for s in ("paged", "f1", "f2", "q35prof", "q35xl")}
    C = PQ.PagedQ35Mixin
    orig = (C.__dict__["__init__"], C.__dict__["_capacity"], C.__dict__["_prefill"])
    PQ.register()
    fp2 = DS.fingerprint("paged35")
    R3.install()
    R3.install()                                         # idempotent
    try:
        assert C._capacity is R3.capacity and C.__dict__["__init__"].__wrapped__ is orig[0]
        assert C.__dict__["_prefill"].__wrapped__ is orig[2]
        assert R3.R3_FILE in DS.FP_FILES["paged35"] and DS.FP_FILES["paged35"].count(R3.R3_FILE) == 1
        assert R3.R3_DRIVER in DS.FP_FILES["paged35"] and os.path.exists(R3.R3_DRIVER)        # rev 3.1 audit M1
        assert DS.fingerprint("paged35") != fp2 and PQ.fingerprint() == DS.fingerprint("paged35")
        assert {s: DS.fingerprint(s) for s in others} == others
    finally:
        R3.uninstall()
    assert (C.__dict__["__init__"], C.__dict__["_capacity"], C.__dict__["_prefill"]) == orig
    assert DS.fingerprint("paged35") == fp2 and not R3.installed()
    PQ.unregister()


# ------------------------------------------------------------------------------------------------------------ 2
def test_2_default_pool_unchanged_and_no_pressure(r3):
    b = tiny()
    G = specs(seed=8, branches=(1,), n=6, temp=0.7, cap=60, lens=(60, 90))
    free = run(Base(), b, G, stop=NEVER)
    tight = no_pool_full(lambda: run(PQ.paged_q35_class(Base()), b, G, kv_budget=840, fail_token_rows=1200, max_rows=6,
                                     admit_rows=6, admit_margin=0, stop=NEVER, paged_pool_tokens=None))
    e = tight[0]
    assert e.paged_pool_tokens == 840 - 114 + 2 * 6 * 32 and e.stats["paged_r3"] == 1
    assert e.stats["paged_prompt_limit"] == R3.sizing(840, 6, 6, 114)["prompt_limit"] >= 90
    assert e.stats["parks"] > 0 and not e.stats.get("paged_pool_pressure") and not e.stats.get("paged_relief_parks")
    assert tight[1] == free[1]
    clean(e)


# ------------------------------------------------------------------------------------------------------------ 3
@pytest.mark.parametrize("pool", [320, 384])
def test_3_small_pool_refused_and_no_storm_when_opted_in(r3, pool):
    b = tiny()
    G = specs(seed=9, branches=(1,), n=3, temp=0.0, cap=200, lens=(60, 90))
    kw = dict(kv_budget=700, fail_token_rows=10 ** 6, max_rows=4, admit_rows=4, admit_margin=0, paged_pool_tokens=pool,
              stop=NEVER)
    with pytest.raises(DP.PagedFail, match="below|< the default sizing"):
        run(PQ.paged_q35_class(Base()), b, G, **kw)
    free = run(Base(), b, G, stop=NEVER)
    r = no_pool_full(lambda: run(PQ.paged_q35_class(Base()), b, G, paged_pool_below_target=True, **kw))
    s = r[0].stats
    assert r[1] == free[1]
    assert s["parks"] <= 6 and s["admits"] <= 10, s                  # rev 2 (no fix): 65 parks / 66 admits, or POOL_FULL
    assert s.get("paged_pool_pressure", 0) > 0 and s["paged_pool_below_target"]
    clean(r[0])


def test_3b_card_composition_slack_budget_small_pool(r3):
    """legg_dd item 3: what failed on the GPU, on CPU -- kv_budget 10^6 (never binds) with a 320-token pool."""
    b = tiny()
    G = specs(seed=9, branches=(1,), n=3, temp=0.0, cap=200, lens=(60, 90))
    free = run(Base(), b, G, stop=NEVER)
    cls = PQ.park_rule_class(type("E", (PK.ParkBoundMixin, PQ.paged_q35_class(Base())), {}))
    r = no_pool_full(lambda: run(cls, b, G, kv_budget=10 ** 6, fail_token_rows=2 * 10 ** 6, max_rows=4, admit_rows=4,
                                 admit_margin=0, paged_pool_tokens=320, paged_pool_below_target=True, stop=NEVER))
    assert r[0].stats["parks"] <= 3 and r[1] == free[1]
    clean(r[0])


# ------------------------------------------------------------------------------------------------------------ 4
def test_4_leg_g_relief_restarts_pinned_rows_at_the_default_pool(r3):
    b = tiny()
    vec = {3: np.zeros(64, np.float32)}
    G = specs(seed=9, branches=(1,), n=4, temp=0.0, cap=1000, resid=(3, 0.0), lens=(60, 90))
    free = run(Base(), b, G, vecs=vec, stop=NEVER)
    glen0 = -(-(90 + 114 + 511) // 256) * 256
    r = no_pool_full(lambda: run(PQ.paged_q35_class(Base()), b, G, vecs=vec, kv_budget=4 * glen0, fail_token_rows=10 ** 7,
                                 max_rows=4, admit_rows=4, paged_pool_tokens=None, stop=NEVER))
    s = r[0].stats
    assert r[0].paged_pool_tokens == 4 * glen0 - 114 + 2 * 4 * 32
    assert s.get("paged_relief_restarts", 0) > 0 and s["parks"] == 0 and not s.get("paged_pool_pressure")
    assert r[1] == free[1]
    clean(r[0])


# ------------------------------------------------------------------------------------------------------------ 5
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_5_default_sizing_never_pool_full(r3, seed):
    rng = np.random.default_rng(100 + seed)
    b = tiny()
    bs = int(rng.choice([16, 32]))
    vec = {3: np.zeros(64, np.float32)}
    G = specs(seed=200 + seed, branches=(1, 2), n=4, temp=0.0, cap=int(rng.integers(60, 160)),
              resid=(3, 0.0) if seed % 2 else None, lens=(20, 90))
    free = run(Base(), b, G, vecs=vec, stop=NEVER)
    budget = int(rng.integers(500, 1400))
    cls = PQ.paged_q35_class(Base())
    if seed >= 2:                                                       # the card engine's composition
        cls = PQ.park_rule_class(type("E", (PK.ParkBoundMixin, cls), {}))
    r = no_pool_full(lambda: run(cls, b, G, vecs=vec, kv_budget=budget, fail_token_rows=int(budget * 1.3),
                                 max_rows=int(rng.integers(3, 7)), admit_rows=4, admit_margin=int(rng.choice([0, 256])),
                                 paged_pool_tokens=None, paged_block_size=bs, stop=NEVER))
    assert r[1] == free[1] and not r[0].stats["paged_pool_below_target"]
    clean(r[0])


# ------------------------------------------------------------------------------------------------------------ 6
def test_6_production_sizing_08b_and_prompt_limit(r3):
    sys.path.insert(0, R3DIR)
    import ds_check_q35paged_r3 as D3
    prod = D3.production_check("qwen3.5-0.8b", 1000)
    assert {"registry_main", "registry_retry", "q35prof_main", "q35xl_main"} <= set(prod)
    assert all(not v["problems"] for v in prod.values()), prod
    q = prod["q35prof_main"]
    assert (q["pool"], q["worst_admissible"], q["prompt_limit"]) == (179200, 176820, 1184)   # legg_dd's numbers
    r = prod["q35prof_retry"]                                    # loopfix's retry profile (audit O-a)
    assert (r["pool"], r["worst_admissible"], r["prompt_limit"], r["admit"]) == (88928, 86820, 1024, 2)
    assert min(v["prompt_limit"] for v in prod.values()) == 1024
    assert D3.production_check("qwen3.5-0.8b", 1100)["q35prof_retry"]["problems"]         # a too-long prompt is caught
    assert not D3.production_check("qwen3.5-0.8b", 1100)["q35prof_main"]["problems"]
    assert R3.sizing_problems(53680, 4, 4, 200, pool_tokens=2688)                           # rev 2's leg g
    b = tiny()                                                    # the engine refuses a fresh prompt above the limit
    G = specs(seed=1, branches=(1,), n=2, temp=0.0, cap=8, lens=(150, 151))
    with pytest.raises(DP.PagedFail, match="prompt limit"):
        run(PQ.paged_q35_class(Base()), b, G, kv_budget=600, fail_token_rows=900, max_rows=2, admit_rows=2,
            paged_pool_tokens=None)
    with R3.prompt_rule_off("test"):                              # the mem step's synthetic rows only
        r = no_pool_full(lambda: run(PQ.paged_q35_class(Base()), b, G, kv_budget=600, fail_token_rows=900, max_rows=2,
                                     admit_rows=2, paged_pool_tokens=None))
    assert R3.PROMPT_RULE["on"] and r[0].stats["paged_r3"] == 1


# ------------------------------------------------------------------------------------------------------------ 7
def test_7_error_filter_and_entry_points():
    sys.path.insert(0, R3DIR)
    import ds_check_q35paged_r3 as D3
    assert D3.engine_error(DP.PagedFail("BC_MEM_FAIL DS_PAGED_POOL_FULL all 84 blocks"))
    assert D3.engine_error(RuntimeError("BC_MEM_FAIL 3 rows x KV capacity ..."))
    assert D3.engine_error(DP.PagedFail("DS_PAGED_FAIL check_rows: ..."))
    assert not D3.engine_error(RuntimeError("[metal::Device] Unable to build metal library"))
    assert not D3.engine_error(RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory"))
    assert not D3.engine_error(ValueError("BC_MEM_FAIL in a ValueError"))
    r = subprocess.run([PY, "-I", os.path.join(R3DIR, "ds_paged_q35_r3.py")], capture_output=True, text=True, env=ENV,
                       cwd=LIVE, timeout=120)
    assert r.returncode == 2 and "usage: ds_paged_q35_r3.py launch" in r.stdout, r.stderr[-2000:]
    r = subprocess.run([PY, "-I", os.path.join(R3DIR, "ds_check_q35paged_r3.py"), "--step", "engine35", "--dry-run"],
                       capture_output=True, text=True, env=ENV, cwd=LIVE, timeout=120)
    assert r.returncode == 0 and "DSQ35_PLAN engine35 qwen3.5-0.8b" in r.stdout and "DSQ35_DRY_RUN_OK" in r.stdout, \
        (r.stdout, r.stderr[-2000:])
    PQ.unregister()


# ------------------------------------------------------------------------------------------------------------ 8
def _fork_park_case():
    """Rev 3's test_5[seed 0] configuration, sampled (T 0.7): forked rows (branches 1 / 2), unpinned, bare engine,
    the default pool; the same random draws in the same order."""
    rng = np.random.default_rng(100)
    bs = int(rng.choice([16, 32]))
    G = specs(seed=200, branches=(1, 2), n=4, temp=0.7, cap=int(rng.integers(60, 160)), resid=None, lens=(20, 90))
    budget = int(rng.integers(500, 1400))
    kw = dict(kv_budget=budget, fail_token_rows=int(budget * 1.3), max_rows=int(rng.integers(3, 7)), admit_rows=4,
              admit_margin=int(rng.choice([0, 256])), paged_pool_tokens=None, paged_block_size=bs, stop=NEVER)
    return G, kw


@pytest.mark.xfail(strict=True, reason="fork_dd pending: a sampled forked row re-admitted after a park draws one "
                                       "different token (rev 3 stress, seed 0); see test_8b's near-tie probe")
def test_8a_sampled_forks_under_parks_tokens_equal(r3):
    b = tiny()
    G, kw = _fork_park_case()
    vec = {3: np.zeros(64, np.float32)}
    free = run(Base(), b, G, vecs=vec, stop=NEVER)
    r = no_pool_full(lambda: run(PQ.paged_q35_class(Base()), b, G, vecs=vec, **kw))
    assert r[0].stats["parks"] > 0
    assert r[1] == free[1]


def test_8b_sampled_forks_under_parks_near_tie_probe(r3):
    """Must pass: for every row, the logits agree (fp32, <= 5e-4: parked rows are re-prefilled, not bit-identical; the
    window measured 1.5e-4 on a re-admitted row) at every sampled position up to and INCLUDING the first position whose
    token differs; after it the rows legitimately part. At the divergence itself the gap must be far below that (the
    window measured 5.4e-6 at position 27 of q1|b1, |logits| ~2): a draw on the boundary of near-equal distributions.
    A larger difference = corrupted state."""
    b = tiny()
    G, kw = _fork_park_case()
    vec = {3: np.zeros(64, np.float32)}
    free = run(Base(), b, G, vecs=vec, stop=NEVER)
    r = no_pool_full(lambda: run(PQ.paged_q35_class(Base()), b, G, vecs=vec, **kw))
    assert r[0].stats["parks"] > 0
    diverged = []
    for k, t0 in free[1].items():
        t1 = r[1][k]
        first = next((i for i, (x, y) in enumerate(zip(t0, t1)) if x != y), None)
        n = (first + 1) if first is not None else min(len(t0), len(t1))
        la, lb = free[3][k], r[3][k]
        worst = max(float(np.max(np.abs(la[i] - lb[i]))) for i in range(min(n, len(la), len(lb))))
        assert worst <= 5e-4, (k, first, worst)
        if first is not None:
            gap = float(np.max(np.abs(la[first] - lb[first])))
            assert gap <= 1e-4, (k, first, gap)
            diverged.append((k, first, gap))
    print(f"Q35_NEAR_TIE diverged rows {diverged}")
    clean(r[0])

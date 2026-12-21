"""CPU tests of scripts/think_followups/fu_core.py (numpy only; no model, no MLX)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "scripts", "think_followups"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "think"))
import fu_core as F    # noqa: E402
import think_core as C  # noqa: E402

BASE = dict(name="off", acc=0.80, mean_gen_tokens=300.0, loop_rate=0.0, cap_hit_rate=0.0)


def row(name, acc, tok=300.0, loop=0.0, cap=0.0, order=0):
    return dict(name=name, acc=acc, mean_gen_tokens=tok, loop_rate=loop, cap_hit_rate=cap, order=order)


# ---------------------------------------------------------------------------------------------- selection gate
def test_gate_cutoffs_each_exclude():
    rows = [row("tok", 0.95, tok=346.0), row("loop", 0.94, loop=0.01), row("cap", 0.93, cap=0.007),
            row("ok", 0.85, tok=345.0)]
    pick, info = F.select_gate(rows, BASE, 1.15)
    assert pick["name"] == "ok"
    assert info["excluded"] == {"tok": ["tokens"], "loop": ["loop"], "cap": ["cap_hit"]}
    assert info["n_ok"] == 1


def test_gate_must_strictly_beat_base_and_ties():
    pick, info = F.select_gate([row("eq", 0.80)], BASE, 1.15)
    assert pick is None and info["pick"] == "base" and "strictly" in info["reason"]
    pick, _ = F.select_gate([row("a", 0.9, 310, order=1), row("b", 0.9, 305, order=2), row("c", 0.9, 305, order=0)],
                             BASE, 1.15)
    assert pick["name"] == "c"                   # fewer tokens, then grid order
    pick, info = F.select_gate([], BASE, 1.15)
    assert pick is None and info["reason"] == "no row within the cutoffs"
    # base with loops: rows may loop as much as base, not more
    b2 = dict(BASE, loop_rate=0.02, cap_hit_rate=0.01)
    assert F.select_gate([row("x", 0.9, loop=0.02, cap=0.01)], b2, 1.15)[0]["name"] == "x"


def test_gate_with_acceptance_tests_only_the_top_row():
    rows = [row("a", 0.95), row("b", 0.90), row("c", 0.85)]
    tried = []
    pick, info = F.select_gate(rows, BASE, 1.15, accept=lambda r, b: tried.append(r["name"]) or r["name"] != "a")
    assert pick is None and tried == ["a"]                 # one try: no walking down the ranking
    pick, _ = F.select_gate(rows, BASE, 1.15, accept=lambda r, b: True)
    assert pick["name"] == "a"
    pick, info = F.select_gate(rows, BASE, 1.15, accept=lambda r, b: False)
    assert pick is None and info["reason"] == "no row passed acceptance vs thinking-off"


def test_length_stats_and_arm_row():
    recs = {(f"i{k}", 0): dict(n_gen=n, cap_hit=n >= 100, loop=k == 1, correct=k % 2 == 0,
                               caps={"50": dict(n_gen=min(n, 50), cap_hit=n >= 50, loop=False, correct=False)})
            for k, n in enumerate([10, 20, 30, 100])}
    ids = [f"i{k}" for k in range(4)]
    s = F.length_stats(recs, ids, 1)
    assert s["mean"] == 40 and s["median"] == 25 and s["max"] == 100 and s["cap_hit_rate"] == 0.25
    assert s["loop_rate"] == 0.25 and s["p95"] == pytest.approx(np.percentile([10, 20, 30, 100], 95))
    s50 = F.length_stats(recs, ids, 1, cap=50)
    assert s50["max"] == 50 and s50["cap_hit_rate"] == 0.25 and s50["loop_rate"] == 0.0
    r = F.arm_row("x", recs, ids, 1, None)
    assert r["acc"] == 0.5 and r["mean_gen_tokens"] == 40 and r["length"]["max"] == 100
    # the same numbers as think_core.summarize
    sm = C.summarize(recs if False else {k: dict(v, answer_text="", n_think=0, n_answer=0, extract="boxed")
                                         for k, v in recs.items()}, ids, 1)
    assert sm["mean_gen_tokens"] == r["mean_gen_tokens"] and sm["loop_rate"] == r["loop_rate"]
    assert sm["cap_hit_rate"] == r["cap_hit_rate"] and sm["acc"] == r["acc"]


# ------------------------------------------------------------------------------------------------- acceptance
def test_bootstrap_matches_think_core():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 150).astype(float), rng.integers(0, 2, 150).astype(float)
    assert F.bootstrap_diff(a, b, 2000, 3) == C.bootstrap_diff(a, b, 2000, 3)


def test_paired_acceptance_rules():
    n = 150
    cur = np.zeros(n)
    cand = np.zeros(n)
    cand[:3] = 1                                 # +3 items: CI includes 0 but k = 3 accepts
    ok, info = F.accept_paired(cand, cur, 2000, k=3)
    assert ok and info["by_k"] and info["gain_items"] == 3
    ok, info = F.accept_paired(cand, cur, 2000, k=4)
    assert not ok
    ok, info = F.accept_paired(cand, cur, 2000, k=None)
    assert not ok and not info["by_ci"]
    cand2 = np.zeros(n)
    cand2[:40] = 1                               # clear win: CI excludes 0
    ok, info = F.accept_paired(cand2, cur, 2000, k=None)
    assert ok and info["by_ci"]
    ok, _ = F.accept_paired(cur, cand2, 2000, k=0)   # a loss never passes, even with k = 0
    assert not ok
    # continuous scores
    x = np.random.default_rng(1).normal(size=150)
    ok, info = F.accept_paired(x + 0.5, x, 1000)
    assert ok and info["lo"] > 0
    assert F.k_items(150, 0.02) == 3 and F.k_items(400, 0.02) == 8 and F.k_items(10, 0.02) == 1


# ---------------------------------------------------------------------------------------------------- fading
def test_fade_weights():
    assert F.fade_weight(0, 20) == 1.0
    assert F.fade_weight(10, 20) == 0.5
    assert F.fade_weight(20, 20) == 0.0 and F.fade_weight(500, 20) == 0.0
    assert F.fade_weight(7, None) == 1.0 and F.fade_weight(7, float("inf")) == 1.0
    assert F.fade_weight(5, 5, "exp") == pytest.approx(math.exp(-1))
    w = F.schedule("answer_start", n=5)
    assert w.tolist() == [1, 0, 0, 0, 0]
    w = F.schedule("fading", 4, "linear", n=6)
    assert w.tolist() == [1.0, 0.75, 0.5, 0.25, 0.0, 0.0]
    assert (F.schedule("fading", None, n=6) == 1).all()
    with pytest.raises(ValueError):
        F.fade_weight(1, 0)


# --------------------------------------------------------------------------------------------------- strengths
def test_grid_order_and_snap():
    g = F.sort_grid(["raw", 0.2, 0.025, 0.1], vec_norm=64.0, h_norm=100.0)      # raw = 0.64
    assert g == [0.025, 0.1, 0.2, "raw"]                                     # no 0 (rev 4)
    g2 = F.sort_grid(["raw", 0.2, 0.025], vec_norm=10.0, h_norm=100.0)          # raw = 0.1 < 0.2
    assert g2 == [0.025, "raw", 0.2]
    assert F.sort_grid([0, 0.05], 64.0, 100.0) == [0.05]
    with pytest.raises(ValueError):
        F.sort_grid([0], 64.0, 100.0)
    assert F.snap(0.1, [0, 0.05, 0.2, "raw"], 64.0, 100.0) == 0.05
    assert F.snap("raw", [0, 0.05, 0.2, "raw"], 64.0, 100.0) == "raw"
    assert F.snap(0.025, [0, 0.05, 0.2], 64.0, 100.0) == 0.05


# ------------------------------------------------------------------------------------------------------ search
def _quad(target):
    def f(st):
        return -sum((s - t) ** 2 for s, t in zip(st, target))
    return f


def test_coordinate_ascent_reaches_separable_optimum_and_caches():
    f = _quad((3, 1, 4))
    calls = []

    def ev(st):
        calls.append(st)
        return dict(score=f(st))

    def pick(cands, res, j, cur):
        return max(cands, key=lambda c: (res[c]["score"], -c[j]))

    def acc(c, cur):
        return c["score"] > cur["score"], {}

    final, hist = F.coordinate_ascent((0, 0, 0), [[0, 1, 2]], [6, 6, 6], ev, pick, acc)
    assert final == (3, 1, 4) and len(hist) == 3 and all(h["moved"] for h in hist)
    # a pass over only coords 1, 2 leaves coordinate 0 alone
    final, _ = F.coordinate_ascent((2, 0, 0), [[1, 2]], [6, 6, 6], ev, pick, acc)
    assert final == (2, 1, 4)


def test_coordinate_ascent_acceptance_blocks_small_moves():
    f = _quad((5, 0))

    def ev(st):
        return dict(score=f(st))

    def pick(cands, res, j, cur):
        return max(cands, key=lambda c: res[c]["score"])

    final, hist = F.coordinate_ascent((0, 0), [[0]], [6, 1], ev, pick, lambda c, cur: (False, {}))
    assert final == (0, 0) and hist[0]["cand"] == [5, 0] and not hist[0]["moved"]


def test_flat_scores_prefer_plateau_and_shortlist():
    line = [0.0, 0.1, 1.0, 0.1, 0.6, 0.7, 0.65]          # spike at 2, plateau at 4-6
    fl = F.flat_scores(line)
    assert int(np.argmax(line)) == 2 and int(np.argmax(fl)) in (4, 5, 6)
    sc = {(0, 0): 9.0, (1, 0): 3.0, (2, 0): 2.0, (0, 1): 1.0}
    assert F.shortlist(sc, 2, exclude=[(0, 0)]) == [(1, 0), (2, 0)]
    assert F.shortlist(sc, 2, exclude=[(0, 0)], must=[(0, 1)]) == [(0, 1), (1, 0)]


# ----------------------------------------------------------------------------------------------------- batches
def test_test_batch_rule():
    short = dict(max=1500, cap_hit_rate=0.0, loop_rate=0.0)
    assert F.test_batch(short, 8192, 6, 8)[0] == 8
    assert F.test_batch(dict(short, max=2049), 8192, 6, 8)[0] == 6
    assert F.test_batch(dict(short, loop_rate=0.01), 8192, 6, 8)[0] == 6
    assert F.test_batch(dict(short, cap_hit_rate=0.01), 8192, 6, 8)[0] == 6
    assert F.test_batch(short, 8192, 6, 4)[0] == 6            # never below the persisted batch
    assert F.test_batch(short, 8192, 4, 4)[0] == 4            # retry: 4 / 4


def test_extra_val_ids_disjoint():
    perm = [f"f{k}" for k in range(20)]
    fit, val, test = perm[:5], perm[5:8], ["t1", "t2"]
    ext = F.extra_val_ids(perm[5:], 3, 4, fit, val, test)
    assert ext == perm[8:12]
    with pytest.raises(ValueError):
        F.extra_val_ids(perm[6:], 3, 4, fit, val, test)        # does not reproduce val
    with pytest.raises(ValueError):
        F.extra_val_ids(perm[5:], 3, 40, fit, val, test)       # not enough ids
    with pytest.raises(ValueError):
        F.extra_val_ids(perm[5:8] + ["t1"] + perm[9:], 3, 4, fit, val, test)   # overlaps test


def test_hash_is_content_keyed():
    v = np.arange(4, dtype=np.float32)
    assert F.vec_sha(v) == F.vec_sha(v.copy()) != F.vec_sha(v + 1)
    assert F.chash(dict(a=1, b=[1, 2])) == F.chash(dict(b=[1, 2], a=1))

"""CPU tests of smath_core (no MLX, no model): the vendored grader (known equivalent / non-equivalent pairs and the
upstream bytes), regrading, the SAND derivation (string rule == bc_core.d_reference(strings=True); the value-equivalence
variant), the probe health rule, the split rule and the disjointness of the REAL data files (read as JSON only)."""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
LIVE = os.environ.get("SMATH_REPO", os.environ["SAND_TEST_ROOT"])
os.environ.setdefault("SMATH_REPO", LIVE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "sand_math500"))
import smath_core as SC       # noqa: E402
import bc_core as B           # noqa: E402
import tasks as T             # noqa: E402

EQUIV = [("\\frac{1}{2}", "0.5"), ("\\dfrac{3}{4}", "\\frac34"), ("1/2", "\\frac{1}{2}"), ("\\sqrt2", "\\sqrt{2}"),
         ("x = 5", "5"), ("90^\\circ", "90"), ("\\$18", "18"), ("50\\%", "50"), ("5 \\text{ cm}", "5"),
         ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"), ("\\tfrac{2}{3}", "\\frac{2}{3}"),
         ("10", "10"), (".5", "0.5")]
NOT_EQUIV = [("2", "3"), ("\\frac{1}{3}", "0.33"), ("(1,2)", "(2,1)"), ("-2", "2"),
             # documented strictness of the MATH checker (false negatives; README "Grader")
             ("10.0", "10"), ("\\sqrt{8}", "2\\sqrt{2}"), ("\\frac{2}{4}", "\\frac{1}{2}")]


@pytest.mark.parametrize("a,b", EQUIV)
def test_grader_equivalent_pairs(a, b):
    assert SC.grade(a, b) and SC.grade(b, a)


@pytest.mark.parametrize("a,b", NOT_EQUIV)
def test_grader_non_equivalent_pairs(a, b):
    assert not SC.grade(a, b)


def test_grader_none_and_vendored_bytes():
    assert not SC.grade(None, "1") and not SC.grade("1", None) and not SC.grade(None, None)
    p = os.path.join(ROOT, "scripts", "sand_math500", "hendrycks_math_equivalence.py")
    txt = open(p, "rb").read()
    body = txt.split(b"# ---- upstream ----\n", 1)[1]
    assert hashlib.sha256(body).hexdigest() == "c4101b1f51a2bb65665194aecd9f761d668c0c248a0350f196c2950e87488527"
    assert b"MIT License" in txt and b"Copyright (c) 2021 Dan Hendrycks" in txt


def test_regrade_cap_hit_wrong_and_keeps_tasks_grade():
    r = dict(pred="\\frac{1}{2}", correct=False, cap_hit=False, n_gen=5)
    g = SC.regrade(r, "0.5")
    assert g["correct"] is True and g["correct_tasks"] is False
    assert SC.regrade(dict(r, cap_hit=True), "0.5")["correct"] is False


def _rec(rng):
    p = rng.choice([None, "1", "2", "\\frac{1}{2}", "0.5"])
    cap = rng.random() < 0.2
    return dict(pred=None if cap else p, correct=bool(rng.random() < 0.5) and not cap, cap_hit=cap,
                n_gen=rng.randint(1, 50), loop=rng.random() < 0.1)


def _account(off, dr, on, cap):
    """Independent copy of paper/sand_gsm8k/build_tables.py account()'s per-item rule (review S4): item correct =
    off's if the preds are equal (and not None) else thinking-on's (a cap hit is wrong); tok_casc = off + draft (+ on
    when they disagree); steps_casc = max(off, draft) (+ on)."""
    a, b, o = (off["n_gen"], off["correct"], off["pred"]), (dr["n_gen"], dr["correct"], dr["pred"]), \
        (on["n_gen"], on["correct"], on["pred"])
    on_n, on_c = (cap, False) if o[0] >= cap else (o[0], o[1])
    t = max(a[0], b[0])
    if a[2] is not None and a[2] == b[2]:
        return float(a[1]), a[0] + b[0], t
    return float(on_c), a[0] + b[0] + on_n, t + on_n


def test_sand_string_rule_equals_paper_account():
    rng = random.Random(0)
    cap = 40
    for _ in range(300):
        off, dr, on = _rec(rng), _rec(rng), _rec(rng)
        on = dict(on, n_gen=rng.randint(1, 60))
        on_c = SC.on_at(dict(on, token_ids=list(range(on["n_gen"]))), cap)
        a = SC.sand_res(off, dr, on_c, "string")
        acc, tok, steps = _account(off, dr, on, cap)
        assert (float(a["correct"]), a["tokens"], a["steps"]) == (acc, tok, steps)


def test_equiv_variant_agrees_on_surface_forms():
    off = dict(pred="\\frac{1}{2}", correct=True, cap_hit=False, n_gen=10)
    dr = dict(pred="0.5", correct=True, cap_hit=False, n_gen=12)
    on = dict(pred="3", correct=False, cap_hit=False, n_gen=100)
    s, e = SC.sand_res(off, dr, on, "string"), SC.sand_res(off, dr, on, "equiv")
    assert s["fired"] and not s["correct"] and s["tokens"] == 122
    assert not e["fired"] and e["correct"] and e["tokens"] == 22 and e["steps"] == 12
    assert SC.sand_res(dict(off, pred=None), dict(dr, pred=None), on, "equiv")["fired"]


def test_probe_health_rule():
    off = [dict(n_gen=100 * (i + 1), cap_hit=False) for i in range(50)]
    assert (SC.PROBE_CAP_MAX, SC.PROBE_CLOSED_MIN, SC.PROBE_OFF_CAP_MAX) == (0.15, 0.85, 0.15)   # GSM8K's, rev 3
    on_ok = [dict(n_gen=4000, cap_hit=i < 7, think_closed=i >= 7) for i in range(50)]        # 0.14 / 0.86
    h = SC.probe_health(off, on_ok)
    assert h["ok"] and abs(h["on_cap"] - 0.14) < 1e-9 and h["off_tokens"]["max"] == 5000
    bad = [dict(n_gen=8192, cap_hit=i < 8, think_closed=i >= 8) for i in range(50)]          # 0.16 / 0.84
    h2 = SC.probe_health(off, bad)
    assert not h2["ok"] and len(h2["stop_reasons"]) == 2
    h3 = SC.probe_health([dict(n_gen=8192, cap_hit=i < 8) for i in range(50)], on_ok)         # off cap 0.16
    assert not h3["ok"] and "thinking-off cap rate" in h3["stop_reasons"][0]


def test_make_ids_disjoint_and_gsm8k_rule():
    tr = [dict(id=f"fitval:{i}", question=f"Train problem {i}", gold="1") for i in range(80)]
    te = [dict(id=f"test/x/{i}.json", question=f"Test problem {i}", gold="1") for i in range(40)]
    tr[3]["question"] = "  TEST   problem 7 "                       # a text duplicate of a test problem
    d = SC.make_ids(tr, te, 30, n_probe=10, seed=0)
    s = T.make_splits(tr, te, 10, 0, 30, 0)
    assert d["test"] == s["test"] and d["probe"] == s["fit"] and d["ok"] and "fitval:3" not in d["probe"]
    assert d["n_dropped_test_overlap"] == 1


def test_real_data_ids_file_and_disjointness():
    """Reads the LIVE data files (JSON only) and the explicit id list in the patch."""
    p5 = os.path.join(LIVE, "data/think/math500/test.jsonl")
    pt = os.path.join(LIVE, "data/think/math/train.jsonl")
    if not (os.path.exists(p5) and os.path.exists(pt)):
        pytest.skip("live data files absent")
    assert T.file_sha1(p5) == SC.DATA_SHA1["math500"] and T.file_sha1(pt) == SC.DATA_SHA1["math_train"]
    te = T.load_items(SC.TASK, p5, "test")
    tr = T.load_items(SC.TASK, pt, "fitval")
    fx = json.load(open(SC.IDS_FILE))
    d = SC.make_ids(tr, te, 300)
    assert d["ok"] and d["test"] == fx["test300"] and d["probe"] == fx["probe50"]
    d5 = SC.make_ids(tr, te, 500)
    assert d5["test"][:300] == fx["test300"] and len(set(d5["test"])) == 500
    assert not set(fx["probe50"]) & {it["id"] for it in te}
    raw = {r["unique_id"]: r for r in T.read_records(p5)}
    bal = SC.balance(raw, fx["test300"])
    assert sum(bal.values()) == 300
    assert {k: v for k, v in fx["balance"]["sub"].items() if v} == bal


def test_memory_estimate_under_line():
    m = SC.memory_estimate(SC.DECODER["main"])
    assert m["ok"] and m["total_gib"] <= SC.MAX_GIB


def test_footprint_model_reproduces_rev3_measurements_and_new_profiles_fit():
    """rev 4: the calibrated model reproduces the rev 3 gpu_check footprints (GiB) and the profiles fit TARGET_GIB."""
    a = SC.memory_estimate(dict(max_rows=5, kv_fail_token_rows=40960))["total_gib"]
    b = SC.memory_estimate(dict(max_rows=48, kv_fail_token_rows=51200))["total_gib"]
    assert abs(a - 9.079) < 0.01 and abs(b - 10.548) < 0.01
    assert not SC.memory_estimate(dict(max_rows=48, kv_fail_token_rows=52000))["ok"]     # the rev 3 profile fails
    for prof in ("main", "retry"):
        d = SC.DECODER[prof]
        m = SC.memory_estimate(d)
        assert m["ok"] and m["total_gib"] <= SC.TARGET_GIB and d["kv_budget"] < d["kv_fail_token_rows"]
    assert SC.memory_estimate(SC.DECODER["retry"])["total_gib"] < SC.memory_estimate(SC.DECODER["main"])["total_gib"]

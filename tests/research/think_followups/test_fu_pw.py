"""CPU tests of item 2b's position weights (fu_core.pw_buckets, bucket weights in FadingAdd) and the gate's reported
false-alarm risk. The loop gate itself is the shared scripts/think/loop_gate.py (tests in tests/think_edit/
test_loop_gate.py, patches/think_edit_gate)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in ("think_followups", "think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", p))
mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import fu_core as F    # noqa: E402

def test_pw_buckets():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(300):
        n = 300
        rank = (rng.random(n) < np.r_[0.5, np.full(n - 1, 0.2)]).astype(int)    # rate 0.5 at j = 0, 0.2 after
        rows.append(dict(rank=list(rank)))
    pw = F.pw_buckets(rows, horizon=256, min_obs=200, clip=1.0)
    b = pw["buckets"]
    assert b[0] == [0, 1, 1.0] and all(0 <= w <= 1 for _, _, w in b)
    assert b[-1][1] == 256 and all(b[i][1] == b[i + 1][0] for i in range(len(b) - 1))
    assert abs(b[3][2] - 0.4) < 0.08                       # 0.2 / 0.5
    assert F.bucket_weight(0, b) == 1.0 and F.bucket_weight(256, b) == 0.0 and F.bucket_weight(5, b) == b[3][2]
    # small buckets merge; clip keeps w <= 1 even where the rate exceeds the answer-start rate
    few = [dict(rank=[1, 0, 1, 1]) for _ in range(3)]
    pw2 = F.pw_buckets(few, horizon=8, min_obs=200, clip=1.0)
    assert pw2["buckets"] == [[0, 1, 1.0], [1, 4, pytest.approx(2 / 3)]]   # 1..3 pooled forward; no data past 3
    hi = [dict(rank=[1] + [1] * 10) for _ in range(30)]
    hi[0]["rank"][0] = 0
    pw3 = F.pw_buckets(hi, horizon=8, min_obs=1)
    assert pw3["max_raw_w"] > 1 and max(w for _, _, w in pw3["buckets"]) == 1.0
    with pytest.raises(ValueError):
        F.pw_buckets([dict(rank=[0, 1])], horizon=8)
    s = F.schedule("pw", n=10, buckets=[[0, 1, 1.0], [1, 4, 0.5]])
    assert s.tolist() == [1.0, 0.5, 0.5, 0.5, 0, 0, 0, 0, 0, 0]


def test_fadingadd_bucket_weights_per_row():
    import fu_mlx as FM
    v = np.random.default_rng(1).normal(size=8).astype(np.float32)
    fa = FM.FadingAdd(v, 2.0, "generated", buckets=((0, 1, 1.0), (1, 3, 0.5)))
    fa.steer_mlx(mx.zeros((2, 3, 8)), ["a", "b"], "final")
    o = fa.steer_mlx(mx.zeros((2, 1, 8)), ["a", "b"], "decode")                 # k = 1: 0.5
    assert np.allclose(np.array(o[0, 0]), v * 1.0, atol=1e-6)
    fa.steer_mlx(mx.zeros((2, 1, 8)), ["a", "b"], "decode")                     # k = 2
    o = fa.steer_mlx(mx.ones((2, 1, 8)), ["a", "b"], "decode")                  # k = 3: past the buckets -> 0
    assert np.array_equal(np.array(o), np.ones((2, 1, 8), np.float32))
    st = FM.build_steering([(1, v, 2.0)], "pw", buckets=[[0, 1, 1.0], [1, 3, 0.5]])
    assert st[0].intervention.buckets == ((0, 1, 1.0), (1, 3, 0.5))


def test_gate_risk():
    r = F.gate_risk(400)
    assert abs(r["expected_false_alarms"] - 400 / 4350) < 1e-12 and 0.08 < r["p_any_false_alarm"] < 0.1

"""decode_speed q35paged rev 3.2 (tests only; CPU, float32, tiny Qwen3.5): closes fork_dd/REPORT.md section 5 by
measurement. The rev 3.1 file (test_ds_paged_q35_r3.py, live) is unchanged; its test_8a (strict xfail) and test_8b
stay. Here:
8b2 no state corruption + the offline re-draw: logits agree up to and at the first divergent position, AND each
    divergent draw, re-drawn with bc_mlx.sample_rows at batch 1 under the row's own key key_seed(h, position) on each
    engine's captured logits, reproduces BOTH engines' tokens (a boundary flip between near-equal distributions under
    the same key). Otherwise the draw is batch-dependent -- a bc_mlx sampler bug shared by both engines -- and the test
    prints Q35_REDRAW_BATCH_DEPENDENT and fails.
8c  per-row draw records (position, key seed) are identical across the engines under forced parks and forks, and the
    paged engine's positions are contiguous (no draw consumed twice or skipped across a park / re-admit)."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.environ.get("Q35_REPO") or os.environ["SAND_TEST_ROOT"]
for _d in (os.path.join(LIVE, "tests", "decode_speed"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
from test_ds_paged_q35_r3 import (NEVER, PQ, Base, _fork_park_case, clean, mx, no_pool_full, r3, run,  # noqa: E402,F401
                                  tiny)
import bc_core as BC                         # noqa: E402
import bc_mlx as M                           # noqa: E402


def test_8b2_no_state_corruption_and_offline_redraw(r3):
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
        if first is None:
            continue
        gap = float(np.max(np.abs(la[first] - lb[first])))
        assert gap <= 1e-4, (k, first, gap)
        spec = next(x for g in G for x in g if x.key == k)
        seed = BC.key_seed(BC.stream_hash(7, spec.meta.get("qid", spec.group), spec.stream), first)
        redraw = [int(M.sample_rows(mx, mx.array(np.asarray(lx, np.float32))[None], [spec.temp], [spec.top_p],
                                    spec.top_k, [seed]).tolist()[0]) for lx in (la[first], lb[first])]
        got = [int(t0[first]), int(t1[first])]
        if redraw != got:
            print(f"Q35_REDRAW_BATCH_DEPENDENT {k} position {first} redraw {redraw} engines {got}")
        assert redraw == got, (k, first, redraw, got)
        diverged.append((k, first, gap, got))
    print(f"Q35_NEAR_TIE diverged rows (key, position, logit gap, [padded, paged] tokens) {diverged}")
    clean(r[0])


def test_8c_draw_records_equal_under_parks_and_forks(r3):
    """Every draw a row makes is recorded as (position, seed) -- position = len(gen) at the draw, seed =
    bc_core.key_seed(h, position), the sampler's key -- in both engines. Under forced parks and forks they must be the
    same per row over the positions both runs reached; the paged engine's positions are contiguous 0, 1, 2, ..."""
    b = tiny()
    G, kw = _fork_park_case()
    vec = {3: np.zeros(64, np.float32)}

    def recorded(cls, **k):
        rec = {}
        orig = cls._sample

        def spy(self, rows, logits):
            for r in rows:
                rec.setdefault(r.spec.key, []).append((len(r.gen), BC.key_seed(r.h, len(r.gen))))
            return orig(self, rows, logits)
        out = run(type(f"Rec{cls.__name__}", (cls,), {"_sample": spy}), b, G, vecs=vec, **k)
        return out, rec
    f, rf = recorded(Base(), stop=NEVER)
    p, rp = recorded(PQ.paged_q35_class(Base()), **kw)
    assert p[0].stats["parks"] > 0 and any(len(g) > 1 for g in G)
    assert set(rf) == set(rp)
    for k in rf:
        a, c = rf[k], rp[k]
        n = min(len(a), len(c))
        assert a[:n] == c[:n], k
        assert [x[0] for x in c] == list(range(len(c))), k             # no repeat / skip across parks
    clean(p[0])

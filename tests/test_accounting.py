"""The live accounting / Eq. casc (sand_steer.sand.accounting) against the research derivations: sm_core.sand_res (cascade
"tokens", live "tokens_par") and bc_core.derive_d(.., "d2s", ..)."""
import numpy as np

from sand_steer import _research
from sand_steer.sand import accounting as A

_research.activate()
import bc_core as B   # noqa: E402
import sm_core as SC  # noqa: E402


def _rec(n, pred, correct):
    return dict(n_gen=int(n), pred=pred, correct=bool(correct), loop=False, cap_hit=False, token_ids=[5] * int(n))


def test_eq_live_and_casc_match_sand_res():
    rng = np.random.default_rng(0)
    preds = ["18", "18.00", None, "7"]
    for _ in range(500):
        off = _rec(rng.integers(1, 400), preds[rng.integers(4)], rng.integers(2))
        nud = _rec(rng.integers(1, 400), preds[rng.integers(4)], rng.integers(2))
        on = _rec(rng.integers(1, 3000), "18", rng.integers(2))
        r = SC.sand_res(off, nud, on)
        a = A.agree(off["pred"], nud["pred"])
        assert r["fired"] == (not a)
        assert A.casc(off["n_gen"], nud["n_gen"], on["n_gen"], a) == dict(tokens=r["tokens"], steps=r["steps"])
        assert A.live(off["n_gen"], nud["n_gen"], on["n_gen"], a) == dict(tokens=r["tokens_par"], steps=r["steps_par"])
        d = B.derive_d(B.rec_view(off, lambda t: b"5", "end"), B.rec_view(nud, lambda t: b"5", "end"),
                       B.rec_view(on, lambda t: b"5", "any"), lambda v, t: False, "d2s", B.Cmp("end", "end", 0))
        assert d["fired"] == r["fired"] and d["tokens"] == r["tokens_par"] and d["correct"] == r["correct"]


def test_none_never_agrees_and_strings_compare_raw():
    assert not A.agree(None, None)
    assert not A.agree("18", "18.00")
    assert A.agree("18", "18")

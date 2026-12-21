"""CPU tests of scripts/branch_compare/bc_core.py (no model, no MLX): token text, the checkpoint parser, the
comparison rules on full and PARTIAL views (live == offline), majority logic, prune, cost accounting, option
derivation, selection, the RNG key mixing and the push weights."""
from __future__ import annotations

import os
import sys
from fractions import Fraction as Fr

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "scripts", "branch_compare"))
import bc_core as B   # noqa: E402

CH = list("0123456789= +\nx.,$-")
VOC = {c: i + 1 for i, c in enumerate(CH)}


def piece(t):
    return CH[int(t) - 1].encode()


def ids(s):
    return [VOC[c] for c in s]


def view(s, rule="eq", final=None, finished=True, **kw):
    return B.branch_view(ids(s), piece, rule, final, finished, **kw)


# ------------------------------------------------------------------------------------------------- text / parser
def test_token_text_multibyte_and_ends():
    vocab = {"a": 1, "b": 2}
    pb = B.PieceBytes(vocab)
    assert pb(1) == b"a" and pb(99) == b""
    pieces = {1: "é".encode()[:1], 2: "é".encode()[1:], 3: b"x"}
    text, ends = B.token_text([1, 2, 3], lambda t: pieces[t])
    assert text == "éx" and ends == [0, 1, 2]
    inc = B.IncText(lambda t: pieces[t])
    for t in (1, 2, 3):
        inc.append(t)
    assert inc.text == text and inc.ends == ends


def test_byte_level_alphabet_roundtrip():
    b2u = B._bytes_to_unicode()
    assert len(b2u) == 256 and sorted(b2u.values()) == list(range(256))
    assert b2u["Ġ"] == 32 and b2u["A"] == 65


def test_checkpoint_rules():
    s = "x = 12\n3 + 4 = 7, so 1,200 = 1200\nx $5\n"
    eq = [v for v, _ in B.checkpoints(s, "eq", True)]
    assert eq == [12, 7, 1200]
    any_ = [v for v, _ in B.checkpoints(s, "any", True)]
    assert any_ == [12, 3, 4, 7, 1200, 1200, 5]
    line = [v for v, _ in B.checkpoints(s, "line", True)]
    assert line == [12, 1200, 5]
    assert B.checkpoints(s, "end", True) == []


def test_open_run_is_not_a_checkpoint_until_closed():
    assert B.checkpoints("x = 12", "eq", False) == []          # "12" may continue ("123")
    assert [v for v, _ in B.checkpoints("x = 12 ", "eq", False)] == [12]
    assert [v for v, _ in B.checkpoints("x = 12", "eq", True)] == [12]
    assert B.checkpoints("x = 1,23", "eq", False) == []        # thousands group still open
    assert B.checkpoints("x = 3.", "eq", False) == []          # "3.5" possible
    assert [v for v, _ in B.checkpoints("x = -3 ", "any", False)] == [-3]


def test_known_at_token_counts():
    s = "x = 12 + 3"
    v = view(s, "any", finished=False)
    # "12" closed by the space at char 6 -> known after 7 tokens (one char per token); "3" open (not finished)
    assert v.cps == [(Fr(12), 7)]
    v2 = view(s, "any", finished=True)
    assert v2.cps == [(Fr(12), 7), (Fr(3), 10)]


def test_final_value_matches_scorer():
    assert B.final_value("18") == 18 and B.final_value("18.00") == 18 and B.final_value("\\$1,200") == 1200
    assert B.final_value(None) is None and B.final_value("3, 5, 7") is None


# ------------------------------------------------------------------------------------------------- compare
def test_pos_rule_and_finished_counts_with_final():
    a = view("= 1 = 2 = 3 ", final=Fr(3))
    b = view("= 1 = 2 = 4 ", final=Fr(4))
    ev = B.detect([a, b], B.parse_cmp("pos-eq"))
    assert ev.k == 2 and not ev.finals_only and ev.rewind == [8, 8]
    c = view("= 1 = 2 ", final=Fr(2))                         # finished with 2 checkpoints: k=2 uses its final
    ev2 = B.detect([a, c], B.parse_cmp("pos-eq"))
    assert ev2.k == 2 and ev2.t == max(12, 8)
    same = B.detect([a, view("= 1 = 2 = 3 ", final=Fr(3))], B.parse_cmp("pos-eq"))
    assert same is None


def test_contain_rule_order_insensitive_with_lag():
    a = view("= 2 = 3 = 5 ", final=Fr(5))
    b = view("= 3 = 2 = 5 ", final=Fr(5))
    assert B.detect([a, b], B.parse_cmp("pos-eq")) is not None
    assert B.detect([a, b], B.parse_cmp("contain-eq-4")) is None
    c = view("= 2 = 9 = 5 ", final=Fr(5))
    ev = B.detect([a, c], B.parse_cmp("contain-eq-2"))
    assert ev is not None and not ev.finals_only
    # finals differ but every value contained -> the finals comparison fires at the end
    d = view("= 2 = 3 ", final=Fr(3))
    e = view("= 2 = 3 = 5 ", final=Fr(5))
    ev3 = B.detect([d, e], B.parse_cmp("contain-eq-100"))
    assert ev3 is not None


def test_end_rule_only_finals():
    a, b = view("= 1 ", "end", final=Fr(1)), view("= 7 ", "end", final=Fr(1))
    assert B.detect([a, b], B.parse_cmp("end")) is None
    assert B.detect([a, view("= 1 ", "end", final=Fr(2))], B.parse_cmp("end")).finals_only
    assert B.detect([a, view("= 1 ", "end", final=None)], B.parse_cmp("end")) is not None   # no answer never agrees


@pytest.mark.parametrize("cmp", ["pos-eq", "pos-any", "pos-line", "contain-eq-3", "contain-any-5", "end"])
def test_live_partial_detection_equals_offline(cmp):
    """Feeding the views token by token (the live decoder) finds the same event time as the offline detect."""
    rng = np.random.default_rng(0)
    c = B.parse_cmp(cmp)
    for trial in range(60):
        texts = []
        for _ in range(int(rng.integers(2, 4))):
            parts = []
            for _ in range(int(rng.integers(1, 5))):
                parts.append(f"x = {int(rng.integers(0, 4))}" + ("\n" if rng.random() < .5 else " "))
            texts.append("".join(parts))
        finals = [Fr(int(rng.integers(0, 3))) for _ in texts]
        full = [view(t, c.view_rule, f) for t, f in zip(texts, finals)]
        off = B.detect(full, c)
        T = max(len(t) for t in texts)
        live_t = None
        for now in range(1, T + 2):
            vs = []
            for t, f in zip(texts, finals):
                fin = len(t) < now                   # lockstep: a row of length n is seen finished one step later
                vs.append(view(t[:now], c.view_rule, f if fin else None, fin))
            ev = B.detect(vs, c)
            if ev is not None:
                live_t = ev
                break
        if off is None:
            assert live_t is None
        else:
            assert live_t is not None and live_t.t == off.t and live_t.agree == off.agree


def test_majority_clique_and_final():
    T_, F_ = True, False
    assert B.majority_clique([[T_, T_, F_], [T_, T_, F_], [F_, F_, T_]]) == ([0, 1], False)
    assert B.majority_clique([[T_, F_, F_], [F_, T_, F_], [F_, F_, T_]]) == ([0], True)
    assert B.majority_clique([[T_, T_, T_], [T_, T_, F_], [T_, F_, T_]]) == ([0], True)   # two cliques of 2
    assert B.majority_final([Fr(1), Fr(2), Fr(2)]) == (1, False)
    assert B.majority_final([Fr(1), Fr(2), Fr(3)]) == (0, True)
    assert B.majority_final([None, None, Fr(3)]) == (0, True)
    assert B.majority_final([Fr(4), None, Fr(4)]) == (0, False)


# ------------------------------------------------------------------------------------------------- policies / cost
def test_trigger_keep_prune_and_cost():
    c = B.parse_cmp("pos-eq")
    a = view("= 1 = 2 = 3 ", final=Fr(3))
    b = view("= 1 = 2 = 4 xxxx", final=Fr(4))
    tr = B.trigger([a, b], c, "keep")
    assert tr.fired and tr.t == 12 and tr.spent == 12 + 12 and tr.rewind == 8
    pr = B.trigger([a, b], c, "prune", 2)                  # 2 agreeing checkpoints first -> pruned at t=8
    assert not pr.fired and pr.spent == len(ids("= 1 = 2 = 3 ")) + 8
    early = view("= 9 = 2 = 3 ", final=Fr(3))
    assert B.trigger([a, early], c, "prune", 2).fired
    agree = B.trigger([a, view("= 1 = 2 = 3 ", final=Fr(3))], c, "keep")
    assert not agree.fired and agree.spent == 24


def test_derive_b_a0_a_c_d_costs():
    c = B.parse_cmp("pos-eq")
    a = view("= 1 = 2 = 3 ", final=Fr(3), correct=True)
    b = view("= 1 = 5 = 4 ", final=Fr(4))
    on = dict(correct=True, n_gen=100)
    r = B.derive_b([a, b], on, c, "keep", 2)
    assert r["fired"] and r["tokens"] == 8 + 8 + 100 and r["correct"]
    r0 = B.derive_a0([a, b], dict(correct=False, n_gen=40), c, "keep", 2)
    assert r0["tokens"] == 16 + 40 and not r0["correct"]
    e = B.a_request([a, b], c, "keep", 2)
    assert e == 4
    ra = B.derive_a([a, b], dict(correct=True, n_new=30, rewind=e), c, "keep", 2)
    assert ra["tokens"] == 16 + 30
    with pytest.raises(ValueError):
        B.derive_a([a, b], dict(correct=True, n_new=30, rewind=e + 1), c, "keep", 2)
    cv = B.derive_c_end([a, b, view("= 1 = 2 = 4 ", final=Fr(4))])
    assert cv["tokens"] == 36 and cv["fired"]
    # d: off/nudge agree -> off's answer, on stopped at max(len)
    on_v = view("= 2 " * 30, "any", Fr(3), correct=True)
    has = B.on_numbers(ids("= 2 " * 30), piece)
    d2 = B.derive_d(a, view("= 1 = 2 = 3 xx", final=Fr(3)), on_v, has, "d2", c)
    assert not d2["fired"] and d2["tokens"] == 12 + 14 + 14 and d2["correct"]
    d2b = B.derive_d(a, b, on_v, has, "d2", c)
    assert d2b["fired"] and d2b["tokens"] == 8 + 8 + 120
    d3 = B.derive_d(a, b, on_v, has, "d3", c)               # on shows 2 (a's value at the event) -> a continues
    assert d3["lookahead"] and d3["tokens"] == 12 + 8 + 8
    d1 = B.derive_d(a, b, on_v, has, "d1", c)
    assert d1["tokens"] == 12 + 12 + 120 and d1["correct"]   # 3 vs 4 vs 3 -> majority 3


def test_d2s_string_compare_and_reference():
    a = view("= 18 ", final=Fr(18), pred="18", correct=True)
    b = view("= 18 ", final=Fr(18), pred="18.00", correct=True)
    on = view("= 18 " * 10, "any", Fr(18), correct=False)
    has = B.on_numbers(ids("= 18 " * 10), piece)
    assert B.derive_d(a, b, on, has, "d2e", B.parse_cmp("end"))["fired"] is False
    assert B.derive_d(a, b, on, has, "d2s", B.parse_cmp("end"))["fired"] is True
    o = dict(pred="18", correct=True, n_gen=5, token_ids=[])
    n = dict(pred="18.00", correct=True, n_gen=6, token_ids=[])
    onr = dict(pred="18", correct=True, n_gen=50, token_ids=[])
    assert B.d_reference(o, n, onr, strings=True)["tokens"] == 5 + 6 + 50
    assert B.d_reference(o, n, onr, strings=False)["tokens"] == 5 + 6 + 6


# ------------------------------------------------------------------------------------------------- selection
def _row(name, acc, loop=0.0, cap=0.0, tok=500.0):
    return dict(name=name, acc=acc, loop_rate=loop, cap_rate=cap, tokens=dict(mean=tok))


def test_selection_gate_without_token_cut():
    base = _row("off", 0.833)
    rows = [_row("a", 0.86, tok=900), _row("b", 0.86, tok=800), _row("c", 0.90, loop=0.01), _row("d", 0.833)]
    assert B.select(rows, base)["name"] == "b"
    assert B.gate_reasons(rows[2], base) == ["loop"] and B.gate_reasons(rows[3], base) == ["not_above_off"]
    assert B.select([rows[3]], base) is None


def test_option_row_stats():
    ids_ = ["q1", "q2", "q3", "q4"]
    res = {"q1": dict(correct=True, tokens=10, fired=True), "q2": dict(correct=False, tokens=20),
           "q3": dict(correct=True, tokens=30), "q4": dict(correct=True, tokens=40, loop=True)}
    off = {"q1": 0.0, "q2": 1.0, "q3": 1.0, "q4": 1.0}
    r = B.option_row("x", ids_, res, off, n_boot=200)
    assert r["acc"] == 0.75 and r["gains"] == 1 and r["losses"] == 1 and r["trigger_rate"] == 0.25
    assert r["loop_rate"] == 0.25 and r["tokens"]["mean"] == 25.0


# ------------------------------------------------------------------------------------------------- rng / push
def test_key_seed_deterministic_and_distinct():
    h0, h1 = B.stream_hash(1, "q", "b0"), B.stream_hash(1, "q", "b1")
    assert h0 != h1 and B.stream_hash(1, "q", "b0") == h0
    ks = {B.key_seed(h0, p) for p in range(1000)}
    assert len(ks) == 1000 and all(0 <= k < 2 ** 32 for k in ks)
    assert B.key_seed(h0, 5) != B.key_seed(h1, 5)


def test_push_weights():
    assert [B.push_weight(k, None) for k in range(3)] == [1.0, 0.0, 0.0]
    assert [B.push_weight(k, 20.0) for k in (0, 10, 20, 30)] == [1.0, 0.5, 0.0, 0.0]


def test_cmp_parse_and_names():
    for s in ("pos-eq", "contain-eq-100", "end", "contain-line-25"):
        assert B.parse_cmp(s).name == s
    for s in ("pos", "contain-eq", "foo", "contain-eq-x"):
        with pytest.raises(ValueError):
            B.parse_cmp(s)
    assert B.DEFAULT_CMP == "contain-eq-100"


def test_make_record_scoring():
    import think_core as C
    style = C.ThinkStyle("think_tag", 90, 91, False)
    dec = lambda t: "".join(CH[i - 1] for i in t)
    loop = dict(n=20, window=4096, min_repeats=4)
    r = B.make_record(ids("x = 18"), "stop", dec, style, False, "18", loop, key="k")
    assert r["correct"] and r["pred"] == "18" and r["n_gen"] == 6 and not r["loop"]
    r2 = B.make_record(ids("x = 18"), "length", dec, style, False, "18", loop)
    assert not r2["correct"] and r2["cap_hit"]
    r3 = B.make_record(ids("x = 18"), "loop_gate", dec, style, False, "18", loop)
    assert r3["loop"] and r3["cap_hit"] and not r3["correct"]
    r4 = B.make_record(ids("x = 18"), "stopped", dec, style, False, "18", loop)
    assert r4["stopped"] and not r4["correct"] and r4["answer_text"] is None


def test_resolve_majority_uses_third_branch_evidence():
    """Review S2: one disagreeing pair -> the third branch decides from its numbers (not a tie to branch 0)."""
    c = B.parse_cmp("contain-eq-2")
    a = view("= 2 = 7 = 9 ", final=Fr(9), finished=False)
    b_ = view("= 2 = 8 = 9 ", final=Fr(9), finished=False)
    k = view("= 2 = 8 = 9 ", final=Fr(9), finished=False)
    ev = B.detect([a, b_, k], c)
    kind, clique, tie = B.resolve_majority([a, b_, k], ev, c)
    assert kind == "clone" and clique == [1, 2] and not tie          # branch 0 is the minority
    # finals of two finished branches differ while the third runs -> wait; all finished -> vote
    f0, f1 = view("= 2 ", final=Fr(2)), view("= 2 ", final=Fr(3))
    run = view("= 2 xxxxxxxxx", finished=False)
    ev2 = B.detect([f0, f1, run], B.parse_cmp("contain-eq-100"))
    assert B.resolve_majority([f0, f1, run], ev2, B.parse_cmp("contain-eq-100"))[0] == "wait"
    fin = view("= 2 xxxxxxxxx", final=Fr(3))
    ev3 = B.detect([f0, f1, fin], B.parse_cmp("contain-eq-100"))
    assert B.resolve_majority([f0, f1, fin], ev3, B.parse_cmp("contain-eq-100"))[0] == "vote"


def test_d3_uses_offending_values():
    """Review S3: d3 compares the OFFENDING values (contain: i's v and j's value at t_v), not later ones."""
    c = B.parse_cmp("contain-eq-2")
    a = view("= 2 = 7 = 1 = 1 ", final=Fr(1))
    b_ = view("= 2 = 8 = 5 = 5 ", final=Fr(5))
    ev = B.detect([a, b_], c)
    vals = B._event_values([a, b_], ev)
    assert vals == [Fr(7), Fr(8)]                       # not the later 1 / 5


def test_minus_between_numbers_is_not_a_sign():
    assert [v for v, _ in B.checkpoints("5-3 = 2 ", "any", True)] == [5, 3, 2]
    assert [v for v, _ in B.checkpoints("x = -3 ", "any", True)] == [-3]
    assert [v for v, _ in B.checkpoints("x = **18** ", "eq", True)] == [18]

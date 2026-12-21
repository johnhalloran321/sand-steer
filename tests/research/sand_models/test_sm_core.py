"""CPU tests of scripts/sand_models/sm_core.py (no MLX, no model): registry facts, layer scaling, grid, SAND
derivation and decode steps, step-0 gate, selection rules (selection gate for the nudge alone, SAND must strictly beat the
plain-sample SAND row, FALLBACK label), memory estimates."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
os.environ.setdefault("SANDM_REPO", os.environ["SAND_TEST_ROOT"])
sys.path.insert(0, os.path.join(ROOT, "scripts", "sand_models"))
import sm_core as SC          # noqa: E402
import bc_core as B           # noqa: E402


def test_layer_scaling_matches_reference_depths():
    assert SC.layers_for("qwen3-0.6b") == [7, 11, 15, 19]          # 28 layers: Qwen3-1.7B's own candidates
    assert SC.layers_for("qwen3-1.7b") == [7, 11, 15, 19]
    assert SC.layers_for("qwen3-4b-8bit") == [9, 14, 19, 24]            # 36 layers
    assert SC.layers_for("qwen3.5-4b-8bit") == [8, 13, 17, 22]          # 32 layers
    g = SC.grid("qwen3-4b-8bit")
    assert len(g) == 12 and g[0]["name"] == "n|L9|raw" and g[-1]["name"] == "n|L24|s0.4"
    assert len({x["name"] for x in g}) == 12


def test_registry_matches_think_steer_where_present():
    import think_steer as TS
    for nm in ("qwen3-4b-8bit", "qwen3.5-4b-8bit", "qwen3-1.7b"):
        m = SC.MODELS[nm]
        e = TS.MODEL_SAMPLING[m.get("card_ref", nm)]          # rev 10: the 8-bit models share their card entry
        assert e["verified"] and (e["repo"] == m["repo"] or "card_ref" in m)
        for mode in ("off", "on"):
            assert {k: e[mode][k] for k in ("temperature", "top_p", "top_k")} == m["sampling"][mode]
        assert sorted(e["extra_stop_ids"]) == sorted(m["extra_stop_ids"])
    assert "qwen3-0.6b" not in TS.MODEL_SAMPLING        # verified in this README from the upstream card instead
    assert SC.MODELS["qwen3-0.6b"]["sampling"] == SC.MODELS["qwen3-4b-8bit"]["sampling"]
    for nm, m in SC.MODELS.items():
        eot = {"gemma4": "<turn|>", "granite": "<|end_of_text|>"}.get(m["family"], "<|im_end|>")   # rev 13 / 23
        assert set(m["extra_stop_ids"]) <= set(m["stop_ids"]) and m["ids"][eot] in m["stop_ids"]


def test_resid_alpha_and_classes():
    assert SC.resid_alpha("raw", 3.0, 10.0) == 1.0
    assert SC.resid_alpha(0.2, 4.0, 10.0) == pytest.approx(0.5)
    c = SC.classes({"a": 1, "b": 0, "c": 1, "d": 0}, {"b": 1, "d": 0}, "abcd")     # on only where off is wrong
    assert c == dict(a="R", b="H", c="R", d="W")
    h = SC.on_health([dict(cap_hit=False, think_closed=True)] * 9 + [dict(cap_hit=True, think_closed=False)])
    assert h["on_cap"] == pytest.approx(0.1) and h["on_think_closed"] == pytest.approx(0.9) and not h["stop_reasons"]
    h = SC.on_health([dict(cap_hit=True, think_closed=False)] * 2 + [dict(cap_hit=False, think_closed=None)] * 8)
    assert len(h["stop_reasons"]) == 2


def _rec(pred, correct, n, loop=False, cap=False, ids=None):
    return dict(pred=pred, correct=correct, n_gen=n, loop=loop, cap_hit=cap, token_ids=ids or [1] * n)


def test_sand_res_equals_derive_d_d2s_and_steps():
    rng = np.random.default_rng(0)

    def piece(t):
        return b"a"
    for _ in range(200):
        po, pn = rng.choice(["18", "18.00", "7", None], 2)
        off = _rec(po, bool(rng.integers(2)), int(rng.integers(1, 50)))
        nud = _rec(pn, bool(rng.integers(2)), int(rng.integers(1, 50)))
        on = _rec("18", bool(rng.integers(2)), int(rng.integers(1, 90)), cap=bool(rng.integers(2)))
        got = SC.sand_res(off, nud, on)
        vo, vn, von = (B.rec_view(r, piece, "end") for r in (off, nud, on))
        ref = B.derive_d(vo, vn, von, lambda v, t: False, "d2s", B.Cmp("end", "end", 0))
        for k in ("correct", "fired", "loop", "cap_hit"):
            assert got[k] == ref[k], k
        assert got["tokens_par"] == ref["tokens"]
        t = max(off["n_gen"], nud["n_gen"])
        assert got["steps_par"] == (t if not got["fired"] else max(t, on["n_gen"]))
        assert got["steps"] == t + (on["n_gen"] if got["fired"] else 0)                 # the cascade
        assert got["tokens"] == off["n_gen"] + nud["n_gen"] + (on["n_gen"] if got["fired"] else 0)
    # "18" vs "18.00" disagree (raw strings): on answers
    r = SC.sand_res(_rec("18", True, 5), _rec("18.00", True, 9), _rec("18", False, 40))
    assert r["fired"] and r["correct"] is False and r["steps"] == 49 and r["tokens"] == 54 and r["steps_par"] == 40
    r = SC.sand_res(_rec("18", True, 5), _rec("18", True, 9), _rec("3", False, 40))
    assert not r["fired"] and r["correct"] and r["steps"] == 9 and r["tokens"] == 5 + 9 and r["tokens_par"] == 5 + 9 + 9


def test_step0_gate():
    g = SC.step0_gate([1, 0, 0, 1] * 25, [1, 1, 0, 1] * 25, 0.03, n_boot=200)
    assert g["cont"] and g["gap"] == pytest.approx(0.25)
    g = SC.step0_gate([1, 1, 0, 1] * 25, [1, 1, 0, 1] * 25, 0.03, n_boot=200)
    assert not g["cont"] and g["gap"] == 0.0
    g = SC.step0_gate([1] * 97 + [0] * 3, [1] * 100, 0.03, n_boot=200)
    assert g["cont"]                       # exactly the margin continues


def _row(name, acc, tok=100.0, loop=0.0, cap=0.0):
    return dict(name=name, acc=acc, tokens=dict(mean=tok), loop_rate=loop, cap_rate=cap, cfg=dict(name=name))


def test_selection_rules_and_fallback_label():
    base = _row("off", 0.80, 100.0, 0.01, 0.01)
    n = [_row("a", 0.85, 110.0), _row("b", 0.86, 110.0, loop=0.02), _row("c", 0.84, 100.0), _row("d", 0.90, 200.0)]
    pk = SC.select_nudge(n, base)
    assert pk["name"] == "a"                             # b loops more, d breaks the 1.15x token cut
    plain = _row("plain", 0.88)
    s = [_row("a", 0.88, 300.0), _row("b", 0.90, 900.0, cap=0.5), _row("c", 0.89, 500.0), _row("d", 0.89, 400.0)]
    sp = SC.select_sand(s, base, plain)
    assert sp["name"] == "b"                              # cap waived; strictly above plain; max acc
    s[1]["loop_rate"] = 0.05
    assert SC.select_sand(s, base, plain)["name"] == "d"   # tie 0.89 -> fewer tokens
    assert SC.select_sand([_row("a", 0.88)], base, plain) is None     # equal to plain: no pick
    assert SC.sand_reasons(_row("a", 0.88), base, plain) == ["not_above_plain"]
    p = SC.picks_from(None, sp)
    assert p["nudge"] is None and p["sand_label"].startswith("FALLBACK")
    p = SC.picks_from(pk, sp)
    assert p["sand_label"] == "val SAND pick"
    G = [dict(name="a"), dict(name="b")]
    assert [g["name"] for g in SC.test_cfgs(dict(nudge="a", sand="a"), G)] == ["a", "plain"]
    assert [g["name"] for g in SC.test_cfgs(dict(nudge="a", sand="b"), G)] == ["a", "b", "plain"]
    assert [g["name"] for g in SC.test_cfgs(dict(nudge=None, sand=None), G)] == ["plain"]


def test_memory_estimates_fit_and_known_dims():
    for nm in SC.ORDER + (SC.REF_MODEL,):
        e = SC.memory_estimate(nm)
        assert e["ok"] and e["total_gb"] <= SC.MAX_GIB, (nm, e)     # rev 32: was 10.5 (GB; the line is now 11.0 GiB)
        assert e["rows_at_cap"] >= 1, nm
    assert SC.kv_token_bytes(SC.MODELS["qwen3-1.7b"]) == 114688          # branch_compare.kv_row_bytes's value
    assert SC.kv_token_bytes(SC.MODELS["qwen3-4b-8bit"]) == 147456
    assert SC.kv_token_bytes(SC.MODELS["qwen3.5-4b-8bit"]) == 32768
    assert SC.state_bytes(SC.MODELS["qwen3.5-4b-8bit"]) == 24 * (32 * 128 * 128 * 4 + 3 * 8192 * 2)
    assert SC.memory_estimate("qwen3-4b-8bit")["rows_at_cap"] == 2             # rev 10: 8-bit weights leave room for 2
    # the reference calibration: Qwen3-1.7B's measured bc_test_dfull footprint was 10.18 GB at this fail line
    assert abs(SC.memory_estimate("qwen3-1.7b")["total_gb"] - 10.18) < 0.3


def test_stored_verdict_criterion():
    """rev 4: first 16 identical in >= 0.75 of rows AND first 64 identical in >= 0.375; median first divergence."""
    st = {q: list(range(100)) for q in "abcdefgh"}
    got = {q: list(range(100)) for q in "abcdefgh"}
    for q in "abc":                                       # 5 of 8 identical to 64; 2 diverge at 20, 1 at 40
        got[q][20 if q != "c" else 40] = -1
    v = SC.stored_verdict(got, st, list(st))
    assert v["ok"] and v["first_short_identical"] == 1.0 and v["first_long_identical"] == 0.625
    assert SC.first_diff([1, 2, 3], [1, 2]) == 2 and SC.first_diff([1, 2], [1, 3]) == 1
    for q in "abcde":                                     # only 3 of 8 identical to 64 -> 0.375: still ok
        got[q][30] = -1
    assert SC.stored_verdict(got, st, list(st))["ok"]
    got["f"][30] = -1                                     # 2 of 8 -> fails the long clause
    assert not SC.stored_verdict(got, st, list(st))["ok"]
    for q in "abc":
        got[q][5] = -1                                    # 5 of 8 identical to 16 -> fails the short clause
    v = SC.stored_verdict(got, st, list(st))
    assert v["first_short_identical"] == 0.625 and not v["ok"]


def test_restart_verdict_prefix_uses_same_shape_reference():
    """rev 6: the discarded greedy prefix is compared with the same rows decoded in the SAME wave shape; a near-tie flip
    between that shape and the final batch-1 row no longer fails it, a real prefix mismatch still does."""
    got = {"a": [5, 6, 7, 8], "b": [1, 2, 3, 4]}           # final rows (batch 1)
    solo = dict(got)
    ref = dict(got)
    log = [dict(key="a", at=1, gen=[9])]                    # discarded token 9 (decoded at batch 3)
    assert not SC.restart_verdict(got, solo, ref, log, True)["ok"]                         # rev 5 behaviour
    assert SC.restart_verdict(got, solo, ref, log, True, prefix_ref={"a": [9, 6], "b": [1]})["ok"]
    assert not SC.restart_verdict(got, solo, ref, log, True, prefix_ref={"a": [4, 6], "b": [1]})["ok"]


def test_memory_units_gib():
    """rev 8: the gate is 10.5 GiB (rev 32: 11.0 GiB, hard 11.5, soft 10.5; USER DECISION 2026-12-09) (memguard / SM_PROBE_MAX_GB units); predicted footprints are reported in GiB and the
    Qwen3-1.7B calibration (memguard 10.18 GiB at its fail line) is reproduced within 0.15 GiB."""
    assert SC.MAX_GIB == 11.0 and SC.HARD_GIB == 11.5 and SC.SOFT_GIB == 10.5      # rev 32 (was MAX_GIB 10.5)
    for nm in SC.ORDER:
        e = SC.memory_estimate(nm)
        assert e["ok"] and e["footprint_gib_pred"] <= SC.MAX_GIB and "GiB" in e["units"], (nm, e)   # rev 32: was 10.5
    assert abs(SC.memory_estimate("qwen3-1.7b")["footprint_gib_pred"] - 10.18) < 0.15


def test_batched_rule_margin_for_06b_only():
    """rev 9 (user decision 2026-12-06): Qwen3-0.6B's batched one-branch check uses the margin rule alone; the 4B models
    keep the tolerance rule AND the margin rule."""
    assert SC.MODELS["qwen3-0.6b"]["batched_rule"] == "margin"
    assert "batched_rule" not in SC.MODELS["qwen3-4b-8bit"] and "batched_rule" not in SC.MODELS["qwen3.5-4b-8bit"]
    assert SC.batched_ok("margin", False, []) is True                 # drift alone: noise for 0.6B
    assert SC.batched_ok("margin", True, [dict(first_diff=7)]) is False
    assert SC.batched_ok("tolerance", False, []) is False
    assert SC.batched_ok("tolerance", True, []) is True
    assert SC.batched_ok("tolerance", True, [dict(first_diff=0)]) is False
    assert SC.ORDER[-1] == "qwen3-0.6b"


def test_rev10_8bit_registry():
    """rev 10 (user decision): every model >= 4B runs in 8-bit MLX weights; Qwen3-4B is Qwen's official repo (the
    mlx-community one is a fallback outside ORDER); Qwen3.5-4B is community-quantized; 1.7B / 0.6B stay bf16."""
    assert SC.LEGACY_ORDER == ("qwen3-4b-8bit", "qwen3.5-4b-8bit", "qwen3-0.6b")     # rev 23: no longer the default
    assert SC.ORDER == ("qwen3.5-0.8b", "minicpm5-1b", "gemma-4-e2b", "qwen3.5-2b", "minicpm5-2b", "qwen3-0.6b")
    q4, q35 = SC.MODELS["qwen3-4b-8bit"], SC.MODELS["qwen3.5-4b-8bit"]
    assert q4["repo"] == "Qwen/Qwen3-4B-MLX-8bit" and q4["quant"] == dict(group_size=128, bits=8) and not q4["community"]
    assert q4["fallback"] not in SC.ORDER and SC.MODELS[q4["fallback"]]["repo"] == "mlx-community/Qwen3-4B-8bit"
    assert q35["repo"] == "mlx-community/Qwen3.5-4B-MLX-8bit" and q35["community"] and q35["quant"]["bits"] == 8
    assert "bf16" in SC.MODELS["qwen3-0.6b"]["repo"] and "bf16" in SC.MODELS["qwen3-1.7b"]["repo"]
    for nm in SC.MODELS:
        assert ("8bit" in nm) == ("quant" in SC.MODELS[nm]), nm
    for nm in ("qwen3-4b-8bit", "qwen3.5-4b-8bit"):
        e = SC.memory_estimate(nm)
        assert e["ok"] and e["footprint_gib_pred"] <= 10.0 + 1e-9 and e["rows_at_cap"] >= 2, (nm, e)


def test_gate_of_reads_old_keys():
    assert SC.gate_of({"gate": ["loop"], "guarded": ["cap"], "rule0": ["tok"]}) == ["loop"]
    assert SC.gate_of({"guarded": ["cap"], "rule0": ["tok"]}) == ["cap"]       # val.json from the "guarded" naming
    assert SC.gate_of({"rule0": ["tok"]}) == ["tok"]                           # val.json from the "rule0" naming
    assert SC.gate_of({"gate": []}) == [] and SC.gate_of({}) == []

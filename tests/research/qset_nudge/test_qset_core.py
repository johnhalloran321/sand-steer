"""CPU tests of scripts/think_followups/qset_core.py (numpy only) and of qset_nudge's selection / report arithmetic.
The real-data tests only READ the repo's outputs (skipped when absent) and never print prompt / answer text."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in ("think_followups", "think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", p))
import qset_core as Q     # noqa: E402
import fu_core as F       # noqa: E402

REAL = os.environ.get("QSET_REAL_ROOT", os.environ["SAND_TEST_ROOT"])
R_OUT = os.path.join(REAL, "outputs")
R_STATES = (sorted(__import__("glob").glob(os.path.join(R_OUT, "onpolicy_edit/qwen3-1.7b/gsm8k/data/*/keep_*")))
            or [os.path.join(R_OUT, "missing")])[0]   # sand_steer: was the paper run's hashed keep dir
R_PAIR = os.path.join(R_OUT, "think_steer/qwen3-1.7b/gsm8k")
R_OFF = os.path.join(R_OUT, "onpolicy_edit/qwen3-1.7b/gsm8k/gens/opfit_op_none.jsonl")
HAVE_REAL = all(os.path.exists(p) for p in (R_STATES, os.path.join(R_PAIR, "deltas_fit.npz"), R_OFF,
                                            os.path.join(R_PAIR, "gens", "fit_on.jsonl")))


# ------------------------------------------------------------------------------------------------- the identity
@pytest.mark.parametrize("nE,nH,D", [(435, 34, 64), (5, 1, 7), (1, 9, 3)])
def test_set_formula_identity(nE, nH, D):
    """v_full (the set formula) == |E|/(|E|+|H|) [mean h_off(E) - mean h_off(H)] + |H|/(|E|+|H|) v_hard, exactly."""
    r = np.random.default_rng(nE + nH)
    hE, hH, dH = r.normal(size=(nE, D)) * 50, r.normal(size=(nH, D)) * 50 + 3, r.normal(size=(nH, D)) * 20
    v = Q.set_formula(hE, hH, dH)
    dec = Q.decomposition(hE, hH, dH)
    assert dec["wE"] == nE / (nE + nH) and dec["wH"] == nH / (nE + nH)
    assert np.max(np.abs(v - dec["recombined"])) < 1e-10 * max(1.0, np.max(np.abs(v)))
    # by hand: union mean minus negatives mean
    hand = (hE.sum(0) + (hH + dH).sum(0)) / (nE + nH) - hH.mean(0)
    assert np.allclose(v, hand, rtol=0, atol=1e-10)
    assert np.allclose(dec["v_hard"], dH.mean(0))
    # the same questions on both sides cancel: v_full does not depend on a common shift of every h_off
    assert np.allclose(Q.set_formula(hE + 7.0, hH + 7.0, dH), v, atol=1e-9)


def test_bf16_roundtrip_and_cos():
    x = np.asarray([1.0, -2.5, 3.140625, 1e-3, 65504.0], np.float32)
    y = Q.bf16_to_f32(Q.f32_to_bf16_bits(x))
    assert np.array_equal(y[:3], x[:3]) and np.all(np.abs(y - x) <= np.abs(x) * 2 ** -8)
    assert Q.cos(np.ones(3), 2 * np.ones(3)) == pytest.approx(1.0)
    assert Q.vec_sha(x) == F.vec_sha(x)


# -------------------------------------------------------------------------------------------- synthetic fit
def write_states(d, ids, H, layers, extra_rows=2, drop=()):
    """onpolicy_edit-format states: meta.json items, sel.npz (item, j) with j == 0 the answer start, h_L<l>.npy bf16."""
    os.makedirs(d, exist_ok=True)
    keep = [i for i in ids if i not in drop]
    items = [dict(id=i, off_start=10, n=3) for i in keep]
    it, jj = [], []
    for k in range(len(keep)):
        for j in range(1 + extra_rows):
            it.append(k)
            jj.append(j)
    np.savez(os.path.join(d, "sel.npz"), item=np.asarray(it), j=np.asarray(jj))
    json.dump(dict(items=items, layers=list(layers), complete=True, keep_key="k", labels_key="l",
                   stats=dict(all_positions=dict(dropped=dict(no_on_trace=len(drop))))), open(os.path.join(d, "meta.json"), "w"))
    pos = {i: n for n, i in enumerate(ids)}
    for l in layers:
        rows = []
        for k, i in enumerate(keep):
            for j in range(1 + extra_rows):
                rows.append(H[l][pos[i]] if j == 0 else H[l][pos[i]] * 0 + 999.0)   # j > 0 rows must never be read
        np.save(os.path.join(d, f"h_L{l}.npy"), Q.f32_to_bf16_bits(np.asarray(rows, np.float32)))


def write_labels(path, lab):
    with open(path, "w") as f:
        f.write(json.dumps({"header": {"arm": "x"}}) + "\n")
        for i, c in lab.items():
            f.write(json.dumps(dict(id=i, sample=0, correct=bool(c))) + "\n")


def synth(tmp, n=24, D=16, layers=(3, 5), drop=(), seed=0):
    r = np.random.default_rng(seed)
    ids = [f"q{k}" for k in range(n)]
    H = {l: (r.normal(size=(n, D)) * 4 + 20).astype(np.float32) for l in layers}
    Dl = {l: (r.normal(size=(n, D)) * 3).astype(np.float32) for l in layers}
    arr = dict(ids=np.asarray(ids), layers=np.asarray(layers))
    for l in layers:
        arr[f"d_{l}"] = Dl[l]
        arr[f"hoff_norm_{l}"] = np.linalg.norm(H[l], axis=1)
        arr[f"hon_norm_{l}"] = np.linalg.norm(H[l] + Dl[l], axis=1)
    dp = os.path.join(tmp, "deltas_fit.npz")
    np.savez(dp, **arr)
    write_states(os.path.join(tmp, "states"), ids, H, layers, drop=drop)
    off = {i: (k % 3 != 0) for k, i in enumerate(ids)}          # wrong for k % 3 == 0
    on = {i: (k % 5 != 1) for k, i in enumerate(ids)}           # wrong for k % 5 == 1
    write_labels(os.path.join(tmp, "off.jsonl"), off)
    write_labels(os.path.join(tmp, "on.jsonl"), on)
    return ids, H, Dl, off, on, dp


def test_fit_synthetic(tmp_path):
    t = str(tmp_path)
    ids, H, Dl, off, on, dp = synth(t, drop=("q3",))
    fr = Q.fit(os.path.join(t, "states"), dp, os.path.join(t, "off.jsonl"), os.path.join(t, "on.jsonl"), [3, 5], ids)
    E = [i for i in ids if off[i] and on[i]]
    Hd = [i for i in ids if on[i] and not off[i]]
    assert fr["counts_all"]["E"] == len(E) and fr["counts_all"]["H"] == len(Hd)
    assert "q3" in Hd and fr["dropped_no_state"]["H"] == 1 and fr["counts_used"]["H"] == len(Hd) - 1
    assert sum(fr["counts_all"].values()) == len(ids) and fr["n_states"] == len(ids) - 1
    Hu = [i for i in Hd if i != "q3"]
    pos = {i: k for k, i in enumerate(ids)}
    for l in (3, 5):
        hb = {i: Q.bf16_to_f32(Q.f32_to_bf16_bits(H[l][pos[i]])).astype(np.float64) for i in ids}
        hE = np.asarray([hb[i] for i in E])
        hH = np.asarray([hb[i] for i in Hu])
        dH = np.asarray([Dl[l][pos[i]] for i in Hu], np.float64)
        want_full = np.concatenate([hE, hH + dH]).mean(0) - hH.mean(0)
        assert np.allclose(fr["vectors"][f"full:L{l}"], want_full.astype(np.float32), rtol=1e-6, atol=1e-5)
        # the nudged v_hard = mean delta over EVERY hard item (incl. q3, which has no state); the identity's term is
        # over the items with states
        dHall = np.asarray([Dl[l][pos[i]] for i in Hd], np.float64)
        assert np.allclose(fr["vectors"][f"hard:L{l}"], dHall.mean(0).astype(np.float32), rtol=1e-6, atol=1e-6)
        r = fr["layers"][str(l)]
        assert r["v_hard_nudge"]["n"] == len(Hd) and r["norm"]["v_hard"] == pytest.approx(np.linalg.norm(dH.mean(0)))
        assert r["identity_max_abs"] < 1e-9 and r["norm_check"]["ok"]
        assert r["v_hard_all_hard"]["n"] == len(Hd)                    # diagnostic over every hard item incl. q3
        assert r["vec_sha"]["full"] == Q.vec_sha(fr["vectors"][f"full:L{l}"])
    assert "vectors" not in Q.public(fr)


def test_fit_refusals(tmp_path):
    t = str(tmp_path)
    ids, H, Dl, off, on, dp = synth(t)
    S = os.path.join(t, "states")
    o, n = os.path.join(t, "off.jsonl"), os.path.join(t, "on.jsonl")
    with pytest.raises(SystemExit, match=r"QSET_FIT_FAIL layers \[7\] not in"):     # a layer missing from the deltas
        Q.fit(S, dp, o, n, [3, 7], ids)
    os.remove(os.path.join(S, "h_L5.npy"))
    with pytest.raises(SystemExit, match="QSET_FIT_FAIL layer 5: states file"):      # ... or from the states
        Q.fit(S, dp, o, n, [3, 5], ids)
    with pytest.raises(SystemExit, match="deltas ids != the fit split"):
        Q.fit(S, dp, o, n, [3], ids[:-1])
    # states at a DIFFERENT position (here: another item's state) fail the norm check
    pos = {i: k for k, i in enumerate(ids)}
    Hs = {l: np.roll(H[l], 1, axis=0) for l in H}
    write_states(os.path.join(t, "shuf"), ids, Hs, (3, 5))
    with pytest.raises(SystemExit, match="do not match think_steer's deltas"):
        Q.fit(os.path.join(t, "shuf"), dp, o, n, [3], ids)
    # a missing label
    lab = {i: off[i] for i in ids[1:]}
    write_labels(os.path.join(t, "off2.jsonl"), lab)
    with pytest.raises(SystemExit, match="lack a thinking-off / thinking-on label"):
        Q.fit(S, dp, os.path.join(t, "off2.jsonl"), n, [3], ids)
    assert pos  # (silence)


# ---------------------------------------------------------------------------------------------- flips / report
def test_flips_arithmetic():
    off = np.asarray([1, 1, 1, 0, 0, 0, 1, 0], float)
    arm = np.asarray([1, 0, 1, 1, 0, 1, 1, 0], float)
    m = Q.flips(arm, off)
    assert (m["gains"], m["losses"], m["net"], m["off_right"]) == (2, 1, 1, 4)
    assert m["acc"] == pytest.approx(5 / 8) and m["off_acc"] == pytest.approx(4 / 8)
    assert m["existence_acc"] == pytest.approx((4 + 2) / 8)
    assert m["acc"] - m["off_acc"] == pytest.approx((m["gains"] - m["losses"]) / m["n"])
    # existence acc = acc of the oracle gate: off where off is right, the arm otherwise
    gated = np.where(off == 1, off, arm)
    assert m["existence_acc"] == pytest.approx(gated.mean())
    with pytest.raises(ValueError):
        Q.flips([0.5, 1], [1, 1])
    with pytest.raises(ValueError):
        Q.flips([1, 1, 0], [1, 1])


def _row(name, kind, acc, tok=100.0, loop=0.0, cap=0.0, order=0):
    return dict(name=name, label=name, kind=kind, acc=acc, mean_gen_tokens=tok, loop_rate=loop, cap_hit_rate=cap,
                order=order)


def test_selection_gate_per_vector_no_fallback():
    import qset_nudge as QN
    S = SimpleNamespace(kinds=["full", "hard"], ratio=1.15)
    base = dict(acc=0.80, mean_gen_tokens=100.0, loop_rate=0.0, cap_hit_rate=0.0)
    rows = [_row("f1", "full", 0.90, tok=116.0, order=0),          # best acc but over the token cutoff
            _row("f2", "full", 0.85, loop=0.01, order=1),            # loop above off's
            _row("f3", "full", 0.80, order=2),                       # within cutoffs, ties off: NOT a strict beat
            _row("h1", "hard", 0.84, tok=110.0, order=3),
            _row("h2", "hard", 0.84, tok=105.0, order=4),            # same acc, fewer tokens -> wins
            _row("h3", "hard", 0.86, cap=0.01, order=5)]
    sel = QN.selection(S, rows, base)
    assert sel["full"]["pick"] is None and sel["full"]["info"]["reason"].startswith("no row within the cutoffs strictly")
    assert set(sel["full"]["info"]["excluded"]) == {"f1", "f2"}
    assert sel["hard"]["pick"]["name"] == "h2" and set(sel["hard"]["info"]["excluded"]) == {"h3"}
    sel2 = QN.selection(S, [r for r in rows if r["name"] in ("f1", "h3")], base)
    assert sel2["full"]["pick"] is None and sel2["hard"]["pick"] is None
    assert sel2["hard"]["info"]["reason"] == "no row within the cutoffs"


def test_metrics_and_summary_row():
    import qset_nudge as QN
    S = SimpleNamespace(nb=400)
    off = np.asarray([1, 1, 0, 0, 1, 0], float)
    arm = np.asarray([1, 0, 1, 1, 1, 0], float)
    row = dict(mean_gen_tokens=123.4, loop_rate=0.0, cap_hit_rate=0.0, length=dict(max=300))
    m = QN.metrics(S, row, arm, off)
    assert (m["gains"], m["losses"]) == (2, 1) and m["diff_vs_off"]["diff"] == pytest.approx(1 / 6)
    assert m["diff_vs_off"]["lo"] <= m["diff_vs_off"]["diff"] <= m["diff_vs_off"]["hi"]
    line = QN._mrow("x", m)
    assert "| x | 6 | 0.667 | 2 | 1 | 0.833 | 123 |" in line


# ------------------------------------------------------------------------------------------------- real data
@pytest.mark.skipif(not HAVE_REAL, reason="real outputs not present")
def test_real_label_counts_and_vectors():
    """The spec's fit table (single sample; stored `correct`): 435 / 34 / 12 / 19 on 500; 492 items have cached
    states (5 hard items lack one); the identity holds; v_hard is nearly the all-items mean delta (spec table 4)."""
    fit_ids = json.load(open(os.path.join(R_PAIR, "splits.json")))["fit"]
    fr = Q.fit(R_STATES, os.path.join(R_PAIR, "deltas_fit.npz"), R_OFF, os.path.join(R_PAIR, "gens", "fit_on.jsonl"),
               [11, 15, 19], fit_ids)
    assert fr["counts_all"] == dict(E=435, H=34, X=12, W=19)
    assert fr["n_states"] == 492 and fr["counts_used"] == dict(E=435, H=29, X=11, W=17)
    assert fr["dropped_no_state"] == dict(E=0, H=5, X=1, W=2)
    for l in ("11", "15", "19"):
        r = fr["layers"][l]
        assert r["identity_max_abs"] < 1e-9
        assert r["norm_check"]["ok"] and r["norm_check"]["shuffled_on_rel_median"] > 3 * r["norm_check"]["on_rel_median"]
        assert 0.98 < r["cos"]["v_hard__mean_delta_all"] < 1.0
        assert r["v_hard_all_hard"]["n"] == 34 and r["v_hard_all_hard"]["cos_with_v_hard"] > 0.999
        assert r["wE"] == pytest.approx(435 / 464)
        assert r["v_hard_nudge"]["n"] == 34 and r["v_hard_nudge"]["cos_v_hard_identity"] > 0.999
        assert 0.98 < r["v_hard_nudge"]["cos_mean_delta_all"] < 1.0
    # the 7 val/test thinking-off and thinking-on labels match the spec's val / test rows (stored `correct`)
    for sp, want in (("val", dict(E=123, H=15, X=2, W=10)), ("test", dict(E=243, H=32, X=6, W=19))):
        o = Q.load_labels(os.path.join(R_PAIR, "gens", f"{sp}_off.jsonl"))
        n = Q.load_labels(os.path.join(R_PAIR, "gens", f"{sp}_on.jsonl"))
        assert Q.counts(Q.classes(sorted(o), o, n)) == want

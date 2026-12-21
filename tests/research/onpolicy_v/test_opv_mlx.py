"""MLX-level tests on a tiny random Qwen3 (MLX CPU device, no real weights; 4 query heads / 2 KV heads, head_dim 8,
residual width 40 != attention width 32): zero V / o edits == unedited bit-exact; the rank-1-per-group V edit's
predicted push (captured z_h, edited positions only) == the actual attention-output change; weight-edit form == tap
form; the LP rows (z_h combined with the per-head J-lens coefficients) predict the lens margin of the actual push;
vectorised lens coefficients == te_mlx.lens_margin_change; generation phases (chunk / final / decode) apply the V edit
at exactly the teacher-forced positions; the o_proj comparison site."""
from __future__ import annotations

import numpy as np

from opv_helpers import mx, tiny, rows_for, want_all
import te_mlx as M
import te_ridge as RG
import te_ridge_mlx as RM
import te_onpolicy_mlx as OM
import te_opv as OV
import te_opv_mlx as TM

FW = dict(tok_budget=256, max_rows=4, chunk_tokens=12, pad=0)     # 3 positions per row per chunk: crosses chunks


def _model(dtype, seed=1):
    return tiny(dtype, seed=seed, d=40, nl=5)


def _rows(seed=0, n=4):
    return rows_for(np.random.default_rng(seed), n=n, lo=10, hi=22)


def _rand_v_edit(b, layer, rng, scale=0.3, groups=None):
    dm = TM.dims(b, layer)
    G, hd, Dm = dm["n_kv"], dm["hd"], dm["Dm"]
    Ug = rng.normal(size=(G, hd))
    Ug = (Ug / np.linalg.norm(Ug, axis=1, keepdims=True)).astype(np.float32)
    vb = (rng.normal(size=G * Dm) * scale).astype(np.float32)
    for g in range(G):
        if groups is not None and g not in groups:
            vb[g * Dm:(g + 1) * Dm] = 0
    return OV.v_edit(vb, Ug), Ug, vb


def test_zero_edits_bit_exact_and_capture_leaves_forward():
    b = _model(mx.bfloat16)
    rows = _rows(0)
    want, slot, n = want_all(rows)
    dm = TM.dims(b, 1)
    G, hd, Dm = dm["n_kv"], dm["hd"], dm["Dm"]
    rng = np.random.default_rng(3)
    base = np.array(RM.last_states(b, rows, want, slot, n, fw=FW).astype(mx.float32))
    zv = {1: dict(kind="factors", U=np.zeros((G * hd, 2), np.float32), V=rng.normal(size=(Dm, 2)).astype(np.float32)),
          3: dict(kind="dense", W=np.zeros((G * hd, Dm), np.float32))}
    got = np.array(TM.last_states(b, rows, want, slot, n, "v", zv, 2.0, FW).astype(mx.float32))
    assert np.array_equal(base, got)
    zo = {2: OM.lp_edit(np.zeros(dm["D"], np.float32), rng.normal(size=dm["o_in"]).astype(np.float32))}
    assert np.array_equal(base, np.array(TM.last_states(b, rows, want, slot, n, "o", zo, 1.0, FW).astype(mx.float32)))
    # a nonzero edit moves states; afterwards nothing stays installed
    e, _, _ = _rand_v_edit(b, 1, rng)
    moved = np.array(TM.last_states(b, rows, want, slot, n, "v", {1: e}, 1.0, FW).astype(mx.float32))
    assert not np.array_equal(base, moved)
    h0 = RM.capture_bits(b, rows, want, slot, n, h_layers=[1, 3], stop_at=3, fw=FW)
    z = TM.capture_z(b, rows, want, slot, n, [1, 3], fw=FW)
    h1 = RM.capture_bits(b, rows, want, slot, n, h_layers=[1, 3], stop_at=3, fw=FW)
    assert all(np.array_equal(h0[k], h1[k]) for k in h0) and z["z1"].shape == (n, dm["n_heads"] * Dm)
    assert np.array_equal(base, np.array(RM.last_states(b, rows, want, slot, n, fw=FW).astype(mx.float32)))
    # nesting would silently remove the outer edit on the inner exit: refused loudly
    import pytest
    with TM.Installed(b, "v", TM.providers("v", {1: e}, 1.0)):
        with pytest.raises(RuntimeError, match="nested"):
            TM.last_states(b, rows, want, slot, n, "v", {1: e}, 1.0, FW)
        with pytest.raises(RuntimeError, match="inside Installed"):
            TM.capture_z(b, rows, want, slot, n, [1], fw=FW)
    assert np.array_equal(moved, np.array(TM.last_states(b, rows, want, slot, n, "v", {1: e}, 1.0, FW)
                                          .astype(mx.float32)))


def test_predicted_push_equals_actual_attention_change():
    b = _model(mx.float32, seed=2)
    rows = _rows(1, n=4)
    want, slot, n = want_all(rows)
    rng = np.random.default_rng(4)
    l = 2
    dm = TM.dims(b, l)
    e, _, _ = _rand_v_edit(b, l, rng, scale=0.5, groups=[1])          # one group only: the GQA head mapping matters
    z = TM.capture_z(b, rows, want, slot, n, [l], fw=FW)[f"z{l}"].reshape(n, dm["n_heads"], dm["Dm"])
    o0 = TM.attn_out(b, rows, want, slot, n, l, fw=FW)
    o1 = TM.attn_out(b, rows, want, slot, n, l, "v", {l: e}, 1.0, FW)
    pred = OV.pred_push(z, RG.dense_of(e), TM.wo_f32(b, l), dm["n_kv"])
    act = (o1 - o0).astype(np.float64)
    assert np.linalg.norm(act) > 1e-3
    assert np.linalg.norm(pred - act) / np.linalg.norm(act) < 1e-4
    # linear in dW: twice the edit, twice the push
    e2 = dict(e, V=e["V"] * 2)
    act2 = TM.attn_out(b, rows, want, slot, n, l, "v", {l: e2}, 1.0, FW) - o0
    assert np.linalg.norm(act2 - 2 * act) / np.linalg.norm(act) < 1e-4
    # the wrong head mapping (h % n_kv instead of h // rep) does NOT reproduce it
    Wo = TM.wo_f32(b, l)
    hd = dm["hd"]
    dW = RG.dense_of(e)
    wrong = np.zeros_like(pred)
    for h in range(dm["n_heads"]):
        g = h % dm["n_kv"]
        wrong += (z[:, h] @ dW[g * hd:(g + 1) * hd].T) @ Wo[:, h * hd:(h + 1) * hd].T
    assert np.linalg.norm(wrong - act) / np.linalg.norm(act) > 1e-2
    # z must sum over edited positions only: an all-positions key (rows started at 0) predicts a different push
    rows0 = [M.TFRow(r.seq, 0, r.start + r.n) for r in rows]
    want0 = {q: rows[q].start + np.arange(rows[q].n) for q in range(len(rows))}
    slot0 = {(q, int(rows[q].start + j)): slot[(q, j)] for q in range(len(rows)) for j in range(rows[q].n)}
    zall = TM.capture_z(b, rows0, want0, slot0, n, [l], fw=FW)[f"z{l}"].reshape(n, dm["n_heads"], dm["Dm"])
    pall = OV.pred_push(zall, dW, Wo, dm["n_kv"])
    assert np.linalg.norm(pall - act) / np.linalg.norm(act) > 1e-2


def test_weight_edit_form_equals_tap_form():
    b = _model(mx.float32, seed=3)
    rows = [M.TFRow(r.seq[:r.start + r.n + 1], 0, r.start + r.n) for r in _rows(2, n=3)]     # every position edited
    want, slot, n = want_all(rows)
    e, _, _ = _rand_v_edit(b, 3, np.random.default_rng(5), scale=0.4)
    tap = np.array(TM.last_states(b, rows, want, slot, n, "v", {3: e}, 1.5, FW))
    with TM.WeightEdit(b, 3, e, 1.5):
        wt = np.array(RM.last_states(b, rows, want, slot, n, fw=FW))
    base = np.array(RM.last_states(b, rows, want, slot, n, fw=FW))
    assert np.linalg.norm(tap - base) > 1e-3
    assert np.allclose(tap, wt, atol=1e-5)
    # the weight is restored
    assert np.array_equal(base, np.array(RM.last_states(b, rows, want, slot, n, fw=FW)))


def test_lens_coef_dirs_matches_lens_margin_change():
    b = _model(mx.float32, seed=4)
    rng = np.random.default_rng(6)
    D = b.hidden_size
    H = mx.array(rng.normal(size=(23, D)).astype(np.float32))
    J = rng.normal(size=(D, D)).astype(np.float32) / np.sqrt(D) + np.eye(D, dtype=np.float32)
    dirs = rng.normal(size=(5, D)).astype(np.float32)
    ai, bi = rng.integers(0, 60, 23), rng.integers(0, 60, 23)
    for orient in ("Jh", "hJ"):
        got = TM.lens_coef_dirs(b.lm, mx.array(J), H, dirs, ai, bi, orient, chunk=7)
        for k in range(5):
            ref = M.lens_margin_change(b.lm, mx.array(J), H, mx.broadcast_to(mx.array(dirs[k]), H.shape), ai, bi,
                                       orient)
            assert np.allclose(got[:, k], ref, rtol=1e-4, atol=1e-5)


def test_lp_rows_predict_lens_margin_of_actual_push():
    """R_g(t) = sum_{h in g} c_{l,h}(t) z_h(t) with c from the per-head write directions W_o,h u_g: R . v equals the
    linearised J-lens margin of the ACTUAL attention-output push at the same states (exact up to bf16 storage)."""
    b = _model(mx.float32, seed=5)
    rows = _rows(3, n=3)
    want, slot, n = want_all(rows)
    rng = np.random.default_rng(7)
    l = 2
    dm = TM.dims(b, l)
    D = b.hidden_size
    u = rng.normal(size=D)
    u /= np.linalg.norm(u)
    Ug, dH, _ = OV.head_dirs(TM.wo_f32(b, l), u, dm["n_heads"], dm["n_kv"], dm["hd"])
    J = (np.eye(D) + 0.1 * rng.normal(size=(D, D))).astype(np.float32)
    hb = RM.capture_bits(b, rows, want, slot, n, h_layers=[l], stop_at=l, fw=FW)
    Hl = mx.array(RG.bits_f32(hb[f"h{l}"]))
    ai, bi = rng.integers(0, 60, n), rng.integers(0, 60, n)
    c = TM.lens_coef_dirs(b.lm, mx.array(J), Hl, dH, ai, bi, "Jh")                 # (n, H)
    zraw = TM.capture_z(b, rows, want, slot, n, [l], fw=FW)[f"z{l}"].reshape(n, dm["n_heads"], dm["Dm"])
    Rbits = TM.capture_z(b, rows, want, slot, n, [l], coef={l: c.astype(np.float32)}, fw=FW)[f"z{l}"]
    R = OV.combine(zraw, c, dm["n_kv"])
    assert Rbits.dtype == np.uint16 and Rbits.shape == R.shape
    assert np.allclose(RG.bits_f32(Rbits), R, rtol=1e-2, atol=1e-2 * np.abs(R).max())
    vb = (rng.normal(size=dm["n_kv"] * dm["Dm"]) * 0.3).astype(np.float32)
    e = OV.v_edit(vb, Ug)
    act = TM.attn_out(b, rows, want, slot, n, l, "v", {l: e}, 1.0, FW) - TM.attn_out(b, rows, want, slot, n, l, fw=FW)
    lens_act = M.lens_margin_change(b.lm, mx.array(J), Hl, mx.array(act.astype(np.float32)), ai, bi, "Jh")
    pred = R @ vb
    assert np.linalg.norm(pred - lens_act) / np.linalg.norm(lens_act) < 1e-3
    pb = RG.bits_f32(Rbits).astype(np.float64) @ vb
    assert np.linalg.norm(pb - lens_act) / np.linalg.norm(lens_act) < 2e-2


def test_generation_phases_apply_v_edit_at_teacher_forced_positions():
    """Prefill [0, start) as phase 'chunk' (untouched), the last prompt column as 'final' (edited), one decode step
    per answer token ('decode', edited), carrier = te_mlx.GenEdit positions 'generated' -> last-layer states equal
    the teacher-forced masked path (positions >= start) on the same tokens."""
    from mlx_vlm.models.cache import make_prompt_cache
    from steering.backends import mlx_backend as MB
    b = _model(mx.float32, seed=6)
    rng = np.random.default_rng(8)
    l, L = 2, b.num_layers - 1
    e, _, _ = _rand_v_edit(b, l, rng, scale=0.6)
    F = int(b.layers[l].mlp.down_proj.weight.shape[1])
    dn = OM.lp_edit(rng.normal(size=b.hidden_size).astype(np.float32), (rng.normal(size=F) * 0.1).astype(np.float32))
    # rev 4: also the V + MLP row (down edit at the layer output with its tap, V edit under SID_V + layer)
    for (site, ed), r in [(("v", {l: e}), r_) for r_ in _rows(4, n=2)] + \
            [(("vdown", {l: dn, TM.SID_V + l: e}), r_) for r_ in _rows(9, n=2)]:
        want, slot = {0: np.arange(r.n)}, {(0, j): j for j in range(r.n)}
        tf = np.array(TM.last_states(b, [r], want, slot, r.n, site, ed, 1.0, FW))
        tf0 = np.array(TM.last_states(b, [r], want, slot, r.n, site, None, 1.0, FW))
        provs, sts = TM.steering_for(site, dict(edits=ed, strength=1.0))
        emu = []
        with TM.Installed(b, site, provs):
            b._clear_controls()
            for st_ in sts:
                b._control(st_.layer).intervention = st_.intervention
            hs = {}
            b._control(L).capture = {"store": hs, "idx": L, "stop": False}
            cache = make_prompt_cache(b.lm)
            seq = list(r.seq)
            try:
                for ph, s, t in ([("chunk", 0, r.start), ("final", r.start, r.start + 1)] +
                                 [("decode", k, k + 1) for k in range(r.start + 1, r.start + r.n)]):
                    if t <= s:
                        continue
                    MB._CURRENT_PHASE = ph
                    b.lm(mx.array([seq[s:t]]), cache=cache)
                    if ph != "chunk":
                        emu.append(np.array(hs[L][0, -1]))
            finally:
                MB._CURRENT_PHASE = None
                b._clear_controls()
        emu = np.stack(emu)
        assert np.linalg.norm(tf - tf0) > 1e-3
        assert np.allclose(emu, tf, atol=1e-4), np.abs(emu - tf).max()


def test_o_site_push_is_rank1_at_edited_positions():
    b = _model(mx.float32, seed=7)
    rows = _rows(5, n=3)
    want, slot, n = want_all(rows)
    rng = np.random.default_rng(9)
    l = 3
    dm = TM.dims(b, l)
    u = rng.normal(size=dm["D"]).astype(np.float32)
    v = (rng.normal(size=dm["o_in"]) * 0.2).astype(np.float32)
    xo = RG.bits_f32(TM.capture_o(b, rows, want, slot, n, [l], fw=FW)[f"o{l}"])
    o0 = TM.attn_out(b, rows, want, slot, n, l, fw=FW)
    o1 = TM.attn_out(b, rows, want, slot, n, l, "o", {l: OM.lp_edit(u, v)}, 2.0, FW)
    pred = 2.0 * (xo.astype(np.float64) @ v)[:, None] * u[None, :]
    assert np.linalg.norm((o1 - o0) - pred) / np.linalg.norm(pred) < 1e-2          # x_o stored as bf16 bits


def _realised_push_ratio(rand_fn, aligned=True, seeds=range(6)):
    """Mean over controls of mean_t ||attention push of the control|| / mean_t ||attention push of the pick||, at a
    layer whose pick uses u_g = head_dirs(W_o, u_l) with u_l the TOP left singular direction of W_o (aligned: the
    audit's 0.67x case for the rev-2 control) or a random u_l."""
    b = _model(mx.float32, seed=8)
    rows = _rows(6, n=4)
    want, slot, n = want_all(rows)
    l = 2
    dm = TM.dims(b, l)
    Wo = TM.wo_f32(b, l)
    rng = np.random.default_rng(10)
    u = np.linalg.svd(Wo)[0][:, 0] if aligned else rng.normal(size=dm["D"])
    Ug, _, _ = OV.head_dirs(Wo, u / np.linalg.norm(u), dm["n_heads"], dm["n_kv"], dm["hd"])
    e = OV.v_edit((rng.normal(size=dm["n_kv"] * dm["Dm"]) * 0.3).astype(np.float32), Ug)
    o0 = TM.attn_out(b, rows, want, slot, n, l, fw=FW)
    pick = np.linalg.norm(TM.attn_out(b, rows, want, slot, n, l, "v", {l: e}, 1.0, FW) - o0, axis=1).mean()
    rs = []
    for s in seeds:
        r = rand_fn(e, Wo, dm["n_heads"], dm["n_kv"], dm["hd"], s)
        rs.append(np.linalg.norm(TM.attn_out(b, rows, want, slot, n, l, "v", {l: r}, 1.0, FW) - o0, axis=1).mean()
                  / pick)
    return float(np.mean(rs))


def test_random_controls_match_the_picks_realised_push():
    """rev 3 (audit M1): after calibration on rows A the control's realised attention push equals the pick's exactly
    on A (the rev-2 control, uncalibrated, was off by 4-19% here and 18-33% at real shapes per the audit) and stays
    within 10% on held-out rows B; aligned (top W_o direction) and random u_l."""
    b = _model(mx.float32, seed=8)
    A, B = _rows(6, n=4), _rows(7, n=4)
    wa, sa, na = want_all(A)
    wb, sb, nb = want_all(B)
    l = 2
    dm = TM.dims(b, l)
    Wo = TM.wo_f32(b, l)
    rng = np.random.default_rng(10)
    for aligned in (True, False):
        u = np.linalg.svd(Wo)[0][:, 0] if aligned else rng.normal(size=dm["D"])
        Ug, _, _ = OV.head_dirs(Wo, u / np.linalg.norm(u), dm["n_heads"], dm["n_kv"], dm["hd"])
        e = OV.v_edit((rng.normal(size=dm["n_kv"] * dm["Dm"]) * 0.3).astype(np.float32), Ug)
        oA, oB = TM.attn_out(b, A, wa, sa, na, l, fw=FW), TM.attn_out(b, B, wb, sb, nb, l, fw=FW)
        pA = TM.layer_push(b, A, wa, sa, na, l, "v", e, oA, FW)
        pB = TM.layer_push(b, B, wb, sb, nb, l, "v", e, oB, FW)
        rb = []
        for s in range(4):
            raw = {l: OV.random_v_like(e, Wo, dm["n_heads"], dm["n_kv"], dm["hd"], s)}
            ed, info = TM.calibrate_layers(b, A, wa, sa, na, "v", {l: e}, raw, FW)
            assert abs(TM.layer_push(b, A, wa, sa, na, l, "v", ed[l], oA, FW) / pA - 1) < 1e-3
            assert abs(info[str(l)]["before"] / pA - 1) > 1e-3 or s > 0       # the raw control was not already exact
            rb.append(TM.layer_push(b, B, wb, sb, nb, l, "v", ed[l], oB, FW) / pB)
        assert 0.9 <= float(np.mean(rb)) <= 1.1, (aligned, rb)

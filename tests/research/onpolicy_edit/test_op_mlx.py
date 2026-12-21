"""MLX-level tests on a tiny random Qwen3 (MLX CPU device, no real weights): zero edits == unedited, the J-lens LP edit
as ridge_edit RidgeDeltas == te_mlx.LPDelta at several layers, head_topk, truncated rows, op_ridge 'last' == ridge_edit's
ridge_b solve on teacher-forced-like synthetic data, and op_ridge 'chain' refresh semantics (top layer above the edits)."""
from __future__ import annotations

import os
import types

import numpy as np

from op_helpers import mx, tiny, rows_for
import te_core as K
import te_mlx as M
import te_ridge as RG
import te_ridge_mlx as RM
import te_onpolicy_mlx as OM
import ridge_edit as RE
import onpolicy_edit as OE


def _want(rows):
    want = {q: np.arange(rows[q].n) for q in range(len(rows))}
    slot, n = {}, 0
    for q in range(len(rows)):
        for j in range(rows[q].n):
            slot[(q, j)] = n
            n += 1
    return want, slot, n


FW = dict(tok_budget=256, max_rows=4, chunk_tokens=16, pad=0)


def test_zero_edits_bit_exact_and_joint_equals_lpdelta():
    b = tiny(mx.bfloat16, seed=1, d=32, nl=6)
    rows = rows_for(np.random.default_rng(0), n=4, lo=8, hi=20)
    want, slot, n = _want(rows)
    F = int(b.layers[0].mlp.down_proj.weight.shape[1])
    D = b.hidden_size
    rng = np.random.default_rng(2)

    def st(edits):
        return np.array(RM.last_states(b, rows, want, slot, n, edits=edits, fw=FW).astype(mx.float32))
    base = st(None)
    z = [(2, RM.RidgeDelta(OM.lp_edit(np.zeros(D, np.float32), rng.normal(size=F).astype(np.float32)), 1.0, "down")),
         (4, RM.RidgeDelta(dict(kind="dense", W=np.zeros((D, F), np.float32)), 2.0, "down"))]
    assert np.array_equal(base, st(z))
    u1, u2 = rng.normal(size=D).astype(np.float32), rng.normal(size=D).astype(np.float32)
    v1, v2 = (rng.normal(size=F) * 0.1).astype(np.float32), (rng.normal(size=F) * 0.1).astype(np.float32)
    lp = st([(2, M.LPDelta(u1, v1, 0.5)), (4, M.LPDelta(u2, v2, 0.5))])
    rd = st([(2, RM.RidgeDelta(OM.lp_edit(u1, v1), 0.5, "down")), (4, RM.RidgeDelta(OM.lp_edit(u2, v2), 0.5, "down"))])
    assert np.array_equal(lp, rd) and not np.array_equal(lp, base)


def test_head_topk_consistent_with_head_stats():
    b = tiny(mx.float32, seed=3)
    H = mx.array(np.random.default_rng(1).normal(size=(37, b.hidden_size)).astype(np.float32))
    ch = np.random.default_rng(2).integers(0, 60, size=37)
    bb = np.random.default_rng(3).integers(0, 60, size=37)
    t = OM.head_topk(b.lm, H, ch, k=5, chunk=16, ids_b=bb)
    s = M.head_stats(b.lm, H, ch, ids_b=bb)
    assert t["ids"].shape == (37, 5) and np.all(np.diff(t["lp"], axis=1) <= 0)
    assert np.array_equal(t["top1"], s["top1"]) and np.array_equal(t["ids"][:, 0], s["top1"])
    assert np.allclose(t["lp_chosen"], s["lp_t"]) and np.allclose(t["lp_b"], s["lp_b"]) and np.allclose(t["lp1"], s["lp1"])
    t2 = OM.head_topk(b.lm, H, ch, k=5)
    assert "lp_b" not in t2


def test_truncated_rows_same_states():
    b = tiny(mx.float32, seed=4)
    rows = rows_for(np.random.default_rng(5), n=3, lo=10, hi=20)
    want = {q: np.array([0]) for q in range(3)}
    slot = {(q, 0): q for q in range(3)}
    full = np.array(RM.last_states(b, rows, want, slot, 3, fw=FW))
    tr = [OM.truncated_row(r.seq, r.start, 1) for r in rows]
    short = np.array(RM.last_states(b, tr, want, slot, 3, fw=FW))
    assert np.allclose(full, short, atol=1e-5)


class FakeSplit:
    """A teacher-forced-like data split (sel + cached keys) built from tiny-model captures."""

    def __init__(self, b, rows, fork_every=2, layers=(1, 3, 5)):
        self.rows = rows
        self.items = [dict(id=f"i{q}") for q in range(len(rows))]
        item, js = [], []
        for q, r in enumerate(rows):
            for j in range(r.n):
                item.append(q)
                js.append(j)
        P = len(item)
        rng = np.random.default_rng(7)
        tgt = rng.integers(1, 59, size=P)
        b1 = (tgt + 1 + rng.integers(0, 50, size=P)) % 59 + 1
        div = np.arange(P) % fork_every == 0
        self.sel = dict(item=np.array(item), j=np.array(js), div=div, target=tgt,
                        top1=np.where(div, b1, tgt), top2=b1)
        want, slot = RM.sel_want(self.sel["item"], self.sel["j"], np.arange(P))
        self._bits = RM.capture_bits(b, rows, want, slot, P, h_layers=list(layers), a_layers=list(layers), fw=FW)

    def H(self, l):
        return self._bits[f"h{l}"]

    def A(self, l):
        return self._bits[f"a{l}"]


def _args(**kw):
    d = dict(op_gain=1.0, ridge_clamp=0.75, ridge_mu=0.1, ridge_lams="0.2,2", ridge_keys="down,resid",
             op_last_ks="1,full", op_last_strengths="1,2", ridge_spread="depth", op_chain_ks="full",
             op_chain_strengths="1", tok_budget=256, max_rows=4, chunk_tokens=16)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_op_ridge_last_reproduces_ridge_b_solve(tmp_path):
    b = tiny(mx.bfloat16, seed=5, d=32, nl=6)
    rows = rows_for(np.random.default_rng(8), n=6, lo=10, hi=24)
    S = FakeSplit(b, rows, layers=(5,))
    a = _args()
    dst = types.SimpleNamespace(p=lambda *x: os.path.join(str(tmp_path), *x))
    rows_out, info = OE.last_rows(a, b, dst, K.Ledger(None), S, 0)
    L = 5
    dsel = S.sel["div"]
    ic, ia = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    # ridge_edit.step_ridge_b's sequence, written out
    Hc = RG.bits_f32(S.H(L)[ic])
    Wd, eps = RE.head_grad_rows(b, S.sel["target"][ic], S.sel["top1"][ic])
    g = RG.margin_grad(Hc, Wd, eps)
    R, _ = RG.clamp_rows(RG.min_norm_targets(g, 1.0), Hc, 0.75)
    for kind in ("down", "resid"):
        X = S.A(L) if kind == "down" else S.H(L)
        Cc, Ca, B = RG.second_moment(X, ic), RG.second_moment(X, ia), RG.cross_moment(R, X, ic)
        for lam in (0.2, 2.0):
            dW, _ = RG.ridge_solve(Cc, Ca, B, lam, 0.1)
            r = next(x for x in rows_out if x["key"] == kind and x["lam"] == lam and x["k"] == "full" and
                     x["strength"] == 1.0)
            assert np.array_equal(r["edits"][L]["W"], dW.astype(np.float32))
            U, _ = RG.rank_basis(dW.astype(np.float32).astype(np.float64), B)
            r1 = next(x for x in rows_out if x["key"] == kind and x["lam"] == lam and x["k"] == 1 and x["strength"] == 2.0)
            assert np.allclose(RG.dense_of(r1["edits"][L]), RG.dense_of(RG.truncate(dW, U, 1)), atol=1e-5)
    assert len(rows_out) == 2 * 2 * 2 * 2 and len({x["name"] for x in rows_out}) == len(rows_out)
    # resolving again is fully cached (same content key)
    rows2, info2 = OE.last_rows(a, b, dst, K.Ledger(None), S, 0)
    assert all(f["cached"] for f in info2["fits"])


def test_op_chain_refresh_semantics(tmp_path):
    """The chain's layer-3 keys / top-layer state == a fresh capture with ONLY the fitted layer-1 edit installed, and
    the residual is measured at the TOP layer (5), above the last edited layer (3)."""
    b = tiny(mx.bfloat16, seed=6, d=32, nl=6)
    rows = rows_for(np.random.default_rng(9), n=6, lo=10, hi=24)
    S = FakeSplit(b, rows, layers=(1, 3, 5))
    a = _args(op_chain_layers="1,3")
    dst = types.SimpleNamespace(p=lambda *x: os.path.join(str(tmp_path), *x))
    b.num_layers = 6
    rows_out, info = OE.chain_rows(a, b, dst, K.Ledger(None), S, 0)
    assert info["refresh_forwards"] == 2 * 2          # 2 kinds x 2 lams x 1 rank, one refresh each (layer 3)
    for f in info["fits"]:
        assert [x["layer"] for x in f["layers"]] == [1, 3] and f["layers"][-1]["share"] == 1.0
        assert all(x["T"] == 5 for x in f["layers"])
    ic = np.flatnonzero(S.sel["div"])
    P = len(S.sel["div"])
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], np.arange(P))
    for f in info["fits"]:
        kind = f["kind"]
        r = next(x for x in rows_out if x["key"] == kind and x["lam"] == f["lam"])
        bits = RM.capture_bits(b, rows, want, slot, P, h_layers=[3, 5], a_layers=[3] if kind == "down" else [],
                               edits=[(1, RM.RidgeDelta(r["edits"][1], 1.0, kind))], stop_at=5, fw=FW)
        X = bits["a3"] if kind == "down" else bits["h3"]
        assert RG.arr_sha(X) == f["layers"][1]["keys_sha"]
        assert RG.arr_sha(RG.bits_f32(bits["h5"][ic])) == f["layers"][1]["top_sha"]

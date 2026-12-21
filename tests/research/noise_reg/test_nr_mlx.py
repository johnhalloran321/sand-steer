"""Tiny random Qwen3 on the MLX CPU device (no weights): arm A's fit path. rho = 0 reproduces onpolicy_edit.last_rows
(the op_ridge_last / tf_ridge_last solver) bit for bit, names included; rho > 0 solves the dropout normal equations
and shrinks the edit; fits are content-cached and keyed by rho."""
from __future__ import annotations

import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "tests", "onpolicy_edit"))

from op_helpers import mx, tiny, rows_for          # noqa: E402
from test_op_mlx import FakeSplit, _args           # noqa: E402
import te_core as K                                # noqa: E402
import te_ridge as RG                              # noqa: E402
import ridge_edit as RE                            # noqa: E402
import onpolicy_edit as OE                         # noqa: E402
import noise_reg as NRS                            # noqa: E402
import te_noise_reg as NR                          # noqa: E402


def _setup(tmp_path):
    b = tiny(mx.bfloat16, seed=5, d=32, nl=6)
    rows = rows_for(np.random.default_rng(8), n=6, lo=10, hi=24)
    S = FakeSplit(b, rows, layers=(5,))
    a = _args(ridge_keys="down,resid", op_last_ks="1,8,full")
    dst = types.SimpleNamespace(p=lambda *x: os.path.join(str(tmp_path), *x))
    return b, S, a, dst


def test_rho0_bit_exact_with_onpolicy_edit_last_rows(tmp_path):
    b, S, a, dst = _setup(tmp_path)
    ref, _ = OE.last_rows(a, b, dst, K.Ledger(None), S, 0)
    mine, info = NRS.last_rows_nr(a, b, dst, K.Ledger(None), S, [("p0", 0.0)], "last_r0", OE.ARM_NAME["last"],
                                  name_level=False)
    assert len(ref) == len(mine) > 0
    for x, y in zip(ref, mine):
        assert x["name"] == y["name"] and x["key"] == y["key"] and x["k"] == y["k"] and x["strength"] == y["strength"]
        assert RE.edits_sha(x["edits"]) == RE.edits_sha(y["edits"])
        assert RE.gen_name(x) == RE.gen_name(y)            # the same generation store name (content hash)
    # the same content key -> the same cached fit file name (onpolicy_edit's cache dir vs ours)
    hs = {f["key_hash"] for f in info["fits"]}
    assert hs == {f[:-4] for f in os.listdir(os.path.join(str(tmp_path), "ridge", "last", "fits"))}


def test_rho_positive_solves_the_dropout_system(tmp_path):
    b, S, a, dst = _setup(tmp_path)
    led = K.Ledger(None)
    lv = [("p0", 0.0), ("p0.3", NR.dropout_rho(0.3)), ("p0.5", NR.dropout_rho(0.5))]
    rows, info = NRS.last_rows_nr(a, b, dst, led, S, lv, "nrdo", "nr_drop_op_ridge_last")
    L = 5
    assert {r["nr_level"] for r in rows} == {"p0", "p0.3", "p0.5"}
    assert all(r["name"].startswith(f"nrdo_{r['nr_level']}_") for r in rows)
    assert len({f["key_hash"] for f in info["fits"]}) == len(info["fits"])            # rho is part of the key
    dsel = S.sel["div"]
    ic, ia = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    Hc = RG.bits_f32(S.H(L)[ic])
    Wd, eps = RE.head_grad_rows(b, S.sel["target"][ic], S.sel["top1"][ic])
    R, _ = RG.clamp_rows(RG.min_norm_targets(RG.margin_grad(Hc, Wd, eps), 1.0), Hc, 0.75)
    X = S.A(L)
    Cc, Ca, B = RG.second_moment(X, ic), RG.second_moment(X, ia), RG.cross_moment(R, X, ic)
    G0 = Cc + 0.2 * Ca
    m = np.trace(G0) / len(G0)
    norms = {}
    for lvl, rho in lv:
        r = next(x for x in rows if x["nr_level"] == lvl and x["key"] == "down" and x["lam"] == 0.2 and x["k"] == "full"
                 and x["strength"] == 1.0)
        W = r["edits"][L]["W"].astype(np.float64)
        G = G0 + 0.1 * m * np.eye(len(G0)) + rho * np.diag(np.diag(G0))
        assert np.allclose(W @ G, B, rtol=1e-4, atol=1e-4 * np.abs(B).max())
        norms[lvl] = np.linalg.norm(W)
    assert norms["p0"] > norms["p0.3"] > norms["p0.5"]
    rows2, info2 = NRS.last_rows_nr(a, b, dst, led, S, lv, "nrdo", "nr_drop_op_ridge_last")
    assert all(f["cached"] for f in info2["fits"])
    assert [RE.edits_sha(x["edits"]) for x in rows] == [RE.edits_sha(x["edits"]) for x in rows2]

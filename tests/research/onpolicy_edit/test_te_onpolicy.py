"""numpy-level tests of te_onpolicy (no model, no MLX): fork labelling on synthetic data, position keeping, top-k KL,
round metric / choice, the joint J-lens LP (one layer == think_edit E3's single-layer LP, both variants), the per-layer
split / prediction, and content-hash keys."""
from __future__ import annotations

import numpy as np
import pytest

import op_helpers  # noqa: F401  (paths)
import te_core as K
import te_lp_pool as LPP
import te_onpolicy as OP

CTL = {99}


def test_fork_agree_synthetic():
    off_tok = np.array([1, 2, 3, 4, 5, 99, 7, 8])
    on_top = np.array([1, 9, 3, 6, 5, 99, 7, 99])
    p_top = np.array([.9, .8, .4, .3, .2, .9, .95, .9])
    fork, agree, excl = OP.fork_agree(off_tok, on_top, p_top, CTL, 0.5)
    assert fork.tolist() == [False, True, False, False, False, False, False, False]
    assert agree.tolist() == [True, False, True, False, True, False, True, False]
    assert excl.tolist() == [False] * 5 + [True, False, True]
    # position 3: ON prefers 6 but only at p 0.3 -> unlabelled (neither); tau 0.25 makes it a fork
    f2, _, _ = OP.fork_agree(off_tok, on_top, p_top, CTL, 0.25)
    assert f2[3] and not (fork & agree).any() and not ((fork | agree) & excl).any()
    # tau boundary is inclusive
    f3, _, _ = OP.fork_agree(np.array([1]), np.array([2]), np.array([0.5]), set(), 0.5)
    assert f3.tolist() == [True]


def test_keep_positions_up_to_kth_fork():
    fork = np.zeros(20, bool)
    fork[[3, 7, 12]] = True
    agree = ~fork
    rng = np.random.default_rng(0)
    jf, ja, npre = OP.keep_positions(fork, agree, 2, rng, 100)
    assert jf.tolist() == [3, 7] and npre == 8 and ja.tolist() == [0, 1, 2, 4, 5, 6]
    jf, ja, npre = OP.keep_positions(fork, agree, 1, np.random.default_rng(0), 100)
    assert jf.tolist() == [3] and npre == 4 and ja.tolist() == [0, 1, 2]
    # fewer than K forks: the whole answer
    jf, ja, npre = OP.keep_positions(fork, agree, 5, np.random.default_rng(0), 100)
    assert jf.tolist() == [3, 7, 12] and npre == 20 and len(ja) == 17
    # agree subsampling is deterministic and sorted
    a1 = OP.keep_positions(fork, agree, 5, np.random.default_rng(1), 4)[1]
    a2 = OP.keep_positions(fork, agree, 5, np.random.default_rng(1), 4)[1]
    assert a1.tolist() == a2.tolist() and len(a1) == 4 and list(a1) == sorted(a1)
    # no forks, no agree
    jf, ja, npre = OP.keep_positions(np.zeros(5, bool), np.zeros(5, bool), 2, rng, 16)
    assert len(jf) == 0 and len(ja) == 0 and npre == 5


def test_topk_kl_and_runner_up():
    on_ids = np.array([[1, 2], [3, 4]])
    on_lp = np.log(np.array([[0.6, 0.4], [0.5, 0.5]]))
    off_ids = np.array([[1, 2], [5, 6]])
    off_lp = np.log(np.array([[0.6, 0.4], [0.7, 0.3]]))
    kl = OP.topk_kl(on_ids, on_lp, off_ids, off_lp)
    assert abs(kl[0]) < 1e-12                                  # identical distributions
    assert kl[1] == pytest.approx(0.5 * (np.log(0.5) - np.log(0.3)) * 2)       # floor = OFF's k-th log-prob
    ru = OP.runner_up(np.array([[5, 6, 7], [6, 5, 7]]), np.array([5, 5]))
    assert ru.tolist() == [6, 6]


def test_item_stats_digits_and_summary():
    off_tok = np.array([15, 2, 3, 4])
    on_top = np.array([16, 2, 9, 4])
    fork = np.array([True, False, True, False])
    agree = ~fork
    s = OP.item_stats(fork, agree, np.zeros(4, bool), off_tok, {15, 16}, on_top)
    assert s["n_fork"] == 2 and s["n_fork_digit"] == 1 and s["first_fork"] == 0
    summ = OP.summarize_items([s, dict(s, n_fork=0, first_fork=None, n_fork_digit=0)], {"loop": 1})
    assert summ["n_fork"] == 2 and summ["digit_share_of_forks"] == 0.5 and summ["dropped"] == {"loop": 1}
    assert summ["first_fork_j"]["share_j0"] == 1.0


def test_round_metric_and_choice():
    items = [dict(n=10, n_fork=1), dict(n=10, n_fork=3)]
    m = OP.fork_rate_metric(items, 0)
    assert m["fork_rate"] == pytest.approx(0.2)
    mb = OP.fork_rate_metric(items, 2)                          # dropped rows count as all-fork answers
    assert mb["fork_rate"] == pytest.approx((4 + 20) / (20 + 20)) and mb["fork_rate"] > m["fork_rate"]
    assert OP.choose_round({0: 0.3, 1: 0.2, 2: 0.2}) == 1      # ties -> earlier round
    assert OP.choose_round({0: None, 1: 0.5}) == 1
    assert OP.choose_round({0: None}) is None


def _rand_lp(rng, n_d=40, n_a=40, F=24):
    A = rng.standard_normal((n_d + n_a, F)).astype(np.float32)
    c = rng.standard_normal(n_d + n_a) * 0.5 + 1.0
    return A, c, np.arange(n_d), np.arange(n_d, n_d + n_a)


@pytest.mark.parametrize("variant", ["ours", "barry"])
def test_joint_lp_one_layer_reproduces_e3(variant):
    """One layer: the joint rows / solve are think_edit E3's single-layer LP (rows cc[:, None] * Af, the same solver)."""
    rng = np.random.default_rng(3)
    A, c, di, gi = _rand_lp(rng)
    key = dict(variant=variant, k=8, v_max_x_delta=10.0) if variant == "barry" else dict(variant="ours")
    pd = dict(iters=3000, omega=100.0, tol=1e-5)
    # E3 (think_edit.step_e3): cc[dpos, None] * Af[dpos]
    e3_d, e3_g = c[di, None] * A[di], c[gi, None] * A[gi]
    import think_edit as TE
    rows = np.concatenate([di, gi])
    scale_e3 = TE.col_std(A[rows])                                     # E3: raw-input std only
    v_e3, _ = LPP.solve_lp_job(key, e3_d, e3_g, 1.0, 1.0, 10.0, 16, 8, 60.0, scale_e3, pd)
    dt = np.float32 if variant == "barry" else np.float64
    Jd, Jg = OP.joint_rows([c], [A], di, dt), OP.joint_rows([c], [A], gi, dt)
    scale = OP.col_scale([A], rows, [c])                               # rev 3: x rms(c) (a common factor here)
    assert np.allclose(scale, scale_e3 * np.sqrt(np.mean(c[rows] ** 2)))
    v_j, _ = LPP.solve_lp_job(key, Jd, Jg, 1.0, 1.0, 10.0, 16, 8, 60.0, scale, pd)
    assert v_e3 is not None and np.array_equal(v_e3, v_j)
    assert np.array_equal(OP.col_scale([A], rows), scale_e3)          # our col_std copy == think_edit's


def test_col_scale_invariant_to_lens_rescaling():
    """audit M1: c_l -> g c_l, a_l -> a_l / g leaves the joint LP AND the column ranking unchanged."""
    rng = np.random.default_rng(9)
    A = [rng.standard_normal((50, 6)) for _ in range(2)]
    cc = [rng.standard_normal(50) + 2.0 for _ in range(2)]
    rows = np.arange(50)
    g = 10.0
    A2, cc2 = [A[0], A[1] / g], [cc[0], cc[1] * g]
    assert np.allclose(OP.joint_rows(cc, A, rows), OP.joint_rows(cc2, A2, rows))
    assert np.allclose(OP.col_scale(A, rows, cc), OP.col_scale(A2, rows, cc2))
    assert not np.allclose(OP.col_scale(A, rows), OP.col_scale(A2, rows))      # the rev-2 scale was not invariant


def test_joint_rows_split_and_pred():
    rng = np.random.default_rng(4)
    F, layers = 6, [10, 12, 15]
    A = [rng.standard_normal((9, F)).astype(np.float32) for _ in layers]
    cc = [rng.standard_normal(9) for _ in layers]
    rows = np.array([0, 4, 8])
    J = OP.joint_rows(cc, A, rows)
    assert J.shape == (3, 3 * F)
    v = np.zeros(3 * F, np.float32)
    v[F + 2] = 1.5
    v[2 * F] = -0.5
    vl = OP.split_v(v, layers, F)
    assert sorted(vl) == [12, 15] and vl[12][2] == 1.5
    pred = OP.joint_pred(cc, A, vl, layers, rows)
    assert np.allclose(pred, J @ v.astype(np.float64))
    assert np.allclose(OP.joint_pred(cc, A, vl, layers, rows, only=12) + OP.joint_pred(cc, A, vl, layers, rows, only=15),
                       pred)
    with pytest.raises(ValueError):
        OP.split_v(np.zeros(5), layers, F)


def test_accuracy_and_jlens_layers():
    p = np.array([1.0, 2.0, 3.0])
    acc = OP.accuracy(p, 2 * p)
    assert acc["median_ratio"] == 2.0 and acc["slope"] == pytest.approx(2.0) and acc["pearson"] == pytest.approx(1.0)
    oinfo = dict(offset_check=dict(per_layer={10: dict(winner=0), 11: dict(winner=1), "12": dict(winner=0)}))
    assert OP.jlens_layers(oinfo, [10, 11, 12]) == [10, 12]
    with pytest.raises(ValueError):                                   # audit N1: an unchecked layer fails loudly
        OP.jlens_layers(oinfo, [10, 11, 12, 13])
    assert OP.accuracy(np.zeros(0), np.zeros(0))["n"] == 0                     # empty fork set: no crash


def test_joint_rows_from_bits_and_dtype():
    """bf16 bits in, per-layer conversion, block-wise float32 output == float64 rows cast (no full float64 copy)."""
    rng = np.random.default_rng(5)
    A32 = [rng.standard_normal((7, 5)).astype(np.float32) for _ in range(2)]
    bits = [(x.view(np.uint32) >> 16).astype(np.uint16) for x in A32]
    A = [(b.astype(np.uint32) << 16).view(np.float32) for b in bits]
    cc = [rng.standard_normal(7) for _ in range(2)]
    rows = np.array([1, 3, 6])
    assert np.array_equal(OP.joint_rows(cc, bits, rows), OP.joint_rows(cc, A, rows))
    assert np.array_equal(OP.joint_rows(cc, bits, rows, np.float32), OP.joint_rows(cc, A, rows).astype(np.float32))


def test_content_keys():
    s = dict(gen="g", cap=1024, max_answer=512, topk=20, ids="x", cap_m=4096)
    k0 = OP.data_key(0, None, s, "fit")
    assert k0 == OP.data_key(0, None, dict(s), "fit")
    assert len({k0, OP.data_key(1, None, s, "fit"), OP.data_key(0, "e1", s, "fit"), OP.data_key(0, None, s, "val"),
                OP.data_key(0, None, dict(s, cap=2048), "fit"), OP.data_key(0, None, dict(s, topk=10), "fit")}) == 6
    a = np.arange(6, dtype=np.float32)
    assert OP.arr_sha(a) != OP.arr_sha(a.astype(np.float64)) and OP.arr_sha(a) != OP.arr_sha(a.reshape(2, 3))
    assert OP.arr_sha(a) == OP.arr_sha(a.copy())

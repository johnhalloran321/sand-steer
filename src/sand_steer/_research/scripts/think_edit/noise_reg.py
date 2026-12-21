"""noise_reg: regularise the best teacher-forced edit and the best on-policy edit of Qwen3-1.7B thinking OFF so the edit
follows the thinking-ON teacher less rigidly (stage noise_reg; README research-notes/patches/noise_reg/
README.md). Built on the think_steer pair, think_edit's cache and E1, onpolicy_edit's round-0 on-policy data and its
op_ridge_last / tf_ridge_last solver, ridge_edit's generation / selection / test code (ALL READ ONLY). Same splits,
sampling, seeds policy, scorer, 800-token val loop gate, selection rule (rows = [base] + finalists, base unless a
finalist STRICTLY beats it on val) and test protocol. No gradient training: closed forms and LP solves only.

Arms (user-approved 2026-12-03):
  A  ridge --nr-arm drop_op | drop_tf: input dropout p on the ridge keys of op_ridge_last (on-policy round-0 data) /
     tf_ridge_last (think_edit's teacher-forced cache) = ridge + rho diag(C_c + lam C_a), rho = p / (1 - p), closed
     form (te_noise_reg.ridge_solve_dropout); grid p x the arm's native lam x rank x strength grid
  B  lp --nr-arm conf: E1 lp_barry (last layer, Barry's k = 8 LP) with per-row margins delta_i = delta * w_i, w from
     thinking-ON's probability of the row's target (on_conf step), te_noise_reg.conf_weights; grid tau x E1's grid
  C  lp --nr-arm robust: E1 lp_barry with a robust stage 2 (l_inf ball of radius rho on each row's input,
     rho = r x mean std of the support columns), te_noise_reg.lp_fit_barry_robust; grid r x E1's grid
  D  (trajectory noise, D1 / D2) SHELVED by the user (revision 1, 2026-12-03) until after the joint training; the
     design sketch is the README's appendix. Not built.
Each arm: screen (exact cached teacher-forced metrics on its val data) -> finalists (top --nr-finalists-per-level of
EVERY regularisation level) -> gated val generations -> pick -> test (pick vs the fully random baseline through
--random-baseline shared --shared-random-gens).

Steps (one model load each, resumable by settings + input hash, every cache content-keyed):
  gpu_check   parity / alignment / throughput / memory (numbers only) -> gpu_check.json; the queue's gate
  on_conf     thinking-ON teacher-forced head pass over think_edit's fit rows -> p_on(target) at every fit position
  ridge       --nr-arm drop_op | drop_tf
  lp          --nr-arm conf | robust (LP solves run BEFORE the model loads)
  report      summary.json / summary.md (no model)
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import onpolicy_edit as OE       # noqa: E402  (also ridge_edit, think_edit, te_ridge, te_ridge_mlx, te_onpolicy)
import te_noise_reg as NR        # noqa: E402
import te_lp_mlx as LM           # noqa: E402  (stage mlx_lp: --lp-backend; MLX imported only by an mlx solve)

RE, OP, OM = OE.RE, OE.OP, OE.OM
TE, TS, C, K, M, LG, RG, RM = OE.TE, OE.TS, OE.C, OE.K, OE.M, OE.LG, OE.RG, OE.RM
NR_STAGE_VERSION = 1
NSTEPS = ("gpu_check", "on_conf", "ridge", "lp", "report")
RIDGE_ARMS = ("drop_op", "drop_tf")
LP_ARMS = ("conf", "robust")
ARM_NAME = dict(drop_op="nr_drop_op_ridge_last", drop_tf="nr_drop_tf_ridge_last", conf="nr_conf_lp_barry",
                robust="nr_robust_lp_barry")
ARM_SEED = dict(drop_op=0, drop_tf=1, conf=3, robust=4)        # 2 / 5 reserved (shelved arm D)
ARM_PREFIX = dict(drop_op="nrdo", drop_tf="nrdt", conf="nrcf", robust="nrrb")
DATA_STEPS = ("on_conf",)
DEFAULT_OUT = "outputs/noise_reg"


def fail(msg: str):
    raise SystemExit(f"NOISE_REG_FAIL {msg}")


def build_parser():
    ap = OE.build_parser()          # think_steer pair + think_edit + ridge_edit + onpolicy_edit arguments
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "step":
            act.choices = NSTEPS
            act.help = "noise_reg step"
    # rev 2 (audit S3): both ridge reference picks sit at the top of their s grid (s = 4 in {1, 2, 4}): add s = 8
    ap.set_defaults(op_last_strengths="1,2,4,8")
    g = ap.add_argument_group("noise_reg")
    g.add_argument("--nr-out-root", default=DEFAULT_OUT)
    g.add_argument("--nr-tag", default="")
    g.add_argument("--nr-arm", default="", help="ridge: drop_op | drop_tf; lp: conf | robust")
    g.add_argument("--nr-drop-ps", default="0.1,0.3,0.5", help="A: input-dropout rates p (rho = p / (1 - p))")
    g.add_argument("--nr-finalists-per-level", type=int, default=1,
                   help="finalists per regularisation level (top by te_core.screen_order within the level)")
    g.add_argument("--nr-conf-taus", default="0,0.3,0.6",
                   help="B: w = clip((p_on - tau) / (1 - tau), 0, 1) renormalised to mean 1 over the change rows")
    g.add_argument("--nr-conf-renorm", type=int, choices=(0, 1), default=0,
                   help="B: 1 = renormalise w to mean 1 over the change rows (rev-1 variant: raises the confident rows' "
                        "margins); default 0 = raw w <= 1, margins only relaxed where thinking-ON is unsure (audit S2)")
    g.add_argument("--nr-ref", type=int, choices=(0, 1), default=1,
                   help="rev 2 (audit S1): add the unregularised reference pick's exact config (onpolicy_edit / E1, read "
                        "from their result jsons) as one more val row of each arm, generated under THIS stage's "
                        "batching; it can be picked like any finalist")
    g.add_argument("--nr-robust-rs", default="0.03,0.1,0.3",
                   help="C: l_inf radius rho = r x mean std (Barry's column scale) of the k support columns")
    g.add_argument("--nr-smoke-items", type=int, default=0,
                   help="SMOKE only (needs a non-default --nr-out-root): restrict on_conf and the LP rows (arms B / C) "
                        "to the first N fit questions; the ridge arms always fit on their full data")
    g.add_argument("--nr-rcb-root", default="outputs/random_config_baseline",
                   help="random_config_baseline out-root (read only): the report's fully random baseline table")
    g.add_argument("--gc-max-ulp", type=float, default=0.0,
                   help="gpu_check c1: the rebuilt p = 0 fits must match onpolicy_edit's stored fits to this many "
                        "fp32 ulp (0 = bit-exact). Runtime only")
    g.add_argument("--gc-lp-solve", type=int, choices=(0, 1), default=1,
                   help="gpu_check c2: re-solve E1's lp_barry e0.1 LP through the conf path with w = 1 and compare "
                        "bit for bit with E1's stored solution (~100 s CPU). Runtime only")
    return ap


RUNTIME_KEYS = OE.RUNTIME_KEYS | {"gc_lp_solve", "gc_max_ulp", "nr_rcb_root"}
DATA_IRRELEVANT = tuple(OE.DATA_IRRELEVANT) + ("nr_drop_", "nr_conf_", "nr_robust_", "nr_finalists", "lp_", "barry_",
                                               "pdhg_", "rdo_", "e1_", "e3_", "e4_", "jlens", "entropy_",
                                               "screen_items", "test_tf_items")


OTHER_ARM_KEYS = dict(drop_op=("nr_conf_", "nr_robust_"), drop_tf=("nr_conf_", "nr_robust_"),
                      conf=("nr_drop_", "nr_robust_"), robust=("nr_drop_", "nr_conf_"))


def step_settings(a, step: str) -> dict:
    keys = [k for k in vars(a) if k not in RUNTIME_KEYS and not k.startswith("length_") and k != "lp_backend"]
    if step in DATA_STEPS:          # a grid change never reruns the data steps
        keys = [k for k in keys if not k.startswith(DATA_IRRELEVANT)]
    elif step in ("ridge", "lp") and a.nr_arm in OTHER_ARM_KEYS:     # review S6: another arm's grid is not an input
        keys = [k for k in keys if not k.startswith(OTHER_ARM_KEYS[a.nr_arm])]
    extra = LM.key_extra(a) if step in ("lp", "gpu_check") else {}   # mlx_lp: lp_backend only when mlx, and only
    # for the steps that solve LPs (review nit 13: on_conf / ridge / report results do not depend on it)
    return dict(nr_version=NR_STAGE_VERSION, step=step, **{k: getattr(a, k) for k in sorted(keys)}, **extra)


def _floats(s):
    return [float(x) for x in str(s).split(",") if x.strip()]


def ndir(a, src) -> str:
    return os.path.join(a.nr_out_root, a.model, os.path.basename(src.out) + (f"_{a.nr_tag}" if a.nr_tag else ""))


def result_name(a) -> str:
    if a.step in ("ridge", "lp"):
        return f"{a.step}_{a.nr_arm}"
    return a.step


def check_args(a):
    if a.step in ("ridge",) and a.nr_arm not in RIDGE_ARMS:
        fail(f"ridge needs --nr-arm in {RIDGE_ARMS}")
    if a.step in ("lp",) and a.nr_arm not in LP_ARMS:
        fail(f"lp needs --nr-arm in {LP_ARMS}")
    for p in _floats(a.nr_drop_ps):
        if not 0 < p < 1:
            fail(f"--nr-drop-ps {p}: in (0, 1) (p = 0 is the unregularised pick, reported from onpolicy_edit)")
    for t in _floats(a.nr_conf_taus):
        if not 0 <= t < 1:
            fail(f"--nr-conf-taus {t}")
    for r in _floats(a.nr_robust_rs):
        if not r > 0:
            fail(f"--nr-robust-rs {r}: > 0 (r = 0 is E1's lp_barry itself)")
    if (a.nr_smoke_items or a.ridge_screen_only) and os.path.normpath(a.nr_out_root) == os.path.normpath(DEFAULT_OUT):
        fail("--nr-smoke-items / --ridge-screen-only need their own --nr-out-root (the smoke never writes into the "
             "main out-root)")
    if a.nr_finalists_per_level < 1:
        fail("--nr-finalists-per-level >= 1")


# --------------------------------------------------------------------------------------------- read-only inputs
def op_dir(a, src) -> str:
    return OE.odir(a, src)


def op_r0(a, src) -> dict:
    p = os.path.join(op_dir(a, src), "data_base_r0.json")
    if not os.path.exists(p) or not json.load(open(p)).get("complete"):
        fail(f"onpolicy_edit round-0 data missing or incomplete: {p}")
    return json.load(open(p))


def op_r0_split(a, src, split: str) -> OE.OPSplit:
    sp = op_r0(a, src)["splits"].get(split) or {}
    if not sp.get("keep_dir"):
        fail(f"onpolicy_edit round-0 {split} has no kept data")
    return OE.OPSplit(sp["keep_dir"])


def fit_allow(a, ids: Sequence[str]) -> Optional[set]:
    """Smoke: the first --nr-smoke-items fit ids (splits order); None = all."""
    return set(list(ids)[:a.nr_smoke_items]) if a.nr_smoke_items else None


def te_allow_mask(a, src, S) -> Optional[np.ndarray]:
    al = fit_allow(a, src.splits["fit"])
    if al is None:
        return None
    ok = np.array([S.items[int(q)]["id"] in al for q in S.sel["item"]], bool)
    if not ok.any():
        fail("smoke: no think_edit fit positions in the first --nr-smoke-items questions")
    return ok


def cache_sha(cctx) -> str:
    return K.cfg_hash(json.load(open(cctx.p("cache.json"))))


def jhash(p):
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    return [j.get("settings_hash"), j.get("input_hash")]


# ---------------------------------------------------------------------------------------------- A: dropout ridge
def last_rows_nr(a, b, dst, led, fit, levels: Sequence[Tuple[str, float]], prefix: str, arm: str,
                 lams: Optional[str] = None, kinds: Optional[List[str]] = None, name_level: bool = True
                 ) -> Tuple[List[dict], dict]:
    """onpolicy_edit.last_rows (ridge_b's solve on fork / change positions, leave-alone protected, margin target,
    lambda x rank x strength) with the dropout penalty rho of every (level, rho) in `levels` (targets and key moments
    computed once). rho = 0 gives onpolicy_edit.last_rows' fits bit for bit (same cache key, same arithmetic)."""
    nl = b.num_layers
    L = nl - 1
    dsel = np.asarray(fit.sel["div"], bool)
    ic, ia = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    if not len(ic):
        fail(f"{prefix}: no fork / change positions in the fit data")
    Hc, R, tinfo = OE.margin_targets(a, b, led, fit, L, ic)
    hn = float(np.mean(np.linalg.norm(Hc[:4096], axis=1)))
    base_key = dict(v=OE.OP_VERSION, arm="last", layer=L, sel=RE.sel_sha(fit), b=RG.arr_sha(fit.sel["top1"]),
                    R=RG.arr_sha(R.astype(np.float32)), mu=a.ridge_mu)
    rows, fits = [], []
    for kind in (kinds or RE.keys_of(a)):
        X = RE.key_rows(fit, L, kind)
        xsha = RG.arr_sha(np.asarray(X))
        with led.stage(f"ridge.moments.{kind}", "cpu"):
            Cc, Ca = RG.second_moment(X, ic), RG.second_moment(X, ia)
            B = RG.cross_moment(R, X, ic)
        Xc, Xa = X[ic[:2048]], X[ia[:2048]]
        for level, rho in levels:
            for lam in _floats(lams or a.ridge_lams):
                key = dict(base_key, kind=kind, x=xsha, lam=lam, solver="ridge")
                if rho:
                    key.update(drop_rho=float(rho), nrv=NR.NR_VERSION)

                def fn(lam=lam, rho=rho):
                    dW, info = NR.ridge_solve_dropout(Cc, Ca, B, lam, a.ridge_mu, rho)
                    U, ev = RG.rank_basis(dW, B)
                    info.update(RG.fit_stats(dW, Xc, Xa, R[:2048], hn),
                                energy_top=[float(ev[:k].sum() / ev.sum()) for k in (1, 8, 64)])
                    return dW, U, info
                kh = RG.cfg_hash(key)
                with led.stage(f"ridge.solve.{kind}.lam{lam:g}.rho{rho:g}", "cpu"):
                    dW, U, info, hit = RE.basis_cached(dst.p("ridge", "fits", f"{kh}.npz"), fn)
                fits.append(dict(info, kind=kind, lam=lam, rho=rho, level=level, cached=hit, key_hash=kh))
                print(f"NR_RIDGE_FIT {arm} {level} {kind} lam={lam:g} rho={rho:g} "
                      f"{json.dumps(info, default=K._np_default)}", flush=True)
                pre = f"{prefix}_{level}" if name_level else prefix
                for k in OE._ks(a.op_last_ks):
                    e = RG.truncate(dW, U, k)
                    for s in _floats(a.op_last_strengths):
                        rows.append(dict(name=f"{pre}_{kind[0]}_l{lam:g}_k{k}_s{s:g}", arm=arm, key=kind,
                                         target="margin", variant="nr_ridge", round=0, lam=lam, k=k, strength=s,
                                         layers=[L], edits={L: e}, nr_level=level, drop_rho=float(rho)))
        del Cc, Ca, B
    return rows, dict(targets=tinfo, fits=fits, n_fit_positions=int(len(dsel)), n_fit_forks=int(len(ic)))


def ref_pick(a, src, arm: str) -> Optional[dict]:
    """The unregularised reference pick row (read only): op_ridge_last (select_last.json) for drop_op, tf_ridge_last
    (tf_ridge_last.json) for drop_tf, E1 lp_barry (e1.json) for the LP arms. None (logged) if it picked no edit."""
    if arm in ("drop_op", "drop_tf"):
        f, k = (("select_last.json", "op_ridge_last") if arm == "drop_op" else ("tf_ridge_last.json", "tf_ridge_last"))
        p = os.path.join(op_dir(a, src), f)
        if not os.path.exists(p):
            fail(f"--nr-ref: reference result {p} missing")
        pk = ((json.load(open(p)).get("arms") or {}).get(k) or {}).get("pick")
    else:
        p = os.path.join(TE.te_dir(a, src), "e1.json")
        if not os.path.exists(p):
            fail(f"--nr-ref: reference result {p} missing")
        pk = (json.load(open(p)).get("picks") or {}).get("lp_barry")
    if not pk:
        print(f"NR_REF {arm}: the reference picked no edit; no reference row", flush=True)
    return pk


def ridge_levels(a, arm: str) -> List[Tuple[str, float]]:          # same p grid for both dropout arms
    return [(f"p{p:g}", NR.dropout_rho(p)) for p in _floats(a.nr_drop_ps)]


def load_step_json(dst, name: str) -> dict:
    p = dst.p(f"{name}.json")
    if not os.path.exists(p) or not json.load(open(p)).get("complete"):
        fail(f"needs {os.path.basename(p)} (complete)")
    return json.load(open(p))


def gen_flags(a) -> dict:
    """The generation config of this process (length batching and batches are runtime flags, not in the settings
    hash): recorded per arm so a memory-abort retry's different config is visible (audit S5)."""
    return {k: getattr(a, k) for k in sorted(vars(a)) if k.startswith("length_") or k in
            ("off_completion_batch_size", "completion_batch_size", "prefill_batch_size")}


def drop_edits_except(rows: List[dict], keep: List[dict]) -> None:
    ids = {id(r) for r in keep}
    for r in rows:
        if id(r) not in ids:
            r.pop("edits", None)
            r.pop("v", None)
    import gc
    gc.collect()


def step_ridge(a, src, cctx, dst, b, led) -> dict:
    arm = a.nr_arm
    nl = b.num_layers
    if arm == "drop_tf":
        RE.check_cache(a, src, cctx, [nl - 1])
        val, test = TE.Split(cctx, "val"), TE.Split(cctx, "test")
    else:
        val, test = op_r0_split(a, src, "val"), op_r0_split(a, src, "test")
    fit = TE.Split(cctx, "fit") if arm == "drop_tf" else op_r0_split(a, src, "fit")
    ref = ref_pick(a, src, arm) if a.nr_ref else None
    lv_all = ridge_levels(a, arm) + ([("ref", 0.0)] if ref else [])
    rows, info = last_rows_nr(a, b, dst, led, fit, lv_all, ARM_PREFIX[arm], ARM_NAME[arm])
    fits = [dict(level="all", **info)]
    del fit
    if ref:                                   # keep only the reference pick's exact config at p = 0
        keep = [r for r in rows if r["nr_level"] == "ref" and r["key"] == ref["key"] and r["lam"] == ref["lam"]
                and str(r["k"]) == str(ref["k"]) and r["strength"] == float(ref["strength"])]
        if len(keep) != 1:
            fail(f"--nr-ref: the reference {ref['name']} (lam {ref['lam']}, k {ref['k']}, s {ref['strength']}) is not "
                 "in this stage's grid")
        rows = [r for r in rows if r["nr_level"] != "ref"] + keep
        keep[0]["ref_of"] = ref["name"]
    with led.stage(f"ridge.screen.{arm}", "gpu", n_configs=len(rows)):
        sinfo = OE.screen_rows(a, b, dst, led, rows, val, f"ridge_{arm}", True, 0)
    fin = NR.finalists_per_level([r for r in rows if r["nr_level"] != "ref"], a.nr_finalists_per_level) + \
        [r for r in rows if r["nr_level"] == "ref"]
    screen = [RE.row_public(x) for x in rows]
    out = dict(arm=ARM_NAME[arm], levels=[dict(level=lv, rho=r) for lv, r in ridge_levels(a, arm)], fits=fits,
               screen_info=sinfo, screen=screen, finalists=[r["name"] for r in fin],
               reference=dict(of=ref["name"], row=next(r["name"] for r in rows if r["nr_level"] == "ref")) if ref
               else None, settings_match=OE.ridge_settings(a), gen_flags=gen_flags(a))
    for lv in [x["level"] for x in out["levels"]]:
        best = K.screen_order([r for r in rows if r["nr_level"] == lv])[0]
        print(f"NR_SCREEN {arm} {lv} best={best['name']} tf={json.dumps(best['tf'])}", flush=True)
    if a.ridge_screen_only:
        out.update(selection=dict(reason="--ridge-screen-only (smoke)"), val=[], pick=None, test=None)
        return out
    drop_edits_except(rows, fin)
    pick, sel, vrows = RE.val_select(dst, src, b, led, fin)
    tf_fn = OE.make_tf_fn(a, b, test, True)
    tres = RE.test_block(dst, src, b, led, pick, dst.cfg["random_seed"] + 9000 + 50 * ARM_SEED[arm], tf_fn)
    out.update(selection=sel, val=vrows, pick=RE.row_public(pick) if pick else None, test=tres)
    print(f"NR_PICK {arm} {pick['name'] if pick else 'none (thinking-off)'} "
          f"val={sel.get('best_acc')} off={sel.get('off_acc')}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ on_conf (B)
def conf_path(dst, key: str) -> str:
    return dst.p("on_conf", f"{key}.npz")


def conf_key(a, src, cctx) -> str:
    return NR.cfg_hash(dict(v=NR_STAGE_VERSION, cache=cache_sha(cctx), max_answer=a.max_answer,
                            allow=sorted(fit_allow(a, src.splits["fit"]) or [])))


def step_on_conf(a, src, cctx, dst, b, led) -> dict:
    """thinking-ON, teacher-forced on think_edit's own ON rows (on prompt + trace + </think> + its answer), head only:
    p_on(target) (target = the forced token = ON's own answer token = the cache's change target) and ON's top-1 at
    every fit sel position of the allowed items."""
    L = b.num_layers - 1
    RE.check_cache(a, src, cctx, [L])
    fit = TE.Split(cctx, "fit")
    key = conf_key(a, src, cctx)
    path = conf_path(dst, key)
    allow = fit_allow(a, src.splits["fit"])
    if not os.path.exists(path):
        with led.stage("on_conf.rows", "cpu"):
            items, on_seqs, _ = TE.build_items(dst, src, b, "fit", a.max_answer)
        if [it["id"] for it in items] != [it["id"] for it in fit.items]:
            fail("on_conf: build_items does not reproduce think_edit's fit items")
        for it, ci in zip(items, fit.items):
            if it["off_seq"] != ci["off_seq"] or it["on_start"] != ci["on_start"] or it["n"] != ci["n"]:
                fail(f"on_conf: item {it['id']} differs from think_edit's cache (rows changed)")
        qs = [q for q in range(len(items)) if (allow is None or items[q]["id"] in allow)
              and np.any(fit.sel["item"] == q)]
        rows = [M.TFRow(on_seqs[items[q]["id"]], items[q]["on_start"], items[q]["n"]) for q in qs]
        with led.stage("on_conf.on_pass", "gpu", n_items=len(rows)):
            ln = OE.label_pass(b, rows, 2, RE.fw_of(a, b))
        offs = np.concatenate([[0], np.cumsum([r.n for r in rows])]).astype(np.int64)
        loc = {q: i for i, q in enumerate(qs)}
        P = len(fit.sel["item"])
        p_t = np.full(P, np.nan, np.float32)
        p1 = np.full(P, np.nan, np.float32)
        t1 = np.full(P, -1, np.int64)
        for p_ in range(P):
            q, j = int(fit.sel["item"][p_]), int(fit.sel["j"][p_])
            if q not in loc:
                continue
            r_ = rows[loc[q]]
            if int(r_.seq[r_.start + 1 + j]) != int(fit.sel["target"][p_]):
                fail(f"on_conf: ON row token != cache target at item {items[q]['id']} j={j} (alignment broken)")
            o = int(offs[loc[q]]) + j
            p_t[p_] = float(np.exp(ln["lp_chosen"][o]))
            p1[p_] = float(np.exp(ln["lp1"][o]))
            t1[p_] = int(ln["top1"][o])
        RG.save_npz_atomic(path, p_target=p_t, p_top1=p1, top1=t1, sel=np.array(RE.sel_sha(fit)))
    z = np.load(path)
    if str(z["sel"]) != RE.sel_sha(fit):
        fail("on_conf cache was built on other fit positions")
    p_t, t1 = z["p_target"], z["top1"]
    dv = np.asarray(fit.sel["div"], bool)
    have = np.isfinite(p_t)
    stats = {}
    for nm, m in (("change", dv & have), ("leave_alone", ~dv & have)):
        stats[nm] = dict(n=int(m.sum()), p_target_mean=float(np.mean(p_t[m])) if m.any() else None,
                         p_target_q=[float(np.quantile(p_t[m], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if m.any()
                         else None,
                         target_is_on_top1=float(np.mean(t1[m] == fit.sel["target"][m])) if m.any() else None)
    print(f"NR_ON_CONF {json.dumps(stats)}", flush=True)
    return dict(key=key, path=path, n_positions=int(have.sum()), stats=stats)


def load_conf(a, src, cctx, dst) -> np.ndarray:
    j = load_step_json(dst, "on_conf")
    if j.get("key") != conf_key(a, src, cctx):
        fail("on_conf.json was built for another cache / smoke subset")
    return np.load(j["path"])["p_target"]


# ----------------------------------------------------------------------------------------------- LP arms (B, C)
def lp_base(a, src, cctx) -> dict:
    """E1 lp_barry's LP at the last layer, rebuilt exactly as think_edit.step_e1 / lp_spec does (u = unit DIM at
    change positions, delta = --lp-delta-frac x mean ||h||, rows = lp_data's subsample, scale = col_std over the
    labelled fit rows); `key(ef)` = E1's cache key of the barry variant (GPU check c2 locates E1's solution by it)."""
    fit = TE.Split(cctx, "fit")
    m = json.load(open(cctx.p("cache", "fit", "meta.json")))
    L = max(m["layers_lp"])
    sums = TE.load_sums(cctx)
    mu, _ = TE.dim_vec(sums, L, "div")
    hn = TE.h_norm(sums, L, "all")
    u = TE.unit(mu)
    delta = a.lp_delta_frac * hn
    allow = te_allow_mask(a, src, fit)
    d_idx, g_idx = NR.lp_index(fit.sel["div"], allow, a.lp_max_div, a.lp_max_agree, a.pos_seed + L)
    Aall = fit.A(L)
    Ad, Ag = TE.bits_f32(Aall[d_idx]), TE.bits_f32(Aall[g_idx])
    lab = TE.labelled_rows(fit)
    if allow is not None:
        lab = lab[allow[lab]]
    scale = TE.col_std(Aall[lab])
    return dict(fit=fit, L=L, u=u, hn=hn, delta=delta, d_idx=d_idx, g_idx=g_idx, Ad=Ad, Ag=Ag, scale=scale, lab=lab,
                allow=allow)


def e1_key(a, B: dict, ef: float) -> dict:
    key = dict(layer=B["L"], u=TE.vsha(B["u"]), delta=B["delta"], eps_frac=ef, C=a.lp_C, prefilter=a.lp_prefilter,
               k=a.barry_k, n_div=len(B["Ad"]), n_agree=len(B["Ag"]), data=TE.vsha(B["Ad"], B["Ag"]))
    key.update(TE.barry_key(a), prefilter=None, scale=TE.vsha(B["scale"]))
    return key


def lp_cached_nr(dst, key: dict, fn):
    path = dst.p("lp", f"{K.cfg_hash(key)}.npz")
    if os.path.exists(path):
        v, info = TE.LPP.load_npz(path)
        return v, info, True
    v, info = fn()
    TE.LPP.save_npz(path, v, info)
    return v, info, False


def conf_solve(a, B: dict, dl, ef: float, backend: Optional[str] = None):
    """Arm B's LP solve (THE function lp_prepare runs and GPU check c2 re-solves): E1's lp_barry with per-row margins
    dl (= delta * w) and v_max = 10 x the BASE delta. backend: --lp-backend unless overridden (gpu_check c2)."""
    return K.lp_fit_barry(B["Ad"], B["Ag"], dl, ef * B["delta"], a.lp_C, k=a.barry_k, scale=B["scale"],
                          v_max=TE.BARRY_VMAX_X_DELTA * float(B["delta"]), iters=a.pdhg_iters, omega=a.pdhg_omega,
                          tol=a.pdhg_tol, backend=backend or LM.backend_of(a))


def lp_prepare(a, src, cctx, dst, led) -> dict:
    """Every LP solve of one arm, run BEFORE the model loads (CPU, content-cached)."""
    arm = a.nr_arm
    B = lp_base(a, src, cctx)
    delta = B["delta"]
    vmax = TE.BARRY_VMAX_X_DELTA * float(delta)
    pdhg = dict(iters=a.pdhg_iters, omega=a.pdhg_omega, tol=a.pdhg_tol)
    lp_dev = "gpu" if LM.backend_of(a) == "mlx" else "cpu_nomodel"    # mlx_lp: GPU time (no model loaded yet)
    solves = []
    if arm == "conf":
        p_all = load_conf(a, src, cctx, dst)
        p = p_all[B["d_idx"]]
        if not np.all(np.isfinite(p)):
            fail(f"on_conf lacks {int((~np.isfinite(p)).sum())} LP change rows")
        levels = [(f"t{t:g}", t) for t in _floats(a.nr_conf_taus)]
    else:
        levels = [(f"r{r:g}", r) for r in _floats(a.nr_robust_rs)]
    for lv, par in levels:
        Ad, Ag, scale = B["Ad"], B["Ag"], B["scale"]
        extra = {}
        if arm == "conf":
            if not np.any(p > par):          # no change row above tau: this level has no edit (loud, recorded)
                print(f"NR_LP_LEVEL_SKIP conf {lv}: every LP change row has p_on <= tau (max {float(p.max()):.4f})",
                      flush=True)
                for ef in _floats(a.lp_eps_fracs):
                    solves.append(dict(level=lv, eps_frac=ef, key=None, v=None, info=dict(skipped="all p_on <= tau"),
                                       n_div=int(len(Ad)), n_agree=int(len(Ag))))
                continue
            w, winfo = NR.conf_weights(p, par, renorm=bool(a.nr_conf_renorm))
            dl = delta * w
            extra = dict(conf=winfo)
        else:
            dl = delta
        for ef in _floats(a.lp_eps_fracs):
            key = e1_key(a, dict(B, Ad=Ad, Ag=Ag, scale=scale), ef)
            key.update(nr_arm=arm, nr_level=lv, nrv=NR.NR_VERSION)
            if arm == "conf":
                key.update(tau=float(par), w=NR.vsha(w), renorm=int(a.nr_conf_renorm))
            if arm == "robust":
                key.update(rho_rel=float(par))
            if arm == "conf":
                fn = (lambda dl=dl, ef=ef: conf_solve(a, B, dl, ef))
            else:
                s1 = dst.p("lp", "stage1", f"{K.cfg_hash(dict(e1_key(a, B, ef), stage=1))}.npz")
                fn = (lambda ef=ef, par=par, s1=s1:
                      NR.lp_fit_barry_robust(B["Ad"], B["Ag"], delta, ef * delta, a.lp_C, a.barry_k, B["scale"],
                                             pdhg["iters"], pdhg["omega"], pdhg["tol"], vmax, par, s1,
                                             backend=LM.backend_of(a)))
            with led.stage(f"lp.solve.{arm}.{lv}.e{ef:g}", lp_dev):
                v, info, hit = lp_cached_nr(dst, key, fn)
            st2 = info.get("stage2") or {}
            print(f"NR_LP {arm} {lv} e{ef:g} ok={v is not None} cached={hit} nnz={st2.get('nnz_v')} "
                  f"div_sat={st2.get('div_satisfied')} agree_in={st2.get('agree_within')} "
                  f"robust={st2.get('div_satisfied_robust')}/{st2.get('agree_within_robust')} "
                  f"iters={(info.get('stage1') or {}).get('iters')}/{st2.get('iters')}", flush=True)
            solves.append(dict(level=lv, eps_frac=ef, key=key, v=v, info=info, n_div=int(len(Ad)),
                               n_agree=int(len(Ag)), **extra))
    ref = ref_pick(a, src, arm) if a.nr_ref else None
    if ref:                               # E1's own solution (its cache file), else re-solved exactly as E1 (cached)
        ef = float(ref["eps_frac"])
        pe = TE.lp_path(cctx, "e1", B["L"], e1_key(a, B, ef))
        if os.path.exists(pe):
            v, info = TE.LPP.load_npz(pe)
            hit = "e1"
        else:
            with led.stage(f"lp.solve.{arm}.ref", lp_dev):
                v, info, hit = lp_cached_nr(dst, dict(e1_key(a, B, ef), nr_level="ref"),
                                            lambda: conf_solve(a, B, delta, ef))
        print(f"NR_REF {arm} {ref['name']} eps {ef:g} s {ref['strength']} source={hit}", flush=True)
        solves.append(dict(level="ref", eps_frac=ef, key=e1_key(a, B, ef), v=v, info=info, n_div=int(len(B["Ad"])),
                           n_agree=int(len(B["Ag"])), ref_of=ref["name"], ref_strength=float(ref["strength"])))
    return dict(base=B, solves=solves)


def step_lp(a, src, cctx, dst, b, led, prep: dict) -> dict:
    import mlx.core as mx
    arm = a.nr_arm
    B = prep["base"]
    L = B["L"]
    if L != b.num_layers - 1:
        fail(f"think_edit's last LP layer {L} is not the model's last layer {b.num_layers - 1}")
    val, test = TE.Split(cctx, "val"), TE.Split(cctx, "test")
    rows, infos = [], []
    for s_ in prep["solves"]:
        pub = {k: v for k, v in s_.items() if k != "v"}
        infos.append(pub)
        if s_["v"] is None:
            print(f"NR_LP_FAILED {arm} {s_['level']} e{s_['eps_frac']:g}", flush=True)
            continue
        v = s_["v"]
        h = TE.vsha(B["u"], v)[:8]
        for s in ([s_["ref_strength"]] if s_["level"] == "ref" else _floats(a.lp_strengths)):
            rows.append(dict(name=f"{ARM_PREFIX[arm]}_{s_['level']}_L{L}_e{s_['eps_frac']:g}_k{a.barry_k}_s{s:g}_{h}",
                             arm=ARM_NAME[arm], variant="barry", kind="lp", layer=L, u=B["u"], v=v,
                             scale=float(s) / a.lp_delta_frac, strength=float(s), eps_frac=s_["eps_frac"],
                             k=a.barry_k, lp_nnz=int((np.abs(v) > 0).sum()), nr_level=s_["level"]))
    if not rows:
        fail(f"lp {arm}: every LP solve failed")
    pv = np.arange(len(val.sel["item"]))
    Hv, Av = TE.bits_mx(val.H(L)[pv]), val.A(L)
    sub = Av[np.sort(np.random.default_rng(0).choice(len(Av), min(256, len(Av)), replace=False))]
    with led.stage(f"lp.screen.{arm}", "gpu", n_configs=len(rows)):
        for r in rows:
            r["tf"] = TE.eval_cached(b, Hv, Av, val.sel, pv, r)
            r["displacement"] = TE.displacement(r, sub)
    mx.clear_cache()
    fin = NR.finalists_per_level([r for r in rows if r["nr_level"] != "ref"], a.nr_finalists_per_level) + \
        [r for r in rows if r["nr_level"] == "ref"]
    for lv in dict.fromkeys(r["nr_level"] for r in rows):
        best = K.screen_order([r for r in rows if r["nr_level"] == lv])[0]
        print(f"NR_SCREEN {arm} {lv} best={best['name']} tf={json.dumps(best['tf'])}", flush=True)
    out = dict(arm=ARM_NAME[arm], layer=L, delta=B["delta"], mean_h_norm=B["hn"], solves=infos,
               e1_key_e0_1=e1_key(a, B, 0.1), screen=[TE.row_public(r) for r in rows],
               finalists=[r["name"] for r in fin], gen_flags=gen_flags(a),
               reference=next((dict(of=s_["ref_of"], row=r["name"]) for s_ in prep["solves"] if s_["level"] == "ref"
                               for r in rows if r["nr_level"] == "ref"), None))
    if a.ridge_screen_only:
        out.update(selection=dict(reason="--ridge-screen-only (smoke)"), val=[], pick=None, test=None)
        return out
    drop_edits_except(rows, fin)
    exp = f"nr_{arm}"
    pick, sel, vrows = TE.val_select(dst, src, b, led, exp, fin)
    pt = np.arange(len(test.sel["item"]))
    Ht, At = TE.bits_mx(test.H(L)[pt]), test.A(L)
    tf_test = lambda r: TE.eval_cached(b, Ht, At, test.sel, pt, r)              # noqa: E731
    tres = TE.test_block(dst, src, b, led, exp, pick, dst.cfg["random_seed"] + 9000 + 50 * ARM_SEED[arm], tf_test)
    out.update(selection=sel, val=vrows, pick=TE.row_public(pick) if pick else None, test=tres)
    print(f"NR_PICK {arm} {pick['name'] if pick else 'none (thinking-off)'} "
          f"val={sel.get('best_acc')} off={sel.get('off_acc')}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------ gpu_check
def proc_peak_gb(b) -> Tuple[float, Optional[float]]:
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    mp = (b.peak_memory_mb() / 1024.0) if hasattr(b, "peak_memory_mb") and b.peak_memory_mb() else None
    return float(rss), mp


def step_gpu_check(a, src, cctx, dst, b, led) -> dict:
    """Numbers only (no prompt / answer text). Required: c1 ridge parity, c2 LP parity, c6 memory.
    Reported: c5 timing of the ON confidence pass (rescales the GPU-h table)."""
    import mlx.core as mx
    nl = b.num_layers
    L = nl - 1
    fw = RE.fw_of(a, b)
    res, ok = {}, True
    # ---- c1: dropout ridge p = 0 == onpolicy_edit.last_rows (in process, bit for bit) and == onpolicy_edit's STORED
    # fits (its basis cache, same content key) of the two reference picks (bit-exact, else max fp32 ulp reported)
    c1 = {}
    gdir = os.path.join(op_dir(a, src), "gens")
    fdir = os.path.join(op_dir(a, src), "ridge", "last", "fits")
    pk = {"op": "last_r0_d_l0.2_k64_s4", "tf": "tfridge_r0_d_l0.2_kfull_s4"}
    for tag, fit, prefix, oarm in (("op", op_r0_split(a, src, "fit"), "last_r0", "op_ridge_last"),
                                   ("tf", TE.Split(cctx, "fit"), "tfridge_r0", "tf_ridge_last")):
        a2 = argparse_copy(a, ridge_lams="0.2", ridge_keys="down")
        mine, mi = last_rows_nr(a2, b, dst, led, fit, [("p0", 0.0), ("p0.3", NR.dropout_rho(0.3))], prefix, oarm,
                                name_level=False)
        m0 = [r for r in mine if r["nr_level"] == "p0"]
        ref, _ = OE.last_rows(a2, b, dst, led, fit, 0, prefix=prefix.split("_r0")[0], arm=oarm)
        same = len(m0) == len(ref) and all(RE.edits_sha(x["edits"]) == RE.edits_sha(y["edits"]) and
                                           x["name"] == y["name"] for x, y in zip(m0, ref))
        f0 = next(x for x in mi["fits"] if x["level"] == "p0")
        stored_p = os.path.join(fdir, f"{f0['key_hash']}.npz")
        ulp = None
        if os.path.exists(stored_p):
            W_ref = np.load(stored_p)["dW"]
            W_me = np.load(dst.p("ridge", "fits", f"{f0['key_hash']}.npz"))["dW"]
            ulp = float(np.max(np.abs(W_me.astype(np.float64) - W_ref.astype(np.float64)) /
                               np.spacing(np.maximum(np.abs(W_ref), np.abs(W_me)).astype(np.float32)).astype(np.float64)))
        pick = next((r for r in m0 if r["name"] == pk[tag]), None)
        store_hit = bool(pick is not None and os.path.exists(os.path.join(gdir, f"test_{RE.gen_name(pick)}.jsonl")))
        full1 = [x for x in mine if x["k"] == "full" and x["strength"] == 1.0]
        if len(full1) != 2:
            fail("gpu_check c1 needs k 'full' and strength 1 in --op-last-ks / --op-last-strengths")
        d0, d3 = (RG.dense_of(next(x for x in full1 if x["nr_level"] == lv)["edits"][L]) for lv in ("p0", "p0.3"))
        c1[tag] = dict(rho0_equals_onpolicy_edit=bool(same), stored_fit_found=os.path.exists(stored_p),
                       stored_fit_max_ulp=ulp, reference_pick=pk[tag], reference_pick_store_hash_matched=store_hit,
                       p03_rel_change_fro=float(np.linalg.norm(d3 - d0) / max(np.linalg.norm(d0), 1e-30)))
        # required: in-process parity, and the stored fit reproduced to <= --gc-max-ulp fp32 ulp (0 = bit-exact)
        ok &= bool(same) and ulp is not None and ulp <= a.gc_max_ulp
        del fit, mine, ref, m0
    res["c1"] = c1
    print(f"NR_GPU c1 {json.dumps(c1)}", flush=True)
    # ---- c2: E1 lp_barry inputs rebuilt == E1's key; the conf path with w = 1 reproduces E1's stored v bit for bit
    B = lp_base(a, src, cctx)
    key = {k_: v_ for k_, v_ in e1_key(a, B, 0.1).items() if k_ != "lp_backend"}   # mlx_lp: E1's numpy key
    p_e1 = TE.lp_path(cctx, "e1", B["L"], key)
    c2 = dict(e1_key_found=os.path.exists(p_e1), e1_path=os.path.basename(p_e1))
    if c2["e1_key_found"] and a.gc_lp_solve:
        v_ref, _ = TE.LPP.load_npz(p_e1)
        t0 = time.time()
        w, _ = NR.conf_weights(np.ones(len(B["Ad"])), 0.0)            # p = 1 -> raw w == 1 exactly (audit S4)
        with led.stage("gpu_check.c2_lp_resolve", "cpu"):
            v1, _ = conf_solve(a, B, B["delta"] * w, 0.1, backend="numpy")   # the arm's own solve function (numpy)
        c2.update(w_all_one=bool(np.all(w == 1.0)), conf_w1_bit_exact=bool(v_ref is not None and v1 is not None and
                                                                          np.array_equal(v1, v_ref)),
                  solve_s=round(time.time() - t0, 1))
        ok &= c2["conf_w1_bit_exact"]
        if LM.backend_of(a) != "numpy" and v_ref is not None:
            # mlx_lp: the arm's backend on E1's own LP within the mlx_lp tolerances (README): identical support and
            # nonzero pattern, ||dv|| / ||v|| <= LM.V_REL_TOL
            t1 = time.time()
            with led.stage("gpu_check.c2_lp_resolve_mlx", "gpu"):
                vm, im = conf_solve(a, B, B["delta"] * w, 0.1)
            par = LM.compare(v_ref, vm) if vm is not None else dict(v_rel_l2=float("inf"), same_pattern=False)
            c2["mlx"] = dict(par, support_cut=im.get("support_cut"), stage1_iters=(im.get("stage1") or {}).get("iters"),
                             stage2_iters=(im.get("stage2") or {}).get("iters"), solve_s=round(time.time() - t1, 1),
                             ok=bool(vm is not None and par["same_pattern"] and par["v_rel_l2"] <= LM.V_REL_TOL))
            ok &= c2["mlx"]["ok"]
    ok &= c2["e1_key_found"]
    res["c2"] = c2
    print(f"NR_GPU c2 {json.dumps(c2)}", flush=True)
    # ---- c5: timing (reported): the ON confidence pass on --gc-items fit rows
    items, on_seqs, _ = TE.build_items(dst, src, b, "fit", a.max_answer)
    qs = list(range(min(a.gc_items, len(items))))
    t0 = time.time()
    OE.label_pass(b, [M.TFRow(on_seqs[items[q]["id"]], items[q]["on_start"], items[q]["n"]) for q in qs], 2, fw)
    dt_on = time.time() - t0
    res["c5"] = dict(items=len(qs), on_pass_s=round(dt_on, 1),
                     est_on_conf_s=round(dt_on * len(items) / max(1, len(qs)), 1))
    print(f"NR_GPU c5 {json.dumps(res['c5'])}", flush=True)
    # ---- c6: memory with the model loaded and E1's LP allocation (PDHG's stacked matrix, split robust operator) held
    F = B["Ad"].shape[1]
    t0 = time.time()
    K.pdhg(B["Ad"], B["Ag"], B["delta"], 0.1 * B["delta"], a.lp_C, iters=51, tol=0.0, backend=LM.backend_of(a))
    dt = time.time() - t0
    NR.pdhg_robust(B["Ad"][:, :2 * a.barry_k], B["Ag"][:, :2 * a.barry_k], B["delta"], 0.1 * B["delta"], a.lp_C,
                   0.1, cost=1e-3, iters=51, tol=0.0, backend=LM.backend_of(a))
    rss, mp = proc_peak_gb(b)
    peak = max(rss, mp or 0.0)
    res["c6"] = dict(lp_rows=int(len(B["Ad"]) + len(B["Ag"])), cols=int(F), pdhg_51_s=round(dt, 2),
                     est_full_stage1_s=round(dt / 51 * a.pdhg_iters, 1), rss_peak_gb=round(rss, 2),
                     mlx_peak_gb=None if mp is None else round(mp, 2), mem_ok=bool(peak <= a.gc_max_gb))
    ok &= res["c6"]["mem_ok"]
    print(f"NR_GPU c6 {json.dumps(res['c6'])}", flush=True)
    mx.clear_cache()
    res["ok"] = bool(ok)
    print(f"NR_GPU_DONE ok={ok}", flush=True)
    return res


def argparse_copy(a, **kw):
    import argparse
    d = dict(vars(a))
    d.update(kw)
    return argparse.Namespace(**d)


# ------------------------------------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _ref_picks(a, src) -> Dict[str, dict]:
    """The unregularised counterparts (read only): op_ridge_last / tf_ridge_last (onpolicy_edit), E1 lp_barry."""
    out = {}
    od = op_dir(a, src)
    for nm, f, armk in (("op_ridge_last", "select_last.json", "op_ridge_last"),
                        ("tf_ridge_last", "tf_ridge_last.json", "tf_ridge_last")):
        p = os.path.join(od, f)
        if os.path.exists(p):
            j = json.load(open(p))
            ar = (j.get("arms") or {}).get(armk) or {}
            out[nm] = dict(pick=(ar.get("pick") or {}).get("name"), val=(ar.get("selection") or {}).get("best_acc"),
                           test=(((ar.get("test") or {}).get("summary")) or {}).get("acc"))
    p = os.path.join(TE.te_dir(a, src), "e1.json")
    if os.path.exists(p):
        j = json.load(open(p))
        out["lp_barry"] = dict(pick=((j.get("picks") or {}).get("lp_barry") or {}).get("name"),
                               val=(((j.get("selection") or {}).get("lp_barry")) or {}).get("best_acc"),
                               test=((((j.get("test") or {}).get("lp_barry") or {}).get("summary")) or {}).get("acc"))
    return out


REF_OF = dict(drop_op="op_ridge_last", drop_tf="tf_ridge_last", conf="lp_barry", robust="lp_barry")


def step_report(a, src, cctx, dst) -> dict:
    rcb_p = os.path.join(a.nr_rcb_root, a.model, os.path.basename(src.out), "random_config_baseline.json")
    rcb = NR.rcb_summary(json.load(open(rcb_p))) if os.path.exists(rcb_p) else None
    refs = _ref_picks(a, src)
    arms = {}
    for st, lst in (("ridge", RIDGE_ARMS), ("lp", LP_ARMS)):
        for arm in lst:
            p = dst.p(f"{st}_{arm}.json")
            if os.path.exists(p):
                arms[arm] = json.load(open(p))
    L = ["# noise_reg qwen3-1.7b gsm8k", "",
         "Every arm ran test ONCE for its own val pick (rows = [base] + finalists, finalists = the top screened row of "
         "EVERY regularisation level; base unless a finalist strictly beats it on val). Pick the best arm on VAL; "
         "test is never used to choose.", "",
         "| arm | regulariser | levels | pick (level) | val acc (off) | val loop / cap / tok | test acc (off) | "
         "test loop / cap / tok | unregularised ref, THIS stage's batching: val | unregularised pick as published: "
         "val / test | beats random | random acc |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    reg = dict(drop_op="input dropout p (ridge + rho diag)", drop_tf="input dropout p (ridge + rho diag)",
               conf="ON-confidence margins (tau)", robust="robust LP (l_inf radius r x std)")
    summ = {}
    for arm, j in arms.items():
        t = j.get("test") or {}
        sel = j.get("selection") or {}
        pk = j.get("pick")
        vs = (t.get("summary") or {})
        vrow = next((x for x in (j.get("val") or []) if pk and x["name"] == pk["name"]), None) or {}
        vv = vrow.get("val") or {}
        ref = refs.get(REF_OF[arm]) or {}
        vr = t.get("vs_random") or {}
        racc = [(x.get("summary") or {}).get("acc") for x in (t.get("random") or [])]
        rf = j.get("reference") or {}
        rv = next((x for x in (j.get("val") or []) if x["name"] == rf.get("row")), None) or {}
        ref_here = (rv.get("val") or {}).get("acc")
        lv = sorted({s.get("level") for s in (j.get("levels") or j.get("solves") or []) if s.get("level")})
        L.append(f"| {j.get('arm')} | {reg[arm]} | {', '.join(lv)} | "
                 f"{(pk['name'] + ' (' + str(pk.get('nr_level')) + ')') if pk else 'no edit'} | "
                 f"{_f(sel.get('best_acc'))} ({_f(sel.get('off_acc'))}) | {_f(vv.get('loop_rate'))} / "
                 f"{_f(vv.get('cap_hit_rate'))} / {_f(vv.get('mean_gen_tokens'), 0)} | {_f(vs.get('acc'))} "
                 f"({_f((t.get('off') or {}).get('acc'))}) | {_f(vs.get('loop_rate'))} / {_f(vs.get('cap_hit_rate'))} / "
                 f"{_f(vs.get('mean_gen_tokens'), 0)} | {_f(ref_here)} | {ref.get('pick')}: {_f(ref.get('val'))} / "
                 f"{_f(ref.get('test'))} | "
                 f"{vr.get('beats') if pk else None} | {', '.join(_f(x) for x in racc) or '-'} |")
        summ[arm] = dict(pick=pk.get("name") if pk else None, level=pk.get("nr_level") if pk else None,
                         val=sel.get("best_acc"), off_val=sel.get("off_acc"), test=vs.get("acc"),
                         beats_random=vr.get("beats") if pk else None, reference=ref, ref_val_this_stage=ref_here,
                         gen_flags=j.get("gen_flags"))
    # highest val accuracy; ties -> the arm listed first in RIDGE_ARMS + LP_ARMS (stated in summary.md)
    order = list(RIDGE_ARMS) + list(LP_ARMS)
    best = sorted([(-v["val"], order.index(k), k) for k, v in summ.items() if v["pick"] and v["val"] is not None])
    best = [(-x[0], x[2]) for x in best]
    L += ["", f"Best arm chosen on VAL (test not consulted): {best[0][1]} ({summ[best[0][1]]['pick']}, val "
              f"{_f(best[0][0])}; ties -> arm order drop_op, drop_tf, conf, robust)" if best else
          "No arm beat thinking-off on val.", ""]
    if rcb:
        L += ["## Fully random baseline (random layer x strength x direction; ALL draws kept, user decision 2026-12-03)",
              "", f"* val: {_f(rcb['val']['mean'])} ± {_f(rcb['val']['sd'])} (mean ± sd, ddof 1, n {rcb['val']['n']}); "
                  f"median {_f(rcb['val']['median'])}",
              f"* test: {_f(rcb['test']['mean'])} ± {_f(rcb['test']['sd'])} (mean ± sd, ddof 1, n {rcb['test']['n']}); "
              f"median {_f(rcb['test']['median'])}", "",
              "| draw | layer | strength | displacement | val acc | test acc | test cap-hit | test loop |",
              "|---|---|---|---|---|---|---|---|"]
        for d in rcb["draws"]:
            L.append(f"| {d['k']} | {d['layer']} | {d['strength']} | {_f(d['displacement'])} | {_f(d['val'])} | "
                     f"{_f(d['test'])} | {_f(d['test_cap_hit'])} | {_f(d['test_loop'])} |")
        L.append("")
    for arm in LP_ARMS:
        if arm in arms:
            L += [f"## {ARM_NAME[arm]} LP solves", "", "| level | eps frac | stage-2 nnz | div sat | agree in | "
                  "robust div / agree | iters s1/s2 | conf share zero / w max |", "|---|---|---|---|---|---|---|---|"]
            for s in arms[arm]["solves"]:
                i2 = (s.get("info") or {}).get("stage2") or {}
                cf = s.get("conf") or {}
                L.append(f"| {s['level']} | {s['eps_frac']:g} | {i2.get('nnz_v')} | {_f(i2.get('div_satisfied'))} | "
                         f"{_f(i2.get('agree_within'))} | {_f(i2.get('div_satisfied_robust'))} / "
                         f"{_f(i2.get('agree_within_robust'))} | {((s.get('info') or {}).get('stage1') or {}).get('iters')}"
                         f"/{i2.get('iters')} | {_f(cf.get('share_zero'))} / {_f(cf.get('w_max'))} |")
            L.append("")
    for arm in RIDGE_ARMS:
        if arm in arms:
            L += [f"## {ARM_NAME[arm]} fits", "", "| level | lam | rho | rel resid | push div / agree (rel) | "
                  "energy top 1/8/64 |", "|---|---|---|---|---|---|"]
            for f in arms[arm]["fits"]:
                for x in f["fits"]:
                    L.append(f"| {x['level']} | {x['lam']:g} | {_f(x.get('rho'))} | {_f(x.get('rel_resid'))} | "
                             f"{_f(x.get('push_div_rel'))} / {_f(x.get('push_agree_rel'))} | "
                             f"{', '.join(_f(e) for e in x.get('energy_top') or [])} |")
            L.append("")
    led_rows = []
    for f in sorted(os.listdir(dst.p())) if os.path.isdir(dst.p()) else []:
        if f.endswith(".json") and f.count(".") == 1 and f not in ("summary.json", "pair_config.json",
                                                                      "stop_tokens.json"):
            j = json.load(open(dst.p(f)))
            t = (j.get("compute") or {}).get("totals")
            if t:
                led_rows.append(f"| {f[:-5]} | {_f(t['gpu_h'])} | {_f(t['held_gpu_h'])} |")
    if led_rows:
        L += ["| result | GPU-h | held GPU-h |", "|---|---|---|"] + led_rows
    out = dict(arms=summ, random_baseline=rcb, references=refs,
               best_on_val=(best[0][1] if best else None))
    K.write_json(dst.p("summary.json"), out)
    with open(dst.p("summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"NR_REPORT {dst.p('summary.md')}", flush=True)
    return out


# --------------------------------------------------------------------------------------------------------- main
STEP_FN = dict(gpu_check=step_gpu_check, on_conf=step_on_conf, ridge=step_ridge)


def input_fingerprint(a, src, cctx, dst) -> dict:
    """What a step reads besides its arguments (content hashes), so a rerun on changed inputs is never 'finished'."""
    od = op_dir(a, src)
    cs = cache_sha(cctx) if os.path.exists(cctx.p("cache.json")) else None
    if a.step == "on_conf":
        return dict(cache=cs)
    if a.step == "ridge":
        if a.nr_arm == "drop_tf":
            return dict(cache=cs)
        return dict(op_r0=jhash(os.path.join(od, "data_base_r0.json")))
    if a.step == "lp":
        out = dict(cache=cs)
        if a.nr_arm == "conf":
            out["on_conf"] = jhash(dst.p("on_conf.json"))
        return out
    return {}


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    check_args(a)
    RE.keys_of(a)
    src = TE.load_src(a)
    samp = TE.check_sampling(a, src)
    TE.loop_gate_cfg(a)
    cctx = TS.Ctx(a, src.cfg, TE.te_dir(a, src), src.items, src.splits)       # think_edit dir: read only
    d = ndir(a, src)
    ro = [cctx.out, RE.rdir(a, src), op_dir(a, src)]
    if os.path.abspath(d) in [os.path.abspath(x) for x in ro]:
        fail("--nr-out-root must differ from think_edit's, ridge_edit's and onpolicy_edit's dirs (read only)")
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    dst.sampling_preflight = samp
    dst.sfx = ""                                      # the smoke has its own out-root (check_args)
    os.makedirs(d, exist_ok=True)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    if a.step == "report":
        step_report(a, src, cctx, dst)
        print("NOISE_REG_DONE report", flush=True)
        return 0
    name = result_name(a)
    settings = step_settings(a, a.step)
    inp = input_fingerprint(a, src, cctx, dst)
    h = K.cfg_hash(settings)
    ih = K.cfg_hash(inp)
    out_p = dst.p(f"{name}.json")
    if os.path.exists(out_p):
        old = json.load(open(out_p))
        if old.get("complete") and old.get("settings_hash") == h and old.get("input_hash") == ih and \
                a.step != "gpu_check":
            print(f"NR_RESUME {name} complete (settings {h}, inputs {ih}); no model loaded", flush=True)
            print(f"NOISE_REG_DONE {name}", flush=True)
            return 0
    led = K.Ledger(dst.p("ledgers", f"{name}.jsonl"), tag=h + ih)
    prep = None
    t0 = time.time()
    if a.step == "lp":
        RE.check_cache(a, src, cctx, [])
        prep = lp_prepare(a, src, cctx, dst, led)          # CPU only, before the model loads
    with led.stage(f"{name}.model_load", "gpu"):
        b = TE.get_backend(dst, backend)
    if a.step == "lp":
        res = step_lp(a, src, cctx, dst, b, led, prep)
    else:
        res = STEP_FN[a.step](a, src, cctx, dst, b, led)
    res.update(step=a.step, name=name, complete=True, settings_hash=h, input_hash=ih, inputs=inp, settings=settings,
               compute=led.to_json(), wall_s=round(time.time() - t0, 1),
               peak_mb=(b.peak_memory_mb() if hasattr(b, "peak_memory_mb") else None))
    if os.path.exists(out_p):             # review S2: never overwrite an earlier result; keep it under its own hash
        old = json.load(open(out_p))
        keep = dst.p(f"{name}.{old.get('settings_hash')}_{old.get('input_hash')}_{int(time.time())}.json")
        os.replace(out_p, keep)
        print(f"NR_RESULT_KEPT {os.path.basename(keep)} (superseded by settings {h}, inputs {ih})", flush=True)
    K.write_json(out_p, res)
    t = res["compute"]["totals"]
    print(f"NR_COMPUTE {a.model} {os.path.basename(d)} {name} gpu_h={t['gpu_h']:.3f} held_gpu_h={t['held_gpu_h']:.3f} "
          f"peak_mb={res['peak_mb']}", flush=True)
    if a.step == "gpu_check" and not res.get("ok"):
        print("NOISE_REG_FAIL gpu_check not ok (see NR_GPU lines)", flush=True)
        return 1
    print(f"NOISE_REG_DONE {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

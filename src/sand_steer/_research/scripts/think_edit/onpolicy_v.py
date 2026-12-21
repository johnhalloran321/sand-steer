"""onpolicy_v: v_proj (attention value) edits inside onpolicy_edit's JOINT J-lens LP (stage onpolicy_v; README
research-notes/patches/onpolicy_v/README.md; vetting memo research/vqk_vet.md). New arms that run AFTER
onpolicy_edit's jlp:tf / jlp:op arms, on the same data, with the same objective, margins, protected agree positions,
verify forward + secant re-solve, selection, splits, random controls and test protocol. onpolicy_edit's outputs and
caches are READ ONLY (its round-0 on-policy data for the op arms; its jlp results for the side-by-side report); this
stage writes only under --opv-out-root. No gradient training: LP solves only.

Edit (te_opv): per edited layer l and KV group g, dW_v,g = u_g v_g^T, u_g fixed (the joint LP's DIM direction u_l
mapped into the group's head space), v_g solved by the LP. Column g of the LP at position t is
R_g(t) = sum_{query heads h in g} c_{l,h}(t) z_h(t), z_h(t) = sum_{s >= start} a_h(t, s) x~(s) (edited positions only,
= the "generated" apply positions), c_{l,h}(t) = te_mlx.lens_margin_change(J_l, h_l(t), W_o,h u_g). Optional
comparison site 'o': the same LP with rank-1 o_proj columns c_l(t) x_o(t) (u = u_l).

Steps (one model load each; each writes <opv-out>/<result>.json, resumable by its settings + input hash):
  gpu_check  parity / generation-phase / push / memory probe (numbers only) -> gpu_check.json; the queue's gate.
  vlp        one arm: --op-arm tf|op (data: think_edit's teacher-forced cache | onpolicy_edit's round-0 on-policy
             data), --opv-site v|o, --opv-band-tag (full = te_core.jlens_band; anything else needs --jlens-band).
  report     summary.json / summary.md (no model), next to onpolicy_edit's jlp arms (read only).
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import onpolicy_edit as OPE      # noqa: E402  (READ ONLY: imports ridge_edit, think_edit, te_onpolicy, ...)
import te_opv as OV              # noqa: E402
import te_opv_mlx as TM          # noqa: E402
import te_opv_pool as OPP        # noqa: E402  (rev 7: LP / QP solves in worker processes)
import te_lp_mlx as LM           # noqa: E402  (stage mlx_lp: --lp-backend; MLX imported only by an mlx solve)

RE, OP, OM, LPP = OPE.RE, OPE.OP, OPE.OM, OPE.LPP
TE, TS, C, K, M, LG = OPE.TE, OPE.TS, OPE.C, OPE.K, OPE.M, OPE.LG
RG, RM = OPE.RG, OPE.RM
OPV_VERSION = 2     # rev 6: L2 solve info changed (rate-aware convergence): caches of older revisions are not reused
VSTEPS = ("gpu_check", "vlp", "report", "preflight")
SRCS = ("tf", "op")
# rev 5 (audit S2): an explicit, collision-free seed per arm (src, site, tag, penalty); onpolicy_edit uses 0-4. The
# rev-1..4 values of the existing arms are kept; the crc32 fallback (tests' custom tags only) collided (1062).
ARM_SEED = {("tf", "v", "full", "l1"): 5, ("op", "v", "full", "l1"): 6, ("tf", "v", "b20", "l1"): 7,
            ("op", "v", "b20", "l1"): 8, ("tf", "o", "full", "l1"): 9, ("op", "o", "full", "l1"): 10,
            ("tf", "o", "b20", "l1"): 11, ("op", "o", "b20", "l1"): 12}
for _i, (_src, _site, _pen) in enumerate((s_, si_, p_) for s_ in ("tf", "op") for p_ in ("l1", "l2")
                                         for si_ in ("down", "v", "vdown", "o")):
    ARM_SEED.setdefault((_src, _site, "b20", _pen), 13 + _i)
# settings that must equal onpolicy_edit's jlp arm of the same source (MATCHED / MISMATCHED in the report)
MATCH_KEYS = ("op_jlp_deltas", "op_jlp_eps_fracs", "op_jlp_scales", "op_jlp_resolve", "op_jlp_verify_items",
              "op_jlp_max_div", "op_jlp_max_agree", "op_jlp_variants", "op_jlp_k", "barry_k", "pdhg_iters",
              "pdhg_omega", "pdhg_tol", "lp_C", "lp_prefilter", "jlens_min_agree", "jlens_offset_margin",
              "finalists", "screen_items", "op_screen_items", "n_random_test", "test_tf_items", "pos_seed",
              "max_answer", "random_seed")


def fail(msg: str):
    raise SystemExit(f"ONPOLICY_V_FAIL {msg}")


def build_parser():
    ap = OPE.build_parser()          # think_steer pair + think_edit + ridge_edit + onpolicy_edit arguments
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "step":
            act.choices = VSTEPS
            act.help = "onpolicy_v step"
    g = ap.add_argument_group("onpolicy_v")
    g.add_argument("--opv-out-root", default="outputs/onpolicy_v",
                   help="this stage's outputs (never onpolicy_edit's --op-out-root, which is read only)")
    g.add_argument("--opv-site", choices=TM.SITES, default="v",
                   help="v: v_proj rank-1 per KV group (the stage); down: onpolicy_edit's jlp columns (MLP, the matched "
                        "reference); vdown: V + MLP columns in ONE LP; o: o_proj rank-1 (control)")
    g.add_argument("--opv-penalty", choices=("l1", "l2"), default="l1",
                   help="l1: the joint LP (Barry: L1, top-k, re-solve; = jlp); l2: squared-norm penalty on v (a QP: "
                        "te_opv.qp_l2, PDHG with the quadratic prox), dense, no top-k cut")
    g.add_argument("--opv-caps-site", default="", choices=("",) + TM.SITES,
                   help="size the LP-row / verification caps for THIS site's columns at the same layers (the queue's "
                        "ablation passes vdown, the largest cell, so all 8 cells of a source share rows; review S3)")
    g.add_argument("--opv-ablation-tag", default="b20", help="report: the band tag of the 4 x 2 site x penalty table")
    g.add_argument("--opv-l2-lam", type=float, default=0.01,
                   help="weight of lam/2 ||v||^2 in the L2 variant. rev 5 (audit M1): 0.01 = the hard-margin regime "
                        "(margins met, lambda-invariant direction), the counterpart of Barry's stage-2 cost 1e-3; one "
                        "value, no grid by default")
    g.add_argument("--opv-l2-iters", type=int, default=0,
                   help="mlx_lp rev 2: PDHG iterations of the L2 (qp_l2) solves; 0 = --pdhg-iters (unchanged). A "
                        "SETTING: in the settings hash and the l2 LP cache key when > 0 (the L1 arms are unaffected)")
    g.add_argument("--opv-l2-omega", type=float, default=0.0,
                   help="mlx_lp rev 2: PDHG primal-dual step balance omega of the L2 solves (tau = 0.95 / (L omega), "
                        "sigma = 0.95 omega / L); 0 = --pdhg-omega (Barry's 100, unchanged). With omega = 100 the "
                        "primal step is tiny and the L2 iterate's norm converges very slowly (README rev 2 evidence: "
                        "omega 1 reached ~6x lower error at 20,000 iterations on the synthetic QP). A SETTING (hash + "
                        "key when > 0)")
    g.add_argument("--opv-l2-warm", type=int, choices=(0, 1), default=0,
                   help="mlx_lp rev 2: 1 = warm-start each L2 chain's first solve from the SAME cell's stored L1 Barry "
                        "solution (primal; the L1 run stores no dual) and every secant re-solve from the chain's "
                        "previous L2 solve (primal + dual). Fails loudly if the L1 solution is missing. A SETTING "
                        "(hash + key when 1). Default 0 = the cold start, unchanged")
    g.add_argument("--opv-band-tag", default="full",
                   help="result / arm tag of the band: 'full' = te_core.jlens_band (10..24); any other tag requires "
                        "--jlens-band (the queue's b20 arm: --jlens-band 20,21,22,23,24)")
    g.add_argument("--opv-keep-band", type=int, choices=(0, 1), default=0,
                   help="1: learn at EVERY --jlens-band layer even if it fails onpolicy_edit's J-lens offset check "
                        "(default 0 = onpolicy_edit's rule, onpolicy_edit.py jlens_setup: winner == 0 only)")
    g.add_argument("--opv-host-gb", type=float, default=3.0,
                   help="host budget of the captured LP keys + joint rows; above it the LP rows (and verification "
                        "items) are subsampled deterministically and logged (OPV_SUBSAMPLE)")
    g.add_argument("--opv-min-rows", type=int, default=100)
    g.add_argument("--opv-min-verify-items", type=int, default=8)
    g.add_argument("--opv-lp-workers", type=int, default=2,
                   help="rev 7: LP / QP solves of the chains in this many worker processes, overlapped with the GPU "
                        "verify forwards (byte-identical to 0 = in process, serial)")
    g.add_argument("--opv-pool-max-gb", type=float, default=3.0,
                   help="rev 7: host-RAM cap of the concurrent workers (rows x cols x 16 B + key bits each)")
    g.add_argument("--opv-capture-cache", type=int, choices=(0, 1), default=1,
                   help="rev 7: share content-keyed captures between arms (exact; 0 = capture every time)")
    g.add_argument("--opv-calib-items", type=int, default=16,
                   help="val items whose positions calibrate the V random controls' per-layer push (rev 3, audit M1)")
    g.add_argument("--opv-z-chunk-tokens", type=int, default=256,
                   help="rows x positions per chunk of the z_h capture pass (explicit attention probabilities)")
    g.add_argument("--opv-allow-mismatch", type=int, choices=(0, 1), default=0,
                   help="1: run although the LP / selection settings differ from onpolicy_edit's jlp arm of the same "
                        "source (the smoke's sub-grid); default 0 fails before any GPU work (identical protocol)")
    g.add_argument("--gc-push-max", type=float, default=0.1,
                   help="gpu_check: max relative error predicted vs actual attention-output push (bf16)")
    g.add_argument("--gc-gen-min-agree", type=float, default=0.95,
                   help="gpu_check c2b: min share of real greedy-generated tokens (V edit, batch of several prompts) "
                        "that the teacher-forced pass with the same edit reproduces as top-1")
    g.add_argument("--gc-phase-min-agree", type=float, default=0.95,
                   help="gpu_check: min top-1 agreement generation-phase emulation vs teacher forcing (V edit)")
    return ap


RUNTIME_KEYS = OPE.RUNTIME_KEYS | {"gc_push_max", "gc_phase_min_agree", "gc_gen_min_agree", "opv_z_chunk_tokens",
                                   "opv_lp_workers", "opv_pool_max_gb", "opv_capture_cache"}   # rev 7: exact speedups


L2_DEFAULTS = dict(opv_l2_iters=0, opv_l2_warm=0, opv_l2_omega=0.0)     # mlx_lp rev 2: in the hash only when changed


def step_settings(a) -> dict:
    out = OPE.step_settings(a, a.step)
    for k in RUNTIME_KEYS:
        out.pop(k, None)
    for k, d_ in L2_DEFAULTS.items():
        if out.get(k, d_) == d_:
            out.pop(k, None)
    out["opv_version"] = OPV_VERSION
    return out


def check_args(a):
    if a.step == "vlp" and a.opv_l2_warm and a.opv_penalty != "l2":
        fail("--opv-l2-warm 1 applies to the L2 arms only (--opv-penalty l2)")
    if a.step == "vlp":
        if a.op_arm not in SRCS:
            fail(f"vlp needs --op-arm in {SRCS}")
        band = TE._ints(a.jlens_band)
        if a.opv_band_tag == "full" and band:
            fail("--jlens-band given with --opv-band-tag full: name the band (e.g. --opv-band-tag b20)")
        if a.opv_band_tag != "full" and not band:
            fail(f"--opv-band-tag {a.opv_band_tag} needs --jlens-band")
        if not a.opv_band_tag.replace("_", "").isalnum():
            fail(f"--opv-band-tag {a.opv_band_tag!r}: letters, digits, _ only")
    if a.op_jlp_round != 0:
        fail("--op-jlp-round: only round 0 (onpolicy_edit's op_jlp data)")
    if getattr(a, "n_random_test", 3) > 4:            # rev 6: control draws seed0 + 1009 k + layer stay inside the
        fail("--n-random-test > 4 would overlap the next arm's draw range (5,000 per arm seed)")   # arm's 5,000 range
    for v in [x.strip() for x in a.op_jlp_variants.split(",") if x.strip()]:
        if v not in TE.LP_VARIANTS:
            fail(f"--op-jlp-variants: {v} not in {TE.LP_VARIANTS}")


def result_name(a) -> str:
    if a.step == "vlp":
        return (f"vlp_{a.opv_site}_{a.op_arm}" + ("" if a.opv_band_tag == "full" else f"_{a.opv_band_tag}") +
                ("_l2" if a.opv_penalty == "l2" else ""))
    return a.step


def arm_name(src: str, site: str, tag: str, pen: str = "l1") -> str:
    return f"{src}_{site}lp" + ("" if tag == "full" else f"_{tag}") + ("_l2" if pen == "l2" else "")


def arm_seed(src: str, site: str, tag: str, pen: str = "l1") -> int:
    """Explicit table for every queue arm; other tags (tests) get 100 + an index unused by the table."""
    if (src, site, tag, pen) in ARM_SEED:
        return ARM_SEED[(src, site, tag, pen)]
    return 100 + zlib.crc32(f"{src}|{site}|{tag}|{pen}".encode()) % 100000


def odir(a, src) -> str:
    return os.path.join(a.opv_out_root, a.model, os.path.basename(src.out))


def ope_ctx(a, src):
    """onpolicy_edit's output dir as a read-only Ctx (its main run: no smoke suffix)."""
    c = TS.Ctx(a, src.cfg, OPE.odir(a, src), src.items, src.splits)
    c.sfx = ""
    return c


def _floats(s):
    return [float(x) for x in str(s).split(",") if x.strip()]


# ----------------------------------------------------------------------------------------------- site machinery
def sample_positions(a, fit, md: int, ma: int, vi: int):
    """onpolicy_edit.step_jlp's LP / verification positions with caps (md, ma, vi): the same rng (pos_seed + 31) and
    order of draws, so with onpolicy_edit's caps the rows are exactly jlp's."""
    dsel = np.asarray(fit.sel["div"], bool)
    rng = np.random.default_rng(a.pos_seed + 31)
    dpos, gpos = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    if len(dpos) > md:
        dpos = np.sort(rng.choice(dpos, md, replace=False))
    if len(gpos) > ma:
        gpos = np.sort(rng.choice(gpos, ma, replace=False))
    kv, pv = fit.subset(vi)
    return dpos, gpos, pv


def rows_of(S, ps: np.ndarray):
    """Truncated teacher-forced rows holding positions ps (onpolicy_edit.extract_band's rows) + want / slot."""
    items = sorted(set(int(x) for x in S.sel["item"][ps]))
    jmax: Dict[int, int] = {}
    for p_ in ps:
        r_ = int(S.sel["item"][p_])
        jmax[r_] = max(jmax.get(r_, 0), int(S.sel["j"][p_]))
    rows = [OM.truncated_row(S.rows[r_].seq, S.rows[r_].start, jmax[r_] + 1) for r_ in items]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], ps, items)
    return rows, want, slot


def _code_sha() -> str:
    """rev-7 review S3: the capture cache is keyed by the source of every module that computes a capture."""
    import hashlib
    h = hashlib.sha256()
    for f in ("te_opv_mlx.py", "te_ridge_mlx.py", "te_onpolicy_mlx.py", "te_mlx.py", "te_ridge_all_mlx.py"):
        p = os.path.join(HERE, f)
        h.update(open(p, "rb").read() if os.path.exists(p) else f.encode())
    return h.hexdigest()[:16]


CAPTURE_CODE_SHA = _code_sha()


def cached_capture(a, dst, kind: str, key: dict, fn) -> Dict[str, np.ndarray]:
    """Content-keyed capture cache (rev 7): <opv-out>/captures/<kind>_<hash>.npz holds the bf16 bits / arrays exactly
    as `fn` returned them; a later arm with the same key loads them (no forward). --opv-capture-cache 0 disables."""
    if not a.opv_capture_cache:
        return fn()
    path = dst.p("captures", f"{kind}_{OP.cfg_hash(key)}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        print(f"OPV_CAPTURE_REUSE {kind} {os.path.basename(path)}", flush=True)
        return {k_: z[k_] for k_ in z.files}
    out = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp_{os.getpid()}.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return out


def zfw(a, b) -> dict:
    fw = RE.fw_of(a, b)
    fw["chunk_tokens"] = int(a.opv_z_chunk_tokens)
    return fw


def site_margins(a, b, S, ps, bid, site: str, edits=None) -> np.ndarray:
    """onpolicy_edit.margins_at with a site edit (strength 1) installed."""
    rows, want, slot = rows_of(S, ps)
    H = TM.last_states(b, rows, want, slot, len(ps), site, edits, 1.0, RE.fw_of(a, b))
    st = M.head_stats(b.lm, H, S.sel["target"][ps], ids_b=bid)
    return (st["lp_t"] - st["lp_b"]).astype(np.float64)


KINDS = dict(down=["down"], v=["v"], o=["o"], vdown=["down", "v"])


def build_edit(site: str, vblock: np.ndarray, uinfo) -> Optional[dict]:
    """One block's solution -> edit dict: V = te_opv.v_edit; down / o = rank-1 u_l v^T (onpolicy_edit's lp_edit)."""
    if site == "v":
        return OV.v_edit(vblock, uinfo)
    return OM.lp_edit(uinfo, vblock) if np.any(vblock != 0) else None


def screen_site(a, b, dst, led, rows: List[dict], S, tag: str, n_items: int) -> dict:
    """onpolicy_edit.screen_rows (forward branch) with site edits installed. Content-keyed cache (edit arrays,
    strength, site, positions, batch settings)."""
    keep, ps = S.subset(n_items)
    vrows = [S.rows[q] for q in keep]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], ps, keep)
    fw = RE.fw_of(a, b)
    sc = RE.ScreenCache(dst.p("screen", f"{tag}.jsonl"))
    skey = dict(val=RE.sel_sha(S), keep=RG.cfg_hash(list(keep)), fw=fw, mode="forward")
    base = None
    for r in rows:
        ck = RG.cfg_hash(dict(skey, e=RE.edits_sha(r["edits"]), s=r["strength"], key=r["key"]))
        tf = sc.get(ck)
        if tf is None:
            if base is None:
                base = RM.last_states(b, vrows, want, slot, len(ps), fw=fw)
            He = TM.last_states(b, vrows, want, slot, len(ps), r["key"], r["edits"], r["strength"], fw)
            tf = RE.screen_metrics(b, He, base, S.sel, ps)
            sc.put(ck, tf)
        r["tf"] = tf
    return dict(n_positions=int(len(ps)), n_items=len(keep), mode="forward")


def make_tf_fn(a, b, S):
    """Test teacher-forced metrics (report only), onpolicy_edit.make_tf_fn's forward branch with site edits."""
    kt, pt = S.subset(a.test_tf_items)
    trows = [S.rows[q] for q in kt]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], pt, kt)
    fw = RE.fw_of(a, b)
    tb = {}

    def fn(r):
        if "b" not in tb:
            tb["b"] = RM.last_states(b, trows, want, slot, len(pt), fw=fw)
        He = TM.last_states(b, trows, want, slot, len(pt), r["key"], r["edits"], r["strength"], fw)
        return RE.screen_metrics(b, He, tb["b"], S.sel, pt)
    return fn


def opv_gen(dst, b, led, split: str, row: dict, gate: Optional[dict] = None, off_batch: Optional[int] = None):
    """ridge_edit.ridge_gen for a site row (same signature; ridge_edit's val_select / test_block call it while a vlp
    step runs): the site edit installed in its projection, zero carriers as te_mlx.GenEdit positions "generated" at
    the edited layers; the store spec names the site, layers and edit arrays. Gated val runs: think_edit.gated_run."""
    if gate is not None and split != "val":
        fail(f"loop gate requested on split {split!r}: only val generations are gated")
    name = RE.gen_name(row)
    spec = dict(type="onpolicy_v", name=row["name"], site=row["key"], layers=[int(l) for l in sorted(row["edits"])],
                edit_sha=RE.edits_sha(row["edits"]), strength=float(row["strength"]), variant=row.get("variant"),
                random_of=row.get("random_of"), seed=row.get("seed"))
    if gate is not None:
        spec["loop_gate"] = LG.arm_spec(gate)
    ids = dst.splits[split]
    provs, sts = TM.steering_for(row["key"], row)
    t0 = time.time()
    ginfo = None
    with TM.Installed(b, row["key"], provs):
        if gate is None:
            store = TS.run_arm(dst, name, split, ids, False, spec, lambda rows: sts, dst.cfg["caps_off"],
                               off_batch=off_batch)
        else:
            store, ginfo = TE.gated_run(dst, b, name, split, ids, spec, sts, gate)
    extra = {}
    if ginfo is not None:
        extra.update(loop_gate_flagged=ginfo["flagged"], loop_gate_confirmed=ginfo["confirmed"])
        print(f"OPV_LOOP_GATE {split} {row['name']} rows_flagged={ginfo['flagged']}/{ginfo['n_rows']} "
              f"confirm={ginfo['confirmed']}", flush=True)
    led.add(f"gen.{split}.{row['name']}", time.time() - t0, "gpu", n_items=len(ids), off_batch=off_batch, **extra)
    return store


class RoutedGen:
    """While active, ridge_edit's val_select / test_block generate through opv_gen (module attribute rebinding,
    restored on exit; ridge_edit.py is unchanged; ridge_edit_all's _RoutedGen pattern). Site v (rev 3, audit M1): the
    random controls are te_opv.random_v_like (same v_g and groups; ONE Haar residual direction per layer mapped into
    head space like the pick's u_g; per-group write matched) and then CALIBRATED per layer on `calib` val rows so each
    layer's realised attention push equals the pick's (te_opv_mlx.calibrate_layers, exact: linear in v). The realised
    last-layer push ratio control / pick is measured on the same rows, logged (OPV_RANDOM) and warned about outside
    [0.9, 1.1] (OPV_RANDOM_PUSH_WARN). Site o keeps ridge_edit's control (u = u_l is a unit residual direction, so a
    Haar u keeps |push| per token exactly)."""

    def __init__(self, site: str = "v", b=None, calib=None):
        self.site, self.b, self.calib = site, b, calib

    def __enter__(self):
        self.orig, self.orig_rand = RE.ridge_gen, RE.random_rows
        RE.ridge_gen = opv_gen
        b, wo, cal, site = self.b, {}, self.calib, self.site

        def W(l):
            if l not in wo:
                wo[l] = TM.wo_f32(b, l)
            return wo[l]

        def is_v(sid):
            return site == "v" or (site == "vdown" and int(sid) >= TM.SID_V)

        def random_rows(row, n, seed):
            """rev 4: every site. V blocks: te_opv.random_v_like + per-layer realised-push calibration (rev 3 M1);
            down / o blocks: ridge_edit's te_ridge.random_like (same v, Haar residual u: |push| per token exact)."""
            rows_, want_, slot_, n_, fw_ = cal
            dm = TM.dims(b, min(int(s_) % TM.SID_V for s_ in row["edits"]))
            base_cache, pick_cache = {}, {}
            H0 = RM.last_states(b, rows_, want_, slot_, n_, fw=fw_)
            pick_last = _mean_dist(TM.last_states(b, rows_, want_, slot_, n_, site, row["edits"], row["strength"],
                                                  fw_), H0)
            vpick = {int(s_) % TM.SID_V: e for s_, e in row["edits"].items() if is_v(s_)}
            base = {k_: v for k_, v in row.items() if k_ not in ("tf", "val")}
            out = []
            for k in range(n):
                s = seed + 1009 * k
                ed, cinfo = {}, {}
                # rev 5 (audit S1): ONE explicit residual direction per (control, layer), passed to every block of
                # that layer (vdown: the down and V controls write along the same rho_l, like the pick along u_l)
                rho = {l: OV.random_dir(b.hidden_size, s + int(l))
                       for l in sorted({int(s_) % TM.SID_V for s_ in row["edits"]})}
                for sid, e in row["edits"].items():
                    l = int(sid) % TM.SID_V
                    if not is_v(sid):
                        ed[sid] = OV.random_rank1_like(e, rho[l])
                if vpick:
                    raw = {l: OV.random_v_like(e, W(l), dm["n_heads"], dm["n_kv"], dm["hd"], s + int(l), rho=rho[l])
                           for l, e in vpick.items()}
                    cal_ed, cinfo = TM.calibrate_layers(b, rows_, want_, slot_, n_, "v", vpick, raw, fw_, base_cache,
                                                        pick_cache)
                    for l, e in cal_ed.items():
                        ed[(TM.SID_V + l) if site == "vdown" else l] = e
                ratio = _mean_dist(TM.last_states(b, rows_, want_, slot_, n_, site, ed, row["strength"], fw_), H0) \
                    / max(pick_last, 1e-30)
                out.append(dict(base, name=f"{row['name']}_rand{k}", random_of=row["name"], seed=s, edits=ed,
                                random_kind=("v_resid_dir_calibrated" if vpick else "ridge_random_like") +
                                ("+down_random_like" if site == "vdown" else ""),
                                rho_sha={str(l_): RG.arr_sha(r_.astype(np.float32)) for l_, r_ in rho.items()},
                                calibration=cinfo, last_push_ratio=float(ratio)))
                print(f"OPV_RANDOM {row['name']}_rand{k} last_layer_push_ratio={ratio:.3f} per_layer_factor="
                      f"{json.dumps({l_: round(c_['factor'], 3) for l_, c_ in cinfo.items()})}", flush=True)
                if not 0.9 <= ratio <= 1.1:
                    print(f"OPV_RANDOM_PUSH_WARN {row['name']}_rand{k} realised last-layer push ratio {ratio:.3f} "
                          "outside [0.9, 1.1] (per-layer pushes are matched; the difference is downstream "
                          "non-linearity)", flush=True)
            return out
        RE.random_rows = random_rows
        return self

    def __exit__(self, *exc):
        RE.ridge_gen, RE.random_rows = self.orig, self.orig_rand
        return False


def M_mx():
    import mlx.core as mx
    return mx


def _mean_dist(H1, H0) -> float:
    mx = M_mx()
    d = mx.sqrt(mx.sum((H1.astype(mx.float32) - H0.astype(mx.float32)) ** 2, axis=-1))
    return float(np.mean(np.array(d)))


def calib_rows(a, b, S, n_items: int = 16):
    """The random-control calibration rows: the first n_items val screening items (all their sel positions)."""
    keep, ps = S.subset(n_items)
    rows = [S.rows[q] for q in keep]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], ps, keep)
    return rows, want, slot, len(ps), RE.fw_of(a, b)


def settings_match(a, ope, srck: str) -> dict:
    """LP / selection settings vs onpolicy_edit's jlp arm of the same source (read only)."""
    p = ope.p(f"jlp_{srck}.json")
    if not os.path.exists(p):
        return dict(available=False)
    theirs = json.load(open(p)).get("settings") or {}
    keys = list(MATCH_KEYS) + (["jlens_band"] if a.opv_band_tag == "full" else [])
    mis = {k: dict(onpolicy_v=getattr(a, k, None), onpolicy_edit=theirs.get(k)) for k in keys
           if k in theirs and getattr(a, k, None) != theirs.get(k)}
    mine_sha = K.file_sha256(a.jlens) if a.jlens and os.path.exists(a.jlens) else None   # the lens by CONTENT (paths
    their_sha = ((json.load(open(p)).get("jlens") or {}).get("file_sha256"))            # may differ: rel vs abs)
    if their_sha is not None and mine_sha != their_sha:
        mis["jlens_file_sha256"] = dict(onpolicy_v=mine_sha, onpolicy_edit=their_sha)
    return dict(available=True, matched=not mis, mismatched=mis, compared=keys + ["jlens_file_sha256"])


def jlens_setup(a, b, cctx, led):
    """onpolicy_edit.jlens_setup (onpolicy_edit.py:1015-1034, same calls, same orientation cross-check and OP_JLENS
    line), except that with --opv-keep-band 1 an EMPTY pass set does not fail (review should-fix 8): every band layer
    is learned anyway."""
    nl, D = b.num_layers, b.hidden_size
    J, jmeta = TE.load_jlens(a, nl, D)
    band = TE.band_of(a, nl, J)
    fit = TE.Split(cctx, "fit")
    z = np.load(cctx.p("cache", "fit", "e2.npz"))
    with led.stage("vlp.jlens_check", "gpu"):
        orient, oinfo = TE.jlens_orientation(b, J, z["off"], fit.sel["top1"][z["p"]], band, a)
    layers = OP.jlens_layers(oinfo, band)
    e2p = cctx.p("e2.json")
    e2_orient = json.load(open(e2p))["jlens"]["orientation"]["chosen"] if os.path.exists(e2p) else None
    if e2_orient is not None and e2_orient != orient:
        fail(f"J-lens orientation {orient} != think_edit e2.json's {e2_orient}")
    if not layers and not a.opv_keep_band:
        fail("no band layer passes the J-lens offset check")
    print(f"OP_JLENS orient={orient} band={band} layers={layers} (e2.json orientation {e2_orient})", flush=True)
    return J, dict(meta=jmeta, orientation=orient, band=band, layers=layers, check=oinfo, e2_json_orientation=e2_orient,
                   file_sha256=K.file_sha256(a.jlens))


# --------------------------------------------------------------------------------------------------------- vlp
def step_vlp(a, src, cctx, dst, b, led) -> dict:
    import mlx.core as mx
    srck, site, tag, pen = a.op_arm, a.opv_site, a.opv_band_tag, a.opv_penalty
    armname = arm_name(srck, site, tag, pen)
    ope = ope_ctx(a, src)
    sm = settings_match(a, ope, srck)
    if sm.get("matched") is False:
        print(f"OPV_SETTINGS_MISMATCH {armname} vs onpolicy_edit jlp_{srck}: {json.dumps(sm['mismatched'])}", flush=True)
        if not a.opv_allow_mismatch:
            fail(f"{armname}: LP / selection settings differ from onpolicy_edit's jlp_{srck} "
                 f"({sorted(sm['mismatched'])}); pass the same OPV_ARGS / OPV_PRESET as onpolicy_edit's run, or "
                 "--opv-allow-mismatch 1")
    J, jinfo = jlens_setup(a, b, cctx, led)
    band, passed, orient = list(jinfo["band"]), list(jinfo["layers"]), jinfo["orientation"]
    dropped = [l for l in band if l not in passed]
    layers = list(band) if a.opv_keep_band else passed
    print(f"OPV_BAND {armname} band={band} offset_check_pass={passed} dropped={dropped} keep_band={a.opv_keep_band} "
          f"-> learned layers={layers}" + (" (rule overridden by --opv-keep-band 1)" if a.opv_keep_band and dropped
                                           else ""), flush=True)
    for l in layers:
        TM.check_attn(b, l)
    dm = TM.dims(b, layers[0])
    fit, val, test = OPE.jlp_data(a, ope, cctx, srck)
    sums = TE.load_sums(cctx)
    U = {l: TE.unit(TE.dim_vec(sums, l, "div")[0]) for l in layers}            # the joint LP's u_l (E3's DIM)
    # rev 4: column BLOCKS, one per (site kind, layer), in the order: per layer down then v (vdown); sid = layer, or
    # SID_V + layer for vdown's V blocks. down = onpolicy_edit's jlp columns c_l(t) a_l(t) (same capture and lens call)
    kinds = KINDS[site]
    blocks = [(kd, l, (TM.SID_V + l if (site == "vdown" and kd == "v") else l)) for l in layers for kd in kinds]
    sids = [s_ for _, _, s_ in blocks]
    Fk = dict(down=int(b.layers[layers[0]].mlp.down_proj.weight.shape[1]), v=dm["n_kv"] * dm["Dm"], o=dm["o_in"])
    widths = [Fk[kd] for kd, _, _ in blocks]
    cap_site = a.opv_caps_site or site       # review S3: the ablation's cells share the largest cell's (vdown's) caps
    cap_cols = int(sum(Fk[kd] for kd in KINDS[cap_site]) * len(layers))
    uinfo, dirs, ustat = {}, {}, {}
    for l in layers:
        if "v" in kinds:
            Ug, dH, inf = OV.head_dirs(TM.wo_f32(b, l), U[l], dm["n_heads"], dm["n_kv"], dm["hd"])
            uinfo[("v", l)], dirs[l], ustat[str(l)] = Ug, dH, inf
        uinfo[("down", l)] = uinfo[("o", l)] = U[l]
    ncols = int(sum(widths))
    dsel = np.asarray(fit.sel["div"], bool)
    bid_all = np.where(dsel, fit.sel["top1"], fit.sel["top2"])               # change: vs OFF token; agree: runner-up
    variants = ["l2"] if pen == "l2" else [x.strip() for x in a.op_jlp_variants.split(",") if x.strip()]

    def sizes(md, ma, vi):
        d_, g_, p_ = sample_positions(a, fit, md, ma, vi)
        return len(d_), len(g_), len(np.unique(np.concatenate([d_, g_, p_])))
    bud = OV.fit_budget(sizes, (a.op_jlp_max_div, a.op_jlp_max_agree, a.op_jlp_verify_items), max(ncols, cap_cols),
                        ["barry" if v_ == "l2" else v_ for v_ in variants], a.opv_host_gb, a.opv_min_rows,
                        a.opv_min_verify_items)
    if bud["subsampled"] or not bud["fits"]:
        print(f"OPV_SUBSAMPLE {armname} memory budget {a.opv_host_gb} GB at {ncols} columns: LP caps "
              f"div/agree/verify-items {a.op_jlp_max_div}/{a.op_jlp_max_agree}/{a.op_jlp_verify_items} -> "
              f"{bud['max_div']}/{bud['max_agree']}/{bud['verify_items']} (est {bud['est_gb']} GB, fits={bud['fits']})",
              flush=True)
    if not bud["fits"]:
        fail(f"{armname}: even the floor caps need ~{bud['est_gb']} GB > --opv-host-gb {a.opv_host_gb} (review "
             f"should-fix 6: refuse before the captures); raise --opv-host-gb or lower --opv-min-rows")
    dpos, gpos, pv = sample_positions(a, fit, bud["max_div"], bud["max_agree"], bud["verify_items"])
    ext = np.unique(np.concatenate([dpos, gpos, pv]))
    ix = lambda ps: np.searchsorted(ext, ps)                                    # noqa: E731
    rows, want, slot = rows_of(fit, ext)
    # rev 7 (research/speedups.md rank 5, exact): captures are content-keyed on disk and shared by every arm whose
    # rows, layers and batch shapes match (the 4 x 2 ablation of one source: one h/a pass, one z pass, one o pass,
    # instead of 8 + 3 + 2). Every site now uses onpolicy_edit.extract_band's call (h and down_proj inputs, full
    # forward), so the h bits are the same object for every cell.
    cap_key = dict(v=1, code=CAPTURE_CODE_SHA, model=a.model, rows=OP.cfg_hash([[list(map(int, r_.seq)), int(r_.start), int(r_.n)]
                                                         for r_ in rows]),
                   ext=RG.arr_sha(ext), sel=RE.sel_sha(fit), layers=layers, fw=RE.fw_of(a, b))
    with led.stage("vlp.extract_h", "gpu", n_positions=int(len(ext)), n_layers=len(layers)):
        hb = cached_capture(a, dst, "ha", cap_key,
                            lambda: OM.capture_positions(b, rows, want, slot, len(ext), layers, RE.fw_of(a, b)))
    c_l, coef = {}, {}
    with led.stage("vlp.coeffs", "gpu"):
        for l in layers:
            Hl = mx.array(RG.bits_f32(hb[f"h{l}"]))
            if "down" in kinds or "o" in kinds:   # onpolicy_edit.step_jlp's exact call (bit-identical c_l)
                c_l[l] = np.asarray(M.lens_margin_change(b.lm, mx.array(J[l]), Hl, mx.broadcast_to(
                    mx.array(U[l]), Hl.shape), fit.sel["target"][ext], bid_all[ext], orient), np.float64)
            if "v" in kinds:
                coef[l] = TM.lens_coef_dirs(b.lm, mx.array(J[l]), Hl, dirs[l], fit.sel["target"][ext], bid_all[ext],
                                            orient).astype(np.float32)     # (P, H): one per query head
            del Hl
        mx.clear_cache()
    kb = {}
    if "down" in kinds:
        kb.update({f"down{l}": hb[f"a{l}"] for l in layers})
    del hb
    with led.stage(f"vlp.extract_{site}", "gpu", n_positions=int(len(ext)), n_layers=len(layers)):
        if "v" in kinds:
            zk = dict(cap_key, z_fw=zfw(a, b), coef={str(l): RG.arr_sha(coef[l]) for l in layers})
            kb.update({f"v{l}": x for l, x in ((int(k_[1:]), x_) for k_, x_ in cached_capture(
                a, dst, "z", zk, lambda: TM.capture_z(b, rows, want, slot, len(ext), layers, coef=coef,
                                                      fw=zfw(a, b))).items())})
        if "o" in kinds:
            kb.update({f"o{int(k_[1:])}": x_ for k_, x_ in cached_capture(
                a, dst, "o", cap_key, lambda: TM.capture_o(b, rows, want, slot, len(ext), layers,
                                                           fw=RE.fw_of(a, b))).items()})
    A = [kb.pop(f"{kd}{l}") for kd, l, _ in blocks]
    for (kd, l, _), x_, w_ in zip(blocks, A, widths):          # review nit: fail before the solve, not after
        if int(x_.shape[1]) != int(w_):
            fail(f"{armname}: block {kd}{l} has {x_.shape[1]} columns, expected {w_} (quantized / other model?)")
    cc0 = [np.ones(len(ext)) if kd == "v" else c_l[l].copy() for kd, l, _ in blocks]     # V: c folded into the rows
    del kb, coef
    di, gi, vi = ix(dpos), ix(gpos), ix(pv)
    fork_ext = np.flatnonzero(dsel[ext])
    scale = OP.col_scale(A, np.concatenate([di, gi]), cc0) if "barry" in variants else None

    def dsha_of(scale):
        return OP.cfg_hash(dict(site=site, sel=RE.sel_sha(fit), b=RG.arr_sha(bid_all), d=RG.arr_sha(dpos),
                                g=RG.arr_sha(gpos), a=[RG.arr_sha(x) for x in A], layers=layers, sids=sids,
                                jlens=jinfo["file_sha256"], orient=orient,
                                u={f"{k_[0]}{k_[1]}": RG.arr_sha(v_) for k_, v_ in sorted(uinfo.items())},
                                scale=RG.arr_sha(scale) if scale is not None else None))
    data_sha = dsha_of(scale)
    # mlx_lp rev 2: the SAME cell's L1 Barry cache key (its data hash includes Barry's column scale) for the warm start
    data_sha_l1 = (dsha_of(scale if scale is not None else OP.col_scale(A, np.concatenate([di, gi]), cc0))
                   if (pen == "l2" and a.opv_l2_warm) else None)
    with led.stage("vlp.verify_base", "gpu"):
        vbase = site_margins(a, b, fit, pv, bid_all[pv], site)
    vdiv = dsel[pv]
    # rev 7 (research/speedups.md rank 1, exact): the chains run as a small state machine. Every chain's next solve is
    # requested at once: with --opv-lp-workers > 0 it goes to worker processes (te_opv_pool, byte-identical solves) and
    # runs while other chains' verify forwards use the GPU; with 0 it is solved in process, as before. Results are
    # assembled in the original chain order (variant, delta, eps), so outputs do not depend on the scheduling.
    kind_of = {s_: (kd, l) for kd, l, s_ in blocks}
    states = []
    for var in variants:
        # onpolicy_edit rev 3 (audit S6): Barry k = barry_k x kept layers; rev 4: for vdown the SAME total, so the
        # LP chooses how to split the 8 per layer between down_proj and V columns (equal parameter count); l2: dense
        kk = a.op_jlp_k if var == "ours" else (None if var == "l2" else a.barry_k * len(layers))
        for dmg in _floats(a.op_jlp_deltas):
            for ef in _floats(a.op_jlp_eps_fracs):
                states.append(dict(var=var, dmg=dmg, ef=ef, kk=kk, cc=[c.copy() for c in cc0], hist=[], el=None,
                                   it=0, acc=None))
    lpdir = dst.p("vlp", f"{site}_{srck}", "lp")
    l2_pdhg = dict(TE.pdhg_args(a))                                                            # mlx_lp rev 2
    if a.opv_l2_iters:
        l2_pdhg["iters"] = int(a.opv_l2_iters)
    if a.opv_l2_omega:
        l2_pdhg["omega"] = float(a.opv_l2_omega)
    nw = OPP.workers_for(a.opv_lp_workers, len(di) + len(gi), ncols, len(ext), a.opv_pool_max_gb)
    serial_why = None
    if LM.backend_of(a) != "numpy":                 # mlx_lp: mlx solves run in the model process, never in workers
        serial_why = f"--lp-backend {LM.backend_of(a)} (GPU solves in the model process)"
    elif pen == "l2" and a.opv_l2_warm:             # mlx_lp rev 2: the warm start passes arrays in process
        serial_why = "--opv-l2-warm 1 (warm-started solves run in process)"
    if serial_why is not None:
        if nw > 0:
            print(f"OPV_LP_POOL {armname} serial: {serial_why}", flush=True)
        nw = 0
    pool = OPP.Pool(nw, os.path.join(lpdir, "jobs")) if nw > 0 else None
    if a.opv_lp_workers > 0 and nw == 0 and serial_why is None:
        print(f"OPV_LP_POOL {armname} serial: one job's rows exceed --opv-pool-max-gb {a.opv_pool_max_gb}", flush=True)
    if pool is not None and "ours" in variants and a.lp_time_limit:
        print(f"OPV_LP_POOL_WARN {armname}: the 'ours' variant's HiGHS time limit makes solves timing-dependent; with "
              "workers and the GPU busy they may differ from a serial run (barry / l2 are exact)", flush=True)
    shared = {}
    if pool is not None:
        print(f"OPV_LP_POOL {armname} workers={nw} (requested {a.opv_lp_workers}, cap {a.opv_pool_max_gb} GB) "
              f"chains={len(states)}", flush=True)
        jd = os.path.join(lpdir, "jobs")
        shared["A"] = [LPP.save_array(os.path.join(jd, f"A_{RG.arr_sha(x_)}.npy"), np.ascontiguousarray(x_)) for x_ in A]
        shared["di"] = LPP.save_array(os.path.join(jd, f"di_{RG.arr_sha(di)}.npy"), di)
        shared["gi"] = LPP.save_array(os.path.join(jd, f"gi_{RG.arr_sha(gi)}.npy"), gi)
        shared["scale"] = (LPP.save_array(os.path.join(jd, f"scale_{RG.arr_sha(scale)}.npy"), scale)
                           if scale is not None else None)

    def lp_key(st):
        var, cc = st["var"], st["cc"]
        key = dict(v=OPV_VERSION, src=srck, site=site, data=data_sha, dm=st["dmg"], eps=st["ef"] * st["dmg"],
                   k=st["kk"], it=st["it"], c=RG.arr_sha(np.stack([c[np.concatenate([di, gi])] for c in cc])),
                   variant=var, C=a.lp_C, prefilter=a.lp_prefilter, tl=a.lp_time_limit)
        if var == "barry":
            key.update(TE.barry_key(a), k=st["kk"], pdhg=TE.pdhg_args(a))
        if var == "l2":
            key.update(lam=a.opv_l2_lam, pdhg=l2_pdhg, v_max_x_delta=TE.BARRY_VMAX_X_DELTA,
                       conv_rule=OV.CONV_RULE)      # mlx_lp rev 3: the gap-guarded converged flag (new solves only)
            if a.opv_l2_warm:                       # mlx_lp rev 2: what the solve starts from is part of its key
                key["warm"] = (dict(src="l1_barry", key=OP.cfg_hash(l1_key(st))) if st["it"] == 0 else
                               dict(src="prev_l2", key=OP.cfg_hash(st["prev_key"])))
        return key

    def l1_key(st):
        """The same cell's L1 Barry key of this (delta, eps) chain's FIRST solve, exactly as the L1 run (numpy backend,
        --pdhg-iters, kk = barry_k x layers, the it-0 row multipliers cc0) built it."""
        a_np = argparse_ns(dict(vars(a), lp_backend="numpy", _lp_announce=False))   # rev-2 review S2: no 2nd banner
        kb = a.barry_k * len(layers)
        key = dict(v=OPV_VERSION, src=srck, site=site, data=data_sha_l1, dm=st["dmg"], eps=st["ef"] * st["dmg"],
                   k=kb, it=0, c=RG.arr_sha(np.stack([c[np.concatenate([di, gi])] for c in cc0])),
                   variant="barry", C=a.lp_C, prefilter=a.lp_prefilter, tl=a.lp_time_limit)
        key.update(TE.barry_key(a_np), k=kb, pdhg=TE.pdhg_args(a_np))
        return key

    def warm_start(st):
        """(x0, y0) of an L2 solve with --opv-l2-warm 1 (None, None otherwise)."""
        if st["var"] != "l2" or not a.opv_l2_warm:
            return None, None
        if st["it"] > 0:
            return st["prev_v"], st.get("prev_y")
        p1 = os.path.join(lpdir, f"{OP.cfg_hash(l1_key(st))}.npz")
        if not os.path.exists(p1):
            fail(f"{armname}: --opv-l2-warm 1 needs the same cell's L1 Barry solution {p1} (dm={st['dmg']:g} "
                 f"eps={st['ef']:g}); run the L1 arm first with the same LP settings, or --opv-l2-warm 0")
        v1, _ = LPP.load_npz(p1)
        if v1 is None or v1.shape != (ncols,):
            fail(f"{armname}: the L1 solution {p1} is {'missing' if v1 is None else v1.shape}, expected ({ncols},)")
        return v1, None

    def request(st):
        key = lp_key(st)
        st["key"], st["path"] = key, os.path.join(lpdir, f"{OP.cfg_hash(key)}.npz")
        if os.path.exists(st["path"]):
            return
        args = dict(delta=st["dmg"], eps=st["ef"] * st["dmg"], C=a.lp_C, prefilter=a.lp_prefilter, k=st["kk"],
                    tl=a.lp_time_limit, pdhg=l2_pdhg if st["var"] == "l2" else TE.pdhg_args(a), lam=a.opv_l2_lam)
        if pool is None:
            x0, y0 = warm_start(st)
            with led.stage(f"vlp.lp_solve.{st['var']}", LM.ledger_device(a) if st["var"] != "ours" else "cpu",
                           n_cols=int(ncols), n_div=len(di), n_agree=len(gi)):
                v, info = OPP.solve_inputs(key, A, st["cc"], di, gi, args["delta"], args["eps"], args["C"],
                                           args["prefilter"], args["k"], args["tl"], scale, args["pdhg"], args["lam"],
                                           x0=x0, y0=y0, return_state=bool(st["var"] == "l2" and a.opv_l2_warm))
            LPP.save_npz(st["path"], v, info)
            return
        jd = os.path.join(lpdir, "jobs")
        ccs = np.stack([np.asarray(c, np.float64) for c in st["cc"]])
        job = dict(args, key=key, A=shared["A"], di=shared["di"], gi=shared["gi"], scale=shared["scale"],
                   cc=LPP.save_array(os.path.join(jd, f"cc_{RG.arr_sha(ccs)}.npy"), ccs))
        pool.submit(st["path"], job, dict(chain=(st["var"], st["dmg"], st["ef"]), it=st["it"]))

    def fetch(st):
        if pool is not None and pool.pending(st["path"]):
            w, res = pool.wait(st["path"])
            if res.get("mlx_imported"):
                fail("lp worker imported MLX (workers must stay numpy-only)")
            led.add(f"vlp.lp_solve.{st['var']}", float(res.get("wall_s", 0.0)), "cpu_overlapped", exposed_s=round(w, 2))
            if w > 0.5:
                led.add(f"vlp.lp_wait.{st['var']}", w, "cpu")
        v, info = LPP.load_npz(st["path"])
        if st["var"] == "l2" and a.opv_l2_warm:     # mlx_lp rev 2: the next re-solve of this chain starts here
            st["prev_v"], st["prev_y"], st["prev_key"] = v, (info or {}).pop("y_last", None), st["key"]
        return v, info

    def process(st, v, info) -> bool:
        """onpolicy_edit.step_jlp's per-iteration body after the solve; True = re-solve requested."""
        var, dmg, ef, it, cc, hist = st["var"], st["dmg"], st["ef"], st["it"], st["cc"], st["hist"]
        if v is None:
            hist.append(dict(it=it, info=info, failed=True))
            st["el"] = None
            return False
        vl = OV.split_blocks(v, sids, widths)
        el = st["el"] = {s_: e for s_, e in ((s_, build_edit(kind_of[s_][0], vl[s_], uinfo[kind_of[s_]]))
                                  for s_ in sorted(vl)) if e is not None}
        with led.stage("vlp.verify", "gpu"):
            act = site_margins(a, b, fit, pv, bid_all[pv], site, el) - vbase
        pred = OP.joint_pred(cc, A, vl, sids, vi)
        vm = vdiv & (np.abs(pred) >= 0.25 * dmg)
        rec = dict(it=it, info=info, nnz_per_layer={str(l): int(np.count_nonzero(vl[l])) for l in vl})
        # rev 5 (audit S4): per-block ||v|| and the lens-predicted push share by block kind (fork rows)
        rec["block_norm"] = {str(s_): float(np.linalg.norm(vl[s_])) for s_ in vl}
        sh = {}
        for s_ in vl:
            pk = kind_of[s_][0]
            sh[pk] = sh.get(pk, 0.0) + float(np.mean(np.abs(OP.joint_pred(cc, A, vl, sids, vi, only=s_)
                                                           [vdiv]))) if vdiv.any() else 0.0
        tot_ = sum(sh.values()) or 1.0
        rec["pred_share"] = {k_: v_ / tot_ for k_, v_ in sh.items()}
        vs_ = [s_ for s_ in el if kind_of[s_][0] == "v"]
        if vs_:
            rec["groups_per_layer"] = {str(s_): OV.v_groups(el[s_], dm["hd"]) for s_ in vs_}
            # audit S6: the (group, v_proj-input coordinate) pairs Barry's ranking selected
            rec["selected_group_coord"] = {str(s_): [[int(j) // dm["Dm"], int(j) % dm["Dm"]]
                                                     for j in np.flatnonzero(vl[s_])] for s_ in vs_}
        if it == 0:
            per = {}
            for l in sorted(el):
                with led.stage("vlp.verify_layer", "gpu"):
                    act_l = site_margins(a, b, fit, pv, bid_all[pv], site, {l: el[l]}) - vbase
                pred_l = OP.joint_pred(cc, A, vl, sids, vi, only=l)
                per[str(l)] = dict(fork=OP.accuracy(pred_l[vdiv], act_l[vdiv]),
                                   agree=OP.accuracy(pred_l[~vdiv], act_l[~vdiv]))
            it0 = dict(overall_fork=OP.accuracy(pred[vdiv], act[vdiv]),
                       overall_fork_thresholded=OP.accuracy(pred[vm], act[vm]),
                       overall_agree=OP.accuracy(pred[~vdiv], act[~vdiv]), per_layer=per)
            st["acc"] = dict(variant=var, dm=dmg, eps_frac=ef, **it0)
            print(f"OPV_JLENS_ACC {armname} {var} dm={dmg:g} overall={json.dumps(it0['overall_fork'])} "
                  f"per_layer={json.dumps({l_: p_['fork'].get('median_ratio') for l_, p_ in per.items()})}",
                  flush=True)
        st2 = (info or {}).get("stage2") or (info or {}).get("stage1") or info or {}
        conv = dict(gap=(info or {}).get("rel_gap"), remaining_angle=st2.get("conv_remaining_angle"),
                    rate=st2.get("conv_rate"), cos_drift=st2.get("cos_drift"),
                    norm_drift=st2.get("norm_drift"), converged=st2.get("converged"),
                    div_satisfied=st2.get("div_satisfied"), n_at_vmax=st2.get("n_at_vmax"),
                    stage1_div_satisfied=((info or {}).get("stage1") or {}).get("div_satisfied"),
                    iters=st2.get("iters"), solve_s=st2.get("solve_s"))
        rec["conv"] = conv
        if var == "l2" and not conv["converged"]:
            print(f"OPV_QP_CONV_WARN {armname} dm={dmg:g} it={it} L2 solve: extrapolated remaining direction "
                  f"change {conv['remaining_angle']} rad > {OV.CONV_MAX_ANGLE} (rate {conv['rate']}) at "
                  f"{conv['iters']} iterations (gap {conv['gap']}: report only)", flush=True)
        if vm.sum() < 10:
            rec["verify"] = dict(n_valid=int(vm.sum()), skipped=True)
            hist.append(rec)
            print(f"OPV_VERIFY {armname} {var} dm={dmg:g} eps={ef:g}xdm it={it} skipped (n_valid "
                  f"{int(vm.sum())} < 10) {json.dumps(conv)}", flush=True)
            return False
        ones = np.ones(int(vm.sum()))
        rho, sinfo = K.secant_update(ones, pred[vm], act[vm], min_pred=0.25 * dmg)
        rec["verify"] = sinfo
        hist.append(rec)
        ok = sinfo["corr"] is not None and sinfo["corr"] >= 0.5 and abs(sinfo["median_ratio"] - 1) < 0.25
        gap = conv["gap"]
        print(f"OPV_VERIFY {armname} {var} dm={dmg:g} eps={ef:g}xdm it={it} "
              f"median_ratio={sinfo['median_ratio']:.3f} corr={sinfo['corr']} ok={ok} "
              f"n_at_vmax={st2.get('n_at_vmax')} iters={st2.get('iters')} nnz={rec['nnz_per_layer']} "
              f"stage1_n_at_vmax={((info or {}).get('stage1') or {}).get('n_at_vmax')} "
              f"gap={gap} remaining_angle={conv['remaining_angle']} converged={conv['converged']} "
              f"div_satisfied={st2.get('div_satisfied')} solve_s={st2.get('solve_s')}", flush=True)
        if ok or it == a.op_jlp_resolve:
            return False
        vp = vi[vm]
        rest = np.setdiff1d(fork_ext, vp)
        for c in cc:                    # E3's secant, as onpolicy_edit.step_jlp (per position, all layers)
            c[vp] = c[vp] * rho
            c[rest] = c[rest] * float(np.clip(sinfo["median_ratio"], 0.1, 3.0))
        st["it"] = it + 1
        return True

    try:
        for st in states:
            request(st)
        active = list(states)
        while active:
            nxt = []
            for st in active:
                v, info = fetch(st)
                if process(st, v, info):
                    request(st)
                    nxt.append(st)
            active = nxt
        if pool is not None:
            ps = pool.close()
            print(f"OPV_LP_OVERLAP {armname} workers={nw} jobs={ps['jobs']} worker_s={ps['worker_s']} "
                  f"exposed_s={ps['exposed_s']} overlapped_s={ps['overlapped_s']}", flush=True)
    except BaseException:
        # rev-7 review S2: do not wait for every queued solve before exiting (finished ones are cached and resume)
        if pool is not None:
            pool.ex.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if pool is not None and os.path.isdir(os.path.join(lpdir, "jobs")):
            for f_ in os.listdir(os.path.join(lpdir, "jobs")):
                if f_.endswith(".npy") or f_.endswith(".result.json") or f_.startswith("job_"):
                    try:
                        os.remove(os.path.join(lpdir, "jobs", f_))
                    except OSError:
                        pass
    out_rows, chains, acc_tab = [], [], []
    for st in states:
        var, dmg, ef, kk, hist, el = st["var"], st["dmg"], st["ef"], st["kk"], st["hist"], st["el"]
        if st["acc"] is not None:
            acc_tab.append(st["acc"])
        chains.append(dict(variant=var, delta_margin=dmg, eps_frac=ef, history=hist,
                           solve_s=round(sum(TE.lp_solve_s(h_.get("info") or {}) or
                                             float((h_.get("info") or {}).get("solve_s") or 0.0)
                                             for h_ in hist), 2)))
        if not el:
            continue
        for sc in _floats(a.op_jlp_scales):
            out_rows.append(dict(name=f"{srck}{site}lp{'' if tag == 'full' else tag}"
                                      f"{dict(barry='', l2='q').get(var, 'o')}_d{dmg:g}_e{ef:g}_x{sc:g}",
                                 arm=armname, key=site, variant=f"{site}lp_{var}", lam=None, k=kk,
                                 strength=sc, delta_margin=dmg, eps_frac=ef, layers=sorted(el),
                                 edits={l: el[l] for l in sorted(el)}))
    del A
    with led.stage("vlp.screen_val", "gpu", n_configs=len(out_rows)):
        sinfo_ = screen_site(a, b, dst, led, out_rows, val, f"vlp_{site}_{srck}_{tag}_{pen}",
                             a.op_screen_items if srck == "op" else a.screen_items)
    tf_fn = make_tf_fn(a, b, test)
    # review S6: 5000 per arm seed (controls draw seed0 + 1009 k + layer, k < 3, layer < 28: < 2,046 apart), so no
    # two arms (nor onpolicy_edit's, which use 800 + 50 x 0..4) ever share a draw at any layer
    seed0 = dst.cfg["random_seed"] + 800 + 5000 * arm_seed(srck, site, tag, pen)
    if out_rows:
        # shared_random: no per-pick controls in shared mode, so no control calibration rows either
        with RoutedGen(site, b, None if TE.SR.is_shared(a) else calib_rows(a, b, val, a.opv_calib_items)):
            res = RE.arm_block(dst, src, b, led, out_rows, [armname], seed0, tf_fn)
    else:
        res = {armname: dict(finalists=[], selection=dict(reason="no LP solution"), val=[], pick=None, test=None)}
    gonogo = l2_gonogo(a, dst, chains) if pen == "l2" else None
    return dict(arm=armname, source=srck, site=site, penalty=pen, band_tag=tag, jlens=jinfo, band=band, l2_gonogo=gonogo,
                offset_check_pass=passed, blocks=[[kd, l, s_] for kd, l, s_ in blocks], widths=widths,
                dropped_by_offset_check=dropped, keep_band=bool(a.opv_keep_band), layers=layers, dims=dm,
                u_choice=("V: u_g = normalise(sum_{h in g} W_o,h^T u_l); down / o: u = u_l; u_l = think_edit DIM at "
                          "change positions"),
                u_stats=ustat, n_cols=ncols, budget=bud, n_lp_div=int(len(dpos)),
                n_lp_agree=int(len(gpos)), n_verify=int(len(pv)), n_extracted=int(len(ext)), chains=chains,
                jlens_accuracy=acc_tab, screen=[RE.row_public(x) for x in out_rows], screen_info=sinfo_,
                settings_match=sm, seed0=seed0, fw=RE.fw_of(a, b), z_fw=zfw(a, b), caps_site=cap_site, arms=res,
                solver=solver_of(a, pen))


def solver_of(a, pen: str) -> dict:
    """mlx_lp rev 2 (user, 2026-12-03): which PDHG solver produced this arm's LP / QP solves (the report's column).
    Result files written before mlx_lp have no field: numpy on the CPU, --pdhg-iters, cold start."""
    be = LM.backend_of(a)
    return dict(backend=be, device="gpu" if be == "mlx" else "cpu", penalty=pen,
                iters=(a.opv_l2_iters or a.pdhg_iters) if pen == "l2" else a.pdhg_iters,
                omega=(a.opv_l2_omega or a.pdhg_omega) if pen == "l2" else a.pdhg_omega,
                warm=("l1_barry+prev_l2" if (pen == "l2" and a.opv_l2_warm) else None))


def solver_label(j: dict) -> str:
    s_ = j.get("solver")
    if not s_:
        return "numpy/cpu (pre-mlx_lp)"
    return (f"{s_['backend']}/{s_['device']} {s_['iters']} it" + (f" omega={s_['omega']:g}" if s_.get("omega") not in
                                                                  (None, 100.0) else "")
            + (f" warm={s_['warm']}" if s_.get("warm") else ""))


CLEARLY_UNCONVERGED_ANGLE = 0.2       # rad (cos < ~0.98 still to go; the estimate under-reads early): a hard no-go


def gap_bad(conv: dict) -> bool:
    """mlx_lp rev 3 (audit S1): a solve whose relative primal-dual gap exceeds te_opv.CONV_MAX_GAP (0.1) is a no-go
    too, whatever the angle estimate says (a stalled iterate reads as converged; its gap does not)."""
    g = conv.get("gap")
    return g is not None and not (np.isfinite(g) and g <= OV.CONV_MAX_GAP)


def l2_gonogo(a, dst, chains) -> dict:
    """rev 6 (audit 'Rev 5 verification' M1b): the L2 arm's go / no-go against the MATCHING L1 cell (same site,
    source, band; its result json in the same out-root, e.g. the smoke's vdown L1). Reported, not an automatic gate.
    Per (delta, eps_frac): the L2 share of div margins met at the FIRST solve (history[0], the same unscaled margins
    as L1's stage 1; rev-6 review must-fix 1) must be >= L1 stage 1's (Barry variant; both box-limited, so n_at_vmax
    is shown). The convergence flag is reported for every solve of the chain; only a clearly unconverged solve (not
    converged and the extrapolated remaining angle > CLEARLY_UNCONVERGED_ANGLE or unknown) is a no-go. Missing L1
    reference -> go = None (UNDETERMINED, not a go; review must-fix 2)."""
    a1 = dict(vars(a), opv_penalty="l1")
    p1 = dst.p(f"{result_name(argparse_ns(a1))}{getattr(dst, 'sfx', '')}.json")
    return gonogo_from(json.load(open(p1)).get("chains", []) if os.path.exists(p1) else None, chains,
                       result_name(a))


def gonogo_from(l1_chains, l2_chains, name: str = "") -> dict:
    l1 = {}
    for c in (l1_chains or []):
        if c.get("variant", "barry") != "barry":                    # review S3: Barry's stage 1 only
            continue
        h0 = (c.get("history") or [{}])[0]
        l1[(c["delta_margin"], c.get("eps_frac"))] = ((h0.get("info") or {}).get("stage1") or {}).get("div_satisfied")
    per, oks = {}, []
    for c in l2_chains:
        hs = c.get("history") or [{}]
        cv0 = hs[0].get("conv") or {}
        ref = l1.get((c["delta_margin"], c.get("eps_frac")))
        margins_ok = None if ref is None or cv0.get("div_satisfied") is None else cv0["div_satisfied"] >= ref - 1e-9
        clearly = [bool(((not (h.get("conv") or {}).get("converged")) and
                         ((h.get("conv") or {}).get("remaining_angle") is None or
                          h["conv"]["remaining_angle"] > CLEARLY_UNCONVERGED_ANGLE))
                        or gap_bad(h.get("conv") or {})) for h in hs if h.get("conv")]
        last = hs[-1].get("conv") or {}
        if margins_ok is None:
            ok_ = None
        else:
            ok_ = bool(margins_ok and not any(clearly))
        oks.append(ok_)
        per[f"{c['delta_margin']:g}/{c.get('eps_frac')}"] = dict(
            l2_div_first=cv0.get("div_satisfied"), l1_stage1_div=ref, n_at_vmax=cv0.get("n_at_vmax"),
            converged=[(h.get("conv") or {}).get("converged") for h in hs], remaining_angle=last.get("remaining_angle"),
            clearly_unconverged=any(clearly), ok=ok_)
    go = False if any(o is False for o in oks) else (None if (not oks or any(o is None for o in oks)) else True)
    out = dict(go=go, l1_available=bool(l1), per_delta=per)
    print(f"OPV_L2_GONOGO {name} go={'UNDETERMINED' if go is None else go} l1_available={bool(l1)} {json.dumps(per)}",
          flush=True)
    return out


def argparse_ns(d: dict):
    import argparse
    return argparse.Namespace(**d)


# ---------------------------------------------------------------------------------------------------- gpu_check
def step_gpu_check(a, src, cctx, dst, b, led) -> dict:
    """Numbers only (no prompt / answer text). Required: c1 parity (zero V / o edit bit-exact, z capture leaves the
    forward bit-exact), c2 generation (zero edit token-identical; generation-phase emulation == teacher forcing), c3
    predicted vs actual attention push, c5 memory. Reported: c4 weight-edit vs tap form (bf16), timings."""
    import mlx.core as mx
    import resource
    from steering.backends.base import SamplingConfig
    from steering.backends import mlx_backend as MB
    nl = b.num_layers
    rng = np.random.default_rng(0)
    res, ok = {}, True
    fw = RE.fw_of(a, b)
    band = TE._ints(a.jlens_band) or K.jlens_band(nl)
    l1, l2 = band[0], band[-1]
    for l in band:
        TM.check_attn(b, l)
    dm = TM.dims(b, l1)
    G, hd, Dm, H = dm["n_kv"], dm["hd"], dm["Dm"], dm["n_heads"]
    val = TE.Split(cctx, "val")
    rows = [val.rows[q] for q in range(min(a.gc_rows, len(val.rows)))]
    want = {q: np.arange(rows[q].n) for q in range(len(rows))}
    slot, n = {}, 0
    for q in range(len(rows)):
        for j in range(rows[q].n):
            slot[(q, j)] = n
            n += 1

    def st(site=None, edits=None):
        return np.array(TM.last_states(b, rows, want, slot, n, site, edits, 1.0, fw).astype(mx.float32))

    def rv(shape, s=1.0):
        return (rng.normal(size=shape) * s).astype(np.float32)
    # ---- c1: zero edits bit-exact; z capture does not perturb the forward
    base = st()
    zv = {l1: dict(kind="factors", U=np.zeros((G * hd, 2), np.float32), V=rv((Dm, 2))),
          l2: dict(kind="dense", W=np.zeros((G * hd, Dm), np.float32))}
    zo = {l1: OM.lp_edit(np.zeros(dm["D"], np.float32), rv(dm["o_in"]))}
    zero_v = bool(np.array_equal(base, st("v", zv)))
    zero_o = bool(np.array_equal(base, st("o", zo)))
    hb0 = RM.capture_bits(b, rows, want, slot, n, h_layers=[l1, l2], stop_at=l2, fw=fw)
    zz = TM.capture_z(b, rows, want, slot, n, [l1, l2], coef=None, fw=zfw(a, b))
    hb1 = RM.capture_bits(b, rows, want, slot, n, h_layers=[l1, l2], stop_at=l2, fw=fw)
    cap_ok = bool(all(np.array_equal(hb0[k], hb1[k]) for k in hb0)) and all(np.isfinite(zz[k]).all() for k in zz)
    base2 = st()
    cap_ok &= bool(np.array_equal(base, base2))          # no capture / site state survives the capture pass
    res["c1"] = dict(zero_v_bit_exact=zero_v, zero_o_bit_exact=zero_o, capture_leaves_states=cap_ok, n_pos=n,
                     layers=[l1, l2])
    ok &= zero_v and zero_o and cap_ok
    print(f"OP_GPU c1 {json.dumps(res['c1'])}", flush=True)
    # ---- c3: predicted (captured z, s >= start) vs actual attention-output push of a rank-1-per-group V edit at l2
    # (bf16 model); the edit is scaled so that its predicted push is ~20% of the attention output (above bf16 noise)
    Wo = TM.wo_f32(b, l2)
    Ug = rng.normal(size=(G, hd))
    Ug = (Ug / np.linalg.norm(Ug, axis=1, keepdims=True)).astype(np.float32)

    def attn_out(edits):
        return TM.attn_out(b, rows, want, slot, n, l2, "v", edits, 1.0, fw)
    o0 = attn_out(None)
    zl = zz[f"z{l2}"].reshape(n, H, Dm)
    vb0 = rv(G * Dm)
    p0 = OV.pred_push(zl, RG.dense_of(OV.v_edit(vb0, Ug)), Wo, G)
    fac = 0.2 * np.linalg.norm(o0) / max(np.linalg.norm(p0), 1e-30)
    e = OV.v_edit((vb0 * fac).astype(np.float32), Ug)
    pred = OV.pred_push(zl, RG.dense_of(e), Wo, G)
    act = (attn_out({l2: e}) - o0).astype(np.float64)
    rel = float(np.linalg.norm(pred - act) / max(np.linalg.norm(act), 1e-30))
    corr = K.pearson(pred.ravel(), act.ravel())
    push_ok = rel <= a.gc_push_max
    res["c3"] = dict(rel_err=round(rel, 5), pearson=corr, push_rel_to_attn=float(np.linalg.norm(act) /
                                                                                 max(np.linalg.norm(o0), 1e-30)),
                     max_allowed=a.gc_push_max, ok=bool(push_ok))
    # c3b (review should-fix 9): the LP-row path on the real model: per-head lens coefficients (identity lens: the
    # arithmetic, not the lens, is checked) combined ON DEVICE into bf16 rows R_g; R . v vs the lens margin of the
    # actual push of the edit with u_g = head_dirs(u)
    D_ = dm["D"]
    u_ = rng.normal(size=D_)
    u_ /= np.linalg.norm(u_)
    Ugd, dHd, _ = OV.head_dirs(Wo, u_, H, G, hd)
    hb_ = RM.capture_bits(b, rows, want, slot, n, h_layers=[l2], stop_at=l2, fw=fw)
    Hl = mx.array(RG.bits_f32(hb_[f"h{l2}"]))
    Jid = mx.array(np.eye(D_, dtype=np.float32))
    ai_ = np.resize(np.asarray(val.sel["target"]), n)                 # real token ids (any pair works)
    bi_ = np.resize(np.asarray(val.sel["top2"]), n)
    cdir = TM.lens_coef_dirs(b.lm, Jid, Hl, dHd, ai_, bi_, "Jh")
    Rb = TM.capture_z(b, rows, want, slot, n, [l2], coef={l2: cdir.astype(np.float32)}, fw=zfw(a, b))[f"z{l2}"]
    e3 = OV.v_edit((vb0 * fac).astype(np.float32), Ugd)
    act3 = TM.attn_out(b, rows, want, slot, n, l2, "v", {l2: e3}, 1.0, fw) - o0
    lens_act = np.array(M.lens_margin_change(b.lm, Jid, Hl, mx.array(act3.astype(np.float32)), ai_, bi_, "Jh"),
                        np.float64)
    pr3 = RG.bits_f32(Rb).astype(np.float64) @ (vb0 * fac).astype(np.float64)
    rel3 = float(np.linalg.norm(pr3 - lens_act) / max(np.linalg.norm(lens_act), 1e-30))
    res["c3"].update(lp_rows_rel_err=round(rel3, 5), lp_rows_pearson=K.pearson(pr3, lens_act))
    push_ok = push_ok and rel3 <= a.gc_push_max
    res["c3"]["ok"] = bool(push_ok)
    ok &= push_ok
    print(f"OP_GPU c3 {json.dumps(res['c3'])}", flush=True)
    del zz
    # ---- c4 (reported): weight-edit form vs tap form on rows edited from position 0 (bf16 rounding differs)
    rows0 = [M.TFRow(r.seq[:r.start + r.n + 1], 0, r.start + r.n) for r in rows]
    w0 = {q: np.arange(rows0[q].n) for q in range(len(rows0))}
    s0, n0 = {}, 0
    for q in range(len(rows0)):
        for j in range(rows0[q].n):
            s0[(q, j)] = n0
            n0 += 1
    tap = np.array(TM.last_states(b, rows0, w0, s0, n0, "v", {l2: e}, 1.0, fw).astype(mx.float32))
    with TM.WeightEdit(b, l2, e, 1.0):
        wt = np.array(RM.last_states(b, rows0, w0, s0, n0, fw=fw).astype(mx.float32))
    b0 = np.array(RM.last_states(b, rows0, w0, s0, n0, fw=fw).astype(mx.float32))
    res["c4"] = dict(weight_vs_tap_rel=float(np.linalg.norm(wt - tap) / max(np.linalg.norm(tap - b0), 1e-30)),
                     note="bf16: the weight form rounds W + dW once; the tap form adds the rounded push")
    print(f"OP_GPU c4 {json.dumps(res['c4'])}", flush=True)
    # ---- c2: generation (zero edit token-identical; the V edit moves tokens) and the generation-phase emulation
    gids = list(dst.splits["val"][:a.gc_gen_rows])
    cv = TS.convs(dst, gids, thinking_on=False)
    smp = SamplingConfig(max_new_tokens=a.gc_gen_tokens, seed=0, temperature=0.0, top_p=1.0, top_k=0)

    def gen(edits, site_="v"):
        row = dict(edits=edits or {}, strength=1.0)
        provs, sts = TM.steering_for(site_, row) if edits else ({}, None)
        with TM.Installed(b, site_, provs):
            with TS.prompt_mode(b, False, dst.off_prefill):
                return [list(o.token_ids) for o in b.generate(cv, smp, steering=sts, row_keys=gids,
                                                              show_progress=False)]
    g0 = gen(None)
    gz = gen({l2: dict(kind="factors", U=np.zeros((G * hd, 1), np.float32), V=np.ones((Dm, 1), np.float32))})
    big = dict(e, V=(np.asarray(e["V"]) * 2.0).astype(np.float32))          # 2x the c3 edit (~40% push)
    gb = gen({l2: big})
    # c2b (review should-fix 3): the REAL generation path with a nonzero V edit (batch of several prompts, left
    # padding, the backend's own chunk / final / decode tagging, off_prefill): teacher-forcing prompt + generated
    # tokens with the same edit (positions >= start = last prompt token) must reproduce the greedy tokens
    with TS.prompt_mode(b, False, dst.off_prefill):
        ptoks = [list(b.chat_tokens(c)) for c in cv]

    def reproduce(gens, edits, site_="v"):
        rr = [M.TFRow(p_ + g_, len(p_) - 1, len(g_)) for p_, g_ in zip(ptoks, gens) if len(g_) > 0]
        if not rr:
            return None, 0
        w_, s_, n_ = {}, {}, 0
        for q_, r_ in enumerate(rr):
            w_[q_] = np.arange(r_.n)
            for j in range(r_.n):
                s_[(q_, j)] = n_
                n_ += 1
        Hs = TM.last_states(b, rr, w_, s_, n_, site_, edits, 1.0, fw)
        t1 = M.head_stats(b.lm, Hs, np.zeros(n_, np.int64))["top1"]
        tgt = np.concatenate([np.asarray(r_.seq[r_.start + 1:r_.start + 1 + r_.n]) for r_ in rr])
        return float(np.mean(t1 == tgt)), n_
    gen_agree, gen_n = reproduce(gb, {l2: big})
    floor_agree, _ = reproduce(g0, None)
    # c2c (rev 5, audit S3): the V + MLP row on the real generation path: a rank-1 down_proj edit at l2 (its layer-
    # output RidgeDelta + tap also carries the V site's positions) together with the V edit, scaled to ~20% of the
    # attention output like the V edit
    Fd = int(b.layers[l2].mlp.down_proj.weight.shape[1])
    ab_ = RM.capture_bits(b, rows, want, slot, n, a_layers=[l2], stop_at=l2, fw=fw)[f"a{l2}"]
    ud = rng.normal(size=dm["D"]).astype(np.float32)
    ud /= np.linalg.norm(ud)
    vd0 = rng.normal(size=Fd)
    sd = 0.2 * float(np.mean(np.linalg.norm(o0, axis=1))) / max(float(np.mean(np.abs(RG.bits_f32(ab_) @ vd0))), 1e-30)
    dn = OM.lp_edit(ud, (vd0 * sd).astype(np.float32))
    vdn = {l2: dn, TM.SID_V + l2: big}
    gvd = gen(vdn, "vdown")
    vd_agree, vd_n = reproduce(gvd, vdn, "vdown")
    # c6 (review rev 4+5 nit): the random-control calibration path on the real model (the smoke is screen-only, so it
    # never runs there): a V control at l2 calibrated to the pick's push; re-measured ratio must be ~1 (bf16)
    rho6 = OV.random_dir(dm["D"], 7)
    raw6 = {l2: OV.random_v_like(big, Wo, H, G, hd, 7, rho=rho6)}
    cal6, ci6 = TM.calibrate_layers(b, rows, want, slot, n, "v", {l2: big}, raw6, fw)
    o0_6 = TM.attn_out(b, rows, want, slot, n, l2, fw=fw).astype(np.float64)
    r6 = TM.layer_push(b, rows, want, slot, n, l2, "v", cal6[l2], o0_6, fw) / max(ci6[str(l2)]["pick"], 1e-30)
    res["c6"] = dict(calibrated_push_ratio=round(float(r6), 4), raw_factor=ci6[str(l2)]["factor"],
                     ok=bool(abs(r6 - 1) < 0.05))
    ok &= res["c6"]["ok"]
    print(f"OP_GPU c6 {json.dumps(res['c6'])}", flush=True)
    # phase emulation on teacher-forced rows: prefill seq[:start] (phase chunk), the last prompt column (final),
    # then one decode step per answer token (decode), GenEdit carrier -> vs the teacher-forced masked path. The
    # teacher-forced references are computed FIRST (TM.last_states installs / uninstalls its own site edit).
    agree, tot, d_tf, d_edit = 0, 0, [], []
    from mlx_vlm.models.cache import make_prompt_cache
    for q, r in enumerate(rows[:2]):
        tw = {0: np.arange(r.n)}
        tsl = {(0, j): j for j in range(r.n)}
        tf_h = np.array(TM.last_states(b, [r], tw, tsl, r.n, "v", {l2: big}, 1.0, fw).astype(mx.float32))
        tf0_h = np.array(TM.last_states(b, [r], tw, tsl, r.n, "v", None, 1.0, fw).astype(mx.float32))
        tf_top = M.head_stats(b.lm, mx.array(tf_h), np.zeros(r.n, np.int64))["top1"]
        emu = []
        with TM.Installed(b, "v", TM.providers("v", {l2: big}, 1.0)):
            b._clear_controls()
            b._control(l2).intervention = M.GenEdit(provider=TM.Carrier(), positions="generated")
            cache = make_prompt_cache(b.lm)
            hs_ = {}
            b._control(nl - 1).capture = {"store": hs_, "idx": nl - 1, "stop": False}
            seq = list(r.seq)
            try:
                for ph, s_, e_ in ([("chunk", 0, r.start), ("final", r.start, r.start + 1)] +
                                   [("decode", t, t + 1) for t in range(r.start + 1, r.start + r.n)]):
                    if e_ <= s_:
                        continue
                    MB._CURRENT_PHASE = ph
                    b.lm(mx.array([seq[s_:e_]]), cache=cache)
                    if ph != "chunk":
                        emu.append(np.array(hs_[nl - 1][0, -1].astype(mx.float32)))
            finally:
                MB._CURRENT_PHASE = None
                b._clear_controls()
        emu = np.stack(emu)
        em_top = M.head_stats(b.lm, mx.array(emu), np.zeros(len(emu), np.int64))["top1"]
        agree += int(np.sum(em_top == tf_top[:len(em_top)]))
        tot += len(em_top)
        d_tf.append(float(np.mean(np.linalg.norm(emu - tf_h[:len(emu)], axis=1))))
        d_edit.append(float(np.mean(np.linalg.norm(tf_h - tf0_h, axis=1))))
    ph_agree = agree / max(1, tot)
    closer = bool(np.mean(d_tf) < 0.5 * np.mean(d_edit))     # the emulation carries the edit at the same positions
    res["c2"] = dict(zero_identical=g0 == gz, v_edit_differs=gb != g0, rows=len(gids), gen_tf_agree_v_edit=gen_agree,
                     gen_tf_agree_unedited=floor_agree, gen_tf_positions=gen_n, gen_min_agree=a.gc_gen_min_agree,
                     prompt_lengths=sorted(len(p_) for p_ in ptoks), phase_emulation_top1_agree=
                     round(ph_agree, 4), phase_positions=tot, min_agree=a.gc_phase_min_agree,
                     emu_vs_tf_state_dist=round(float(np.mean(d_tf)), 4),
                     edit_state_dist=round(float(np.mean(d_edit)), 4), emu_closer_to_edited_tf=closer)
    # audit S2: relative to the unedited floor (bf16 batch-shape noise can put even the floor under 0.95)
    thr = a.gc_gen_min_agree if floor_agree is None else min(a.gc_gen_min_agree, floor_agree - 0.02)
    res["c2"]["gen_threshold"] = thr
    gen_ok = gen_agree is not None and gen_agree >= thr
    vd_ok = vd_agree is not None and vd_agree >= thr
    res["c2"].update(gen_ok=bool(gen_ok), vdown_gen_tf_agree=vd_agree, vdown_gen_tf_positions=vd_n,
                     vdown_differs=gvd != g0, vdown_ok=bool(vd_ok))
    gen_ok = gen_ok and vd_ok
    ok &= (g0 == gz) and ph_agree >= a.gc_phase_min_agree and closer and gen_ok
    print(f"OP_GPU c2 {json.dumps(res['c2'])}", flush=True)
    # ---- c5: memory probe: a real z capture on the longest fit rows at every band layer (MLX peak) + the host
    # replay of the largest budgeted LP allocation (key bits, joint rows, 201 PDHG iterations), model loaded
    fit = TE.Split(cctx, "fit")
    order = sorted(range(len(fit.rows)), key=lambda q: -len(fit.rows[q].seq))[:a.gc_items]
    frows = [fit.rows[q] for q in order]
    fwant = {q: np.arange(max(0, frows[q].n - 8), frows[q].n) for q in range(len(frows))}   # the last 8 answer
    # positions per row: the full rows run (the GPU transient of the explicit attention is what is measured), only a
    # few positions' LP rows come back to the host
    fslot, fn = {}, 0
    for q in range(len(frows)):
        for j in fwant[q]:
            fslot[(q, int(j))] = fn
            fn += 1
    t0 = time.time()
    coef = {l: rng.normal(size=(fn, H)).astype(np.float32) for l in band}
    TM.capture_z(b, frows, fwant, fslot, fn, band, coef=coef, fw=zfw(a, b))
    zs = time.time() - t0
    F = G * Dm
    nc = F * len(band)

    def sizes(md, ma, vi):
        return md, ma, md + ma + 32 * vi

    def replay(gb):
        bud = OV.fit_budget(sizes, (a.op_jlp_max_div, a.op_jlp_max_agree, a.op_jlp_verify_items), nc, ["barry"],
                            gb, a.opv_min_rows, a.opv_min_verify_items)
        n_ext = bud["n_ext"]
        Ab = [((rng.standard_normal((n_ext, F)) * 0.05).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
              for _ in band]
        ccp = [np.ones(n_ext) for _ in band]
        di_ = np.arange(bud["n_div"])
        gi_ = np.arange(bud["n_div"], bud["n_div"] + bud["n_agree"])
        Ad = OP.joint_rows(ccp, Ab, di_, np.float32)
        Ag = OP.joint_rows(ccp, Ab, gi_, np.float32)
        t0 = time.time()
        K.pdhg(Ad, Ag, 1.0, 1.0, a.lp_C, iters=201, tol=0.0,       # ends with the float64 Ad @ vb (audit S4)
               backend=LM.backend_of(a))                          # mlx_lp: time the backend the stage uses
        dt = time.time() - t0
        del Ad, Ag, Ab
        r_ = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
        return dict(budget=bud, pdhg_wall_s=round(dt, 1), est_full_solve_s=round(dt / 201 * a.pdhg_iters, 1),
                    rss_peak_gb_after=round(r_, 2))
    rp = replay(a.opv_host_gb)
    bud, dt = rp["budget"], rp["pdhg_wall_s"]
    # audit S4 / decision 3: the candidate 4.5 GB budget measured too (report only; ru_maxrss is monotone, so its
    # 'after' value is the peak including this larger replay)
    rp45 = replay(4.5) if a.opv_host_gb < 4.5 else None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    mlx_peak = (b.peak_memory_mb() / 1024.0) if hasattr(b, "peak_memory_mb") and b.peak_memory_mb() else None
    rss_default = rp["rss_peak_gb_after"]
    res["c5"] = dict(z_capture_rows=len(frows), z_capture_positions=fn, z_capture_layers=len(band),
                     z_capture_s=round(zs, 1), budget=bud, cols=nc, iters=201, pdhg_wall_s=dt,
                     est_full_solve_s=rp["est_full_solve_s"], rss_peak_gb=round(rss, 2),
                     rss_peak_gb_at_default_budget=rss_default, candidate_4p5gb=rp45,
                     mlx_peak_gb=None if mlx_peak is None else round(mlx_peak, 2),
                     note="mem_ok gates the DEFAULT budget's peak; candidate_4p5gb is report-only (decision 3); the "
                          "queue also gates on memguard's footprint")
    peak = max(x for x in (rss_default, mlx_peak or 0.0))
    res["c5"]["mem_ok"] = bool(peak <= a.gc_max_gb)
    ok &= res["c5"]["mem_ok"]
    print(f"OP_GPU c5 {json.dumps(res['c5'])}", flush=True)
    res["ok"] = bool(ok)
    print(f"OPV_GPU_DONE ok={ok}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------- report
def step_report(a, src, cctx, dst) -> dict:
    ope = ope_ctx(a, src)
    lines = [f"# onpolicy_v {a.model} {os.path.basename(dst.out)}", "",
             "Each arm ran test ONCE for its own val pick (rows = [base] + finalists; base unless strictly better on "
             "val). Any 'best arm' must be chosen on VAL; test is never used to choose. onpolicy_edit's joint J-lens "
             "LP arms (down_proj columns) are shown for reference (read only).", "",
             "| arm | site | data | learned layers (dropped by offset check) | LP rows div/agree (subsampled) | pick | "
             "val acc (off) | val loop / cap / mean tok | test acc (off) | test loop / cap / mean tok | R [95% CI] | "
             "beats random | random acc | settings vs jlp | comparison with jlp | LP solver |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    files = sorted(f for f in os.listdir(dst.out) if f.startswith("vlp_") and f.endswith(".json")
                   and not f.endswith(".smoke.json")) \
        if os.path.isdir(dst.out) else []
    refs = [("jlp_tf", "tf_jlp", "down"), ("jlp_op", "op_jlp", "down")]
    for f, arm, site in refs:
        p = ope.p(f"{f}.json")
        if os.path.exists(p):
            j = json.load(open(p))
            r = (j.get("arms") or {}).get(arm)
            if r:
                row = OPE.arm_row(arm, r, j.get("source"), "joint J-lens LP (onpolicy_edit, reference)")
                row.update(n_verify=j.get("n_verify"), confound="reference")
                row.update(site=site, layers=j.get("layers"), dropped=None, rows=(j.get("n_lp_div"), j.get("n_lp_agree")),
                           subsampled=False, match=None, reference=True, solver="numpy/cpu (onpolicy_edit)")
                table.append(row)
    js = {}
    for f in files:
        j = json.load(open(dst.p(f)))
        js[f[:-5]] = j
        r = (j.get("arms") or {}).get(j["arm"])
        if not r:
            continue
        row = OPE.arm_row(j["arm"], r, j["source"], f"joint J-lens LP ({j['site']})")
        ref = next((r_ for r_ in table if r_.get("reference") and r_["arm"] == f"{j['source']}_jlp"), None)
        why = []
        if ref is not None:
            if tuple(ref["rows"]) != (j["n_lp_div"], j["n_lp_agree"]):
                why.append(f"LP rows {j['n_lp_div']}/{j['n_lp_agree']} vs jlp {ref['rows'][0]}/{ref['rows'][1]}")
            if ref.get("n_verify") is not None and ref["n_verify"] != j["n_verify"]:
                why.append(f"verify positions {j['n_verify']} vs {ref['n_verify']}")
            if ref.get("layers") is not None and len(ref["layers"]) != len(j["layers"]):
                why.append(f"{len(j['layers'])} layers vs {len(ref['layers'])}")
            rfw = (json.load(open(ope.p(f"jlp_{j['source']}.json"))).get("settings") or {}) if ref else {}
            if j.get("fw") and rfw and any(rfw.get(k_) is not None and rfw.get(k_) != j["fw"].get(k_)
                                           for k_ in ("tok_budget", "max_rows", "chunk_tokens")):
                why.append("teacher-forcing batch shapes (fw)")
        row["confound"] = ("CONFOUNDED vs jlp: " + "; ".join(why)) if why else ("matched to jlp" if ref else "no jlp")
        row.update(site=j["site"], layers=j["layers"], dropped=j["dropped_by_offset_check"],
                   rows=(j["n_lp_div"], j["n_lp_agree"]), subsampled=j["budget"]["subsampled"],
                   match=(j.get("settings_match") or {}).get("matched"), reference=False, keep_band=j["keep_band"],
                   solver=solver_label(j))                    # mlx_lp rev 2: solver per arm
        table.append(row)
    for row in table:
        lines.append(f"| {row['arm']} | {row['site']} | {row['data']} | {row['layers']} ({row['dropped']}) | "
                     f"{row['rows'][0]}/{row['rows'][1]} ({row['subsampled']}) | {row['pick']} | "
                     f"{OPE._f(row['val_acc'])} ({OPE._f(row['val_off'])}) | {OPE._f(row['val_loop'])} / "
                     f"{OPE._f(row['val_cap'])} / {OPE._f(row['val_tok'], 0)} | {OPE._f(row['test_acc'])} "
                     f"({OPE._f(row['test_off'])}) | {OPE._f(row['test_loop'])} / {OPE._f(row['test_cap'])} / "
                     f"{OPE._f(row['test_tok'], 0)} | {OPE._f(row['R'])} [{OPE._f(row['R_lo'])}, {OPE._f(row['R_hi'])}] "
                     f"| {row['beats_random']}{TE.SR.tag(row)} | {', '.join(OPE._f(x) for x in row['random_acc']) or '-'} | "
                     f"{'reference' if row['reference'] else ('MATCHED' if row['match'] else ('MISMATCHED' if row['match'] is False else 'n/a'))} | "
                     f"{row.get('confound', '-')} | {row.get('solver', '-')} |")
    lines += TE.SR.md_note(table)                 # shared_random: label + caveats under the table
    best = sorted([r for r in table if not r["reference"] and not str(r["pick"]).startswith("no edit")
                   and r["val_acc"] is not None], key=lambda r: (-r["val_acc"], r["arm"]))
    lines += ["", "Best onpolicy_v arm chosen on VAL (test not consulted): " +
              (f"{best[0]['arm']} ({best[0]['pick']}, val {OPE._f(best[0]['val_acc'])})" if best else
               "none (no arm picked an edit)")]
    lines += ["", "## J-lens accuracy (verification BEFORE re-solve; realised vs predicted margin change at fork / "
              "change positions)", "", "| arm | variant | delta | overall pearson | overall median ratio | overall slope "
              "| per layer median ratio (pearson) |", "|---|---|---|---|---|---|---|"]
    acc = []
    for name, j in list(js.items()) + [(f, json.load(open(ope.p(f"{f}.json")))) for f, _, _ in refs
                                        if os.path.exists(ope.p(f"{f}.json"))]:
        for x in j.get("jlens_accuracy", []):
            o = x["overall_fork"]
            per = ", ".join(f"L{l}: {OPE._f(p['fork'].get('median_ratio'), 2)} ({OPE._f(p['fork'].get('pearson'), 2)})"
                            for l, p in sorted(x["per_layer"].items(), key=lambda kv: int(kv[0])))
            acc.append(dict(arm=j["arm"], variant=x["variant"], dm=x["dm"], overall=o))
            lines.append(f"| {j['arm']} | {x['variant']} | {x['dm']:g} | {OPE._f(o.get('pearson'))} | "
                         f"{OPE._f(o.get('median_ratio'))} | {OPE._f(o.get('slope'))} | {per or '-'} |")
    lines += ["", "## Bands and memory", "", "| arm | band | offset-check pass | learned | keep-band | columns | budget "
              "(est GB / GB) | caps div/agree/verify |", "|---|---|---|---|---|---|---|---|"]
    for name, j in js.items():
        bd = j["budget"]
        lines.append(f"| {j['arm']} | {j['band']} | {j['offset_check_pass']} | {j['layers']} | {j['keep_band']} | "
                     f"{j['n_cols']} | {bd['est_gb']} / {bd['budget_gb']} | {bd['max_div']}/{bd['max_agree']}/"
                     f"{bd['verify_items']} |")
    # ---- rev 4: the matched 4 x 2 ablation at the ablation band (site x penalty), one table per data source
    abl = {}
    for j in js.values():
        if j.get("band_tag") == a.opv_ablation_tag:
            abl[(j["source"], j["site"], j.get("penalty", "l1"))] = j
    names = [("down", "MLP (down_proj; = jlp)"), ("v", "V"), ("vdown", "V + MLP (one LP)"), ("o", "o_proj (control)")]
    ab_out = {}
    for srck in SRCS:
        if not any(k_[0] == srck for k_ in abl):
            continue
        lines += ["", f"## Ablation at band {a.opv_ablation_tag}, data {srck}: site x penalty (val acc / test acc / "
                  "test - mean random [95% CI], beats every random)", "", "| site | L1 (sparse, Barry k = 8 per layer) | "
                  "L2 (dense, squared norm) |", "|---|---|---|"]
        ref = abl.get((srck, "down", "l1"))

        def cell(j):
            if j is None:
                return "not run"
            r = (j.get("arms") or {}).get(j["arm"]) or {}
            row = OPE.arm_row(j["arm"], r, j["source"], "")
            vm = (((r.get("test") or {}).get("vs_random") or {}).get("vs_mean") or {})
            why = []
            if ref is not None and j is not ref:
                if (j["n_lp_div"], j["n_lp_agree"]) != (ref["n_lp_div"], ref["n_lp_agree"]):
                    why.append("LP rows")
                if j["n_verify"] != ref["n_verify"]:
                    why.append("verify items")
                if j["layers"] != ref["layers"]:
                    why.append("layers")
                if j.get("fw") != ref.get("fw"):
                    why.append("fw (batch shapes)")
            ab_out[f"{srck}|{j['site']}|{j.get('penalty', 'l1')}"] = dict(row, vs_mean=vm, confound=why,
                                                                         solver=solver_label(j))
            pick = "" if not str(row["pick"]).startswith("no edit") else " (no edit picked)"
            # rev 5 (audit S4): density / parameter count of the val pick's chain, and V + MLP's split
            pk = r.get("pick") or {}
            ch = next((c for c in j.get("chains", []) if c["delta_margin"] == pk.get("delta_margin")
                       and c["eps_frac"] == pk.get("eps_frac")), None) if pk else None
            if ch is None:
                lab = f" [{j.get('penalty', 'l1').upper()}: - / {j['n_cols']} params (no pick); solver {solver_label(j)}]"
            else:
                last = (ch.get("history") or [{}])[-1]
                nnz = sum((last.get("nnz_per_layer") or {}).values())
                lab = f" [{j.get('penalty', 'l1').upper()}: {nnz} / {j['n_cols']} params nonzero"
                if j["site"] == "vdown" and last.get("pred_share"):
                    lab += (", split down/V " + "/".join(f"{last['pred_share'].get(k_, 0):.2f}" for k_ in ("down", "v"))
                            + " (share of mean |lens-predicted push|; unit-dependent)")
                cv = last.get("conv") or {}
                if j.get("penalty") == "l2":
                    lab += (f"; L2 converged={cv.get('converged')} remaining={OPE._f(cv.get('remaining_angle'), 4)} rad "
                            f"div_met={OPE._f(cv.get('div_satisfied'))} n_at_vmax={cv.get('n_at_vmax')} "
                            f"gap={OPE._f(cv.get('gap'))} iters={cv.get('iters')}; go={(j.get('l2_gonogo') or {}).get('go')}")
                if j["site"] == "down" and (j.get("budget") or {}).get("subsampled"):
                    lab += "; SUBSAMPLED: not equal to jlp"
                lab += f"; solver {solver_label(j)}]"          # mlx_lp rev 2 (user waiver: L1 CPU, L2 GPU)
            return (f"{OPE._f(row['val_acc'])} / {OPE._f(row['test_acc'])} / {OPE._f(vm.get('diff'))} "
                    f"[{OPE._f(vm.get('lo'))}, {OPE._f(vm.get('hi'))}] {row['beats_random']}{TE.SR.tag(row)}{pick}{lab}" +
                    (f" CONFOUNDED ({', '.join(why)} differ from MLP-L1)" if why else ""))
        for site_, label in names:
            lines.append(f"| {label} | {cell(abl.get((srck, site_, 'l1')))} | {cell(abl.get((srck, site_, 'l2')))} |")
    mism = {j["arm"]: (j.get("settings_match") or {}).get("mismatched") for j in js.values()
            if (j.get("settings_match") or {}).get("matched") is False}
    if mism:
        lines += ["", f"SETTINGS MISMATCHED vs onpolicy_edit's jlp arms: {json.dumps(mism)}"]
    comp = {}
    lines += ["", "| result | GPU-h | held GPU-h |", "|---|---|---|"]
    for f in sorted(os.listdir(dst.out)):
        if f.endswith(".json") and f not in ("summary.json", "pair_config.json") and not f.endswith(".smoke.json"):
            t = (json.load(open(dst.p(f))).get("compute") or {}).get("totals")
            if t:
                comp[f[:-5]] = t
                lines.append(f"| {f[:-5]} | {t['gpu_h']:.3f} | {t['held_gpu_h']:.3f} |")
    out = dict(table=table, ablation=ab_out, jlens_accuracy=acc, compute=comp,
               best_arm_on_val=(best[0]["arm"] if best else None),
               settings_mismatched=mism)
    K.write_json(dst.p("summary.json"), out)
    with open(dst.p("summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return out


# ------------------------------------------------------------------------------------------------------ preflight
def step_preflight(a, src, argv) -> int:
    """No model (audit S1). Reads onpolicy_edit's jlp_tf.json / jlp_op.json settings and prints
    'OPV_DERIVED_ARGS <flags>': every MATCH_KEY whose onpolicy_edit value differs from this parser's default and that
    the command line does not set explicitly. Fails if the two jlp files disagree with each other, or if an explicit
    flag disagrees with them (unless --opv-allow-mismatch 1, the smoke)."""
    ap = build_parser()
    flag = {act.dest: act.option_strings[0] for act in ap._actions if act.option_strings}
    given = set()
    for x in (argv if argv is not None else sys.argv[1:]):
        for d_, f_ in flag.items():
            if x == f_ or x.startswith(f_ + "="):
                given.add(d_)
    ope = ope_ctx(a, src)
    theirs = {}
    for srck in SRCS:
        p = ope.p(f"jlp_{srck}.json")
        if os.path.exists(p):
            theirs[srck] = json.load(open(p)).get("settings") or {}
    if not theirs:
        print("OPV_DERIVED_ARGS ", flush=True)
        print("OPV_PREFLIGHT no onpolicy_edit jlp result: nothing to derive", flush=True)
        return 0
    dis = {k: {s_: t.get(k) for s_, t in theirs.items()} for k in MATCH_KEYS
           if len({json.dumps(t.get(k)) for t in theirs.values() if k in t}) > 1}
    if dis:
        fail(f"preflight: onpolicy_edit's jlp_tf / jlp_op settings disagree: {json.dumps(dis)}")
    ref = next(iter(theirs.values()))
    out, conflict = [], {}
    for k in MATCH_KEYS:
        if k not in ref or k not in flag:
            continue
        v = ref[k]
        if k in given:
            if getattr(a, k) != v:
                conflict[k] = dict(given=getattr(a, k), onpolicy_edit=v)
            continue
        if ap.get_default(k) != v:
            out += [flag[k], str(v)]
    if conflict and not a.opv_allow_mismatch:
        fail(f"preflight: explicit flags disagree with onpolicy_edit's jlp settings: {json.dumps(conflict)}")
    print("OPV_DERIVED_ARGS " + " ".join(out), flush=True)
    print(f"OPV_PREFLIGHT ok derived={out} conflicts_allowed={conflict}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------- main
STEP_FN = dict(gpu_check=step_gpu_check, vlp=step_vlp)


def input_fingerprint(a, src, cctx) -> dict:
    """What a step reads besides its arguments (content hashes): a rerun with the same settings but changed inputs is
    NOT treated as finished."""
    if a.step != "vlp":
        return {}
    fsha = lambda p: K.file_sha256(p) if p and os.path.exists(p) else None          # noqa: E731
    out = dict(jlens=fsha(a.jlens), sums=fsha(cctx.p("cache", "fit", "sums.npz")), e2=fsha(cctx.p("cache", "fit", "e2.npz")),
               e2_json=fsha(cctx.p("e2.json")))
    jp = ope_ctx(a, src).p(f"jlp_{a.op_arm}.json")                   # settings_match reads it (review nit)
    out["jlp"] = K.file_sha256(jp) if os.path.exists(jp) else None
    if a.op_arm == "op":
        p = OPE.data_json_path(ope_ctx(a, src), "base", 0)
        j = json.load(open(p)) if os.path.exists(p) else {}
        out["data"] = (j.get("settings_hash"), j.get("input_hash"))
    else:
        out["cache"] = K.cfg_hash(json.load(open(cctx.p("cache.json")))) if os.path.exists(cctx.p("cache.json")) else None
    return out


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    argv = list(argv) if argv is not None else sys.argv[1:]
    check_args(a)
    RE.keys_of(a)
    src = TE.load_src(a)
    samp = TE.check_sampling(a, src)
    TE.loop_gate_cfg(a)
    cctx = TS.Ctx(a, src.cfg, TE.te_dir(a, src), src.items, src.splits)       # think_edit dir: read only
    d = odir(a, src)
    ro = {os.path.abspath(x) for x in (cctx.out, RE.rdir(a, src), OPE.odir(a, src))}
    if os.path.abspath(d) in ro or os.path.abspath(a.opv_out_root) == os.path.abspath(a.op_out_root):
        fail("--opv-out-root must differ from onpolicy_edit's, think_edit's and ridge_edit's dirs (read only)")
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    dst.sampling_preflight = samp
    dst.sfx = ".smoke" if a.ridge_screen_only else ""      # rev 7: the smoke runs on the main out-root
    os.makedirs(d, exist_ok=True)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    if a.step == "report":
        step_report(a, src, cctx, dst)
        print("ONPOLICY_V_DONE report", flush=True)
        return 0
    if a.step == "preflight":
        return step_preflight(a, src, argv)
    if a.step == "vlp":
        RE.check_cache(a, src, cctx, [])
        sm = settings_match(a, ope_ctx(a, src), a.op_arm)                # audit S1: before any model load
        if sm.get("matched") is False:
            print(f"OPV_SETTINGS_MISMATCH {result_name(a)} vs onpolicy_edit jlp_{a.op_arm}: "
                  f"{json.dumps(sm['mismatched'])}", flush=True)
            if not a.opv_allow_mismatch:
                fail(f"{result_name(a)}: LP / selection settings differ from onpolicy_edit's jlp_{a.op_arm} "
                     f"({sorted(sm['mismatched'])}); the queue derives them (step preflight), or --opv-allow-mismatch 1")
        if a.op_arm == "op":
            OPE.load_data_json(ope_ctx(a, src), "base", 0)                # fails loudly if onpolicy_edit's data is missing
    name = result_name(a)
    supersede = None
    settings = step_settings(a)
    inp = input_fingerprint(a, src, cctx)
    h = K.cfg_hash(settings)
    ih = K.cfg_hash(inp)
    out_p = dst.p(f"{name}{dst.sfx}.json")
    if os.path.exists(out_p) and a.step != "gpu_check":
        old = json.load(open(out_p))
        if old.get("complete") and old.get("settings_hash") == h and old.get("input_hash") == ih:
            print(f"OPV_RESUME {name} complete (settings {h}, inputs {ih}); no model loaded", flush=True)
            print(f"ONPOLICY_V_DONE {name}", flush=True)
            return 0
        if old.get("complete"):             # mlx_lp rev 2: a rerun under new settings keeps the old result; it is
            supersede = (out_p, old.get("settings_hash"))     # moved aside only when the rerun SUCCEEDS (review S1)
            if os.environ.get("OPV_NO_SUPERSEDE") == "1":     # mlx_lp rev 4 (audit R3-2): phase B never replaces a
                fail(f"{name}: a complete result with other settings ({old.get('settings_hash')}) exists and "
                     f"OPV_NO_SUPERSEDE=1 (phase B must not rerun a finished arm); nothing was run")   # finished arm
    led = K.Ledger(dst.p("ledgers", f"{name}{dst.sfx}.jsonl"), tag=h + ih)
    with led.stage(f"{name}.model_load", "gpu"):
        b = TE.get_backend(dst, backend)
    t0 = time.time()
    try:
        res = STEP_FN[a.step](a, src, cctx, dst, b, led)
    finally:
        TM.uninstall(b) if hasattr(b, "layers") else None
    res.update(step=a.step, name=name, complete=True, settings_hash=h, input_hash=ih, inputs=inp, settings=settings,
               compute=led.to_json(), wall_s=round(time.time() - t0, 1),
               peak_mb=(b.peak_memory_mb() if hasattr(b, "peak_memory_mb") else None))
    if supersede is not None and os.path.exists(supersede[0]):
        keep = dst.p("superseded", f"{time.strftime('%Y%m%d-%H%M%S')}_{name}{dst.sfx}.{supersede[1]}.json")
        os.makedirs(os.path.dirname(keep), exist_ok=True)   # timestamp first: the glob sorts by time (review nit 7)
        os.replace(supersede[0], keep)
        print(f"OPV_SUPERSEDED {name}: the earlier complete result (settings {supersede[1]}) moved to {keep}", flush=True)
    K.write_json(out_p, res)
    t = res["compute"]["totals"]
    print(f"OPV_COMPUTE {a.model} {os.path.basename(d)} {name} gpu_h={t['gpu_h']:.3f} held_gpu_h={t['held_gpu_h']:.3f} "
          f"peak_mb={res['peak_mb']}", flush=True)
    if a.step == "gpu_check" and not res.get("ok"):
        print("ONPOLICY_V_FAIL gpu_check not ok (see OP_GPU lines)", flush=True)
        return 1
    print(f"ONPOLICY_V_DONE {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

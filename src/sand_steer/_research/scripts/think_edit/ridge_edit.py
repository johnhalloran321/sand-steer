"""ridge_edit: closed-form (ridge least squares, MEMIT-style) multi-parameter edits of Qwen3-1.7B thinking OFF toward
its thinking-ON behaviour on GSM8K (stage ridge_edit; README research-notes/patches/ridge_edit/README.md).
Built on think_edit's cache (outputs/think_edit/<model>/<task>/cache, READ ONLY) and the think_steer pair (read only):
same fit / val / test splits, same labels, sampling, caps, seeds policy, scorer, 800-token val loop gate, selection
rule and test protocol as think_edit's E1. No gradient training anywhere.

Steps (one model load each; each writes <out>/<step>.json and is resumable by its settings hash):
  ridge_b  PILOT, last decoder layer only, no new model pass over fit: target = the minimum-norm last-layer
           displacement giving a linearised margin gain (forced token vs off top-1, E3's definition) of
           --ridge-b-gain nats at each fit change position, 0 at leave-alone positions; ridge solve per lambda
           (+ AlphaEdit-style null-space rows); rank truncation; screened EXACTLY on cached val states.
  on_pass  teacher-forced thinking-ON pass over fit (think_edit's cache code path: build_items + tf_forward) that
           captures only the top layers' outputs at the fit change positions (checked bit for bit against the
           cache's e2.npz subset).
  ridge_a  MAIN, layers --ridge-a-layers (7/11/15/19; optional +27 arm): target z = thinking-ON state at the top layer
           L, residual spread over the layers MEMIT-style in ascending order, with a teacher-forced refresh of the
           next layer's keys and the top-layer state after each layer's edit (fit only). Screened by teacher-forced
           forwards on val.
  report   summary.json / summary.md (no model).
Every step runs each key kind in --ridge-keys as its own arm (revision 1 ablation): "down" = dW on mlp.down_proj
(keys = down_proj input), "resid" = untied residual edit h -> h + U V^T h (keys = the layer output the hook sees).
Arms: b_down, b_resid, a_down, a_resid (+ a27_down, a27_resid with --ridge-a27); each has its own finalists,
val pick and test (+ 3 norm-matched random controls).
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
import think_edit as TE        # noqa: E402  (also puts scripts/think on sys.path)
import te_ridge as RG          # noqa: E402
import te_ridge_mlx as RM      # noqa: E402

TS, C, K, M, LG = TE.TS, TE.C, TE.K, TE.M, TE.LG
RIDGE_VERSION = 1
RSTEPS = ("ridge_b", "on_pass", "ridge_a", "report")


def fail(msg: str):
    raise SystemExit(f"RIDGE_EDIT_FAIL {msg}")


def build_parser():
    ap = TE.build_parser()               # think_steer pair args + think_edit args (cache location, gate, screening)
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "step":
            act.choices = RSTEPS
            act.help = "ridge_edit step"
    g = ap.add_argument_group("ridge_edit")
    g.add_argument("--ridge-out-root", default="outputs/ridge_edit")
    g.add_argument("--ridge-tag", default="")
    g.add_argument("--ridge-keys", default="down,resid", help="key kinds = separate arms (te_ridge.KEY_KINDS)")
    g.add_argument("--ridge-lams", default="0.2,2,20",
                   help="protection weight lam (per-key mean scale; MEMIT GPT-J lambda 15,000 / n_c ~ 1.9)")
    g.add_argument("--ridge-mu", type=float, default=1e-3, help="ridge on dW, x mean diag of the key moment")
    g.add_argument("--ridge-ks", default="1,8,64,full", help="rank grid (optimal truncation in the solve's metric)")
    g.add_argument("--ridge-b-strengths", default="1,2,4",
                   help="pilot: scale on dW; x gain = linearised margin gain in nats (E3's delta grid 1,2,4)")
    g.add_argument("--ridge-b-gain", type=float, default=1.0, help="pilot target margin gain (nats) at strength 1")
    g.add_argument("--ridge-a-strengths", default="0.5,1,2", help="main: scale on every layer's dW (1 = MEMIT)")
    g.add_argument("--ridge-a-layers", default="7,11,15,19")
    g.add_argument("--ridge-a27", action="store_true", help="also run the a27 arms (layers + 27, target at 27)")
    g.add_argument("--ridge-spread", choices=("count", "depth"), default="depth",
                   help="MEMIT Eq. 20 split: depth = 1/(L - l + 1) (default, rev 3 audit: near-uniform push relative to ||h_l||); count = 1/(edited layers >= l)")
    g.add_argument("--ridge-clamp", type=float, default=0.75, help="MEMIT clamp of ||target change|| / ||h|| (0 off)")
    g.add_argument("--ridge-alphaedit-tau", type=float, default=1e-2,
                   help="pilot AlphaEdit-style rows: null space of the leave-alone keys' moment, eigenvalues <= "
                        "tau x mean diag (0 = off)")
    g.add_argument("--ridge-screen-only", action="store_true",
                   help="SMOKE only: fit + screen, report the finalists, generate nothing (no pick, no test). Runs on "
                        "the MAIN out-root so its content-keyed fits / screens / on_pass are reused; its step results "
                        "go to <step>.smoke.json and never satisfy the main run's resume")
    return ap


RUNTIME_KEYS = {"step", "completion_batch_size", "prefill_batch_size", "ts_steps_log", "off_completion_batch_size",
                "off_test_batch_short", "off_test_short_frac", "tok_budget", "chunk_tokens", "max_rows",
                "lp_workers"} | set(TE.SR.ARG_KEYS)        # shared_random flags: runtime only (run keys unchanged)
TE_ONLY = ("lp_", "rdo_", "e1_", "e3_", "e4_", "jlens", "barry_", "pdhg_", "entropy_")


def step_settings(a, step: str) -> dict:
    keys = [k for k in vars(a) if k not in RUNTIME_KEYS and not k.startswith("length_")
            and not k.startswith(TE_ONLY)]
    return dict(ridge_version=RIDGE_VERSION, step=step, **{k: getattr(a, k) for k in sorted(keys)})


def _floats(s):
    return [float(x) for x in str(s).split(",") if x.strip()]


def _ks(s) -> list:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if x:
            out.append("full" if x == "full" else int(x))
    return out


def keys_of(a) -> List[str]:
    ks = [x.strip() for x in a.ridge_keys.split(",") if x.strip()]
    if not ks or any(k not in RG.KEY_KINDS for k in ks):
        fail(f"--ridge-keys {a.ridge_keys!r}: choose from {RG.KEY_KINDS}")
    return ks


def a_arms(a, nl: int) -> List[Tuple[str, List[int]]]:
    base = sorted(set(TE._ints(a.ridge_a_layers)))
    if not base or base[-1] >= nl:
        fail(f"--ridge-a-layers {a.ridge_a_layers!r}")
    out = [("a", base)]
    if a.ridge_a27:
        out.append(("a27", sorted(set(base) | {nl - 1})))
    return out


def fw_of(a, b) -> dict:
    return dict(tok_budget=a.tok_budget, max_rows=a.max_rows, chunk_tokens=a.chunk_tokens,
                pad=getattr(b.tokenizer, "pad_token_id", None) or 0)


def rdir(a, src) -> str:
    return os.path.join(a.ridge_out_root, a.model,
                        os.path.basename(src.out) + (f"_{a.ridge_tag}" if a.ridge_tag else ""))


# ------------------------------------------------------------------------------------------------- cache access
def check_cache(a, src, cctx, need_layers: Sequence[int]) -> dict:
    """think_edit's cache must be complete, built with these settings, and hold the layers we key on."""
    cj = cctx.p("cache.json")
    if not os.path.exists(cj) or not json.load(open(cj)).get("complete"):
        fail(f"think_edit cache missing or incomplete: {cj}")
    want = json.loads(json.dumps(TE.cache_cfg(a, cctx)))
    for sp in TE.SPLITS:
        m = json.load(open(cctx.p("cache", sp, "meta.json")))
        if not m.get("complete") or m.get("cfg") != want:
            fail(f"cache/{sp}: incomplete or built with other cache settings ({m.get('cfg')} != {want})")
        miss = [l for l in need_layers if l not in m["layers_lp"]]
        if miss:
            fail(f"cache/{sp} lacks layers {miss} (has {m['layers_lp']})")
        for l in need_layers:
            for f in (f"h_L{l}.npy", f"a_L{l}.npy"):
                if not os.path.exists(cctx.p("cache", sp, f)):
                    fail(f"cache/{sp}/{f} missing")
    return want


def key_rows(S, layer: int, kind: str):
    """The cached keys of one layer at all sel positions (uint16 bf16 bits, memmap)."""
    return S.A(layer) if kind == "down" else S.H(layer)


def sel_sha(S) -> str:
    return RG.arr_sha(S.sel["item"], S.sel["j"], S.sel["div"], S.sel["target"])


# ------------------------------------------------------------------------------------------------- rows / edits
def edits_sha(edits: Dict[int, dict]) -> str:
    return RG.cfg_hash({str(l): RG.edit_sha(e) for l, e in sorted(edits.items())})


def row_public(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("edits",)}


def steering_for(row: dict):
    from steering.interventions import Steering
    provs = RM.providers(row["edits"], row["strength"], row["key"])
    return provs, [Steering(l, M.GenEdit(provider=p, positions="generated")) for l, p in provs.items()]


def screen_metrics(b, Hn, Hb, sel: dict, ps: np.ndarray) -> dict:
    import mlx.core as mx
    st = M.head_stats(b.lm, Hn, sel["target"][ps], H_base=Hb)
    tf = K.tf_metrics(st["top1"], sel["target"][ps], sel["div"][ps], st["kl"], st["dlogp"])
    d = np.array(mx.sqrt(mx.sum((Hn.astype(mx.float32) - Hb.astype(mx.float32)) ** 2, axis=-1)))
    hn = float(np.mean(np.array(mx.sqrt(mx.sum(Hb.astype(mx.float32) ** 2, axis=-1)))))
    dv = np.asarray(sel["div"][ps], bool)
    tf.update(push_rel_div=float(d[dv].mean() / hn) if dv.any() else None,
              push_rel_agree=float(d[~dv].mean() / hn) if (~dv).any() else None)
    return tf


class ScreenCache:
    """Screening metrics keyed by CONTENT (edit arrays' sha, strength, key kind, positions, batch settings), appended
    as JSONL so a resumed step never recomputes a finished config."""

    def __init__(self, path: str):
        self.path, self.d = path, {}
        if os.path.exists(path):
            for line in open(path):
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.d[o["key"]] = o["tf"]

    def get(self, key):
        return self.d.get(key)

    def put(self, key, tf):
        self.d[key] = tf
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(dict(key=key, tf=tf), default=K._np_default) + "\n")


# ---------------------------------------------------------------------------------------------------- generation
def gen_name(row: dict) -> str:
    """Generation store name: the row name + a short CONTENT hash of what is generated (every layer's edit arrays,
    strength, key kind), so a rerun under other settings never collides with (THINK_ARM_MISMATCH) or silently reuses
    another edit's store, and an identical edit resumes its store."""
    return f"ridge_{row['name']}_" + RG.cfg_hash(dict(e=edits_sha(row["edits"]), s=float(row["strength"]),
                                                       key=row["key"]))[:8]


def ridge_gen(dst, b, led, split: str, row: dict, gate: Optional[dict] = None, off_batch: Optional[int] = None):
    """Free generation (thinking off, think_steer.run_arm: the pair's sampling, caps, seeds, scorer) with the row's
    edits at every edited layer, positions "generated" (te_mlx.GenEdit; 'down' edits read their layer's down_proj
    input through a tap installed for the call and removed after). `gate` (val only): think_edit's 800-token loop gate
    with the false-alarm confirm (think_edit.gated_run)."""
    if gate is not None and split != "val":
        fail(f"loop gate requested on split {split!r}: only val generations are gated")
    name = gen_name(row)
    spec = dict(type="ridge_edit", name=row["name"], key=row["key"], layers=[int(l) for l in sorted(row["edits"])],
                edit_sha=edits_sha(row["edits"]), strength=float(row["strength"]), k=str(row.get("k")),
                lam=row.get("lam"), variant=row.get("variant"), random_of=row.get("random_of"), seed=row.get("seed"))
    if gate is not None:
        spec["loop_gate"] = LG.arm_spec(gate)
    ids = dst.splits[split]
    provs, sts = steering_for(row)
    t0 = time.time()
    RM.install_taps(b, provs)
    ginfo = None
    try:
        if gate is None:
            store = TS.run_arm(dst, name, split, ids, False, spec, lambda rows: sts, dst.cfg["caps_off"],
                               off_batch=off_batch)
        else:
            store, ginfo = TE.gated_run(dst, b, name, split, ids, spec, sts, gate)
    finally:
        M.clear_taps(b)
    extra = {}
    if ginfo is not None:
        extra.update(loop_gate_flagged=ginfo["flagged"], loop_gate_confirmed=ginfo["confirmed"])
        print(f"RIDGE_LOOP_GATE {split} {row['name']} rows_flagged={ginfo['flagged']}/{ginfo['n_rows']} "
              f"confirm={ginfo['confirmed']}", flush=True)
    led.add(f"gen.{split}.{row['name']}", time.time() - t0, "gpu", n_items=len(ids), off_batch=off_batch, **extra)
    return store


def val_select(dst, src, b, led, finalists: List[dict]):
    """think_edit.val_select with ridge rows: rows = [base] + finalists, gated val generations, K.select_val (best
    within the token budget must STRICTLY beat thinking-off on val; else no edit)."""
    gate = TE.loop_gate_cfg(dst.a)
    so = TE.val_base(src, gate)
    out = []
    for r in finalists:
        s = TE.gen_summary(dst, ridge_gen(dst, b, led, "val", r, gate=gate), "val")
        r["val"] = s
        out.append(dict(name=r["name"], acc=s["acc"], mean_gen_tokens=s["mean_gen_tokens"], row=r))
    pick, info = K.select_val(out, so["acc"], so["mean_gen_tokens"], dst.cfg["token_ratio_max"])
    info["val_off"] = so
    return (pick["row"] if pick else None), info, [row_public(o["row"]) for o in out]


def random_rows(row: dict, n: int, seed: int) -> List[dict]:
    """n norm-matched random controls: every edited layer's output directions replaced by Haar-random orthonormal
    ones (te_ridge.random_like: same singular values -> same Frobenius norm, rank and per-token push magnitude),
    same strength, key kind and positions."""
    out = []
    base = {k_: v for k_, v in row.items() if k_ not in ("tf", "val")}
    for k in range(n):
        s = seed + 1009 * k
        out.append(dict(base, name=f"{row['name']}_rand{k}", random_of=row["name"], seed=s,
                        edits={l: RG.random_like(e, s + int(l)) for l, e in row["edits"].items()}))
    return out


def test_block(dst, src, b, led, pick: Optional[dict], seed: int, tf_fn) -> dict:
    """think_edit.test_block for ridge rows: the pick + n random controls on test (ungated), accuracy at the matched
    cap, R with CI, paired diff, beats-random, tf metrics. Thinking-off batch: the persisted
    --off-completion-batch-size (6) for the pick AND its random controls, as think_edit E1 (rev 3 decision 5)."""
    tids = dst.splits["test"]
    off, on = TE.ro_open(src, "test", "off"), TE.ro_open(src, "test", "on")
    cm, n = dst.cap_m, dst.cfg["n_samples"]
    res = dict(off=C.summarize(off.records, tids, n, cm), on=C.summarize(on.records, tids, n, cm))
    if pick is None:
        res["pick"] = None
        res["note"] = "no val pick beat thinking-off: the selected configuration is no edit (test = thinking-off)"
        return res
    st = ridge_gen(dst, b, led, "test", pick)     # rev 3: persisted off batch (6) for every test arm, as E1
    nr = TE.SR.n_random(dst.a, dst.a.n_random_test)   # shared_random: 0 in shared mode; random_rows (and any routed
    rnd = random_rows(pick, nr, seed) if nr > 0 else []   # control work, e.g. onpolicy_v's calibration) not called
    rst = [ridge_gen(dst, b, led, "test", r) for r in rnd]
    acc = C.per_item(st.records, tids, n, "correct", cm)
    racc = [C.per_item(s.records, tids, n, "correct", cm) for s in rst]
    res.update(pick=row_public(pick), summary=TE.gen_summary(dst, st, "test"),
               recovery=TS.recovery(dst, st, off, on, tids),
               random=[dict(row_public(r), summary=TE.gen_summary(dst, s, "test"),
                            fro=[RG.fro(e) for _, e in sorted(r["edits"].items())]) for r, s in zip(rnd, rst)],
               pick_fro=[RG.fro(e) for _, e in sorted(pick["edits"].items())],
               vs_random=TE.SR.vs_random(acc, racc, dst.cfg["n_boot"]), tf=tf_fn(pick), tf_random=[tf_fn(r) for r in rnd])
    if TE.SR.is_shared(dst.a):                    # pick vs the shared random baseline (same beats_random)
        sb = TE.SR.block(dst.a, src, acc, tids, n, cm, dst.cfg["n_boot"])
        res.update(random=sb["random"], vs_random=sb["vs_random"], random_baseline="shared",
                   shared_random=sb["shared_random"])
    return res


def arm_block(dst, src, b, led, rows: List[dict], arms: List[str], seed0: int, tf_fn) -> dict:
    fin = TE.finalists_by_arm(rows, dst.a.finalists)
    keep = {id(r) for r in fin}
    for r in rows:              # rev 3 (audit should-fix 4): drop non-finalist edits before generation (~0.8 GB host)
        if id(r) not in keep:
            r.pop("edits", None)
    import gc
    gc.collect()
    out = {}
    for k, arm in enumerate(arms):
        fa = [r for r in fin if r["arm"] == arm]
        if dst.a.ridge_screen_only:
            out[arm] = dict(finalists=[r["name"] for r in fa], selection=dict(reason="--ridge-screen-only (smoke)"),
                            val=[], pick=None, test=None)
            continue
        if not fa:
            out[arm] = dict(finalists=[], selection=dict(reason="no finalists"), val=[], pick=None, test=None)
            continue
        pick, sel, vrows = val_select(dst, src, b, led, fa)
        tres = test_block(dst, src, b, led, pick, seed0 + 50 * k, tf_fn)
        out[arm] = dict(finalists=[r["name"] for r in fa], selection=sel, val=vrows,
                        pick=row_public(pick) if pick else None, test=tres)
    return out


# ------------------------------------------------------------------------------------------------------ solves
def solve_cached(path: str, fn):
    """Load a fitted layer edit (content-keyed npz) or compute + save it atomically."""
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        info = json.loads(str(z["info"]))
        e = dict(kind="dense", W=z["W"]) if "W" in z.files else dict(kind="factors", U=z["U"], V=z["V"])
        return e, info, True
    e, info = fn()
    arrs = dict(W=e["W"]) if e["kind"] == "dense" else dict(U=e["U"], V=e["V"])
    RG.save_npz_atomic(path, info=np.array(json.dumps(info, default=K._np_default)), **arrs)
    return e, info, False


def basis_cached(path: str, fn):
    """Full-rank solve + its rank basis (pilot: shared by all ranks), cached by content key."""
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return z["dW"].astype(np.float64), z["U"].astype(np.float64), json.loads(str(z["info"])), True
    dW, U, info = fn()
    RG.save_npz_atomic(path, dW=dW.astype(np.float32), U=U.astype(np.float32),
                       info=np.array(json.dumps(info, default=K._np_default)))
    return dW.astype(np.float32).astype(np.float64), U.astype(np.float32).astype(np.float64), info, False


# ------------------------------------------------------------------------------------------------------ ridge_b
def head_grad_rows(b, targets, top1, chunk: int = 2048) -> Tuple[np.ndarray, float]:
    """w(t) = gamma * (W_U[forced] - W_U[off top-1]) (float32) and the final norm's eps (te_mlx.lens_grad_rows)."""
    import mlx.core as mx
    out = []
    for s in range(0, len(targets), chunk):
        w = M.lens_grad_rows(b.lm, targets[s:s + chunk], top1[s:s + chunk])
        mx.eval(w)
        out.append(np.array(w))
    norm, _, _, _ = M.head_parts(b.lm)
    return np.concatenate(out).astype(np.float32), float(getattr(norm, "eps", 1e-6))


def step_ridge_b(a, src, cctx, dst, b, led) -> dict:
    import mlx.core as mx
    nl = b.num_layers
    L = nl - 1
    check_cache(a, src, cctx, [L])
    fit, val, test = TE.Split(cctx, "fit"), TE.Split(cctx, "val"), TE.Split(cctx, "test")
    dsel = np.asarray(fit.sel["div"], bool)
    ic, ia = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    if not len(ic) or not len(ia):
        fail(f"fit sel has {len(ic)} change and {len(ia)} leave-alone positions (both are needed)")
    Hfit = fit.H(L)
    Hc = RG.bits_f32(Hfit[ic])
    with led.stage("ridge_b.targets", "gpu"):
        Wd, eps = head_grad_rows(b, fit.sel["target"][ic], fit.sel["top1"][ic])
    g = RG.margin_grad(Hc, Wd, eps)
    R0 = RG.min_norm_targets(g, a.ridge_b_gain)
    R, cinfo = RG.clamp_rows(R0, Hc, a.ridge_clamp)
    lin_gain = float(np.mean(np.sum(g * R, axis=1)))
    hn = float(np.mean(np.linalg.norm(RG.bits_f32(Hfit[np.sort(np.random.default_rng(0).choice(
        len(Hfit), min(4096, len(Hfit)), replace=False))]), axis=1)))
    targets = dict(gain=a.ridge_b_gain, clamp=cinfo, mean_lin_gain=lin_gain, mean_target_rel=float(
        np.mean(np.linalg.norm(R, axis=1)) / hn), mean_h_norm=hn, n_change=int(len(ic)), n_leave=int(len(ia)))
    print(f"RIDGE_B_TARGETS {json.dumps(targets)}", flush=True)
    base_key = dict(v=RIDGE_VERSION, layer=L, sel=sel_sha(fit), R=RG.arr_sha(R.astype(np.float32)), mu=a.ridge_mu)
    lams, ks, strengths = _floats(a.ridge_lams), _ks(a.ridge_ks), _floats(a.ridge_b_strengths)
    rows: List[dict] = []
    fits = []
    for kind in keys_of(a):
        X = key_rows(fit, L, kind)
        xsha = RG.arr_sha(np.asarray(X))                  # full content of the keys
        with led.stage(f"ridge_b.moments.{kind}", "cpu"):
            Cc, Ca = RG.second_moment(X, ic), RG.second_moment(X, ia)
            B = RG.cross_moment(R, X, ic)
        Xc, Xa = X[ic[:2048]], X[ia[:2048]]
        for lam in lams:
            key = dict(base_key, kind=kind, x=xsha, lam=lam, solver="ridge")

            def fn(lam=lam):
                dW, info = RG.ridge_solve(Cc, Ca, B, lam, a.ridge_mu)
                U, ev = RG.rank_basis(dW, B)
                info.update(RG.fit_stats(dW, Xc, Xa, R[:2048], hn), energy_top=[float(ev[:k].sum() / ev.sum())
                                                                              for k in (1, 8, 64)])
                return dW, U, info
            with led.stage(f"ridge_b.solve.{kind}.lam{lam:g}", "cpu"):
                dW, U, info, hit = basis_cached(dst.p("ridge_b", "fits", f"{RG.cfg_hash(key)}.npz"), fn)
            fits.append(dict(info, kind=kind, solver="ridge", cached=hit))
            print(f"RIDGE_B_FIT {kind} lam={lam:g} {json.dumps(info, default=K._np_default)}", flush=True)
            for k in ks:
                e = RG.truncate(dW, U, k)
                for s in strengths:
                    rows.append(dict(name=f"b{kind[0]}_l{lam:g}_k{k}_s{s:g}", arm=f"b_{kind}", key=kind, target="b",
                                     variant="ridge", lam=lam, k=k, strength=s, edits={L: e}))
        if a.ridge_alphaedit_tau > 0:
            key = dict(base_key, kind=kind, x=xsha, tau=a.ridge_alphaedit_tau, solver="alphaedit")

            def fn_ae():
                P, pinfo = RG.nullspace_projector(Ca, a.ridge_alphaedit_tau)
                dW, info = RG.alphaedit_solve(Cc, B, P, a.ridge_mu)
                U, ev = RG.rank_basis(dW, RG.apply_metric(dW, [(1.0, Cc)], a.ridge_mu * info["mean_diag"]))
                info.update(pinfo, **RG.fit_stats(dW, Xc, Xa, R[:2048], hn))
                return dW, U, info
            with led.stage(f"ridge_b.alphaedit.{kind}", "cpu"):
                dW, U, info, hit = basis_cached(dst.p("ridge_b", "fits", f"{RG.cfg_hash(key)}.npz"), fn_ae)
            fits.append(dict(info, kind=kind, solver="alphaedit", cached=hit))
            print(f"RIDGE_B_ALPHAEDIT {kind} n_null={info['n_null']}/{info['dim']} "
                  f"{json.dumps(info, default=K._np_default)}", flush=True)
            if info["n_null"] > 0.5 * info["dim"]:     # review should-fix 6: outliers dominate mean diag
                print(f"RIDGE_B_ALPHAEDIT_WARN {kind}: null space {info['n_null']}/{info['dim']} > half the key space "
                      "(massive-activation outliers inflate the mean-diag threshold): these rows protect little",
                      flush=True)
            if info["n_null"] > 0:
                for k in ks:
                    if k != "full" and k > info["n_null"]:
                        continue
                    e = RG.truncate(dW, U, k)
                    for s in strengths:
                        rows.append(dict(name=f"b{kind[0]}ae_k{k}_s{s:g}", arm=f"b_{kind}", key=kind, target="b",
                                         variant="alphaedit", lam=None, k=k, strength=s, edits={L: e}))
        del Cc, Ca, B
    # ---- screening: exact teacher-forced metrics from cached val states (last-layer edit -> head only)
    pv = np.arange(len(val.sel["item"]))
    Hv = TE.bits_mx(val.H(L)[pv])
    Kv = mx.array(RG.bits_f32(val.A(L)[pv])) if "down" in keys_of(a) else None
    sc = ScreenCache(dst.p("ridge_b", "screen.jsonl"))
    vsha = sel_sha(val)
    with led.stage("ridge_b.screen_val", "gpu", n_configs=len(rows)):
        for r in rows:
            ck = RG.cfg_hash(dict(e=edits_sha(r["edits"]), s=r["strength"], key=r["key"], val=vsha, mode="cached"))
            tf = sc.get(ck)
            if tf is None:
                prov = RM.RidgeDelta(r["edits"][L], r["strength"], r["key"])
                tf = screen_metrics(b, RM.cached_push_states(Hv, Kv, prov), Hv, val.sel, pv)
                sc.put(ck, tf)
            r["tf"] = tf
    del Kv
    mx.clear_cache()
    pt = np.arange(len(test.sel["item"]))
    Ht = TE.bits_mx(test.H(L)[pt])
    Kt = {}

    def tf_test(r):
        if r["key"] == "down" and "k" not in Kt:
            Kt["k"] = mx.array(RG.bits_f32(test.A(L)[pt]))
        prov = RM.RidgeDelta(r["edits"][L], r["strength"], r["key"])
        return screen_metrics(b, RM.cached_push_states(Ht, Kt.get("k"), prov), Ht, test.sel, pt)

    arms = [f"b_{k}" for k in keys_of(a)]
    res_arms = arm_block(dst, src, b, led, rows, arms, dst.cfg["random_seed"] + 700, tf_test)
    return dict(layer=L, targets=targets, fits=fits, grid=dict(lams=lams, ks=[str(k) for k in ks],
                                                                strengths=strengths, n_rows=len(rows)),
                screen=[row_public(r) for r in rows], arms=res_arms)


# ------------------------------------------------------------------------------------------------------ on_pass
def on_layers(a, nl: int) -> List[int]:
    return sorted({ls[-1] for _, ls in a_arms(a, nl)} | {nl - 1})


def on_key(a, cctx, fit, layers) -> str:
    items = [(it["id"], it["n"], it["off_start"], it["on_start"], it["on_len"]) for it in fit.items]
    return RG.cfg_hash(dict(v=RIDGE_VERSION, cache=TE.cache_cfg(a, cctx), sel=sel_sha(fit), items=RG.cfg_hash(items),
                            layers=list(layers)))


def step_on_pass(a, src, cctx, dst, b, led) -> dict:
    nl = b.num_layers
    check_cache(a, src, cctx, [])
    fit = TE.Split(cctx, "fit")
    layers = on_layers(a, nl)
    key = on_key(a, cctx, fit, layers)
    mp = dst.p("on_pass", "meta.json")
    if os.path.exists(mp):        # rev 3: a capture with the same CONTENT key (cache, sel, items, layers) is reused
        m = json.load(open(mp))
        if m.get("complete") and m.get("key") == key and all(
                os.path.exists(dst.p("on_pass", f"h_on_L{l}.npy")) for l in layers):
            print(f"RIDGE_ON_REUSE key={key} (on_pass/meta.json matches; no thinking-ON pass)", flush=True)
            return dict(m, reused=True)
    with led.stage("on_pass.rows", "cpu"):
        items, on_seqs, _ = TE.build_items(dst, src, b, "fit", a.max_answer)
    if len(items) != len(fit.items):
        fail(f"on_pass: rebuilt {len(items)} fit items, the cache has {len(fit.items)}")
    for x, y in zip(items, fit.items):
        for f in ("id", "n", "off_seq", "off_start", "on_start", "on_len"):
            if x[f] != y[f]:
                fail(f"on_pass: fit item {y['id']} field {f} differs from the cache (alignment broken)")
    dpos = np.flatnonzero(np.asarray(fit.sel["div"], bool))
    on_rows = [M.TFRow(on_seqs[it["id"]], it["on_start"], it["n"]) for it in items]
    want, slot = RM.sel_want(fit.sel["item"], fit.sel["j"], dpos)
    with led.stage("on_pass.capture_on", "gpu", n_positions=len(dpos)):
        bits = RM.capture_bits(b, on_rows, want, slot, len(dpos), h_layers=layers, fw=fw_of(a, b))
    for l in layers:
        RG.save_npy_atomic(dst.p("on_pass", f"h_on_L{l}.npy"), bits[f"h{l}"])
    # parity: the cache's e2 subset holds thinking-ON states at every layer for 2000 of these positions, computed by
    # the same rows / batch plan -> expected bit-identical; alignment failure (cos < 0.99) is fatal
    par = {}
    e2p = cctx.p("cache", "fit", "e2.npz")
    if os.path.exists(e2p):
        z = np.load(e2p)
        q = np.searchsorted(dpos, z["p"])
        if not np.array_equal(dpos[np.minimum(q, len(dpos) - 1)], z["p"]):
            fail("on_pass: e2 positions are not change positions of sel")
        for l in layers:
            x, y = bits[f"h{l}"][q], z["on"][:, l]
            xf, yf = RG.bits_f32(x).astype(np.float64), RG.bits_f32(y).astype(np.float64)
            cos = np.sum(xf * yf, 1) / np.maximum(np.linalg.norm(xf, axis=1) * np.linalg.norm(yf, axis=1), 1e-30)
            par[l] = dict(n=int(len(q)), exact_rows=float(np.mean(np.all(x == y, axis=1))),
                          min_cos=float(cos.min()), max_abs=float(np.max(np.abs(xf - yf))))
            print(f"RIDGE_ON_PARITY L{l} {json.dumps(par[l])}", flush=True)
            if par[l]["min_cos"] < 0.99:
                fail(f"on_pass: thinking-ON states disagree with the cache's e2 at L{l} (min cos {par[l]['min_cos']})")
    meta = dict(key=key, layers=layers, n=int(len(dpos)), e2_parity=par, complete=True)
    K.write_json(dst.p("on_pass", "meta.json"), meta)
    return meta


def load_on(a, cctx, dst, fit, nl: int, L: int) -> np.ndarray:
    mp = dst.p("on_pass", "meta.json")
    if not os.path.exists(mp):
        fail("ridge_a needs on_pass (no on_pass/meta.json)")
    m = json.load(open(mp))
    want = on_key(a, cctx, fit, on_layers(a, nl))
    if not m.get("complete") or m.get("key") != want or L not in m["layers"]:
        fail(f"on_pass/meta.json key {m.get('key')} != {want} (rerun on_pass)")
    return np.load(dst.p("on_pass", f"h_on_L{L}.npy"))


# ------------------------------------------------------------------------------------------------------ ridge_a
def chain(a, b, dst, led, fit, kind: str, layers: List[int], zc: np.ndarray, lam: float, k, base_key: dict,
          refresh_counter: dict) -> Tuple[Dict[int, dict], List[dict]]:
    """MEMIT's sequential multi-layer solve (Algorithm 1 / Eq. 20) for one (key kind, lam, rank): layers ascending;
    at each layer the residual to the (clamped) thinking-ON top-layer state is recomputed from the CURRENT top-layer
    state (re-collected by a teacher-forced fit forward with the earlier, already truncated edits installed), its
    share goes to this layer, the keys are this layer's current keys. Each layer's edit is content-keyed by everything
    it depends on (settings + every earlier layer's edit arrays) and cached, so a resumed chain refreshes at most once."""
    L = layers[-1]
    shares = RG.spread_shares(layers, a.ridge_spread)
    dsel = np.asarray(fit.sel["div"], bool)
    ic, ia = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    P = len(dsel)
    edits: Dict[int, dict] = {}
    infos = []
    X, Hc = key_rows(fit, layers[0], kind), RG.bits_f32(fit.H(L)[ic])           # unedited: the cache
    fresh = True
    hn = float(np.mean(np.linalg.norm(Hc[:4096], axis=1)))
    for i, l in enumerate(layers):
        ckey = RG.cfg_hash(dict(base_key, kind=kind, layers=layers, lam=lam, k=str(k), i=i, layer=l,
                                share=shares[i], prev={str(q): RG.edit_sha(e) for q, e in edits.items()}))
        path = dst.p("ridge_a", "fits", f"{ckey}.npz")
        if not os.path.exists(path) and not fresh:
            all_ps = np.arange(P)
            want, slot = RM.sel_want(fit.sel["item"], fit.sel["j"], all_ps)
            hl = sorted({L} | ({l} if kind == "resid" else set()))
            with led.stage(f"ridge_a.refresh.{kind}.L{l}", "gpu"):
                bits = RM.capture_bits(b, fit.rows, want, slot, P, h_layers=hl,
                                       a_layers=[l] if kind == "down" else [],
                                       edits=[(q, RM.RidgeDelta(e, 1.0, kind)) for q, e in edits.items()],
                                       stop_at=max(L, l), fw=fw_of(a, b))
            refresh_counter["n"] += 1
            X = bits[f"a{l}"] if kind == "down" else bits[f"h{l}"]
            Hc = RG.bits_f32(bits[f"h{L}"][ic])
            fresh = True

        def fn():
            R = (zc - Hc) * shares[i]
            Cc, Ca = RG.second_moment(X, ic), RG.second_moment(X, ia)
            B = RG.cross_moment(R, X, ic)
            dW, info = RG.ridge_solve(Cc, Ca, B, lam, a.ridge_mu)
            U, ev = RG.rank_basis(dW, B)
            e = RG.truncate(dW, U, k)
            info.update(RG.fit_stats(RG.dense_of(e), X[ic[:2048]], X[ia[:2048]], R[:2048], hn),
                        residual_rel=float(np.mean(np.linalg.norm(zc - Hc, axis=1)) / hn), share=shares[i],
                        keys_sha=RG.arr_sha(np.asarray(X)), top_sha=RG.arr_sha(np.asarray(Hc, np.float32)),
                        kind=kind, lam=lam, k=str(k), i=i, layer=l, layers=list(layers), edit_sha=RG.edit_sha(e))
            return e, info
        with led.stage(f"ridge_a.solve.{kind}.L{l}", "cpu"):
            e, info, hit = solve_cached(path, fn)
        info.update(layer=l, cached=hit)
        print(f"RIDGE_A_FIT {kind} lam={lam:g} k={k} L{l} {json.dumps(info, default=K._np_default)}", flush=True)
        infos.append(info)
        edits[l] = e
        fresh = False
    return edits, infos


def step_ridge_a(a, src, cctx, dst, b, led) -> dict:
    nl = b.num_layers
    arms_l = a_arms(a, nl)
    need = sorted({l for _, ls in arms_l for l in ls})
    check_cache(a, src, cctx, need)
    fit, val, test = TE.Split(cctx, "fit"), TE.Split(cctx, "val"), TE.Split(cctx, "test")
    dsel = np.asarray(fit.sel["div"], bool)
    ic = np.flatnonzero(dsel)
    lams, ks, strengths = _floats(a.ridge_lams), _ks(a.ridge_ks), _floats(a.ridge_a_strengths)
    rows, fits, rc = [], [], dict(n=0)
    for tag, layers in arms_l:
        L = layers[-1]
        z = RG.bits_f32(load_on(a, cctx, dst, fit, nl, L)).astype(np.float64)
        h0 = RG.bits_f32(fit.H(L)[ic]).astype(np.float64)
        d0, cinfo = RG.clamp_rows(z - h0, h0, a.ridge_clamp)
        zc = h0 + d0
        base_key = dict(v=RIDGE_VERSION, sel=sel_sha(fit), z=RG.arr_sha(zc.astype(np.float32)), mu=a.ridge_mu,
                        spread=a.ridge_spread, clamp=a.ridge_clamp, x0=None)
        print(f"RIDGE_A_TARGET {tag} L{L} clamp={json.dumps(cinfo)} mean_rel="
              f"{float(np.mean(np.linalg.norm(d0, axis=1) / np.linalg.norm(h0, axis=1))):.3f}", flush=True)
        for kind in keys_of(a):
            bk = dict(base_key, x0=RG.arr_sha(np.asarray(key_rows(fit, layers[0], kind))))
            for lam in lams:
                for k in ks:
                    edits, infos = chain(a, b, dst, led, fit, kind, layers, zc, lam, k, bk, rc)
                    fits.append(dict(arm=f"{tag}_{kind}", lam=lam, k=str(k), layers=infos))
                    for s in strengths:
                        rows.append(dict(name=f"{tag}{kind[0]}_l{lam:g}_k{k}_s{s:g}", arm=f"{tag}_{kind}", key=kind,
                                         target=tag, variant="ridge", lam=lam, k=k, strength=s, layers=layers,
                                         memit=("MEMIT" if s == 1 else "scaled MEMIT"), edits=edits))
    # ---- screening: teacher-forced val forwards (first --screen-items items) with every layer's edit installed
    keep, ps = val.subset(a.screen_items)
    vrows = [val.rows[r] for r in keep]
    want, slot = RM.sel_want(val.sel["item"], val.sel["j"], ps, keep)
    fw = fw_of(a, b)
    sc = ScreenCache(dst.p("ridge_a", "screen.jsonl"))
    skey = dict(val=sel_sha(val), keep=RG.cfg_hash(list(keep)), fw=fw)
    with led.stage("ridge_a.screen_base", "gpu"):
        base = RM.last_states(b, vrows, want, slot, len(ps), fw=fw)
    with led.stage("ridge_a.screen_val", "gpu", n_configs=len(rows)):
        for r in rows:
            ck = RG.cfg_hash(dict(skey, e=edits_sha(r["edits"]), s=r["strength"], key=r["key"]))
            tf = sc.get(ck)
            if tf is None:
                provs = RM.providers(r["edits"], r["strength"], r["key"])
                He = RM.last_states(b, vrows, want, slot, len(ps), edits=list(provs.items()), fw=fw)
                tf = screen_metrics(b, He, base, val.sel, ps)
                sc.put(ck, tf)
            r["tf"] = tf
    kt, pt = test.subset(a.test_tf_items)
    trows = [test.rows[r] for r in kt]
    twant, tslot = RM.sel_want(test.sel["item"], test.sel["j"], pt, kt)
    tb = {}

    def tf_test(r):
        if "b" not in tb:
            tb["b"] = RM.last_states(b, trows, twant, tslot, len(pt), fw=fw)
        provs = RM.providers(r["edits"], r["strength"], r["key"])
        He = RM.last_states(b, trows, twant, tslot, len(pt), edits=list(provs.items()), fw=fw)
        return screen_metrics(b, He, tb["b"], test.sel, pt)

    arms = [f"{tag}_{k}" for tag, _ in arms_l for k in keys_of(a)]
    res_arms = arm_block(dst, src, b, led, rows, arms, dst.cfg["random_seed"] + 750, tf_test)
    return dict(arms_layers={t: ls for t, ls in arms_l}, fits=fits, refresh_forwards=rc["n"],
                grid=dict(lams=lams, ks=[str(k) for k in ks], strengths=strengths, n_rows=len(rows)),
                screen=[{k: v for k, v in row_public(r).items()} for r in rows], arms=res_arms)


# ------------------------------------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def step_report(a, src, dst, cctx) -> dict:
    lines = [f"# ridge_edit {a.model} {os.path.basename(dst.out)}", "",
             "val columns = the pick, or the best val finalist when no edit is picked (then test = thinking off).",
             "Each arm ran test ONCE for its own val pick. Any 'best arm' must be chosen on VAL (val acc), never on the "
             "test column: choosing among arms by test accuracy is selecting on test.", "",
             "| arm | pick | val acc (off) | val loop / cap / mean tok | test acc (off) | test loop / cap / mean tok | "
             "R [95% CI] | beats random | random acc |", "|---|---|---|---|---|---|---|---|---|"]
    table = []
    for st in ("ridge_b", "ridge_a"):
        p = dst.p(f"{st}.json")
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        for arm, r in j["arms"].items():
            sel = r.get("selection") or {}
            vo = sel.get("val_off") or {}
            pk = r.get("pick")
            vname = (pk or {}).get("name") or sel.get("best") or sel.get("best_over_budget")   # no pick: best finalist
            vp = next((v.get("val") for v in r.get("val", []) if v["name"] == vname), None) or {}
            t = r.get("test") or {}
            ts_ = t.get("summary") or {}
            to = t.get("off") or {}
            rec = t.get("recovery") or {}
            racc = [x["summary"]["acc"] for x in t.get("random", [])]
            row = dict(arm=arm, pick=(pk or {}).get("name") or f"no edit (best val finalist: {vname})", val_acc=vp.get("acc"), val_off=vo.get("acc"),
                       val_loop=vp.get("loop_rate"), val_cap=vp.get("cap_hit_rate"), val_tok=vp.get("mean_gen_tokens"),
                       test_acc=ts_.get("acc"), test_off=to.get("acc"), test_loop=ts_.get("loop_rate"),
                       test_cap=ts_.get("cap_hit_rate"), test_tok=ts_.get("mean_gen_tokens"), R=rec.get("R"),
                       R_lo=rec.get("lo"), R_hi=rec.get("hi"), beats_random=(t.get("vs_random") or {}).get("beats"),
                       random_acc=racc, random_baseline=t.get("random_baseline", "per_pick") if t.get("pick") else None)
            table.append(row)
            lines.append(f"| {arm} | {row['pick']} | {_f(row['val_acc'])} ({_f(row['val_off'])}) | "
                         f"{_f(row['val_loop'])} / {_f(row['val_cap'])} / {_f(row['val_tok'], 0)} | "
                         f"{_f(row['test_acc'])} ({_f(row['test_off'])}) | {_f(row['test_loop'])} / "
                         f"{_f(row['test_cap'])} / {_f(row['test_tok'], 0)} | {_f(row['R'])} [{_f(row['R_lo'])}, "
                         f"{_f(row['R_hi'])}] | {row['beats_random']}{TE.SR.tag(row)} | "
                         f"{', '.join(_f(x) for x in racc) or '-'} |")
    lines += TE.SR.md_note(table)                 # shared_random: label + caveats under the table
    best = sorted([r for r in table if r["pick"] and not str(r["pick"]).startswith("no edit")
                   and r["val_acc"] is not None], key=lambda r: (-r["val_acc"], r["arm"]))
    lines += ["", "Best arm chosen on VAL (val acc of its pick; test not consulted): "
              + (f"{best[0]['arm']} ({best[0]['pick']}, val {_f(best[0]['val_acc'])})" if best else "none (no arm "
                 "picked an edit)")]
    e1 = cctx.p("e1.json")
    if os.path.exists(e1):
        j = json.load(open(e1))
        lines += ["", "think_edit E1 (reference, read only): " + "; ".join(
            f"{arm} test {_f(((t or {}).get('summary') or (t or {}).get('off') or {}).get('acc'))}"
            for arm, t in j.get("test", {}).items())]
    comp = {}
    lines += ["", "| step | GPU-h | held GPU-h |", "|---|---|---|"]
    for st in ("ridge_b", "on_pass", "ridge_a"):
        p = dst.p(f"{st}.json")
        if os.path.exists(p):
            t = json.load(open(p))["compute"]["totals"]
            comp[st] = t
            lines.append(f"| {st} | {t['gpu_h']:.3f} | {t['held_gpu_h']:.3f} |")
    out = dict(table=table, compute=comp, best_arm_on_val=(best[0]['arm'] if best else None))
    K.write_json(dst.p("summary.json"), out)
    with open(dst.p("summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return out


# --------------------------------------------------------------------------------------------------------- main
STEP_FN = dict(ridge_b=step_ridge_b, on_pass=step_on_pass, ridge_a=step_ridge_a)
STEP_NEEDS = dict(ridge_a=("on_pass",))


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    keys_of(a)
    _ks(a.ridge_ks)
    src = TE.load_src(a)
    samp = TE.check_sampling(a, src)           # identical sampling to think_steer (fails loudly)
    TE.loop_gate_cfg(a)
    cctx = TS.Ctx(a, src.cfg, TE.te_dir(a, src), src.items, src.splits)     # think_edit dir: cache read only
    d = rdir(a, src)
    if os.path.abspath(d) == os.path.abspath(cctx.out):
        fail("--ridge-out-root must differ from think_edit's dir (its cache is read only)")
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    dst.sampling_preflight = samp
    os.makedirs(d, exist_ok=True)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    if a.step == "report":
        step_report(a, src, dst, cctx)
        print("RIDGE_EDIT_DONE report", flush=True)
        return 0
    sfx = ".smoke" if a.ridge_screen_only else ""      # smoke results never satisfy the main run's resume / report
    for need in STEP_NEEDS.get(a.step, ()):
        p = dst.p(f"{need}{sfx}.json")
        if not os.path.exists(p) or not json.load(open(p)).get("complete"):
            fail(f"{a.step} needs {need}.json (complete)")
    settings = step_settings(a, a.step)
    h = K.cfg_hash(settings)
    out_p = dst.p(f"{a.step}{sfx}.json")
    if os.path.exists(out_p):
        old = json.load(open(out_p))
        if old.get("complete") and old.get("settings_hash") == h:
            print(f"RIDGE_RESUME {a.step} complete (settings {h}); no model loaded", flush=True)
            modes = sorted({(r.get("test") or {}).get("random_baseline", "per_pick")
                            for r in (old.get("arms") or {}).values() if (r.get("test") or {}).get("pick")})
            if modes and modes != [TE.SR.mode(a)]:      # review S4: flags are runtime-only, so say it loudly
                print(f"SHARED_RANDOM_MODE_DIFFERS {a.step}: stored result random baseline {modes}, "
                      f"requested {TE.SR.mode(a)}; the stored result is kept", flush=True)
            print(f"RIDGE_EDIT_DONE {a.step}", flush=True)
            return 0
    led = K.Ledger(dst.p(a.step, f"ledger{sfx}.jsonl"), tag=h)
    with led.stage(f"{a.step}.model_load", "gpu"):
        b = TE.get_backend(dst, backend)
    t0 = time.time()
    res = STEP_FN[a.step](a, src, cctx, dst, b, led)
    res.update(step=a.step, complete=True, settings_hash=h, settings=settings, compute=led.to_json(),
               wall_s=round(time.time() - t0, 1),
               peak_mb=(b.peak_memory_mb() if hasattr(b, "peak_memory_mb") else None))
    K.write_json(out_p, res)
    t = res["compute"]["totals"]
    print(f"RIDGE_COMPUTE {a.model} {os.path.basename(d)} {a.step} gpu_h={t['gpu_h']:.3f} "
          f"held_gpu_h={t['held_gpu_h']:.3f} peak_mb={res['peak_mb']}", flush=True)
    print(f"RIDGE_EDIT_DONE {a.step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

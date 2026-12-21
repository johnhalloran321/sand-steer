"""stack_pilot helpers (stage stack_pilot; README research-notes/patches/stack_pilot/README.md). CPU-testable:
MLX is imported lazily, inside the functions that run forwards.

  pushes       P7 = EXACTLY random_config_baseline's draw k = 4 (layer 7, strength 0.05, direction seed 20261208),
               rebuilt with RCB's own functions and checked against its draws.json and its val / test store headers
               (vec_sha, alpha: bit-exact). PA / PB = a fixed, logged draw (--sp-push-seed): layers uniform from the pool
               (1..26 minus P7's layer, without replacement), strengths uniform from {0.025, 0.05, 0.1, 0.2}, a fresh
               Gaussian direction per push (think_core.random_directions, seed draw_seed + 1 + k). Scaling = RCB's
               rule: displacement = s * mean ||h_L|| with ||h_L|| = the layer-L output at the LAST thinking-OFF prompt
               token of the pair's fit items (think_steer's hoff_norm). Layers of think_steer's extraction grid (odd
               layers) use RCB's exact recipe (direction norm ||v_L||, alpha = relative_alpha(s, v_L, mean hoff));
               other layers measure hoff with think_steer.extract_last on the same prompts (GPU, logged, cross-checked
               against the stored hoff at P7's layer) and use a unit direction with alpha = relative_alpha(s, u, hn).
  edits        Edit 1 = think_edit E1 lp_barry pick (u = DIM direction from the cache sums, v = its stored LP solve,
               scale = s / lp_delta_frac); Edit 2 = onpolicy_edit op_ridge_last pick (its stored full-rank fit,
               truncated to its k). Both are rebuilt from disk and verified against the stored val / test headers
               (vec_sha / edit_sha); anything missing or different fails loudly.
  composition  one generate() call with a LIST of Steering objects at distinct layers (mlx_backend supports it):
               the edit at the last layer (te_mlx.GenEdit; its down_proj tap installed for the call) + the push
               (repo AddVector, think_steer.const_steering's object) at its layer, positions "generated" for both.
"""
from __future__ import annotations

import contextlib
import copy
import glob
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "think"))
import think_core as C          # noqa: E402
import think_steer as TS        # noqa: E402
import think_edit as TE          # noqa: E402
import te_core as K             # noqa: E402
import te_mlx as M              # noqa: E402
import te_lp_pool as LPP        # noqa: E402
import ridge_edit as RE         # noqa: E402
import rcb_rescore as RS        # noqa: E402

RG, RM = RE.RG, RE.RM
SP_VERSION = 1
STAGE = "stack_pilot"
PUSH_SEED = 20261209
PUSH_STRENGTHS = (0.025, 0.05, 0.1, 0.2)
RCB_SEED, RCB_K, RCB_N = 20261203, 4, 5
USED_SEEDS = set(range(20261203, 20261209))        # RCB: config seed + its 5 direction seeds
MIN_SEED = 10 ** 6
E1_PICK = "lpb_L27_e0.1_k8_s0.2"         # audit N4: the picks this stage was commissioned for (hard-asserted)
OP_PICK = "last_r0_d_l0.2_k64_s4"
PUSH_NAMES = ("PA", "PB")


def fail(msg: str):
    raise SystemExit(f"STACK_PILOT_FAIL {msg}")


def parse_pool(s: str) -> List[int]:
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out += list(range(lo, hi + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


# ------------------------------------------------------------------------------------------------------- pushes
def draw_pushes(seed: int, pool: Sequence[int], strengths: Sequence[float] = PUSH_STRENGTHS,
                names: Sequence[str] = PUSH_NAMES) -> List[dict]:
    """PA / PB configs: layers without replacement from `pool`, then one strength each, from default_rng(seed)."""
    if seed < MIN_SEED:
        fail(f"--sp-push-seed {seed} < {MIN_SEED} (collides with the seed range already used)")
    dseeds = [int(seed + 1 + k) for k in range(len(names))]
    if seed in USED_SEEDS or set(dseeds) & USED_SEEDS:
        fail(f"--sp-push-seed {seed}: seeds {[seed] + dseeds} overlap random_config_baseline's {sorted(USED_SEEDS)}")
    pool = [int(x) for x in pool]
    if len(pool) < len(names):
        fail(f"push layer pool {pool} has fewer than {len(names)} layers")
    rng = np.random.default_rng(seed)
    layers = [int(x) for x in rng.choice(np.asarray(pool), len(names), replace=False)]
    ss = [float(strengths[int(rng.integers(len(strengths)))]) for _ in names]
    return [dict(name=n, layer=l, strength=s, dir_seed=d, draw_seed=int(seed))
            for n, l, s, d in zip(names, layers, ss, dseeds)]


def push_vector(d: dict, D: int, fit: dict, hn_measured: Optional[float] = None) -> Tuple[dict, np.ndarray]:
    """The push vector of draw `d` (see the module doc) -> (info, u float32); alpha * u is added at d['layer']."""
    l, s = int(d["layer"]), float(d["strength"])
    if l in fit["layers"]:
        v = fit["d"][l].mean(0)
        hn = float(np.mean(fit["hoff"][l]))
        vn = float(np.linalg.norm(v))
        alpha = C.relative_alpha(s, v, hn)
        u = C.random_directions(D, vn, 1, int(d["dir_seed"]))[0]
        how = "deltas_fit (RCB recipe: ||v_L|| direction norm, alpha = relative_alpha(s, v_L, mean hoff))"
    else:
        if hn_measured is None:
            fail(f"push {d['name']} L{l}: no stored hoff at this layer and no measured value")
        hn = float(hn_measured)
        u = C.random_directions(D, 1.0, 1, int(d["dir_seed"]))[0]
        alpha = C.relative_alpha(s, u, hn)
        how = "measured hoff (think_steer.extract_last at the last thinking-OFF prompt token of the fit items)"
    un = float(np.linalg.norm(u))
    info = dict(d, alpha=float(alpha), vec_norm=un, hn=hn, hn_source=how, displacement=float(alpha * un),
                vec_sha=TE.vsha(u))
    return info, u


def _store_head(path: str) -> dict:
    if not os.path.exists(path):
        fail(f"missing store {path}")
    with open(path) as f:
        h = json.loads(f.readline())
    if "header" not in h:
        fail(f"{path}: no header line")
    return h["header"]


def p7_push(src, rcb_dir: str, k: int = RCB_K, want_layer: int = 7, want_strength=0.05) -> Tuple[dict, np.ndarray]:
    """random_config_baseline's draw k, rebuilt with RCB's own functions; bit-exact checks against draws.json and the
    draw's val / test store headers."""
    import random_config_baseline as RCB
    dp = os.path.join(rcb_dir, "draws.json")
    if not os.path.exists(dp):
        fail(f"random_config_baseline draws.json missing at {dp} (P7 must be the RCB draw)")
    dj = json.load(open(dp))
    st = dj["settings"]
    s4 = json.load(open(src.p("step4.json")))
    layers, strengths, rows = RCB.search_space(s4)
    draws = RCB.draw_configs(int(st["rcb_seed"]), int(st["n_draws"]), layers, strengths)
    d, u = RCB.build_vectors(TS.load_deltas(src, "fit"), [draws[k]], rows)[0]
    rec = [x for x in dj["draws"] if int(x["k"]) == k]
    if len(rec) != 1:
        fail(f"RCB draws.json has no draw k={k}")
    rec = rec[0]
    probs = []
    if int(d["layer"]) != int(want_layer) or RCB.skey(d["strength"]) != RCB.skey(want_strength):
        probs.append(f"draw k={k} is L{d['layer']} {d['strength']}, expected L{want_layer} {want_strength}")
    for f in ("layer", "dir_seed", "arm", "vec_sha"):
        if rec[f] != d[f]:
            probs.append(f"{f}: rebuilt {d[f]!r} != draws.json {rec[f]!r}")
    if float(rec["alpha"]) != float(d["alpha"]) or float(rec["vec_norm"]) != float(d["vec_norm"]):
        probs.append(f"alpha / vec_norm: rebuilt {d['alpha']!r}/{d['vec_norm']!r} != {rec['alpha']!r}/{rec['vec_norm']!r}")
    stores = {}
    for split in ("val", "test"):
        p = os.path.join(rcb_dir, "gens", f"{split}_{d['arm']}.jsonl")
        h = _store_head(p).get("steering") or {}
        if h.get("vec_sha") != d["vec_sha"] or float(h.get("alpha")) != float(d["alpha"]) or \
                int(h.get("layer")) != int(d["layer"]):
            probs.append(f"{p}: header steering {h} disagrees with the rebuilt draw")
        stores[split] = p
    if probs:
        fail("P7 is not the RCB draw: " + " | ".join(probs))
    info = dict(name="P7", layer=int(d["layer"]), strength=d["strength"], dir_seed=int(d["dir_seed"]),
                draw_seed=int(st["rcb_seed"]), alpha=float(d["alpha"]), vec_norm=float(d["vec_norm"]),
                hn=float(d["mean_h_norm"]), hn_source="deltas_fit (random_config_baseline draw k=%d)" % k,
                displacement=float(d["displacement"]), vec_sha=d["vec_sha"], rcb_arm=d["arm"], rcb_k=k,
                rcb_val=stores["val"], rcb_test=stores["test"])
    return info, u


PUSH_SPEC_KEYS = ("name", "layer", "strength", "alpha", "vec_norm", "vec_sha", "dir_seed", "draw_seed", "hn",
                  "displacement")


def push_spec(p: Optional[dict]) -> Optional[dict]:
    return None if p is None else {k: p[k] for k in PUSH_SPEC_KEYS}


def push_key(p: dict) -> str:
    return K.cfg_hash(push_spec(p))[:8]


def zero_push(layer: int, D: int, name: str = "Z") -> dict:
    u = np.zeros(D, np.float32)
    return dict(name=name, layer=int(layer), strength=0.0, alpha=1.0, vec_norm=0.0, vec_sha=TE.vsha(u), dir_seed=-1,
                draw_seed=-1, hn=0.0, displacement=0.0, vec=u)


# -------------------------------------------------------------------------------------------------------- edits
def load_e1_pick(te_dir: str, expect: Optional[str] = E1_PICK) -> Tuple[dict, dict]:
    """think_edit E1 lp_barry pick, rebuilt from the cache sums + the stored LP solve; verified against the pick's
    val / test store headers."""
    p = os.path.join(te_dir, "e1.json")
    if not os.path.exists(p):
        fail(f"think_edit e1.json missing at {p}")
    e1 = json.load(open(p))
    pk = (e1.get("picks") or {}).get("lp_barry")
    if not pk:
        fail("think_edit E1 has no lp_barry pick")
    if expect is not None and pk["name"] != expect:
        fail(f"think_edit E1 lp_barry pick is {pk['name']!r}, this stage was commissioned for {expect!r}")
    L = int(pk["layer"])
    sp = os.path.join(te_dir, "cache", "fit", "sums.npz")
    if not os.path.exists(sp):
        fail(f"think_edit cache sums missing at {sp}")
    sums = dict(np.load(sp))
    u = TE.unit(TE.dim_vec(sums, L, "div")[0])
    keys = [x["key"] for x in e1.get("lp") or [] if x.get("variant") == pk["variant"] and
            int(x["key"]["layer"]) == L and float(x["key"]["eps_frac"]) == float(pk["eps_frac"]) and
            int(x["key"]["k"]) == int(pk["k"])]
    if len(keys) != 1:
        fail(f"E1 LP key for {pk['name']}: {len(keys)} matches in e1.json")
    lp = os.path.join(te_dir, "e1", "lp", f"L{L}_{K.cfg_hash(keys[0])}.npz")
    if not os.path.exists(lp):
        fail(f"E1 LP solve missing at {lp}")
    v, _ = LPP.load_npz(lp)
    if v is None:
        fail(f"E1 LP solve {lp} failed (no v)")
    row = dict(kind="lp", name=pk["name"], arm="lp_barry", variant=pk["variant"], layer=L, u=u,
               v=np.asarray(v, np.float32), scale=float(pk["scale"]), strength=float(pk["strength"]),
               eps_frac=float(pk["eps_frac"]), k=int(pk["k"]), lp_file=os.path.basename(lp))
    want = TE.vsha(row["u"], row["v"])
    stores = {}
    for split in ("val", "test"):
        sp_ = os.path.join(te_dir, "gens", f"{split}_e1_{pk['name']}.jsonl")
        h = _store_head(sp_).get("steering") or {}
        if h.get("vec_sha") != want or float(h.get("scale")) != row["scale"] or int(h.get("layer")) != L:
            fail(f"E1 pick rebuilt (vec_sha {want}, scale {row['scale']}) != stored {sp_} header {h}")
        stores[split] = sp_
    return row, dict(stores=stores, pick=pk, val_acc=(pk.get("val") or {}).get("acc"),
                     test_acc=(((e1.get("test") or {}).get("lp_barry") or {}).get("summary") or {}).get("acc"))


def load_op_pick(op_dir: str, expect: Optional[str] = OP_PICK) -> Tuple[dict, dict]:
    """onpolicy_edit op_ridge_last pick, rebuilt from its stored full-rank fit (ridge/last/fits/*.npz) truncated to
    the pick's k; verified against the pick's val / test store headers (edit_sha)."""
    p = os.path.join(op_dir, "select_last.json")
    if not os.path.exists(p):
        fail(f"onpolicy_edit select_last.json missing at {p}")
    arm = (json.load(open(p)).get("arms") or {}).get("op_ridge_last") or {}
    best = (arm.get("selection") or {}).get("best")
    vr = [r for r in arm.get("val") or [] if r.get("name") == best]
    if not best or len(vr) != 1:
        fail(f"op_ridge_last pick {best!r} not found among its val rows")
    if expect is not None and best != expect:
        fail(f"op_ridge_last pick is {best!r}, this stage was commissioned for {expect!r}")
    vr = vr[0]
    stores, want = {}, None
    for split in ("val", "test"):
        c = []
        for f in sorted(glob.glob(os.path.join(op_dir, "gens", f"{split}_ridge_{best}_*.jsonl"))):
            h = _store_head(f).get("steering") or {}
            if h.get("name") == best and h.get("random_of") is None and "__lgconfirm" not in f:
                c.append((f, h))
        if len(c) != 1:
            fail(f"op pick {best}: {len(c)} {split} stores")
        stores[split] = c[0][0]
        if want is not None and c[0][1]["edit_sha"] != want:
            fail("op pick: val / test stores disagree on edit_sha")
        want = c[0][1]["edit_sha"]
    L = int(vr["layers"][0])
    hit = []
    for f in sorted(glob.glob(os.path.join(op_dir, "ridge", "last", "fits", "*.npz"))):
        z = np.load(f, allow_pickle=False)
        if float(json.loads(str(z["info"])).get("lam", -1)) != float(vr["lam"]):
            continue
        dW, U = z["dW"].astype(np.float32).astype(np.float64), z["U"].astype(np.float32).astype(np.float64)
        e = RG.truncate(dW, U, vr["k"])
        if RE.edits_sha({L: e}) == want:
            hit.append((f, e))
    if len(hit) != 1:
        fail(f"op pick {best}: {len(hit)} stored fits reproduce edit_sha {want}")
    row = dict(kind="ridge", name=best, arm="op_ridge_last", key=vr["key"], target=vr.get("target"),
               variant=vr.get("variant"), round=vr.get("round"), lam=vr["lam"], k=vr["k"],
               strength=float(vr["strength"]), layers=[L], edits={L: hit[0][1]}, fit_file=os.path.basename(hit[0][0]))
    test = (arm.get("test") or {}).get("summary") or {}
    return row, dict(stores=stores, pick={k: v for k, v in vr.items() if k != "tf"}, val_acc=(vr.get("val") or {}).get("acc"),
                     test_acc=test.get("acc"), edit_sha=want)


def edit_spec(row: Optional[dict]) -> Optional[dict]:
    if row is None:
        return None
    if row["kind"] == "lp":
        return dict(kind="lp", name=row["name"], layer=int(row["layer"]), scale=float(row["scale"]),
                    vec_sha=TE.vsha(row["u"], row["v"]), tag=row.get("tag"))
    return dict(kind="ridge", name=row["name"], key=row["key"], layers=sorted(int(l) for l in row["edits"]),
                strength=float(row["strength"]), k=str(row.get("k")), lam=row.get("lam"),
                edit_sha=RE.edits_sha(row["edits"]), tag=row.get("tag"))


def zero_edit(row: dict) -> dict:
    """The same edit at zero strength (LP scale 0 / ridge strength 0): its push is exactly 0."""
    z = dict(row)
    if row["kind"] == "lp":
        z["scale"] = 0.0
    else:
        z["strength"] = 0.0
    return z


# --------------------------------------------------------------------------------------------------- composition
def steering_parts(edit: Optional[dict], push: Optional[dict]):
    """-> (list of Steering, list of (layer, tap fn)). The edit's objects are exactly think_edit.gen_arm's (LP) /
    ridge_edit.steering_for's (ridge); the push is think_steer.const_steering's AddVector."""
    from steering.interventions import AddVector, Steering
    sts, taps = [], []
    if edit is not None:
        if edit["kind"] == "lp":
            prov = M.LPDelta(edit["u"], edit["v"], edit["scale"])
            sts.append(Steering(int(edit["layer"]), M.GenEdit(provider=prov, positions="generated")))
            taps.append((int(edit["layer"]), prov.tap))
        else:
            provs, s2 = RE.steering_for(edit)
            sts += list(s2)
            taps += [(int(l), p.tap) for l, p in provs.items() if p.needs_tap]
    if push is not None:
        sts.append(Steering(int(push["layer"]), AddVector(np.asarray(push["vec"], np.float32), float(push["alpha"]),
                                                          "generated")))
    if len({s.layer for s in sts}) != len(sts):
        fail(f"edit and push share a layer ({[s.layer for s in sts]}): no composition defined")
    return sts, taps


@contextlib.contextmanager
def installed(b, taps):
    for l, fn in taps:
        M.add_tap(b, l, fn)
    try:
        yield
    finally:
        M.clear_taps(b)


@contextlib.contextmanager
def override(mod, name: str, fn):
    old = getattr(mod, name)
    setattr(mod, name, fn)
    try:
        yield
    finally:
        setattr(mod, name, old)


# ---------------------------------------------------------------------------------------------------------- runs
def make_run(family: str, label: str, edit: Optional[dict], push: Optional[dict], edit_tag=None, push_tag=None,
             extra: Optional[dict] = None) -> dict:
    es, ps = edit_spec(edit), push_spec(push)
    spec = dict(type=STAGE, v=SP_VERSION, family=family, label=label, edit=es, push=ps, **(extra or {}))
    h = K.cfg_hash(dict(v=SP_VERSION, e=es, p=ps, x=extra or {}))[:8]
    return dict(name=f"sp_{label}_{h}", family=family, label=label, edit=edit, push=push, spec=spec,
                edit_tag=edit_tag, push_tag=push_tag)


def stack_runs(edits: Sequence[Tuple[str, dict]], pushes: Sequence[dict], optional: bool) -> List[dict]:
    """Runs 1-6 (each edit x each push, stacked) then, if `optional`, 7-8 (each non-P7 push alone; P7 alone is the
    RCB store) and 9-10 (each edit alone under this stage's batching)."""
    out = []
    for en, e in edits:
        for p in pushes:
            out.append(make_run("stack", f"{en}_{p['name']}", e, p, en, p["name"]))
    if optional:
        for p in pushes:
            if p["name"] != "P7":
                out.append(make_run("push_alone", p["name"], None, p, None, p["name"]))
        for en, e in edits:
            out.append(make_run("edit_alone", en, e, None, en, None))
    return out


# --------------------------------------------------------------------------------------------- teacher forcing
def tf_capture(b, items: List[dict], on_seqs: Dict[str, List[int]], push: Optional[dict], L: int, ctl: set, a,
               fw: dict, led=None, on_pass: bool = True) -> dict:
    """think_edit.step_cache's FIT computation restricted to layer L (the last layer), with the push (if any) applied to
    every thinking-OFF teacher-forced pass at positions >= the answer start (te_mlx.MaskedEdit of a ConstDelta: the
    AddVector arithmetic at exactly the positions 'generated' steering edits). The ON pass (on prompt + trace +
    </think> + answer) is never pushed. Labels (change = OFF top-1 != the forced ON token), the sampled positions
    (te_core.sample_positions, item_rng(pos_seed, id)), the states / down_proj inputs at the sampled positions and the
    DIM / norm sums at L are computed exactly as step_cache does (same functions, same chunking). -> dict."""
    import mlx.core as mx
    last = b.num_layers - 1
    if L != last:
        fail(f"tf_capture: layer {L} is not the last layer {last}")
    rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in items]
    edit = None if push is None else (int(push["layer"]), M.ConstDelta(np.asarray(push["vec"], np.float32),
                                                                       float(push["alpha"])))
    lab = {r: {} for r in range(len(items))}
    want_all = {r: np.arange(items[r]["n"]) for r in range(len(items))}

    def ch_a(idx, s, e, H, A):
        hits = M.chunk_hits(rows, idx, s, e, want_all)
        if not hits:
            return
        X = M.gather(H[last], hits)
        tg = [rows[i].seq[rows[i].start + j + 1] for (_, i, j, _) in hits]
        st = M.head_stats(b.lm, X, tg, want_rank=True)
        for q, (_, i, j, _) in enumerate(hits):
            for kk, vv in st.items():
                lab[i].setdefault(kk, np.zeros(items[i]["n"], vv.dtype))[j] = vv[q]

    st_ = led.stage("refit_tf.labels", "gpu") if led is not None else contextlib.nullcontext()
    with st_:
        M.tf_forward(b, rows, ch_a, edit=edit, **fw)
    off_ = [0]
    L_ = {k: [] for k in ("target", "top1", "top2", "lp_t", "lp1", "lp2", "rank", "div", "agree", "excl")}
    sel = {k: [] for k in ("item", "j", "div", "target", "top1", "top2", "lp_t", "lp1", "lp2")}
    div_js, all_js = {}, {}
    for r, it in enumerate(items):
        tg = np.asarray(rows[r].seq[rows[r].start + 1:rows[r].start + 1 + it["n"]], np.int64)
        dv, ag, ex = K.label_masks(tg, lab[r]["top1"], ctl)
        for kk, vv in (("target", tg), ("div", dv), ("agree", ag), ("excl", ex)):
            L_[kk].append(vv)
        for kk in ("top1", "top2", "lp_t", "lp1", "lp2", "rank"):
            L_[kk].append(lab[r][kk])
        off_.append(off_[-1] + it["n"])
        div_js[r], all_js[r] = np.flatnonzero(dv), np.flatnonzero(dv | ag)
        jd, ja = K.sample_positions(dv, ag, K.item_rng(a.pos_seed, it["id"]), a.max_div_per_item,
                                    a.max_agree_per_item, a.min_agree_per_item)
        for j in np.sort(np.concatenate([jd, ja])):
            sel["item"].append(r)
            sel["j"].append(int(j))
            sel["div"].append(bool(dv[j]))
            sel["target"].append(int(tg[j]))
            for kk in ("top1", "top2", "lp_t", "lp1", "lp2"):
                sel[kk].append(lab[r][kk][j])
    sel = {k: np.asarray(v) for k, v in sel.items()}
    P = len(sel["item"])
    sel_js: Dict[int, list] = {}
    for r, j in zip(sel["item"], sel["j"]):
        sel_js.setdefault(int(r), []).append(int(j))
    sel_js = {r: np.asarray(v) for r, v in sel_js.items()}
    sidx = {(int(r), int(j)): p_ for p_, (r, j) in enumerate(zip(sel["item"], sel["j"]))}
    D = b.hidden_size
    Hb = np.zeros((P, D), np.uint16)
    Ab: Dict[str, np.ndarray] = {}
    sums: dict = {}

    def ch_b(idx, s, e, H, A, side="off", rws=rows):
        hs = M.chunk_hits(rws, idx, s, e, sel_js)
        if side == "off" and hs:
            ps = np.array([sidx[(i, j)] for (_, i, j, _) in hs])
            Hb[ps] = TE.to_bits(M.gather(H[L], hs))
            x = TE.to_bits(M.gather(A[L], hs))
            if "a" not in Ab:
                Ab["a"] = np.zeros((P, x.shape[1]), np.uint16)
            Ab["a"][ps] = x
        hd = M.chunk_hits(rws, idx, s, e, div_js)
        ha = M.chunk_hits(rws, idx, s, e, all_js)
        TE._acc_sum(mx, M.gather(H[L], hd), sums, f"{side}_div", L)
        TE._acc_sum(mx, M.gather(H[L], ha), sums, f"{side}_all", L)
        mx.eval([v[0] for v in sums.values()] + [v[1] for v in sums.values()])

    st_ = led.stage("refit_tf.capture_off", "gpu") if led is not None else contextlib.nullcontext()
    with st_:
        M.tf_forward(b, rows, ch_b, cap_layers=[L], tap_layers=[L], edit=edit, **fw)
    if on_pass:
        on_rows = [M.TFRow(on_seqs[it["id"]], it["on_start"], it["n"]) for it in items]
        st_ = led.stage("refit_tf.capture_on", "gpu") if led is not None else contextlib.nullcontext()
        with st_:
            M.tf_forward(b, on_rows, lambda *z: ch_b(*z, side="on", rws=on_rows), cap_layers=[L], **fw)
    lab_all = {k: np.concatenate(v) if v else np.zeros(0) for k, v in L_.items()}
    return dict(items=items, offsets=np.asarray(off_), labels=lab_all, sel=sel, H=Hb,
                A=Ab.get("a", np.zeros((P, 0), np.uint16)), sums=sums, L=L, on_pass=on_pass)


def subset_sel(items: List[dict], sel: dict, keep: Sequence[int]) -> Tuple[List[dict], dict, np.ndarray]:
    """Items `keep` (indices, sorted) of a think_edit cache and their sampled positions, item indices remapped ->
    (items, sel, the positions' indices in the full sel). keep = all items -> sel unchanged."""
    keep = sorted(int(k) for k in keep)
    rm = {r: q for q, r in enumerate(keep)}
    pos = np.flatnonzero(np.isin(sel["item"], keep))
    sub = {k: np.asarray(v)[pos] for k, v in sel.items()}
    sub["item"] = np.asarray([rm[int(r)] for r in sub["item"]], dtype=np.asarray(sel["item"]).dtype)
    return [items[r] for r in keep], sub, pos


def tf_keys_capture(b, items: List[dict], sel: dict, push: Optional[dict], L: int, fw: dict, led=None) -> dict:
    """refit_tf 'keys' mode (default, rev 2): ONE thinking-OFF teacher-forced pass over think_edit's cached fit rows with
    the push installed (MaskedEdit(ConstDelta) at positions >= the answer start = the 'generated' positions), capturing
    the layer-L down_proj inputs (the LP's keys) and states at the cache's OWN sampled positions. Labels, positions,
    the DIM direction and the norms are NOT recomputed (the stored, clean cache values are used). Same rows, same
    batching (te_mlx.tf_forward) and same gather as think_edit.step_cache -> no push == the stored arrays bit-exact."""
    rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in items]
    edit = None if push is None else (int(push["layer"]), M.ConstDelta(np.asarray(push["vec"], np.float32),
                                                                       float(push["alpha"])))
    P = len(sel["item"])
    sel_js: Dict[int, list] = {}
    for r, j in zip(sel["item"], sel["j"]):
        sel_js.setdefault(int(r), []).append(int(j))
    sel_js = {r: np.asarray(v) for r, v in sel_js.items()}
    sidx = {(int(r), int(j)): p_ for p_, (r, j) in enumerate(zip(sel["item"], sel["j"]))}
    Hb = np.zeros((P, b.hidden_size), np.uint16)
    Ab: Dict[str, np.ndarray] = {}

    def ch(idx, s, e, H, A):
        hs = M.chunk_hits(rows, idx, s, e, sel_js)
        if not hs:
            return
        ps = np.array([sidx[(i, j)] for (_, i, j, _) in hs])
        Hb[ps] = TE.to_bits(M.gather(H[L], hs))
        x = TE.to_bits(M.gather(A[L], hs))
        if "a" not in Ab:
            Ab["a"] = np.zeros((P, x.shape[1]), np.uint16)
        Ab["a"][ps] = x
    st_ = led.stage("refit_tf.keys_off", "gpu") if led is not None else contextlib.nullcontext()
    with st_:
        M.tf_forward(b, rows, ch, cap_layers=[L], tap_layers=[L], edit=edit, **fw)
    return dict(H=Hb, A=Ab.get("a", np.zeros((P, 0), np.uint16)))


def save_tf_cache(d: str, cap: dict, excl: dict, cfg: dict) -> dict:
    """think_edit's cache layout (layer L only): h_L / a_L .npy, labels.npz, sel.npz, sums.npz, meta.json; a
    te.Split / think_edit.load_sums reads it unchanged."""
    L, sel, lab = cap["L"], cap["sel"], cap["labels"]
    os.makedirs(d, exist_ok=True)
    RG.save_npy_atomic(os.path.join(d, f"h_L{L}.npy"), cap["H"])
    RG.save_npy_atomic(os.path.join(d, f"a_L{L}.npy"), cap["A"])
    RG.save_npz_atomic(os.path.join(d, "labels.npz"), offsets=cap["offsets"], **lab)
    RG.save_npz_atomic(os.path.join(d, "sel.npz"), **sel)
    arr = {}
    for (key, l), (sv, nv, cnt) in cap["sums"].items():
        arr[f"{key}_sum_L{l}"] = np.array(sv)
        arr[f"{key}_norm_L{l}"] = np.array(float(nv.item()))
        arr[f"{key}_n_L{l}"] = np.array(cnt)
    RG.save_npz_atomic(os.path.join(d, "sums.npz"), num_layers=np.array(L + 1), **arr)
    P = len(sel["item"])
    items = cap["items"]
    stats = dict(n_items=len(items), excluded=excl, n_positions=int(cap["offsets"][-1]), n_div=int(lab["div"].sum()),
                 n_agree=int(lab["agree"].sum()), n_excluded_control=int(lab["excl"].sum()), n_sel=P,
                 n_sel_div=int(sel["div"].sum()) if P else 0, truncated=int(sum(it["truncated"] for it in items)))
    K.write_json(os.path.join(d, "meta.json"), dict(items=items, stats=stats, layers_lp=[L], complete=True, cfg=cfg))
    return stats


def change_stats(labels: dict, digits: set) -> dict:
    """Teacher-forced 'fork' statistics: change = OFF top-1 != the forced ON token; digit share = changes whose forced
    token or OFF top-1 is a digit token (te_onpolicy.item_stats' rule)."""
    dv = np.asarray(labels["div"], bool)
    tg, t1 = np.asarray(labels["target"]), np.asarray(labels["top1"])
    dig = (np.isin(tg, sorted(digits)) | np.isin(t1, sorted(digits))) if digits else np.zeros(len(dv), bool)
    n = int(len(dv))
    return dict(n_positions=n, n_change=int(dv.sum()), change_rate=float(dv.mean()) if n else None,
                digit_share_of_changes=float((dv & dig).sum() / dv.sum()) if dv.any() else None)


# ------------------------------------------------------------------------------------------------------- report
def acc_vec(recs, ids, n, cm):
    return C.per_item(recs, ids, n, "correct", cm)


def score_cell(val_path: Optional[str], test_path: Optional[str], vids, tids, n: int, gate: dict, cm: int) -> dict:
    """Val on the 800-token gate scorer (rcb_rescore.val_records), test at the matched cap; per split acc, loop /
    cap-hit rates and mean tokens; per-item test accuracy for the paired statistic."""
    out = dict(val=None, test=None, test_acc_items=None, val_gate=None)
    if val_path and os.path.exists(val_path):
        vr, vinfo = RS.val_records(val_path, vids, n, gate, cm)
        out["val_gate"] = vinfo
        if vr is not None:
            out["val"] = C.summarize(vr, vids, n, cm)
    if test_path and os.path.exists(test_path):
        tr, _ = RS.test_records(test_path, tids, n)
        if tr is not None:
            out["test"] = C.summarize(tr, tids, n, cm)
            out["test_acc_items"] = acc_vec(tr, tids, n, cm)
    return out


def paired(a_items, b_items, n_boot: int) -> Optional[dict]:
    """The project's paired statistic: think_core.bootstrap_diff (item-level paired bootstrap, percentile 95% CI)."""
    if a_items is None or b_items is None:
        return None
    return C.bootstrap_diff(a_items, b_items, n_boot)


def median(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def copy_args(a, **kw):
    a2 = copy.copy(a)
    for k, v in kw.items():
        setattr(a2, k, v)
    return a2

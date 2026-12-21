"""answer_start_edits helpers (stage answer_start_edits; README research-notes/patches/answer_start_edits/
README.md). CPU-testable: MLX is imported lazily, inside the functions that run forwards.

  position     AnswerStartEdit = te_mlx.GenEdit (the delta-provider Intervention every fitted edit is installed with)
               whose span is EXACTLY think_steer.AnswerStartRowAdd's / think_followups' fu_mlx.AnswerStartAdd's: the last
               column of the prefill call that holds the last prompt token (phase "final"); no "chunk", no "decode"
               position. Arithmetic = GenEdit's (h + provider.delta(h)) on that column, so with a ConstDelta provider it
               is AddVector's ((v * alpha) cast to h.dtype, then h + that) = AnswerStartAdd bit for bit.
  edits        the four stored picks, rebuilt from disk and verified against their stored val / test store headers
               (vec_sha / edit_sha), the pick names hard-asserted:
                 e1   think_edit E1 lp_barry      lpb_L27_e0.1_k8_s0.2   te_stack.load_e1_pick (LPDelta at L27)
                 rb   ridge_edit ridge_b resid    br_l0.2_kfull_s4       load_rb_pick (RidgeDelta 'resid', dense, L27)
                 op   onpolicy_edit op_ridge_last last_r0_d_l0.2_k64_s4  te_stack.load_op_pick (RidgeDelta 'down', L27)
                 jlp  onpolicy_edit op_jlp        opjlp_d2_e1_x2         load_jlp_pick (12 rank-1 'down' layers)
               A multi-layer edit (jlp) gets one AnswerStartEdit per layer: each layer's part only at the answer start.
  multiplier   m scales the edit's fitted push: LP scale * m, ridge strength * m (m = 1 is the stored edit exactly;
               m = 0 pushes exactly 0).
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(os.path.dirname(HERE), "think_followups"), os.path.join(os.path.dirname(HERE), "think"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import think_core as C          # noqa: E402
import think_steer as TS        # noqa: E402
import think_edit as TE          # noqa: E402
import te_core as K             # noqa: E402
import te_mlx as M              # noqa: E402
import te_lp_pool as LPP        # noqa: E402
import ridge_edit as RE         # noqa: E402
import te_onpolicy as OP        # noqa: E402
import te_onpolicy_mlx as OM    # noqa: E402
import te_stack as SK           # noqa: E402
import fu_core as F             # noqa: E402

RG, RM, RS = RE.RG, RE.RM, SK.RS
STAGE = "answer_start_edits"
ASE_VERSION = 1
MODES = ("answer_start", "generated")
EDIT_KEYS = ("e1", "rb", "op", "jlp")
PICKS = dict(e1="lpb_L27_e0.1_k8_s0.2", rb="br_l0.2_kfull_s4", op="last_r0_d_l0.2_k64_s4", jlp="opjlp_d2_e1_x2")
LABELS = dict(e1="E1 Barry LP (teacher-forced; think_edit lp_barry)",
              rb="ridge_b two-stage residual (teacher-forced; ridge_edit b_resid)",
              op="on-policy ridge (onpolicy_edit op_ridge_last)",
              jlp="on-policy J-lens LP (onpolicy_edit op_jlp, 12 layers)")
DEFAULT_MULTS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)     # last-layer edits (e1, rb, op): m = 32 reaches the oracle's scale
DEFAULT_MULTS_MULTI = (1.0, 2.0, 4.0, 8.0)          # multi-layer edits (jlp): already oracle-sized at m = 1
MULTI_LAYER_KEYS = ("jlp",)


def fail(msg: str):
    raise SystemExit(f"ANSWER_START_EDITS_FAIL {msg}")


@contextlib.contextmanager
def as_fail(what: str):
    """Re-raise another stage's loud failure (STACK_PILOT_FAIL from te_stack's loaders, ...) as this stage's."""
    try:
        yield
    except SystemExit as e:
        msg = "" if e.code is None else str(e.code)
        if msg.startswith("ANSWER_START_EDITS_FAIL"):
            raise
        fail(f"{what}: {msg}")


def parse_mults(s: str) -> List[float]:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if x:
            out.append(float(x))
    if not out or len(set(out)) != len(out):
        fail(f"--ase-mults {s!r}: empty or repeated")
    return sorted(out)                  # grid order = ascending m (the selection gate's tie-break: fewer tokens, then smaller m)


def parse_edits(s: str) -> List[str]:
    out = [x.strip() for x in str(s).split(",") if x.strip()]
    bad = [x for x in out if x not in EDIT_KEYS]
    if bad or not out or len(set(out)) != len(out):
        fail(f"--ase-edits {s!r}: unknown {bad} (choose from {EDIT_KEYS}) or empty / repeated")
    return out


# ------------------------------------------------------------------------------------------------------ position
@dataclass(eq=False)
class AnswerStartEdit(M.GenEdit):
    """te_mlx.GenEdit at the answer-start position ONLY (think_steer.AnswerStartRowAdd's / fu_mlx.AnswerStartAdd's
    span): phase "final" -> the last column (the last prompt token); "chunk" / "decode" -> untouched. phase None (an
    unknown caller) follows the same rule as AnswerStartAdd: seq_len > 1 -> the last column, seq_len 1 -> untouched."""

    def span(self, seq_len: int, phase: Optional[str] = None) -> Optional[str]:
        if phase == "final" or (phase is None and seq_len > 1):
            return "last"
        return None


def steering_parts(edit: dict, mode: str):
    """-> (list of Steering, list of (layer, tap fn)). mode "generated" = exactly the original stages' objects
    (think_edit.gen_arm's LPDelta + GenEdit; ridge_edit.steering_for's RidgeDelta + GenEdit); "answer_start" = the same
    providers inside AnswerStartEdit, one per edited layer."""
    from steering.interventions import Steering
    if mode not in MODES:
        fail(f"unknown position mode {mode!r}")
    cls = AnswerStartEdit if mode == "answer_start" else M.GenEdit
    if edit["kind"] == "lp":
        prov = M.LPDelta(edit["u"], edit["v"], edit["scale"])
        return [Steering(int(edit["layer"]), cls(provider=prov, positions="generated"))], [(int(edit["layer"]), prov.tap)]
    provs = RM.providers(edit["edits"], edit["strength"], edit["key"])
    sts = [Steering(int(l), cls(provider=p, positions="generated")) for l, p in provs.items()]
    return sts, [(int(l), p.tap) for l, p in provs.items() if p.needs_tap]


def scaled(edit: dict, m: float) -> dict:
    """The edit with its fitted push times m (LP scale * m; ridge strength * m). m == 1 returns the stored value
    unchanged (bit-identical providers)."""
    e = dict(edit)
    m = float(m)
    if edit["kind"] == "lp":
        e["scale"] = float(edit["scale"]) if m == 1.0 else float(edit["scale"]) * m
    else:
        e["strength"] = float(edit["strength"]) if m == 1.0 else float(edit["strength"]) * m
    e["mult"] = m
    return e


def edit_layers(edit: dict) -> List[int]:
    return [int(edit["layer"])] if edit["kind"] == "lp" else sorted(int(l) for l in edit["edits"])


# --------------------------------------------------------------------------------------------------------- edits
def _head(path: str) -> dict:
    return SK._store_head(path)


def check_header(row: dict, stores: Dict[str, str]) -> None:
    """The stored headers' strength / key / layers must equal the rebuilt row's (not only the arrays' sha)."""
    for sp, f in stores.items():
        h = _head(f).get("steering") or {}
        miss = [x for x in ("strength", "key", "layers") if h.get(x) is None]
        if miss:
            fail(f"{f}: header steering lacks {miss} (cannot check the rebuilt edit)")
        if float(h.get("strength")) != float(row["strength"]) or h.get("key") != row["key"] or \
                sorted(int(l) for l in h.get("layers") or []) != sorted(int(l) for l in row["edits"]):
            fail(f"{f}: header strength / key / layers {h.get('strength')} / {h.get('key')} / {h.get('layers')} "
                 f"!= the rebuilt {row['strength']} / {row['key']} / {sorted(row['edits'])}")


def _stores_by_name(gdir: str, name: str, field: str = "edit_sha") -> Tuple[Dict[str, str], str]:
    """The pick's val / test ridge stores (gens/<split>_ridge_<name>_<hash>.jsonl, header name == pick, not a random
    control, not a confirm rerun) and their common edit_sha."""
    stores, want = {}, None
    for split in ("val", "test"):
        c = []
        for f in sorted(glob.glob(os.path.join(gdir, f"{split}_ridge_{name}_*.jsonl"))):
            h = _head(f).get("steering") or {}
            if h.get("name") == name and h.get("random_of") is None and "__lgconfirm" not in f:
                c.append((f, h))
        if len(c) != 1:
            fail(f"pick {name}: {len(c)} {split} stores in {gdir}")
        stores[split] = c[0][0]
        if want is not None and c[0][1].get(field) != want:
            fail(f"pick {name}: val / test stores disagree on {field}")
        want = c[0][1].get(field)
    if not want:
        fail(f"pick {name}: stores carry no {field}")
    return stores, want


def load_rb_pick(re_dir: str, expect: Optional[str] = PICKS["rb"]) -> Tuple[dict, dict]:
    """ridge_edit ridge_b pick (default b_resid's br_l0.2_kfull_s4): its stored full-rank fit (ridge_b/fits/*.npz,
    the pick's lambda and key kind) truncated to the pick's k, verified against the pick's val / test store headers
    (edit_sha). Exactly one stored fit must reproduce it."""
    p = os.path.join(re_dir, "ridge_b.json")
    if not os.path.exists(p):
        fail(f"ridge_edit ridge_b.json missing at {p}")
    j = json.load(open(p))
    if j.get("complete") is not True:
        fail(f"{p} is not complete")
    arms = j.get("arms") or {}
    hits = [(an, x) for an, x in arms.items() if (x.get("pick") or {}).get("name") == expect] if expect else \
        [("b_resid", arms.get("b_resid") or {})]
    if len(hits) != 1 or not (hits[0][1].get("pick")):
        fail(f"ridge_b: no arm picked {expect!r} (picks: {[(an, (x.get('pick') or {}).get('name')) for an, x in arms.items()]})")
    arm, ad = hits[0]
    pk = ad["pick"]
    L = int(j["layer"])
    stores, want = _stores_by_name(os.path.join(re_dir, "gens"), pk["name"])
    found = []
    for f in sorted(glob.glob(os.path.join(re_dir, "ridge_b", "fits", "*.npz"))):
        z = np.load(f, allow_pickle=False)
        info = json.loads(str(z["info"]))
        if info.get("lam") is None or float(info["lam"]) != float(pk["lam"]):
            continue
        dW = z["dW"]
        if (pk["key"] == "resid") != (dW.shape[0] == dW.shape[1]):     # resid keys = h (D x D); down keys = F
            continue
        U = None if str(pk["k"]) == "full" else z["U"].astype(np.float32).astype(np.float64)
        e = RG.truncate(dW.astype(np.float32).astype(np.float64), U, pk["k"])
        if RE.edits_sha({L: e}) == want:
            found.append((f, e))
        del dW, U
    if len(found) != 1:
        fail(f"ridge_b pick {pk['name']}: {len(found)} stored fits reproduce edit_sha {want}")
    row = dict(kind="ridge", name=pk["name"], arm=arm, key=pk["key"], target=pk.get("target"),
               variant=pk.get("variant"), lam=pk["lam"], k=pk["k"], strength=float(pk["strength"]), layers=[L],
               edits={L: found[0][1]}, fit_file=os.path.basename(found[0][0]))
    check_header(row, stores)
    test = ((ad.get("test") or {}).get("summary") or {})
    return row, dict(stores=stores, edit_sha=want, val_acc=(ad.get("selection") or {}).get("best_acc"),
                     test_acc=test.get("acc"), pick={k: v for k, v in pk.items() if k not in ("tf", "val")},
                     source="ridge_edit ridge_b.json")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jlp_pick(op_dir: str, te_dir: str, expect: Optional[str] = PICKS["jlp"]) -> Tuple[dict, dict]:
    """onpolicy_edit op_jlp pick: u_l = think_edit's teacher-forced DIM at change positions (the cache sums the stage
    recorded: sha256 checked), v = the stored joint LP solve (jlp/op/lp/*.npz) split per layer (te_onpolicy.split_v),
    one rank-1 'down' edit per layer with a nonzero block (te_onpolicy_mlx.lp_edit); exactly one stored solve must
    reproduce the pick's stored edit_sha."""
    p = os.path.join(op_dir, "jlp_op.json")
    if not os.path.exists(p):
        fail(f"onpolicy_edit jlp_op.json missing at {p}")
    j = json.load(open(p))
    if j.get("complete") is not True:
        fail(f"{p} is not complete")
    ad = (j.get("arms") or {}).get("op_jlp") or {}
    pk = ad.get("pick")
    if not pk:
        fail("op_jlp has no pick")
    if expect is not None and pk["name"] != expect:
        fail(f"op_jlp pick is {pk['name']!r}, this stage was commissioned for {expect!r}")
    layers = [int(l) for l in j["layers"]]
    sp = os.path.join(te_dir, "cache", "fit", "sums.npz")
    if not os.path.exists(sp):
        fail(f"think_edit cache sums missing at {sp}")
    want_sums = (j.get("inputs") or {}).get("sums")
    if not want_sums:
        fail(f"{p} records no inputs.sums sha256 (cannot check the u_l source)")
    if file_sha256(sp) != want_sums:
        fail(f"{sp} sha256 differs from the sums op_jlp was fitted with ({want_sums[:12]})")
    sums = dict(np.load(sp))
    U = {l: TE.unit(TE.dim_vec(sums, l, "div")[0]) for l in layers}
    stores, want = _stores_by_name(os.path.join(op_dir, "gens"), pk["name"])
    found = []
    for f in sorted(glob.glob(os.path.join(op_dir, "jlp", "op", "lp", "*.npz"))):
        v, _ = LPP.load_npz(f)
        if v is None or v.ndim != 1 or len(v) % len(layers):
            continue
        Fd = len(v) // len(layers)
        vl = OP.split_v(v, layers, Fd)
        if sorted(vl) != sorted(int(l) for l in pk["layers"]):
            continue
        ed = {l: OM.lp_edit(U[l], vl[l]) for l in sorted(vl)}
        if RE.edits_sha(ed) == want:
            found.append((f, ed))
    if len(found) != 1:
        fail(f"op_jlp pick {pk['name']}: {len(found)} stored LP solves reproduce edit_sha {want}")
    row = dict(kind="ridge", name=pk["name"], arm="op_jlp", key=pk["key"], variant=pk.get("variant"), lam=None,
               k=pk.get("k"), strength=float(pk["strength"]), layers=sorted(found[0][1]), edits=found[0][1],
               delta_margin=pk.get("delta_margin"), eps_frac=pk.get("eps_frac"), lp_file=os.path.basename(found[0][0]))
    check_header(row, stores)
    test = ((ad.get("test") or {}).get("summary") or {})
    return row, dict(stores=stores, edit_sha=want, val_acc=((pk.get("val") or {}).get("acc")), test_acc=test.get("acc"),
                     pick={k: v for k, v in pk.items() if k not in ("tf", "val")}, source="onpolicy_edit jlp_op.json")


def load_edit(key: str, dirs: dict, expect: Optional[str]) -> Tuple[dict, dict]:
    """One pick (row, info); info has the stored every-position val / test stores. dirs: te, re, op."""
    if key == "e1":
        with as_fail("E1 lp_barry pick"):
            row, info = SK.load_e1_pick(dirs["te"], expect)
        info = dict(info, sha=TE.vsha(row["u"], row["v"]), source="think_edit e1.json")
    elif key == "op":
        with as_fail("op_ridge_last pick"):
            row, info = SK.load_op_pick(dirs["op"], expect)
        check_header(row, info["stores"])
        info = dict(info, sha=info["edit_sha"], source="onpolicy_edit select_last.json")
    elif key == "rb":
        row, info = load_rb_pick(dirs["re"], expect)
        info = dict(info, sha=info["edit_sha"])
    elif key == "jlp":
        row, info = load_jlp_pick(dirs["op"], dirs["te"], expect)
        info = dict(info, sha=info["edit_sha"])
    else:
        fail(f"unknown edit {key!r}")
    if expect is not None and row["name"] != expect:
        fail(f"edit {key}: rebuilt {row['name']!r} != commissioned {expect!r}")
    row["edit_key"] = key
    return row, info


def edit_spec(row: dict) -> dict:
    s = SK.edit_spec(row)
    s["edit_key"] = row.get("edit_key")
    if row["kind"] == "ridge":
        s["layers"] = edit_layers(row)
    return s


# ---------------------------------------------------------------------------------------------------------- runs
def make_run(key: str, base: dict, m: float, mode: str = "answer_start") -> dict:
    """One generation run: the BASE edit (stored pick) times m at `mode` positions. The name is content-keyed (base
    edit spec, m, mode, stage version), identical for val and test (length batching vouches a test run's short batch
    by the same arm's val store)."""
    bs = edit_spec(base)
    e = scaled(base, m)
    spec = dict(type=STAGE, v=ASE_VERSION, edit_key=key, edit=bs, mult=float(m), positions=mode,
                effective=dict(scale=e.get("scale"), strength=e.get("strength")))
    h = K.cfg_hash(dict(v=ASE_VERSION, e=bs, m=float(m), mode=mode))[:8]
    return dict(name=f"ase_{key}_m{float(m):g}_{h}", key=key, mult=float(m), mode=mode, edit=e, spec=spec)


# --------------------------------------------------------------------------------------------------- selection
def sel_row(name: str, summ: Optional[dict], order: int, mult: float) -> Optional[dict]:
    if summ is None:
        return None
    return dict(name=name, acc=float(summ["acc"]), mean_gen_tokens=float(summ["mean_gen_tokens"]),
                loop_rate=float(summ["loop_rate"]), cap_hit_rate=float(summ["cap_hit_rate"]), order=order, mult=mult)


def select(rows: Sequence[dict], base: dict, ratio_max: float) -> Tuple[Optional[dict], dict]:
    """think_followups' selection gate (fu_core.select_gate): max val accuracy s.t. mean tokens <= ratio_max x thinking-off,
    loop rate and cap-hit rate <= thinking-off's; the winner must STRICTLY beat thinking-off, else None (no edit).
    Ties: fewer mean tokens, then grid order (smaller m first)."""
    return F.select_gate(list(rows), base, ratio_max)


# ------------------------------------------------------------------------------------------------- logit checks
def tv_distance(la: np.ndarray, lb: np.ndarray) -> float:
    """Total-variation distance between the softmax distributions of two logit vectors (float64)."""
    def sm(x):
        x = np.asarray(x, np.float64)
        e = np.exp(x - x.max())
        return e / e.sum()
    return float(0.5 * np.abs(sm(la) - sm(lb)).sum())



def step_logits(b, prompt: Sequence[int], cont: Sequence[int], sts=None, taps=()) -> np.ndarray:
    """Next-token logits (float32) at the answer start (index 0: the 'final' call on the last prompt token) and after
    each forced continuation token (index k: 'decode' call k), on ONE row, reproducing the generation phases (a 'chunk'
    call over prompt[:-1], a 'final' call over the last prompt token, then single-token 'decode' calls on a KV cache)
    with `sts` installed on the backend's per-layer controls and `taps` on the down_proj inputs."""
    import mlx.core as mx
    from mlx_vlm.models.cache import make_prompt_cache
    from steering.backends import mlx_backend as MB
    prompt, cont = [int(t) for t in prompt], [int(t) for t in cont]
    if not prompt:
        fail("step_logits: empty prompt")
    out = []
    prev = MB._CURRENT_PHASE
    b._clear_controls()
    try:
        for st in sts or []:
            b._control(int(st.layer)).intervention = st.intervention
        with SK.installed(b, taps):
            cache = make_prompt_cache(b.lm)

            def call(toks, phase):
                MB._CURRENT_PHASE = phase
                o = b.lm(mx.array([toks]), cache=cache)
                lg = (o.logits if hasattr(o, "logits") else o)[0, -1].astype(mx.float32)
                mx.eval(lg)
                return np.array(lg)
            if len(prompt) > 1:
                call(prompt[:-1], "chunk")
            out.append(call(prompt[-1:], "final"))
            for t in cont:
                out.append(call([t], "decode"))
    finally:
        MB._CURRENT_PHASE = prev
        b._clear_controls()
    return np.stack(out)


def tf_logits(b, prompt: Sequence[int], cont: Sequence[int], edit: dict) -> np.ndarray:
    """Reference for the answer-start run: ONE no-cache forward of prompt + cont with the edit at the answer-start
    position ONLY (te_mlx.MaskedEdit on a one-position mask, the same providers / taps) -> logits at the answer start
    and after each continuation token (float32), aligned with step_logits."""
    import mlx.core as mx
    from steering.backends import mlx_backend as MB
    seq = [int(t) for t in prompt] + [int(t) for t in cont]
    st = len(prompt) - 1
    mask = mx.array(np.arange(len(seq))[None, :] == st)
    sts, taps = steering_parts(edit, "answer_start")
    prev = MB._CURRENT_PHASE
    b._clear_controls()
    try:
        for s in sts:
            b._control(int(s.layer)).intervention = M.MaskedEdit(provider=s.intervention.provider, mask=mask)
        with SK.installed(b, taps):
            MB._CURRENT_PHASE = None
            o = b.lm(mx.array([seq]))
            lg = (o.logits if hasattr(o, "logits") else o)[0, st:].astype(mx.float32)
            mx.eval(lg)
            return np.array(lg)
    finally:
        MB._CURRENT_PHASE = prev
        b._clear_controls()


# ------------------------------------------------------------------------------------------------------- report
def rcb_table(rcbd: str, cell) -> dict:
    """The fully random baseline (random_config_baseline, all draws): per-draw val / test acc, mean +- sd (ddof = 1)
    and median per split. cell(val_path, test_path) -> te_stack.score_cell dict."""
    dp = os.path.join(rcbd, "draws.json")
    if not os.path.exists(dp):
        fail(f"random_config_baseline draws.json missing at {dp}")
    dj = json.load(open(dp))
    rows = []
    for d in dj["draws"]:
        c = cell(os.path.join(rcbd, "gens", f"val_{d['arm']}.jsonl"), os.path.join(rcbd, "gens", f"test_{d['arm']}.jsonl"))
        rows.append(dict(k=d["k"], arm=d["arm"], layer=d["layer"], strength=d["strength"],
                         displacement=d["displacement"], val=(c["val"] or {}).get("acc"),
                         test=(c["test"] or {}).get("acc"), test_cap_hit=(c["test"] or {}).get("cap_hit_rate"),
                         test_loop=(c["test"] or {}).get("loop_rate"),
                         test_path=os.path.join(rcbd, "gens", f"test_{d['arm']}.jsonl")))
    agg = {sp: dict(RS.mean_sd([x[sp] for x in rows if x[sp] is not None]), median=SK.median([x[sp] for x in rows]))
           for sp in ("val", "test")}
    return dict(draws=rows, **agg)

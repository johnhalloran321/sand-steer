"""loopfix_08b rev 4h (USER APPROVED): OUR OWN thinking-off nudge N for Qwen3.5-0.8B by the sand_models SAND recipe,
reused by IMPORT ONLY (sand_models.py / sm_core.py / sm_mlx.py / think_core.py are not modified):

  nudge_fit     fit split (500): BASE thinking-off (card non-thinking setting, OFF_CARD, cap 8,192, stream b0);
                thinking-on only on the off-WRONG items, from the ASTRA-EDITED model (card think35, cap 32,768,
                stream on; base thinking-on loops). hard = base-off wrong AND edited-on right. v_hard[L] = mean over hard
                of h_L(on prompt + edited trace + "</think>\\n\\n") - h_L(off prompt) at the answer start, both captured
                on the BASE weights (the nudge is added to base thinking-off), with sand_models' own extraction
                (think_core.answer_start_sequences, sm_mlx.resid_at_last); mean ||h_off|| over all fit items
                (sand_models step_fit lines 975-991). -> nudge/capture.json, nudge/vectors.npz
  nudge_val     val split (150): base thinking-off (b0) + the grid (sm_core.grid: layers 6 / 9 / 13 / 16 x strengths
                raw / 0.2 / 0.4, alpha by sm_core.resid_alpha) + the plain v = 0 row, all on stream "nudge", one prefill
                per question (sand_models cfg_row / cfg_pass); then the EDITED thinking-on fallback on the union of the
                questions any of the 13 drafts fires on (cascade: no fallback is needed elsewhere)
  nudge_select  CPU: sand_models step_select's rule with sm_core's functions: rule 0 on the nudge alone; the SAND
                pick = the best SAND row that passes rule0_sand and beats plain-sample SAND -> nudge/val.json
  nudge_test    test (300): N's thinking-off draft(s) (the SAND pick, and the nudge pick if different) on stream
                "nudge", paired with the stored off-step rows A (b0) and B (plain, nudge stream); the edited-on
                fallback is REUSED from lean's stored rows and decoded only where any of the three SAND variants fires
                and lean has no row
  nudge_report  CPU: SAND with three draft-2 variants on the same base-off A, edited-on fallback: plain B, edited E,
                our nudge N; acc, fire, cascaded tokens, cap-hit, paired CIs -> nudge/sand3.{json,md}

Settings management: off-type rows run with S.smp["off"] = OFF_CARD (the off step's settings); edited-on rows run with
the registry settings lean used, so lean's stores are found by key (pass_spec hashes S.smp, both modes). Val
thinking-off rows carry sand_models' 800-token loop gate (St.row: split val, thinking off), as for every other model.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np


def _lf():
    """The RUNNING loopfix module (review 4h #10: loopfix.py runs as __main__; it registers itself as `loopfix`)."""
    import sys
    m = sys.modules.get("loopfix") or sys.modules.get("__main__")
    if m is None or not hasattr(m, "pass_off"):
        import loopfix as m
    return m


@contextlib.contextmanager
def off_settings(S, smp_off: Optional[dict]):
    """S.smp["off"] = smp_off for the duration (None = leave as is); restored after."""
    old = dict(S.smp["off"])
    if smp_off is not None:
        S.smp["off"] = dict(smp_off)
    try:
        yield
    finally:
        S.smp["off"] = old


def nd(S, *parts) -> str:
    return S.p("nudge", *parts)


def grid_rows(S, cap: dict) -> List[dict]:
    """sand_models.grid_rows on the variant's grid (sm_core.grid / layers_for of the registry entry)."""
    LF = _lf()
    SC = LF.SC
    G = []
    for g in SC.grid(S.name):
        g = dict(g)
        L = g["layer"]
        g["alpha"] = SC.resid_alpha(g["strength"], cap["v_norm"][str(L)], cap["mean_h_off_norm"][str(L)])
        g["vec_sha"] = cap["v_sha"][str(L)]
        G.append(g)
    return G


def load_capture(S):
    LF = _lf()
    p = nd(S, "capture.json")
    if not os.path.exists(p):
        LF.fail(f"{p} missing (run --step nudge_fit)")
    cap = json.load(open(p))
    z = np.load(nd(S, "vectors.npz"))
    vecs = {int(L): np.asarray(z[f"v_hard_L{L}"], np.float32) for L in cap["layers"]}
    for L, v in vecs.items():
        if LF.SC.vec_sha(v) != cap["v_sha"][str(L)]:
            LF.fail(f"vectors.npz L{L} differs from capture.json's sha")
    return cap, vecs


def pass_grid(S, a, split: str, ids, tag: str, G: List[dict], vecs) -> Dict[str, Dict[str, dict]]:
    """sand_models.cfg_pass in resumable chunks (yield checks between chunks), one prefill per question; rows built by
    sand_models.cfg_row (plain: stream nudge, pinned; configs: stream nudge, resid=(layer, alpha))."""
    LF = _lf()
    SMD = LF.SMD
    name = f"lf_{tag}"
    spec = S.pass_spec(name, split, grid=G, lf=dict(stage=LF.LC.STAGE, overlay=LF.ovid(S),
                                                    **({"ds": LF.DS["variant"]} if LF.DS["variant"] != "none" else {})))
    LF.rekey_guard(S, a, name, split, spec, ids)
    if not S.cpu_only:
        LF.engine_guard(S, name, split, LF.DS["variant"])
    # rev 4n (replaces rev 4l.1's len(G) > max_rows guard): lf_plan.planned sizes the pass from its own rows (cap-bound
    # rows / admission / budget) and its preflight refuses, before any decode, a shape where a question's group could
    # never join a NON-empty batch (width > admit_rows: rev 4m's fit_f2 admit 2 ran one question at a time) or the
    # occupancy floor (max_rows - width + 1) / max_rows < 0.6. CPU reads (nudge_select) are untouched.
    store, _ = S.store(name, split, spec)
    out = {}

    def groups(qids):
        return [[SMD.cfg_row(S, q, split, g) for g in G] for q in qids]
    with LF.LP.planned(S, a, f"{split}/{name}", groups, ids, False, store, LF.MEAS, LF.SC.TASK, LF.plan_kind(),
                       LF.state_tok(S), meas_fn=LF.meas_for(S, a), sizing_fn=LF.paged_sizing(S, a)) as pl:
        k = pl["chunk"] if pl else max(1, int(a.chunk))
        for i in range(0, len(ids), k):
            ch = list(ids[i:i + k])
            todo = [q for q in ch if (q, 0) not in store.records]
            if todo:
                LF.maybe_yield(f"{split}/{name} {i}/{len(ids)}")
            R = S.run_pass(name, split, spec, groups, vecs=vecs, ids=ch)
            out.update({q: R[q] for q in ch})
    return out


STUB_ON = dict(correct=False, n_gen=0, cap_hit=False, loop=False, think_closed=None, pred=None, stub=True)


def fired(off: dict, draft: dict) -> bool:
    return not _lf().agree(off, draft)


def with_on(off: Dict[str, dict], draft: Dict[str, dict], on: Dict[str, dict], ids) -> Dict[str, dict]:
    """sand_res per question; the fallback row is needed only where the drafts disagree (cascade). A missing fallback
    on a FIRED question is an error; on a quiet one a stub stands in (sand_res then never reads it: off's answer, the
    cascaded tokens off + draft)."""
    SC = _lf().SC
    res = {}
    for q in ids:
        o = on.get(q)
        if o is None:
            if fired(off[q], draft[q]):
                _lf().fail(f"fired question {q} has no edited thinking-on fallback row")
            o = STUB_ON
        res[q] = SC.sand_res(off[q], draft[q], o)
    return res


# ------------------------------------------------------------------------------------------------ steps
@contextlib.contextmanager
def on_engine(S, a, step: str):
    """rev 4m: the UNSTEERED edited thinking-on passes (fit traces, val fallback) on --on-engine / --on-decoder
    (paged35 / fit35, as lean), the thinking-off passes staying on the step's padded engine (fit_f2). Swaps S.dec /
    on_rows for the duration and restores them; a refused paged35 gate falls back loudly to the step's own padded
    profile and engine (enter_engine's f2 decision), so a pass never mixes engines (engine_guard)."""
    LF = _lf()
    if getattr(a, "on_engine", "padded") != "paged35":
        with contextlib.ExitStack() as st:
            LF.DS["variant"] = LF.enter_engine(S, a, step.replace("_on", ""), st)
            yield LF.DS["variant"]
        return
    old_dec, old_rows, old_prof = dict(S.dec), S.m.get("on_rows"), S.a.decoder_profile
    prof = a.on_decoder
    S.dec = dict(LF.FIT_PROFILES[prof])
    S.m["on_rows"] = LF.FIT_ON_ROWS[prof]
    S.a.decoder_profile = prof

    class A2:                                           # enter_engine's view: engine paged35 at the on-profile
        pass
    a2 = A2()
    a2.__dict__.update(vars(a))
    a2.engine, a2.decoder_profile = "paged35", prof
    try:
        with contextlib.ExitStack() as st:
            var = LF.enter_engine(S, a2, step, st)
            if var != "paged35":                       # gate refused: back to the step's padded profile
                S.dec, S.m["on_rows"], S.a.decoder_profile = dict(old_dec), old_rows, old_prof
                print(f"LOOPFIX_ON_ENGINE_FALLBACK {step}: padded {old_prof}", flush=True)
            LF.DS["variant"] = var
            print(f"LOOPFIX_ON_ENGINE {step} {var} rows {S.dec['max_rows']} budget {S.dec['kv_budget']}", flush=True)
            yield var
    finally:
        S.dec, S.m["on_rows"], S.a.decoder_profile = old_dec, old_rows, old_prof


def step_nudge_fit(S, a):
    LF = _lf()
    SC, SMD = LF.SC, LF.SMD
    import sm_mlx as SM
    import think_core as C
    ids = S.ids("fit")[:LF.SMOKE["n_test"] * 2] if a.smoke else S.ids("fit")
    p = nd(S, "capture.json")
    key = dict(stage=LF.stage_key(S, a), pick=LF.LX.load_pick()["sha"],
               recipe="sand_models step_fit (import), edited-on fallback, base captures",
               off=LF.OFF_CARD, ids=SC.chash(ids), smoke=bool(a.smoke))
    if os.path.exists(p) and json.load(open(p)).get("key") == json.loads(SC.canon(key)):
        print("LOOPFIX_NUDGE_FIT already done", flush=True)
        return
    pick = LF.LX.load_pick()
    with contextlib.ExitStack() as st:                  # thinking-off: padded (the off step's engine family)
        LF.DS["variant"] = LF.enter_engine(S, a, "nudge_fit", st)
        S.set_overlay(None)
        with off_settings(S, LF.OFF_CARD):
            OFF = LF.pass_off(S, a, "fit", ids, "nfit_base")
    wrong = [q for q in ids if not OFF[q]["correct"]]
    with on_engine(S, a, "nudge_fit_on"):               # rev 4m: unsteered edited-on traces: paged35 / fit35 if asked
        S.set_overlay(pick)
        ON = LF.pass_on(S, a, "fit", wrong, "nfit_astra") if wrong else {}
        S.set_overlay(None)
    hard = [q for q in wrong if ON[q]["correct"]]
    hard = [q for q in hard if ON[q].get("think_closed") is True]          # a correct row always closed; guard
    smoke_fallback = False
    if len(hard) < (1 if a.smoke else a.min_hard):
        if not a.smoke:                                  # review 4h #1: sand_models fails here, so do we
            LF.fail(f"hard set has {len(hard)} items < --min-hard {a.min_hard}")
        hard = [q for q in wrong if ON[q].get("think_closed") is True][:max(2, len(hard))]
        smoke_fallback = True
        if not hard:
            LF.fail("smoke: no fit item closed its think block (no hard-set fallback possible)")
    b = S.load()
    if S.ov is not None:
        LF.fail("captures need the BASE weights (no overlay)")
    layers = SC.layers_for(S.name)
    t0 = time.time()
    h_off = {}
    for i, q in enumerate(ids):
        if i % 64 == 0:
            LF.maybe_yield(f"nudge_fit capture off {i}/{len(ids)}")
        h_off[q] = SM.resid_at_last(b, S.prompt(q, False), layers)
    mean_h = {L: float(np.mean([np.linalg.norm(h_off[q][L]) for q in ids])) for L in layers}
    deltas, info = {L: [] for L in layers}, []
    for q in hard:
        seq = C.answer_start_sequences(S.prompt(q, True), ON[q]["token_ids"], S.prompt(q, False), S.style)
        if seq is None:
            LF.fail(f"hard item {q}: thinking-on block never closed")
        on_seq, off_seq, inf = seq
        if not inf["token_identity"]:
            LF.fail(f"hard item {q}: answer-start tokens differ between on and off sequences")
        h_on = SM.resid_at_last(b, on_seq, layers)
        for L in layers:
            deltas[L].append(h_on[L].astype(np.float64) - h_off[q][L].astype(np.float64))
        info.append(dict(id=q, n_on=inf["n_on"], n_think=inf["n_think"]))
    vecs = {L: np.mean(deltas[L], axis=0).astype(np.float32) for L in layers}
    os.makedirs(nd(S), exist_ok=True)
    np.savez(nd(S, "vectors.npz"), **{f"v_hard_L{L}": v for L, v in vecs.items()})
    counts = dict(R=sum(1 for q in ids if OFF[q]["correct"]), H=len(hard), W=len(wrong) - len(hard))
    out = dict(key=key, classes=counts, hard_ids=hard, hard_info=info, smoke_hard_fallback=smoke_fallback,
               layers=layers, mean_h_off_norm={str(L): v for L, v in mean_h.items()},
               v_norm={str(L): float(np.linalg.norm(v)) for L, v in vecs.items()},
               v_sha={str(L): SC.vec_sha(v) for L, v in vecs.items()}, wall=time.time() - t0, ds=LF.DS["variant"],
               on_cap_wrong=float(np.mean([bool(ON[q].get("cap_hit")) for q in wrong])) if wrong else None,
               hard_rule="base-off wrong AND edited-on right AND edited-on think block closed (the closed filter is "
                         "ours; sand_models fails on an unclosed hard row instead)")
    SC.write_json(p, out)
    print(f"LOOPFIX_NUDGE_FIT classes {counts} hard {len(hard)} |v|/mean|h| "
          f"{ {L: round(out['v_norm'][str(L)] / max(mean_h[L], 1e-9), 4) for L in layers} }", flush=True)


@contextlib.contextmanager
def cpu_read(S):
    """Read stored rows only (no decode) while the block runs; the engine variant is restored after."""
    LF = _lf()
    old, var = S.cpu_only, LF.DS["variant"]
    S.cpu_only = True
    try:
        yield
    finally:
        S.cpu_only, LF.DS["variant"] = old, var


ENGINES: Dict[str, str] = {}          # review 4h #9: pass label -> the engine variant its rows were read under


def read_variants(S, fn, label: Optional[str] = None):
    """Stored rows under whichever engine variant wrote them (paged35, f2, none): (variant, fn()). CPU reads only."""
    LF = _lf()
    with cpu_read(S):
        for var in ("paged35", "f2", "none"):
            LF.DS["variant"] = var
            try:
                out = fn()
                if label:
                    ENGINES[label] = var
                return var, out
            except SystemExit:
                continue
    LF.fail("rows not stored under any engine variant")


def get(S, fn, label: Optional[str] = None):
    """Decode-or-read in GPU steps (current variant); per-pass variant lookup in CPU steps."""
    if S.cpu_only:
        return read_variants(S, fn, label)[1]
    if label:
        ENGINES[label] = _lf().DS["variant"]
    return fn()


def val_rows(S, a, on_ctx=None):
    """(ids, A, grid rows R, edited-on fallback rows on the fired union, G, cap) on val."""
    LF = _lf()
    ids = S.ids("val")[:LF.SMOKE["n_test"]] if a.smoke else S.ids("val")
    cap, vecs = load_capture(S)
    G = grid_rows(S, cap) + [LF.SC.PLAIN]
    S.set_overlay(None)
    with off_settings(S, LF.OFF_CARD):
        A = get(S, lambda: LF.pass_off(S, a, "val", ids, "nval_base"), "val A")
        R = get(S, lambda: pass_grid(S, a, "val", ids, "nval_grid", G, vecs), "val grid")
    union = [q for q in ids if any(fired(A[q], R[q][g["name"]]) for g in G)]
    S.set_overlay(LF.LX.load_pick())
    if union and on_ctx is not None and not S.cpu_only:
        with on_ctx():                                   # rev 4m: the fallback pass on its own engine
            ON = LF.pass_on(S, a, "val", union, "nval_astra")
    else:
        ON = get(S, lambda: LF.pass_on(S, a, "val", union, "nval_astra"), "val edited-on") if union else {}
    S.set_overlay(None)
    return ids, A, R, ON, G, cap


def step_nudge_val(S, a):
    LF = _lf()
    LF.DS["variant"] = "none"
    st = contextlib.ExitStack()
    with st:                                            # the off / grid passes: padded; exited before the fallback
        LF.DS["variant"] = LF.enter_engine(S, a, "nudge_val", st)

        def on_ctx():
            st.close()                                  # leave the padded (f2) context first: one engine at a time
            return on_engine(S, a, "nudge_val_on")
        ids, A, R, ON, G, cap = val_rows(S, a, on_ctx)
    print(f"LOOPFIX_NUDGE_VAL grid {len(G) - 1} configs + plain x {len(ids)}; edited-on fallback on the fired union "
          f"{len(ON)}/{len(ids)}", flush=True)


def step_nudge_select(S, a):
    """sand_models.step_select's rule (sm_core functions), with the edited thinking-on as the fallback."""
    LF = _lf()
    SC = LF.SC
    ids, A, R, ON, G, cap = val_rows(S, a)                 # CPU step: every pass read under its own variant
    var = dict(ENGINES)
    n = a.n_boot
    offa = {q: float(A[q]["correct"]) for q in ids}
    b0 = SC.table_row("thinking-off", ids, {q: SC.single_res(A[q]) for q in ids}, offa, n_boot=n)
    nudge_rows, sand_rows = [], []
    grid = [g for g in G if g["arm"] != "plain"]
    for g in grid:
        r = SC.table_row(f"nudge {g['name']}", ids, {q: SC.single_res(R[q][g["name"]]) for q in ids}, offa,
                         n_boot=n, cfg=g)
        r["rule0"] = SC.rule0_nudge(r, b0)
        nudge_rows.append(r)
    plain = SC.table_row("SAND(plain, v=0)", ids, with_on(A, {q: R[q]["plain"] for q in ids}, ON, ids), offa,
                         n_boot=n, cfg=SC.PLAIN)
    plain["rule0"] = SC.rule0_sand(plain, b0)
    for g in grid:
        r = SC.table_row(f"SAND({g['name']})", ids, with_on(A, {q: R[q][g["name"]] for q in ids}, ON, ids), offa,
                         n_boot=n, cfg=g)
        r["rule0"] = SC.sand_reasons(r, b0, plain)
        sand_rows.append(r)
    picks = SC.picks_from(SC.select_nudge(nudge_rows, b0), SC.select_sand(sand_rows, b0, plain))
    out = dict(key=dict(capture=SC.chash(cap["key"]), stage=LF.stage_key(S, a), select_src=LF.SMD.select_src(),
                        grid=SC.chash(grid)), engines=dict(ENGINES),
               note_tokens_par="tokens_par / steps_par are understated on quiet questions (the fallback is a stub "
                               "there); selection uses the cascaded tokens", base=b0, nudge=nudge_rows,
               sand=sand_rows, plain=plain, picks=picks, grid=grid, ds=var, n=len(ids), fallback="edited thinking-on",
               fallback_rows=len(ON))
    SC.write_json(nd(S, "val.json"), out)
    print(f"LOOPFIX_NUDGE_SELECT nudge pick {picks['nudge']} SAND pick {picks['sand']} ({picks['sand_label']}) "
          f"plain-SAND {plain['acc']:.3f} off {b0['acc']:.3f}", flush=True)
    for r in nudge_rows + sand_rows + [plain]:
        print(f"LOOPFIX_NUDGE_VAL_ROW {r['name']} acc {r['acc']:.3f} rule0 {r['rule0']}", flush=True)


def load_val(S):
    LF = _lf()
    p = nd(S, "val.json")
    if not os.path.exists(p):
        LF.fail(f"{p} missing (run --step nudge_select)")
    v = json.load(open(p))
    cap, vecs = load_capture(S)
    if v["key"]["capture"] != LF.SC.chash(cap["key"]):
        LF.fail(f"{p} was selected on another capture: rerun nudge_select")
    return v, cap, vecs


def n_cfgs(v: dict) -> List[dict]:
    """The test N draft(s): the SAND pick, and the rule-0 nudge pick if different (sm_core.test_cfgs minus plain,
    which is the stored off-step row B)."""
    return [g for g in _lf().SC.test_cfgs(v["picks"], v["grid"]) if g["arm"] != "plain"]


def off_rows(S, a, ids):
    """The off step's stored rows A / B / E (OFF_CARD), read under the variant 'off' ran with (never decoded here).
    -> (rows, variant); refuses rows of one step read under different variants."""
    LF = _lf()
    pick = LF.LX.load_pick()
    rows, vs = {}, set()
    with off_settings(S, LF.OFF_CARD):
        for k, tag, ov, stream in LF.OFF_ROWS:
            S.set_overlay(pick if ov == "pick" else None)
            var, rows[k] = read_variants(S, lambda: LF.pass_off(S, a, "test", ids, tag, stream=stream), f"test {k}")
            vs.add(var)
    S.set_overlay(None)
    if len(vs) != 1:
        LF.fail(f"the off step's rows were decoded under several engines {sorted(vs)}")
    return rows, vs.pop()


def n_rows(S, a, ids, G, vecs):
    LF = _lf()
    S.set_overlay(None)
    with off_settings(S, LF.OFF_CARD):
        return get(S, lambda: pass_grid(S, a, "test", ids, "ntest_grid", G, vecs), "test N") if G else {q: {} for q in ids}


def on_spec_path(S, a, var: str) -> str:
    """The store path of lean's edited-on test pass under engine variant `var` (pass_on's spec, registry settings)."""
    LF = _lf()
    name = "lf_astra_on"
    spec = S.pass_spec(name, "test", cfg="on", lf=dict(stage=LF.LC.STAGE, overlay=LF.ovid(S), cap=int(LF.cap_on(a)),
                                                      **({"ds": var} if var != "none" else {})))
    return LF.SMD.store_path(S, name, "test", spec)


def lean_variant(S, a) -> Optional[str]:
    """The engine variant of lean's edited-on store at the CURRENT spec path (review 4h #5), or None if lean has no
    rows under any variant. Needs the pick overlay set (the spec holds the overlay id)."""
    for var in ("paged35", "f2", "none"):
        p = on_spec_path(S, a, var)
        if os.path.exists(p) and sum(1 for l in open(p) if l.strip()) > 1:
            return var
    return None


def enter_variant(S, a, var: str, stack) -> str:
    """Enter exactly `var` (lean's), so missing fallback rows extend lean's pass under ITS engine."""
    LF = _lf()
    if var == "paged35":
        why = LF.paged35_gate()
        if why:
            LF.fail(f"lean's edited-on rows were decoded on paged35, whose gate fails now ({why}): cannot extend that pass")
        import ds_paged_q35_r3 as R3                   # rev 4i: the hardened engine only (installed by the gate)
        if not R3.installed():
            LF.fail("paged35: ds_paged_q35_r3 is not installed after the gate")
        stack.enter_context(R3.PQ.paged35_engine())
    elif var == "f2":
        import ds_q35_plan as QP
        stack.enter_context(QP.uniform_plan())
    return var


def need_on(ids, rows, N, G) -> List[str]:
    A = rows["A"]
    return [q for q in ids if fired(A[q], rows["B"][q]) or fired(A[q], rows["E"][q]) or
            any(fired(A[q], N[q][g["name"]]) for g in G)]


def on_rows_test(S, a, need: List[str]):
    """Edited thinking-on on test: lean's pass (registry settings, so the key is lean's), decoding only `need`."""
    LF = _lf()
    S.set_overlay(LF.LX.load_pick())
    R = get(S, lambda: LF.pass_on(S, a, "test", need, "astra")) if need else {}
    S.set_overlay(None)
    return R


def step_nudge_test(S, a):
    """N's drafts under the SAME engine as the off step's A / B / E (review 4h #2: no engine difference inside the
    three-variant comparison); the fallback extends lean's pass under lean's engine, entered only if rows are missing
    (review 4h #5); no lean rows at all -> fail (lean must have completed)."""
    LF = _lf()
    v, cap, vecs = load_val(S)
    G = n_cfgs(v)
    ids = S.ids("test")[:LF.SMOKE["n_test"]] if a.smoke else S.ids("test")
    rows, off_var = off_rows(S, a, ids)
    with contextlib.ExitStack() as st:
        LF.DS["variant"] = enter_variant(S, a, off_var, st)
        N = n_rows(S, a, ids, G, vecs)
    need = need_on(ids, rows, N, G)
    S.set_overlay(LF.LX.load_pick())
    var = lean_variant(S, a)
    S.set_overlay(None)
    if var is None and not a.smoke:
        LF.fail("lean's edited-on test rows are not stored: run lean (to completion) first")
    try:
        on_var, _ = read_variants(S, lambda: on_rows_test(S, a, need))      # every needed row already stored
        print(f"LOOPFIX_NUDGE_TEST fallback rows all stored (engine {on_var})", flush=True)
    except SystemExit:
        with contextlib.ExitStack() as st:
            LF.DS["variant"] = enter_variant(S, a, var, st) if var else LF.enter_f2(S, a, st)
            on_rows_test(S, a, need)
    print(f"LOOPFIX_NUDGE_TEST N configs {[g['name'] for g in G]} x {len(ids)} (engine {off_var}); edited-on fallback "
          f"rows needed {len(need)} (lean's stored rows reused; lean engine {var})", flush=True)


def sand3_summary(ids, A, drafts: Dict[str, Dict[str, dict]], on: Dict[str, dict], n: int = 10000) -> dict:
    """SAND per draft-2 variant on the same draft 1 A and fallback `on`: acc, fire, cascaded tokens, cap-hit, paired
    CIs vs edited-on (on fired questions the fallback; all questions where `on` is complete), base-off, and pairwise."""
    LF = _lf()
    import think_core as C
    res = {k: with_on(A, d, on, ids) for k, d in drafts.items()}
    ok = {k: [float(r[q]["correct"]) for q in ids] for k, r in res.items()}
    a_ok = [float(A[q]["correct"]) for q in ids]
    full_on = all(q in on for q in ids)
    out = {}
    for k, r in res.items():
        fq = [q for q in ids if r[q]["fired"]]
        out[k] = dict(acc=float(np.mean(ok[k])), fire=len(fq) / len(ids), n_fired=len(fq),
                      tokens=float(np.mean([r[q]["tokens"] for q in ids])),
                      cap=float(np.mean([bool(r[q]["cap_hit"]) for q in ids])),
                      on_cap_fired=float(np.mean([bool(on[q].get("cap_hit")) for q in fq])) if fq else None,
                      draft_acc=float(np.mean([float(drafts[k][q]["correct"]) for q in ids])),
                      vs_base_off=C.bootstrap_diff(ok[k], a_ok, n_boot=n, seed=0),
                      vs_edited_on=(C.bootstrap_diff(ok[k], [float(on[q]["correct"]) for q in ids], n_boot=n, seed=0)
                                    if full_on else None))
    keys = list(res)
    pair = {f"{x}_minus_{y}": C.bootstrap_diff(ok[x], ok[y], n_boot=n, seed=0)
            for i, x in enumerate(keys) for y in keys[i + 1:]}
    return dict(variants=out, pairwise=pair, base_off_acc=float(np.mean(a_ok)),
                edited_on_acc=float(np.mean([float(on[q]["correct"]) for q in ids])) if full_on else None,
                edited_on_complete=full_on)


def step_nudge_report(S, a):
    LF = _lf()
    v, cap, vecs = load_val(S)
    G = n_cfgs(v)
    ids = S.ids("test")[:LF.SMOKE["n_test"]] if a.smoke else S.ids("test")
    rows, off_var = off_rows(S, a, ids)
    N = n_rows(S, a, ids, G, vecs)
    need = need_on(ids, rows, N, G)
    on = on_rows_test(S, a, need)
    try:                                                 # every question, if lean covered all 300 (thinking-on alone)
        on = on_rows_test(S, a, list(ids))
    except SystemExit:
        pass
    S.set_overlay(LF.LX.load_pick())
    var, on_var = off_var, lean_variant(S, a)
    S.set_overlay(None)
    drafts = {"B (plain second sample)": rows["B"], "E (Astra-edited off)": rows["E"]}
    for g in G:
        drafts[f"N {g['name']}"] = {q: N[q][g["name"]] for q in ids}
    s = sand3_summary(ids, rows["A"], drafts, on, a.n_boot)
    out = dict(s, n=len(ids), picks=v["picks"], engine=dict(off_and_N=var, edited_on=on_var, passes=dict(ENGINES)),
               key=LF.stage_key(S, a))
    LF.SC.write_json(nd(S, "sand3.json"), out)
    f = lambda d: "n/a" if d is None else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"     # noqa: E731
    L = [f"# SAND on Qwen3.5-0.8B: three draft-2 variants (GSM8K test {len(ids)})", "",
         f"Draft 1 = base thinking-off A ({LF.OFF_CARD}); fallback = Astra-edited thinking-on (card think35, 32,768). "
         f"Base-off acc {s['base_off_acc']:.3f}; edited-on acc "
         f"{'n/a' if s['edited_on_acc'] is None else format(s['edited_on_acc'], '.3f')}. N picks: {v['picks']}.", "",
         "| draft 2 | draft acc | SAND acc | fire | cascaded tokens | SAND cap-hit | edited-on cap among fired | "
         "SAND - base-off | SAND - edited-on |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in s["variants"].items():
        L.append(f"| {k} | {r['draft_acc']:.3f} | {r['acc']:.3f} | {r['fire']:.3f} | {r['tokens']:.0f} | {r['cap']:.3f} | "
                 f"{'n/a' if r['on_cap_fired'] is None else format(r['on_cap_fired'], '.3f')} | {f(r['vs_base_off'])} | "
                 f"{f(r['vs_edited_on'])} |")
    L += ["", "Pairwise (SAND acc): " + "; ".join(f"{k} {f(d)}" for k, d in s["pairwise"].items())]
    open(nd(S, "sand3.md"), "w").write("\n".join(L) + "\n")
    print(f"LOOPFIX_NUDGE_REPORT {nd(S, 'sand3.md')}", flush=True)

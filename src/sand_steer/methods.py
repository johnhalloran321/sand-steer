"""The methods of the SAND paper's Table 3 (tab:steer) and SAND itself, mapped onto the vendored research stage drivers.

Every Table 3 row was produced by one research stage driver (``_research/scripts/<stage>/<driver>.py``) run as a
sequence of steps by a queue script; this module is that sequence, with the paper run's own arguments. The arguments
were derived from the settings each paper-run output recorded (the driver's ``settings`` / ``config.json``), as the
difference to the driver's argparse defaults: only think_steer (caps), ridge_edit (``--ridge-mu 0.1``),
onpolicy_edit (``--op-rounds 0 --op-jlp-resolve 1``, the "cheap" preset), onpolicy_v (``--lp-backend mlx
--op-jlp-resolve 1``) and noise_reg (``--lp-backend mlx --op-rounds 0``) differ from the defaults. Step orders follow
the queue defaults (logs/queue_<stage>.sh ``STEPS``), restricted to what the Table 3 rows need.

Selection is each driver's own selection gate on the validation split (think_core / bc_core / fu_core; paper App.
"Selection Details"), and each pick is run once on test by the same driver. The phases train / validate / test map
onto the driver steps as listed in ``Stage.steps``; a driver step that both selects on val and runs the pick on test
(think_edit e1-e4, think_followups items, ridge_edit, onpolicy_*, noise_reg, qk_backprop) is listed under "validate",
and "test" then runs the report step (or, where the report needs the excluded random-baseline stage, only reads the
stored result).

Per-row result locations (val accuracy, test result) are the paper's provenance pointers (tables/provenance.tsv).
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import paths

PHASES = ("train", "validate", "test")


def common(model: str) -> List[str]:
    return ["--model", model, "--task", "gsm8k", "--fit-data", paths.GSM8K_TRAIN, "--test-data", paths.GSM8K_TEST]


def ts_root() -> List[str]:
    return ["--out-root", paths.stage_out("think_steer")]


ROOTS = {   # every driver's out-root flags (all under the work directory)
    "te": ["--te-out-root", paths.stage_out("think_edit")],
    "fu": ["--fu-out-root", paths.stage_out("think_followups")],
    "ridge": ["--ridge-out-root", paths.stage_out("ridge_edit")],
    "op": ["--op-out-root", paths.stage_out("onpolicy_edit")],
    "opv": ["--opv-out-root", paths.stage_out("onpolicy_v")],
    "nr": ["--nr-out-root", paths.stage_out("noise_reg"), "--nr-rcb-root", paths.stage_out("random_config_baseline")],
    "qk": ["--qk-out-root", paths.stage_out("qk_backprop")],
    "qset": ["--qset-out-root", paths.stage_out("qset_nudge")],
    "ase": ["--ase-out-root", paths.stage_out("answer_start_edits"),
            "--ase-rcb-root", paths.stage_out("random_config_baseline")],
}


@dataclass
class Step:
    sid: str                    # unique within the stage
    phase: str                  # train | validate | test
    argv: List[str]             # driver-specific args (after the common / root args)
    jlens: bool = False         # needs --jlens <npz> (sand-jlens)
    resolve: Optional[Callable[[str, str], List[str]]] = None   # (work, model) -> extra args found at run time


@dataclass
class Stage:
    name: str
    module: str
    base: Callable[[str], List[str]]      # model -> args every step gets
    steps: List[Step]

    def step(self, sid: str) -> Step:
        return next(s for s in self.steps if s.sid == sid)


def _b(*roots):
    def f(model):
        out = common(model) + ts_root()
        for r in roots:
            out += ROOTS[r]
        return out
    return f


def _qset_inputs(work: str, model: str) -> List[str]:
    """qset_nudge's v_full needs onpolicy_edit's round-0 cached thinking-off states (keep dir) and labels. The research
    default pointed at the paper run's content-hashed directory; here it is found in the work directory."""
    base = os.path.join(work, paths.stage_out("onpolicy_edit"), model, "gsm8k")
    keep = sorted(glob.glob(os.path.join(base, "data", "*", "keep_*")))
    labels = os.path.join(base, "gens", "opfit_op_none.jsonl")
    if len(keep) != 1 or not os.path.exists(labels):
        raise SystemExit(f"SAND_FAIL qset_nudge needs exactly one onpolicy_edit round-0 keep dir and its labels under "
                         f"{base} (run the onpolicy_edit train phase first); found {len(keep)} keep dirs")
    return ["--qset-states-dir", os.path.relpath(keep[0], work), "--qset-off-labels", os.path.relpath(labels, work)]


STAGES: Dict[str, Stage] = {
    # think_steer: the "pair" (splits, thinking-off / -on generations, deltas) every method builds on, and DiffMean at
    # every generated position (stage 4). Caps: the paper run's config.json.
    "think_steer": Stage("think_steer", "think_steer",
                         lambda m: common(m) + ts_root() + ["--caps-off", "4096,8192", "--caps-on", "8192,16384"],
                         [Step("setup", "train", ["--stages", ""]),
                          Step("s01", "train", ["--stages", "0,1"]),
                          Step("s234", "validate", ["--stages", "2,3,4"]),
                          Step("s5", "test", ["--stages", "5"])]),
    "think_edit": Stage("think_edit", "think_edit", _b("te"),
                        [Step("cache", "train", ["--step", "cache"]),
                         Step("e1", "validate", ["--step", "e1"]),
                         Step("e4", "validate", ["--step", "e4"]),
                         Step("e2", "validate", ["--step", "e2"], jlens=True),
                         Step("e3", "validate", ["--step", "e3"], jlens=True),
                         Step("report", "test", ["--step", "report"])]),
    "think_followups": Stage("think_followups", "think_followups", _b("fu"),
                             [Step(f"item{i}", "validate", ["--item", i]) for i in ("0b", "1", "2", "2b", "3", "4", "3d", "5")]
                             + [Step("report", "test", ["--item", "report"])]),
    "qset_nudge": Stage("qset_nudge", "qset_nudge", _b("fu", "qset"),
                        [Step("fit", "train", ["--step", "fit"], resolve=_qset_inputs),
                         Step("val", "validate", ["--step", "val"], resolve=_qset_inputs),
                         Step("test", "test", ["--step", "test"], resolve=_qset_inputs),
                         Step("report", "test", ["--step", "report"], resolve=_qset_inputs)]),
    "ridge_edit": Stage("ridge_edit", "ridge_edit", lambda m: _b("te", "ridge")(m) + ["--ridge-mu", "0.1"],
                        [Step("ridge_b", "validate", ["--step", "ridge_b"]),
                         Step("on_pass", "train", ["--step", "on_pass"]),
                         Step("ridge_a", "validate", ["--step", "ridge_a"]),
                         Step("report", "test", ["--step", "report"])]),
    "onpolicy_edit": Stage("onpolicy_edit", "onpolicy_edit",
                           lambda m: _b("te", "ridge", "op")(m) + ["--op-rounds", "0", "--op-jlp-resolve", "1"],
                           [Step("data", "train", ["--step", "data", "--op-arm", "base", "--op-round", "0"]),
                            Step("ridge_last", "train", ["--step", "ridge", "--op-arm", "last", "--op-round", "0"]),
                            Step("ridge_select", "validate", ["--step", "ridge_select", "--op-arm", "last"]),
                            Step("tf_ridge", "validate", ["--step", "tf_ridge"]),
                            Step("jlp_tf", "validate", ["--step", "jlp", "--op-arm", "tf"], jlens=True),
                            Step("jlp_op", "validate", ["--step", "jlp", "--op-arm", "op"], jlens=True),
                            Step("report", "test", ["--step", "report"])]),
    "onpolicy_v": Stage("onpolicy_v", "onpolicy_v",
                        lambda m: _b("te", "ridge", "op", "opv")(m) + ["--lp-backend", "mlx", "--op-jlp-resolve", "1"],
                        [Step("vlp_o_op_b20", "validate",
                              ["--step", "vlp", "--op-arm", "op", "--opv-site", "o", "--opv-band-tag", "b20",
                               "--opv-penalty", "l1", "--jlens-band", "20,21,22,23,24", "--opv-caps-site", "vdown"],
                              jlens=True),
                         Step("report", "test", ["--step", "report"], jlens=True)]),
    "noise_reg": Stage("noise_reg", "noise_reg",
                       lambda m: _b("te", "ridge", "op", "nr")(m) + ["--lp-backend", "mlx", "--op-rounds", "0"],
                       [Step("on_conf", "train", ["--step", "on_conf"]),
                        Step("ridge_drop_tf", "validate", ["--step", "ridge", "--nr-arm", "drop_tf"]),
                        Step("lp_conf", "validate", ["--step", "lp", "--nr-arm", "conf"])]),
    "qk_backprop": Stage("qk_backprop", "qk_backprop", _b("fu", "qk"),
                         [Step("item5b", "validate", ["--item", "5b"]),
                          Step("report", "test", ["--item", "report"])]),
    "answer_start_edits": Stage("answer_start_edits", "answer_start_edits", _b("te", "ridge", "op", "ase"),
                                [Step("val", "validate", ["--step", "val"], jlens=True),
                                 Step("test", "test", ["--step", "test"], jlens=True)]),
}


@dataclass
class Method:
    mid: str
    row: str                         # Table 3 row label
    key: str                         # paper provenance key (tab:steer[...])
    needs: List[Tuple[str, Sequence[str]]]   # (stage, step ids), in run order (prerequisites first)
    result: Tuple[str, str, str]     # (stage-relative json file, val pointer, test pointer)
    jlens: bool = False


TS_ALL = ("think_steer", ("setup", "s01", "s234", "s5"))
TE_CACHE = ("think_edit", ("cache",))
TE_E1 = ("think_edit", ("cache", "e1"))
OP_BASE = ("onpolicy_edit", ("data", "ridge_last", "ridge_select", "tf_ridge"))
FU_TO = lambda *items: ("think_followups", tuple(f"item{i}" for i in items) + ("report",))   # noqa: E731

METHODS: Dict[str, Method] = {m.mid: m for m in [
    Method("dim_gen", "DiffMean, every generated position, layer x strength search", "dimgen", [TS_ALL],
           ("think_steer/{m}/gsm8k/report.json", "/pick/acc", "/recovery/const")),
    Method("rdo_last", "RDO-style learned direction (last layer)", "rdo", [TS_ALL, ("think_edit", ("cache", "e1", "report"))],
           ("think_edit/{m}/gsm8k/e1.json", "/picks/rdo/val/acc", "/test/rdo/recovery")),
    Method("dim_jlens", "DiffMean at the J-lens-selected layer", "jlsel",
           [TS_ALL, ("think_edit", ("cache", "e1", "e4", "e2", "report"))],
           ("think_edit/{m}/gsm8k/e2.json", "/pick/val/acc", "/test/recovery"), jlens=True),
    Method("dim_answer_start", "DiffMean, answer-start token only", "as", [TS_ALL, TE_E1, FU_TO("0b", "1")],
           ("think_followups/{m}/gsm8k/item1.json", "/pick/val/acc", "/pick/test_recovery")),
    Method("dim_fade", "DiffMean, fading window", "fade", [TS_ALL, TE_E1, FU_TO("0b", "1", "2")],
           ("think_followups/{m}/gsm8k/item2.json", "/pick/val/acc", "/pick/test_recovery")),
    Method("ml_top3_ca", "Top-3 layers, coordinate ascent on strengths", "ml3c",
           [TS_ALL, TE_E1, FU_TO("0b", "1", "2", "2b", "3")],
           ("think_followups/{m}/gsm8k/item3.json", "/c/pick/val/acc", "/c/pick/test_recovery")),
    Method("learned_top3", "Learned vectors (backprop), top-3 layers", "lrn3",
           [TS_ALL, TE_E1, FU_TO("0b", "1", "2", "2b", "3", "4", "3d", "5")],
           ("think_followups/{m}/gsm8k/item5.json", "/sets/top3/pick/val/acc", "/sets/top3/pick/test_recovery")),
    Method("lp_rank1_last", "Rank-1 LP edit, last layer (sparse, k=8)", "lpb", [TS_ALL, ("think_edit", ("cache", "e1", "report"))],
           ("think_edit/{m}/gsm8k/e1.json", "/picks/lp_barry/val/acc", "/test/lp_barry/recovery")),
    Method("lp_grid", "LP edit in the layer x strength search (sparse)", "lp4b",
           [TS_ALL, ("think_edit", ("cache", "e1", "e4", "report"))],
           ("think_edit/{m}/gsm8k/e4.json", "/variants/barry/pick/val/acc", "/variants/barry/test/recovery")),
    Method("lp_jlens", "J-lens-linearized LP (dense)", "jlp", [TS_ALL, ("think_edit", ("cache", "e1", "e4", "e2", "e3", "report"))],
           ("think_edit/{m}/gsm8k/e3.json", "/variants/ours/pick/val/acc", "/variants/ours/test/recovery"), jlens=True),
    Method("ridge_last_resid", "Ridge, last layer, residual keys", "rbr", [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b",))],
           ("ridge_edit/{m}/gsm8k/ridge_b.json", "/arms/b_resid/pick/val/acc", "/arms/b_resid/test/recovery")),
    Method("ridge_multi_mlp", "Ridge, layers 7/11/15/19, MLP keys", "rad",
           [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b", "on_pass", "ridge_a", "report"))],
           ("ridge_edit/{m}/gsm8k/ridge_a.json", "/arms/a_down/pick/val/acc", "/arms/a_down/test/recovery")),
    Method("ridge_onpolicy", "Ridge, last layer, on-policy forks", "opr",
           [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b",)), ("onpolicy_edit", ("data", "ridge_last", "ridge_select"))],
           ("onpolicy_edit/{m}/gsm8k/select_last.json", "/arms/op_ridge_last/pick/val/acc",
            "/arms/op_ridge_last/test/recovery")),
    Method("ridge_tf_matched", "Ridge, last layer, teacher-forced (matched)", "tfr",
           [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b",)), OP_BASE],
           ("onpolicy_edit/{m}/gsm8k/tf_ridge_last.json", "/arms/tf_ridge_last/pick/val/acc",
            "/arms/tf_ridge_last/test/recovery")),
    Method("lp_jlens_attn_o", "Joint J-lens LP, attention output proj., on-policy", "opo",
           [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b",)), ("onpolicy_edit", ("data", "ridge_last", "ridge_select", "tf_ridge",
                                                                         "jlp_tf", "jlp_op")),
            ("onpolicy_v", ("vlp_o_op_b20",))],
           ("onpolicy_v/{m}/gsm8k/vlp_o_op_b20.json", "/arms/op_olp_b20/pick/val/acc", "/arms/op_olp_b20/test/recovery"),
           jlens=True),
    Method("ridge_dropout", "Ridge + input dropout, teacher-forced", "ndt",
           [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b",)), OP_BASE, ("noise_reg", ("on_conf", "ridge_drop_tf"))],
           ("noise_reg/{m}/gsm8k/ridge_drop_tf.json", "/pick/val/acc", "/test/recovery")),
    Method("lp_conf", "LP with confidence-weighted margins", "ncf",
           [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b",)), OP_BASE, ("noise_reg", ("on_conf", "lp_conf"))],
           ("noise_reg/{m}/gsm8k/lp_conf.json", "/pick/val/acc", "/test/recovery")),
    Method("attn_qk_top3", "Low-rank Q/K deltas, top-3 layers", "qk3",
           [TS_ALL, TE_E1, FU_TO("0b", "1", "2", "2b", "3", "4", "3d", "5"), ("qk_backprop", ("item5b", "report"))],
           ("qk_backprop/{m}/gsm8k/item5b.json", "/sets/top3/arms/qk/pick/val/acc", "/sets/top3/arms/qk/pick/test_recovery")),
    Method("attn_qkvo_equi", "Low-rank Q/K/V/O deltas, layers 9/18/27", "qkvoe",
           [TS_ALL, TE_E1, FU_TO("0b", "1", "2", "2b", "3", "4", "3d", "5"), ("qk_backprop", ("item5b", "report"))],
           ("qk_backprop/{m}/gsm8k/item5b.json", "/sets/equi/arms/qkvo/pick/val/acc",
            "/sets/equi/arms/qkvo/pick/test_recovery")),
    Method("ase_jlp", "On-policy joint J-lens LP, answer start only", "asejlp",
           [TS_ALL, TE_E1, ("ridge_edit", ("ridge_b",)),
            ("onpolicy_edit", ("data", "ridge_last", "ridge_select", "tf_ridge", "jlp_tf", "jlp_op")),
            ("answer_start_edits", ("val", "test"))],
           ("answer_start_edits/{m}/gsm8k/test.json", "", "/edits/jlp"), jlens=True),
    Method("qset_vfull", "Question-set vector v_full", "qfull",
           [TS_ALL, TE_E1, FU_TO("0b", "1"), ("ridge_edit", ("ridge_b",)), ("onpolicy_edit", ("data",)),
            ("qset_nudge", ("fit", "val", "test", "report"))],
           ("qset_nudge/{m}/gsm8k/qset_nudge.json", "/picks/full/pick/val/acc", "/picks/full/test")),
    Method("qset_vhard", "Thinking nudge v_hard", "qhard",
           [TS_ALL, TE_E1, FU_TO("0b", "1"), ("ridge_edit", ("ridge_b",)), ("onpolicy_edit", ("data",)),
            ("qset_nudge", ("fit", "val", "test", "report"))],
           ("qset_nudge/{m}/gsm8k/qset_nudge.json", "/picks/hard/pick/val/acc", "/picks/hard/test")),
]}

SAND_METHODS = ("sand",)
ALL_METHODS = SAND_METHODS + tuple(METHODS)


def plan(mid: str, model: str, phase: str, jlens: Optional[str] = None, work: Optional[str] = None,
         include_prereqs: bool = True) -> List[Tuple[str, List[str], Step]]:
    """-> [(module, argv, step)] to run for `phase` of method `mid`. Prerequisite stages run ALL their listed steps in
    the method's first phase that needs them (the "train" phase runs every prerequisite); the method's own (last)
    stage runs only its steps of `phase`. Steps are resumable in the drivers (settings-keyed), so re-running is safe.
    Run-time arguments (Step.resolve) are added by `finalize` just before each step runs."""
    if phase not in PHASES:
        raise ValueError(phase)
    m = METHODS[mid]
    out = []
    for k, (stage, sids) in enumerate(m.needs):
        st = STAGES[stage]
        own = k == len(m.needs) - 1
        for sid in sids:
            s = st.step(sid)
            if own and s.phase != phase:
                continue
            if not own and (phase != "train" or not include_prereqs):
                continue
            argv = st.base(model) + list(s.argv)
            if s.jlens:
                if not jlens:
                    raise SystemExit(f"SAND_FAIL {mid}: step {stage}/{sid} needs --jlens <npz> (run sand-jlens first)")
                argv += ["--jlens", jlens]
            out.append((st.module, argv, s))
    return out


def finalize(argv: List[str], step: Step, work: str, model: str) -> List[str]:
    """Arguments only known once the earlier steps have run (qset_nudge's onpolicy_edit inputs): resolved right
    before the step executes, never at planning time."""
    return list(argv) + (step.resolve(work, model) if step.resolve is not None else [])


def read_result(work: str, mid: str, model: str) -> dict:
    """The stored pick of a method: {val: <value at the val pointer>, test: <object at the test pointer>, src}."""
    import json
    m = METHODS[mid]
    rel, vp, tp = m.result
    path = os.path.join(work, paths.OUT, rel.format(m=model))
    if not os.path.exists(path):
        return dict(src=path, missing=True)
    d = json.load(open(path))

    def ptr(p):
        cur = d
        for part in [x for x in p.split("/") if x]:
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur
    return dict(src=path, val=ptr(vp) if vp else None, test=ptr(tp))

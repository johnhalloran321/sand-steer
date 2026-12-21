"""SAND decoding of a set of questions with a fixed nudge, in the paper's two execution settings.

* ``cascade`` (Algorithm 2, the default for batched runs): pass 1 decodes, per question, the thinking-off draft (stream
  ``b0``) and the nudged draft (stream ``nudge``) as one group sharing one prompt prefill, to completion; the
  questions whose drafts' extracted prediction strings differ, or have no extractable answer ("fire"), then get
  thinking-on (stream ``on``) in pass 2. Each pass has its own row count (B_d, B_f; sand_steer.sand.sizing).
* ``live`` (Algorithm 1, early stop; the chat UI): the three rows of a question are admitted together and decode in
  lockstep; when both drafts have finished and agree, thinking-on is stopped (branch_compare/bc_mlx.py
  ``DController`` variant ``d2s``); otherwise thinking-on decodes to its end and answers.

Rows are exactly sand_models' (``St.row`` / ``St.make_rec``): per-row keyed RNG (seed, question, stream, position)
(bc_core.key_seed), so a row draws the same noise whatever batch it is in and the two settings return the same
answers up to batch-shape numerics; the nudge ``alpha * v`` is added once, at the output of decoder layer L on the
answer-start column of the nudged row (sm_mlx.SandEngine). Scoring: bc_core.make_record (MATH regraded by the caller
with the Hendrycks checker). Engines: sand_steer.sand.engines (paged QuickSAND by default, or padded SAND-base).
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import accounting as A

LOOP_CFG = dict(min_repeats=4, n=20, window=4096)    # the pair's loop rule (think_steer config.json "loop")
GEN_SEED = 123                                         # the pair's gen_seed (paper \GenSeed)


@dataclass
class Setup:
    """Everything a SAND pass needs besides the engine options. Build it with `load_setup` (real model) or by hand
    (tests: a tiny random model)."""
    b: object                         # an MLXBackend (lm, layers, _control, tokenizer)
    piece: Callable                   # bc_core.PieceBytes
    style: object                     # think_core.ThinkStyle
    stop_ids: List[int]
    sampling: Dict[str, dict]         # {"off": {temperature, top_p, top_k}, "on": {...}}
    render: Callable[[str, bool], List[int]]   # (qid, thinking) -> prompt ids
    gold: Callable[[str], str]
    family: str = "qwen3"
    task: str = "gsm8k"
    seed: int = GEN_SEED
    caps: Dict[str, int] = field(default_factory=lambda: dict(off=8192, on=8192))
    loop: Dict[str, int] = field(default_factory=lambda: dict(LOOP_CFG))
    decode: Optional[Callable[[List[int]], str]] = None
    grader: Optional[Callable[[dict, str], dict]] = None   # e.g. smath_core.regrade (MATH: Hendrycks is_equiv)
    val_gate: bool = False     # the 800-token VAL loop gate on thinking-off rows (sm_core.GATE; St.row on split val)

    def make_rec(self, live) -> dict:
        import bc_core as B
        s = live.spec
        dec = self.decode or (lambda ids: self.b.tokenizer.decode(ids, skip_special_tokens=True))
        rec = B.make_record(live.gen, live.finish, dec, self.style, s.thinking, self.gold(s.meta["qid"]), self.loop,
                            task=self.task, id=s.meta["qid"], cfg=s.meta["cfg"], stream=s.stream,
                            mode="on" if s.thinking else "off", n_dec=live.n_dec)
        return self.grader(rec, self.gold(s.meta["qid"])) if self.grader is not None else rec

    def row(self, qid: str, which: str, nudge: Optional[dict] = None, gate=None):
        """which: "off" (stream b0) | "nudge" (stream nudge; nudge=None -> the plain v = 0 second sample) | "on"."""
        import bc_mlx as M
        thinking = which == "on"
        pr = list(self.render(qid, thinking))
        smp = self.sampling["on" if thinking else "off"]
        resid, pinned = None, False
        if which == "nudge":
            if nudge is not None and float(nudge["alpha"]) != 0.0:
                resid = (int(nudge["layer"]), float(nudge["alpha"]))
            pinned = True
        if gate is None and self.val_gate and not thinking:
            import sm_core as SC
            gate = (SC.GATE["at"], SC.GATE["n"], SC.GATE["min_repeats"])
        stream = dict(off="b0", nudge="nudge", on="on")[which]
        cfg = which if which != "nudge" else ("plain" if resid is None else "nudge")
        return M.RowSpec(key=f"{qid}|{cfg}", group=qid, branch=0, tokens=pr, n_prompt=len(pr), stream=stream,
                         temp=float(smp["temperature"]), top_p=float(smp["top_p"]), top_k=int(smp["top_k"]),
                         cap=int(self.caps["on" if thinking else "off"]),
                         push=(0.0, None) if (resid is not None or pinned) else None, gate=gate, thinking=thinking,
                         meta=dict(qid=qid, cfg=cfg, resid=resid))


def load_setup(model: str, repo: Optional[str] = None, task: str = "gsm8k", items: Optional[Dict[str, dict]] = None,
               caps: Optional[Dict[str, int]] = None, suffix: Optional[str] = None) -> Setup:
    """Load the real model (mlx_vlm) and build its Setup, with sand_models' checks (St.load, sand_models.py ~l.300):
    the verified stop set and the thinking template style. `items`: {qid: {question, gold}}."""
    from sand_steer import _research, registry
    _research.activate()
    registry.patch_research_registries(model, repo)
    import bc_step0 as S0
    import sm_core as SC
    import tasks as T
    import think_core as C
    import think_steer as TS
    from steering.backends import load_backend
    m = SC.MODELS[model]
    b = load_backend(m["repo"], "mlx", enable_thinking=False)
    b.stop_tokens = set(int(x) for x in b.stop_tokens) | set(int(x) for x in m["extra_stop_ids"])
    if sorted(b.stop_tokens) != sorted(m["stop_ids"]):
        raise SystemExit(f"SAND_FAIL stop set {sorted(b.stop_tokens)} != the verified {m['stop_ids']}")
    msgs = [{"role": "user", "content": "x"}]
    with TS.prompt_mode(b, False):
        off_text = b.chat_text(msgs)
    with TS.prompt_mode(b, True):
        on_text = b.chat_text(msgs)
    style = C.detect_style(off_text, on_text, b.tokenizer.convert_tokens_to_ids)
    TS.check_style_ids(b.tokenizer, style)
    sfx = T.DEFAULT_PROMPT_SUFFIX if suffix is None else suffix
    items = items or {}

    def render(qid, thinking):
        conv = [{"role": "user", "content": T.user_prompt(items[qid]["question"], sfx)}]
        with TS.prompt_mode(b, thinking):
            return list(b.chat_tokens(conv))
    smp = {k: {x: m["sampling"][k][x] for x in ("temperature", "top_p", "top_k")} for k in ("off", "on")}
    return Setup(b=b, piece=S0.load_piece(m["repo"]), style=style, stop_ids=sorted(m["stop_ids"]), sampling=smp,
                 render=render, gold=lambda q: items[q]["gold"], family=m["family"], task=task,
                 caps=dict(caps or dict(off=SC.CAP_OFF, on=SC.CAP_ON)))


def _vecs(nudge: Optional[dict]) -> Dict[int, np.ndarray]:
    if nudge is None:
        return {}
    return {int(nudge["layer"]): np.asarray(nudge["vector"], np.float32)}


MEM_FAIL_TOKENS = ("BC_MEM_FAIL", "DS_PAGED_POOL_FULL")


def _pass_stats(e, size: dict, wall: float, peak_gib: Optional[float], family: str, opts) -> dict:
    from . import engines
    st = dict(e.stats)
    keep = ("steps", "decode_tokens", "prefill_tokens", "peak_rows", "admits", "parks", "group_parks", "restarts",
            "paged", "paged_impl", "paged_peak_blocks", "paged_leak_blocks", "paged_chunked_rows", "paged_cow",
            "paged_relief_parks", "paged_relief_restarts", "paged_prefill_waves", "deploy_youngest_parks",
            "deploy_alloc_readmits", "qpaged", "qpaged_quant_writes", "qpaged_kernel", "mem_shrinks",
            "ds_prefill_chunks")
    out = {k: st[k] for k in keep if k in st}
    out.update(wall_s=round(wall, 3), mx_peak_gib=peak_gib, engine=opts.label(),
               kernel=engines.kernel_of(family, opts, st),
               size={k: size.get(k) for k in ("max_rows", "admit_rows", "kv_budget", "kv_fail_token_rows",
                                               "paged_pool_tokens", "predicted_gib", "line_gib", "source")})
    return out


def decode_groups(setup: Setup, groups, nudge: Optional[dict], opts, controller=None, pass_name: str = "drafts",
                  presorted: bool = False, make_controller=None) -> Dict[str, List[dict]]:
    """Decode `groups` (lists of RowSpecs sharing a group id) in one engine pass sized for `pass_name` ("drafts",
    "fallback" or "live"). The paged engine admits groups longest prompt first unless `presorted`; the padded engine
    (SAND-base) keeps the given order. A pass aborted by a memory failure is retried once on the unfinished groups at
    opts.retry_scale x the budget (keyed RNG: the rows are the same); `make_controller` builds a fresh controller per
    attempt. The pass's stats: decode_groups.last_stats."""
    from . import engines
    size = engines.pass_size(opts, setup, pass_name)
    groups = list(groups)
    if opts.paged() and not presorted:
        groups = sorted(groups, key=lambda g: -max(len(r.tokens) for r in g))
    out: Dict[str, List[dict]] = {}
    stats: Optional[dict] = None
    todo, retry = groups, 0
    while todo:
        done: Dict[str, List[dict]] = {}

        def _done(gid, recs, ev, _d=done):
            _d[gid] = recs
        try:
            import mlx.core as mx
            mx.reset_peak_memory()
        except Exception:                                   # noqa: BLE001
            mx = None
        t0 = time.time()
        abort = None
        with engines.engine(setup, _vecs(nudge), opts, size) as eng:
            try:
                ctl = make_controller() if make_controller is not None else controller
                res = eng.run(todo, controller=ctl, on_group_done=_done)
                done.update(res)
            except RuntimeError as ex:
                if retry or not any(t in str(ex) for t in MEM_FAIL_TOKENS):
                    raise
                abort = str(ex)[:300]
            peak = round(mx.get_peak_memory() / 2 ** 30, 3) if mx is not None else None
            ps = _pass_stats(eng, size, time.time() - t0, peak, setup.family, opts)
        if abort is None:
            engines.check_after(eng.stats, opts, setup.family)
        out.update(done)
        if stats is None:
            stats = ps
        else:                                               # merge the retry into the pass's stats
            for k, v in ps.items():
                if k in ("peak_rows", "mx_peak_gib", "paged_peak_blocks"):
                    stats[k] = max(x for x in (stats.get(k), v) if x is not None) if v is not None else stats.get(k)
                elif isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("paged", "qpaged"):
                    stats[k] = (stats.get(k) or 0) + v
            stats["retry"] = ps
        if abort is None:
            break
        todo = [g for g in todo if g[0].group not in done]
        b = max(500, int(size["kv_budget"] * float(opts.retry_scale)) // 500 * 500)
        r = int(size["max_rows"])
        size = dict(size, kv_budget=b, paged_pool_tokens=b + 2 * r * int(opts.paged_block_size),
                    kv_fail_token_rows=(b + 2 * r * int(opts.paged_block_size)) if opts.paged() else b + 2000)
        stats["aborted"] = abort
        print(f"SAND_RETRY {pass_name}: memory failure after {len(done)} groups; retrying {len(todo)} at budget {b}",
              flush=True)
        retry = 1
    decode_groups.last_stats = stats or {}
    return out


def question_result(off: dict, nud: dict, on: Optional[dict], live_on: Optional[dict] = None) -> dict:
    """One question: SAND's answer and both accountings. The drafts agree iff their extracted prediction strings are
    equal and not None (no extractable answer counts as disagreement: Algorithms 1 and 2). `on`: the thinking-on
    record decoded to its end (cascade: only where fired); `live_on`: the live setting's thinking-on row (stopped on
    agreement)."""
    a = A.agree(off.get("pred"), nud.get("pred"))
    src = off if a else on
    if src is None:
        raise RuntimeError("SAND_FAIL a fired question has no thinking-on row")
    res = dict(id=off["id"], fired=not a, correct=bool(src["correct"]), pred=src.get("pred"),
               cap_hit=bool(src.get("cap_hit")), loop=bool(src.get("loop")),
               n_off=int(off["n_gen"]), n_nudge=int(nud["n_gen"]), off_correct=bool(off["correct"]),
               nudge_correct=bool(nud["correct"]))
    n_on_full = int(on["n_gen"]) if on is not None else None
    res["n_on"] = n_on_full
    res["casc"] = A.casc(res["n_off"], res["n_nudge"], n_on_full, a)
    if live_on is not None:
        n_on_live = int(live_on["n_gen"])
        res["n_on_live_decoded"] = n_on_live
        res["live"] = A.live(res["n_off"], res["n_nudge"], n_on_live, a)
    elif not a:
        res["live"] = A.live(res["n_off"], res["n_nudge"], n_on_full, a)
    else:
        res["live"] = None       # needs min(n_on, n_d): not decoded in the cascade setting
    return res


def fallback_groups(setup: Setup, fired: Sequence[str], drafts: Dict[str, List[dict]], opts):
    """Pass 2's groups (thinking-on rows of the fired questions) and whether they are presorted: with the deploy
    policy's fallback order "draft" (paged engine), longest drafts first (LPT); else the engine's own order."""
    q = list(fired)
    if opts.paged() and getattr(opts, "fallback_order", "draft") == "draft":
        q = sorted(q, key=lambda x: -max(int(r["n_gen"]) for r in drafts[x]))
        return [[setup.row(x, "on")] for x in q], True
    return [[setup.row(x, "on")] for x in q], False


def run_cascade(setup: Setup, qids: Sequence[str], nudge: Optional[dict], opts) -> dict:
    """Algorithm 2 (cascaded SAND, batched): pass 1 decodes both drafts of every question (one shared prefill per
    question, the nudge at the answer-start token of the nudged row only) to completion, at most B_d rows at once;
    F = the questions whose drafts disagree or have no extractable answer; pass 2 decodes thinking-on for F only, at most
    B_f rows at once. SAND's answer: thinking-on's for F, the thinking-off draft's otherwise."""
    t0 = time.time()
    p1 = decode_groups(setup, [[setup.row(q, "off"), setup.row(q, "nudge", nudge)] for q in qids], nudge, opts,
                       pass_name="drafts")
    s1 = decode_groups.last_stats
    fired = [q for q in qids if not A.agree(p1[q][0].get("pred"), p1[q][1].get("pred"))]
    p2, s2 = {}, {}
    if fired:
        grp, pre = fallback_groups(setup, fired, p1, opts)
        p2 = decode_groups(setup, grp, None, opts, pass_name="fallback", presorted=pre)
        s2 = decode_groups.last_stats
    res = {q: question_result(p1[q][0], p1[q][1], p2[q][0] if q in p2 else None) for q in qids}
    return dict(mode="cascade", results=res, records={q: dict(off=p1[q][0], nudge=p1[q][1],
                                                              on=p2[q][0] if q in p2 else None) for q in qids},
                stats=dict(drafts=s1, fallback=s2), wall=time.time() - t0)


def run_live(setup: Setup, qids: Sequence[str], nudge: Optional[dict], opts) -> dict:
    """Algorithm 1 (live early stop): the three rows of a question are admitted together and decode in lockstep; when
    both drafts have finished with the same extractable answer, thinking-on is stopped; otherwise it decodes to its
    end and answers."""
    import bc_core as B
    import bc_mlx as M
    t0 = time.time()
    def ctl():
        return M.DController("d2s", B.parse_cmp("contain-eq-100"), setup.piece, setup.make_rec)
    out = decode_groups(setup, [[setup.row(q, "off"), setup.row(q, "nudge", nudge), setup.row(q, "on")]
                                for q in qids], nudge, opts, make_controller=ctl, pass_name="live")
    res = {}
    for q in qids:
        off, nud, on = out[q]
        a = A.agree(off.get("pred"), nud.get("pred"))
        if a and int(on["n_gen"]) > max(int(off["n_gen"]), int(nud["n_gen"])) + 1:
            raise RuntimeError(f"SAND_FAIL live: drafts agree on {q} but thinking-on ran past them")
        res[q] = question_result(off, nud, None if a else on, live_on=on)
    return dict(mode="live", results=res, records={q: dict(off=out[q][0], nudge=out[q][1], on=out[q][2])
                                                    for q in qids},
                stats=dict(live=decode_groups.last_stats), wall=time.time() - t0)


def run(setup: Setup, qids: Sequence[str], nudge: Optional[dict], opts, mode: str = "cascade") -> dict:
    if mode == "cascade":
        return run_cascade(setup, qids, nudge, opts)
    if mode == "live":
        return run_live(setup, qids, nudge, opts)
    raise ValueError(f"unknown SAND mode {mode!r} (cascade | live)")


def timing(run_out: dict) -> dict:
    """Wall-clock and decode throughput over the run's passes (the runtime tables' columns)."""
    ps = [s for s in run_out["stats"].values() if s]
    dec = int(sum(int(s.get("decode_tokens", 0) or 0) for s in ps))
    wall = float(sum(float(s.get("wall_s", 0.0) or 0.0) for s in ps))
    peaks = [s.get("mx_peak_gib") for s in ps if s.get("mx_peak_gib") is not None]
    return dict(wall_s=round(wall, 1), decode_tokens=dec, tok_s=round(dec / wall, 1) if wall > 0 else None,
                steps=int(sum(int(s.get("steps", 0) or 0) for s in ps)),
                mx_peak_gib=max(peaks) if peaks else None,
                kernels=sorted({s.get("kernel") for s in ps if s.get("kernel")}),
                per_pass={k: dict(wall_s=v.get("wall_s"), decode_tokens=v.get("decode_tokens"), steps=v.get("steps"),
                                  peak_rows=v.get("peak_rows"), parks=v.get("parks"), size=v.get("size"))
                          for k, v in run_out["stats"].items() if v})


def summarize(run_out: dict, qids: Sequence[str], n_boot: int = 10000) -> dict:
    """Accuracy, fire rate, paired bootstrap of SAND vs the in-run thinking-off draft (think_core.bootstrap_diff:
    10k resamples, seed 0, percentile), and mean tokens / steps under both accountings."""
    import think_core as C
    R = run_out["results"]
    acc = np.array([float(R[q]["correct"]) for q in qids])
    off = np.array([float(R[q]["off_correct"]) for q in qids])
    ci = C.bootstrap_diff(acc, off, n_boot=n_boot, seed=0) if len(qids) else dict(diff=0.0, lo=0.0, hi=0.0, n=0)
    out = dict(mode=run_out["mode"], n=len(qids), acc=float(acc.mean()) if len(qids) else None,
               off_acc=float(off.mean()) if len(qids) else None, vs_off=ci,
               fire_rate=float(np.mean([R[q]["fired"] for q in qids])) if len(qids) else None,
               casc_tokens_mean=float(np.mean([R[q]["casc"]["tokens"] for q in qids])) if len(qids) else None,
               casc_steps_mean=float(np.mean([R[q]["casc"]["steps"] for q in qids])) if len(qids) else None,
               wall=run_out.get("wall"))
    lv = [R[q]["live"] for q in qids if R[q].get("live") is not None]
    if len(lv) == len(qids) and qids:
        out.update(live_tokens_mean=float(np.mean([x["tokens"] for x in lv])),
                   live_steps_mean=float(np.mean([x["steps"] for x in lv])))
    return out

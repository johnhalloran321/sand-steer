"""Shared 800-token loop gate for VAL (selection) generations of the thinking experiments (think_edit now;
think_followups should switch from its own fu_gate.py to this module). Adapted from think_followups' fu_gate.py
(audited OPTIMIZE, research-notes/audits/think_followups.md), with the same rule and record override, plus
the false-alarm confirm and the same-scorer rescoring of stored (ungated) arms.

Rule: when a still-running row (no EOS yet) has just received generated token `at` (800), it is flagged iff
think_core.loop_stats(ids[-at:], n=20, window=at, min_repeats=3)["loop"] -- the final 20-gram occurs >= 3 times in
the last 800 tokens. A flagged row is dropped with mlx_vlm's PUBLIC BatchGenerator.remove(uid) (mlx_vlm 0.8.0
generate/ar.py: "Remove a sequence from the batch by uid"; for a decoding row it calls GenerationBatch.filter(keep),
the same path a row that finishes naturally takes) and recorded as loop=True, cap_hit=True, correct=False, n_gen = the
full cap (so token-ratio cutoffs count it as a cap-length loop); `n_gen_real` keeps the 800.

`gated_generate` is steering.backends.mlx_backend.MLXBackend.generate's own loop (same BatchGenerator construction,
prompt order, row keys, stop handling and output assembly; no "answer"-segment support, which gated arms never use)
plus the check. The shared backend is NOT modified. Unflagged rows are token-identical to an ungated run only where a
row's decoding does not depend on the batch (a per-row-deterministic generator; greedy up to bf16 batch-shape
noise). Under temperature sampling mlx_vlm draws one categorical sample for the whole batch, so removing a row changes
the other rows' random draws (exactly as a natural early finish does): the gate then keeps each row's sampling
DISTRIBUTION, not its tokens.

Non-MLX backends (think_steer's CPU fake) get an exact emulation: generate in full, then truncate flagged rows at `at`.

`rescore_records` applies the same rule to STORED ungated records (the thinking-off base row, arms reused from
think_steer) so every compared val cell uses the same scorer; `confirm_rule` is the false-alarm confirm (an arm with
1..confirm_max flagged rows uses those rows' real ungated outcome).

TEST runs and anything reported as final are never gated (callers' responsibility; think_edit gates split == "val"
only and refuses otherwise).
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import think_core as C

GATE_REASON = "loop_gate"


def gate_spec(at: int, n: int, min_repeats: int, confirm_max: int) -> Optional[dict]:
    """The gate's identity (stored in a gated arm's header so a gated / ungated mix is refused on resume); None = off."""
    if not at:
        return None
    if at < n or n < 1 or min_repeats < 2 or confirm_max < 0:
        raise ValueError(f"loop gate: bad settings at={at} n={n} min_repeats={min_repeats} confirm_max={confirm_max}")
    return dict(at=int(at), n=int(n), min_repeats=int(min_repeats), confirm_max=int(confirm_max))


def arm_spec(gate: dict) -> dict:
    """The part of the gate that defines a gated arm's TOKENS (stored in its header). confirm_max is post-processing
    (which rows get an ungated rerun), so changing it alone never invalidates a gated store."""
    return {k: gate[k] for k in ("at", "n", "min_repeats")}


def flag(ids: Sequence[int], at: int, n: int, min_repeats: int) -> bool:
    return bool(C.loop_stats(list(ids)[-at:], n=n, window=at, min_repeats=min_repeats)["loop"])


def checked_at(n_tokens: int, finish_reason: Optional[str], at: int) -> bool:
    """Was this (finished, ungated) row still running when it received generated token `at`? The online gate checks a
    row right after appending its at-th non-stop token unless that same response carried a finish (max_tokens == at,
    "length"); a row whose at-th token is followed by EOS IS checked (EOS arrives on the next step)."""
    return n_tokens > at or (n_tokens == at and finish_reason != "length")


# ------------------------------------------------------------------------------------------------- generation
def gated_generate(b, conversations, sampling, steering=None, row_keys=None, desc: str = "generate",
                   show_progress: bool = True, *, at: int = 800, n: int = 20, min_repeats: int = 3,
                   events: Optional[List[dict]] = None):
    """MLXBackend.generate + the loop gate (see the module docstring)."""
    from mlx_vlm.generate.ar import BatchGenerator       # resolved per call: sees think_steer.sampler_penalties' swap
    from mlx_vlm.sample_utils import make_sampler
    from steering.backends.base import GenerationOutput, split_reasoning
    from steering.interventions import as_steering_list, uses_segments

    mx = b.mx
    mx.random.seed(sampling.seed)
    prompts = [b.chat_tokens(c) for c in conversations]
    nrows = len(prompts)
    if nrows == 0:
        return []
    row_keys = list(row_keys) if row_keys is not None else list(range(nrows))
    b._clear_controls()
    steer_list = as_steering_list(steering)
    if any(uses_segments(st.intervention) for st in steer_list):
        raise ValueError("the loop gate does not support positions='answer'")
    ctls = []
    for st in steer_list:
        c = b._control(st.layer)
        c.intervention = st.intervention
        ctls.append(c)
    sampler = make_sampler(temp=sampling.temperature, top_p=sampling.top_p if sampling.top_p < 1 else 0.0,
                           top_k=sampling.top_k) if sampling.temperature > 0 else None
    gen_kwargs = dict(prefill_batch_size=min(b.prefill_batch_size, nrows),
                      completion_batch_size=min(b.completion_batch_size, nrows),
                      stop_tokens=b.stop_tokens, compute_logprobs=False)
    if getattr(b, "prefill_step_size", None) is not None:
        gen_kwargs["prefill_step_size"] = b.prefill_step_size
    gen = BatchGenerator(b.model.language_model if hasattr(b.model, "language_model") else b.model,
                         b.processor, sampler=sampler, max_tokens=sampling.max_new_tokens, **gen_kwargs)
    try:
        order = sorted(range(nrows), key=lambda i: -len(prompts[i]))
        ordered = [prompts[i] for i in order]
        uids = gen.insert(ordered, [sampling.max_new_tokens] * nrows,
                          prompt_kwargs=[b._prompt_kwargs(p) for p in ordered])
        uid_to_idx = {u: order[j] for j, u in enumerate(uids)}
        for c in ctls:
            c.uid_to_key = {u: row_keys[i] for u, i in uid_to_idx.items()}
        tokens: Dict[int, List[int]] = {u: [] for u in uids}
        finish: Dict[int, Optional[str]] = {}
        while gen.has_work:
            _, responses = gen.next()
            for r in responses:
                if r.finish_reason != "stop":
                    tokens[r.uid].append(r.token)
                if r.finish_reason is not None:
                    finish[r.uid] = r.finish_reason
            if at:
                for r in responses:
                    u = r.uid
                    if u not in finish and len(tokens[u]) == at and flag(tokens[u], at, n, min_repeats):
                        if not gen.remove(u):
                            raise RuntimeError(f"loop gate: BatchGenerator.remove({u}) found no such row")
                        finish[u] = GATE_REASON
                        if events is not None:
                            events.append(dict(row=row_keys[uid_to_idx[u]], at=at))
    finally:
        gen.close()
        b._clear_controls()
    outs: List[Optional[GenerationOutput]] = [None] * nrows
    for u, i in uid_to_idx.items():
        toks = [t for t in tokens[u] if t not in b.stop_tokens]
        raw = b.tokenizer.decode(toks, skip_special_tokens=False)
        clean = b.tokenizer.decode(toks, skip_special_tokens=True)
        answer, reasoning = split_reasoning(raw)
        if reasoning is None:
            answer = clean.strip()
        outs[i] = GenerationOutput(answer, raw, reasoning, len(prompts[i]), len(tokens[u]), finish.get(u),
                                   token_ids=list(tokens[u]))
    return outs


def emulated_generate(orig, conversations, sampling, steering=None, row_keys=None, desc: str = "generate",
                      show_progress: bool = True, *, at: int = 800, n: int = 20, min_repeats: int = 3,
                      events: Optional[List[dict]] = None):
    """Non-MLX backends (tests): full generation, then the same decision on the first `at` tokens."""
    outs = orig(conversations, sampling, steering=steering, row_keys=row_keys, desc=desc, show_progress=show_progress)
    keys = list(row_keys) if row_keys is not None else list(range(len(outs)))
    res = []
    for k, o in zip(keys, outs):
        ids = list(o.token_ids or [])
        if at and checked_at(len(ids), o.finish_reason, at) and flag(ids[:at], at, n, min_repeats):
            o = dataclasses.replace(o, token_ids=ids[:at], n_generated_tokens=at, finish_reason=GATE_REASON)
            if events is not None:
                events.append(dict(row=k, at=at))
        res.append(o)
    return res


# ------------------------------------------------------------------------------------------------- scoring
def override(rec: dict, cap: int, n_real: int, **extra) -> dict:
    """A gated row = a cap-length loop: loop, cap hit, wrong, n_gen = cap (also in every derived-cap view)."""
    rec = dict(rec)
    rec.update(loop=True, cap_hit=True, correct=False, n_gen=int(cap), n_gen_real=int(n_real), loop_gate=True,
               finish_reason=GATE_REASON, **extra)
    rec["caps"] = {c: dict(v, loop=True, cap_hit=True, correct=False, n_gen=int(c))
                   for c, v in (rec.get("caps") or {}).items()}
    return rec


def gated_record(orig_make_record):
    """think_steer.make_record for gated rows: scored as a cap-length loop (cap_hit, loop, wrong, n_gen = cap)."""
    def make_record(ctx, iid, sample, o, thinking_on, cap, derived_caps=()):
        if getattr(o, "finish_reason", None) != GATE_REASON:
            return orig_make_record(ctx, iid, sample, o, thinking_on, cap, derived_caps)
        rec = orig_make_record(ctx, iid, sample, dataclasses.replace(o, finish_reason="length"), thinking_on, cap,
                               derived_caps)
        return override(rec, cap, rec["n_gen"])
    return make_record


@contextlib.contextmanager
def loop_gate(b, TS, at: int, n: int, min_repeats: int, events: List[dict]):
    """Within the block: b.generate (instance attribute) is the gated loop and TS.make_record the gated scorer."""
    if not at:
        yield
        return
    if "generate" in b.__dict__:
        raise RuntimeError("loop gate: the backend already has an instance-level generate (nested gate?)")
    kw = dict(at=at, n=n, min_repeats=min_repeats, events=events)
    if getattr(b, "name", "") == "mlx":
        g = functools.partial(gated_generate, b, **kw)
    else:
        g = functools.partial(emulated_generate, b.generate, **kw)
    orig_rec = TS.make_record
    b.generate = g
    TS.make_record = gated_record(orig_rec)
    try:
        yield
    finally:
        TS.make_record = orig_rec
        b.__dict__.pop("generate", None)


def flagged_keys(records: Dict[Tuple[str, int], dict], keys: Sequence[Tuple[str, int]]) -> List[Tuple[str, int]]:
    """Rows of a gated store that the gate removed."""
    return [k for k in keys if records[k].get("loop_gate")]


def emulate_flags(records: Dict[Tuple[str, int], dict], keys: Sequence[Tuple[str, int]], gate: dict
                  ) -> List[Tuple[str, int]]:
    """Rows of a STORED UNGATED arm that the online gate would have removed (exact: the decision only reads the
    first `at` tokens, which an ungated run produces unchanged up to that point)."""
    out = []
    for k in keys:
        r = records[k]
        if r.get("token_ids") is None:
            raise ValueError(f"loop gate: stored record {k} has no token_ids (cannot apply the gate rule)")
        ids = list(r["token_ids"])
        if checked_at(len(ids), r.get("finish_reason"), gate["at"]) and \
                flag(ids[:gate["at"]], gate["at"], gate["n"], gate["min_repeats"]):
            out.append(k)
    return out


def rescore_records(records: Dict[Tuple[str, int], dict], keys: Sequence[Tuple[str, int]], gate: dict, cap: int
                    ) -> Tuple[Dict[Tuple[str, int], dict], dict]:
    """The same scorer for a stored UNGATED arm (the base row, reused arms): rows the gate would flag are, under the
    false-alarm confirm rule, kept as recorded (their real ungated outcome) when 1..confirm_max rows are flagged, else
    scored as gated (override). -> (records view, info)."""
    fl = emulate_flags(records, keys, gate)
    confirmed = 0 < len(fl) <= gate["confirm_max"]
    out = dict(records)
    if fl and not confirmed:
        for k in fl:
            out[k] = override(records[k], cap, gate["at"], loop_gate_emulated=True,
                              n_gen_ungated=int(records[k].get("n_gen", 0)))
    info = dict(n_rows=len(keys), flagged=len(fl), flagged_rows=[list(k) for k in fl], confirmed=bool(confirmed),
                emulated=True, tokens_saved_max=len(fl) * max(0, int(cap) - gate["at"]))
    return out, info


def confirm_rule(flagged: Sequence, gate: dict) -> bool:
    """False-alarm confirm: an arm with 1..confirm_max flagged rows regenerates just those rows ungated."""
    return 0 < len(flagged) <= gate["confirm_max"]


def merge_confirmed(records: Dict[Tuple[str, int], dict], confirm: Dict[Tuple[str, int], dict],
                    flagged: Sequence[Tuple[str, int]]) -> Dict[Tuple[str, int], dict]:
    """A gated arm's records with each confirmed row replaced by its ungated regeneration (the real outcome)."""
    out = dict(records)
    for k in flagged:
        if k not in confirm:
            raise KeyError(f"loop gate confirm: no ungated record for {k}")
        out[k] = dict(confirm[k], loop_gate_confirmed=True)
    return out


@dataclasses.dataclass
class GatedView:
    """What a gated val arm hands to the summaries: `records` (confirmed rows replaced) + the gate info."""
    records: Dict[Tuple[str, int], dict]
    gate: dict
    path: str = ""

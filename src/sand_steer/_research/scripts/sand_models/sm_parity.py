"""rev 25 (LIVE: qwen3.5-0.8b gpu_check `one_branch_eq_plain.batched ok False`): the batched one-branch criterion for
the hybrid (GDN) Qwen3.5 models.

WHY the old rule misfires there: it compares the batched ENGINE decode with a reference from ANOTHER code path
(state_steer.generate_one), and judges a divergence at d by the top-1 / top-2 margin of a THIRD path
(MLXBackend._prefill_cache + one forward: a chunked PREFILL of the context). On a GDN model the recurrent decode step and
the chunked prefill scan are different kernels whose bf16 results drift apart along the row, so "margin 1.6 at d" is
the prefill path's margin, not the margin the decode saw; the logged batched-vs-alone |logit diff| (0.16-0.19) is
again a prefill-vs-prefill number. Nothing measured the two DECODES against each other at an identical context.

THE CRITERION (engine vs engine, same code path, same context): decode every check row ALONE (batch 1) and in ONE
left-padded batch with the same engine, greedy; record per row and per position the alone logits' top-32 ids / values
and margin, and the batched logits at those ids. Up to and including the first position d where the two token
sequences differ the contexts are token-identical, so any logit difference there is batch-shape numerics or a bug.
A row passes iff
  (a) max over positions t <= d of max |batched - alone| (over the alone top-32) <= tol_t, tol_t = max(0.05,
      32 ulps of the logits' dtype x max |alone logit| at t): bf16 2^-3 x the scale (rev 26, audit S2: 16 ulps
      false-alarmed on a bug-free bf16 toy at scale ~30; the injected pad / RoPE / 1% GDN-leak bugs sit at >= 1.6x
      this), float32 ~0 (the 0.05 floor binds: float32 batch-shape noise is ~1e-3); and
  (b) a divergence at d is explicable by the measured difference: the alone margin at d <= 2 x the difference at d
      (an argmax flip needs one of the two logits to move by at least half the margin).
A real pad / position / state-leak bug fails (a) (test_sm_parity injects pad-mask, three RoPE / position bugs and a
1% GDN neighbour leak, at logit scale ~30, bf16 and float32). Logits are judged AFTER the presence penalty (the
argmax's own logits); a stop-vs-continue divergence is judged at the stop position (rev 26). Used for card-settings Qwen3.5 models only
(step_gpu_check_q35); every other model keeps its rule and its check key.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

TOPK = 32
ULPS = 32                    # rev 26 (audit S2): 32 ulps of the LOGITS' dtype at the logit scale (bf16: 2^-3; float32:
TOL_ABS = 0.05               # 2^-18, so the 0.05 floor binds); the floor only for an all-near-zero logit vector
EPS = {"bfloat16": 2.0 ** -8, "float16": 2.0 ** -11, "float32": 2.0 ** -23}
TOL_REL = ULPS * EPS["bfloat16"]           # the production (bf16) value, for the record


def capture(engine, reduce) -> Dict[str, list]:
    """Wrap the engine's sampler: per row key, per decode position t (the t-th sample of that row), reduce(key, t,
    logits) (float32 host vector) is stored. rev 26 (audit S1): the logits are captured AFTER the presence penalty --
    the card engine applies it inside _sample and hands the penalised logits to _sample_k, so _sample_k is wrapped
    when the engine has one (the argmax is taken on exactly these logits)."""
    out: Dict[str, list] = {}
    name = "_sample_k" if hasattr(engine, "_sample_k") else "_sample"
    orig = getattr(engine, name)
    mx = engine.mx

    def spy(rows, logits):
        out.setdefault("_eps", EPS.get(str(logits.dtype).split(".")[-1], EPS["bfloat16"]))
        x = np.asarray(logits.astype(mx.float32))
        for i, r in enumerate(rows):
            lst = out.setdefault(r.spec.key, [])
            lst.append(reduce(r.spec.key, len(lst), x[i]))     # reduce returns owning compact arrays (rev 30)
        del x                                                   # the vocab-sized batch copy is not kept
        return orig(rows, logits)
    setattr(engine, name, spy)
    return out


def _top(key, t, v):
    """The alone row's top-TOPK ids and logits as SMALL, OWNING arrays. rev 30 (decode_speed finding): rev 25-29
    returned the argpartition SLICE, a view that kept the whole vocabulary-sized int64 array alive (~2 MB per position
    on Qwen3.5), so a parity run grew host memory by ~200 MB/s live. Same values, same order: verdicts unchanged."""
    ids = np.array(np.argpartition(-v, TOPK)[:TOPK], dtype=np.int64, copy=True)
    return ids, np.array(v[ids], dtype=np.float32, copy=True)


def row_verdict(alone_toks: Sequence[int], batched_toks: Sequence[int], la: List[tuple], lb: List[np.ndarray],
                eps: float = EPS["bfloat16"]) -> dict:
    """The criterion for one row (module docstring). la[t] = (alone top ids, alone values); lb[t] = the batched
    logits at those ids."""
    n = min(len(alone_toks), len(batched_toks))
    d = next((i for i in range(n) if int(alone_toks[i]) != int(batched_toks[i])), n)
    # rev 26 (audit S3): token_ids exclude the stop token, so one run stopping where the other continues is a
    # divergence AT n (judged like any other); equal lengths and equal tokens = no divergence
    diverged = d < n or len(alone_toks) != len(batched_toks)
    worst, worst_ratio, diff_d, margin_d = 0.0, 0.0, None, None
    for t in range(min(d + 1, len(la), len(lb))):
        a, b = la[t][1], lb[t]
        diff = float(np.max(np.abs(b - a)))
        tol = max(TOL_ABS, ULPS * eps * float(np.max(np.abs(a))))   # top-32 of a row: its logit scale
        worst = max(worst, diff)
        worst_ratio = max(worst_ratio, diff / tol)
        if t == d:
            top = np.sort(a)[-2:]
            diff_d, margin_d = diff, float(top[1] - top[0])
    flip_ok = (not diverged) or (margin_d is not None and margin_d <= 2.0 * diff_d + 1e-6)
    return dict(first_diff=int(d), max_abs_logit_diff=round(worst, 4), worst_over_tol=round(worst_ratio, 4),
                diff_at_d=diff_d, alone_margin_at_d=margin_d, flip_explained=bool(flip_ok),
                ok=bool(worst_ratio <= 1.0 and flip_ok))


def engine_parity(make_engine, rows: Sequence) -> dict:
    """rows: one greedy RowSpec per question (distinct prompt lengths). Alone = one engine run per row (batch 1);
    batched = one run with every row in one left-padded wave. Same engine factory, same code path."""
    alone_t, alone_l, eps = {}, {}, EPS["bfloat16"]
    for r in rows:
        e = make_engine()
        cap = capture(e, _top)
        res = e.run([[r]])
        alone_t[r.key] = res[r.group][0]["token_ids"]
        alone_l[r.key] = cap.get(r.key, [])
        eps = cap.get("_eps", EPS["bfloat16"])

    def at_alone(key, t, v):
        la = alone_l.get(key, [])
        return np.array(v[la[t][0]], dtype=np.float32, copy=True) if t < len(la) else None   # owning, TOPK floats
    e = make_engine()
    cap = capture(e, at_alone)
    resb = e.run([[r] for r in rows])
    per = []
    for r in rows:
        lb = [x for x in cap.get(r.key, []) if x is not None]
        v = row_verdict(alone_t[r.key], resb[r.group][0]["token_ids"], alone_l[r.key], lb, eps)
        per.append(dict(v, id=r.group, prompt_len=int(r.n_prompt)))
    return dict(rows=per, ok=bool(per) and all(x["ok"] for x in per),
                prompt_lens=sorted({x["prompt_len"] for x in per}),
                rule=f"engine-vs-engine at identical contexts: max|batched - alone| over the alone top-{TOPK} <= "
                     f"max({TOL_ABS}, {ULPS} ulps of the logits' dtype x max|logit|) at every t <= first diff, and the first-diff flip "
                     f"explained (alone margin <= 2 x diff)")

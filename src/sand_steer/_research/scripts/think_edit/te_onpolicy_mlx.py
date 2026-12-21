"""onpolicy_edit MLX pieces: top-k next-token statistics of the final head (thinking-OFF and thinking-ON teacher-forced
passes), the J-lens LP edit as a ridge_edit edit dict, and position captures over arbitrary TFRow lists.

Every edit is ridge_edit's RidgeDelta at the OUTPUT of a decoder layer (AGENTS.md "Steering point"): a joint J-lens LP
edit is one rank-1 'down' RidgeDelta per band layer with a nonzero v_l (u_l v_l^T on that layer's down_proj input),
which is bit-identical to te_mlx.LPDelta(u_l, v_l, s) (ridge_edit's CPU test test_ridge_mlx and GPU check c1/c2), so
the generation, screening, random-control and test paths are ridge_edit's own.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import te_mlx as M


def head_topk(lm, H, chosen, k: int = 20, chunk: int = 256, ids_b=None) -> Dict[str, np.ndarray]:
    """Last-layer states H (P, D) -> per position: top-k ids and log-probs (sorted by log-prob, ties -> lower id),
    top1 (te_mlx's rule: lowest id among the maxima) and its log-prob, the log-prob of `chosen` (the token the
    thinking-OFF answer actually has next) and, with ids_b, of those ids. Only (P, k) arrays leave the device."""
    import mlx.core as mx
    P = int(H.shape[0])
    ch_all = mx.array(np.asarray(chosen, np.int32))
    ib_all = mx.array(np.asarray(ids_b, np.int32)) if ids_b is not None else None
    out: Dict[str, List[np.ndarray]] = {x: [] for x in ("ids", "lp", "top1", "lp1", "lp_chosen", "lp_b")}
    for s in range(0, P, chunk):
        e = min(P, s + chunk)
        lg = M.head_logits(lm, H[s:e]).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        part = mx.argpartition(-lp, kth=k - 1, axis=-1)[:, :k]
        vals = mx.take_along_axis(lp, part, axis=-1)
        t1, _ = M._top12(mx, lg)
        res = [part, vals, t1, mx.take_along_axis(lp, t1[:, None], axis=-1)[:, 0],
               mx.take_along_axis(lp, ch_all[s:e][:, None], axis=-1)[:, 0]]
        if ib_all is not None:
            res.append(mx.take_along_axis(lp, ib_all[s:e][:, None], axis=-1)[:, 0])
        mx.eval(*res)
        ids, v = np.array(res[0]).astype(np.int64), np.array(res[1]).astype(np.float32)
        order = np.lexsort((ids, -v), axis=-1)                    # by log-prob desc, then id asc
        out["ids"].append(np.take_along_axis(ids, order, axis=-1).astype(np.int32))
        out["lp"].append(np.take_along_axis(v, order, axis=-1))
        out["top1"].append(np.array(res[2]).astype(np.int64))
        out["lp1"].append(np.array(res[3]).astype(np.float32))
        out["lp_chosen"].append(np.array(res[4]).astype(np.float32))
        if ib_all is not None:
            out["lp_b"].append(np.array(res[5]).astype(np.float32))
    return {x: (np.concatenate(v) if v else np.zeros((0, k) if x in ("ids", "lp") else 0)) for x, v in out.items()
            if v or x != "lp_b"}


def lp_edit(u: np.ndarray, v: np.ndarray) -> dict:
    """One layer of a J-lens LP edit as a ridge_edit edit dict: rank-1 factors U = u (D x 1), V = v (F x 1); applied
    with key 'down' and strength s it is te_mlx.LPDelta(u, v, s)."""
    return dict(kind="factors", U=np.asarray(u, np.float32).reshape(-1, 1), V=np.asarray(v, np.float32).reshape(-1, 1))


def capture_positions(b, rows: Sequence[M.TFRow], want: dict, slot: dict, n: int, layers: Sequence[int],
                      fw: Optional[dict] = None, edits=None) -> Dict[str, np.ndarray]:
    """bf16 bits of layer outputs h<l> and down_proj inputs a<l> at every layer in `layers` (te_mlx.tf_forward through
    ridge_edit's tf_forward_multi; positions in slot order; loud failure on an unreached position)."""
    import te_ridge_mlx as RM
    ls = sorted(set(int(l) for l in layers))
    return RM.capture_bits(b, rows, want, slot, n, h_layers=ls, a_layers=ls, edits=edits, fw=fw)


def truncated_row(seq: Sequence[int], start: int, n_prefix: int) -> M.TFRow:
    """The teacher-forced row of the first n_prefix answer positions only (targets seq[start+1 : start+1+n_prefix])."""
    if n_prefix < 1 or start + n_prefix + 1 > len(seq):
        raise ValueError(f"truncated_row: start {start} + {n_prefix} exceeds length {len(seq)}")
    return M.TFRow(list(seq[:start + n_prefix + 1]), int(start), int(n_prefix))

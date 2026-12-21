"""Backend-independent bookkeeping for the FAST all-positions scorer (RepE control: every prompt position steered).

`score_sequences_all_positions(prefix, suffixes, groups)` (MLXBackend; CPU analogue in tests/syco/fake_syco_backend.py)
computes, for every row of every group, exactly what syco_steer.AllPositionsScorer computes:

    log P(s[1:] | head, steered body, s[0])     head = prefix[:1] (unsteered), body = prefix[1:], every position of
                                                body + s steered with the row's interventions

but splits the steered sequence into one k-config forward of `body` (no logits needed) and one forward of the suffixes
from copies of that steered cache. The helpers here flatten the (heterogeneous) groups into one list of configs so rows
from different groups can share a forward, plan the chunks, and put the per-config scores back into the per-group
[(len(rows_g), len(suffixes))] layout of Backend.score_sequences. Pure numpy / python (no MLX import).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Config = Dict[int, object]   # {layer: intervention or None} for ONE row


def group_layer_rows(layer, rows) -> Dict[int, List[Optional[object]]]:
    """Same rule as MLXBackend._layer_rows: dict -> itself; None / all-None rows -> {}; int -> {layer: rows}."""
    if isinstance(layer, dict):
        return layer
    if layer is None or all(r is None for r in rows):
        return {}
    return {int(layer): list(rows)}


def group_size(layer, rows) -> int:
    return len(rows) if not isinstance(layer, dict) else len(next(iter(layer.values())))


def flatten_groups(groups) -> Tuple[List[Config], List[int]]:
    """groups -> (configs in group-then-row order, rows per group)."""
    configs, sizes = [], []
    for layer, rows in groups:
        lr = group_layer_rows(layer, rows)
        k = group_size(layer, rows)
        for l, rws in lr.items():
            if len(rws) != k:
                raise ValueError(f"layer {l}: {len(rws)} row interventions for {k} rows")
        configs += [{int(l): rws[r] for l, rws in lr.items()} for r in range(k)]
        sizes.append(k)
    return configs, sizes


def chunk_layer_rows(chunk: Sequence[Config], repeat: int = 1) -> Dict[int, List[Optional[object]]]:
    """Configs -> {layer: [intervention or None per batch row]}, each config repeated `repeat` times consecutively
    (row c * repeat + j = config c, suffix j: the order mx.repeat(x, repeat, axis=0) gives). Layers that are None in
    every row are dropped."""
    layers = sorted({l for c in chunk for l, iv in c.items() if iv is not None})
    return {l: [c.get(l) for c in chunk for _ in range(repeat)] for l in layers}


def row_positions(rows: Sequence[Optional[object]]) -> str:
    live = {r.positions for r in rows if r is not None}
    if len(live) != 1:
        raise ValueError(f"rows mix positions policies {live}")
    return live.pop()


def split_groups(scores: np.ndarray, sizes: Sequence[int]) -> List[np.ndarray]:
    """(n_configs, n_suffixes) -> [(rows_g, n_suffixes) float32] per group."""
    out, c = [], 0
    for k in sizes:
        out.append(np.asarray(scores[c:c + k], dtype=np.float32))
        c += k
    return out


def pad_suffixes(suffixes: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Right-padded (n, L) int32 tokens and (n, L-1) mask of the positions that predict s[1:] (causal: pads after
    the real tokens never affect them)."""
    n, L = len(suffixes), max(len(s) for s in suffixes)
    toks = np.zeros((n, L), dtype=np.int32)
    mask = np.zeros((n, max(L - 1, 0)), dtype=np.float32)
    for j, s in enumerate(suffixes):
        toks[j, :len(s)] = s
        mask[j, :len(s) - 1] = 1.0
    return toks, mask

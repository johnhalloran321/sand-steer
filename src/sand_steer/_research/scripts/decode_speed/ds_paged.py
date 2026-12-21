"""decode_speed A2: paged (block-table) KV for our MLX engine (bc_mlx.Engine / sm_mlx.SandEngine), Qwen3 only.

WHY. bc_mlx.Engine keeps mlx_vlm's BatchKVCache: rows are left-padded to the longest row, so every row's KV spans the
longest row (rows x max length). The KV budget (token-rows) therefore binds on rows x LONGEST, and thinking-on batches
(one long row, many short ones) park / restart rows long before memory is really full (Qwen3-1.7B MATH thinking-on:
56 tok/s vs 213.6 in its gpu_check). Paged KV stores each row's real tokens only, in fixed-size blocks of a shared
pool; the budget becomes the SUM of row lengths.

WHAT CHANGES (SPEEDUP, opt-in; nothing existing imports this module):
  * prefill chunks: UNCHANGED (mlx_vlm BatchKVCache, MLX's fused steel attention); the prefilled rows are then copied
    (exact copies, no padding) into pool blocks;
  * fork / clone / filter / extend: block-table operations; forked rows SHARE their prefix blocks (refcounts) and copy a
    shared block only when they append into it (copy-on-write of the one partial block);
  * final + decode forwards (one token per row): K/V written to each row's next slot; attention by a paged Metal kernel
    (`impl="metal"`, mx.fast.metal_kernel, two passes) or the pure-MLX reference (`impl="ref"`: per-row gather +
    mx.fast.scaled_dot_product_attention without a mask = MLX's own unpadded decode attention);
  * everything else (sampling, per-row keys, steering pushes at layer outputs, park / restart, the memory guard, the
    controller) is the engine's own code, unchanged. RoPE offsets = each row's logical length = BatchKVCache.offset.
Numerics: the attention sum runs in a different order than MLX's padded sdpa_vector (fp32 accumulation in both), so
logits match to fp re-association. Greedy tokens may differ from the current engine only at explained near-ties: the
GPU gate is sm_parity.row_verdict (logits within 32 ulps x logit scale; a flip only where the alone margin <= 2 x diff),
and every flip is reported.

Capacity: the pool holds kv_budget + 2 blocks per row. The paged allocation (real tokens) never exceeds the padded
engine's rows x longest, but the padded engine may run on above its budget up to the fail line when only unparkable
rows are left; the pool then RELIEVES itself (park a free row, else restart the pinned row with the least progress,
the RestartMixin rule) instead of failing, so paged never stops where padded continues. Keyed RNG: a restarted row
reproduces its tokens. Counted in stats paged_relief_parks / paged_relief_restarts.

Budget accounting: Engine._capacity is overridden to ceil(allocated pool tokens / rows), so every existing budget rule
(admission, park, restart, fail line, guard shrink) works unchanged on rows x capacity >= the real allocation.
The pool is ONE preallocated buffer per layer (K and V): pool_tokens (default the engine's kv_budget + 2 blocks per
row) x 2 x kv_heads x head_dim x dtype bytes per layer, allocated at the first write of a run and freed after run().
"""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from typing import Dict, List, Optional

import numpy as np

ALLOWED_ATTN_MODULES = ("mlx_vlm.models.qwen3.language",)
DEFAULT_BLOCK = 32
DEFAULT_NBLK = 64


class PagedFail(RuntimeError):
    pass


# ======================================================================================================== pool / view
class PagedPool:
    """Per-layer K / V pools of shape (n_blocks * block_size, kv_heads, head_dim) ("slot-major": slot s = block *
    block_size + offset), a free list and a refcount per block. Host bookkeeping only; MLX holds the data."""

    def __init__(self, mx, n_layers: int, kv_heads: int, head_dim: int, n_blocks: int,
                 block_size: int = DEFAULT_BLOCK, impl: str = "auto", nblk: int = DEFAULT_NBLK):
        if impl not in ("auto", "metal", "ref"):
            raise PagedFail(f"DS_PAGED_FAIL unknown impl {impl!r}")
        self.mx, self.L, self.H, self.D = mx, int(n_layers), int(kv_heads), int(head_dim)
        self.BS, self.NB, self.nblk = int(block_size), int(n_blocks), int(nblk)
        self.k: List = [None] * self.L
        self.v: List = [None] * self.L
        self.free = list(range(self.NB - 1, -1, -1))
        self.ref = np.zeros(self.NB, np.int64)
        self.views: List["PagedView"] = []
        if impl == "auto":
            impl = "metal" if mx.default_device().type == mx.gpu else "ref"
        self.impl = impl
        self.stats = dict(cow=0, peak_blocks=0, allocs=0)

    # ---- blocks
    def alloc(self) -> int:
        if not self.free:
            raise PagedFail(f"BC_MEM_FAIL DS_PAGED_POOL_FULL all {self.NB} blocks of {self.BS} tokens are in use (the budget must "
                            f"keep rows x capacity below the pool)")
        b = self.free.pop()
        self.ref[b] = 1
        self.stats["allocs"] += 1
        self.stats["peak_blocks"] = max(self.stats["peak_blocks"], self.NB - len(self.free))
        return b

    def incref(self, blocks) -> None:
        for b in blocks:
            if self.ref[b] <= 0:
                raise PagedFail(f"DS_PAGED_FAIL incref of free block {b}")
            self.ref[b] += 1

    def decref(self, blocks) -> None:
        for b in blocks:
            if self.ref[b] <= 0:
                raise PagedFail(f"DS_PAGED_FAIL decref of free block {b}")
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(int(b))

    def used_blocks(self) -> int:
        return self.NB - len(self.free)

    def slots(self, blocks) -> np.ndarray:
        b = np.asarray(blocks, np.int64)
        return (b[:, None] * self.BS + np.arange(self.BS)[None, :]).reshape(-1)

    def ensure(self, layer: int, dtype) -> None:
        if self.k[layer] is None:
            shape = (self.NB * self.BS, self.H, self.D)
            self.k[layer] = self.mx.zeros(shape, dtype)
            self.v[layer] = self.mx.zeros(shape, dtype)

    def pool_mx_eval(self, *xs) -> None:
        self.mx.eval(*xs)

    def nbytes(self) -> int:
        return sum(int(x.nbytes) for x in self.k + self.v if x is not None)

    def compact(self, new_nb: int) -> bool:
        """Shrink the pool to new_nb blocks (rev 3, review #8: sm_memguard's shrink lowers kv_budget, but a fixed pool
        would free nothing). Live blocks move to ids 0..k-1 (exact copies), every view's tables are remapped, and the
        pool is rebuilt ONE LAYER AT A TIME (transient: one layer's old + new buffers). Between forwards only. False
        (nothing done) if the live blocks do not fit."""
        mx = self.mx
        live = sorted({int(b) for v in self.views for t in v.tables for b in t})
        if len(live) > new_nb or new_nb >= self.NB:
            return False
        if any(v._in_fwd >= 0 for v in self.views):
            raise PagedFail("DS_PAGED_FAIL compaction inside a forward")
        remap = {old: i for i, old in enumerate(live)}
        src = mx.array(self.slots(live).astype(np.int32)) if live else None
        dst = mx.array(self.slots(range(len(live))).astype(np.int32)) if live else None
        for li in range(self.L):
            for name in ("k", "v"):
                old = getattr(self, name)[li]
                if old is None:
                    continue
                new = mx.zeros((new_nb * self.BS, self.H, self.D), old.dtype)
                if live:
                    g = old[src]
                    mx.eval(g)
                    new[dst] = g
                mx.eval(new)
                getattr(self, name)[li] = new
                del old
        ref = np.zeros(new_nb, np.int64)
        for o, i in remap.items():
            ref[i] = self.ref[o]
        for v in self.views:
            v.tables = [[remap[int(b)] for b in t] for t in v.tables]
            v._invalidate()
        self.ref, self.NB = ref, int(new_nb)
        self.free = list(range(new_nb - 1, len(live) - 1, -1))
        self.stats["compactions"] = self.stats.get("compactions", 0) + 1
        mx.clear_cache()
        return True

    def new_view(self) -> "PagedView":
        v = PagedView(self)
        self.views.append(v)
        return v

    def drop(self) -> None:
        """rev 11 (audit M1): release every view and drop the K / V arrays NOW (deterministic, whatever still refers
        to this pool object or its views)."""
        self.gc(None)
        self.k = [None] * self.L
        self.v = [None] * self.L

    def gc(self, keep: Optional["PagedView"]) -> None:
        """Release every view but `keep` (the engine dropped them: an emptied batch, a merged admission wave)."""
        for v in list(self.views):
            if v is not keep:
                v.release()
        self.views = [keep] if keep is not None else []


class PagedView:
    """A batch of rows (one engine `caches` list): per row a block table and a logical length. The engine calls cache
    methods once PER LAYER with the same argument; the view applies an operation at layer 0 and checks that layers
    1..L-1 repeat exactly that call (else DS_PAGED_FAIL)."""

    def __init__(self, pool: PagedPool):
        self.pool = pool
        self.tables: List[List[int]] = []
        self.lens: List[int] = []
        self._op: Optional[list] = None
        self._cur: Optional[dict] = None          # the current forward's write slots / tables (until the next forward)
        self._in_fwd = -1                           # next layer expected in the current forward (-1: none)
        self._offset = None
        self._chunk_ok = False                      # rev 12: multi-token (chunked prefill) forwards allowed, 1 row only
        self.layers = [PagedLayerCache(self, i) for i in range(pool.L)]

    # ---- per-layer dedupe of engine operations
    def _layer_op(self, layer: int, kind: str, token, fn) -> None:
        L = self.pool.L
        if self._in_fwd >= 0:
            raise PagedFail(f"DS_PAGED_FAIL {kind} inside a forward (layer {self._in_fwd} pending)")
        if layer == 0:
            if self._op is not None and self._op[2] != L:
                raise PagedFail(f"DS_PAGED_FAIL {self._op[0]} reached {self._op[2]} of {L} layers before {kind}")
            fn()
            self._op = [kind, token, 1]
            return
        if self._op is None or self._op[0] != kind or self._op[1] is not token or self._op[2] != layer:
            raise PagedFail(f"DS_PAGED_FAIL layer {layer} {kind} does not repeat layer 0's call ({self._op and self._op[:1]})")
        self._op[2] += 1

    def _invalidate(self) -> None:
        self._offset = None
        self._cur = None

    # ---- row operations
    def filter(self, idx) -> None:
        """Rows -> rows[idx] (keep, reorder, repeat: a repeated row SHARES its blocks)."""
        idx = [int(i) for i in np.asarray(idx).reshape(-1)]
        new_t = [list(self.tables[i]) for i in idx]
        new_l = [int(self.lens[i]) for i in idx]
        for t in new_t:
            self.pool.incref(t)
        for t in self.tables:
            self.pool.decref(t)
        self.tables, self.lens = new_t, new_l
        self._invalidate()

    def extend(self, other: "PagedView") -> None:
        """Append other's rows (their blocks move; other becomes empty)."""
        if other.pool is not self.pool:
            raise PagedFail("DS_PAGED_FAIL extend across pools")
        self.tables += other.tables
        self.lens += other.lens
        other.tables, other.lens = [], []
        other._invalidate()
        self._invalidate()

    def release(self) -> None:
        for t in self.tables:
            self.pool.decref(t)
        self.tables, self.lens = [], []
        self._invalidate()
        if self in self.pool.views:              # rev 10 (memory review BLOCKER): break the pool <-> view cycle, so a
            self.pool.views.remove(self)         # dropped pool is freed at once, not at the next cyclic GC
        # rev 11 (audit M1): view.layers[i].view is this view, a cycle that pinned the pool until a cyclic GC. A
        # released view holds no blocks; dropping its layer list leaves no cycle, so refcounting frees view and pool
        self.layers = []

    def alloc_tokens(self) -> int:
        """Pool tokens this view holds (shared blocks once)."""
        return len({b for t in self.tables for b in t}) * self.pool.BS

    def load_batch(self, bcaches) -> None:
        """Copy the rows of prefilled mlx_vlm BatchKVCaches (one per layer, same rows / padding) into new blocks,
        without their left padding (exact copies)."""
        mx, P = self.pool.mx, self.pool
        c0 = bcaches[0]
        end = int(c0._idx)
        pads = [int(x) for x in np.asarray(c0.left_padding).reshape(-1)]
        lens = [end - p for p in pads]
        if any(n <= 0 for n in lens):
            raise PagedFail(f"DS_PAGED_FAIL empty prefilled row (lengths {lens})")
        tables = [[P.alloc() for _ in range(-(-n // P.BS))] for n in lens]
        dst = mx.array(np.concatenate([P.slots(t)[:n] for t, n in zip(tables, lens)]).astype(np.int32))
        for li, c in enumerate(bcaches):
            if int(c._idx) != end or [int(x) for x in np.asarray(c.left_padding).reshape(-1)] != pads:
                raise PagedFail(f"DS_PAGED_FAIL layer {li} prefill layout differs from layer 0")
            P.ensure(li, c.keys.dtype)
            sk = mx.concatenate([c.keys[u, :, p:end, :].transpose(1, 0, 2) for u, p in enumerate(pads)], axis=0)
            sv = mx.concatenate([c.values[u, :, p:end, :].transpose(1, 0, 2) for u, p in enumerate(pads)], axis=0)
            P.k[li][dst] = sk.astype(P.k[li].dtype)
            P.v[li][dst] = sv.astype(P.v[li].dtype)
            mx.eval(P.k[li], P.v[li])            # per layer: at most one layer's row copies are alive at a time
            del sk, sv
        self.tables += tables
        self.lens += lens
        self._invalidate()

    # ---- one forward (one new token per row)
    def offset(self):
        if self._offset is None:
            self._offset = self.pool.mx.array(np.asarray(self.lens, np.int32))
        return self._offset

    def _begin(self) -> None:
        mx, P = self.pool.mx, self.pool
        if self._op is not None and self._op[2] != P.L:
            raise PagedFail(f"DS_PAGED_FAIL forward after an incomplete {self._op[0]}")
        B = len(self.tables)
        wslot = np.empty(B, np.int64)
        src, dst = [], []
        for r in range(B):
            pos, t = self.lens[r], self.tables[r]
            bi = pos // P.BS
            if bi == len(t):
                t.append(P.alloc())
            elif bi < len(t):
                b = t[bi]
                if P.ref[b] > 1:                     # copy-on-write of a shared partial block
                    nb = P.alloc()
                    P.decref([b])
                    t[bi] = nb
                    src.append(b)
                    dst.append(nb)
                    P.stats["cow"] += 1
            else:
                raise PagedFail(f"DS_PAGED_FAIL row {r} length {pos} beyond its {len(t)} blocks")
            wslot[r] = t[bi] * P.BS + pos % P.BS
        maxb = max(len(t) for t in self.tables)
        table = np.zeros((B, maxb), np.int32)
        for r, t in enumerate(self.tables):
            table[r, :len(t)] = t
        after = np.asarray(self.lens, np.int64) + 1
        self._cur = dict(
            wslot=mx.array(wslot.astype(np.int32)), table=mx.array(table), lens=mx.array(after.astype(np.int32)),
            cow_src=mx.array(P.slots(src).astype(np.int32)) if src else None,
            cow_dst=mx.array(P.slots(dst).astype(np.int32)) if dst else None,
            row_slots=[P.slots(t)[:n] for t, n in zip(self.tables, after)])
        self._in_fwd = 0

    def _begin_chunk(self, n: int) -> None:
        """rev 12 (audit N1): a CHUNK of n tokens of the view's single row (chunked prefill straight into the pool):
        blocks for positions lens .. lens+n-1 are allocated (the row is fresh and unshared), each query attends to
        the row's keys up to and including its own position (causal)."""
        mx, P = self.pool.mx, self.pool
        if self._op is not None and self._op[2] != P.L:
            raise PagedFail(f"DS_PAGED_FAIL forward after an incomplete {self._op[0]}")
        if len(self.tables) != 1:
            raise PagedFail(f"DS_PAGED_FAIL chunked prefill takes one row, got {len(self.tables)}")
        t, pos = self.tables[0], self.lens[0]
        if any(P.ref[b] > 1 for b in t):
            raise PagedFail("DS_PAGED_FAIL chunked prefill into a shared row")
        while len(t) * P.BS < pos + n:
            t.append(P.alloc())
        sl = P.slots(t)
        qpos = np.arange(pos, pos + n)
        T = pos + n
        self._cur = dict(wslot=mx.array(sl[pos:T].astype(np.int32)), kslot=mx.array(sl[:T].astype(np.int32)),
                         mask=mx.array(np.arange(T)[None, :] <= qpos[:, None]), n=n)
        self._in_fwd = 0

    def _write(self, layer: int, keys, values) -> None:
        if keys.shape[2] != 1 and self._chunk_ok:
            return self._write_chunk(layer, keys, values)
        if keys.shape[2] != 1:
            raise PagedFail(f"DS_PAGED_FAIL the paged cache takes ONE token per row per forward, got {keys.shape[2]} "
                            f"(prefill chunks run on BatchKVCache)")
        if keys.shape[0] != len(self.tables):
            raise PagedFail(f"DS_PAGED_FAIL batch {keys.shape[0]} != {len(self.tables)} rows")
        if layer == 0:
            self._begin()
        elif self._in_fwd != layer:
            raise PagedFail(f"DS_PAGED_FAIL layer {layer} written out of order (expected {self._in_fwd})")
        P, c = self.pool, self._cur
        P.ensure(layer, keys.dtype)
        if c["cow_src"] is not None:
            # materialise the copied blocks first, so the scatter below has the pool as its only input (donated in
            # place, never a whole-pool copy); copy-on-write happens only on the first write after a fork / clone
            gk, gv = P.k[layer][c["cow_src"]], P.v[layer][c["cow_src"]]
            P.pool_mx_eval(gk, gv)
            P.k[layer][c["cow_dst"]] = gk
            P.v[layer][c["cow_dst"]] = gv
        P.k[layer][c["wslot"]] = keys[:, :, 0, :].astype(P.k[layer].dtype)
        P.v[layer][c["wslot"]] = values[:, :, 0, :].astype(P.v[layer].dtype)
        self._in_fwd = layer + 1
        if layer == P.L - 1:                         # every layer has its token: commit the lengths
            self.lens = [n + 1 for n in self.lens]
            self._offset = None
            self._in_fwd = -1

    def _write_chunk(self, layer: int, keys, values) -> None:
        n = int(keys.shape[2])
        if keys.shape[0] != 1:
            raise PagedFail(f"DS_PAGED_FAIL chunked prefill batch {keys.shape[0]} != 1")
        if layer == 0:
            self._begin_chunk(n)
        elif self._in_fwd != layer or self._cur.get("n") != n:
            raise PagedFail(f"DS_PAGED_FAIL chunk layer {layer} out of order (expected {self._in_fwd})")
        P, c = self.pool, self._cur
        P.ensure(layer, keys.dtype)
        P.k[layer][c["wslot"]] = keys[0].transpose(1, 0, 2).astype(P.k[layer].dtype)     # (n, Hkv, D)
        P.v[layer][c["wslot"]] = values[0].transpose(1, 0, 2).astype(P.v[layer].dtype)
        self._in_fwd = layer + 1
        if layer == P.L - 1:
            self.lens = [self.lens[0] + n]
            self._offset = None
            self._in_fwd = -1

    def attend(self, layer: int, queries, scale: float):
        P, c = self.pool, self._cur
        if c is None:
            raise PagedFail("DS_PAGED_FAIL attention without a write in this forward")
        if "kslot" in c:                             # rev 12: a chunked-prefill forward (one row, n queries, causal)
            k = P.k[layer][c["kslot"]].transpose(1, 0, 2)[None].astype(queries.dtype)
            v = P.v[layer][c["kslot"]].transpose(1, 0, 2)[None].astype(queries.dtype)
            return P.mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=c["mask"])
        if P.impl == "metal":
            return paged_attention_metal(P.mx, queries, P.k[layer], P.v[layer], c["table"], c["lens"], float(scale),
                                         P.BS, P.nblk)
        return paged_attention_ref(P.mx, queries, P.k[layer], P.v[layer], c["row_slots"], float(scale))


class PagedLayerCache:
    """What a model layer sees as its cache (mlx_vlm Qwen3 Attention uses offset, update_and_fetch, make_mask; our
    dispatcher routes its scaled_dot_product_attention to attend)."""

    def __init__(self, view: PagedView, layer: int):
        self.view, self.layer = view, layer

    @property
    def offset(self):
        return self.view.offset()

    def update_and_fetch(self, keys, values):
        self.view._write(self.layer, keys, values)
        return self.view.pool.k[self.layer], self.view.pool.v[self.layer]

    def make_mask(self, N: int, return_array: bool = False, **kw):
        if N != 1 and not self.view._chunk_ok:
            raise PagedFail(f"DS_PAGED_FAIL mask for {N} queries (paged forwards are one token per row)")
        return None

    def attend(self, queries, scale):
        return self.view.attend(self.layer, queries, scale)

    def filter(self, idx):
        self.view._layer_op(self.layer, "filter", idx, lambda: self.view.filter(idx))

    def extend(self, other: "PagedLayerCache"):
        if not isinstance(other, PagedLayerCache) or other.layer != self.layer:
            raise PagedFail("DS_PAGED_FAIL extend with a non-paged / other-layer cache")
        self.view._layer_op(self.layer, "extend", other.view, lambda: self.view.extend(other.view))

    @property
    def state(self):
        k, v = self.view.pool.k[self.layer], self.view.pool.v[self.layer]
        return tuple(x for x in (k, v) if x is not None)

    def size(self):
        return max(self.view.lens) if self.view.lens else 0

    def empty(self):
        return not self.view.tables


# ================================================================================================= attention kernels
def paged_attention_ref(mx, queries, kpool, vpool, row_slots, scale: float):
    """Pure-MLX reference: per row, gather its own keys / values (logical order) and run MLX's SDPA with no mask --
    exactly MLX's decode attention on the UNPADDED row. queries (B, Hq, 1, D) -> (B, Hq, 1, D)."""
    outs = []
    for r, s in enumerate(row_slots):
        idx = mx.array(np.asarray(s, np.int32))
        k = kpool[idx].transpose(1, 0, 2)[None]            # (1, Hkv, n, D)
        v = vpool[idx].transpose(1, 0, 2)[None]
        outs.append(mx.fast.scaled_dot_product_attention(queries[r:r + 1], k.astype(queries.dtype),
                                                         v.astype(queries.dtype), scale=scale, mask=None))
    return mx.concatenate(outs, axis=0)


_PASS1 = r"""
    constexpr int EPT = D / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint y = thread_position_in_grid.y;          // b * HQ + hq
    const uint blk = thread_position_in_grid.z;
    const uint b = y / HQ;
    const uint hk = (y % HQ) / G;
    const int n = lens[b];
    const int maxb = table_shape[1];
    const float sc = scale[0];
    float qv[EPT];
    float o[EPT];
    for (int i = 0; i < EPT; i++) {
        qv[i] = sc * static_cast<float>(q[(size_t)y * D + lane * EPT + i]);
        o[i] = 0.0f;
    }
    float m = -FLT_MAX;                    // finite sentinels (MLX's own kernels' convention; no inf arithmetic)
    float s = 0.0f;
    for (int j = (int)blk; j < n; j += NBLK) {
        const int pb = table[(size_t)b * maxb + j / BS];
        const size_t base = ((size_t)(pb * BS + (j % BS)) * HKV + hk) * D + lane * EPT;
        float d = 0.0f;
        for (int i = 0; i < EPT; i++) {
            d += qv[i] * static_cast<float>(kpool[base + i]);
        }
        d = simd_sum(d);
        const float nm = max(m, d);
        const float f = exp(m - nm);
        const float e = exp(d - nm);
        s = s * f + e;
        for (int i = 0; i < EPT; i++) {
            o[i] = o[i] * f + e * static_cast<float>(vpool[base + i]);
        }
        m = nm;
    }
    const size_t ob = (size_t)y * NBLK + blk;
    for (int i = 0; i < EPT; i++) {
        part[ob * D + lane * EPT + i] = o[i];
    }
    if (lane == 0) {
        sums[ob] = s;
        maxs[ob] = m;
    }
"""

_PASS2 = r"""
    constexpr int EPT = D / 32;
    const uint lane = thread_position_in_threadgroup.x;
    const uint y = thread_position_in_grid.y;
    float gm = -FLT_MAX;
    for (int k = 0; k < NBLK; k++) {
        if (sums[(size_t)y * NBLK + k] > 0.0f) {
            gm = max(gm, maxs[(size_t)y * NBLK + k]);
        }
    }
    float tot = 0.0f;
    float o[EPT];
    for (int i = 0; i < EPT; i++) {
        o[i] = 0.0f;
    }
    for (int k = 0; k < NBLK; k++) {
        const float sk = sums[(size_t)y * NBLK + k];
        const float f = (sk > 0.0f) ? exp(maxs[(size_t)y * NBLK + k] - gm) : 0.0f;   // empty partition: no keys
        tot += sk * f;
        for (int i = 0; i < EPT; i++) {
            o[i] += part[((size_t)y * NBLK + k) * D + lane * EPT + i] * f;
        }
    }
    for (int i = 0; i < EPT; i++) {
        out[(size_t)y * D + lane * EPT + i] = static_cast<T>(tot > 0.0f ? o[i] / tot : 0.0f);
    }
"""
_HEADER = "#include <metal_simdgroup>\nusing namespace metal;\n"
_KERNELS: Dict[str, object] = {}


def _kernels(mx):
    if not _KERNELS:
        _KERNELS["p1"] = mx.fast.metal_kernel(name="ds_paged_decode_p1",
                                              input_names=["q", "kpool", "vpool", "table", "lens", "scale"],
                                              output_names=["part", "sums", "maxs"], source=_PASS1, header=_HEADER)
        _KERNELS["p2"] = mx.fast.metal_kernel(name="ds_paged_decode_p2", input_names=["part", "sums", "maxs"],
                                              output_names=["out"], source=_PASS2, header=_HEADER)
    return _KERNELS


def paged_attention_metal(mx, queries, kpool, vpool, table, lens, scale: float, block_size: int, nblk: int):
    """Two-pass paged decode attention (GPU). Pass 1: grid (32, B*Hq, nblk), threadgroup (32, G, 1): one SIMD group per
    query head, the G heads of one KV head share a threadgroup; key j of a row goes to partition j % nblk (MLX's
    2-pass split), physical slot table[b, j // BS] * BS + j % BS; online softmax in fp32. Pass 2: per (row, head)
    combine the nblk partials. queries (B, Hq, 1, D) -> (B, Hq, 1, D) in queries.dtype."""
    B, Hq, Lq, D = queries.shape
    Hkv = kpool.shape[1]
    if Lq != 1 or D % 32 or Hq % Hkv:
        raise PagedFail(f"DS_PAGED_FAIL metal kernel shapes q {queries.shape} kv heads {Hkv}")
    G = Hq // Hkv
    kk = _kernels(mx)
    q = mx.contiguous(queries.reshape(B, Hq, D))
    sc = mx.array([scale], mx.float32)
    part, sums, maxs = kk["p1"](
        inputs=[q, kpool, vpool, table, lens, sc],
        template=[("T", queries.dtype), ("D", int(D)), ("HQ", int(Hq)), ("HKV", int(Hkv)), ("G", int(G)),
                  ("BS", int(block_size)), ("NBLK", int(nblk))],
        grid=(32, B * Hq, int(nblk)), threadgroup=(32, G, 1),
        output_shapes=[(B, Hq, int(nblk), D), (B, Hq, int(nblk)), (B, Hq, int(nblk))],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return kk["p2"](inputs=[part, sums, maxs], template=[("T", queries.dtype), ("D", int(D)), ("NBLK", int(nblk))],
                    grid=(32, B * Hq, 1), threadgroup=(32, 1, 1), output_shapes=[(B, Hq, 1, D)],
                    output_dtypes=[queries.dtype])[0]


def emulate_kernel_np(q, kpool, vpool, table, lens, scale, block_size, nblk):
    """numpy transcription of _PASS1 / _PASS2 (same indexing, same partition order, fp32): the CPU check of the
    kernel's ALGORITHM. q (B, Hq, D); pools (slots, Hkv, D); table (B, maxb); lens (B,). -> (B, Hq, D) float32."""
    q, kp, vp = (np.asarray(x, np.float32) for x in (q, kpool, vpool))
    B, Hq, D = q.shape
    Hkv = kp.shape[1]
    G = Hq // Hkv
    out = np.zeros((B, Hq, D), np.float32)
    for b in range(B):
        for hq in range(Hq):
            hk = hq // G
            qv = np.float32(scale) * q[b, hq]
            FMIN = np.float32(-np.finfo(np.float32).max)
            P, S, M = np.zeros((nblk, D), np.float32), np.zeros(nblk, np.float32), np.full(nblk, FMIN, np.float32)
            for blk in range(nblk):
                m, s, o = FMIN, np.float32(0), np.zeros(D, np.float32)
                for j in range(blk, int(lens[b]), nblk):
                    slot = int(table[b, j // block_size]) * block_size + j % block_size
                    d = np.float32(np.dot(qv, kp[slot, hk]))
                    nm = max(m, d)
                    f, e = np.float32(np.exp(m - nm)), np.float32(np.exp(d - nm))
                    s = s * f + e
                    o = o * f + e * vp[slot, hk]
                    m = nm
                P[blk], S[blk], M[blk] = o, s, m
            gm = M[S > 0].max() if (S > 0).any() else FMIN
            f = np.where(S > 0, np.exp(np.minimum(M - gm, 0.0)), 0.0).astype(np.float32)
            tot = float((S * f).sum())
            out[b, hq] = (P * f[:, None]).sum(0) / tot if tot > 0 else 0.0
    return out


# ============================================================================================ attention dispatcher
def _attn_modules(layers):
    mods = []
    for ly in layers:
        a = getattr(ly, "self_attn", None)
        if a is None:
            raise PagedFail("DS_PAGED_FAIL a decoder layer has no self_attn")
        m = type(a).__module__
        if m not in ALLOWED_ATTN_MODULES:
            raise PagedFail(f"DS_PAGED_FAIL paged KV supports {ALLOWED_ATTN_MODULES} only, not {m}")
        if m not in mods:
            mods.append(m)
    return mods


@contextmanager
def paged_attention_installed(layers):
    """While inside: the attention module's `scaled_dot_product_attention` global (imported from mlx_vlm.models.base)
    routes calls whose cache is a PagedLayerCache to the paged attention and passes every other call through to the
    original function unchanged. Restored on exit (nesting-safe)."""
    saved = {}
    for m in _attn_modules(layers):
        mod = sys.modules[m]
        orig = getattr(mod, "scaled_dot_product_attention", None)
        if orig is None:
            raise PagedFail(f"DS_PAGED_FAIL {m} has no scaled_dot_product_attention to route")
        if getattr(orig, "_ds_paged", False):
            continue

        def disp(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None, _orig=orig):
            if isinstance(cache, PagedLayerCache):
                if mask is not None or sinks is not None:
                    raise PagedFail("DS_PAGED_FAIL paged attention got a mask / sinks")
                return cache.attend(queries, scale)
            return _orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
        disp._ds_paged = True
        disp._ds_orig = orig
        saved[m] = orig
        mod.scaled_dot_product_attention = disp
    try:
        yield
    finally:
        for m, orig in saved.items():
            sys.modules[m].scaled_dot_product_attention = orig


# ======================================================================================================== engine mixin
class PagedKVMixin:
    """Mix in FIRST, before a bc_mlx.Engine subclass whose _prefill is bc_mlx.Engine._prefill (bc_mlx.Engine,
    sm_mlx.SandEngine, MemGuardMixin + SandEngine). Knobs (SPEEDUP, outside every content key; the run's meta should
    record them): paged_block_size, paged_pool_tokens (default kv_budget + 2 blocks per max row: the budget the engine
    keeps the allocation under; above it the pool raises BC_MEM_FAIL DS_PAGED_POOL_FULL, the queue's retry path), paged_impl
    ("auto": metal on GPU, ref on CPU), paged_nblk (pass-1 partitions)."""

    def __init__(self, *a, paged_block_size: int = DEFAULT_BLOCK, paged_pool_tokens: Optional[int] = None,
                 paged_impl: str = "auto", paged_nblk: int = DEFAULT_NBLK, paged_prefill_tokens: int = 2048,
                 paged_chunk_tokens: int = 512, **kw):
        super().__init__(*a, **kw)
        import bc_mlx as M
        nxt = next(k for k in type(self).__mro__[type(self).__mro__.index(PagedKVMixin) + 1:] if "_prefill" in k.__dict__)
        if nxt is not M.Engine:
            raise PagedFail(f"DS_PAGED_FAIL the next _prefill after PagedKVMixin is {nxt.__name__}, not bc_mlx.Engine's "
                            f"(this mixin replaces it; unsupported engine)")
        _attn_modules(self.b.layers)
        self.paged_bs, self.paged_impl, self.paged_nblk = int(paged_block_size), paged_impl, int(paged_nblk)
        # rev 10 (memory review MAJOR): the padded prefill caches of an admission sit ON TOP of the fixed pool; they are
        # built in sub-waves of at most paged_prefill_tokens padded token-rows (a longer single prompt goes alone)
        self.paged_prefill_tokens = int(paged_prefill_tokens)
        # rev 12 (audit N1): a single prompt whose padded prefill would allocate more than paged_prefill_tokens slots
        # (a re-admitted parked row: prompt + generated tokens) is prefilled STRAIGHT INTO THE POOL in chunks of
        # paged_chunk_tokens tokens, so the transient is one chunk however long the row is
        self.paged_chunk_tokens = int(paged_chunk_tokens)
        self.paged_pool_tokens = int(paged_pool_tokens) if paged_pool_tokens else \
            int(self.kv_budget) + 2 * int(self.max_rows) * self.paged_bs
        self.pool: Optional[PagedPool] = None
        self.stats.update(paged=1, paged_block_size=self.paged_bs, paged_cow=0, paged_peak_blocks=0,
                          paged_pool_tokens=self.paged_pool_tokens, paged_impl=None)

    def _dims(self):
        a = self.b.layers[0].self_attn
        return len(self.b.layers), int(a.n_kv_heads), int(a.k_norm.weight.shape[0])

    def run(self, groups, controller=None, on_group_done=None):
        L, H, D = self._dims()
        self.pool = PagedPool(self.mx, L, H, D, -(-self.paged_pool_tokens // self.paged_bs), self.paged_bs,
                              self.paged_impl, self.paged_nblk)
        self.stats["paged_impl"] = self.pool.impl
        try:
            with paged_attention_installed(self.b.layers):
                return super().run(groups, controller=controller, on_group_done=on_group_done)
        finally:
            self.pool.gc(None)
            self.stats["paged_cow"] += self.pool.stats["cow"]
            self.stats["paged_peak_blocks"] = max(self.stats["paged_peak_blocks"], self.pool.stats["peak_blocks"])
            self.stats["paged_leak_blocks"] = self.pool.used_blocks()
            self.pool.drop()                     # rev 11 (audit M1): the pool's arrays are freed here, not by a GC
            self.pool = None
            import gc
            gc.collect()
            self.mx.clear_cache()

    # bc_mlx.Engine._prefill with the padded prefill copied into pool blocks before the final column; rev 10: the
    # unique prompts are prefilled in SUB-WAVES of <= paged_prefill_tokens padded token-rows (rows x longest), each
    # copied into the pool and freed before the next, so the padded transient is bounded whatever re-admit wave arrives
    def _prefill(self, specs):
        mx = self.mx
        from mlx_vlm.generate.ar import _make_cache
        lm = self._lm()
        uniq: Dict = {}
        idx = []
        for s in specs:
            if len(s.tokens) < 2:
                raise RuntimeError(f"BC_FAIL row {s.key}: input shorter than 2 tokens")
            k = tuple(s.tokens[:-1])
            idx.append(uniq.setdefault(k, len(uniq)))
        U = list(uniq)
        self._clear_w()
        waves, cur = [], []
        # rev 11 (audit M2): count ALLOCATED slots: each row of a padded prefill cache gets ceil(Lmax / 256) x 256
        for u in U:
            if cur and (len(cur) + 1) * prefill_slots(max(len(x) for x in cur + [u])) > self.paged_prefill_tokens:
                waves.append(cur)
                cur = []
            cur.append(u)
        waves.append(cur)
        self.stats["paged_prefill_waves"] = self.stats.get("paged_prefill_waves", 0) + len(waves)
        view = None
        for W in waves:
            Lmax = max(len(u) for u in W)
            if len(W) == 1 and prefill_slots(Lmax) > self.paged_prefill_tokens:
                v = self.pool.new_view()
                v.tables, v.lens = [[]], [0]
                v._chunk_ok = True
                xa = mx.array(np.asarray(W[0], np.int32)[None])
                try:
                    for s0 in range(0, Lmax, self.paged_chunk_tokens):
                        lm.model(xa[:, s0:s0 + self.paged_chunk_tokens], v.layers)
                        mx.eval([c.state for c in v.layers])
                finally:
                    v._chunk_ok = False
                    v._invalidate()
                self.stats["paged_chunked_rows"] = self.stats.get("paged_chunked_rows", 0) + 1
                del xa
                mx.clear_cache()
                if view is None:
                    view = v
                else:
                    view.extend(v)
                    v.release()
                continue
            self.stats["paged_max_padded_slots"] = max(self.stats.get("paged_max_padded_slots", 0),
                                                       wave_slots(len(u) for u in W))
            pad = [Lmax - len(u) for u in W]
            x = np.zeros((len(W), Lmax), np.int32)
            for i, u in enumerate(W):
                x[i, pad[i]:] = u
            caches = _make_cache(lm, pad)
            xa = mx.array(x)
            for s0 in range(0, Lmax, self.prefill_step):
                lm.model(xa[:, s0:s0 + self.prefill_step], caches)
                mx.eval([c.state for c in caches])
            v = self.pool.new_view()
            v.load_batch(caches)
            del caches, xa
            mx.clear_cache()
            if view is None:
                view = v
            else:
                view.extend(v)
                v.release()
        self.stats["prefill_tokens"] += int(sum(len(u) for u in U))
        pc = view.layers
        ia = mx.array(np.asarray(idx, np.int32))
        for c in pc:
            c.filter(ia)
        rows = [self._new_live(s) for s in specs]
        last = mx.array(np.asarray([[s.tokens[-1]] for s in specs], np.int32))
        self._set_w(rows)
        out = lm(last, cache=pc)
        logits = (out.logits if hasattr(out, "logits") else out)[:, -1, :]
        self._clear_w()
        toks = self._sample(rows, logits)
        for r, t in zip(rows, toks):
            r.push_k += 1
            self._accept(r, t)
        self.stats["final_rows"] += len(rows)
        return pc, rows

    def _capacity(self, caches) -> int:
        v = caches[0].view
        n = len(v.tables)
        return -(-v.alloc_tokens() // n) if n else 0

    def _after_step(self, caches, live, gstate, done, events, controller, on_group_done):
        caches, live = super()._after_step(caches, live, gstate, done, events, controller, on_group_done)
        if self.pool is not None:
            self.pool.gc(caches[0].view if caches else None)
        return caches, live

    def _enforce_budget(self, caches, live, controller):
        # sm_mlx.RestartMixin projects rows x (capacity + sm_mlx.GROW) with GROW = 256, BatchKVCache's growth step; a
        # paged row grows by at most ONE block per step, so the projection uses the block size here (scoped: the module
        # global is restored right after; nothing else reads it in between)
        SMm = sys.modules.get("sm_mlx")
        old = getattr(SMm, "GROW", None) if SMm is not None else None
        if old is not None:
            SMm.GROW = self.paged_bs
        try:
            caches, live = super()._enforce_budget(caches, live, controller)
        finally:
            if old is not None:
                SMm.GROW = old
        caches, live = self._pool_relief(caches, live, controller)
        if self.pool is not None:
            self.pool.gc(caches[0].view if caches else None)
            # the memory guard lowered kv_budget: shrink the pool to the new budget (+ slack) once the rows fit
            target = -(-(int(self.kv_budget) + 2 * int(self.max_rows) * self.paged_bs) // self.paged_bs)
            if target < 0.9 * self.pool.NB and self.pool.used_blocks() + len(live) <= target:
                if self.pool.compact(target):
                    self.stats["paged_compactions"] = self.stats.get("paged_compactions", 0) + 1
                    self.stats["paged_pool_tokens_now"] = self.pool.NB * self.paged_bs
            self.stats["paged_peak_blocks"] = max(self.stats["paged_peak_blocks"], self.pool.stats["peak_blocks"])
        return caches, live

    def _pool_relief(self, caches, live, controller):
        """Keep one free block per live row for the next forward (its worst-case growth). Where the padded engine would
        run on above its budget (unparkable rows, up to its fail line), the pool parks / restarts instead of raising:
          1. park the longest unpushed row of a free group;
          2. park a whole lockstep group whose rows are all unpushed (another group stays);
          3. restart the pinned row with the least progress (never the longest; RestartMixin engines, no controller).
        Admission cannot undo it at once: the pool only runs short above kv_budget, where admission is blocked."""
        P = self.pool
        if P is None:
            return caches, live
        free_fn = getattr(controller, "free", lambda g: True) if controller is not None else (lambda g: True)
        while caches is not None and len(live) > 1 and P.used_blocks() + len(live) > P.NB:
            free = [i for i, r in enumerate(live) if r.spec.push is None and free_fn(r.spec.group)]
            groups: Dict = {}
            for i, r in enumerate(live):
                groups.setdefault(r.spec.group, []).append(i)
            cand = [g for g, ix in groups.items() if all(live[i].spec.push is None for i in ix)]
            if free:
                i = max(free, key=lambda j: len(live[j].gen) + live[j].spec.n_prompt)
                self.parked.append([self._resume_spec(live[i])])
                self.parked_groups.add(live[i].spec.group)
                caches, live = self._drop(caches, live, [i])
                self.stats["parks"] += 1
                self.stats["paged_relief_parks"] = self.stats.get("paged_relief_parks", 0) + 1
                continue
            if len(groups) > 1 and cand:
                g = max(cand, key=lambda g: max(len(live[i].gen) + live[i].spec.n_prompt for i in groups[g]))
                ix = groups[g]
                self.parked.append([self._resume_spec(live[i]) for i in ix])
                self.parked_groups.add(g)
                caches, live = self._drop(caches, live, ix)
                self.stats["parks"] += len(ix)
                self.stats["group_parks"] += 1
                self.stats["paged_relief_parks"] = self.stats.get("paged_relief_parks", 0) + len(ix)
                continue
            if hasattr(self, "_restart_spec") and controller is None:
                longest = max(range(len(live)), key=lambda j: (len(live[j].gen) + live[j].spec.n_prompt, -j))
                pinned = [i for i, r in enumerate(live) if r.spec.push is not None and i != longest]
                if pinned:
                    i = min(pinned, key=lambda j: (len(live[j].gen), j))
                    self.stats["restarts"] = self.stats.get("restarts", 0) + 1
                    self.stats["restart_tokens"] = self.stats.get("restart_tokens", 0) + max(0, int(live[i].n_dec) - 1)
                    self.stats["paged_relief_restarts"] = self.stats.get("paged_relief_restarts", 0) + 1
                    self.parked.append([self._restart_spec(live[i])])
                    self.parked_groups.add(live[i].spec.group)
                    caches, live = self._drop(caches, live, [i])
                    continue
            break                                   # nothing movable: the next allocation raises BC_MEM_FAIL
        return caches, live


def paged_class(engine_cls):
    """PagedKVMixin + engine_cls (a new class; engine_cls itself is unchanged)."""
    return type(f"Paged{engine_cls.__name__}", (PagedKVMixin, engine_cls), {})


KV_STEP = 256          # mlx_lm KVCache / BatchKVCache.step: a padded prefill cache allocates in steps of 256 slots


def prefill_slots(lmax: int) -> int:
    """Slots one row of a padded prefill cache allocates for a longest prompt of lmax tokens."""
    return -(-int(lmax) // KV_STEP) * KV_STEP


def wave_slots(prompt_lens) -> int:
    """Allocated slots of one padded prefill wave (rows x the longest, rounded to KV_STEP)."""
    prompt_lens = list(prompt_lens)
    return len(prompt_lens) * prefill_slots(max(prompt_lens)) if prompt_lens else 0


def pool_bytes(pool_tokens: int, n_layers: int, kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> int:
    return int(pool_tokens) * int(n_layers) * 2 * int(kv_heads) * int(head_dim) * int(dtype_bytes)

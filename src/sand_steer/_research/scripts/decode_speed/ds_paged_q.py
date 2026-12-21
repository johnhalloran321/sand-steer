"""decode_speed rev 22.4: QUANTIZED paged KV (SAND-opt x kv8 / kv4rot), Qwen3 only.

ds_paged.py (the bf16 paged engine, its gates kernel.json / engine.json and their fingerprint) is NOT changed: this
module subclasses it. What differs from ds_paged:
  * the pool holds, per QUANTIZED layer, mx.quantize's three arrays (packed uint32 (slots, Hkv, D*bits/32), scales and
    biases (slots, Hkv, D/group)); DENSE layers (kv8: the last, mlx_vlm's should_quantize_kv_layer; kv4rot: the first
    and last, ds_kv8.KV4ROT_PROTECT) stay bf16 exactly as in ds_paged. Quantization is per token and per head along D
    (group 64), the same call BatchQuantizedKVCache makes, so a page split never splits a quantization group and the
    pool's bytes equal the padded quantized cache's bytes slot for slot;
  * prefill runs on the scheme's own padded caches (ds_kv8.kv_applied: BatchQuantizedKVCache / the rotated caches),
    exactly as Block A's kv8 / kv4rot arms; load_batch copies the three arrays (exact). A layer whose prefill cache is
    not the expected format (dense where quantized is expected, other bits / group / rotation) is a DS_PAGED_FAIL:
    there is NO silent fallback to a dense run;
  * decode writes quantize the new token (Hadamard-rotated first for kv4rot, as ds_kv8's RotQuantCache);
  * decode attention: a BITS 8 / 4 variant of ds_paged's two-pass Metal kernel that DEQUANTIZES in its inner loop
    (w = scale x q + bias, rounded to the scales' dtype as mx.dequantize returns it), or the reference (per-row gather
    + mx.dequantize + MLX SDPA). kv4rot rotates the queries before and the output after (ds_kv8.rot_applied's sdpa).
Gate: ds_check --step qkernel (qkernel.json, fingerprint = this file + MLX versions) compares the Metal kernel with the
reference beyond ds_check's ULPS tolerance and FAILS loudly; the arms refuse to run without a current passing one.
"""
from __future__ import annotations

import hashlib
import os
import sys
from contextlib import contextmanager
from typing import Dict, List, Optional

import numpy as np

import ds_paged as DP

PagedFail = DP.PagedFail


# ============================================================================================ per-layer formats
def layer_formats(scheme: str, n_layers: int) -> List[Optional[dict]]:
    """Per layer: None (dense bf16) or dict(bits, group, rot) -- the SAME split as Block A's caches (ds_kv8)."""
    import ds_kv8 as K
    k = K.KV_SCHEMES.get(scheme)
    if not isinstance(k, dict) or not k.get("bits") or k.get("scheme") not in ("uniform", "rot"):
        raise PagedFail(f"DS_PAGED_FAIL qpaged: scheme {scheme!r} is not a quantized scheme (kv8 / kv4 / kv4rot)")
    bits, group, rot = int(k["bits"]), int(k["group"] or 64), k.get("scheme") == "rot"
    out: List[Optional[dict]] = []
    for i in range(n_layers):
        if rot:
            dense = bool(k.get("protect")) and i in (0, n_layers - 1)
        else:
            from mlx_vlm.models.cache import should_quantize_kv_layer
            dense = not should_quantize_kv_layer(i, n_layers)
        out.append(None if dense else dict(bits=bits, group=group, rot=rot))
    if not any(out):
        raise PagedFail(f"DS_PAGED_FAIL qpaged: scheme {scheme!r} quantizes no layer of {n_layers}")
    return out


def fingerprint() -> dict:
    """What qkernel.json is valid for: sha1 of this file + ds_paged.py + the mlx / mlx_vlm versions."""
    from importlib.metadata import version
    h = hashlib.sha1(b"qpaged")
    for fn in (os.path.abspath(__file__), os.path.abspath(DP.__file__)):     # pass 2 / the header live in ds_paged
        with open(fn, "rb") as f:
            h.update(f.read())
    v = {}
    for pkg in ("mlx", "mlx-vlm"):
        try:
            v[pkg] = version(pkg)
        except Exception:                    # noqa: BLE001
            v[pkg] = None
    return dict(code=h.hexdigest()[:16], **v)


def gate_why(ds_out: str) -> str:
    """'' if OUT/qkernel.json exists, passed and carries the CURRENT fingerprint; else why not."""
    import json
    p = os.path.join(ds_out, "qkernel.json")
    if not os.path.exists(p):
        return f"{p} missing (ds_check --step qkernel)"
    try:
        d = json.load(open(p))
    except ValueError:
        return f"{p} unreadable"
    if d.get("fingerprint") != fingerprint():
        return f"{p} was written for other qpaged code / MLX (stale fingerprint)"
    if d.get("failed") != 0 or not d.get("cases"):
        return f"{p}: the quantized kernel disagreed with the reference ({d.get('failed')} cases)"
    if d.get("footprint_fail"):                      # 22.15d (audit S1): a step over the 9.2 GiB footprint line
        return f"{p}: {d['footprint_fail']}"
    return ""


def had(x):
    import ds_kv8 as K
    return K.had(x)


# ============================================================================================ pool / view
class QPagedPool(DP.PagedPool):
    def __init__(self, mx, n_layers, kv_heads, head_dim, n_blocks, block_size=DP.DEFAULT_BLOCK, impl="auto",
                 nblk=DP.DEFAULT_NBLK, fmt: Optional[List[Optional[dict]]] = None):
        super().__init__(mx, n_layers, kv_heads, head_dim, n_blocks, block_size, impl, nblk)
        if fmt is None or len(fmt) != self.L:
            raise PagedFail(f"DS_PAGED_FAIL qpaged pool needs one format per layer ({self.L})")
        self.fmt = list(fmt)
        self.stats.update(quant_writes=0)

    def _shapes(self, layer: int, nslots: int):
        f = self.fmt[layer]
        if f is None:
            return None
        return ((nslots, self.H, self.D * f["bits"] // 32), (nslots, self.H, self.D // f["group"]))

    def ensure(self, layer: int, dtype) -> None:
        if self.k[layer] is not None:
            return
        f = self.fmt[layer]
        if f is None:
            return super().ensure(layer, dtype)
        mx = self.mx
        sp, sg = self._shapes(layer, self.NB * self.BS)
        for name in ("k", "v"):
            getattr(self, name)[layer] = (mx.zeros(sp, mx.uint32), mx.zeros(sg, dtype), mx.zeros(sg, dtype))

    def pool_mx_eval(self, *xs) -> None:
        self.mx.eval(*xs)

    def nbytes(self) -> int:
        n = 0
        for x in self.k + self.v:
            if x is None:
                continue
            n += sum(int(y.nbytes) for y in x) if isinstance(x, tuple) else int(x.nbytes)
        return n

    def compact(self, new_nb: int) -> bool:
        """ds_paged.PagedPool.compact over every array of a layer (dense: one; quantized: packed / scales / biases)."""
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
                parts = old if isinstance(old, tuple) else (old,)
                newp = []
                for x in parts:
                    nx = mx.zeros((new_nb * self.BS,) + tuple(x.shape[1:]), x.dtype)
                    if live:
                        g = x[src]
                        mx.eval(g)
                        nx[dst] = g
                    mx.eval(nx)
                    newp.append(nx)
                getattr(self, name)[li] = tuple(newp) if isinstance(old, tuple) else newp[0]
                del old, parts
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

    def new_view(self) -> "QPagedView":
        v = QPagedView(self)
        self.views.append(v)
        return v

    # ---- slot-level helpers
    def put(self, layer: int, which: str, slots, x) -> None:
        """Write dense x (n, Hkv, D) at `slots` of layer's K or V (quantized layers: rotate + quantize first)."""
        f = self.fmt[layer]
        arr = getattr(self, which)
        if f is None:
            arr[layer][slots] = x.astype(arr[layer].dtype)
            return
        if f["rot"]:
            x = had(x)
        q = self.mx.quantize(x, group_size=f["group"], bits=f["bits"])
        for dst, src in zip(arr[layer], q):
            dst[slots] = src.astype(dst.dtype)
        self.stats["quant_writes"] += 1

    def put_kv(self, layer: int, slots, k, v) -> None:
        """rev 22.15a: put() of K and V with ONE mx.quantize over both (stacked on the row axis: quantization is per
        row / head / group along D, so the bits equal two separate calls); dense layers as put()."""
        f = self.fmt[layer]
        if f is None:
            self.put(layer, "k", slots, k)
            self.put(layer, "v", slots, v)
            return
        mx = self.mx
        x = mx.concatenate([k, v], axis=0)
        if f["rot"]:
            x = had(x)
        n = int(k.shape[0])
        q = self.mx.quantize(x, group_size=f["group"], bits=f["bits"])
        for name, sl in (("k", slice(0, n)), ("v", slice(n, 2 * n))):
            for dst, src in zip(getattr(self, name)[layer], q):
                dst[slots] = src[sl].astype(dst.dtype)
        self.stats["quant_writes"] += 2

    def take(self, layer: int, which: str, slots, dtype):
        """(1, Hkv, n, D) dense values at `slots` (quantized: mx.dequantize; still in the ROTATED basis for kv4rot)."""
        f = self.fmt[layer]
        arr = getattr(self, which)[layer]
        if f is None:
            return arr[slots].transpose(1, 0, 2)[None].astype(dtype)
        p, s, b = (x[slots].transpose(1, 0, 2)[None] for x in arr)
        return self.mx.dequantize(p, s, b, group_size=f["group"], bits=f["bits"]).astype(dtype)

    def copy_slots(self, layer: int, src, dst) -> None:
        for name in ("k", "v"):
            arr = getattr(self, name)[layer]
            parts = arr if isinstance(arr, tuple) else (arr,)
            gs = [x[src] for x in parts]
            self.pool_mx_eval(*gs)
            for x, g in zip(parts, gs):
                x[dst] = g


class QPagedView(DP.PagedView):
    def load_batch(self, bcaches) -> None:
        """ds_paged.PagedView.load_batch for the scheme's padded caches: dense layers copy keys / values, quantized
        layers their (packed, scales, biases); every layer's cache must be the format the pool expects."""
        mx, P = self.pool.mx, self.pool
        c0 = bcaches[0]
        end = int(c0._idx)
        pads = [int(x) for x in np.asarray(c0.left_padding).reshape(-1)]
        lens = [end - p for p in pads]
        if any(n <= 0 for n in lens):
            raise PagedFail(f"DS_PAGED_FAIL empty prefilled row (lengths {lens})")
        if len(bcaches) != P.L:
            raise PagedFail(f"DS_PAGED_FAIL qpaged: {len(bcaches)} prefill caches for {P.L} layers")
        for li, c in enumerate(bcaches):
            f, quant = P.fmt[li], isinstance(c.keys, tuple)
            if (f is None) == quant:
                raise PagedFail(f"DS_PAGED_FAIL qpaged layer {li}: prefill cache is {'quantized' if quant else 'dense'} "
                                f"but the pool expects {'dense' if f is None else 'quantized'} (no dense fallback)")
            if f is not None and (int(c.bits) != f["bits"] or int(c.group_size) != f["group"]
                                  or bool(getattr(c, "_ds_rot", False)) != f["rot"]):
                raise PagedFail(f"DS_PAGED_FAIL qpaged layer {li}: prefill cache bits {c.bits} group {c.group_size} "
                                f"rot {getattr(c, '_ds_rot', False)} != the pool's {f}")
        tables = [[P.alloc() for _ in range(-(-n // P.BS))] for n in lens]
        dst = mx.array(np.concatenate([P.slots(t)[:n] for t, n in zip(tables, lens)]).astype(np.int32))
        for li, c in enumerate(bcaches):
            if int(c._idx) != end or [int(x) for x in np.asarray(c.left_padding).reshape(-1)] != pads:
                raise PagedFail(f"DS_PAGED_FAIL layer {li} prefill layout differs from layer 0")
            dtype = (c.keys[1] if isinstance(c.keys, tuple) else c.keys).dtype
            P.ensure(li, dtype)
            for name, src in (("k", c.keys), ("v", c.values)):
                parts_src = src if isinstance(src, tuple) else (src,)
                arr = getattr(P, name)[li]
                parts_dst = arr if isinstance(arr, tuple) else (arr,)
                for xs, xd in zip(parts_src, parts_dst):
                    g = mx.concatenate([xs[u, :, p:end, :].transpose(1, 0, 2) for u, p in enumerate(pads)], axis=0)
                    xd[dst] = g.astype(xd.dtype)
                    del g
            mx.eval(*[x for name in ("k", "v") for x in (getattr(P, name)[li] if isinstance(getattr(P, name)[li], tuple)
                                                          else (getattr(P, name)[li],))])
        self.tables += tables
        self.lens += lens
        self._invalidate()

    def _write(self, layer: int, keys, values) -> None:
        if keys.shape[2] != 1 and self._chunk_ok:
            return self._write_chunk(layer, keys, values)
        if keys.shape[2] != 1:
            raise PagedFail(f"DS_PAGED_FAIL the paged cache takes ONE token per row per forward, got {keys.shape[2]}")
        if keys.shape[0] != len(self.tables):
            raise PagedFail(f"DS_PAGED_FAIL batch {keys.shape[0]} != {len(self.tables)} rows")
        if layer == 0:
            self._begin()
        elif self._in_fwd != layer:
            raise PagedFail(f"DS_PAGED_FAIL layer {layer} written out of order (expected {self._in_fwd})")
        P, c = self.pool, self._cur
        P.ensure(layer, keys.dtype)
        if c["cow_src"] is not None:
            P.copy_slots(layer, c["cow_src"], c["cow_dst"])
        P.put_kv(layer, c["wslot"], keys[:, :, 0, :], values[:, :, 0, :])     # rev 22.15a: one quantize
        self._in_fwd = layer + 1
        if layer == P.L - 1:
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
        P.put(layer, "k", c["wslot"], keys[0].transpose(1, 0, 2))
        P.put(layer, "v", c["wslot"], values[0].transpose(1, 0, 2))
        self._in_fwd = layer + 1
        if layer == P.L - 1:
            self.lens = [self.lens[0] + n]
            self._offset = None
            self._in_fwd = -1

    def attend(self, layer: int, queries, scale: float):
        P, c = self.pool, self._cur
        f = P.fmt[layer]
        if f is None:
            return super().attend(layer, queries, scale)          # a dense (protected) layer: ds_paged's own path
        if c is None:
            raise PagedFail("DS_PAGED_FAIL attention without a write in this forward")
        q = had(queries) if f["rot"] else queries
        if "kslot" in c:
            k = P.take(layer, "k", c["kslot"], q.dtype)
            v = P.take(layer, "v", c["kslot"], q.dtype)
            out = P.mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=c["mask"])
        elif P.impl == "metal":
            # rev 22.13 (audit M1): v2 only -- a shape without a v2 lane mapping FAILS loudly (no silent v1 fallback;
            # every queued shape maps, and the engine refuses such a model before decoding, QPagedKVMixin.run)
            if not _v2_ok(q.shape[-1], q.shape[1] // P.H, f["bits"], f["group"]):
                raise PagedFail(f"DS_PAGED_FAIL qpaged: no v2 lane mapping for D {q.shape[-1]} G {q.shape[1] // P.H} "
                                f"bits {f['bits']} group {f['group']}")
            # rev 22.15a: the loaded selection (qkernel.json) for this bit width, else v2; the partition count
            # follows this forward's longest row (host-side, fixed for every layer of the step)
            out = qpaged_attention_selected(P.mx, q, P.k[layer], P.v[layer], c["table"], c["lens"], float(scale),
                                            P.BS, P.nblk, f["bits"], f["group"],
                                            max(len(x_) for x_ in c["row_slots"]))
        else:
            out = qpaged_attention_ref(P.mx, q, P.k[layer], P.v[layer], c["row_slots"], float(scale), f["bits"],
                                       f["group"])
        return had(out) if f["rot"] else out


# ============================================================================================ attention
def qpaged_attention_ref(mx, queries, kq, vq, row_slots, scale: float, bits: int, group: int):
    """Per row: gather its packed / scales / biases, mx.dequantize, MLX SDPA without a mask. (B, Hq, 1, D)."""
    outs = []
    for r, s in enumerate(row_slots):
        idx = mx.array(np.asarray(s, np.int32))
        k = mx.dequantize(*(x[idx].transpose(1, 0, 2)[None] for x in kq), group_size=group, bits=bits)
        v = mx.dequantize(*(x[idx].transpose(1, 0, 2)[None] for x in vq), group_size=group, bits=bits)
        outs.append(mx.fast.scaled_dot_product_attention(queries[r:r + 1], k.astype(queries.dtype),
                                                         v.astype(queries.dtype), scale=scale, mask=None))
    return mx.concatenate(outs, axis=0)


_QPASS1 = r"""
    constexpr int EPT = D / 32;
    constexpr int PER = 32 / BITS;                 // values per uint32 word (mx.quantize's packing, low bits first)
    constexpr int WPR = D / PER;                   // words per (slot, head)
    constexpr int GPR = D / GS;                    // quantization groups per (slot, head)
    constexpr uint QMASK = (1u << BITS) - 1u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint y = thread_position_in_grid.y;      // b * HQ + hq
    const uint blk = thread_position_in_grid.z;
    const uint b = y / HQ;
    const uint hk = (y % HQ) / G;
    const int n = lens[b];
    const int maxb = table_shape[1];
    const float sc = scale[0];
    const int e0 = lane * EPT;
    const int gi = e0 / GS;
    float qv[EPT];
    float o[EPT];
    for (int i = 0; i < EPT; i++) {
        qv[i] = sc * static_cast<float>(q[(size_t)y * D + e0 + i]);
        o[i] = 0.0f;
    }
    float m = -FLT_MAX;
    float s = 0.0f;
    for (int j = (int)blk; j < n; j += NBLK) {
        const int pb = table[(size_t)b * maxb + j / BS];
        const size_t sh = (size_t)(pb * BS + (j % BS)) * HKV + hk;
        const float kS = static_cast<float>(ks[sh * GPR + gi]);
        const float kB = static_cast<float>(kb[sh * GPR + gi]);
        float d = 0.0f;
        for (int i = 0; i < EPT; i++) {
            const int e = e0 + i;
            const uint w = kp[sh * WPR + e / PER];
            const float qq = static_cast<float>((w >> ((e % PER) * BITS)) & QMASK);
            d += qv[i] * static_cast<float>(static_cast<ST>(kS * qq + kB));
        }
        d = simd_sum(d);
        const float nm = max(m, d);
        const float f = exp(m - nm);
        const float ee = exp(d - nm);
        s = s * f + ee;
        const float vS = static_cast<float>(vs[sh * GPR + gi]);
        const float vB = static_cast<float>(vb[sh * GPR + gi]);
        for (int i = 0; i < EPT; i++) {
            const int e = e0 + i;
            const uint w = vp[sh * WPR + e / PER];
            const float qq = static_cast<float>((w >> ((e % PER) * BITS)) & QMASK);
            o[i] = o[i] * f + ee * static_cast<float>(static_cast<ST>(vS * qq + vB));
        }
        m = nm;
    }
    const size_t ob = (size_t)y * NBLK + blk;
    for (int i = 0; i < EPT; i++) {
        part[ob * D + e0 + i] = o[i];
    }
    if (lane == 0) {
        sums[ob] = s;
        maxs[ob] = m;
    }
"""
_QKERNELS: Dict[str, object] = {}


def _qkernels(mx):
    if not _QKERNELS:
        _QKERNELS["p1"] = mx.fast.metal_kernel(
            name="ds_qpaged_decode_p1", input_names=["q", "kp", "ks", "kb", "vp", "vs", "vb", "table", "lens", "scale"],
            output_names=["part", "sums", "maxs"], source=_QPASS1, header=DP._HEADER)
    return _QKERNELS


def qpaged_attention_metal(mx, queries, kq, vq, table, lens, scale: float, block_size: int, nblk: int, bits: int,
                           group: int):
    """ds_paged.paged_attention_metal with pass 1 reading the quantized pool (dequantized in the inner loop); pass 2
    is ds_paged's own combine kernel."""
    B, Hq, Lq, D = queries.shape
    Hkv = kq[0].shape[1]
    if Lq != 1 or D % 32 or Hq % Hkv or bits not in (4, 8) or group % (D // 32) or D % group:
        raise PagedFail(f"DS_PAGED_FAIL qpaged kernel shapes q {queries.shape} kv heads {Hkv} bits {bits} group {group}")
    G = Hq // Hkv
    q = mx.contiguous(queries.reshape(B, Hq, D))
    sc = mx.array([scale], mx.float32)
    part, sums, maxs = _qkernels(mx)["p1"](
        inputs=[q, kq[0], kq[1], kq[2], vq[0], vq[1], vq[2], table, lens, sc],
        template=[("T", queries.dtype), ("ST", kq[1].dtype), ("D", int(D)), ("HQ", int(Hq)), ("HKV", int(Hkv)),
                  ("G", int(G)), ("BS", int(block_size)), ("NBLK", int(nblk)), ("BITS", int(bits)), ("GS", int(group))],
        grid=(32, B * Hq, int(nblk)), threadgroup=(32, G, 1),
        output_shapes=[(B, Hq, int(nblk), D), (B, Hq, int(nblk)), (B, Hq, int(nblk))],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return DP._kernels(mx)["p2"](inputs=[part, sums, maxs],
                                 template=[("T", queries.dtype), ("D", int(D)), ("NBLK", int(nblk))],
                                 grid=(32, B * Hq, 1), threadgroup=(32, 1, 1), output_shapes=[(B, Hq, 1, D)],
                                 output_dtypes=[queries.dtype])[0]


def emulate_qkernel_np(q, kq, vq, table, lens, scale, block_size, nblk, bits, group, round_fn=None):
    """numpy transcription of _QPASS1 (unpacking, dequantization, partitions, online softmax) + ds_paged's pass 2.
    kq / vq = (packed uint32 (slots, Hkv, D*bits/32), scales, biases (slots, Hkv, D/group)); round_fn rounds a
    dequantized value to the scales' dtype (None: float32). -> (B, Hq, D) float32."""
    kp, ks, kb = (np.asarray(x) for x in kq)
    vp, vs, vb = (np.asarray(x) for x in vq)
    q = np.asarray(q, np.float32)
    B, Hq, D = q.shape
    Hkv = kp.shape[1]
    G = Hq // Hkv
    PER = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    rnd = round_fn or (lambda x: x)

    def deq(pk, s, bi, slot, hk):
        e = np.arange(D)
        w = pk[slot, hk][e // PER].astype(np.uint32)
        qq = ((w >> ((e % PER) * bits).astype(np.uint32)) & mask).astype(np.float32)
        g = e // group
        return rnd(np.float32(1) * s[slot, hk][g].astype(np.float32) * qq + bi[slot, hk][g].astype(np.float32))

    out = np.zeros((B, Hq, D), np.float32)
    FMIN = np.float32(-np.finfo(np.float32).max)
    for b in range(B):
        for hq in range(Hq):
            hk = hq // G
            qv = np.float32(scale) * q[b, hq]
            P, S, M = np.zeros((nblk, D), np.float32), np.zeros(nblk, np.float32), np.full(nblk, FMIN, np.float32)
            for blk in range(nblk):
                m, s, o = FMIN, np.float32(0), np.zeros(D, np.float32)
                for j in range(blk, int(lens[b]), nblk):
                    slot = int(table[b, j // block_size]) * block_size + j % block_size
                    d = np.float32(np.dot(qv, deq(kp, ks, kb, slot, hk)))
                    nm = max(m, d)
                    f, e = np.float32(np.exp(m - nm)), np.float32(np.exp(d - nm))
                    s = s * f + e
                    o = o * f + e * deq(vp, vs, vb, slot, hk)
                    m = nm
                P[blk], S[blk], M[blk] = o, s, m
            gm = M[S > 0].max() if (S > 0).any() else FMIN
            f = np.where(S > 0, np.exp(np.minimum(M - gm, 0.0)), 0.0).astype(np.float32)
            tot = float((S * f).sum())
            out[b, hq] = (P * f[:, None]).sum(0) / tot if tot > 0 else 0.0
    return out


# ============================================================================================ rev 22.12: kernel v2
# The quantized paged pass 1, rewritten (results/metal_qpaged_kernel.html fixes A-E; README_rev22_12.md derives it):
#  A  each lane owns WHOLE packed words (VW words = EPL = VW * 32 / BITS consecutive elements of D), loaded once per
#     token and unpacked from registers (8-bit: as_type<uchar4>; 4-bit: shifts);
#  B  one SIMD group per (row, KV head, partition) serves all G query heads of the KV head: every K / V value is
#     unpacked once and used G times;
#  C  the scale / bias fold: q . (s x + b) = s (q . x) + b (sum q) per lane (a lane's elements lie in ONE group):
#     the inner product runs on the raw integers, scale and bias apply once per lane and token; V accumulates
#     o += (p s) x + (p b). No per-element FMA-round to the scales' dtype: the result is the exact-arithmetic dequant
#     (the gate is the ULP gate vs the dequantize reference and vs MLX's quantized SDPA, which folds the same way);
#  D  vector loads (uint2 / uint4 per lane), one scale / bias load per GROUP (its first lane) broadcast by
#     simd_shuffle;
#  E  token tiling: the 32 lanes split into TPS = 32 / LPT segments (LPT = lanes per token), each segment runs its own
#     online softmax over its tokens, TILE tokens per iteration (independent dot products, one rescale per tile);
#     the segments merge (log-sum-exp) by simd_shuffle_xor at the end. Pass 2 is ds_paged's combine, unchanged.
# Grid (32, B * HKV, NBLK), threadgroup (32, 1, 1). Out-of-range tokens (j >= n) contribute nothing and read nothing;
# every simd_shuffle / simd_shuffle_xor runs on all 32 lanes (loop bounds are uniform).
_QPASS1_V2 = r"""
    constexpr int PER = 32 / BITS;                 // values per uint32 word (mx.quantize: low bits first)
    constexpr int WPR = D / PER;                   // words per (slot, head)
    constexpr int GPR = D / GS;                    // quantization groups per (slot, head)
    constexpr int EPL = VW * PER;                  // elements per lane per token
    constexpr int LPT = WPR / VW;                  // lanes per token
    constexpr int TPS = 32 / LPT;                  // tokens in flight per iteration (segments)
    constexpr int LPG = GS / EPL;                  // lanes per quantization group
    constexpr uint QMASK = (1u << BITS) - 1u;
    const uint lane = thread_position_in_threadgroup.x;
    const uint y = thread_position_in_grid.y;      // b * HKV + hk
    const uint blk = thread_position_in_grid.z;
    const uint b = y / HKV;
    const uint hk = y % HKV;
    const uint seg = lane / LPT;
    const uint lt = lane % LPT;                    // lane within its token
    const int e0 = (int)lt * EPL;
    const uint gl = (uint)e0 / GS;                 // this lane's quantization group
    const ushort leader = (ushort)(seg * LPT + gl * LPG);
    const bool lead = (lt % LPG) == 0;
    const int n = lens[b];
    const int maxb = table_shape[1];
    const float sc = scale[0];
    float qv[G][EPL];
    float qsum[G];
    float o[G][EPL];
    float m[G];
    float s[G];
    for (int g = 0; g < G; g++) {
        const size_t qb = ((size_t)b * HQ + hk * G + g) * D + e0;
        float t = 0.0f;
        for (int i = 0; i < EPL; i++) {
            qv[g][i] = sc * static_cast<float>(q[qb + i]);
            t += qv[g][i];
            o[g][i] = 0.0f;
        }
        qsum[g] = t;
        m[g] = -FLT_MAX;
        s[g] = 0.0f;
    }
    const int nk = (n > (int)blk) ? (n - (int)blk + NBLK - 1) / NBLK : 0;   // this partition's tokens
    for (int kb = 0; kb < nk; kb += TPS * TILE) {
        float x[EPL];                              // one token's unpacked integers (review: registers)
        float d[G][TILE];
        size_t sh[TILE];
        bool val[TILE];
        // ---- K: whole-word vector loads, unpack once, fold the group's scale / bias
        for (int u = 0; u < TILE; u++) {
            const int k = kb + (int)seg + TPS * u;
            val[u] = k < nk;
            sh[u] = 0;
            uint w[VW];
            for (int c = 0; c < VW; c++) {
                w[c] = 0u;
            }
            float kS = 0.0f;
            float kB = 0.0f;
            if (val[u]) {
                const int j = (int)blk + NBLK * k;
                const int pb = table[(size_t)b * maxb + j / BS];
                sh[u] = (size_t)(pb * BS + (j % BS)) * HKV + hk;
                const size_t wi = sh[u] * WPR + lt * VW;
                if (VW == 4) {
                    const uint4 t4 = *((const device uint4*)(kp + wi));
                    w[0] = t4.x; w[min(1, VW - 1)] = t4.y; w[min(2, VW - 1)] = t4.z; w[min(3, VW - 1)] = t4.w;
                } else if (VW == 2) {
                    const uint2 t2 = *((const device uint2*)(kp + wi));
                    w[0] = t2.x; w[min(1, VW - 1)] = t2.y;
                } else {
                    w[0] = kp[wi];
                }
                if (SHUF == 0 || lead) {
                    kS = static_cast<float>(ks[sh[u] * GPR + gl]);
                    kB = static_cast<float>(kb_[sh[u] * GPR + gl]);
                }
            }
            if (SHUF == 1) {                       // fix D: one load per group, broadcast (SHUF=0: per-lane loads)
                kS = simd_shuffle(kS, leader);
                kB = simd_shuffle(kB, leader);
            }
            for (int c = 0; c < VW; c++) {
                if (BITS == 8) {
                    const uchar4 c4 = as_type<uchar4>(w[c]);
                    x[c * PER + 0] = static_cast<float>(c4.x);
                    x[c * PER + min(1, PER - 1)] = static_cast<float>(c4.y);
                    x[c * PER + min(2, PER - 1)] = static_cast<float>(c4.z);
                    x[c * PER + min(3, PER - 1)] = static_cast<float>(c4.w);
                } else {
                    for (int r = 0; r < PER; r++) {
                        x[c * PER + r] = static_cast<float>((w[c] >> (r * BITS)) & QMASK);
                    }
                }
            }
            for (int g = 0; g < G; g++) {
                float a = 0.0f;
                for (int i = 0; i < EPL; i++) {
                    a = fma(qv[g][i], x[i], a);
                }
                float dl = kS * a + kB * qsum[g];
                for (int off = LPT / 2; off > 0; off /= 2) {         // reduce within the token's LPT lanes
                    dl += simd_shuffle_xor(dl, (ushort)off);
                }
                d[g][u] = val[u] ? dl : -FLT_MAX;
            }
        }
        // ---- softmax update per head (one rescale per tile), then V: unpacked ONCE per token, used by G heads
        float p[G][TILE];
        float pc[G];                               // sum_u p_u * bias_u: added once per element per tile
        for (int g = 0; g < G; g++) {
            float nm = m[g];
            for (int u = 0; u < TILE; u++) {
                nm = max(nm, d[g][u]);
            }
            const float f = exp(m[g] - nm);
            float ps = 0.0f;
            for (int u = 0; u < TILE; u++) {
                p[g][u] = val[u] ? exp(d[g][u] - nm) : 0.0f;
                ps += p[g][u];
            }
            s[g] = s[g] * f + ps;
            for (int i = 0; i < EPL; i++) {
                o[g][i] *= f;
            }
            m[g] = nm;
            pc[g] = 0.0f;
        }
        for (int u = 0; u < TILE; u++) {
            uint w[VW];
            for (int c = 0; c < VW; c++) {
                w[c] = 0u;
            }
            float vS = 0.0f;
            float vB = 0.0f;
            if (val[u]) {
                const size_t wi = sh[u] * WPR + lt * VW;
                if (VW == 4) {
                    const uint4 t4 = *((const device uint4*)(vp + wi));
                    w[0] = t4.x; w[min(1, VW - 1)] = t4.y; w[min(2, VW - 1)] = t4.z; w[min(3, VW - 1)] = t4.w;
                } else if (VW == 2) {
                    const uint2 t2 = *((const device uint2*)(vp + wi));
                    w[0] = t2.x; w[min(1, VW - 1)] = t2.y;
                } else {
                    w[0] = vp[wi];
                }
                if (SHUF == 0 || lead) {
                    vS = static_cast<float>(vs[sh[u] * GPR + gl]);
                    vB = static_cast<float>(vb[sh[u] * GPR + gl]);
                }
            }
            if (SHUF == 1) {
                vS = simd_shuffle(vS, leader);
                vB = simd_shuffle(vB, leader);
            }
            for (int c = 0; c < VW; c++) {
                if (BITS == 8) {
                    const uchar4 c4 = as_type<uchar4>(w[c]);
                    x[c * PER + 0] = static_cast<float>(c4.x);
                    x[c * PER + min(1, PER - 1)] = static_cast<float>(c4.y);
                    x[c * PER + min(2, PER - 1)] = static_cast<float>(c4.z);
                    x[c * PER + min(3, PER - 1)] = static_cast<float>(c4.w);
                } else {
                    for (int r = 0; r < PER; r++) {
                        x[c * PER + r] = static_cast<float>((w[c] >> (r * BITS)) & QMASK);
                    }
                }
            }
            for (int g = 0; g < G; g++) {
                const float a = p[g][u] * vS;
                pc[g] += p[g][u] * vB;
                for (int i = 0; i < EPL; i++) {
                    o[g][i] = fma(a, x[i], o[g][i]);
                }
            }
        }
        for (int g = 0; g < G; g++) {
            for (int i = 0; i < EPL; i++) {
                o[g][i] += pc[g];
            }
        }
    }
    // ---- merge the TPS segments (the same element positions sit LPT lanes apart): log-sum-exp by shuffle_xor
    for (int off = LPT; off < 32; off *= 2) {
        for (int g = 0; g < G; g++) {
            const float om = simd_shuffle_xor(m[g], (ushort)off);
            const float os = simd_shuffle_xor(s[g], (ushort)off);
            const float nm = max(m[g], om);
            const float f1 = exp(m[g] - nm);
            const float f2 = exp(om - nm);
            for (int i = 0; i < EPL; i++) {
                const float oo = simd_shuffle_xor(o[g][i], (ushort)off);
                o[g][i] = o[g][i] * f1 + oo * f2;
            }
            s[g] = s[g] * f1 + os * f2;
            m[g] = nm;
        }
    }
    if (seg == 0) {
        for (int g = 0; g < G; g++) {
            const size_t ob = ((size_t)b * HQ + hk * G + g) * NBLK + blk;
            for (int i = 0; i < EPL; i++) {
                part[ob * D + e0 + i] = o[g][i];
            }
            if (lane == 0) {
                sums[ob] = s[g];
                maxs[ob] = m[g];
            }
        }
    }
"""
_QKERNELS_V2: Dict[str, object] = {}
KERNEL_VERSION = "v2-ABCDE"          # rev 22.12: the engines' quantized paged pass 1


def _qkernels_v2(mx):
    if not _QKERNELS_V2:
        _QKERNELS_V2["p1"] = mx.fast.metal_kernel(
            name="ds_qpaged_decode_p1_v2",
            input_names=["q", "kp", "ks", "kb_", "vp", "vs", "vb", "table", "lens", "scale"],
            output_names=["part", "sums", "maxs"], source=_QPASS1_V2, header=DP._HEADER)
    return _QKERNELS_V2


def _v2_ok(D: int, G: int, bits: int, group: int) -> bool:
    try:
        v2_config(D, G, bits, group)
        return True
    except PagedFail:
        return False


def v2_config(D: int, G: int, bits: int, group: int, vw: Optional[int] = None, tile: Optional[int] = None) -> dict:
    """The v2 lane mapping: VW words per lane (vector loads), the largest of 4 / 2 / 1 with a lane's elements in one
    quantization group, at most 32 lanes per token, and -- a PREFERENCE, not a guarantee -- G x EPL <= 32 per-head
    registers for q and o (G = 8 at 4-bit lands at VW 1 with G x EPL = 64); TILE tokens per segment and iteration (2
    while G x EPL <= 32, else 1). Raises PagedFail on unsupported shapes."""
    if bits not in (4, 8) or D % 32 or D % group:
        raise PagedFail(f"DS_PAGED_FAIL qpaged v2: bits {bits} D {D} group {group}")
    per = 32 // bits
    wpr = D // per
    vw_ = vw
    if vw_ is None:
        vw_ = 4
        while vw_ > 1 and (wpr % vw_ or group % (vw_ * per) or G * vw_ * per > 32) and wpr // (vw_ // 2) <= 32:
            vw_ //= 2
    elif int(vw_) not in (1, 2, 4):                # rev 22.15a: fix A's words per lane as a benchmark override
        raise PagedFail(f"DS_PAGED_FAIL qpaged v2: vw override {vw_}")
    vw = int(vw_)
    epl, lpt = vw * per, wpr // vw
    if wpr % vw or lpt > 32 or 32 % lpt or group % epl:
        raise PagedFail(f"DS_PAGED_FAIL qpaged v2: no lane mapping for D {D} G {G} bits {bits} group {group} vw {vw}")
    if tile is not None and int(tile) not in (1, 2, 4):
        raise PagedFail(f"DS_PAGED_FAIL qpaged v2: tile override {tile}")
    tile = int(tile) if tile is not None else (2 if G * epl <= 32 else 1)
    return dict(VW=vw, EPL=epl, LPT=lpt, TPS=32 // lpt, LPG=group // epl, TILE=tile, PER=per, WPR=wpr)


def qpaged_attention_metal_v2(mx, queries, kq, vq, table, lens, scale: float, block_size: int, nblk: int, bits: int,
                              group: int, shuffle_scales: bool = True):
    """Pass 1 v2 (fixes A-E) + ds_paged's pass 2. queries (B, Hq, 1, D) -> (B, Hq, 1, D) in queries.dtype.
    shuffle_scales: fix D's one load per group + simd_shuffle broadcast (True, the engines') or per-lane loads of the
    same address (False; timed next to it in qkernel -- the Metal review doubts D's benefit)."""
    B, Hq, Lq, D = queries.shape
    Hkv = kq[0].shape[1]
    if Lq != 1 or Hq % Hkv:
        raise PagedFail(f"DS_PAGED_FAIL qpaged v2 shapes q {queries.shape} kv heads {Hkv}")
    G = Hq // Hkv
    c = v2_config(D, G, bits, group)
    q = mx.contiguous(queries.reshape(B, Hq, D))
    sc = mx.array([scale], mx.float32)
    part, sums, maxs = _qkernels_v2(mx)["p1"](
        inputs=[q, kq[0], kq[1], kq[2], vq[0], vq[1], vq[2], table, lens, sc],
        template=[("T", queries.dtype), ("ST", kq[1].dtype), ("D", int(D)), ("HQ", int(Hq)), ("HKV", int(Hkv)),
                  ("G", int(G)), ("BS", int(block_size)), ("NBLK", int(nblk)), ("BITS", int(bits)), ("GS", int(group)),
                  ("VW", int(c["VW"])), ("TILE", int(c["TILE"])), ("SHUF", int(shuffle_scales))],
        grid=(32, B * Hkv, int(nblk)), threadgroup=(32, 1, 1),
        output_shapes=[(B, Hq, int(nblk), D), (B, Hq, int(nblk)), (B, Hq, int(nblk))],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return DP._kernels(mx)["p2"](inputs=[part, sums, maxs],
                                 template=[("T", queries.dtype), ("D", int(D)), ("NBLK", int(nblk))],
                                 grid=(32, B * Hq, 1), threadgroup=(32, 1, 1), output_shapes=[(B, Hq, 1, D)],
                                 output_dtypes=[queries.dtype])[0]


# ============================================================================================ rev 22.15a: kernel v3
# v2 (above, kept byte-for-byte as the shipped baseline) with every fix behind a template switch, so each can be
# gated (the 32-ulp cases + a bit-equality check where the arithmetic is unchanged) and timed on its own
# (kernel_v2_dd/REPORT.md sec. 7; vector_question/ANSWER.md):
#   SHUF  1: fix D's scale / bias broadcast by simd_shuffle (v2); 0: every lane loads them (same address; bit-equal)
#   UNP   unpack: 0 v2's (8-bit as_type<uchar4>, 4-bit shift + mask); 1 vector form (uint4 shifts / float4 convert,
#         dot on the K side: another summation order, ULP-gated); 2 extract_bits (bit-equal); 3 MASK IN PLACE: the
#         field is converted UNSHIFTED (one AND, no extract), the power of two folds into the query weights (K:
#         qs = q x 2^-(BITS r)) and into the V accumulators (o' = o x 2^(BITS r), unscaled at the end): exact power-of-
#         two scaling, bit-equal barring under/overflow; 4 (8-bit) direct uchar4 loads from device memory
#   MRG2  1: no in-kernel segment merge; each of the TPS segments writes its own partial and pass 2 (ds_paged's
#         log-sum-exp combine) merges NBLK x TPS partials (REPORT change 2; another summation order, ULP-gated)
#   VLD   1: whole-word vector loads (v2, fix D's loads); 0: scalar word loads (attribution only)
#   FOLD  1: fix C's scale / bias fold (v2); 0: per-element dequant before the dot (attribution only, ULP-gated)
#   GSUB  0: one SIMD group serves the G query heads of a KV head (fix B, v2); 1: one SIMD group per query head
#   (VW / TILE / NBLK are launch parameters: fix A's words per lane, fix E's tile, REPORT change 2's partitions)
_QPASS1_V3 = r"""
    constexpr int PER = 32 / BITS;
    constexpr int WPR = D / PER;
    constexpr int GPR = D / GS;
    constexpr int EPL = VW * PER;
    constexpr int LPT = WPR / VW;
    constexpr int TPS = 32 / LPT;
    constexpr int LPG = GS / EPL;
    constexpr uint QMASK = (1u << BITS) - 1u;
    constexpr int GL = (GSUB == 1) ? 1 : G;
    const uint lane = thread_position_in_threadgroup.x;
    const uint y = thread_position_in_grid.y;
    const uint blk = thread_position_in_grid.z;
    const uint b = (GSUB == 1) ? y / HQ : y / HKV;
    const uint hk = (GSUB == 1) ? (y % HQ) / G : y % HKV;
    const uint hq0 = (GSUB == 1) ? (y % HQ) : hk * G;
    const uint seg = lane / LPT;
    const uint lt = lane % LPT;
    const int e0 = (int)lt * EPL;
    const uint gl = (uint)e0 / GS;
    const ushort leader = (ushort)(seg * LPT + gl * LPG);
    const bool lead = (lt % LPG) == 0;
    const int n = lens[b];
    const int maxb = table_shape[1];
    const float sc = scale[0];
    float qv[GL][EPL];
    float qs[GL][EPL];                             // UNP 3: q x 2^-(BITS r) (exact); else unused
    float qsum[GL];
    float o[GL][EPL];
    float m[GL];
    float s[GL];
    for (int g = 0; g < GL; g++) {
        const size_t qb = ((size_t)b * HQ + hq0 + g) * D + e0;
        float t = 0.0f;
        for (int i = 0; i < EPL; i++) {
            qv[g][i] = sc * static_cast<float>(q[qb + i]);
            qs[g][i] = (UNP == 3) ? ldexp(qv[g][i], -(BITS * (i % PER))) : 0.0f;   // dead unless UNP 3
            t += qv[g][i];
            o[g][i] = 0.0f;
        }
        qsum[g] = t;
        m[g] = -FLT_MAX;
        s[g] = 0.0f;
    }
    const int nk = (n > (int)blk) ? (n - (int)blk + NBLK - 1) / NBLK : 0;
    for (int kb = 0; kb < nk; kb += TPS * TILE) {
        float x[EPL];
        float d[GL][TILE];
        size_t sh[TILE];
        bool val[TILE];
        for (int u = 0; u < TILE; u++) {
            const int k = kb + (int)seg + TPS * u;
            val[u] = k < nk;
            sh[u] = 0;
            uint w[VW];
            for (int c = 0; c < VW; c++) {
                w[c] = 0u;
            }
            float kS = 0.0f;
            float kB = 0.0f;
            if (val[u]) {
                const int j = (int)blk + NBLK * k;
                const int pb = table[(size_t)b * maxb + j / BS];
                sh[u] = (size_t)(pb * BS + (j % BS)) * HKV + hk;
                const size_t wi = sh[u] * WPR + lt * VW;
                if (BITS == 8 && UNP == 4) {
                    for (int c = 0; c < VW; c++) {
                        const uchar4 c4 = ((const device uchar4*)(kp + wi))[c];
                        x[c * PER + 0] = static_cast<float>(c4.x);
                        x[c * PER + min(1, PER - 1)] = static_cast<float>(c4.y);
                        x[c * PER + min(2, PER - 1)] = static_cast<float>(c4.z);
                        x[c * PER + min(3, PER - 1)] = static_cast<float>(c4.w);
                    }
                } else if (VLD == 1 && VW == 4) {
                    const uint4 t4 = *((const device uint4*)(kp + wi));
                    w[0] = t4.x; w[min(1, VW - 1)] = t4.y; w[min(2, VW - 1)] = t4.z; w[min(3, VW - 1)] = t4.w;
                } else if (VLD == 1 && VW == 2) {
                    const uint2 t2 = *((const device uint2*)(kp + wi));
                    w[0] = t2.x; w[min(1, VW - 1)] = t2.y;
                } else {
                    for (int c = 0; c < VW; c++) {
                        w[c] = kp[wi + c];
                    }
                }
                if (SHUF == 0 || lead) {
                    kS = static_cast<float>(ks[sh[u] * GPR + gl]);
                    kB = static_cast<float>(kb_[sh[u] * GPR + gl]);
                }
            } else if (BITS == 8 && UNP == 4) {
                for (int i = 0; i < EPL; i++) {
                    x[i] = 0.0f;
                }
            }
            if (SHUF == 1) {
                kS = simd_shuffle(kS, leader);
                kB = simd_shuffle(kB, leader);
            }
            if (!(BITS == 8 && UNP == 4)) {
                for (int c = 0; c < VW; c++) {
                    if (UNP == 3) {
                        for (int r = 0; r < PER; r++) {
                            x[c * PER + r] = static_cast<float>(w[c] & (QMASK << (r * BITS)));
                        }
                    } else if (UNP == 2) {
                        for (int r = 0; r < PER; r++) {
                            x[c * PER + r] = static_cast<float>(extract_bits(w[c], (uint)(r * BITS), (uint)BITS));
                        }
                    } else if (UNP == 1 && BITS == 4) {
                        const uint4 ww = uint4(w[c]);
                        const float4 lo = float4((ww >> uint4(0, 4, 8, 12)) & uint4(QMASK));
                        const float4 hi = float4((ww >> uint4(16, 20, 24, 28)) & uint4(QMASK));
                        x[c * PER + 0] = lo.x; x[c * PER + min(1, PER - 1)] = lo.y;
                        x[c * PER + min(2, PER - 1)] = lo.z; x[c * PER + min(3, PER - 1)] = lo.w;
                        x[c * PER + min(4, PER - 1)] = hi.x; x[c * PER + min(5, PER - 1)] = hi.y;
                        x[c * PER + min(6, PER - 1)] = hi.z; x[c * PER + min(7, PER - 1)] = hi.w;
                    } else if (BITS == 8) {
                        const uchar4 c4 = as_type<uchar4>(w[c]);
                        if (UNP == 1) {
                            const float4 f4 = float4(c4);
                            x[c * PER + 0] = f4.x; x[c * PER + min(1, PER - 1)] = f4.y;
                            x[c * PER + min(2, PER - 1)] = f4.z; x[c * PER + min(3, PER - 1)] = f4.w;
                        } else {
                            x[c * PER + 0] = static_cast<float>(c4.x);
                            x[c * PER + min(1, PER - 1)] = static_cast<float>(c4.y);
                            x[c * PER + min(2, PER - 1)] = static_cast<float>(c4.z);
                            x[c * PER + min(3, PER - 1)] = static_cast<float>(c4.w);
                        }
                    } else {
                        for (int r = 0; r < PER; r++) {
                            x[c * PER + r] = static_cast<float>((w[c] >> (r * BITS)) & QMASK);
                        }
                    }
                }
            }
            for (int g = 0; g < GL; g++) {
                float a = 0.0f;
                if (FOLD == 0) {
                    for (int i = 0; i < EPL; i++) {
                        a = fma(qv[g][i], kS * x[i] + kB, a);
                    }
                } else if (UNP == 1 && EPL % 4 == 0) {
                    for (int i = 0; i < EPL; i += 4) {
                        a += dot(float4(qv[g][i], qv[g][i + 1], qv[g][i + 2], qv[g][i + 3]),
                                 float4(x[i], x[i + 1], x[i + 2], x[i + 3]));
                    }
                } else {
                    for (int i = 0; i < EPL; i++) {
                        a = fma((UNP == 3) ? qs[g][i] : qv[g][i], x[i], a);
                    }
                }
                float dl = (FOLD == 0) ? a : kS * a + kB * qsum[g];
                for (int off = LPT / 2; off > 0; off /= 2) {
                    dl += simd_shuffle_xor(dl, (ushort)off);
                }
                d[g][u] = val[u] ? dl : -FLT_MAX;
            }
        }
        float p[GL][TILE];
        float pc[GL];
        for (int g = 0; g < GL; g++) {
            float nm = m[g];
            for (int u = 0; u < TILE; u++) {
                nm = max(nm, d[g][u]);
            }
            const float f = exp(m[g] - nm);
            float ps = 0.0f;
            for (int u = 0; u < TILE; u++) {
                p[g][u] = val[u] ? exp(d[g][u] - nm) : 0.0f;
                ps += p[g][u];
            }
            s[g] = s[g] * f + ps;
            for (int i = 0; i < EPL; i++) {
                o[g][i] *= f;
            }
            m[g] = nm;
            pc[g] = 0.0f;
        }
        for (int u = 0; u < TILE; u++) {
            uint w[VW];
            for (int c = 0; c < VW; c++) {
                w[c] = 0u;
            }
            float vS = 0.0f;
            float vB = 0.0f;
            if (val[u]) {
                const size_t wi = sh[u] * WPR + lt * VW;
                if (BITS == 8 && UNP == 4) {
                    for (int c = 0; c < VW; c++) {
                        const uchar4 c4 = ((const device uchar4*)(vp + wi))[c];
                        x[c * PER + 0] = static_cast<float>(c4.x);
                        x[c * PER + min(1, PER - 1)] = static_cast<float>(c4.y);
                        x[c * PER + min(2, PER - 1)] = static_cast<float>(c4.z);
                        x[c * PER + min(3, PER - 1)] = static_cast<float>(c4.w);
                    }
                } else if (VLD == 1 && VW == 4) {
                    const uint4 t4 = *((const device uint4*)(vp + wi));
                    w[0] = t4.x; w[min(1, VW - 1)] = t4.y; w[min(2, VW - 1)] = t4.z; w[min(3, VW - 1)] = t4.w;
                } else if (VLD == 1 && VW == 2) {
                    const uint2 t2 = *((const device uint2*)(vp + wi));
                    w[0] = t2.x; w[min(1, VW - 1)] = t2.y;
                } else {
                    for (int c = 0; c < VW; c++) {
                        w[c] = vp[wi + c];
                    }
                }
                if (SHUF == 0 || lead) {
                    vS = static_cast<float>(vs[sh[u] * GPR + gl]);
                    vB = static_cast<float>(vb[sh[u] * GPR + gl]);
                }
            } else if (BITS == 8 && UNP == 4) {
                for (int i = 0; i < EPL; i++) {
                    x[i] = 0.0f;
                }
            }
            if (SHUF == 1) {
                vS = simd_shuffle(vS, leader);
                vB = simd_shuffle(vB, leader);
            }
            if (!(BITS == 8 && UNP == 4)) {
                for (int c = 0; c < VW; c++) {
                    if (UNP == 3) {
                        for (int r = 0; r < PER; r++) {
                            x[c * PER + r] = static_cast<float>(w[c] & (QMASK << (r * BITS)));
                        }
                    } else if (UNP == 2) {
                        for (int r = 0; r < PER; r++) {
                            x[c * PER + r] = static_cast<float>(extract_bits(w[c], (uint)(r * BITS), (uint)BITS));
                        }
                    } else if (UNP == 1 && BITS == 4) {
                        const uint4 ww = uint4(w[c]);
                        const float4 lo = float4((ww >> uint4(0, 4, 8, 12)) & uint4(QMASK));
                        const float4 hi = float4((ww >> uint4(16, 20, 24, 28)) & uint4(QMASK));
                        x[c * PER + 0] = lo.x; x[c * PER + min(1, PER - 1)] = lo.y;
                        x[c * PER + min(2, PER - 1)] = lo.z; x[c * PER + min(3, PER - 1)] = lo.w;
                        x[c * PER + min(4, PER - 1)] = hi.x; x[c * PER + min(5, PER - 1)] = hi.y;
                        x[c * PER + min(6, PER - 1)] = hi.z; x[c * PER + min(7, PER - 1)] = hi.w;
                    } else if (BITS == 8) {
                        const uchar4 c4 = as_type<uchar4>(w[c]);
                        x[c * PER + 0] = static_cast<float>(c4.x);
                        x[c * PER + min(1, PER - 1)] = static_cast<float>(c4.y);
                        x[c * PER + min(2, PER - 1)] = static_cast<float>(c4.z);
                        x[c * PER + min(3, PER - 1)] = static_cast<float>(c4.w);
                    } else {
                        for (int r = 0; r < PER; r++) {
                            x[c * PER + r] = static_cast<float>((w[c] >> (r * BITS)) & QMASK);
                        }
                    }
                }
            }
            for (int g = 0; g < GL; g++) {
                if (FOLD == 0) {
                    for (int i = 0; i < EPL; i++) {
                        o[g][i] = fma(p[g][u], vS * x[i] + vB, o[g][i]);
                    }
                } else {
                    const float a = p[g][u] * vS;
                    pc[g] += p[g][u] * vB;
                    for (int i = 0; i < EPL; i++) {
                        o[g][i] = fma(a, x[i], o[g][i]);
                    }
                }
            }
        }
        if (FOLD == 1) {
            for (int g = 0; g < GL; g++) {
                for (int i = 0; i < EPL; i++) {        // UNP 3: the accumulator of element i carries 2^(BITS r)
                    o[g][i] += (UNP == 3) ? ldexp(pc[g], BITS * (i % PER)) : pc[g];
                }
            }
        }
    }
    if (UNP == 3) {                                    // back to the unscaled accumulator (exact)
        for (int g = 0; g < GL; g++) {
            for (int i = 0; i < EPL; i++) {
                o[g][i] = ldexp(o[g][i], -(BITS * (i % PER)));
            }
        }
    }
    if (MRG2 == 0) {
        for (int off = LPT; off < 32; off *= 2) {
            for (int g = 0; g < GL; g++) {
                const float om = simd_shuffle_xor(m[g], (ushort)off);
                const float os = simd_shuffle_xor(s[g], (ushort)off);
                const float nm = max(m[g], om);
                const float f1 = exp(m[g] - nm);
                const float f2 = exp(om - nm);
                for (int i = 0; i < EPL; i++) {
                    const float oo = simd_shuffle_xor(o[g][i], (ushort)off);
                    o[g][i] = o[g][i] * f1 + oo * f2;
                }
                s[g] = s[g] * f1 + os * f2;
                m[g] = nm;
            }
        }
        if (seg == 0) {
            for (int g = 0; g < GL; g++) {
                const size_t ob = ((size_t)b * HQ + hq0 + g) * NBLK + blk;
                for (int i = 0; i < EPL; i++) {
                    part[ob * D + e0 + i] = o[g][i];
                }
                if (lane == 0) {
                    sums[ob] = s[g];
                    maxs[ob] = m[g];
                }
            }
        }
    } else {                                           // every segment writes its own partial: pass 2 merges them
        for (int g = 0; g < GL; g++) {
            const size_t ob = (((size_t)b * HQ + hq0 + g) * NBLK + blk) * TPS + seg;
            for (int i = 0; i < EPL; i++) {
                part[ob * D + e0 + i] = o[g][i];
            }
            if (lt == 0) {
                sums[ob] = s[g];
                maxs[ob] = m[g];
            }
        }
    }
"""
_QKERNELS_V3: Dict[str, object] = {}
V3_DEFAULT = dict(SHUF=1, UNP=0, MRG2=0, VLD=1, FOLD=1, GSUB=0)     # = v2's arithmetic and lane mapping
V3_BIT_EQUAL = {"SHUF": (0, 1), "UNP": (0, 2, 3, 4)}                # switches whose values must give v2's exact bits


def _qkernels_v3(mx):
    if not _QKERNELS_V3:
        _QKERNELS_V3["p1"] = mx.fast.metal_kernel(
            name="ds_qpaged_decode_p1_v3",
            input_names=["q", "kp", "ks", "kb_", "vp", "vs", "vb", "table", "lens", "scale"],
            output_names=["part", "sums", "maxs"], source=_QPASS1_V3, header=DP._HEADER)
    return _QKERNELS_V3


def v3_switches(**kw) -> dict:
    """The v3 template switches (defaults = v2), validated: unknown names / values raise."""
    sw = dict(V3_DEFAULT)
    for k_, v_ in kw.items():
        if k_ not in V3_DEFAULT:
            raise PagedFail(f"DS_PAGED_FAIL qpaged v3: unknown switch {k_!r}")
        sw[k_] = int(v_)
    ok = dict(SHUF=(0, 1), UNP=(0, 1, 2, 3, 4), MRG2=(0, 1), VLD=(0, 1), FOLD=(0, 1), GSUB=(0, 1))
    bad = {k_: v_ for k_, v_ in sw.items() if v_ not in ok[k_]}
    if bad:
        raise PagedFail(f"DS_PAGED_FAIL qpaged v3: switch values {bad}")
    if sw["UNP"] == 3 and sw["FOLD"] == 0:
        raise PagedFail("DS_PAGED_FAIL qpaged v3: UNP 3 (mask in place) needs the fold (FOLD 1)")
    return sw


def qpaged_attention_metal_v3(mx, queries, kq, vq, table, lens, scale: float, block_size: int, nblk: int, bits: int,
                              group: int, vw: Optional[int] = None, tile: Optional[int] = None, p1_only: bool = False,
                              **switches):
    """Pass 1 v3 (v2 + the switches above; vw / tile override v2_config's choice) + ds_paged's pass 2 over NBLK
    (MRG2 1: NBLK x TPS) partials. queries (B, Hq, 1, D) -> (B, Hq, 1, D) in queries.dtype. p1_only: pass 1's outputs
    (timing the launch split)."""
    B, Hq, Lq, D = queries.shape
    Hkv = kq[0].shape[1]
    if Lq != 1 or Hq % Hkv:
        raise PagedFail(f"DS_PAGED_FAIL qpaged v3 shapes q {queries.shape} kv heads {Hkv}")
    G = Hq // Hkv
    sw = v3_switches(**switches)
    if sw["UNP"] == 4 and bits != 8:
        raise PagedFail("DS_PAGED_FAIL qpaged v3: UNP 4 (direct uchar4 loads) is 8-bit only")
    c = v2_config(D, G, bits, group, vw=vw, tile=tile)      # GSUB too: v2's lane mapping (review MINOR 2)
    q = mx.contiguous(queries.reshape(B, Hq, D))
    sc = _scale_array(mx, scale)
    npart = int(nblk) * (c["TPS"] if sw["MRG2"] else 1)
    rows = B * (Hq if sw["GSUB"] else Hkv)
    part, sums, maxs = _qkernels_v3(mx)["p1"](
        inputs=[q, kq[0], kq[1], kq[2], vq[0], vq[1], vq[2], table, lens, sc],
        template=[("T", queries.dtype), ("ST", kq[1].dtype), ("D", int(D)), ("HQ", int(Hq)), ("HKV", int(Hkv)),
                  ("G", int(G)), ("BS", int(block_size)), ("NBLK", int(nblk)), ("BITS", int(bits)), ("GS", int(group)),
                  ("VW", int(c["VW"])), ("TILE", int(c["TILE"]))] + [(k_, int(v_)) for k_, v_ in sw.items()],
        grid=(32, rows, int(nblk)), threadgroup=(32, 1, 1),
        output_shapes=[(B, Hq, npart, D), (B, Hq, npart), (B, Hq, npart)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    if p1_only:
        return part, sums, maxs
    return DP._kernels(mx)["p2"](inputs=[part, sums, maxs],
                                 template=[("T", queries.dtype), ("D", int(D)), ("NBLK", npart)],
                                 grid=(32, B * Hq, 1), threadgroup=(32, 1, 1), output_shapes=[(B, Hq, 1, D)],
                                 output_dtypes=[queries.dtype])[0]


_SCALES: Dict[tuple, object] = {}


def _scale_array(mx, scale: float):
    """The (1,) float32 softmax scale, built once per value (v2 built a new array per call and layer)."""
    k_ = (float(scale),)
    if k_ not in _SCALES:
        _SCALES[k_] = mx.array([float(scale)], mx.float32)
    return _SCALES[k_]


# ---- the shipped selection (rev 22.15a): qkernel's gate + interleaved benchmark pick, per bit width, the fastest
# variant among those that passed every case; the engines load it from qkernel.json (load_selection) and stamp it.
KERNEL_V3_8 = "v3a"                  # the 8-bit stamp prefix of 22.15a's selection
KERNEL_V3_4 = "v3a4"                 # the 4-bit path under 22.15a's selection WITHOUT a recorded 4-bit standing
KERNEL_V3B = "v3b"                   # rev 22.15b: the 4-bit selection WITH its recorded standing (q4_standing_ok)
SELECTED: Dict[int, dict] = {}


def nblk_for(sel: dict, maxlen: int) -> int:
    """The selection's partition count for a batch whose longest row holds `maxlen` tokens: the first bucket of
    sel["nblk_policy"] ([[upper_len, nblk], ...] ascending; the last bucket's upper is None = any length)."""
    for up, nb in sel["nblk_policy"]:
        if up is None or int(maxlen) <= int(up):
            return int(nb)
    raise PagedFail(f"DS_PAGED_FAIL qpaged v3: no partition bucket for length {maxlen}")


def q4_standing_ok(sel: dict) -> bool:
    """rev 22.15b: the 4-bit selection's standing is RECORDED at EVERY benchmark shape: vs bf16 paged, vs MLX
    contiguous q4 and vs the 8-bit pick (any values: a 4-bit pick that is not faster still ships, loudly --
    DS_Q4_NOT_FASTER)."""
    st = (sel or {}).get("standing") or {}
    rows = st.get("rows") or {}
    want = set(st.get("shapes") or [])
    return bool(rows) and bool(want) and set(rows) == want \
        and all("vs_bf16_paged" in r_ and "vs_mlx_contig_quant" in r_ for r_ in rows.values()) \
        and bool(st.get("vs_8bit_pick")) and set(st["vs_8bit_pick"]) == want


def stamp_of(bits: int, sel: dict) -> str:
    pre = KERNEL_V3_8 if int(bits) == 8 else (KERNEL_V3B if q4_standing_ok(sel) else KERNEL_V3_4)
    sw = v3_switches(**sel["switches"])
    nb = "-".join(f"{'inf' if up is None else up}:{nb_}" for up, nb_ in sel["nblk_policy"])
    return (f"{pre}-s{sw['SHUF']}u{sw['UNP']}m{sw['MRG2']}v{sw['VLD']}f{sw['FOLD']}g{sw['GSUB']}"
            f"-vw{sel.get('vw') or 'auto'}t{sel.get('tile') or 'auto'}-n{nb}")


def load_selection(ds_out: str) -> Dict[int, dict]:
    """Load qkernel.json's per-bit-width selection into SELECTED (only from a CURRENT, passed gate: gate_why == '');
    an absent / stale gate leaves SELECTED empty (the engines then run v2, stamped KERNEL_VERSION)."""
    import json
    SELECTED.clear()
    if gate_why(ds_out):
        return SELECTED
    d = json.load(open(os.path.join(ds_out, "qkernel.json")))
    import ds_qbench as QB
    if d.get("qbench_code") != QB.code_sha():          # a selection made by other gate / benchmark code is stale
        return SELECTED
    for k_, sel in (d.get("selected") or {}).items():
        if sel and sel.get("gated"):
            v3_switches(**sel["switches"])
            if sel.get("stamp") and stamp_of(int(k_), sel) != sel["stamp"]:   # 22.15b: no stamp drift
                continue
            SELECTED[int(k_)] = dict(sel)
    return SELECTED


def selection_stale_why(ds_out: str) -> str:
    """rev 22.15b: '' if OUT/qkernel.json is a current, passed run of THIS gate / benchmark code (the queue keeps its
    qkernel_v3 / qbench2 / qprofile markers); else why not (the queue moves them aside and re-runs)."""
    import json
    why = gate_why(ds_out)
    if why:
        return why
    import ds_qbench as QB
    d = json.load(open(os.path.join(ds_out, "qkernel.json")))
    if d.get("qbench_code") != QB.code_sha():
        return "qkernel.json was written by other ds_qbench code"
    return ""


def kernel_version(scheme: str) -> str:
    """The quantized pass 1 the engines run for `scheme`: the loaded selection's stamp, else v2's KERNEL_VERSION."""
    import ds_kv8 as K
    bits = int((K.KV_SCHEMES.get(scheme) or {}).get("bits") or 0)
    sel = SELECTED.get(bits)
    return stamp_of(bits, sel) if sel else KERNEL_VERSION


def qpaged_attention_selected(mx, queries, kq, vq, table, lens, scale: float, block_size: int, nblk: int, bits: int,
                              group: int, maxlen: int):
    """The engines' call: the selection for `bits` if loaded (its switches / vw / tile, nblk by length), else v2."""
    sel = SELECTED.get(int(bits))
    if not sel:
        return qpaged_attention_metal_v2(mx, queries, kq, vq, table, lens, scale, block_size, nblk, bits, group)
    return qpaged_attention_metal_v3(mx, queries, kq, vq, table, lens, scale, block_size, nblk_for(sel, maxlen), bits,
                                     group, vw=sel.get("vw"), tile=sel.get("tile"), **sel["switches"])


def gather_index(mx, row_slots):
    """F's per-step index / key mask (left-padded), built once per batch layout (review NIT 10: not timed)."""
    B = len(row_slots)
    L = max(len(r) for r in row_slots)
    idx = np.zeros((B, L), np.int32)
    keep = np.zeros((B, 1, 1, L), bool)
    for r, sl in enumerate(row_slots):
        idx[r, L - len(sl):] = sl
        idx[r, :L - len(sl)] = sl[0]
        keep[r, 0, 0, L - len(sl):] = True
    return mx.array(idx), mx.array(keep)


def qpaged_gather_mlx(mx, queries, kq, vq, row_slots, scale: float, bits: int, group: int, prebuilt=None):
    """Fix F -- a COMPARISON BENCHMARK only, never an engine path: per step, gather every row's paged blocks into a
    padded contiguous quantized batch and run MLX's own quantized SDPA (mlx_vlm's function, on a COPY of the
    queries: it scales its argument in place) with a key mask. (B, Hq, 1, D)."""
    from mlx_vlm.models.base import quantized_scaled_dot_product_attention as QSDPA
    ia, keep = prebuilt if prebuilt is not None else gather_index(mx, row_slots)
    kk = tuple(x[ia].transpose(0, 2, 1, 3) for x in kq)
    vv = tuple(x[ia].transpose(0, 2, 1, 3) for x in vq)
    return QSDPA(mx.array(queries), kk, vv, scale=scale, mask=keep, group_size=group, bits=bits)


def _shuffle_xor_sum(vals: np.ndarray, width: int) -> np.ndarray:
    """simd_shuffle_xor butterfly sum within aligned groups of `width` lanes (float32, the kernel's order)."""
    v = vals.astype(np.float32).copy()
    off = width // 2
    lanes = np.arange(v.shape[0])
    while off > 0:
        v = (v + v[lanes ^ off]).astype(np.float32)
        off //= 2
    return v


def emulate_qkernel_v2_np(q, kq, vq, table, lens, scale, block_size, nblk, bits, group, merge2: bool = False,
                          mask_in_place: bool = False):
    """numpy transcription of _QPASS1_V2's ALGORITHM lane by lane (whole-word ownership, G heads per SIMD group, the
    scale / bias fold, segments x tiles, the butterfly reductions, the segment merge, float32). Not bit-faithful
    (review MINOR 4): the kernel's fma / possible fast-math contraction round once where numpy rounds twice; it is
    checked against the references within the gate's tolerance, the Metal kernel by the GPU gate. + ds_paged's pass 2.
    rev 22.15a: merge2 = v3's MRG2 1 (no segment merge; pass 2 over nblk x TPS partials); mask_in_place = v3's UNP 3
    (the unshifted field, q x 2^-(BITS r) on K, accumulators x 2^(BITS r) on V, unscaled at the end).
    -> (B, Hq, D) float32."""
    kp, ks, kbias = (np.asarray(x) for x in kq)
    vp, vs, vbias = (np.asarray(x) for x in vq)
    q = np.asarray(q, np.float32)
    B, Hq, D = q.shape
    Hkv = kp.shape[1]
    G = Hq // Hkv
    c = v2_config(D, G, bits, group)
    VW, EPL, LPT, TPS, TILE, PER, WPR = c["VW"], c["EPL"], c["LPT"], c["TPS"], c["TILE"], c["PER"], c["WPR"]
    GPR = D // group
    mask = np.uint32((1 << bits) - 1)
    f32 = np.float32
    FMIN = f32(-np.finfo(np.float32).max)
    lanes = np.arange(32)
    seg, lt = lanes // LPT, lanes % LPT
    e0 = lt * EPL
    gl = e0 // group
    elem = e0[:, None] + np.arange(EPL)[None, :]                          # (32, EPL) element of each lane slot
    p2 = (np.float32(2.0) ** (bits * (np.arange(EPL) % PER))).astype(np.float32)   # UNP 3's per-slot power of two

    def unpack(pk, sh):                                                   # (32, EPL) raw integers per lane
        out = np.zeros((32, EPL), np.float32)
        for ln in range(32):
            if sh[ln] < 0:
                continue
            ws = pk[sh[ln] // Hkv, sh[ln] % Hkv][lt[ln] * VW:(lt[ln] + 1) * VW].astype(np.uint32)
            for cc in range(VW):
                for r in range(PER):
                    if mask_in_place:
                        out[ln, cc * PER + r] = f32(ws[cc] & (mask << np.uint32(r * bits)))
                    else:
                        out[ln, cc * PER + r] = f32((ws[cc] >> np.uint32(r * bits)) & mask)
        return out

    npart = nblk * (TPS if merge2 else 1)
    part = np.zeros((B, Hq, npart, D), np.float32)
    sums = np.zeros((B, Hq, npart), np.float32)
    maxs = np.full((B, Hq, npart), FMIN, np.float32)
    for b in range(B):
        n = int(lens[b])
        for hk in range(Hkv):
            qv = np.zeros((G, 32, EPL), np.float32)
            for g in range(G):
                qv[g] = (f32(scale) * q[b, hk * G + g][elem]).astype(np.float32)
            qk_ = (qv / p2[None, None, :]).astype(np.float32) if mask_in_place else qv
            qsum = np.zeros((G, 32), np.float32)
            for g in range(G):
                acc = np.zeros(32, np.float32)
                for i in range(EPL):
                    acc = (acc + qv[g][:, i]).astype(np.float32)
                qsum[g] = acc
            for blk in range(nblk):
                nk = (n - blk + nblk - 1) // nblk if n > blk else 0
                m = np.full((G, 32), FMIN, np.float32)
                s = np.zeros((G, 32), np.float32)
                o = np.zeros((G, 32, EPL), np.float32)
                for kb in range(0, nk, TPS * TILE):
                    d, val, shs = np.zeros((G, TILE, 32), np.float32), [], []
                    for u in range(TILE):
                        k = kb + seg + TPS * u                            # (32,)
                        v_ = k < nk
                        j = blk + nblk * k
                        sh = np.full(32, -1, np.int64)
                        for ln in range(32):
                            if v_[ln]:
                                pb = int(table[b, j[ln] // block_size])
                                sh[ln] = (pb * block_size + j[ln] % block_size) * Hkv + hk
                        x = unpack(kp, sh)
                        kS = np.array([f32(ks[sh[lead_] // Hkv, hk, gl[ln]]) if v_[ln] else f32(0)
                                       for ln, lead_ in zip(range(32), seg * LPT + gl * c["LPG"])], np.float32)
                        kB = np.array([f32(kbias[sh[lead_] // Hkv, hk, gl[ln]]) if v_[ln] else f32(0)
                                       for ln, lead_ in zip(range(32), seg * LPT + gl * c["LPG"])], np.float32)
                        for g in range(G):
                            a = np.zeros(32, np.float32)
                            for i in range(EPL):
                                a = (qk_[g][:, i] * x[:, i] + a).astype(np.float32)
                            dl = (kS * a + kB * qsum[g]).astype(np.float32)
                            dl = _shuffle_xor_sum(dl.reshape(-1), LPT)
                            d[g, u] = np.where(v_, dl, FMIN)
                        val.append(v_)
                        shs.append(sh)
                    XV, VS, VB = [], [], []
                    for u in range(TILE):
                        sh, v_ = shs[u], val[u]
                        XV.append(unpack(vp, sh))
                        VS.append(np.array([f32(vs[sh[ld] // Hkv, hk, gl[ln]]) if v_[ln] else f32(0)
                                            for ln, ld in zip(range(32), seg * LPT + gl * c["LPG"])], np.float32))
                        VB.append(np.array([f32(vbias[sh[ld] // Hkv, hk, gl[ln]]) if v_[ln] else f32(0)
                                            for ln, ld in zip(range(32), seg * LPT + gl * c["LPG"])], np.float32))
                    for g in range(G):
                        nm = m[g].copy()
                        for u in range(TILE):
                            nm = np.maximum(nm, d[g, u])
                        f = np.exp((m[g] - nm).astype(np.float32)).astype(np.float32)
                        p = [np.where(val[u], np.exp((d[g, u] - nm).astype(np.float32)), f32(0)).astype(np.float32)
                             for u in range(TILE)]
                        ps = np.zeros(32, np.float32)
                        for u in range(TILE):
                            ps = (ps + p[u]).astype(np.float32)
                        s[g] = (s[g] * f + ps).astype(np.float32)
                        o[g] = (o[g] * f[:, None]).astype(np.float32)
                        pc = np.zeros(32, np.float32)               # the kernel: sum_u p_u * bias_u, added once
                        for u in range(TILE):
                            a = (p[u] * VS[u]).astype(np.float32)
                            pc = (pc + p[u] * VB[u]).astype(np.float32)
                            o[g] = (a[:, None] * XV[u] + o[g]).astype(np.float32)
                        o[g] = (o[g] + (pc[:, None] * p2[None, :] if mask_in_place else pc[:, None])).astype(np.float32)
                        m[g] = nm
                if mask_in_place:
                    o = (o / p2[None, None, :]).astype(np.float32)
                if merge2:
                    for g in range(G):
                        hq = hk * G + g
                        for ln in range(32):
                            pi = blk * TPS + seg[ln]
                            part[b, hq, pi, elem[ln]] = o[g][ln]
                            if lt[ln] == 0:
                                sums[b, hq, pi], maxs[b, hq, pi] = s[g][ln], m[g][ln]
                    continue
                off = LPT
                while off < 32:
                    for g in range(G):
                        om, os_ = m[g][lanes ^ off], s[g][lanes ^ off]
                        nm = np.maximum(m[g], om)
                        f1 = np.exp((m[g] - nm).astype(np.float32)).astype(np.float32)
                        f2 = np.exp((om - nm).astype(np.float32)).astype(np.float32)
                        o[g] = (o[g] * f1[:, None] + o[g][lanes ^ off] * f2[:, None]).astype(np.float32)
                        s[g] = (s[g] * f1 + os_ * f2).astype(np.float32)
                        m[g] = nm
                    off *= 2
                for g in range(G):
                    hq = hk * G + g
                    for ln in range(LPT):                                   # segment 0 writes
                        part[b, hq, blk, elem[ln]] = o[g][ln]
                    sums[b, hq, blk], maxs[b, hq, blk] = s[g][0], m[g][0]
    out = np.zeros((B, Hq, D), np.float32)
    for b in range(B):
        for hq in range(Hq):
            S, M, P = sums[b, hq], maxs[b, hq], part[b, hq]
            gm = M[S > 0].max() if (S > 0).any() else FMIN
            f = np.where(S > 0, np.exp(np.minimum(M - gm, 0.0)), 0.0).astype(np.float32)
            tot = float((S * f).sum())
            out[b, hq] = (P * f[:, None]).sum(0) / tot if tot > 0 else 0.0
    return out


# ============================================================================================ engine mixin
class QPagedKVMixin(DP.PagedKVMixin):
    """ds_paged.PagedKVMixin with the quantized pool of `qscheme` (set by qpaged_class). The engine's prefill must run
    inside ds_kv8.kv_applied(qscheme) (Block A's caches); load_batch refuses any other format."""
    qscheme: Optional[str] = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if not self.qscheme:
            raise PagedFail("DS_PAGED_FAIL QPagedKVMixin without a scheme (use qpaged_class)")
        self.qfmt = layer_formats(self.qscheme, len(self.b.layers))
        self.stats.update(qpaged=self.qscheme, qpaged_quant_layers=sum(f is not None for f in self.qfmt),
                          qpaged_quant_writes=0, qpaged_kernel=None)     # rev 22.13: set in run() by the pool's impl

    def run(self, groups, controller=None, on_group_done=None):
        L, H, D = self._dims()
        self.pool = QPagedPool(self.mx, L, H, D, -(-self.paged_pool_tokens // self.paged_bs), self.paged_bs,
                               self.paged_impl, self.paged_nblk, fmt=self.qfmt)
        self.stats["paged_impl"] = self.pool.impl
        # rev 22.13 (audit M1): the kernel that will run (v2 on the GPU; the reference on CPU), and a model v2 cannot
        # map is refused before anything decodes (the Metal path only; the reference needs no lane mapping)
        if self.pool.impl == "metal":
            att = self.b.layers[0].self_attn
            hq = int(att.n_heads) if hasattr(att, "n_heads") else int(att.q_proj.weight.shape[0]) // D
            for f in self.qfmt:
                if f is not None and not _v2_ok(D, hq // H, f["bits"], f["group"]):
                    self.pool.drop()
                    self.pool = None
                    raise PagedFail(f"DS_PAGED_FAIL qpaged: no v2 lane mapping for D {D} G {hq // H} bits "
                                    f"{f['bits']} group {f['group']}")
        self.stats["qpaged_kernel"] = (kernel_version(self.qscheme) if self.pool.impl == "metal"
                                       else "ref")    # rev 22.15a: the loaded selection's stamp (else v2's)
        try:
            with DP.paged_attention_installed(self.b.layers):
                return super(DP.PagedKVMixin, self).run(groups, controller=controller, on_group_done=on_group_done)
        finally:
            self.pool.gc(None)
            self.stats["paged_cow"] += self.pool.stats["cow"]
            self.stats["paged_peak_blocks"] = max(self.stats["paged_peak_blocks"], self.pool.stats["peak_blocks"])
            self.stats["paged_leak_blocks"] = self.pool.used_blocks()
            self.stats["qpaged_quant_writes"] += self.pool.stats["quant_writes"]
            self.pool.drop()
            self.pool = None
            import gc
            gc.collect()
            self.mx.clear_cache()


def qpaged_class(engine_cls, scheme: str):
    """QPagedKVMixin(scheme) + engine_cls (a new class; engine_cls itself is unchanged)."""
    return type(f"QPaged{scheme}{engine_cls.__name__}", (QPagedKVMixin, engine_cls), {"qscheme": scheme})


@contextmanager
def qpaged_engine_class(scheme: str):
    """sm_mlx.engine_class("qwen3") -> qpaged_class(<its class>, scheme) for the duration (ds_speedups'
    paged_engine_class, quantized); every other family unchanged. Refuses to nest inside the bf16 paged switch."""
    import functools
    import sm_mlx as SM
    orig = SM.engine_class
    if getattr(orig, "_ds_paged", False) or getattr(orig, "_ds_qpaged", None):
        raise PagedFail("DS_PAGED_FAIL qpaged inside another paged engine switch")
    cache: Dict[type, type] = {}

    @functools.wraps(orig)
    def engine_class(family: str):
        c = orig(family)
        if family != "qwen3":
            return c
        if c not in cache:
            cache[c] = qpaged_class(c, scheme)
        return cache[c]
    engine_class._ds_qpaged = scheme
    SM.engine_class = engine_class
    try:
        yield
    finally:
        SM.engine_class = orig


def require_quantized_run(stats: dict, scheme: str) -> None:
    """After a quantized-paged pass: the engine WAS the qpaged one for `scheme` and wrote quantized KV. Else DS_FAIL
    (a quiet bf16 / dense run never counts as this arm)."""
    if stats.get("qpaged") != scheme or not stats.get("qpaged_quant_writes"):
        raise RuntimeError(f"DS_FAIL qpaged {scheme}: the pass did not run the quantized paged engine "
                           f"(qpaged={stats.get('qpaged')}, quant writes {stats.get('qpaged_quant_writes')})")

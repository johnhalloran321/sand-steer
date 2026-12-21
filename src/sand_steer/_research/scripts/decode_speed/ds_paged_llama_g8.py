"""decode_speed rev 22.18 (minicpm_kv8_dd/REPORT.md sec. 3): MiniCPM5-1B's G = 8 SELECTION of the quantized paged
kernel v3, in its OWN module so that ds_paged_llama.py (whose sha ds_eff puts into every MiniCPM key: key.qpaged_llama
for the kv8 cells AND key.paged_llama for the bf16 SAND-opt cells) and ds_paged_q.py / ds_paged.py / ds_qbench.py /
qkernel.json stay byte-identical -- no finished or in-flight cell is re-keyed (review M1 of 22.18).

ds_paged_llama's docstring says "GQA group 8 is a threadgroup of 32 x 8": that is true only of the dense bf16 last
layer (ds_paged's kernel). The quantized pass 1 runs one SIMD group of 32 lanes per (row, KV head, partition), the 8
query heads of a KV head served serially in every lane (v2_config's automatic mapping falls to VW 1 at G = 8) -- the
cause of MiniCPM's kv8 slowdown. (The comment itself is left in place: editing that file re-keys every MiniCPM cell.)

The pick (G8_SELECTED, from OUT/qkernel_g8.json: ds_qbench_g8's gate + interleaved two-run benchmark on MiniCPM's
(128, 16, 2) shapes) is routed only inside g8_routing(), which ds_eff enters for the --eff-g8 cells and
ds_qprofile_g8 for its profile:
  * ds_paged_q.qpaged_attention_selected -> g8_attention: a G = 8 call runs v3 with the pick's switches / vw / tile and
    its own partition policy (buckets past 4,096); any other G falls through to ds_paged_q's own call;
  * ds_paged_q.kernel_version -> the G = 8 stamp (v3g8-8-...) for the engines' qpaged_kernel stat.
With no G = 8 selection loaded both wrappers defer to ds_paged_q, unchanged."""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager

import ds_paged as DP
import ds_paged_q as QP


def code_sha() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:16]


KERNEL_G8 = "v3g8"                   # the G = 8 stamp prefix (MiniCPM5-1B's (128, 16, 2))
G8_DIMS = (128, 16, 2)
G8_SELECTED: dict = {}               # {bits: selection} loaded from OUT/qkernel_g8.json (load_g8_selection)


def g8_stamp(bits: int, sel: dict) -> str:
    """The G = 8 pick's stamp: v3g8-<bits>-<ds_paged_q.stamp_of's switches / vw / tile / partition policy>."""
    body = QP.stamp_of(8, dict(sel, vw=sel.get("vw"), tile=sel.get("tile")))      # 'v3a-<...>' for 8-bit
    return f"{KERNEL_G8}-{int(bits)}-{body.split('-', 1)[1]}"


def g8_why(ds_out: str) -> str:
    """'' if OUT/qkernel_g8.json is a current, passed G = 8 gate + two-run benchmark of THIS code (ds_qbench_g8 code,
    ds_paged_q / ds_paged fingerprint) with an 8-bit pick and no footprint failure; else why not."""
    import json
    import ds_qbench_g8 as QG
    p = os.path.join(ds_out, "qkernel_g8.json")
    if not os.path.exists(p):
        return f"{p} missing (ds_check --step qkernel_g8, then qbench2_g8)"
    try:
        d = json.load(open(p))
    except ValueError:
        return f"{p} unreadable"
    if d.get("qbench_g8_code") != QG.code_sha():
        return f"{p} was written by other ds_qbench_g8 code"
    if (d.get("fingerprint") or {}) != QP.fingerprint():       # 22.18.1 (audit S3): code AND the MLX versions
        return f"{p} was written for other qpaged code / MLX (stale fingerprint)"
    if d.get("footprint_fail"):
        return f"{p}: {d['footprint_fail']}"
    if not (d.get("gate") or {}).get("ok_any"):
        return f"{p}: no G = 8 candidate passed the gate"
    sel = (d.get("selected") or {}).get("8")
    if not sel or not sel.get("gated"):
        return f"{p}: no 8-bit G = 8 pick (selection pending: run qbench2_g8)"
    if sel.get("stamp") != g8_stamp(8, sel):
        return f"{p}: the pick's stamp drifted ({sel.get('stamp')} vs {g8_stamp(8, sel)})"
    return ""


def load_g8_selection(ds_out: str) -> dict:
    """G8_SELECTED from a current qkernel_g8.json (g8_why == ''); else left empty (the engines then run ds_paged_q's
    selection at G = 8, i.e. the pre-22.18 path)."""
    import json
    G8_SELECTED.clear()
    if g8_why(ds_out):
        return G8_SELECTED
    sel = json.load(open(os.path.join(ds_out, "qkernel_g8.json")))["selected"]["8"]
    QP.v3_switches(**sel["switches"])
    G8_SELECTED[8] = dict(sel)
    return G8_SELECTED


def g8_standing(ds_out: str) -> dict:
    """rev 22.18 (user: a VETTING check, never blocking): is the G = 8 pick <= bf16 paged (paired, pooled) at every
    MiniCPM benchmark shape? -> {le_bf16_paged, per_shape, line}; the caller prints DS_KV8_NOT_FASTER when not."""
    import json
    p = os.path.join(ds_out, "qkernel_g8.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    s8 = (d.get("selected") or {}).get("8") or {}             # review n2: a null pick
    st = s8.get("standing") or {}
    per = {k_: r_.get("vs_bf16_paged") for k_, r_ in (st.get("rows") or {}).items()}
    return dict(le_bf16_paged=bool(per) and all(v_ is not None and v_ <= 1.0 for v_ in per.values())
                and set(per) == set(st.get("shapes") or []), per_shape=per, stamp=s8.get("stamp"),
                not_slower_than_today=(d.get("vetting") or {}).get("not_slower_than_today"))


def g8_stale_why(ds_out: str) -> str:
    """review m3: '' unless OUT/qkernel_g8.json exists and was written by other ds_qbench_g8 code or for another
    qpaged fingerprint (the queue then moves the G = 8 markers aside and re-runs them)."""
    import json
    import ds_qbench_g8 as QG
    p = os.path.join(ds_out, "qkernel_g8.json")
    if not os.path.exists(p):
        return ""
    try:
        d = json.load(open(p))
    except ValueError:
        return f"{p} unreadable"
    if d.get("qbench_g8_code") != QG.code_sha():
        return "qkernel_g8.json was written by other ds_qbench_g8 code"
    if (d.get("fingerprint") or {}) != QP.fingerprint():       # 22.18.1 (audit S3): the whole fingerprint
        return "qkernel_g8.json was written for other qpaged code / MLX"
    return ""


def g8_attention(orig):
    """The engines' attention call with the G = 8 route in front of ds_paged_q's own (`orig`)."""
    def f(mx, queries, kq, vq, table, lens, scale, block_size, nblk, bits, group, maxlen):
        sel = G8_SELECTED.get(int(bits))
        if sel and int(queries.shape[1]) // int(kq[0].shape[1]) == 8:
            return QP.qpaged_attention_metal_v3(mx, queries, kq, vq, table, lens, scale, block_size,
                                                QP.nblk_for(sel, maxlen), bits, group, vw=sel.get("vw"),
                                                tile=sel.get("tile"), **sel["switches"])
        return orig(mx, queries, kq, vq, table, lens, scale, block_size, nblk, bits, group, maxlen)
    f._g8 = True
    return f


def g8_kernel_version(orig):
    def f(scheme: str) -> str:
        import ds_kv8 as K
        bits = int((K.KV_SCHEMES.get(scheme) or {}).get("bits") or 0)
        sel = G8_SELECTED.get(bits)
        return g8_stamp(bits, sel) if sel else orig(scheme)
    f._g8 = True
    return f


@contextmanager
def g8_routing():
    """For the duration (inside qpaged_llama_engine only): ds_paged_q's selected-attention call and kernel_version go
    through the G = 8 wrappers (module globals: QPagedView.attend and QPagedKVMixin.run look them up at call time).
    A timing ablation entered INSIDE this context (ds_qprofile.ablation) still replaces the call."""
    a0, k0 = QP.qpaged_attention_selected, QP.kernel_version
    if getattr(a0, "_g8", False):
        raise DP.PagedFail("DS_PAGED_FAIL g8_routing nested")
    QP.qpaged_attention_selected, QP.kernel_version = g8_attention(a0), g8_kernel_version(k0)
    try:
        yield
    finally:
        QP.qpaged_attention_selected, QP.kernel_version = a0, k0

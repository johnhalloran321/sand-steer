"""m08_32k core (stage m08_32k): model-free pieces of bringing math500_08b's Astra-edited thinking-ON rows (math_eon) of
Qwen3.5-0.8B on MATH-500 from the shared 16,384 cap to 32,768, the cap Astra's authors evaluated this edit at
(scripts/loopfix_08b/lf_astra.py:42: `settings=dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5,
max_tokens=32768)`). No MLX, no model.

The cap does not touch the tokens before it (bc_mlx.Engine._accept: stop id first, then append, then `len(gen) >= cap`
-> "length"), so:
  * a stored 16k row that STOPPED (finish "stop", n_gen < 16,384) is the 32k row, unchanged (`split_rows`: reuse);
  * a stored 16k row that CAPPED (finish "length", n_gen == 16,384) is the first 16,384 tokens of the 32k row. It is
    continued through the engine's own park / re-admission path (`cont_row`): RowSpec tokens = prompt + the 16,384
    stored tokens, n_prompt = the prompt (so the presence penalty counts the stored tokens as GENERATED, exactly as an
    uninterrupted run: q35_sched.Q35EngineX._seen_ids reads live.gen = tokens[n_prompt:]), resume = {n_dec, push_k,
    n_forced 0} (bc_mlx.Engine._resume_spec's fields), cap = 32,768. The per-row RNG key is (seed, question, stream,
    len(gen)) (bc_core.key_seed via bc_mlx.Engine._sample), so token 16,385 draws with the key it would have drawn with.
    This is the same RowSpec the engine itself builds when it parks a row and re-admits it (bc_mlx.py _resume_spec);
    the 16k pass itself parked and re-admitted 29 rows that way (its meta.json: parks 19 + 10).
New here: the reuse / continue split, the continuation row, the cap-bound NO-PARK plan for 32k rows, the memory lines,
the per-record grader hook, the 32k report section and the GPU-h estimate.
"""
from __future__ import annotations

import codecs
import contextlib
import dataclasses
import hashlib
import json
import os
import sys
from typing import Callable, Dict, List, NoReturn, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("M32_REPO", ROOT)           # tests run from the patch tree: the live repo holds the rest
os.environ.setdefault("M08_REPO", LIVE)
_d = os.path.join(LIVE, "scripts", "math500_08b")
if _d not in sys.path:
    sys.path.insert(0, _d)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import m08_core as M8         # noqa: E402  (math500_08b r13, read-only; sets the rest of sys.path)

K, MC = M8.K, M8.MC
STAGE = "m08_32k"
VERSION = 1
NAME = M8.NAME                                    # qwen3.5-0.8b-loopfix
CAP16 = int(M8.CAP_ON)                            # 16,384: the stored rows' cap (smm_core CAP_ON_DEFAULT)
CAP32 = 32768                                     # Astra's authors' max_tokens (lf_astra.py:42); loopfix_08b's cap
SRC_NAME = "m08_astra_on"                         # the 16k store (math500_08b pass_defs "eon")
STORE_NAME = "m32_astra_on32k"                    # the NEW 32k store (content-keyed; never the 16k file)
M08_OUT = "outputs/math500_08b"
# math500_08b r13: the files this stage imports. A different m08 is refused (its keys / functions are what this
# stage reads the 16k rows with). m08.py's pin is this package's copy: r13 with one notes pointer removed from its
# module docstring (code unchanged).
M08_SHA256 = {"scripts/math500_08b/m08.py": "086e40da65f49459d114de736e11b767adddc0c77ef442eafd065143386c1aa6",
              "scripts/math500_08b/m08_core.py": "4b8850371ddae54263e000a82354ed9341efcd7b230dc0edd7419d0fd893682d"}
# memory lines (project convention; eff_08b_n README sec. 1): memfit 8.0 GiB polled; check gate 9.2 (memguard
# --max-gb, spike gate 9.2 - 0.3); launch 10.0 (no plan whose predicted transient exceeds it is started).
MEM = dict(memfit_gib=8.0, gate_gib=9.2, launch_gib=10.0, spike_margin_gib=0.3,
           pred_margin_gib=0.3)                    # eff_08b_n slot 2: footprint 8.21 vs gpu_check prediction 7.92 (+0.29)
SMOKE = dict(n_cont=2, n_reuse=2, cap=CAP16 + 256)  # smoke: 2 capped rows continued by 256 tokens, 2 reused rows
GC = dict(n_uncapped=3, n_long=3, head=16, tail=64, n_probe=4, probe_cap=384, probe_cut=192)


class M32Fail(SystemExit):
    pass


def fail(msg: str) -> NoReturn:
    raise M32Fail(f"M32_FAIL {msg}")


def file_sha256(p: str) -> str:
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_m08(root: str = LIVE) -> None:
    """The imported math500_08b files are r13's (byte for byte)."""
    for rel, sha in M08_SHA256.items():
        p = os.path.join(root, rel)
        if not os.path.exists(p) or file_sha256(p) != sha:
            fail(f"{rel} is not math500_08b r13 (sha256 {file_sha256(p) if os.path.exists(p) else 'missing'})")


def toks_sha(t: Sequence[int]) -> str:
    return hashlib.sha1(np.asarray(list(t), np.int64).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ reuse / continue
def split_rows(R16: Dict[str, dict], ids: Sequence[str], cap16: int = CAP16) -> dict:
    """The stored 16k edited-on records (rec per qid) -> dict(reuse=[ids], cont=[ids]). Every invariant the argument
    needs is checked (a violation is a loud M32_FAIL): token_ids == n_gen tokens; a capped row has finish "length" and
    EXACTLY cap16 tokens; an uncapped row has finish "stop" and fewer; n_dec == n_gen (decoded in one piece)."""
    reuse, cont, bad = [], [], []
    for q in ids:
        r = R16.get(q)
        if r is None:
            bad.append(f"{q}: not stored")
            continue
        n, fin = int(r["n_gen"]), r.get("finish_reason")
        if len(r.get("token_ids") or []) != n:
            bad.append(f"{q}: token_ids {len(r.get('token_ids') or [])} != n_gen {n}")
        elif int(r.get("n_dec", n)) != n:
            bad.append(f"{q}: n_dec {r.get('n_dec')} != n_gen {n}")
        elif bool(r.get("cap_hit")):
            if fin != "length" or n != cap16:
                bad.append(f"{q}: capped with finish {fin!r} n_gen {n} (want 'length', {cap16})")
            else:
                cont.append(q)
        elif fin != "stop" or n >= cap16:
            bad.append(f"{q}: uncapped with finish {fin!r} n_gen {n}")
        else:
            reuse.append(q)
    if bad:
        fail(f"16k rows: {len(bad)} violate the reuse / continue invariants: {bad[:5]}")
    return dict(reuse=reuse, cont=cont)


def cont_row(base, rec: dict, cap: int):
    """The continuation RowSpec of a capped (or, for gpu_check, truncated) stored row: `base` = the row the 16k pass
    decoded (SMM.on_rows_spec: prompt only, unpinned, card sampling, stream "on", meta qid / cfg), `rec` = its stored
    record (token_ids = the generated prefix). tokens = prompt + prefix; n_prompt unchanged (the prefix is GENERATED:
    presence penalty, RNG positions, cap, n_gen all count it); resume = bc_mlx.Engine._resume_spec's fields with n_dec
    = the prefix's decoded count, push_k = its sampled count (no push on this row: inert), n_forced 0 (nothing was
    forced). Like a parked row it is exempt from ds_paged_q35_r3's fresh-prompt rule (resume set); its admission
    uses bc_mlx's glen rule (sm_park's parked-row margin applies to self.parked only), which the no-park plan covers."""
    pre = [int(x) for x in rec["token_ids"]]
    if base.push is not None or base.meta.get("resid") is not None:
        fail(f"row {base.key}: a pushed / pinned row cannot be continued (restarts would discard the prefix)")
    if int(base.n_prompt) != len(base.tokens):
        fail(f"row {base.key}: the base row already carries a forced prefix")
    if len(pre) >= int(cap):
        fail(f"row {base.key}: prefix {len(pre)} >= cap {cap}")
    return dataclasses.replace(base, tokens=list(base.tokens) + pre, cap=int(cap),
                               resume=dict(n_dec=int(rec.get("n_dec", len(pre))), push_k=len(pre), n_forced=0))


def cont_order(ids: Sequence[str], R16: Dict[str, dict], plen: Dict[str, int]) -> List[str]:
    """SPEEDUP (admission order, in no key): rows that were LOOPING at 16k first (likely to run to 32k: the longest
    remaining work), then the longest input (prompt + 16,384) first; ties by id. Every row has the same remaining budget."""
    return sorted(ids, key=lambda q: (not bool(R16[q].get("loop")), -int(plen[q]) - int(R16[q]["n_gen"]), q))


def check_continued(rec32: dict, rec16: dict, cap: int) -> List[str]:
    """A continued 32k record against its 16k source (its record, or a slim one with sha16 = toks_sha of its tokens):
    the prefix is kept token for token, n_gen within (16k, cap],
    n_dec == n_gen (prefix + continuation), a cap hit iff n_gen == cap."""
    out = []
    n16 = int(rec16["n_gen"])
    t32 = list(rec32.get("token_ids") or [])
    same = (t32[:n16] == list(rec16["token_ids"])) if "token_ids" in rec16 else (toks_sha(t32[:n16]) == rec16["sha16"])
    if not same:
        out.append("prefix differs from the 16k row")
    n32 = int(rec32["n_gen"])
    first_stop = n32 == n16 and rec32.get("finish_reason") == "stop"        # the first new draw was a stop id
    if not (n16 < n32 <= int(cap) or first_stop):
        out.append(f"n_gen {n32} outside ({n16}, {cap}]")
    if int(rec32.get("n_dec", -1)) != int(rec32["n_gen"]):
        out.append(f"n_dec {rec32.get('n_dec')} != n_gen {rec32['n_gen']}")
    if bool(rec32.get("cap_hit")) != (int(rec32["n_gen"]) >= int(cap)):
        out.append(f"cap_hit {rec32.get('cap_hit')} vs n_gen {rec32['n_gen']} / cap {cap}")
    return out


def tail_parity(stored: Sequence[int], new: Sequence[int], stored_fin: str, new_fin: str) -> dict:
    """gpu_check: a continuation's generated tokens after the cut vs the stored (or uninterrupted) row's."""
    s, n = list(stored), list(new)
    fd = MC.first_diff(s, n)
    h = min(GC["head"], len(s))
    return dict(first_diff=int(fd), n_stored=len(s), n_new=len(n), exact=bool(s == n and stored_fin == new_fin),
                first_ok=bool(len(s) and len(n) and s[0] == n[0]),
                head_ok=bool(h > 0 and len(n) >= h and s[:h] == n[:h]),          # the first 16 continued tokens
                stop_same=bool(stored_fin == new_fin and len(s) == len(n)))


def parity_ok(rows: List[dict], min_exact: float, min_first: float = 1.0) -> bool:
    """Gate: the FIRST continued token equal (the re-admission column; a wrong prefix / position / presence state
    changes it) on at least `min_first` of the rows, and at least `min_exact` of the rows exact to the end incl. the
    stop (bf16 batch-shape noise may flip a later sampled token, the research notes' "Numerics"). False for no rows."""
    if not rows:
        return False
    return bool(float(np.mean([r["first_ok"] for r in rows])) >= min_first - 1e-9 and
                float(np.mean([r["exact"] for r in rows])) >= min_exact - 1e-9)   # a JSON bool (audit r1 S1)


def parity_16k_ok(rows: List[dict]) -> bool:
    """audit r2 S1, the uncapped_stop_16k gate (the longest stopped rows, ~16k prefixes): the first continued token
    equal on >= 2/3 of the rows AND at least one row equal on its first GC head (16) continued tokens. The exact tail
    and the same-position stop are informational (logged), not gated. False for no rows."""
    if not rows:
        return False
    return bool(float(np.mean([r["first_ok"] for r in rows])) >= 2 / 3 - 1e-9 and any(r["head_ok"] for r in rows))


# ------------------------------------------------------------------------------------------------ state parity (rev 4)
# rev 4 (gpu_check 2026-12-16, run key 2901984854): the SAMPLED probe leg drifted on all 4 probes after 28-138
# continued tokens (first token and head equal; both runs at the 384 cap), while the stored-row legs were exact (incl.
# uncapped_stop_16k 3/3). A sampled exact-to-the-cap rule cannot separate a state bug from re-prefill numerics: one
# bf16 near-tie flip at T 0.6 changes every later token. The gate is on what a state bug changes and noise does not:
#   EXACT (no numerics): the continued row's RNG inputs (stream hash, len(gen) = the prefix) and its presence history
#     (the engine's distinct generated ids = the prefix's) at the first continued sample;
#   NUMERIC: at SEVERAL columns (the continuation column and later ones while the greedy tokens still agree), the
#     log-softmax over the unbroken row's top-20 ids (where sampling happens; a lost state moves it by O(1)) vs the
#     unbroken decode's, within max(k x a measured KERNEL band, an absolute floor). The band compares two unbroken
#     decodes whose prompt prefill uses different chunking (and batch shape): a real kernel difference, like the
#     re-prefill's. The continued rows are prefilled on the production path for long rows (one row straight into
#     the pool in chunks, ds_paged_q35 _prefill_wave), forced by paged_prefill_tokens=1.
SP = dict(cut=64, span=128, cols=(0, 1, 8, 32), q=0.999, k_band=4.0, floor=0.25, top=10, min_top=8, lsm_top=20,
          max_shift=0.5, min_rows=2, band_prefill_step=64, max_band=0.25, cont_chunk=32, min_chunks=3)


def spy_logits(e, want: Dict[str, Sequence[int]]) -> Dict[str, Dict[int, dict]]:
    """Wrap the engine's sampler (the card engine's _sample_k gets the PRESENCE-PENALISED logits, as sm_parity.capture):
    for every row key in `want`, at each listed POSITION (rev 5: len(gen) when the token is sampled, i.e. the column;
    robust to parks / re-admissions, unlike a call count), keep the float32 logits, the live row's RNG inputs
    (h, len(gen)), its presence history (the engine's own _seen_ids, None if it has none; re-reading it has no side
    effect) and its penalty. -> {key: {position: dict}} (the first capture of a position is kept)."""
    got: Dict[str, Dict[int, dict]] = {}
    started: set = set()
    want = {k: set(int(x) for x in v) for k, v in want.items()}
    name = "_sample_k" if hasattr(e, "_sample_k") else "_sample"
    orig = getattr(e, name)
    mx = e.mx

    def spy(rows, logits):
        idx = []
        for i, r in enumerate(rows):
            k = r.spec.key
            t = len(r.gen)
            first = k not in started                     # this row's first sample in this run (its re-admission column)
            started.add(k)
            if t in want.get(k, ()) and t not in got.get(k, {}):
                idx.append((i, t, first))
        if idx:
            x = np.asarray(mx.take(logits, mx.array(np.asarray([i for i, _, _ in idx], np.int32)), axis=0)
                           .astype(mx.float32))
            for j, (i, t, first) in enumerate(idx):
                r = rows[i]
                seen = e._seen_ids(r) if hasattr(e, "_seen_ids") else None
                got.setdefault(r.spec.key, {})[t] = dict(
                    logits=np.array(x[j], np.float32, copy=True), h=int(r.h), n_gen=len(r.gen), first=bool(first),
                    seen=None if seen is None else sorted(int(v) for v in seen),
                    presence=float(e.row_presence(r)) if hasattr(e, "row_presence") else 0.0)
        return orig(rows, logits)
    setattr(e, name, spy)
    return got


def _lsm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def logit_metrics(u: np.ndarray, v: np.ndarray, seen: Optional[Sequence[int]] = None, top: int = SP["top"]) -> dict:
    """v vs u (next-token logits, float32). GATED: lsm = max |log-softmax(v) - log-softmax(u)| over u's top-SP[lsm_top]
    ids; top-`top` overlap; presence shift = mean(v - u | seen ids) - mean(v - u | other ids) (a dropped presence
    history: + the penalty). INFORMATIONAL: the SP q-quantile and max of |v - u|, top-1 equality."""
    d = np.asarray(v, np.float64) - np.asarray(u, np.float64)
    a = np.abs(d)
    order_u = np.argsort(-u)
    tu, tv = order_u[:top], np.argsort(-v)[:top]
    t20 = order_u[:SP["lsm_top"]]
    lsm = float(np.max(np.abs(_lsm(v)[t20] - _lsm(u)[t20])))
    shift = 0.0
    if seen:
        m = np.zeros(d.shape[0], bool)
        m[np.asarray(list(seen), np.int64)] = True
        if m.any() and (~m).any():
            shift = float(d[m].mean() - d[~m].mean())
    return dict(lsm=lsm, q=float(np.quantile(a, SP["q"])), max=float(a.max()), top_overlap=int(len(set(tu) & set(tv))),
                top1=bool(tu[0] == tv[0]), presence_shift=shift)


def rkey(r: dict) -> str:
    """A record's row key: the engine's own (test records carry `key`) or the stage's `qid|cfg` (St.row's key)."""
    return r["key"] if "key" in r else f"{r['id']}|{r['cfg']}"


def state_leg(new_engine: Callable, base: Dict[str, object], seed: int, cut: int = SP["cut"], span: int = SP["span"],
              cont: Callable = None, cont_engine: Callable = None, band_engine: Callable = None,
              cont_chunk: Optional[int] = None) -> dict:
    """The rev 4 state-parity leg on prompt-only rows `base` {qid: RowSpec}, GREEDY (the logits do not depend on the
    temperature; greedy span agreement is informational).
      U1  unbroken decode (new_engine), the probes alone, cap cut + span; logits at samples cut + SP[cols];
      U2  unbroken decode for the KERNEL BAND (band_engine: another prompt-prefill chunking, and a filler row per probe
          with its own stream: batch 2n), same samples;
      V   cont_row from U1's first `cut` tokens (cont_engine: the production long-row prefill path), logits at samples
          SP[cols] (= columns cut + SP[cols]).
    Later columns are compared only while V's (and U2's) greedy tokens up to that column still equal U1's.
    -> rows (per probe: exact RNG / presence checks at the first continued sample, metrics per column, greedy
    divergence positions)."""
    import bc_core as B
    cont = cont or cont_row
    cont_engine = cont_engine or new_engine
    band_engine = band_engine or new_engine
    qs = list(base)
    cap = int(cut) + int(span)
    cols = [c for c in SP["cols"] if c < span]
    G1 = [[dataclasses.replace(base[q], cap=cap)] for q in qs]
    e1 = new_engine()
    c1 = spy_logits(e1, {g[0].key: [cut + c for c in cols] for g in G1})
    R1 = {rkey(r): r for g in e1.run(G1).values() for r in g}
    fill = [[dataclasses.replace(base[q], key=f"{base[q].key}|fill", group=f"{base[q].group}|fill",
                                 stream=f"{base[q].stream}_fill", cap=cap,
                                 meta=dict(base[q].meta, cfg=f"{base[q].meta.get('cfg')}|fill"))] for q in qs]
    G2 = [x for pair in zip(G1, fill) for x in pair]
    e2 = band_engine()
    c2 = spy_logits(e2, {g[0].key: [cut + c for c in cols] for g in G1})
    R2 = {rkey(r): r for g in e2.run(G2).values() for r in g}

    def rec(R, q):
        return R[base[q].key]
    use = [q for q in qs if int(rec(R1, q)["n_gen"]) > cut and cut in c1.get(base[q].key, {})]
    G3 = [[cont(dataclasses.replace(base[q], cap=cap), dict(token_ids=list(rec(R1, q)["token_ids"][:cut]), n_dec=cut),
                cap)] for q in use]
    e3 = cont_engine()
    c3 = spy_logits(e3, {base[q].key: [cut + c for c in cols] for q in use})
    R3 = {rkey(r): r for g in (e3.run(G3).values() if G3 else []) for r in g}
    rows = []
    for q in use:
        k = base[q].key
        t1 = list(rec(R1, q)["token_ids"])
        t2 = list(rec(R2, q)["token_ids"])
        tv = list(rec(R3, q)["token_ids"]) if k in R3 else []
        pre = t1[:cut]
        # rev 5 (audit r4 S2): the prefill chunks of V's input (prompt + prefix, minus the final column)
        n_in = len(base[q].tokens) + cut - 1
        r = dict(id=q, n_prefix=cut, cont_chunk=cont_chunk,
                 cont_chunks=(-(-n_in // int(cont_chunk)) if cont_chunk else None))
        v0, u0 = c3.get(k, {}).get(cut), c1[k][cut]
        if v0 is None:
            r.update(missing=True, rng_ok=False, presence_ok=False, cols={})
            rows.append(r)
            continue
        want_h = B.stream_hash(seed, base[q].meta.get("qid", base[q].group), base[q].stream)
        r["rng_ok"] = bool(v0["h"] == want_h and v0["n_gen"] == cut and v0["first"] and u0["h"] == want_h and
                           u0["n_gen"] == cut)          # V's FIRST sample is at position cut (the prefix is generated)
        exp_seen = sorted(set(int(x) for x in pre))
        r["presence_ok"] = bool(v0["seen"] is not None and v0["seen"] == exp_seen and u0["seen"] == exp_seen)
        r["cols"] = {}
        for c in cols:
            col = cut + c
            if col not in c1[k] or col not in c3.get(k, {}) or tv[:col] != t1[:col]:
                continue                                 # the greedy tokens diverged before this column: not compared
            seen_c = sorted(set(int(x) for x in t1[:col])) if v0["presence"] else None
            m = dict(cont=logit_metrics(c1[k][col]["logits"], c3[k][col]["logits"], seen_c))
            m["band"] = (logit_metrics(c1[k][col]["logits"], c2[k][col]["logits"])
                         if col in c2.get(k, {}) and t2[:col] == t1[:col] else None)
            r["cols"][str(c)] = m
        r["greedy_first_diff_cont"] = int(MC.first_diff(t1[cut:], tv[cut:]))
        r["greedy_first_diff_band"] = int(MC.first_diff(t1, t2))
        rows.append(r)
    return dict(rows=rows, n=len(rows), cut=cut, span=span, cols=cols)


STATE_RULE = (f"GATE (rev 4): on every probe row (>= {SP['min_rows']}): at the first continued sample (column "
              f"{SP['cut']}) the RNG inputs (stream hash, len(gen)) and the presence history (the engine's distinct "
              f"generated ids) EXACTLY the uninterrupted row's; at the continuation column and at +{SP['cols'][1:]} "
              f"while the greedy tokens still agree: top-{SP['top']} overlap >= {SP['min_top']}, |presence shift| <= "
              f"{SP['max_shift']}, max |dlog-softmax| over the unbroken row's top-{SP['lsm_top']} ids <= max("
              f"{SP['k_band']} x the measured kernel band, {SP['floor']} nats); the band itself <= {SP['max_band']} nats "
              f"(else band_too_wide: FAIL; so the threshold is <= {SP['k_band'] * SP['max_band']} nats); V's input "
              f"prefilled in >= {SP['min_chunks']} chunks of {SP['cont_chunk']} tokens (>= {SP['min_chunks'] - 1} "
              f"boundaries); the presence check FAILS if the engine exposes no _seen_ids. The continuation column must "
              f"be compared on every row. INFORMATIONAL: q{SP['q']} / max |dlogit|, top-1, greedy span agreement.")


def state_gate(res: dict, floor: float = SP["floor"]) -> dict:
    """The rev 4 gate (STATE_RULE). The band is the largest lsm of the U2-vs-U1 comparisons (every row and column);
    thr = max(SP[k_band] x band, floor). -> dict(ok (a JSON bool), thr, band, n_band, n_cols, why)."""
    rows = res.get("rows") or []
    bands = [m["band"]["lsm"] for r in rows for m in (r.get("cols") or {}).values() if m.get("band")]
    band = max(bands) if bands else None
    thr = max(SP["k_band"] * band, floor) if band is not None else floor
    why = []
    wide = [f"{r['id']}@+{c}: {m['band']['lsm']:.4f}" for r in rows for c, m in (r.get("cols") or {}).items()
            if m.get("band") and m["band"]["lsm"] > SP["max_band"]]
    if wide:                                             # rev 5 (audit r4 S1): the threshold is capped
        why.append(f"band_too_wide: kernel band > {SP['max_band']} nats at {wide}")
    if len(rows) < SP["min_rows"]:
        why.append(f"{len(rows)} rows < {SP['min_rows']}")
    n_cols = 0
    for r in rows:
        if not r.get("rng_ok"):
            why.append(f"{r['id']}: RNG inputs (stream hash / position) differ from the uninterrupted row's")
        if not r.get("presence_ok"):
            why.append(f"{r['id']}: presence history differs from the prefix's distinct tokens")
        if r.get("cont_chunk") and (r.get("cont_chunks") or 0) < SP["min_chunks"]:
            why.append(f"{r['id']}: V prefilled in {r.get('cont_chunks')} chunks < {SP['min_chunks']} (chunk boundaries "
                       f"not exercised)")
        cols = r.get("cols") or {}
        if "0" not in cols and not r.get("missing"):
            why.append(f"{r['id']}: the continuation column was not compared")
        for c, m in cols.items():
            n_cols += 1
            x = m["cont"]
            if x["top_overlap"] < SP["min_top"]:
                why.append(f"{r['id']}@+{c}: top-{SP['top']} overlap {x['top_overlap']} < {SP['min_top']}")
            if abs(x["presence_shift"]) > SP["max_shift"]:
                why.append(f"{r['id']}@+{c}: presence shift {x['presence_shift']:.3f}")
            if x["lsm"] > thr:
                why.append(f"{r['id']}@+{c}: |dlog-softmax| top-{SP['lsm_top']} {x['lsm']:.4f} > {thr:.4f}")
    return dict(ok=bool(not why), thr=float(thr), band=band, n_band=len(bands), n_cols=n_cols, why=why)


# ------------------------------------------------------------------------------------------------ live text (rev 6)
# rev 6 SPEEDUP (exact; in no key). bc_mlx.Engine keeps one bc_core.IncText per live row and appends every accepted
# token to it (bc_mlx.Engine._accept; the forced 16k prefix at admission: bc_mlx.Engine._new_live).
# bc_core.IncText.append re-decodes the WHOLE undecoded tail buf[done:] with a strict decode for every
# k = len(tail) .. 1 until one succeeds. Once a row holds an invalid UTF-8 sequence, `done` stops at it forever, the
# tail grows by every later token and each append costs sum_k (slice k + UnicodeDecodeError copying k) = O(T^2) bytes
# for a tail of T bytes: the CPU-bound decode at long rows (macOS sample of the rev-5 cont run: bytes_subscript,
# bytes_decode -> unicode_decode_call_errorhandler_writer -> PyBytes_FromStringAndSize, UnicodeError_dealloc).
# Nothing on this stage's path reads the text (no controller; make_record decodes the ids with the tokenizer and the
# loop detector reads token ids), but bc_mlx builds and appends it all the same. Scope: cont and smoke (run_cont);
# gpu_check's legs are hashed into check_key (step_gpu_check, make_engine) and stay on bc_core.IncText.

class ExactIncText:
    """bc_core.IncText with the same buf / done / text / ends after every append, in O(new bytes) per append.

    The old append's k = the largest k with tail[:k] strict-decodable. A strict decode of a prefix fails at the first
    position where the bytes are invalid OR the data ends inside a char, so that k is: the bytes a NON-final strict
    decode consumes (it stops before an open char at the end), or, if that decode raises, the error's start (every
    longer prefix holds the invalid sequence or ends inside it). The error is raised only for bytes that no later byte
    can repair (a non-final decode never raises at the end of the data), so from then on every tail begins with an
    invalid sequence and the old append adds nothing: `dead` skips the decode. Before that, buf[done:] is at most the
    3 bytes of an open char plus the new piece. `text` is joined lazily (parts) and cached. `n_dead` (class) counts the
    texts that went dead since exact_live_text entered (logging only)."""
    n_dead = 0

    def __init__(self, piece: Callable[[int], bytes]):
        self.piece = piece
        self.buf = bytearray()
        self.done = 0
        self.ends: List[int] = []
        self.dead = False
        self._text = ""
        self._parts: List[str] = []
        self._n = 0

    @property
    def text(self) -> str:
        if self._parts:
            self._text += "".join(self._parts)
            self._parts.clear()
        return self._text

    def append(self, tid: int) -> None:
        self.buf += self.piece(tid)
        if not self.dead:
            data = bytes(self.buf[self.done:])
            try:
                s, k = codecs.utf_8_decode(data, "strict", False)
            except UnicodeDecodeError as ex:
                k = ex.start
                s = data[:k].decode("utf-8")
                self.dead = True
                ExactIncText.n_dead += 1
            if s:
                self._parts.append(s)
                self._n += len(s)
            self.done += k
        self.ends.append(self._n)


def _text_modules(engine) -> list:
    """The bc_core module(s) the engine's row-text builders look IncText up in (the `B` global of every
    _new_live / run / _clone along its MRO)."""
    mods = []
    for cls in type(engine).__mro__:
        for name in ("_new_live", "run", "_clone"):
            f = cls.__dict__.get(name)
            m = getattr(f, "__globals__", {}).get("B")
            if m is not None and hasattr(m, "IncText") and all(m is not x for x in mods):
                mods.append(m)
    return mods


@contextlib.contextmanager
def exact_live_text(engine, log: Callable = print):
    """While inside: every IncText the engine builds is an ExactIncText (bc_core.IncText swapped in the engine's bc_core
    module, restored on exit). No module found -> a loud warning, the decode runs unchanged (slow, still exact)."""
    mods = _text_modules(engine)
    if not mods:
        log("M32_WARN rev 6 exact live text NOT applied: the engine builds no bc_core.IncText (decode unchanged)",
            flush=True)
        yield False
        return
    old = [m.IncText for m in mods]
    ExactIncText.n_dead = 0
    for m in mods:
        m.IncText = ExactIncText
    try:
        yield True
    finally:
        for m, o in zip(mods, old):
            m.IncText = o


# ------------------------------------------------------------------------------------------------ the 32k plan
def cont_plan(base: dict, L: int, P: int, st: int, env: Optional[dict], bs: int = M8.BS) -> dict:
    """The CAP-BOUND, NO-PARK plan of the continuation pass (unpushed rows, sized for the 32k CAP, not the mean):
    m08_core.steer_on_plan's R (rows x paged_glen(L) <= budget; no restart; no pool relief; inside the memfit_plan
    envelope) PLUS the no-park bound of the unpushed rows: the engine parks the longest free row while
    rows x (capacity + GROW) > kv_budget (sm_mlx.RestartMixin, GROW = the 32-token block under paged35), so
      R x (max(real, pressure) + bs) <= kv_budget
    guarantees that every row reaches its cap without a park (a park would re-prefill up to 33k tokens). Holds while the
    in-process guard does not shrink the budget (above --mem-soft-gib 8.5; the memfit line is 8.0); a shrink parks
    exactly (resume path) and is counted in the pass's stats."""
    p = M8.steer_on_plan(base, L, P, st, env, bs)
    pr = p["proof"]
    R, B = int(p["max_rows"]), int(p["kv_budget"])
    nopark = R * (max(int(pr["real_cap"]), int(pr["pressure_cap"])) + bs)
    if nopark > B:
        p["problems"].append(f"no-park: {R} x ({max(pr['real_cap'], pr['pressure_cap'])} + {bs}) = {nopark} > budget {B}")
    pr["nopark"] = nopark
    p.update(steer=False, cont=True,
             why=f"32k continuation (unpushed): {R} rows x glen {pr['glen']} <= budget {B}; no park {nopark} <= {B}; "
                 f"no restart {pr['projected']} <= fail {pr['fail']}; {pr['relief_blocks']} <= {pr['pool_blocks']} "
                 f"blocks (base plan {base.get('mode')})")
    return p


def covered(p: dict, tested: list) -> bool:
    """The run plan is inside a TESTED gpu_check memfit leg: same budget / fail line, rows <= and L <= the leg's."""
    return any(int(p["kv_budget"]) == int(t["kv_budget"]) and int(p["kv_fail_token_rows"]) == int(t["kv_fail_token_rows"])
               and int(p["max_rows"]) <= int(t["max_rows"]) and int(p["proof"]["L"]) <= int(t["proof"]["L"])
               for t in tested)


def memline(plan: Optional[dict] = None, meas: Optional[dict] = None) -> dict:
    """M32_MEMLINE: the three lines, the plan's prediction and (gpu_check) the measured 32k leg. launch_ok: the larger of
    the plan's predicted transient and the measured spike + MEM pred_margin (eff_08b_n's observed under-prediction)
    stays <= launch 10.0; memfit_ok: measured polled footprint <= 8.0; gate_ok: measured spike <= 9.2 - 0.3."""
    out = dict(memfit_gib=MEM["memfit_gib"], gate_gib=MEM["gate_gib"], launch_gib=MEM["launch_gib"])
    if plan is not None:
        out.update(plan_rows=plan.get("max_rows"), plan_L=(plan.get("proof") or {}).get("L"),
                   plan_expected_gib=plan.get("expected_gib"), plan_spike_gib=plan.get("spike_gib"))
    if meas is not None:
        fp, sp = meas.get("peak_footprint_gib"), meas.get("spike_gib")
        out.update(meas_footprint_gib=fp, meas_spike_gib=sp,
                   memfit_ok=bool(fp is not None and float(fp) <= MEM["memfit_gib"]),
                   gate_ok=bool(sp is not None and float(sp) <= MEM["gate_gib"] - MEM["spike_margin_gib"]))
    preds = []
    if out.get("plan_spike_gib") is not None:
        preds.append(float(out["plan_spike_gib"]))
    if out.get("meas_spike_gib") is not None:
        preds.append(float(out["meas_spike_gib"]) + MEM["pred_margin_gib"])
    out["launch_pred_gib"] = round(max(preds), 3) if preds else None
    out["launch_ok"] = bool(out["launch_pred_gib"] is None or out["launch_pred_gib"] <= MEM["launch_gib"])
    return out


def memline_str(m: dict) -> str:
    return "M32_MEMLINE " + " ".join(f"{k} {v}" for k, v in m.items())


# ------------------------------------------------------------------------------------------------ grader hook
def _hendrycks(rec: dict, gold: str) -> bool:
    """math500_08b's primary grade: Hendrycks is_equiv on the last boxed answer, a cap hit counts as wrong."""
    return bool(MC.regrade(rec, gold)["correct"])


GRADERS: Dict[str, Callable[[dict, str], bool]] = {"hendrycks": _hendrycks}


def register_grader(name: str, fn: Callable[[dict, str], bool]) -> None:
    """THE per-record `correct` hook: fn(record, gold) -> bool. A second scorer (e.g. Math-Verify, another team) plugs in
    here and is selected with --grader <name>; cap-hit handling is the grader's own decision (record field cap_hit)."""
    if not callable(fn):
        fail(f"grader {name}: not callable")
    GRADERS[name] = fn


def regrade(R: Dict[str, dict], gold: Dict[str, str], ids: Sequence[str], grader: str = "hendrycks") -> Dict[str, dict]:
    """m08_core.regrade (smath_core.regrade: correct = Hendrycks, correct_tasks kept) with `correct` replaced by the
    selected grader's verdict (correct_hendrycks keeps the primary one)."""
    if grader not in GRADERS:
        fail(f"grader {grader!r} not registered ({sorted(GRADERS)})")
    out = {}
    for q in ids:
        r = MC.regrade(R[q], gold[q])
        r["correct_hendrycks"] = r["correct"]
        if grader != "hendrycks":
            r["correct"] = bool(GRADERS[grader](R[q], gold[q]))
        r["grader"] = grader
        out[q] = r
    return out


# ------------------------------------------------------------------------------------------------ report
LABELS32 = dict(edited_on="Astra-edited thinking-on (on stream) @ cap 32,768",
                base_on="base thinking-on (on stream) @ cap 16,384 (NOT re-run at 32k)",
                vstart_on="base thinking-on + v_hard at trace start (exploratory) @ cap 16,384 (NOT re-run at 32k)")


def section32(ids, rows: Dict[str, Dict[str, dict]], on16: Dict[str, dict], nudge_name: str,
              level_of: Dict[str, int], src: Dict[str, str], n_boot: int = 10000) -> dict:
    """m08_core.section with edited_on = the 32k rows (SAND fallback, loop guard, paired CIs, per-level, rates;
    cascaded tokens count the 32k fallback) + the 32k vs 16k comparison of the edited-on row itself. rows["edited_on"]
    = 32k; on16 = the 16k edited-on rows (regraded with the same grader). base_on / vstart_on stay at 16k (labelled)."""
    s = M8.section(ids, rows, nudge_name, level_of, n_boot)
    for k, lab in LABELS32.items():
        s["singles"][k]["label"] = lab
    cont = [q for q in ids if src.get(q) == "cont16k"]
    e32, e16 = rows["edited_on"], on16
    s["edited_on_32k_vs_16k"] = dict(
        all=M8.paired(e32, e16, ids, n_boot),
        on_continued=M8.paired(e32, e16, cont, n_boot) if cont else None,
        n_reused=int(sum(src.get(q) == "reuse16k" for q in ids)), n_continued=len(cont),
        continued=dict(n=len(cont),
                       closed_32k=int(sum(bool(e32[q].get("think_closed")) for q in cont)),
                       stopped_32k=int(sum(e32[q].get("finish_reason") == "stop" for q in cont)),
                       capped_32k=int(sum(bool(e32[q].get("cap_hit")) for q in cont)),
                       correct_32k=int(sum(bool(e32[q]["correct"]) for q in cont)),
                       mean_tokens_32k=float(np.mean([int(e32[q]["n_gen"]) for q in cont])) if cont else None),
        rates_16k=M8.rates(e16, ids), acc_16k=float(np.mean([bool(e16[q]["correct"]) for q in ids])))
    return s


# ------------------------------------------------------------------------------------------------ GPU-h estimate
# Bases (this model, paged35): decode 160-190 tok/s at 10 pinned / long rows (m08_core.RATES steered_paged10, ASSUMED
# from base-on's 187-193 at 11.2 mean rows, loopfix lean); GSM8K edited-on at cap 32,768 (loopfix_08b's stored
# test_lf_astra_on, paged35): of its 84 rows that passed 16,384 tokens, 76 stopped, 8 capped; mean extra tokens beyond
# 16,384: 6,830 (low end); high end: every continued row runs to 32,768 (+16,384). Prefill of each 16k prefix once:
# ASSUMED 2,000-6,000 tok/s (chunked straight-to-pool, batch 1; gpu_check's memfit leg measures it: prefill_tok_s).
GPUH = dict(dec=(160, 190), extra_lo=6830, prefill=(2000, 6000))


def gpu_h(n_cont: int, plen_mean: float = 250.0, rate: Optional[float] = None, prefill_rate: Optional[float] = None) -> dict:
    def h(tok, r):
        return tok / r / 3600.0
    dlo, dhi = (rate, rate) if rate else GPUH["dec"]
    plo, phi = (prefill_rate, prefill_rate) if prefill_rate else GPUH["prefill"]
    pre_tok = n_cont * (CAP16 + plen_mean)
    r = {"cont decode": dict(lo=h(n_cont * GPUH["extra_lo"], dhi), hi=h(n_cont * (CAP32 - CAP16), dlo),
                             basis=f"{n_cont} rows x 6,830 (GSM8K edited-on beyond 16k) .. 16,384 new tokens at "
                                   f"{dlo}-{dhi} tok/s (10 rows)"),
         "cont prefill (each 16k prefix once)": dict(lo=h(pre_tok, phi), hi=h(pre_tok, plo),
                                                     basis=f"{n_cont} x ~{CAP16 + plen_mean:.0f} tokens at {plo}-{phi} tok/s"),
         "gpu_check + smoke": dict(lo=0.15, hi=0.35, basis="parity (3 uncapped rows ~2k prefix + 64 tokens; 4 probes x "
                                   "384 tokens twice); memfit 10 rows x ~33k prefill + 128 steps; smoke 2 x 16.6k prefill "
                                   "+ 256 tokens")}
    for v in r.values():
        v["lo"], v["hi"] = round(v["lo"], 2), round(v["hi"], 2)
    r["total"] = dict(lo=round(sum(v["lo"] for v in r.values()), 2), hi=round(sum(v["hi"] for v in r.values()), 2),
                      basis="sum")
    return r


def canon(o) -> str:
    return K.canon(o)


def chash(o) -> str:
    return K.chash(o)


def dumps(o) -> str:
    return json.dumps(o, sort_keys=True)

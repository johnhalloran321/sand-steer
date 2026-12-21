"""decode_speed rev 19: the 8-bit KV proof of concept (README "8-bit KV"), Qwen3-1.7B, GSM8K TEST (the 300 questions of
the SAND tables), about SAND decoding speed.

A SETTING (it changes outputs beyond fp noise): OFF by default, recorded in the key of everything it writes, its own out
root (OUT/kv8/), never a stage store. mlx_vlm 0.8.0 `_make_cache(.., kv_bits=8, kv_group_size=64,
kv_quant_scheme="uniform")` gives BatchQuantizedKVCache (filter / extend: continuous refill) for every layer but the last
(mlx_vlm's should_quantize_kv_layer keeps the last full-attention layer unquantized).

Arms (one engine pass per arm, keyed RNG and rows exactly as sand_models' refcheck builds them from the stored
branch_compare d_full rows: stream b0 = thinking-off draft, stream nudge = the as|L11:raw/qhard nudged draft, stream on
= thinking-on):
  (1) thinking-on, 8-bit KV, cap 8192 (the SAND tables' matched cap);
  (2) SAND with 8-bit KV in every decode: off + nudge drafts (one pass, shared prefill), the thinking-on fallback is arm
      (1)'s row; scored with sand_models' sm_core.sand_res (d2s, string compare; the cascade accounting: tokens = off +
      nudge + on where fired) -- the exact function that gives the stored bf16 Qwen3-1.7B result.
Compared with the STORED bf16 rows, read-only, seen at the matched cap 8192 with bc_core.cap_rec:
  thinking-on 0.910 = think_steer's test_on rows (the SAND tables' thinking-on, 670,895 tokens);
  SAND 0.8967 = branch_compare's test_d_full triples (b0 / nudge / on) scored with sm_core.sand_res (fire rate 0.1967,
  cap rate 0.0167, 400,780 tokens).
Reproducing BOTH stored numbers exactly is a HARD precondition of every kv8 step (else DS_FAIL, nothing decoded).
Reported: paired accuracy differences with a 95% paired bootstrap CI, cap-hit rate, tok/s, peak footprint, SAND's
token share of thinking-on."""
from __future__ import annotations

import contextlib
import glob
from array import array
import hashlib
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

KV8 = dict(kv_bits=8, kv_group_size=64, kv_quant_scheme="uniform")
ON_CAP = 8192                   # the SAND tables' matched thinking-on cap
STORED_EXPECT = dict(on=0.91, sand=0.8966666666666666)   # the stored bf16 results this PoC compares with
# rev 20 (audit M1): both SAND token accountings of the same stored rows, against the tables' thinking-on tokens
#   live    (sand_res "tokens_par": the paper's headline, \SandTok 1,571/q, \SandTokOverOn 70%)  471,223 = 0.702
#   cascade (sand_res "tokens":     \SandTokCasc 1,336/q, \SandCascOverOn 60%)                     400,780 = 0.597
STORED_TOKENS = dict(tables_on=670895, sand_live=471223, sand_cascade=400780, share_live=0.702, share_cascade=0.597)
PAIR_ON = "gens/test_on.jsonl"   # think_steer's stored thinking-on test rows (under the pair dir)
STREAMS = ("b0", "nudge", "on")


def setting_key(model: str = "qwen3-1.7b", dcode: Optional[str] = None, seed: Optional[int] = None,
                vec: Optional[str] = None) -> dict:
    """Recorded in every kv8 output: the SETTING (never mixed with bf16 rows) + (review MAJOR 4) the stage's decode code
    hash, the seed, the nudge vector sha and the mlx / mlx-vlm versions, so a resume after any change is refused."""
    from importlib.metadata import version
    v = {}
    for pkg in ("mlx", "mlx-vlm"):
        try:
            v[pkg] = version(pkg)
        except Exception:                    # noqa: BLE001
            v[pkg] = None
    # rev 21 (review MINOR 3): no scheme here -- each store's key adds its own scheme and KV_SCHEMES entry
    return dict(setting="kv", model=model, task="gsm8k", split="test", on_cap=ON_CAP, dcode=dcode, seed=seed, vec=vec,
                versions=v)


def key_sha(k: dict) -> str:
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:16]


@contextlib.contextmanager
def kv8_applied(bits: int = 8, group: int = 64):
    """For the duration: every batch cache bc_mlx builds (generate/ar._make_cache, imported inside Engine._prefill) is
    quantized (uniform, `bits`, `group`); Engine._capacity reads the packed keys' slot count (a quantized cache holds a
    (packed, scales, biases) tuple). Restored on exit."""
    import importlib
    AR = importlib.import_module("mlx_vlm.generate.ar")
    import bc_mlx as M
    orig_mc, orig_cap = AR._make_cache, M.Engine._capacity

    def _make_cache(model, left_padding, *a, **kw):
        kw.setdefault("kv_bits", bits)
        kw.setdefault("kv_group_size", group)
        kw.setdefault("kv_quant_scheme", "uniform")
        return orig_mc(model, left_padding, *a, **kw)

    def _capacity(self, caches) -> int:
        k = getattr(caches[0], "keys", None)
        if isinstance(k, tuple):
            return int(k[0].shape[2])
        return orig_cap(self, caches)
    _make_cache._ds_kv8 = (bits, group)
    AR._make_cache, M.Engine._capacity = _make_cache, _capacity
    try:
        yield
    finally:
        AR._make_cache, M.Engine._capacity = orig_mc, orig_cap


# --------------------------------------------------------------------------------------------- stored bf16 (read-only)
SCORE_FIELDS = ("stream", "n_gen", "correct", "pred", "cap_hit", "loop")


def slim(rec: dict) -> dict:
    """Only what the scoring reads (sm_core.sand_res / bc_core.d_reference: n_gen, pred, correct, cap_hit, loop)."""
    return {k: rec.get(k) for k in SCORE_FIELDS}


def stored_bf16(ref_dir: str) -> Dict[str, Dict[str, dict]]:
    """{qid: {stream: record}} of the ONE stored branch_compare test_d_full store (read-only, as sand_models' refcheck
    reads it); the on rows are seen at cap 8192 (bc_core.cap_rec: the SAND tables' matched cap)."""
    import bc_core as B
    fs = sorted(glob.glob(os.path.join(ref_dir, "gens", "test_d_full_*.jsonl")))
    if len(fs) != 1:
        raise RuntimeError(f"DS_FAIL kv8: expected one stored test_d_full store in {ref_dir}/gens, found {len(fs)}")
    out: Dict[str, Dict[str, dict]] = {}
    for line in open(fs[0]):
        r = json.loads(line) if line.strip() else None
        if r and "header" in r:
            out.setdefault("_header_vec", r["header"].get("vec"))
            continue
        if not r:
            continue
        d = {x["stream"]: x for x in r["recs"]}
        if all(s in d for s in STREAMS):
            out[r["id"]] = dict(b0=slim(d["b0"]), nudge=slim(d["nudge"]), on=slim(B.cap_rec(d["on"], ON_CAP)))
    return out


def stored_on(pair_dir: str) -> Dict[str, dict]:
    """{qid: record} of think_steer's stored thinking-on test rows (read-only), seen at cap 8192."""
    import bc_core as B
    out = {}
    for line in open(os.path.join(pair_dir, PAIR_ON)):
        r = json.loads(line) if line.strip() else None
        if r and "correct" in r:
            out[r["id"]] = slim(B.cap_rec(r, ON_CAP))
    return out


def bf16_reference(ref_dir: str, pair_dir: str) -> dict:
    """The stored bf16 per-question results + the HARD precondition: thinking-on and SAND must reproduce the stored
    0.910 / 0.8967 exactly, over the same 300 ids, else DS_FAIL (nothing is decoded)."""
    trip, on = stored_bf16(ref_dir), stored_on(pair_dir)
    hv = trip.pop("_header_vec", None)
    ids = sorted(trip)
    if len(ids) != 300 or sorted(on) != ids:
        raise RuntimeError(f"DS_FAIL kv8 precondition: stored rows cover {len(ids)} d_full / {len(on)} on ids, not the "
                           f"same 300 test questions")
    per = arms(trip, ids)            # thinking-on here = d_full's OWN on stream at 8192 (the matched pair, review M1)
    sm_dfull = summary(per, ids)
    tables = {q: dict(per[q]) for q in ids}
    for q in ids:                    # the SAND tables' thinking-on rows (think_steer test_on): 0.910, also reported
        tables[q].update(on=float(bool(on[q]["correct"])), on_tokens=int(on[q]["n_gen"]), on_cap=bool(on[q].get("cap_hit")))
    sm = summary(tables, ids)
    got = dict(on=sm["on_acc"], sand=sm["sand_acc"])
    bad = {k: (got[k], v) for k, v in STORED_EXPECT.items() if abs(got[k] - v) > 1e-9}
    # rev 20 (audit M1): both token accountings must reproduce too (live is the paper's headline 70%)
    tk = dict(tables_on=sm["on_tokens"], sand_live=sm["sand_tokens_live"], sand_cascade=sm["sand_tokens_cascade"],
              share_live=round(sm["share"]["live / thinking-on (paper 70%)"], 3),
              share_cascade=round(sm["share"]["cascade / thinking-on (paper 60%)"], 3))
    bad.update({k: (tk[k], v) for k, v in STORED_TOKENS.items() if tk[k] != v})
    if bad:
        raise RuntimeError(f"DS_FAIL kv8 precondition: the stored bf16 results do not reproduce {bad} (got, stored)")
    # per: the MATCHED bf16 rows (d_full's b0 / nudge / on: the same streams the 8-bit arms decode) -> the paired
    # comparisons; tables: the SAND tables' thinking-on (think_steer) -> reported next to it
    return dict(ids=ids, per=per, summary=sm, summary_matched=sm_dfull, per_tables=tables, header_vec=hv)


# ------------------------------------------------------------------------------------------------------------ scoring
def arms(rows: Dict[str, Dict[str, dict]], ids: List[str]) -> dict:
    """Per question: thinking-on and SAND (sm_core.sand_res: d2s + the cascade accounting)."""
    import sm_core as SC
    per = {}
    for q in ids:
        r = rows[q]
        s = SC.sand_res(r["b0"], r["nudge"], r["on"])
        per[q] = dict(on=float(bool(r["on"]["correct"])), on_tokens=int(r["on"]["n_gen"]),
                      on_cap=bool(r["on"].get("cap_hit")), sand=float(bool(s["correct"])), sand_tokens=int(s["tokens"]),
                      sand_tokens_live=int(s["tokens_par"]), sand_steps=int(s["steps"]),
                      sand_steps_live=int(s["steps_par"]), sand_fired=bool(s["fired"]), sand_cap=bool(s.get("cap_hit")))
    return per


def summary(per: dict, ids: List[str], tables_on_tokens: int = STORED_TOKENS["tables_on"]) -> dict:
    """rev 20 (audit M1): BOTH accountings (live = sand_res tokens_par, the paper's headline; cascade = tokens) over
    BOTH denominators (the tables' thinking-on tokens, fixed; this run's own on rows), each labelled."""
    on_t = sum(per[q]["on_tokens"] for q in ids)
    sd_c = sum(per[q]["sand_tokens"] for q in ids)
    sd_l = sum(per[q]["sand_tokens_live"] for q in ids)
    return dict(n=len(ids), on_acc=float(np.mean([per[q]["on"] for q in ids])),
                sand_acc=float(np.mean([per[q]["sand"] for q in ids])),
                on_cap_rate=float(np.mean([per[q]["on_cap"] for q in ids])),
                sand_cap_rate=float(np.mean([per[q]["sand_cap"] for q in ids])),
                sand_fire_rate=float(np.mean([per[q]["sand_fired"] for q in ids])),
                on_tokens=int(on_t), sand_tokens=int(sd_c), sand_tokens_cascade=int(sd_c), sand_tokens_live=int(sd_l),
                sand_steps_cascade=int(sum(per[q]["sand_steps"] for q in ids)),
                sand_steps_live=int(sum(per[q]["sand_steps_live"] for q in ids)),
                tables_on_tokens=int(tables_on_tokens),
                share={"live / thinking-on (paper 70%)": sd_l / tables_on_tokens,
                       "cascade / thinking-on (paper 60%)": sd_c / tables_on_tokens,
                       "live / own on rows": sd_l / max(on_t, 1),
                       "cascade / own on rows": sd_c / max(on_t, 1)},
                sand_token_share=sd_c / max(on_t, 1))


def paired_ci(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 0) -> dict:
    """mean(a - b) with a 95% paired item-bootstrap CI (percentile; seed 0, as the stage tables)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                n=len(d), n_boot=n_boot)


def compare(per8: dict, per16: dict, ids: List[str], n_boot: int = 10000) -> dict:
    return dict(on=paired_ci([per8[q]["on"] for q in ids], [per16[q]["on"] for q in ids], n_boot),
                sand=paired_ci([per8[q]["sand"] for q in ids], [per16[q]["sand"] for q in ids], n_boot))


# ------------------------------------------------------------------------------------------------------ resumable I/O
class PassStore:
    """OUT/kv8/<name>.jsonl: a header (the setting key) then one line per finished question; a header for another key
    is refused (never mixed). Own out root only."""

    def __init__(self, path: str, key: dict):
        self.path, self.key, self.done = path, key, {}
        if os.path.exists(path):
            with open(path, "rb") as f:
                data = f.read()
            lines = data.split(b"\n")
            h = json.loads(lines[0]) if lines and lines[0].strip() else {}
            if h.get("header") != key:
                raise RuntimeError(f"DS_FAIL kv8: {path} was written under another key; refusing to mix")
            good = len(lines[0]) + 1
            for i, line in enumerate(lines[1:], 1):
                if not line.strip():
                    good += len(line) + (1 if i < len(lines) - 1 else 0)
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    if i >= len(lines) - 2:          # review MINOR 5: a crash's partial LAST line is dropped
                        with open(path, "r+b") as f:
                            f.truncate(good)
                        break
                    raise RuntimeError(f"DS_FAIL kv8: {path} line {i + 1} is corrupt (not the last line)")
                self.done[r["id"]] = r["recs"]
                good += len(line) + 1
        else:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write(json.dumps(dict(header=key)) + "\n")

    def add(self, qid: str, recs: List[dict]):
        slim = [{k: r.get(k) for k in ("stream", "token_ids", "n_gen", "correct", "pred", "cap_hit", "loop",
                                        "finish_reason", "n_dec", "cpl") if k in r or k in ("stream", "token_ids",
                                                                                           "n_gen", "correct", "pred",
                                                                                           "cap_hit", "loop",
                                                                                           "finish_reason")}
                for r in recs]                     # rev 22: + n_dec / cpl (SAND++'s coupled rows)
        with open(self.path, "a") as f:
            f.write(json.dumps(dict(id=qid, recs=slim)) + "\n")
        self.done[qid] = slim


# ------------------------------------------------------------------------------------------------------------ memory
def kv8_factor(n_layers: int = 28, group: int = 64) -> float:
    """KV bytes of the 8-bit cache relative to bf16: every layer but the last holds 1 B per value + one fp16 scale and
    one fp16 bias per `group` values; the last layer stays bf16 (mlx_vlm's should_quantize_kv_layer)."""
    q = 1.0 + 4.0 / group
    return ((n_layers - 1) * q + 2.0) / (n_layers * 2.0)


def rows_for(S, q: str, which: str, L: int, al: float, split: str = "test", cap: Optional[int] = None):
    """sand_models' refcheck rows (same streams / keyed RNG): b0 = thinking-off draft, nudge = the stored nudge,
    on = thinking-on at the matched cap."""
    import dataclasses
    if which == "on":
        return dataclasses.replace(S.row(q, split, "on", thinking=True, stream="on"), cap=cap or ON_CAP)
    if which == "b0":
        return S.row(q, split, "off", stream="b0")
    return S.row(q, split, "nudge", stream="nudge", resid=(L, al))


def agreement(a: List[int], b: List[int], n: int) -> dict:
    a, b = list(a)[:n], list(b)[:n]
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return dict(first_diff=k, identical=a == b, n=min(len(a), len(b)))


# ================================================================ rev 21 scope (user): SAND as DEPLOYED on GSM8K VAL
# The stored val SAND pick d|d3|contain-eq-100|on8192 (branch_compare summary.md:112: acc 0.913, tokens mean 1,289,
# trigger 0.327), reproduced from the stored val_d_full rows with bc_core.derive_d exactly as branch_compare derives it
# (off = b0, nudge, on seen at 8192 with the pair's loop config; checkpoint views under contain-eq-100; on's numbers).
VAL_PICK = dict(variant="d3", cmp="contain-eq-100", on_cap=8192)
VAL_EXPECT = dict(n=150, correct=137, fired=49, live_mean_round=1289, tokens_live=193416, tokens_cascade=166990)

# KV schemes the arm runner takes (bits, group, quant scheme); "kv4rot" (rotated 4-bit) is reserved, NOT built
KV_SCHEMES = {"bf16": None, "kv8": dict(bits=8, group=64, scheme="uniform"),
              "kv4": dict(bits=4, group=64, scheme="uniform")}      # kv4rot / rot16: below (rev 21 final scope)


def kv_factor(scheme: str, n_layers: int = 28) -> float:
    """KV bytes relative to bf16 under `scheme`: per quantized value bits/8 B + one fp16 scale and one fp16 bias per
    `group` values; bf16 layers 2 B -- kv8 / kv4: the last layer (mlx_vlm's should_quantize_kv_layer); kv4rot: the
    first and last when protected (KV4ROT_PROTECT)."""
    k = KV_SCHEMES[scheme]
    if k is None:
        return 1.0
    if not isinstance(k, dict):
        raise RuntimeError(f"DS_FAIL kv scheme {scheme}: {k}")
    if not k.get("bits"):
        return 1.0
    q = k["bits"] / 8.0 + 4.0 / k["group"]
    if k.get("scheme") == "dqref":
        return 1.0                       # a reference: stores bf16
    n_bf16 = (2 if k.get("protect") else 0) if k.get("scheme") == "rot" else 1
    return ((n_layers - n_bf16) * q + 2.0 * n_bf16) / (n_layers * 2.0)


def kv_applied(scheme: str):
    """The cache context of `scheme`: bf16 -> nothing; kv8 / kv4 -> kv8_applied(bits, group); kv4rot -> refused."""
    k = KV_SCHEMES.get(scheme, "unknown")
    if k is None:
        return contextlib.nullcontext()
    if not isinstance(k, dict):
        raise RuntimeError(f"DS_FAIL kv scheme {scheme}: {k}")
    if k.get("scheme") == "rot":
        return rot_applied(k["bits"], k["group"] or 64, bool(k.get("protect")))
    if k.get("scheme") == "dqref":
        return dqref_applied(k["bits"], k["group"])
    return kv8_applied(k["bits"], k["group"])


def pair_cfg(pair_dir: str) -> dict:
    return json.load(open(os.path.join(pair_dir, "config.json")))


def load_piece(pair_dir: str):
    """The model's token pieces (tokenizer.json of the local HF snapshot; no weights), as branch_compare loads them."""
    import bc_step0 as S0
    return S0.load_piece(pair_cfg(pair_dir)["repos"]["off"])


def d3_result(off: dict, nudge: dict, on: Optional[dict], on_t: Optional[dict], piece, loop: dict, cmp=None) -> dict:
    """One question of SAND as deployed (the stored pick d3 | contain-eq-100 | on 8192):
      drafts off + nudge; no checkpoint event -> off's answer (not fired);
      event at t -> bc_core.derive_d(.., "d3") with the thinking-on row `on` (decoded only for fired questions).
    Accountings: cascade = what deployment decodes (drafts to t / their ends + on only where fired, as d3 uses it);
    live = lockstep (on also runs while the drafts run: + min(len on, t) on not-fired questions, from `on_t` = the on
    row decoded to cap t). Fired questions are identical in both."""
    import bc_core as B
    cmp = cmp or B.parse_cmp(VAL_PICK["cmp"])
    ov, nv = B.rec_view(off, piece, cmp.view_rule), B.rec_view(nudge, piece, cmp.view_rule)
    ev = B.detect([ov, nv], cmp)
    if ev is None:
        t = max(ov.n_gen, nv.n_gen)
        lt = min(int(on_t["n_gen"]), t) if on_t is not None else None
        return dict(correct=bool(ov.correct), fired=False, lookahead=False, cap_hit=bool(ov.cap_hit), t=t,
                    tokens_cascade=ov.n_gen + nv.n_gen, tokens_live=(ov.n_gen + nv.n_gen + lt) if lt is not None else None)
    if on is None:
        raise RuntimeError("DS_FAIL d3: a fired question needs its thinking-on row")
    onr = B.cap_rec(on, VAL_PICK["on_cap"], loop)
    r = B.derive_d(ov, nv, B.rec_view(onr, piece, "any"), B.on_numbers(onr["token_ids"], piece), "d3", cmp)
    return dict(correct=bool(r["correct"]), fired=True, lookahead=bool(r.get("lookahead")), cap_hit=bool(r["cap_hit"]),
                t=int(r["t"]), tokens_cascade=int(r["tokens"]), tokens_live=int(r["tokens"]))


def stored_val(ref_dir: str) -> Dict[str, Dict[str, dict]]:
    """{qid: {b0, nudge, on}} of the ONE stored val_d_full store (read-only; full records: views need token_ids)."""
    fs = sorted(glob.glob(os.path.join(ref_dir, "gens", "val_d_full_*.jsonl")))
    if len(fs) != 1:
        raise RuntimeError(f"DS_FAIL kv: expected one stored val_d_full store in {ref_dir}/gens, found {len(fs)}")
    out = {}
    for line in open(fs[0]):
        r = json.loads(line) if line.strip() else None
        if not r or "header" in r:
            continue
        d = {x["stream"]: x for x in r["recs"]}
        out[r["id"]] = {s: {k: d[s].get(k) for k in ("stream", "token_ids", "n_gen", "correct", "pred", "cap_hit",
                                                     "loop")} for s in STREAMS}
        for s_ in STREAMS:                         # compact token ids (array 'i'): the views only iterate / slice them
            out[r["id"]][s_]["token_ids"] = array("i", out[r["id"]][s_]["token_ids"] or [])
    return out


def stored_val_header_vec(ref_dir: str) -> Optional[str]:
    """rev 21d (audit M1): the stored val_d_full rows' header vector sha (as refcheck reads the test d_full header)."""
    fs = sorted(glob.glob(os.path.join(ref_dir, "gens", "val_d_full_*.jsonl")))
    if len(fs) != 1:
        raise RuntimeError(f"DS_FAIL kv: expected one stored val_d_full store in {ref_dir}/gens, found {len(fs)}")
    with open(fs[0]) as f:
        for line in f:
            r = json.loads(line) if line.strip() else None
            if r and "header" in r:
                return (r["header"] or {}).get("vec")
    return None


def leg_shape(fail_line: int, nmax: int, step: int = 256, min_slots: int = 512):
    """rev 21d (audit M2): the fail_line leg's (rows n <= nmax, allocated slots A, a multiple of 256) chosen JOINTLY:
    among the shapes filling >= 95% of the fail line (n x A <= fail), the MOST rows (production-like concurrency),
    then the fullest; else the fullest shape. Returns (n, A, fill)."""
    cands = []
    for A in range(min_slots, fail_line + 1, step):
        n = min(nmax, fail_line // A)
        if n < 1:
            break
        cands.append((n * A / fail_line, n, A))
    ok = [c for c in cands if c[0] >= 0.95]
    fill, n, A = max(ok, key=lambda c: (c[1], c[0])) if ok else max(cands)
    return n, A, fill


def swap_used_mb() -> Optional[float]:
    """rev 21d (audit S1): macOS `sysctl -n vm.swapusage` "used = X.XXM" (None where unavailable)."""
    import re
    import subprocess
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10).stdout
    except Exception:                    # noqa: BLE001
        return None
    m = re.search(r"used = ([0-9.]+)([MG])", out)
    if not m:
        return None
    return float(m.group(1)) * (1024.0 if m.group(2) == "G" else 1.0)


def ladder_summary(out_dir: str) -> dict:
    """rev 21d (audit S3, CPU): every ladder_<arm>.json joined into one table, each arm paired with sand_base (the
    same engine and order: the noise floor) -- val accuracy diff (95% paired CI over the per-question rows), wall /
    tok/s ratios, both accountings, peaks, swap flags."""
    arms, ids_of = {}, {}
    try:                                # the full stored val id list (block A's 150), for pre-22.1 ladder files
        import hashlib
        full = sorted(stored_val(os.path.join(os.getcwd(), "outputs", "branch_compare", "qwen3-1.7b", "gsm8k")))
        full_ids_sha = hashlib.sha256("\n".join(full).encode()).hexdigest()[:16]
    except Exception:                    # noqa: BLE001
        full_ids_sha = None
    for f in sorted(glob.glob(os.path.join(out_dir, "ladder_*.json"))):
        d = json.load(open(f))
        sha = d.get("ids_sha")
        if sha is None and full_ids_sha is not None and not str(d.get("arm", "")).startswith("sandpp_") and \
                all(a_["summary"].get("n") == 150 for a_ in (d.get("arms") or {}).values()):
            sha = full_ids_sha          # a block-A ladder from before rev 22.1: all 150 stored val ids (inferred)
        for x, a in (d.get("arms") or {}).items():
            arms[f"{d.get('arm')}:{x}"] = a
            ids_of[f"{d.get('arm')}:{x}"] = sha
    base = arms.get("sand_base:bf16")
    pbase = arms.get("sandpp_base:bf16")         # rev 22: speed block B's own same-day baseline
    ctl = arms.get("sandpp_kv8:bf16")            # rev 22.1 (audit S1): block B's memory-matched bf16 control
    octl = arms.get("sand_opt:bf16")             # rev 22.4 phase 2: the SAND-opt x KV arms' control (same root)
    rows = []

    def pair(name, a, refname, ref):
        """rev 22.1 (audit S2): pairs only runs over the SAME id list (ids_sha); otherwise refused, never guessed."""
        if ids_of.get(name) is None or ids_of.get(name) != ids_of.get(refname):
            return dict(refused=f"id lists differ or unrecorded ({ids_of.get(name)} vs {ids_of.get(refname)})")
        dep = a["deployed"]
        pb = {r["id_index"]: r for r in ref["per_question"]}
        pa = {r["id_index"]: r for r in a["per_question"]}
        common = sorted(set(pa) & set(pb))
        return dict(paired_acc=paired_ci([float(pa[i]["correct"]) for i in common],
                                         [float(pb[i]["correct"]) for i in common]),
                    wall_ratio=(dep["wall_s"] / ref["deployed"]["wall_s"]) if ref["deployed"]["wall_s"] else None,
                    tok_s_ratio=(dep["tok_s"] / ref["deployed"]["tok_s"]) if ref["deployed"]["tok_s"] and dep["tok_s"]
                    else None)
    for name, a in arms.items():
        dep = a["deployed"]
        row = dict(arm=name, val_acc=a["summary"]["acc"], wall_s=dep["wall_s"], tok_s=dep["tok_s"],
                   cascade_tok_s=dep.get("cascade_tok_s"), tokens_live=a["summary"]["tokens_live"],
                   tokens_cascade=a["summary"]["tokens_cascade"], peak_footprint_gib=dep["peak_footprint_gib"],
                   rows_mean=dep["rows_mean"], swap_grew=dep.get("swap_grew"), timed_all=dep.get("timed_all"))
        if base is not None and name != "sand_base:bf16":
            row["vs_sand_base"] = pair(name, a, "sand_base:bf16", base)
        if pbase is not None and name.startswith("sandpp_") and name != "sandpp_base:bf16":
            row["vs_sandpp_base"] = pair(name, a, "sandpp_base:bf16", pbase)
        if ctl is not None and name.startswith("sandpp_") and name not in ("sandpp_kv8:bf16", "sandpp_base:bf16"):
            row["vs_bf16_control"] = pair(name, a, "sandpp_kv8:bf16", ctl)      # equal predicted memory
        if octl is not None and name.startswith("sand_opt_"):
            v_ = pair(name, a, "sand_opt:bf16", octl)                           # rev 22.4 phase 2: same engine
            if "paired_acc" in v_:                                              # quality vs SAND-opt (bf16)
                v_["quality_worse"] = bool(v_["paired_acc"]["hi"] < 0)          # the 95% CI lies below zero
            row["vs_sand_opt"] = v_
        rows.append(row)
    return dict(base="sand_base:bf16" if base is not None else None,
                sandpp_base="sandpp_base:bf16" if pbase is not None else None,
                bf16_control="sandpp_kv8:bf16" if ctl is not None else None, rows=rows)


def val_summary(res: Dict[str, dict], ids: List[str]) -> dict:
    n = len(ids)
    lv = [res[q]["tokens_live"] for q in ids]
    return dict(n=n, acc=sum(res[q]["correct"] for q in ids) / n, correct=int(sum(res[q]["correct"] for q in ids)),
                fired=int(sum(res[q]["fired"] for q in ids)), fire_rate=sum(res[q]["fired"] for q in ids) / n,
                cap_rate=sum(res[q]["cap_hit"] for q in ids) / n,
                tokens_cascade=int(sum(res[q]["tokens_cascade"] for q in ids)),
                tokens_live=int(sum(lv)) if all(x is not None for x in lv) else None,
                tokens_mean_cascade=sum(res[q]["tokens_cascade"] for q in ids) / n,
                tokens_mean_live=(sum(lv) / n) if all(x is not None for x in lv) else None)


def val_reference(ref_dir: str, pair_dir: str, piece=None) -> dict:
    """HARD precondition (rev 21 scope): the stored val SAND pick reproduces -- acc 137/150 (0.913), fired 49/150
    (0.327), live tokens mean 1,289 (the summary's) -- and its cascade accounting is derived from the same rows
    (cascade <= live). Else DS_FAIL before anything decodes."""
    piece = piece or load_piece(pair_dir)
    loop = pair_cfg(pair_dir)["loop"]
    rows = stored_val(ref_dir)
    ids = sorted(rows)
    res = {q: d3_result(rows[q]["b0"], rows[q]["nudge"], rows[q]["on"], rows[q]["on"], piece, loop) for q in ids}
    sm = val_summary(res, ids)
    got = dict(n=sm["n"], correct=sm["correct"], fired=sm["fired"], live_mean_round=int(round(sm["tokens_mean_live"])),
               tokens_live=sm["tokens_live"], tokens_cascade=sm["tokens_cascade"])
    bad = {k: (got[k], v) for k, v in VAL_EXPECT.items() if got[k] != v}
    if bad or not sm["tokens_cascade"] <= sm["tokens_live"]:
        raise RuntimeError(f"DS_FAIL kv precondition (val SAND pick): {bad or 'cascade > live'} (got, stored)")
    return dict(ids=ids, res=res, summary=sm, rows=rows, piece=piece, loop=loop,
                header_vec=stored_val_header_vec(ref_dir))


# ======================================================== rev 22.4 phase 1 (user, 2026-12-10): the ALGORITHM 1 ladder
# The paper's Algorithm 1 = bc_core.derive_d "d2s" at on 8192: both drafts (off b0 + the nudge) run to their ends; their
# final prediction STRINGS are compared; equal -> off's answer, else the thinking-on fallback (cap 8192) answers.
# branch_compare summary.md:110 (val, n 150): d|d2s|on8192 acc 0.933, trigger 0.187, tokens mean 1,466 (live).
VAL_PICK_A1 = dict(variant="d2s", on_cap=8192)
VAL_EXPECT_A1 = dict(n=150, correct=140, fired=28, live_mean_round=1466)
A1_SUBDIR = "kv8_a1"                 # its own out root: Block A's OUT/kv8 files and keys are never touched


def a1_fired(off: dict, nudge: dict) -> bool:
    """d2s's event: the two drafts' final prediction strings differ (None never agrees)."""
    return not (off.get("pred") is not None and off.get("pred") == nudge.get("pred"))


def a1_result(off: dict, nudge: dict, on: Optional[dict], on_t: Optional[dict], piece, loop: dict, cmp=None) -> dict:
    """One question of Algorithm 1 (d2s, on 8192), scored by bc_core.derive_d itself. Accountings as d3_result:
    cascade = what deployment decodes (both drafts to their ends + on only where fired); live = lockstep (+ min(len on,
    t) on not-fired questions, from `on_t` = the on row decoded to cap t, t = max(len off, len nudge))."""
    import bc_core as B
    cmp = cmp or B.parse_cmp("contain-eq-100")         # d2s ignores the checkpoint rule (views only)
    ov, nv = B.rec_view(off, piece, cmp.view_rule), B.rec_view(nudge, piece, cmp.view_rule)
    t = max(ov.n_gen, nv.n_gen)
    if not a1_fired(off, nudge):
        src = on_t if on_t is not None else None
        if src is None:
            return dict(correct=bool(ov.correct), fired=False, lookahead=False, cap_hit=bool(ov.cap_hit), t=t,
                        tokens_cascade=ov.n_gen + nv.n_gen, tokens_live=None)
        onr = B.cap_rec(src, VAL_PICK_A1["on_cap"], loop)
        r = B.derive_d(ov, nv, B.rec_view(onr, piece, "any"), B.on_numbers(onr["token_ids"], piece), "d2s", cmp)
        if r["fired"]:
            raise RuntimeError("DS_FAIL a1: derive_d fired where the drafts' strings agree")
        return dict(correct=bool(r["correct"]), fired=False, lookahead=False, cap_hit=bool(r["cap_hit"]), t=t,
                    tokens_cascade=ov.n_gen + nv.n_gen, tokens_live=int(r["tokens"]))
    if on is None:
        raise RuntimeError("DS_FAIL a1: a fired question needs its thinking-on row")
    onr = B.cap_rec(on, VAL_PICK_A1["on_cap"], loop)
    r = B.derive_d(ov, nv, B.rec_view(onr, piece, "any"), B.on_numbers(onr["token_ids"], piece), "d2s", cmp)
    if not r["fired"]:
        raise RuntimeError("DS_FAIL a1: derive_d did not fire where the drafts' strings differ")
    return dict(correct=bool(r["correct"]), fired=True, lookahead=False, cap_hit=bool(r["cap_hit"]), t=int(r["t"]),
                tokens_cascade=int(r["tokens"]), tokens_live=int(r["tokens"]))


def val_reference_a1(ref_dir: str, pair_dir: str, piece=None) -> dict:
    """HARD precondition of the Algorithm 1 ladder: the stored val rows reproduce d|d2s|on8192 of branch_compare
    summary.md:110 -- 140 / 150 correct (0.933), 28 / 150 fired (0.187), live tokens mean 1,466 -- with the cascade
    accounting from the same rows (cascade <= live). Else DS_FAIL before anything loads or decodes."""
    piece = piece or load_piece(pair_dir)
    loop = pair_cfg(pair_dir)["loop"]
    rows = stored_val(ref_dir)
    ids = sorted(rows)
    res = {q: a1_result(rows[q]["b0"], rows[q]["nudge"], rows[q]["on"], rows[q]["on"], piece, loop) for q in ids}
    sm = val_summary(res, ids)
    got = dict(n=sm["n"], correct=sm["correct"], fired=sm["fired"], live_mean_round=int(round(sm["tokens_mean_live"])))
    bad = {k: (got[k], v) for k, v in VAL_EXPECT_A1.items() if got[k] != v}
    if bad or not sm["tokens_cascade"] <= sm["tokens_live"]:
        raise RuntimeError(f"DS_FAIL a1 precondition (Algorithm 1 = d2s on8192, summary.md:110): "
                           f"{bad or 'cascade > live'} (got, stored)")
    return dict(ids=ids, res=res, summary=sm, rows=rows, piece=piece, loop=loop,
                header_vec=stored_val_header_vec(ref_dir))


# ======================================================================= kv4rot: "TurboQuant-lite" (rev 21, user)
# A normalized Walsh-Hadamard rotation H (mx.hadamard_transform, scale 1/sqrt(D): orthonormal, symmetric, H H = I)
# applied to K and V BEFORE 4-bit quantization (mx.quantize affine, group 64), to q at attention time, and the output
# rotated back once per forward:  q K^T = (q H)(K H)^T  and  P V = (P (V H)) H.  The attention itself is mlx_vlm's
# existing quantized SDPA (models/base.py quantized_scaled_dot_product_attention: quantized_matmul for both matmuls) --
# no dequantized buffer, no new kernel. The rotations run in fp32 (cast back to the input dtype). The first and last
# layers stay bf16 by default (KV4ROT_PROTECT), counted in the memory match (kv_factor).
KV4ROT_PROTECT = True
KV_SCHEMES.update({"kv4rot": dict(bits=4, group=64, scheme="rot", protect=KV4ROT_PROTECT),
                   "rot16": dict(bits=None, group=None, scheme="rot", protect=False)})   # rot16: exactness tests only


def had(x):
    """x @ H with the orthonormal Walsh-Hadamard matrix over the last axis, in fp32 (D a power of two)."""
    import mlx.core as mx
    d = int(x.shape[-1])
    return mx.hadamard_transform(x.astype(mx.float32), scale=1.0 / float(np.sqrt(d))).astype(x.dtype)


def _rot_classes():
    import importlib
    C = importlib.import_module("mlx_vlm.models.cache")

    class RotQuantCache(C.BatchQuantizedKVCache):
        _ds_rot = True

        def update_and_fetch(self, keys, values):
            return super().update_and_fetch(had(keys), had(values))

    class RotBf16Cache(C.BatchKVCache):
        _ds_rot = True

        def update_and_fetch(self, keys, values):
            return super().update_and_fetch(had(keys), had(values))
    return C, RotQuantCache, RotBf16Cache


_ROT = {}


@contextlib.contextmanager
def rot_applied(bits: Optional[int] = 4, group: int = 64, protect: bool = True):
    """For the duration: Qwen3 batch caches are rotated (+ 4-bit quantized when `bits`), the first / last layers bf16
    when `protect`; the qwen3 attention's scaled_dot_product_attention rotates q and the output for rotated caches
    (other caches: unchanged); Engine._capacity reads packed keys. Restored on exit."""
    import importlib
    import sys as _sys
    import bc_mlx as M
    AR = importlib.import_module("mlx_vlm.generate.ar")
    importlib.import_module("mlx_vlm.models.qwen3.language")
    QL = _sys.modules["mlx_vlm.models.qwen3.language"]
    if not _ROT:
        _ROT["classes"] = _rot_classes()
    C, RQ, RB = _ROT["classes"]
    orig_mc, orig_cap, orig_sdpa = AR._make_cache, M.Engine._capacity, QL.scaled_dot_product_attention

    def _make_cache(model, left_padding, *a, **kw):
        if hasattr(model, "make_cache"):
            raise RuntimeError("DS_FAIL kv4rot: Qwen3-style models only (the model has its own make_cache)")
        n = len(model.layers)
        out = []
        for i in range(n):
            if protect and i in (0, n - 1):
                out.append(C.BatchKVCache(left_padding))
            elif bits:
                out.append(RQ(left_padding, group_size=group, bits=int(bits)))
            else:
                out.append(RB(left_padding))
        return out

    def _capacity(self, caches) -> int:
        k = getattr(caches[0], "keys", None)
        if isinstance(k, tuple):
            return int(k[0].shape[2])
        return orig_cap(self, caches)

    def sdpa(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None, _orig=orig_sdpa):
        if getattr(cache, "_ds_rot", False):
            return had(_orig(had(queries), keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks))
        return _orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    _make_cache._ds_rot = (bits, group, protect)
    AR._make_cache, M.Engine._capacity, QL.scaled_dot_product_attention = _make_cache, _capacity, sdpa
    try:
        yield
    finally:
        AR._make_cache, M.Engine._capacity, QL.scaled_dot_product_attention = orig_mc, orig_cap, orig_sdpa


# ------------------------------------------------- rev 21 review MAJOR 2: bounded quantized prefill transient
# mlx_vlm's quantized SDPA (models/base.py quantized_scaled_dot_product_attention) materialises the prefill chunk's
# scores (rows x Hq x prefill_step x kL, bf16) plus the where / softmax copies (~3); the bf16 path uses the fused SDPA.
# Compressed schemes therefore prefill in chunks of COMPRESSED_PREFILL_STEP and re-admit at most READMIT_CAP rows per
# _prefill call (the parked loop of bc_mlx.Engine.run ignores admit_rows); the plan counts the remaining transient.
COMPRESSED_PREFILL_STEP = 128
READMIT_CAP = 2


def quant_prefill_gib(n_q_heads: int, prefill_step: int = COMPRESSED_PREFILL_STEP, kl: int = ON_CAP,
                      rows: int = READMIT_CAP, copies: int = 3) -> float:
    return rows * n_q_heads * prefill_step * kl * 2 * copies / 2 ** 30


def cap_prefill(e, k: int = READMIT_CAP, keep=None):
    """Engine instance: one _prefill call prefills at most k distinct prompt prefixes at once; the chunks' caches are
    merged with the caches' own extend (as Engine.run merges admissions). Rows / order kept; keyed RNG -> the same
    draws (tokens equal an uncapped run up to batch-shape noise; CPU-tested). rev 22 (block B review MAJOR 3): specs
    for which keep(spec) is true (SAND++'s fresh proposal rows: CoupledEngine packs its own verify waves) go in ONE
    call, uncapped, so verification batches are the same as bf16's."""
    orig = e._prefill

    def _prefill(specs, _orig=orig, _k=int(k)):
        kept = [s_ for s_ in specs if keep is not None and keep(s_)]
        specs = [s_ for s_ in specs if keep is None or not keep(s_)]
        if kept and not specs:
            return _orig(kept)
        chunks, cur, seen = ([kept] if kept else []), [], set()
        for s_ in specs:
            key = tuple(s_.tokens[:-1])
            if key not in seen and len(seen) >= _k:
                chunks.append(cur)
                cur, seen = [], set()
            seen.add(key)
            cur.append(s_)
        if cur:
            chunks.append(cur)
        e.stats["ds_prefill_chunks"] = e.stats.get("ds_prefill_chunks", 0) + len(chunks)
        if len(chunks) == 1:
            return _orig(specs)
        caches, rows = _orig(chunks[0])
        for ch in chunks[1:]:
            c2, r2 = _orig(ch)
            for j in range(len(caches)):
                caches[j].extend(c2[j])
            del c2
            rows = list(rows) + list(r2)
            e.mx.eval([c.state for c in caches])
        return caches, rows
    e._prefill = _prefill
    return e


# ---------------------------------------------- rev 22: dequantise-then-attend REFERENCES (CPU tests of block B)
# kv8ref / kv4ref: a bf16 cache that stores dequantize(quantize(K / V)) (mx.quantize affine, group 64) on the same layers
# mlx_vlm quantizes (all but the last), attended with the plain SDPA. quantized_matmul == matmul with the dequantized
# operand, so a quantized run and its reference must make the same decisions (accept / reject, tokens).
KV_SCHEMES.update({"kv8ref": dict(bits=8, group=64, scheme="dqref"), "kv4ref": dict(bits=4, group=64, scheme="dqref")})


def _dq(x, bits: int, group: int):
    import mlx.core as mx
    return mx.dequantize(*mx.quantize(x, group_size=group, bits=bits), group_size=group, bits=bits).astype(x.dtype)


@contextlib.contextmanager
def dqref_applied(bits: int, group: int = 64):
    import importlib
    import bc_mlx as M
    AR = importlib.import_module("mlx_vlm.generate.ar")
    C = importlib.import_module("mlx_vlm.models.cache")

    class DQCache(C.BatchKVCache):
        def update_and_fetch(self, keys, values):
            return super().update_and_fetch(_dq(keys, bits, group), _dq(values, bits, group))
    orig_mc = AR._make_cache

    def _make_cache(model, left_padding, *a, **kw):
        if hasattr(model, "make_cache"):
            raise RuntimeError("DS_FAIL dqref: Qwen3-style models only")
        n = len(model.layers)
        return [C.BatchKVCache(left_padding) if i == n - 1 else DQCache(left_padding) for i in range(n)]
    AR._make_cache = _make_cache
    try:
        yield
    finally:
        AR._make_cache = orig_mc

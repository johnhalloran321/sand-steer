"""sand_math500_models core (stage sand_math500_models): model-free pieces of the MATH-500 levels 1-4 TRANSFER test of
SAND for the sand_models small models. No MLX, no model.

PURE TRANSFER (user decision 2026-12-07): for every model that has finished its sand_models GSM8K SAND run (test +
report), the FROZEN GSM8K nudge that sand_models picked on val for that model (val.json `picks.sand`: layer, alpha,
v_hard vector) is applied unchanged on MATH-500. No fitting, no selection, no re-normalisation on MATH.

Test ids: sand_math500's 300 MATH-500 test ids (scripts/sand_math500/ids_seed0.json `test300`, the GSM8K split rule)
restricted to levels 1-4 = 213 ids, in test300 order. Level 5 is never decoded and never reported.

Per question (cascade, as sand_math500): ONE shared prefill decodes thinking-off (stream b0), the plain second
thinking-off sample (stream nudge, v = 0, DART-style draft) and the nudged thinking-off row (stream nudge); ONE separate
thinking-on pass (stream on) covers every question (the reference row and the paired SAND - on comparison need it).
SAND / DART-style / d2e-style are derived on CPU (sand_math500's smath_core: grader, agreement rules, accounting).

Imports (read-only): sand_models' sm_core.py (registry, hashing), sand_math500's smath_core.py (grader, derivation).
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("SMM_REPO", ROOT)          # tests run from the patch tree: the live repo holds the rest
os.environ.setdefault("SANDM_REPO", LIVE)
os.environ.setdefault("SMATH_REPO", LIVE)
for _r in (ROOT, LIVE):
    for _p in ("scripts/sand_models", "scripts/sand_math500", "scripts/branch_compare", "scripts/think",
               "scripts/qwen35_gdn", "src"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sm_core as SMC          # noqa: E402  sand_models registry (scripts/sand_models/sm_core.py)
import smath_core as MC        # noqa: E402  sand_math500 grader / derivation (scripts/sand_math500/smath_core.py)

STAGE = "sand_math500_models"
VERSION = 1
TASK = "math500"

# ---- models: sand_models' small models (sm_core.ORDER, rev 23) incl. the finished Qwen3-0.6B. Granite is BLOCKED there.
MODELS = ("qwen3.5-0.8b", "minicpm5-1b", "gemma-4-e2b", "qwen3.5-2b", "minicpm5-2b", "qwen3-0.6b")

# ---- caps (README "Caps"): sand_math500's Qwen3-1.7B run used thinking-on 16,384 / thinking-off 8,192 (its CAP_OFF).
# rev 2 (decision 2026-12-08, "Run all, Qwen3.5 at 16k"): the Qwen3.5 models get the SAME caps as every other
# model, BELOW their card's recommended 32,768 (sand_models registry `caps`); their card sampling (presence penalty
# included) is unchanged. Every other model's caps dict is byte-identical to rev 1 (its keys are unchanged).
CAP_ON_DEFAULT = 16384
CAP_OFF_DEFAULT = MC.CAP_OFF            # 8192
Q35_CAP_SOURCE = "user decision 2026-12-08: uniform 16k thinking-on cap (below the card's recommended 32,768)"
# rev 3 (sand_models rev 28, decision 2026-12-08): a `qwen3_style` Qwen3.5 entry (qwen3.5-0.8b) runs at
# Qwen3-0.6B's sampling / presence 0, not the card's; its caps here are the stage's uniform 8,192 / 16,384.
Q35_STYLE_CAP_SOURCE = ("Qwen3-style sampling (user decision; not the model card's): uniform caps off 8192 / "
                        "on 16384 like every model")


def caps_for(m: dict) -> dict:
    if m.get("family") == "qwen3.5" and m.get("qwen3_style"):
        if m.get("card_settings") or m.get("caps"):
            fail(f"{m.get('repo')}: qwen3_style excludes card settings / registry caps")
        return dict(off=CAP_OFF_DEFAULT, on=CAP_ON_DEFAULT, source=Q35_STYLE_CAP_SOURCE,
                    settings=m.get("settings_label"))
    if m.get("family") == "qwen3.5":
        if not m.get("card_settings"):
            fail(f"{m.get('repo')}: a Qwen3.5 entry needs card_settings or qwen3_style (no silent fallback)")
        return dict(off=CAP_OFF_DEFAULT, on=CAP_ON_DEFAULT, source=Q35_CAP_SOURCE,
                    card_caps=dict(m.get("caps") or {}))
    c = m.get("caps")
    if c:
        return dict(off=int(c["off"]), on=int(c["on"]), source="sand_models registry `caps` (model card output length)")
    return dict(off=CAP_OFF_DEFAULT, on=CAP_ON_DEFAULT, source="sand_math500 Qwen3-1.7B run (on 16384, off 8192)")


# ---- ids (README "Test ids")
IDS_FILE_REL = "scripts/sand_math500/ids_seed0.json"
IDS_FILE_SHA1 = "5989a0545651eeb69cfcde76f60cc54e265261cb"
LEVELS = (1, 2, 3, 4)
N_IDS = 213
IDS_L14_SHA1 = "2a1a9e3f291c03e6729c219214eaea533a763cbe"      # sha1 of "\n".join(the 213 ids in test300 order)
MATH500_REL = "data/think/math500/test.jsonl"
MATHTR_REL = "data/think/math/train.jsonl"
DATA_SHA1 = dict(MC.DATA_SHA1)          # sand_math500's pinned sha1s (math500, math_train)
N_GC_PROBE = 8                          # gpu_check prompts: the first 8 MATH-TRAIN probe50 problems (never a test id)

# ---- GSM8K completion (sand_models outputs; read only)
SM_OUT = "outputs/sand_models"
SMOKE_ITEMS = 6


class SMMFail(SystemExit):
    pass


class NotReady(Exception):
    """The model's sand_models GSM8K SAND run is not complete (or has no SAND pick): the queue logs SKIP."""


def fail(msg: str):
    raise SMMFail(f"SMM_FAIL {msg}")


def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ids_sha1(ids: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()


def level_ids(test300: Sequence[str], level_of: Dict[str, int], levels: Sequence[int] = LEVELS) -> List[str]:
    """test300 restricted to `levels`, in test300 order (the Qwen3-1.7B headline's id set)."""
    keep = set(int(x) for x in levels)
    return [q for q in test300 if int(level_of[q]) in keep]


def read_levels(math500_path: str) -> Dict[str, int]:
    out = {}
    with open(math500_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["unique_id"])] = int(r["level"])
    return out


# ---- admission order (SPEEDUPS: never in a key). Groups are admitted in list order (bc_mlx.Engine.run).
def pick_order(ids: Sequence[str], level_of: Dict[str, int]) -> List[str]:
    """Shared-prefill pass (no output length known yet): level descending (MATH level is the best a-priori proxy of
    output length), then test300 order. Never by prompt length."""
    pos = {q: i for i, q in enumerate(ids)}
    return sorted(ids, key=lambda q: (-int(level_of.get(q, 0)), pos[q]))


def on_order(ids: Sequence[str], off_len: Dict[str, int], level_of: Dict[str, int]) -> List[str]:
    """Thinking-on pass: by the question's thinking-off length (known from the pick pass before the on pass starts),
    longest first, so rows admitted together have similar expected lengths (one long row never pins the KV budget
    beside short ones, and the 1-row tail is short); ties -> level descending -> test300 order. A question without a
    thinking-off row yet (never in a normal run) sorts by level after the known ones."""
    pos = {q: i for i, q in enumerate(ids)}
    return sorted(ids, key=lambda q: (0 if q in off_len else 1, -int(off_len.get(q, 0)), -int(level_of.get(q, 0)),
                                      pos[q]))


# ---- GSM8K completion + the frozen nudge (sand_models files, read only)
def _markers(qs_dir: str, model: str, step: str) -> Dict[str, float]:
    out = {}
    for p in glob.glob(os.path.join(qs_dir, f"{model}.{step}.*.done")):
        k = os.path.basename(p)[len(f"{model}.{step}."):-len(".done")]
        if k and "." not in k:
            out[k] = os.path.getmtime(p)
    return out


def _count_records(path: str) -> int:
    n = 0
    with open(path) as f:
        f.readline()
        for line in f:
            if line.strip():
                n += 1
    return n


def gsm8k_freeze(sm_out: str, model: str) -> dict:
    """The model's FROZEN GSM8K SAND checkpoint, or NotReady. Requires (sand_models layout, rev 23/24):
      1. queue markers `<model>.test.<k>.done` AND `<model>.report.<k>.done` under one sand_models run key k;
      2. `<model>/gsm8k/sand_models.json` (the report): n_test 300, not smoke, its key.picks == val.json picks, and a
         headline row SAND(<pick>);
      3. val.json picks.sand (the val SAND pick) set; its grid cfg (layer, alpha, vec_sha);
      4. vectors.npz v_hard_L<layer> sha == the cfg's vec_sha == capture.json v_sha;
      5. a stored GSM8K test pick store (gens/test_pick_*.jsonl, not smoke, 300 questions) whose header grid holds the
         SAME cfg: the nudge that ran on GSM8K test is the one frozen here.
    -> dict(cfg=..., vec=np.float32 array, info=...)."""
    qs = os.path.join(sm_out, "queue_state")
    d = os.path.join(sm_out, model, "gsm8k")
    tk, rk = _markers(qs, model, "test"), _markers(qs, model, "report")
    both = sorted(set(tk) & set(rk), key=lambda k: rk[k])
    if not both:
        raise NotReady(f"no sand_models test + report markers under one run key in {qs}")
    k = both[-1]
    rp = os.path.join(d, "sand_models.json")
    vp = os.path.join(d, "val.json")
    cp = os.path.join(d, "capture.json")
    np_ = os.path.join(d, "vectors.npz")
    for p in (rp, vp, cp, np_):
        if not os.path.exists(p):
            raise NotReady(f"{p} missing")
    rep, val, cap = json.load(open(rp)), json.load(open(vp)), json.load(open(cp))
    rk_ = rep.get("key") or {}
    if int(rep.get("n_test", 0)) != 300 or int(rk_.get("n_test", 0)) != 300:
        raise NotReady(f"{rp}: n_test != 300")
    if (rk_.get("val") or {}).get("smoke"):
        raise NotReady(f"{rp}: a smoke report")
    picks = val.get("picks") or {}
    if rk_.get("picks") != picks:
        raise NotReady(f"{rp} picks {rk_.get('picks')} != val.json picks {picks} (report older than the selection)")
    name = picks.get("sand")
    if not name:
        raise NotReady("GSM8K val has NO SAND pick (sand_models select: none beat plain SAND): nothing to transfer")
    cfgs = [g for g in val.get("grid", []) if g.get("name") == name]
    if len(cfgs) != 1 or cfgs[0].get("arm") != "nudge":
        raise NotReady(f"val.json grid has no unique nudge cfg {name}")
    cfg = dict(cfgs[0])
    heads = rep.get("headline") or []
    names = [r.get("name") for r in heads] if isinstance(heads, list) else list(heads)
    if f"SAND({name})" not in names:
        raise NotReady(f"{rp} has no headline row SAND({name})")
    L = int(cfg["layer"])
    z = np.load(np_)
    key = f"v_hard_L{L}"
    if key not in z.files:
        raise NotReady(f"{np_} lacks {key}")
    v = np.asarray(z[key], np.float32)
    if MC.vec_sha(v) != cfg["vec_sha"] or (cap.get("v_sha") or {}).get(str(L)) != cfg["vec_sha"]:
        raise NotReady(f"vector sha {MC.vec_sha(v)} / capture {cap.get('v_sha', {}).get(str(L))} != cfg {cfg['vec_sha']}")
    stores = []
    for sp in sorted(glob.glob(os.path.join(d, "gens", "test_pick_*.jsonl"))):
        with open(sp) as f:
            try:
                h = json.loads(f.readline()).get("header") or {}
            except json.JSONDecodeError:
                continue
        if h.get("split") == "test" and not h.get("smoke") and any(g == cfg for g in (h.get("grid") or [])) and \
                _count_records(sp) >= 300:
            stores.append(dict(path=sp, code=h.get("code"), seed=h.get("seed"), caps=h.get("caps")))
    if not stores:
        raise NotReady(f"no complete GSM8K test pick store holds the cfg {name} (gens/test_pick_*.jsonl)")
    sand_row = [r for r in heads if r.get("name") == f"SAND({name})"][0] if isinstance(heads, list) else {}
    info = dict(sand_models_runkey=k, completed_at=rk[k], report=rp, report_sha256=file_sha256(rp),
                val_sha256=file_sha256(vp), capture_sha256=file_sha256(cp), vectors_sha256=file_sha256(np_),
                gsm8k_test_store=stores[-1], label=picks.get("sand_label"), nudge_pick=picks.get("nudge"),
                gsm8k_sand_acc=sand_row.get("acc"), gsm8k_sand_diff=sand_row.get("diff"))
    return dict(cfg=cfg, vec=v, info=info)


def completed_order(sm_out: str, models: Sequence[str]) -> dict:
    """-> dict(order=[models eligible, earliest GSM8K completion first], skip={model: reason})."""
    ok, skip = [], {}
    for m in models:
        try:
            f = gsm8k_freeze(sm_out, m)
            ok.append((f["info"]["completed_at"], m))
        except NotReady as e:
            skip[m] = str(e)
    return dict(order=[m for _, m in sorted(ok)], skip=skip)


# ---- derivation (sand_math500's rules, unchanged)
def derive(ids: Sequence[str], gold: Dict[str, str], P: Dict[str, Dict[str, dict]], ON: Dict[str, Dict[str, dict]],
           nudge_name: str, n_boot: int = 10000) -> dict:
    """All rows on the level 1-4 ids, regraded with the PRIMARY checker (Hendrycks is_equiv; cap hits wrong).
    P[q] = {"off", "plain", nudge_name}; ON[q] = {"on"}. Each row: acc, diff vs off (paired CI), diff vs on (paired
    CI), tokens (cascade: every decoded token of the rows it uses), steps."""
    off = {q: MC.regrade(P[q]["off"], gold[q]) for q in ids}
    plain = {q: MC.regrade(P[q]["plain"], gold[q]) for q in ids}
    nud = {q: MC.regrade(P[q][nudge_name], gold[q]) for q in ids}
    on = {q: MC.regrade(ON[q]["on"], gold[q]) for q in ids}
    offa = {q: float(off[q]["correct"]) for q in ids}
    ona = {q: float(on[q]["correct"]) for q in ids}
    rows, item = [], {}

    def add(name, res, note, fire=True):
        r = MC.table_row(name, ids, res, offa, n_boot=n_boot)
        a = {q: float(res[q]["correct"]) for q in ids}
        vo = MC.paired(f"{name} - thinking-on", ids, a, ona, n_boot=n_boot)
        r.update(note=note, vs_on=dict(diff=vo["diff"], lo=vo["lo"], hi=vo["hi"], gains=vo["gains"],
                                       losses=vo["losses"]))
        if not fire:
            r["fire_show"] = "n/a"
        rows.append(r)
        return a
    add("thinking-off", {q: MC.single_res(off[q]) for q in ids}, "comparison row", fire=False)
    add("thinking-on", {q: MC.single_res(on[q]) for q in ids}, "reference (every question)", fire=False)
    for rule, lab in (("string", "d2s"), ("equiv", "d2e-style")):
        for dname, D in (("nudge", nud), ("plain", plain)):
            res = {q: MC.sand_res(off[q], D[q], on[q], rule) for q in ids}
            nm = (f"SAND ({lab}, frozen GSM8K nudge {nudge_name})" if dname == "nudge"
                  else f"DART-style ({lab}, plain draft v=0)")
            item[(rule, dname)] = add(nm, res, ("PRIMARY" if rule == "string" else "value-equivalence variant") +
                                      ("; frozen GSM8K val SAND pick" if dname == "nudge" else "; nudge ablation"))
    add(f"nudge alone ({nudge_name})", {q: MC.single_res(nud[q]) for q in ids}, "single pass", fire=False)
    add("plain second off sample alone", {q: MC.single_res(plain[q]) for q in ids}, "single pass", fire=False)
    vs = [MC.paired(f"SAND - DART-style ({lab})", ids, item[(rule, "nudge")], item[(rule, "plain")], n_boot=n_boot)
          for rule, lab in (("string", "d2s"), ("equiv", "d2e-style"))]
    sw = {nm: {q: dict(R[q], correct=bool(R[q]["correct_tasks"])) for q in ids}
          for nm, R in (("off", off), ("plain", plain), ("nudge", nud), ("on", on))}
    sec = {nm: float(np.mean([float(sw[k][q]["correct"]) for q in ids]))
           for nm, k in (("thinking-off", "off"), ("thinking-on", "on"), ("nudge alone", "nudge"),
                         ("plain alone", "plain"))}
    for rule, lab in (("string", "d2s"), ("equiv", "d2e-style")):
        for dname, nm in (("nudge", "SAND"), ("plain", "DART-style")):
            sec[f"{nm} ({lab})"] = float(np.mean([float(MC.sand_res(sw["off"][q], sw[dname][q], sw["on"][q], rule)
                                                         ["correct"]) for q in ids]))
    agree = float(np.mean([float(R[q]["correct"] == R[q]["correct_tasks"]) for R in (off, plain, nud, on) for q in ids]))
    health = dict(on_cap_rate=float(np.mean([bool(on[q]["cap_hit"]) for q in ids])),
                  on_think_closed=float(np.mean([on[q].get("think_closed") is True for q in ids])),
                  off_cap_rate=float(np.mean([bool(off[q]["cap_hit"]) for q in ids])))
    return dict(rows=rows, sand_vs_dart=vs, graders=dict(secondary_tasks_scorer_acc=sec, grader_agreement=agree),
                health=health, recs=(off, plain, nud, on))


# ---- GPU-h (README "GPU-h"; an ESTIMATE, recomputed from gpu_check's measured speeds)
# Qwen3-1.7B MATH-500 levels 1-4 token means (outputs/sand_math500/qwen3-1.7b/cap16384_n300/export/cap16384/
# test_d_full_e2178d148179.jsonl, 213 ids): thinking-off 633.6, nudge 620.3, thinking-on 3955.2.
REF_TOK = dict(off=633.6, draft=620.3, on=3955.2)
# Real-pass / gpu_check speed ratios measured on Qwen3-1.7B (sand_math500): pick pass 150.8 tok/s vs gpu_check off
# 269.5 (48 rows); thinking-on pass 56.0 tok/s (cap 16384, long tail) vs gpu_check on 213.6 (16 rows to 2,048).
DERATE = dict(off=150.8 / 269.5, on=56.0 / 213.6)


GROW_SLOTS = 256              # BatchKVCache / sm_mlx.GROW: allocation grows by 256 slots per row at a time
COVER_MIN = 0.75              # gpu_check memory coverage rule (unchanged): a probe must allocate >= 0.75 of the line


COVER_TARGET = 0.80           # rev 4.5: the plan's PROVABLE lower bound must reach this (margin over COVER_MIN)
PAGED_BS = 32                 # decode_speed ds_paged.DEFAULT_BLOCK (ds_paged.py:45): the paged KV block size


def grow_plan(fail_tr: int, max_rows: int, state_tok: int = 0, n_prompt: int = 64, extra: int = 300,
              slot_rule: str = "aligned", kv_budget: Optional[int] = None, block: int = PAGED_BS,
              pool_tokens: Optional[int] = None) -> dict:
    """The gpu_check growth probe, sized so the allocation the engine RECORDS (RestartMixin's max_alloc_token_rows =
    rows x Engine._capacity at each budget check) is >= COVER_TARGET (0.80) of the fail line by a provable lower bound,
    and never past the line. rev 4.5: the bound follows the allocation rule of the engine that actually runs:

    "aligned"  mlx_vlm BatchKVCache (Qwen3 / MiniCPM baseline, Gemma's growing cache): a row's slots after a prefill of n
               tokens are cap_round(n), then +256 when full (cache.py BatchKVCache.update_and_fetch, step 256).
               Restart only when rows x (slots + state + 256) > F (sm_mlx.RestartMixin, GROW 256). With fill
               256 (s* - 1) - 8 the k never-stopping rows grow, restart-free, to s* = floor((F // k - state) / 256):
               bound k (256 s* + state).
    "q35"      Qwen3.5 (sm_q35._pred_cap, measured): slots after a prefill of n tokens = n + 255, then +256: the
               FIRST wave already records k (fill + 255 + state) = k (256 s* - 9 + state) <= F: that is the bound.
    "paged"    decode_speed's paged KV (ds_paged.PagedKVMixin, Qwen3 under DS_SPEEDUPS=paged): rows store real tokens
               in blocks of `block` (32) tokens; identical prefixes SHARE their full blocks (dedup prefill + filter:
               ds_paged.py PagedView.filter / load_batch), each row owns its blocks from the partial prefix block on
               (copy-on-write, PagedView._begin); _capacity = ceil(pool tokens held / rows) (ds_paged.py
               _capacity), so recorded = rows x ceil(held / rows) >= held. Two caps bind: the projected restart
               rows x (capacity + block) > F (_enforce_budget sets sm_mlx.GROW = block) and the pool relief
               used_blocks + rows > NB (ds_paged _pool_relief), NB = ceil(pool / block), pool = kv_budget + 2 x
               max_rows x block (ds_paged PagedKVMixin.__init__). Rows that would grow past both caps record, at the
               check where a cap first binds, held >= min((NB - k) x block, F - k x block): that is the bound; the rows
               are made long enough (would-be allocation >= bound + 2 k x block) that a cap must bind. The bound holds
               for the INITIAL pool: if the memory guard lowers kv_budget (QG_MEM_SHRINK), PagedKVMixin compacts the
               pool and relief fires earlier (coverage then measures the shrunken pool; gpu_check.json records the
               guard stats, mem_shrinks).
               (rev 4.3's aligned plan under paged: 64 rows recorded 39,424 = 0.704, the rev 4.3 GPU failure.)
    The largest k <= max_rows whose bound is >= COVER_TARGET x F is used (fewest decode steps); ValueError if none."""
    F, R, st, BS = int(fail_tr), int(max_rows), int(state_tok), int(block)
    if slot_rule == "paged":
        if kv_budget is None and pool_tokens is None:
            raise ValueError("paged plan needs kv_budget or pool_tokens")
        pool = int(pool_tokens) if pool_tokens else int(kv_budget) + 2 * R * BS
        NB = -(-pool // BS)
        fill = max(16, int(n_prompt) + 1)
        npr = max(1, min(int(n_prompt), fill - 1))
        shared = (fill - 1) // BS                    # prefix blocks shared by every row: the prefill writes fill - 1
                                                     # tokens; the final column's write copies the partial block
        for k in range(R, 1, -1):
            bound = min((NB - k) * BS, F - k * BS)
            if bound < COVER_TARGET * F:
                continue
            want = bound + 2 * k * BS                # would-be allocation at the end: a cap must bind first
            own = -(-(want // BS - shared) // k) + 1  # blocks per row from the partial prefix block on
            total = (shared + own) * BS + 1
            return dict(rows=k, slot_rule="paged", block=BS, pool_tokens=pool, pool_blocks=NB, guaranteed_alloc=bound,
                        cover=round(bound / F, 4), fill_len=fill, n_prompt=npr, cap=total - npr, total_len=total,
                        first_wave_alloc=(shared + k) * BS, would_be_alloc=(shared + k * own) * BS, fail_tr=F,
                        state_tok=st, ok=bound <= F and bound >= COVER_TARGET * F)
        raise ValueError(f"paged: no row count <= {R} gives a bound >= {COVER_TARGET} of the fail line {F} (pool {pool} "
                         f"tokens = kv_budget + 2 x max_rows x {BS}: the pool, not the fail line, caps the allocation)")
    if slot_rule not in ("aligned", "q35"):
        raise ValueError(f"unknown slot_rule {slot_rule!r}")
    for k in range(R, 0, -1):
        s = (F // k - st) // GROW_SLOTS
        if s < 1:
            continue
        fill = max(16, GROW_SLOTS * (s - 1) - 8)
        if slot_rule == "q35":
            first = k * (fill + 255 + st)
            bound = first                            # recorded at the first wave's budget check
        else:
            first = k * (GROW_SLOTS * max(1, -(-fill // GROW_SLOTS)) + st)
            bound = k * (GROW_SLOTS * s + st)
        if bound >= COVER_TARGET * F:
            npr = max(1, min(int(n_prompt), fill - 1))
            total = GROW_SLOTS * s + int(extra)
            return dict(rows=k, slots=s, guaranteed_alloc=bound, cover=round(bound / F, 4), fill_len=fill,
                        n_prompt=npr, cap=total - npr, total_len=total, first_wave_alloc=first, fail_tr=F,
                        state_tok=st, slot_rule=slot_rule, ok=bound <= F and first <= F)
    raise ValueError(f"no row count <= {R} reaches {COVER_TARGET} of the fail line {F} (state {st})")


def gpu_h(n: int, off_tok_s: float, on_tok_s: float, on_scale: float = 1.0, fixed_h: float = 0.5) -> dict:
    """Hours for the test step (pick pass: off + plain + nudge rows; thinking-on pass) from a model's gpu_check speeds
    (off rows at max_rows, thinking-on rows at on_rows), derated by the Qwen3-1.7B real-pass ratios, + fixed_h for
    gpu_check and smoke. on_scale: the model's thinking-on length relative to Qwen3-1.7B (1 = unknown)."""
    off_t = n * (REF_TOK["off"] + 2 * REF_TOK["draft"]) / max(off_tok_s * DERATE["off"], 1e-9)
    on_t = n * REF_TOK["on"] * on_scale / max(on_tok_s * DERATE["on"], 1e-9)
    return dict(pick_h=round(off_t / 3600, 2), on_h=round(on_t / 3600, 2), fixed_h=fixed_h,
                total_h=round((off_t + on_t) / 3600 + fixed_h, 1))


# ---- report helpers
def f3(x):
    return "" if x is None else f"{x:+.3f}"


HDR = ("| row | n | acc | diff vs off [95% CI] | diff vs on [95% CI] | gains / losses vs off | mean tok | mean steps | "
       "fire | loop / cap | note |\n|---|---|---|---|---|---|---|---|---|---|---|")


def row_md(r: dict) -> str:
    ci = f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    vo = r["vs_on"]
    con = f"{vo['diff']:+.3f} [{vo['lo']:+.3f}, {vo['hi']:+.3f}]"
    st = r.get("steps", {}).get("mean")
    fire = r.get("fire_show", "" if r.get("trigger_rate") is None else f"{r['trigger_rate']:.3f}")
    return (f"| {r['name']} | {r['n']} | {r['acc']:.3f} | {ci} | {con} | {r.get('gains', '')} / {r.get('losses', '')} | "
            f"{r['tokens']['mean']:.0f} | {'' if st is None else f'{st:.0f}'} | {fire} | "
            f"{r['loop_rate']:.3f} / {r['cap_rate']:.3f} | {r.get('note', '')} |")


def canon(obj) -> str:
    return SMC.canon(obj)


def chash(obj, n: int = 12) -> str:
    return SMC.chash(obj, n)


def write_json(path: str, obj) -> None:
    SMC.write_json(path, obj)

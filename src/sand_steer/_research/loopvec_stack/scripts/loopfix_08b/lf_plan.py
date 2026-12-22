"""loopfix_08b rev 4n / 4n.1: per-pass decode plans, the admission preflight and the saturation guard (README_4n1.md).

Why (logs/loopfix_08b_nudge_val.log, rev 4m): nudge_val's grid decodes each val question as ONE 13-row group (12
configs + plain, one shared prefill). bc_mlx.Engine.run admits a fresh group into a NON-empty batch only if
len(adm) + width <= admit_rows (bc_mlx.py:312-315). With fit_f2's admit_rows 2, a 13-row group enters only an EMPTY
batch, so the engine decoded one question at a time and tailed at 1 row (QG_MEM rows 1, ~2 GiB of a ~7.5 GiB fit).
rev 4n.1 (audit S1, USER REQUIREMENT): the thinking-on passes too: fit35 / fit_f2 measured 6.4 GiB mean, 6.95 peak,
1.0-1.6 GiB under the 8.0 memfit line.

Scheduling only. Nothing here enters a store key (pass_spec), the decode key (dcode) or the queue's run key (ARGS):
the rows, their sampling card, caps, seeds and keyed streams are the same; only how many rows share a batch, the KV
budget and when a group joins change (tokens equal up to bf16 batch-shape noise, the research notes' "Numerics"; CPU fp32:
identical).

  plan()     per pass, from the pass's OWN rows (Shape: longest prefill P, longest row n_prompt + cap = L, group width,
             pushed). Three modes:
             cap_bound  (padded; thinking-off caps): the largest R <= PLAN["max_rows"] whose WORST case -- every row at
                        L -- fits the measured memory model (loopfix.MEAS) under PLAN["line_gib"] (7.5 GiB). kv_budget
                        = R x row_tr(L): no park / restart ever (the grid's rows are pushed: unparkable); admit_rows = R
                        (a fresh admission prefills <= 2 distinct prompts at once anyway: ds_speedups.admission_cap(2)).
             on_budget  (4n.1; budget-bound parkable passes = thinking-on at 32,768, paged35 or padded): rows / admit
                        as the profile, the KV budget (fail line) raised to the memory LINE (PLAN["on_line_gib"] 8.0,
                        the memfit pass line) minus PLAN["on_margin_gib"] 0.25. Anchored on the profile's MEASURED peak
                        (memfit_<profile>.json, max over its legs) when present: F = F0 + (line - margin - measured) /
                        bytes-per-token-row (MEAS's slope); else on MEAS itself. Parks manage growth, as at the profile.
             profile    the profile's numbers, unchanged (rev 4m), when no plan applies or the plan is off / outside
                        the memfit_plan envelope.
  check()    the admission preflight: a group must be able to enter a NON-empty batch (width <= admit_rows, width + 1
             <= max_rows, the budget holds width + 1 fresh rows); multi-row groups need the occupancy floor
             (max_rows - width + 1) / max_rows >= PLAN["underfill_frac"]. FATAL when the plan is on; under 4m sizing
             (auto without memfit_plan.json, or --pass-plan off) a loud LF_UNDERFILL warning and decoding continues
             (4n.1, audit S3: the queued chains must keep running).
  planned()  loopfix.chunked() / lf_nudge.pass_grid wrap their decode loop in it: the pass plan builds the engines,
             which carry the saturation monitor (UtilMixin): LF_UTIL lines; LF_UNDERFILL when work is queued while rows
             < 60% of max_rows AND token-rows < 60% of what the MEMORY LINE admits (4n.1: not the plan's own budget);
             at the end, LF_UNDERFILL memory when a parkable pass with queued work peaked > 1.0 GiB under the line.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import time
from typing import Callable, Dict, List, Optional

G = float(2 ** 30)
STATE_TOK = 1590          # Qwen3.5-0.8B: GDN state in KV token-rows (ds_check_q35paged.STATE_TOK; engine d["state_tok"])
GROW = 256                # BatchKVCache growth step / bc_mlx admit_margin
# SPEEDUP knobs (scheduling; README_4n1.md table). line_gib: the cap-bound plans' predicted worst case; on_line_gib /
# on_margin_gib: the budget-bound (thinking-on) plans' target; max_rows: the rows sanity bound; fail_slack: fail line =
# budget + slack (fit_f2's 320,000 - 310,000); chunk_fill: a cap-bound pass's chunk holds >= this many full batches.
# Monitor only: underfill_frac / underfill_window / util_every / under_mem_gib (runtime) / under_plan_gib (static).
PLAN = dict(line_gib=7.5, on_line_gib=8.0, on_margin_gib=0.25, anchor_pad_gib=0.05, max_rows=48, fail_slack=10000, chunk_fill=2,
            underfill_frac=0.6, underfill_window=500, util_every=256, under_mem_gib=1.0, under_plan_gib=0.5,
            spike_line_gib=9.2, spike_margin_gib=0.3, nonmlx_gib=1.3, spike_tau=0.63, mlx_base_gib=1.49,
            paged_wave_gib=1.75, floor_min=0.5)
# rev 4n.2 (memfit_plan padded FAILED 2026-12-14 16:54: mx.get_peak_memory 8.08-8.70 GiB on 4 legs; README_4n2.md):
# the TRANSIENT peak. mx.get_peak_memory = the MLX allocator's exact high-water of ACTIVE bytes; the true footprint at
# that instant is that + the MLX buffer cache + non-MLX memory. Same-instant footprint - MLX ACTIVE in the QG_MEM
# samples GROWS with active memory: top active decile of lean / nudge_fit (5.7+ GiB active) mean 1.11-1.16, max 1.26
# (cache ~0.28 of it); linear in active (~0.45 + 0.06 x active + cache) -> ~1.3 at 8+ GiB. So the gate adds nonmlx_gib
# 1.3 (not a double count: the 0.25 s footprint poll and memguard's 2 s poll simply miss the spike).
# Gate: mlx_peak + nonmlx <= spike_line 9.2 (the check gate) - spike_margin 0.3 = 8.9. floor_min 0.5: the structural
# occupancy floor of multi-row groups (max_rows >= 2 x width - 2: two groups co-resident); the monitor warns below the
# plan's own guaranteed floor.
# Model (padded): mlx_peak = mlx_base 1.49 + (1 + spike_tau) x KV(token-rows filled x 13,500 B). The four padded legs
# with a known fill gave tau 0.47-0.63 (prefill scores do NOT explain it: the at_cap leg's 1 GiB of 32k scores left
# tau 0.51 vs 0.63 for 8.4k prompts): a lazy multi-layer copy of the KV (cache extend at admission merges, filter when
# rows finish). spike_tau is the worst leg's (plan_group_admit, 0.63). Paged: the pool is preallocated (no whole-KV
# copy); its transient is <= 2 re-admitted 32k rows' padded prefill (2 x (0.5 GiB scores + 0.375 GiB KV)) = 1.75.
ON_MODES = ("cap_bound", "on_budget")


def fail(msg):
    raise SystemExit(f"LOOPFIX_FAIL {msg}")


def say(msg):
    print(msg, flush=True)


def cap_round(n: int, step: int = 256) -> int:
    return -(-int(n) // step) * step


def row_tr(L: int, st: int = STATE_TOK) -> int:
    """Worst token-rows of a padded Qwen3.5 row whose prompt + generation is L tokens, as bc_mlx's admission and the
    restart / park projection count it: KV slots <= L + 255 (n + 255 after the prefill, then 256-slot steps), + the
    GDN state, + one growth step / the admission margin, rounded to 256 (= loopfix.padded_glen(L, st))."""
    return cap_round(int(L) + 255 + int(st) + GROW)


def kv_gib_per_tr(kind: str, m: dict) -> float:
    return float(m["kv_paged_b"] if kind == "paged" else m["kv_padded_b"]) / G


def peak_gib(kind: str, rows: int, fail_tr: int, wave_len: int, admit: int, m: dict) -> float:
    """loopfix.fit_peak_gib with the wave term scaled to the pass's longest prefill (wave_len tokens): the KV at the
    fail line (paged: the pool; padded: fail x 13,500 B), rows x per-row state, min(2, admit) prefill waves of
    wave_len tokens (MEAS wave_row is one 32,768-token row), fixed, cache. wave_len 32,768 == fit_peak_gib."""
    R, F = int(rows), int(fail_tr)
    kv = ((F - 1 - 1590 + 2 * R * 32) * m["kv_paged_b"] if kind == "paged" else F * m["kv_padded_b"]) / G
    wave = min(int(m["admit_cap"]), int(admit)) * m["wave_row"] * float(wave_len) / 32768.0
    return float(m["fixed"] + kv + R * m["row"] + wave + m["cache"])


def spike_gib(kind: str, rows: int, fill: int, m: dict, tau: Optional[float] = None) -> float:
    """rev 4n.2: the predicted TRANSIENT footprint (GiB) = predicted MLX peak + nonmlx. padded: `fill` = the token-rows
    the batch can hold (cap-bound: the budget; parkable: the fail line); paged: the pool sized from fail line `fill`."""
    tau = float(PLAN["spike_tau"] if tau is None else tau)
    if kind == "paged":
        pool = (int(fill) - 1 - 1590 + 2 * int(rows) * 32) * m["kv_paged_b"] / G
        mlx = PLAN["mlx_base_gib"] + pool + PLAN["paged_wave_gib"]
    else:
        mlx = PLAN["mlx_base_gib"] + (1.0 + tau) * int(fill) * m["kv_padded_b"] / G
    return float(mlx + PLAN["nonmlx_gib"])


def spike_fill(kind: str, rows: int, m: dict, tau: Optional[float] = None) -> int:
    """The largest fill (token-rows, floored to 1,000) whose spike_gib <= spike_line - spike_margin."""
    cap = PLAN["spike_line_gib"] - PLAN["spike_margin_gib"]
    lo, hi = 0, 2_000_000
    while hi - lo > 1000:
        mid = (lo + hi) // 2
        if spike_gib(kind, rows, mid, m, tau) <= cap:
            lo = mid
        else:
            hi = mid
    return int(lo // 1000 * 1000)


def fail_at(kind: str, rows: int, admit: int, wave_len: int, line: float, m: dict, F0: int = 0,
            meas: Optional[float] = None) -> int:
    """The largest fail line (token-rows, floored to 1,000) whose peak is <= line: anchored on a MEASURED peak `meas`
    at fail line F0 (+ MEAS's KV slope per token-row), else on MEAS's own prediction."""
    k = kv_gib_per_tr(kind, m)
    if meas is not None:
        return int((F0 + (float(line) - float(meas)) / k) // 1000 * 1000)
    base = peak_gib(kind, rows, 0, wave_len, admit, m)        # padded: the peak with no KV
    if kind == "paged":
        base = peak_gib(kind, rows, 1 + 1590 - 2 * int(rows) * 32, wave_len, admit, m)
        return int(max(0.0, (float(line) - base) / k + 1 + 1590 - 2 * int(rows) * 32) // 1000 * 1000)
    return int(max(0.0, (float(line) - base) / k) // 1000 * 1000)


@dataclasses.dataclass(frozen=True)
class Shape:
    P: int            # longest prefill (len(tokens))
    L: int            # longest row: n_prompt + cap
    cap: int
    width: int        # most decoding rows in one group
    pushed: bool
    groups: int = 0


def shape_of(groups) -> Shape:
    dec = [[s for s in g if getattr(s, "pre", None) is None] for g in groups]
    rows = [s for g in dec for s in g]
    if not rows:
        return Shape(0, 0, 0, 0, False, len(groups))
    return Shape(P=max(len(s.tokens) for s in rows), L=max(int(s.n_prompt) + int(s.cap) for s in rows),
                 cap=max(int(s.cap) for s in rows), width=max(len(g) for g in dec),
                 pushed=any(s.push is not None for s in rows), groups=len(groups))


def profile_of(dec: dict, narrow: bool = False, on_rows: Optional[int] = None) -> dict:
    """The engine numbers run_pass uses for a pass (sand_models St.run_pass: narrow passes take min(on_rows, max_rows)
    rows and min(that, admit_rows) admission)."""
    p = {k: int(dec[k]) for k in ("max_rows", "admit_rows", "kv_budget", "kv_fail_token_rows")}
    if narrow:
        nr = min(int(on_rows if on_rows is not None else p["max_rows"]), p["max_rows"])
        p.update(max_rows=nr, admit_rows=min(nr, p["admit_rows"]))
    return p


def plan(prof: dict, kind: str, sh: Shape, m: dict, mode: str = "on", line: Optional[float] = None,
         max_rows: Optional[int] = None, st: int = STATE_TOK, meas: Optional[float] = None,
         on_line: Optional[float] = None, on_margin: Optional[float] = None, tau: Optional[float] = None) -> dict:
    line = float(PLAN["line_gib"] if line is None else line)
    on_line = float(PLAN["on_line_gib"] if on_line is None else on_line)
    on_margin = float(PLAN["on_margin_gib"] if on_margin is None else on_margin)
    R0, A0, B0, F0 = (int(prof[k]) for k in ("max_rows", "admit_rows", "kv_budget", "kv_fail_token_rows"))
    rt = row_tr(sh.L, st)
    k = kv_gib_per_tr(kind, m)
    pred0 = peak_gib(kind, R0, F0, sh.L, A0, m)
    out = dict(mode="profile", kind=kind, max_rows=R0, admit_rows=A0, kv_budget=B0, kv_fail_token_rows=F0, row_tr=rt,
               line_gib=line, on_line_gib=on_line, on_margin_gib=on_margin, meas_gib=meas,
               profile=dict(max_rows=R0, admit_rows=A0, kv_budget=B0, kv_fail_token_rows=F0),
               pred_gib=round(pred0, 3), expected_gib=round(meas if meas is not None else pred0, 3),
               line_tr=fail_at(kind, R0, A0, sh.L, on_line, m, F0, meas), why="",
               spike_gib=round(spike_gib(kind, R0, F0, m, tau), 3), spike_tau=tau,
               spike_cap_gib=PLAN["spike_line_gib"] - PLAN["spike_margin_gib"])
    if mode != "on":
        out["why"] = f"--pass-plan {mode}"
        return out
    if sh.width <= 0:
        out["why"] = "no rows"
        return out
    if kind == "padded":
        best = None
        for R in range(1, int(max_rows or PLAN["max_rows"]) + 1):
            B = R * rt
            F = B + int(PLAN["fail_slack"])
            pk = peak_gib("padded", R, F, sh.P, R, m)  # cap-bound: no re-admission; fresh waves of <= 2 prompts of P
            if pk > line or spike_gib("padded", R, B, m, tau) > out["spike_cap_gib"]:
                break                                   # monotone in R (4n.2: and the transient spike)
            best = (R, B, F, pk)
        if best is not None and best[0] > R0 and floor(dict(max_rows=best[0]), sh.width) < PLAN["floor_min"]:
            out.update(fallback=True, why=f"cap-bound {best[0]} rows cannot hold width-{sh.width} groups at floor >= "
                                          f"{PLAN['floor_min']} under the memory gates: profile (4m sizing)")
            return out
        if best is not None and best[0] > R0:
            R, B, F, pk = best
            out.update(mode="cap_bound", max_rows=R, admit_rows=R, kv_budget=B, kv_fail_token_rows=F,
                       pred_gib=round(pk, 3), expected_gib=round(pk, 3), spike_gib=round(spike_gib("padded", R, B, m, tau), 3),
                       line_tr=fail_at("padded", R, R, sh.P, on_line, m),
                       why=f"{R} rows x {rt} token-rows (every row at L {sh.L}) = {B} <= {line} GiB predicted {pk:.2f}")
            return out
    if sh.pushed:
        out["why"] = "budget-bound pushed rows (restarts, not parks): profile"
        return out
    # rev 4n.1 on_budget: the budget-bound parkable pass's fail line up to the memory line
    F1 = fail_at(kind, R0, A0, sh.L, on_line - on_margin, m, F0, meas)
    Fs = spike_fill(kind, R0, m, tau)                   # rev 4n.2: the transient spike bounds it too
    bound = "spike" if Fs < F1 else "footprint"
    F1 = min(F1, Fs)
    if F1 == F0:
        out["why"] = f"budget-bound: the profile is exactly at the {bound} line"
        return out
    if F1 < F0:                                         # rev 4n.2: the profile itself breaks the transient gate
        bound += " (LOWERED below the profile)"
    B1 = F1 - (F0 - B0)
    exp = (meas + (F1 - F0) * k) if meas is not None else peak_gib(kind, R0, F1, sh.L, A0, m)
    out.update(mode="on_budget", kv_budget=B1, kv_fail_token_rows=F1, pred_gib=round(peak_gib(kind, R0, F1, sh.L, A0, m), 3),
               expected_gib=round(exp, 3), line_tr=fail_at(kind, R0, A0, sh.L, on_line, m, F0, meas),
               spike_gib=round(spike_gib(kind, R0, F1, m, tau), 3),
               why=f"budget {B0} -> {B1} (fail {F0} -> {F1}, {bound}-bound): expected {exp:.2f} GiB = "
                   f"{'measured ' + format(meas, '.2f') if meas is not None else 'MEAS'} + KV slope, line {on_line} - "
                   f"margin {on_margin}")
    return out


def floor(p: dict, width: int) -> float:
    R = max(1, int(p["max_rows"]))
    return 1.0 if width <= 1 else max(0, R - int(width) + 1) / R


def check(p: dict, sh: Shape, st: int = STATE_TOK) -> List[str]:
    """[] = every group of this pass can be admitted into a NON-empty batch and the occupancy floor holds."""
    w = int(sh.width)
    if w <= 0:
        return []
    R, A, B = int(p["max_rows"]), int(p["admit_rows"]), int(p["kv_budget"])
    out = []
    if w > A:
        out.append(f"group width {w} > admit_rows {A}: bc_mlx admits such a group only into an EMPTY batch "
                   f"(one group at a time)")
    if w + 1 > R:
        out.append(f"group width {w} + 1 > max_rows {R}: a group never shares the batch")
    g0 = cap_round(int(sh.P) + 255 + int(st) + GROW)         # glen of a fresh live row (post-prefill capacity + margin)
    if (w + 1) * g0 > B:
        out.append(f"kv_budget {B} < (width {w} + 1) x {g0} token-rows: a group never joins a live row")
    fmin = PLAN["floor_min"]
    if w > 1 and floor(p, w) < fmin:
        out.append(f"occupancy floor (max_rows {R} - width {w} + 1) / {R} = {floor(p, w):.2f} < {fmin}")
    if p["mode"] == "cap_bound" and p["pred_gib"] > p["line_gib"] + 1e-9:
        out.append(f"predicted {p['pred_gib']} GiB > the plan line {p['line_gib']} GiB")
    if p["mode"] == "on_budget" and p["expected_gib"] > p["on_line_gib"] + 1e-9:
        out.append(f"expected {p['expected_gib']} GiB > the memory line {p['on_line_gib']} GiB")
    if p["mode"] in ON_MODES and p.get("spike_gib", 0) > p.get("spike_cap_gib", 1e9) + 1e-9:
        out.append(f"transient spike {p['spike_gib']} GiB > {p['spike_cap_gib']} (check gate - margin)")
    return out


def mem_warn(p: dict, sh: Shape) -> Optional[str]:
    """4n.1 (audit S1b): a parkable (budget-bound) pass whose plan's expected peak stays > under_plan_gib (0.5 GiB,
    twice the on_budget margin) under the memory line: the rev 4m fit35 / fit_f2 profiles (1.0 / 1.08 GiB under)."""
    if p["mode"] == "cap_bound" or sh.pushed or sh.width <= 0:
        return None
    gap = float(p["on_line_gib"]) - float(p["expected_gib"])
    sgap = float(p.get("spike_cap_gib", 1e9)) - float(p.get("spike_gib", 0.0))      # rev 4n.2: the transient bound
    if gap > PLAN["under_plan_gib"] and sgap > PLAN["under_plan_gib"]:
        return (f"expected peak {p['expected_gib']} GiB ({'measured' if p.get('meas_gib') is not None else 'MEAS'}) is "
                f"{gap:.2f} GiB under the {p['on_line_gib']} GiB line and the transient {p.get('spike_gib')} GiB is "
                f"{sgap:.2f} under {p.get('spike_cap_gib')} at budget {p['kv_budget']} (plan {p['mode']}): the profile "
                f"does not saturate memory")
    return None


def chunk_for(p: dict, sh: Shape, chunk: int) -> int:
    """Questions per resumable chunk. Cap-bound plans: >= PLAN["chunk_fill"] full batches of groups (run_pass drains
    its batch at the end of every chunk; stores are per question, so the chunk size changes no row). Other plans:
    --chunk unchanged (rev 4m)."""
    if p.get("mode") != "cap_bound":
        return max(1, int(chunk))
    return max(1, int(chunk), int(math.ceil(PLAN["chunk_fill"] * int(p["max_rows"]) / max(1, int(sh.width)))))


def line(p: dict, label: str, sh: Shape, chunk: Optional[int] = None) -> str:
    pr = p["profile"]
    return (f"LF_PLAN {label} mode {p['mode']} kind {p['kind']} rows {p['max_rows']} (profile {pr['max_rows']}) admit "
            f"{p['admit_rows']} (profile {pr['admit_rows']}) budget {p['kv_budget']} (profile {pr['kv_budget']}) fail "
            f"{p['kv_fail_token_rows']} row_tr {p['row_tr']} P {sh.P} L {sh.L} width {sh.width} pushed {sh.pushed} "
            f"floor {floor(p, sh.width):.2f} pred_gib {p['pred_gib']} expected_gib {p['expected_gib']} spike_gib "
            f"{p.get('spike_gib')} line "
            f"{p['line_gib'] if p['mode'] == 'cap_bound' else p['on_line_gib']}"
            + (f" chunk {chunk}" if chunk is not None else "") + (f" ({p['why']})" if p.get("why") else ""))


# ------------------------------------------------------------------------------------------------ gate (--pass-plan)
GATE_FILE = "memfit_plan.json"
_GATE: Dict[str, object] = {}


def gate_path(a, name: str, task: str) -> str:
    return os.path.join(a.out_root, name, task, GATE_FILE)


def gate(S, a, task: str) -> Dict[str, dict]:
    """--pass-plan auto: the MAIN out-root's memfit_plan.json (step memfit_plan, GPU), under the CURRENT decode key ->
    {kind: envelope} for every engine kind ("padded" / "paged") whose legs passed; envelope = {points: [[rows, fail],
    ...] (the tested legs), line_gib, on_line_gib, on_margin_gib (what the legs were planned at)}. Loud once."""
    key = (a.out_root, S.name, S.dcode)
    if key in _GATE:
        return _GATE[key]
    p = gate_path(a, S.name, task)
    envs, why = {}, None
    if not os.path.exists(p):
        why = f"no {p}"
    else:
        try:
            with open(p) as fh:
                d = json.load(fh)
        except Exception as ex:                        # noqa: BLE001
            d = dict(key={}, unreadable=f"{type(ex).__name__}")
        if d.get("unreadable"):
            why = f"{p} unreadable ({d['unreadable']})"
        elif (d.get("key") or {}).get("dcode") != S.dcode:
            why = f"{p} was written under decode key {(d.get('key') or {}).get('dcode')} != {S.dcode}"
        else:
            kinds = d.get("kinds") if isinstance(d, dict) else None
            for kd, sec in (kinds.items() if isinstance(kinds, dict) else []):
                if isinstance(sec, dict) and sec.get("ok") is True and isinstance(sec.get("envelope"), dict) \
                        and sec["envelope"].get("points"):
                    envs[kd] = dict(sec["envelope"])
            if not envs:
                why = f"{p}: no engine kind passed"
    if envs:
        say(f"LOOPFIX_PLAN_GATE ok kinds {sorted(envs)} " + json.dumps(envs))
    _GATE[key] = envs
    _GATE[key + ("why",)] = why or "no passed section for this engine kind"
    return envs


def refresh_gate(S, a) -> None:
    """rev 4n.3: forget this process's cached gate reading (and its once-only warnings), so the next resolve re-reads
    memfit_plan.json."""
    k0 = (a.out_root, S.name, S.dcode)
    _GATE.pop(k0, None)
    _GATE.pop(k0 + ("why",), None)                      # the once-only "warned" keys stay: no per-chunk repeats


def resolve(S, a, task: str, kind: str = "padded") -> tuple:
    """-> ("on" | "off", envelope or None) for a pass on engine `kind`."""
    want = getattr(a, "pass_plan", "auto")
    if want in ("on", "off"):
        return want, None
    env = gate(S, a, task).get(kind)
    if not env:
        wk = (a.out_root, S.name, S.dcode, "warned", kind)
        if wk not in _GATE:                             # loud once per engine kind this process actually uses
            _GATE[wk] = True
            say(f"LF_UNDERFILL plan_gate {kind}: {_GATE.get((a.out_root, S.name, S.dcode, 'why'))} -> {kind} passes "
                f"decode at the rev 4m profile (NOT memory-saturated; decoding continues). Run --step memfit_plan "
                f"(README_4n1.md)")
    return ("on", env) if env else ("off", None)


def within(p: dict, env: Optional[dict]) -> bool:
    """A planned pass is covered iff ONE tested leg had at least its rows AND at least its fail line."""
    return env is None or any(int(p["max_rows"]) <= int(r) and int(p["kv_fail_token_rows"]) <= int(f)
                              for r, f in env["points"])


def line_for(a, env: Optional[dict], name: str = "line_gib") -> float:
    """--plan-line-gib / --plan-on-line-gib if given; else, under auto with a passed gate, the line memfit_plan planned
    its legs at (so a memfit_plan re-run at a lower line moves every pass with it); else PLAN's."""
    v = getattr(a, "plan_" + name, None)
    if v is not None:
        return float(v)
    if env is not None and env.get(name) is not None:
        return float(env[name])
    return float(PLAN[name])


def pass_plan(S, a, sh: Shape, prof: dict, kind: str, m: dict, task: str, st: int = STATE_TOK,
              meas: Optional[float] = None) -> dict:
    mode, env = resolve(S, a, task, kind)
    tau = line_for(a, env, "spike_tau")
    p = plan(prof, kind, sh, m, mode=mode, line=line_for(a, env), st=st, meas=meas,
             on_line=line_for(a, env, "on_line_gib"), tau=tau)
    if p["mode"] in ON_MODES and not within(p, env):
        q = plan(prof, kind, sh, m, mode="off", st=st, meas=meas, line=line_for(a, env),
                 on_line=line_for(a, env, "on_line_gib"), tau=tau)
        q["why"] = (f"outside the memfit_plan envelope {env} (rows {p['max_rows']}, fail {p['kv_fail_token_rows']}): "
                    f"profile")
        p = q
    p["resolved"] = mode
    return p


# ------------------------------------------------------------------------------------------------ the monitor
class UtilMixin:
    """Saturation monitor (no scheduling change): LF_UTIL lines, LF_UNDERFILL warnings, LF_UTIL_SUMMARY; counts groups
    admitted into a NON-empty batch (stats lf_nonempty_admits)."""

    def run(self, groups, controller=None, on_group_done=None):
        L = self._lf
        L.update(total={g[0].group: sum(1 for s in g if getattr(s, "pre", None) is None) for g in groups if g},
                 seen=set(), done=set(), under=0, warned=False, dt=int(self.stats.get("decode_tokens", 0)))

        def done(gid, recs, events):
            L["done"].add(gid)
            if on_group_done is not None:
                on_group_done(gid, recs, events)
        try:
            return super().run(groups, controller=controller, on_group_done=done)
        finally:
            self._lf_summary()

    def _enforce_budget(self, caches, live, controller):
        caches, live = super()._enforce_budget(caches, live, controller)
        try:
            self._lf_tick(caches, live)
        except Exception as ex:                        # noqa: BLE001  (monitoring never stops a decode)
            if not self._lf.get("err"):
                self._lf["err"] = 1
                self._lf["log"](f"LF_UTIL_ERROR {self._lf['label']} {type(ex).__name__}: {str(ex)[:160]}")
        return caches, live

    def _lf_queued(self):
        L = self._lf
        g = [k for k in L["total"] if k not in L["seen"] and k not in L["done"]]
        parked = sum(len(pg) for pg in (getattr(self, "parked", None) or []))
        return len(g), sum(L["total"][k] for k in g) + parked, parked

    def _lf_tick(self, caches, live):
        L, st = self._lf, self.stats
        gids = {r.spec.group for r in live}
        new = gids - L["seen"]
        if new:
            if any(r.spec.group not in new for r in live):
                st["lf_nonempty_admits"] = st.get("lf_nonempty_admits", 0) + len(new)
            L["seen"] |= new
        dt = int(st.get("decode_tokens", 0))
        rows = dt - L["dt"]
        if rows <= 0:                                  # an admission tick: no decode step since the last one
            return
        L["dt"] = dt
        R, B = max(1, int(self.max_rows)), max(1, int(self.kv_budget))
        LT = max(1, int(L["plan"].get("line_tr") or B))   # 4n.1: token-rows the MEMORY LINE admits, not the budget
        tr = len(live) * self._capacity(caches) if (caches is not None and live) else 0
        qg, qrows, parked = self._lf_queued()
        st["lf_occ_steps"] = st.get("lf_occ_steps", 0) + 1
        st["lf_occ_rows"] = st.get("lf_occ_rows", 0) + rows
        if qrows > 0:
            st["lf_queued_steps"] = st.get("lf_queued_steps", 0) + 1
        frac = L["frac"]
        fl = L["plan"].get("floor_guarantee")
        if fl is not None:                              # 4n.2: below what the plan guarantees (minus 0.05)
            frac = min(frac, float(fl) - 0.05)
        if qrows > 0 and rows < frac * R and tr < frac * LT:
            L["under"] += 1
            st["lf_under_steps"] = st.get("lf_under_steps", 0) + 1
            if L["under"] >= L["window"] and not L["warned"]:
                L["warned"] = True
                st["lf_underfill_warnings"] = st.get("lf_underfill_warnings", 0) + 1
                L["log"](f"LF_UNDERFILL {L['label']} rows {rows}/{R} ({rows / R:.0%}) and token_rows {tr} = "
                         f"{tr / LT:.0%} of the {LT} the memory line admits (budget {B}) for {L['under']} decode steps while {qg} groups / {qrows} rows wait "
                         f"(plan {L['plan']['mode']}, admit {self.admit_rows}): the batch is NOT saturated "
                         f"(an admission / sizing problem, not memory; decoding continues)")
        else:
            L["under"], L["warned"] = 0, False
        if int(st.get("steps", 0)) % L["every"] == 0:
            a_gib = c_gib = None
            try:
                import sm_memguard as MG
                a_gib, c_gib = MG.mlx_mem_gib(self.mx)
            except Exception:                          # noqa: BLE001
                pass
            mem = "na" if a_gib is None else f"{a_gib + c_gib:.2f}"
            L["log"](f"LF_UTIL {L['label']} step {st.get('steps', 0)} rows {rows}/{R} ({rows / R:.0%}) token_rows "
                     f"{tr}/{B} ({tr / B:.0%}; line {LT}) mlx_gib {mem} footprint_max_gib {st.get('footprint_max_gib', 'na')} "
                     f"fit_gib {L['plan']['pred_gib']} queued {qg} groups / {qrows} rows (parked {parked}) plan "
                     f"{L['plan']['mode']}")

    def _lf_summary(self):
        L, st = self._lf, self.stats
        n = int(st.get("lf_occ_steps", 0))
        R = max(1, int(self.max_rows))
        mean = st.get("lf_occ_rows", 0) / n if n else 0.0
        pl = L["plan"]
        fp = float(st.get("footprint_max_gib") or 0.0)
        mx_ = float(st.get("mlx_active_max_gib") or 0.0) + float(st.get("mlx_cache_max_gib") or 0.0)
        mem = max(fp, mx_)
        L["log"](f"LF_UTIL_SUMMARY {L['label']} decode_steps {n} mean_rows {mean:.1f}/{R} ({mean / R:.0%}) "
                 f"nonempty_admits {st.get('lf_nonempty_admits', 0)} under_steps {st.get('lf_under_steps', 0)} "
                 f"underfill_warnings {st.get('lf_underfill_warnings', 0)} plan {pl['mode']} rows "
                 f"{self.max_rows} admit {self.admit_rows} budget {self.kv_budget} mem_max_gib "
                 f"{mem:.2f} line {pl.get('on_line_gib')}")
        # 4n.1 (audit S1b): a PARKABLE pass that had work queued for a window and never came within under_mem_gib of
        # the memory line is under-sized (the budget, not memory, bound it). Cap-bound plans are worst-case-sized
        # (pushed rows cannot park): exempt, by design (README_4n1.md).
        if (pl.get("mode") != "cap_bound" and mem > 0 and pl.get("on_line_gib") is not None and
                float(pl.get("spike_cap_gib", 1e9)) - float(pl.get("spike_gib", 0.0)) > PLAN["under_plan_gib"] and
                st.get("lf_queued_steps", 0) >= L["window"] and mem < float(pl["on_line_gib"]) - PLAN["under_mem_gib"]):
            st["lf_underfill_warnings"] = st.get("lf_underfill_warnings", 0) + 1
            L["log"](f"LF_UNDERFILL memory {L['label']}: peak {mem:.2f} GiB < line {pl['on_line_gib']} - "
                     f"{PLAN['under_mem_gib']} with work queued for {st.get('lf_queued_steps', 0)} decode steps (plan "
                     f"{pl['mode']}, budget {self.kv_budget}): the batch never saturated memory")


def attach(e, p: dict, label: str, log=None, frac=None, window=None, every=None):
    """The monitor on an engine instance (its class swapped for a subclass; nothing else changes)."""
    cls = type(e)
    if not getattr(cls, "_lf_util", False):
        e.__class__ = type("LFUtil" + cls.__name__, (UtilMixin, cls), dict(_lf_util=True))
    e._lf = dict(plan=p, label=label, log=log or say, total={}, seen=set(), done=set(), under=0, warned=False, dt=0,
                 frac=float(PLAN["underfill_frac"] if frac is None else frac),
                 window=int(PLAN["underfill_window"] if window is None else window),
                 every=max(1, int(PLAN["util_every"] if every is None else every)))
    for k in ("lf_nonempty_admits", "lf_underfill_warnings", "lf_under_steps", "lf_occ_steps", "lf_occ_rows",
              "lf_queued_steps"):
        e.stats.setdefault(k, 0)
    return e


# ------------------------------------------------------------------------------------------------ the pass wrapper
def decide(S, a, label: str, sh: Shape, prof: dict, kind: str, m: dict, task: str, st: int = STATE_TOK,
           meas_fn: Optional[Callable] = None, sizing_fn: Optional[Callable] = None, chunk: Optional[int] = None):
    """One pass's plan + its printed LF_PLAN line, the memory warning and the preflight. -> (plan, fatal problems,
    warnings). Problems are FATAL only when the plan is on; under the rev 4m profile (auto without memfit_plan.json,
    or --pass-plan off) they are loud LF_UNDERFILL warnings and decoding continues (4n.1, audit S3)."""
    meas = meas_fn(prof, kind) if meas_fn is not None else None
    p = pass_plan(S, a, sh, prof, kind, m, task, st=st, meas=meas)
    if p["mode"] == "on_budget" and sizing_fn is not None:
        why = sizing_fn(p, sh)
        if why:
            q = plan(prof, kind, sh, m, mode="off", st=st, meas=meas, line=p["line_gib"], on_line=p["on_line_gib"],
                     tau=p.get("spike_tau"))
            q.update(resolved=p["resolved"], why=f"paged sizing refuses the raised budget ({'; '.join(why)}): profile")
            p = q
    p["floor_guarantee"] = floor(p, sh.width) if sh.width > 1 else None
    say(line(p, label, sh, chunk_for(p, sh, getattr(a, "chunk", 16) if chunk is None else chunk)))
    warns = []
    mw = mem_warn(p, sh)
    if mw:
        warns.append(f"LF_UNDERFILL plan {label}: {mw}")
    if p["mode"] not in ON_MODES and p.get("spike_gib", 0) > p.get("spike_cap_gib", 1e9):
        warns.append(f"LF_SPIKE_WARN plan {label}: the profile's predicted transient {p['spike_gib']} GiB > "
                     f"{p['spike_cap_gib']} (rev 4m sizing; decoding continues; README_4n2.md)")
    probs = [f"{label}: {x}" for x in check(p, sh, st=st)]
    if probs and p["mode"] not in ON_MODES:            # 4n.2: only a PLANNED configuration's problem is fatal
        warns += [f"LF_UNDERFILL preflight {x} (rev 4m sizing under --pass-plan {getattr(a, 'pass_plan', 'auto')}; "
                  f"decoding continues SLOWLY: run --step memfit_plan, README_4n1.md)" for x in probs]
        probs = []
    for w in warns:
        say(w)
    return p, probs, warns


@contextlib.contextmanager
def layer_eval(enabled: bool = True):
    """rev 4n.2 (spike hardening; exact): every Qwen3.5 cache layer is MATERIALISED right after its extend (admission
    merges, ds_speedups.admission_cap's chunk merges) and filter (rows leaving, prefix expansion), so the layer's
    previous arrays are freed before the next layer copies. Without it the copies of several layers sit in one lazy
    graph (the measured tau 0.47-0.63 of the KV). Pure data movement evaluated earlier: values bit-identical
    (test_lf_spike_v4n2). Patches mlx_vlm's BatchKVCache / ArraysCache methods for the duration only; process-local."""
    if not enabled:
        yield
        return
    import mlx.core as mx
    from mlx_vlm.models import cache as MC
    saved = []

    def wrap(cls, nm):
        orig = cls.__dict__.get(nm)
        if orig is None or getattr(orig, "_lf_layer_eval", False):
            return

        def f(self, *a, _o=orig, **k):
            r = _o(self, *a, **k)
            arrs = [x for x in (self.__dict__.get("keys"), self.__dict__.get("values")) if isinstance(x, mx.array)]
            arrs += [x for x in (self.__dict__.get("cache") or []) if isinstance(x, mx.array)]
            if arrs:
                mx.eval(arrs)
            return r
        f._lf_layer_eval = True
        setattr(cls, nm, f)
        saved.append((cls, nm, orig))
    for cls in (MC.BatchKVCache, MC.ArraysCache):
        for nm in ("extend", "filter"):
            wrap(cls, nm)
    try:
        yield
    finally:
        for cls, nm, orig in reversed(saved):
            setattr(cls, nm, orig)


@contextlib.contextmanager
def planned(S, a, label: str, groups_fn, ids, narrow: bool, store, m: dict, task: str, kind: str,
            st: int = STATE_TOK, meas_fn: Optional[Callable] = None, sizing_fn: Optional[Callable] = None):
    """Around a pass's chunk loop. CPU reads / a complete pass: yields None (nothing changes). Otherwise: the pass's
    shape from ALL its rows (groups_fn(ids): CPU, prompts from the table), its plan (decide: LOOPFIX_FAIL on a problem
    of a planned pass, before any decode; warnings under the rev 4m profile), and S.engine wrapped for the duration:
    cap-bound plans build the engine at the plan's rows / admission / budget, on-budget plans at the plan's budget
    (rows / admission as run_pass passes them), profile plans with run_pass's own arguments untouched; every engine
    carries the monitor. Yields dict(plan, shape, chunk)."""
    if S.cpu_only or all((q, 0) in store.records for q in ids):
        yield None
        return
    sh = shape_of(groups_fn(list(ids)))
    prof = profile_of(S.dec, narrow, S.m.get("on_rows"))
    p, probs, _ = decide(S, a, label, sh, prof, kind, m, task, st=st, meas_fn=meas_fn, sizing_fn=sizing_fn)
    ch = chunk_for(p, sh, getattr(a, "chunk", 16))
    if probs:
        fail(f"LF_PREFLIGHT " + "; ".join(probs) + " (README_4n1.md)")
    had = "engine" in S.__dict__
    orig = S.__dict__.get("engine")
    base = orig if had else type(S).engine.__get__(S)

    stack = contextlib.ExitStack()
    cur = dict(p=p, mtime=None)

    def gate_mtime():
        try:
            return os.path.getmtime(gate_path(a, S.name, task))
        except OSError:
            return None
    cur["mtime"] = gate_mtime()

    def upgrade():
        """rev 4n.3: a pass that started at the rev 4m profile because the gate had not passed (auto) re-reads the gate
        before every chunk's engine; once memfit_plan has passed for its engine kind, the remaining chunks run at the
        plan (the chunk size stays the one chosen at the pass start). No relaunch needed."""
        q = cur["p"]
        if q["mode"] in ON_MODES or q.get("resolved") == "on" or getattr(a, "pass_plan", "auto") != "auto":
            return
        mt = gate_mtime()
        if mt is None or mt == cur["mtime"]:            # re-read only when memfit_plan.json changed (no log noise)
            return
        cur["mtime"] = mt
        try:                                            # never let a re-read stop a running pass (keeps the 4m plan)
            refresh_gate(S, a)
            q2, probs2, _ = decide(S, a, label + " (gate re-read)", sh, prof, kind, m, task, st=st, meas_fn=meas_fn,
                                   sizing_fn=sizing_fn)
            if q2["mode"] in ON_MODES and not probs2:
                stack.enter_context(layer_eval(True))
                cur["p"] = q2
                say(f"LF_PLAN_UPGRADE {label}: memfit_plan passed mid-pass; the remaining chunks run at mode "
                    f"{q2['mode']} rows {q2['max_rows']} budget {q2['kv_budget']}")
        except Exception as ex:                         # noqa: BLE001
            say(f"LF_PLAN_UPGRADE_SKIPPED {label}: gate re-read failed ({type(ex).__name__}); this pass keeps its plan")

    def engine(vecs=None, **kw):
        upgrade()
        p = cur["p"]
        kw2 = dict(kw)
        if p["mode"] == "cap_bound":
            kw2.update(max_rows=p["max_rows"], admit_rows=p["admit_rows"], kv_budget=p["kv_budget"],
                       fail_token_rows=p["kv_fail_token_rows"])
        elif p["mode"] == "on_budget":
            kw2.update(kv_budget=p["kv_budget"], fail_token_rows=p["kv_fail_token_rows"])
        e = base(vecs=vecs, **kw2)
        est = int((getattr(e, "d", None) or {}).get("state_tok", st) or 0)
        if p["mode"] == "cap_bound" and est > st:
            fail(f"LF_PLAN {label}: the engine's state_tok {est} > the plan's {st}")
        return attach(e, p, label)
    S.engine = engine
    try:
        with stack, layer_eval(p["mode"] in ON_MODES):  # rev 4n.2: exact spike hardening, planned passes only
            yield dict(plan=p, shape=sh, chunk=ch)
    finally:
        if had:
            S.engine = orig
        else:
            S.__dict__.pop("engine", None)


def preflight(rows: List[tuple], S, a, m: dict, task: str, st: int = STATE_TOK,
              meas_fn: Optional[Callable] = None, sizing_fn: Optional[Callable] = None) -> tuple:
    """CPU: rows = [(label, Shape, profile, kind)] -> LF_PLAN lines; returns (fatal problems, warnings)."""
    probs, warns = [], []
    for label, sh, prof, kind in rows:
        _, pr, w = decide(S, a, label, sh, prof, kind, m, task, st=st, meas_fn=meas_fn, sizing_fn=sizing_fn)
        probs += pr
        warns += w
    return probs, warns

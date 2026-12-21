"""branch_compare core (stage branch_compare): the model-free pieces of branch-and-compare decoding for Qwen3-1.7B
thinking-OFF on GSM8K. Nothing here loads a model or touches MLX (numpy + the pair's scorer only).

    text        token ids -> answer text with per-token char end offsets (byte-level BPE pieces; exact, no re-decode)
    checkpoints the k-th intermediate number of an answer under a checkpoint RULE, with the generated-token count at
                which it became KNOWN (its digit run closed by a later character). Rules:
                  eq    numbers right after "=" (optionally "$", "\\(", "\\[", "\\text{", "\\boxed{" between)
                  any   every number in order
                  line  the last number of each CLOSED line ("\\n" seen after it)
                  end   no intermediate checkpoints: only the final answers are compared (end-of-answer reference)
    compare     K branches advance at different token rates; one question's branches decode in LOCKSTEP, so "tokens
                spent so far" at a decision time t = sum_b min(len_b, t). Comparison rules (Cmp): pos (the k-th
                checkpoint of every branch, a finished branch counting with its final answer), contain (each
                checkpoint value must appear among the other branch's numbers within `lag` tokens; the Step-0
                default), end (final answers only). detect() works on PARTIAL views (live decoder) and full ones
                (derivation) with the same answer.
    majority    (option c) the largest set of mutually agreeing branches; no unique one -> branch 0 (a tie).
    options     derivation of options (a) / a0 / (b) / (c) / (d) rows from the stored branch runs + continuations,
                with FAIR token cost (every branch's generated tokens, including partial ones).
    selection   selection gate: max val accuracy s.t. loop rate <= off's and cap-hit rate <= off's, STRICTLY beat thinking-off;
                the 1.15x token cut only for the options in --token-cut-options (decision D2); else no pick. Ties ->
                fewer mean tokens, then grid order.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("think", "think_followups"):
    _d = os.path.join(HERE, "..", _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import tasks as T          # noqa: E402  (the pair's scorer: scripts/think/tasks.py)
import think_core as C     # noqa: E402
import fu_core as FC       # noqa: E402  (scripts/think_followups/fu_core.py: fade_weight)

RULES = ("eq", "any", "line", "end")
OPTIONS = ("a", "a0", "b", "c", "d")
NUM = T._NUM               # the scorer's number regex (thousands groups, decimals, sign)
RUN_CHARS = set("0123456789,.")
_EQ_PREFIX = re.compile(r"=\s*(?:\*\*|\\\$|\$|\\\(|\\\[|\\text\{|\\boxed\{|\\mathbf\{)?\s*(?:\*\*|\$|\\\$)?\s*$")
_SIGN_OK = set(" \t\n=(+*/:$[{,;")    # a "-" is a sign only after these (or at the start); "5-3" is a minus


def fail(msg: str):
    raise SystemExit(f"BC_FAIL {msg}")


# ------------------------------------------------------------------------------------------------------------ hashing
def canon(obj) -> str:
    def d(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=d)


def chash(obj, n: int = 12) -> str:
    return hashlib.sha1(canon(obj).encode()).hexdigest()[:n]


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(json.loads(canon(obj)), indent=1))
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------------- token text
def _bytes_to_unicode() -> Dict[str, int]:
    """GPT-2 / Qwen byte-level BPE alphabet: printable char -> byte (the inverse of bytes_to_unicode)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class PieceBytes:
    """id -> the raw bytes of that token (byte-level BPE), cached. Special / added tokens -> b"" (as
    decode(skip_special_tokens=True), which is how the pair's scorer reads the answer: think_steer.make_record).
    `vocab` is {token string: id} (tokenizer.get_vocab()), `special` the ids to skip."""

    def __init__(self, vocab: Dict[str, int], special: Iterable[int] = ()):
        self.inv = {int(i): s for s, i in vocab.items()}
        self.special = set(int(x) for x in special)
        self.b2u = _bytes_to_unicode()
        self.cache: Dict[int, bytes] = {}

    def __call__(self, tid: int) -> bytes:
        tid = int(tid)
        b = self.cache.get(tid)
        if b is None:
            if tid in self.special or tid not in self.inv:
                b = b""
            else:
                s = self.inv[tid]
                try:
                    b = bytes(self.b2u[ch] for ch in s)
                except KeyError:           # a non-byte-level (added, non-special) token: its literal text
                    b = s.encode("utf-8")
            self.cache[tid] = b
        return b


def token_text(ids: Sequence[int], piece: Callable[[int], bytes]) -> Tuple[str, List[int]]:
    """(text, ends): text = utf-8 decode of all pieces (errors='replace' only at the very end), ends[i] = number of
    COMPLETE characters decoded after token i (monotone; a token holding half a multi-byte char adds 0)."""
    buf = bytearray()
    ends = []
    n_chars = 0
    done = 0                       # bytes already converted to chars
    for t in ids:
        buf += piece(t)
        # decode as many complete chars as possible from `done`
        tail = bytes(buf[done:])
        k = len(tail)
        while k > 0:
            try:
                s = tail[:k].decode("utf-8")
                break
            except UnicodeDecodeError:
                k -= 1
        else:
            s = ""
        n_chars += len(s)
        done += k
        ends.append(n_chars)
    text = bytes(buf).decode("utf-8", errors="replace")
    return text, ends


class IncText:
    """Incremental token_text for the live decoder (one row): append(id) -> current text."""

    def __init__(self, piece: Callable[[int], bytes]):
        self.piece = piece
        self.buf = bytearray()
        self.done = 0
        self.text = ""
        self.ends: List[int] = []

    def append(self, tid: int) -> None:
        self.buf += self.piece(tid)
        tail = bytes(self.buf[self.done:])
        k = len(tail)
        while k > 0:
            try:
                s = tail[:k].decode("utf-8")
                break
            except UnicodeDecodeError:
                k -= 1
        else:
            s = ""
        self.text += s
        self.done += k
        self.ends.append(len(self.text))


# --------------------------------------------------------------------------------------------------------- numbers
def num_value(s: Optional[str]) -> Optional[Fraction]:
    """A number string -> Fraction (the scorer's parse_number; '%' / '$' stripped there)."""
    if s is None:
        return None
    return T.parse_number(s)


def final_value(pred: Optional[str]) -> Optional[Fraction]:
    """The scorer's comparison value of a prediction (tasks.is_correct for gsm8k: parse_number, else the last number
    unless the prediction is a list)."""
    if pred is None:
        return None
    p = T.parse_number(pred)
    if p is None and not T._is_list(pred):
        n = T.last_number(pred)
        p = T.parse_number(n) if n is not None else None
    return p


def _runs(text: str, closed_all: bool):
    """Digit runs [start, end) of chars in RUN_CHARS (a run that touches the text end is OPEN unless closed_all)."""
    i, n = 0, len(text)
    while i < n:
        if text[i].isdigit() or (text[i] == "." and i + 1 < n and text[i + 1].isdigit()):
            j = i
            while j < n and text[j] in RUN_CHARS:
                j += 1
            yield i, j, (j < n) or closed_all
            i = j
        else:
            i += 1


def checkpoints(text: str, rule: str, closed_all: bool = False) -> List[Tuple[Fraction, int]]:
    """[(value, closing char index)] of the CLOSED checkpoints of `text` under `rule`, in order. The closing index is
    the index of the first char after the run (len(text) for a run closed by the end of a finished answer); for
    "line" it is the index of the "\\n" (or len(text) at the end of a finished answer)."""
    if rule not in RULES:
        raise ValueError(f"unknown checkpoint rule {rule!r}")
    if rule == "end":
        return []
    out: List[Tuple[Fraction, int, int]] = []        # (value, close index, run start)
    for s, e, closed in _runs(text, closed_all):
        if not closed:
            break
        start = s - 1 if (s > 0 and text[s - 1] == "-" and (s == 1 or text[s - 2] in _SIGN_OK)) else s
        for m in NUM.finditer(text[start:e]):
            v = num_value(m.group(0))
            if v is None:
                continue
            out.append((v, e, start + m.start()))
    if rule == "any":
        return [(v, c) for v, c, _ in out]
    if rule == "eq":
        res = []
        for v, c, st in out:
            if _EQ_PREFIX.search(text[max(0, st - 24):st]):
                res.append((v, c))
        return res
    # line: last number of each closed line
    res = []
    cur = None
    line_end = text.find("\n")
    for v, c, st in out:
        while line_end != -1 and st > line_end:
            if cur is not None:
                res.append((cur, line_end))
                cur = None
            line_end = text.find("\n", line_end + 1)
        cur = v
    if cur is not None:
        if line_end != -1:
            res.append((cur, line_end))
        elif closed_all:
            res.append((cur, len(text)))
    return res


def known_at(close_idx: int, ends: Sequence[int]) -> int:
    """Generated-token count at which char index `close_idx` exists (the first token whose end > close_idx); a close
    index at len(text) (closed by the finish) -> len(ends)."""
    lo, hi = 0, len(ends)
    while lo < hi:
        mid = (lo + hi) // 2
        if ends[mid] > close_idx:
            hi = mid
        else:
            lo = mid + 1
    return min(lo + 1, len(ends)) if lo < len(ends) else len(ends)


@dataclass
class BranchView:
    """One branch, finished or (live decoder) partial. cps = [(value, known_at)] under the checkpoint rule, nums = every
    number [(value, known_at)] (rule "any"; the containment pool), n_gen = tokens so far. final None = no answer
    (loop / cap / unparsable, or not finished): never agrees with anything."""
    cps: List[Tuple[Fraction, int]]
    nums: List[Tuple[Fraction, int]]
    n_gen: int
    final: Optional[Fraction]
    finished: bool = True
    correct: bool = False
    loop: bool = False
    cap_hit: bool = False
    pred: Optional[str] = None

    @property
    def values(self) -> List[Fraction]:
        return [v for v, _ in self.cps]


def text_view(text: str, ends: Sequence[int], rule: str, final: Optional[Fraction], finished: bool,
              **kw) -> BranchView:
    cps = checkpoints(text, rule, closed_all=finished)
    nums = checkpoints(text, "any", closed_all=finished) if rule != "any" else cps
    return BranchView([(v, known_at(c, ends)) for v, c in cps], [(v, known_at(c, ends)) for v, c in nums],
                      len(ends), final, finished, **kw)


def branch_view(ids: Sequence[int], piece, rule: str, final: Optional[Fraction], finished: bool = True,
                **kw) -> BranchView:
    text, ends = token_text(ids, piece)
    return text_view(text, ends, rule, final, finished, **kw)


# --------------------------------------------------------------------------------------------------------- compare
@dataclass(frozen=True)
class Cmp:
    """A comparison rule.
        pos      the k-th checkpoint of every branch (spec): compared once each branch has produced it or finished
                 (a finished branch counts with its final answer); event time t_k = max of those known times.
        contain  every checkpoint value v of branch i (known at t_v) must appear among branch j's numbers known by
                 t_v + lag (j finished before that: anywhere in j's answer or its final); a miss is an event at
                 t_v + lag (or max(t_v, len_j) if j finished first). Order-insensitive; lag absorbs rate differences.
        end      no intermediate checkpoints: only the final answers (end-of-answer comparison).
    Both pos and contain also compare the final answers once two branches have finished."""
    mode: str = "contain"
    rule: str = "eq"
    lag: int = 100

    @property
    def name(self) -> str:
        if self.mode == "end":
            return "end"
        if self.mode == "pos":
            return f"pos-{self.rule}"
        return f"contain-{self.rule}-{self.lag}"

    @property
    def view_rule(self) -> str:
        return "end" if self.mode == "end" else self.rule


def parse_cmp(s: str) -> Cmp:
    p = s.split("-")
    if p[0] == "end" and len(p) == 1:
        return Cmp("end", "end", 0)
    if p[0] == "pos" and len(p) == 2 and p[1] in RULES[:3]:
        return Cmp("pos", p[1], 0)
    if p[0] == "contain" and len(p) == 3 and p[1] in RULES[:3] and p[2].isdigit():
        return Cmp("contain", p[1], int(p[2]))
    raise ValueError(f"unknown comparison rule {s!r} (pos-<rule> | contain-<rule>-<lag> | end)")


DEFAULT_CMP = "contain-eq-100"   # Step 0 (README): positional comparison false-alarms on 65 % of agreeing pairs


_NONE = object()


def _same(x, y) -> bool:
    return x is not _NONE and y is not _NONE and x is not None and y is not None and x == y


def _fin(b: BranchView):
    return b.final if b.final is not None else _NONE


@dataclass
class Event:
    t: int                       # decision time (tokens per branch; lockstep)
    agree: List[List[bool]]      # pairwise agreement at t
    rewind: List[int]            # per branch: tokens through its last checkpoint before the offending one
    finals_only: bool            # decided by the final answers alone (= the end-of-answer comparison)
    k: Optional[int] = None      # pos: checkpoint index
    values: Optional[List[object]] = None    # pos: every branch's value at checkpoint k
    offenses: List[tuple] = field(default_factory=list)   # contain: (i, j, v of i missing in j | None = finals, t_v)


def _detect_pos(views: Sequence[BranchView]) -> Optional[Event]:
    K = len(views)
    kmax = max(len(b.cps) for b in views)
    for k in range(kmax + 1):
        vals = []
        for b in views:
            if k < len(b.cps):
                vals.append((b.cps[k][0], b.cps[k][1], False))
            elif b.finished:
                vals.append((_fin(b), b.n_gen, True))
            else:
                return None                      # undecided yet (live decoder)
        ag = [[_same(vals[i][0], vals[j][0]) or i == j for j in range(K)] for i in range(K)]
        if not all(all(r) for r in ag):
            rew = [views[i].cps[k - 1][1] if 0 < k <= len(views[i].cps) else 0 for i in range(K)]
            return Event(max(v[1] for v in vals), ag, rew, all(v[2] for v in vals), k, values=[v[0] for v in vals])
        if all(v[2] for v in vals):
            return None
    return None


def _pool_check(v, tv: int, B: BranchView, lag: int):
    """-> (decided, found, decision time) for value v of one branch against branch B's numbers."""
    dl = tv + lag
    if B.finished and B.n_gen <= dl:
        found = any(x == v for x, _ in B.nums) or _same(B.final, v)
        return True, found, max(B.n_gen, tv)
    if B.n_gen >= dl:
        for x, t in B.nums:
            if t > dl:
                break
            if x == v:
                return True, True, max(t, tv)
        return True, False, dl
    return False, False, None


def _detect_contain(views: Sequence[BranchView], lag: int) -> Optional[Event]:
    K = len(views)
    off = []                                     # (decision time, i, j, t_v of the offending value)
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            for v, tv in views[i].cps:
                dec, found, t = _pool_check(v, tv, views[j], lag)
                if dec and not found:
                    off.append((t, i, j, tv, v))
                    break
            if i < j and views[i].finished and views[j].finished and not _same(_fin(views[i]), _fin(views[j])):
                off.append((max(views[i].n_gen, views[j].n_gen), i, j, None, None))
    if not off:
        return None
    t_star = min(o[0] for o in off)
    now = [o for o in off if o[0] == t_star]
    ag = [[True] * K for _ in range(K)]
    for _, i, j, _, _ in now:
        ag[i][j] = ag[j][i] = False
    tvs = [o[3] for o in now if o[3] is not None]
    finals_only = not tvs
    first = min(tvs) if tvs else None
    rew = []
    for b in views:
        ks = [t for _, t in b.cps if first is None or t < first]
        rew.append(ks[-1] if ks else 0)
    offs = sorted([(o[1], o[2], o[4], o[3]) for o in now], key=lambda x: (x[3] is None, x[3] or 0))
    return Event(t_star, ag, rew, finals_only, offenses=offs)


def detect(views: Sequence[BranchView], cmp: Cmp) -> Optional[Event]:
    """The first event (disagreement) among the branches, using only what each view knows (works on partial views:
    a returned event is final, i.e. more tokens never move it earlier); None = none (yet)."""
    if cmp.mode in ("pos", "end"):
        return _detect_pos(views)
    if cmp.mode == "contain":
        return _detect_contain(views, cmp.lag)
    raise ValueError(f"unknown comparison mode {cmp.mode!r}")


def confirm_times(views: Sequence[BranchView], cmp: Cmp) -> List[int]:
    """Times at which branch 0's checkpoints were confirmed by every other branch (sorted): pos = the agreeing t_k;
    contain = per branch-0 value, the latest time another branch showed it. Used by the prune policy."""
    out = []
    if cmp.mode == "end":
        return out
    if cmp.mode == "pos":
        kmax = max(len(b.cps) for b in views)
        for k in range(kmax):
            vals = []
            for b in views:
                if k < len(b.cps):
                    vals.append((b.cps[k][0], b.cps[k][1], False))
                elif b.finished:
                    vals.append((_fin(b), b.n_gen, True))
                else:
                    return out
            if not all(_same(vals[0][0], v[0]) for v in vals[1:]) or all(v[2] for v in vals):
                return out
            out.append(max(v[1] for v in vals))
        return out
    for v, tv in views[0].cps:
        ts = []
        for B in views[1:]:
            dec, found, t = _pool_check(v, tv, B, cmp.lag)
            if not (dec and found):
                break
            ts.append(t)
        else:
            out.append(max(ts) if ts else tv)
    return sorted(out)


def spent(views: Sequence[BranchView], t: int) -> int:
    """Tokens generated by all branches when they are stopped at decision time t (lockstep)."""
    return int(sum(min(b.n_gen, t) for b in views))


# --------------------------------------------------------------------------------------------------------- majority
def majority_clique(agree: Sequence[Sequence[bool]]) -> Tuple[List[int], bool]:
    """(majority branches, tie). The largest set of mutually agreeing branches (size >= 2); several largest sets or
    none -> tie: branch 0 alone is kept (the caller clones it into the others)."""
    K = len(agree)
    best: List[List[int]] = []
    for mask in range(1, 1 << K):
        s = [i for i in range(K) if mask >> i & 1]
        if len(s) < 2 or not all(agree[i][j] for i in s for j in s):
            continue
        if not best or len(s) > len(best[0]):
            best = [s]
        elif len(s) == len(best[0]):
            best.append(s)
    if len(best) != 1:
        return [0], True
    return best[0], False


def resolve_majority(views: Sequence[BranchView], ev: Event, cmp: Cmp) -> Tuple[str, List[int], bool]:
    """Option (c) at an event -> ("clone", majority, tie) | ("wait", [], False) | ("vote", [], False).
    pos / end: every branch's value at checkpoint k is known -> the largest mutually agreeing set (majority_clique).
    contain, K = 3 with ONE disagreeing pair (i, j): the third branch k decides from evidence -- the offending value v
    of i (missing in j) is looked up in k's numbers (same window rule): found -> {i, k} is the majority, not found ->
    {j, k}; not decidable yet -> wait. A disagreement of two FINISHED answers while k still runs -> wait for k; once
    every branch has finished -> "vote" (the majority of the finals decides; nothing to copy)."""
    if all(b.finished for b in views):
        return "vote", [], False
    if cmp.mode == "contain" and len(views) == 3:
        pairs = {(min(i, j), max(i, j)) for i, j, _, _ in ev.offenses}
        if len(pairs) == 1:
            i, j, v, tv = ev.offenses[0]
            k = 3 - i - j
            if v is None:
                return ("vote", [], False) if views[k].finished else ("wait", [], False)
            dec, found, _ = _pool_check(v, tv, views[k], cmp.lag)
            if not dec:
                return "wait", [], False
            return "clone", sorted([i, k] if found else [j, k]), False
    clique, tie = majority_clique(ev.agree)
    return "clone", clique, tie


def seen_finished(n: int, finish_reason: Optional[str], t: int) -> bool:
    """Lockstep convention of the live Engine (bc_mlx.Engine._accept): a row that ends by its STOP token is seen
    finished at the step after its last token (t > n); a row that ends by the cap ("length") or the val loop gate
    ("loop_gate") is finished at the step that appends its last token (t >= n)."""
    return n < t or (n == t and finish_reason not in (None, "stop"))


def c_restart_plan(recs: Sequence[dict], piece, cmp: Cmp, k: int, max_events: int = 64) -> Optional[dict]:
    """Option (c)'s first ACTION exactly as bc_mlx.MajorityController takes it on these k branches (replayed on views
    truncated at every lockstep time from the first event on; no look-ahead; incremental text per branch):
        None                       no event: every branch agrees to its end
        dict(kind="clone", t, clique, tie)   P2c restarts at t (prefixes tokens[:t]; branches seen finished at t are done)
        dict(kind="vote", t)       nothing is ever copied (every branch finished first): majority of the finals
    """
    recs = list(recs)[:k]
    rule = cmp.view_rule
    full = [rec_view(r, piece, rule) for r in recs]
    ev = detect(full, cmp)
    if ev is None:
        return None
    ids = [list(r["token_ids"]) for r in recs]
    ns = [int(r["n_gen"]) for r in recs]
    fr = [r.get("finish_reason") for r in recs]
    inc = [IncText(piece) for _ in recs]
    t0 = max(1, ev.t)
    for i in range(k):                                   # texts up to t0 - 1
        for x in ids[i][:min(ns[i], t0 - 1)]:
            inc[i].append(x)
    for t in range(t0, max(ns) + 2):
        vs = []
        for i in range(k):
            if len(inc[i].ends) < min(ns[i], t):
                inc[i].append(ids[i][len(inc[i].ends)])
            if seen_finished(ns[i], fr[i], t):
                vs.append(full[i])
            else:
                vs.append(text_view(inc[i].text, inc[i].ends, rule, None, False))
        e2 = detect(vs, cmp)
        if e2 is None:
            continue
        kind, clique, tie = resolve_majority(vs, e2, cmp)
        if kind == "clone":
            return dict(kind="clone", t=t, clique=clique, tie=tie, event_t=ev.t)
        if kind == "vote":
            return dict(kind="vote", t=t, clique=[], tie=False, event_t=ev.t)
    raise RuntimeError("BC_FAIL c_restart_plan: no decision after every branch finished")


def majority_final(finals: Sequence[Optional[Fraction]]) -> Tuple[int, bool]:
    """Index of a branch holding the majority final answer (ties / no majority -> branch 0, tie=True)."""
    K = len(finals)
    cnt = [sum(_same(finals[i], finals[j]) for j in range(K)) for i in range(K)]
    best = max(cnt)
    if best < 2 and K > 1:
        return 0, True
    vals = []
    for i in range(K):
        if cnt[i] == best and not any(_same(finals[i], w) for w in vals):
            vals.append(finals[i])
    if len(vals) > 1:
        return 0, True
    return next(i for i in range(K) if cnt[i] == best), False


@dataclass
class Trigger:
    fired: bool
    t: Optional[int]               # decision time (tokens per branch) if fired
    spent: int                     # tokens of all branches until the decision (fired) or the end / prune
    finals_only: bool = False
    rewind: int = 0                # option (a): branch 0's tokens through its last checkpoint before the offence
    event: Optional[Event] = None


def trigger(views: Sequence[BranchView], cmp: Cmp, policy: str = "keep", n_agree: int = 2) -> Trigger:
    """keep: compare to the end. prune: once N of branch 0's checkpoints are confirmed (before any event) the extra
    branches stop (no later trigger). Untriggered spent = every branch's full length (keep), or branch 0 in full +
    the others up to the prune time."""
    if policy not in ("keep", "prune"):
        raise ValueError(f"unknown agree policy {policy!r}")
    ev = detect(views, cmp)
    if policy == "prune":
        ct = confirm_times(views, cmp)
        if len(ct) >= n_agree and (ev is None or ct[n_agree - 1] < ev.t):
            pt = ct[n_agree - 1]
            return Trigger(False, None, int(views[0].n_gen + sum(min(b.n_gen, pt) for b in views[1:])))
    if ev is None:
        return Trigger(False, None, spent(views, max(b.n_gen for b in views)))
    return Trigger(True, ev.t, spent(views, ev.t), ev.finals_only, ev.rewind[0], ev)


# --------------------------------------------------------------------------------------------------------- loop gate
def gate_flag(ids: Sequence[int], at: int, n: int, min_repeats: int) -> bool:
    """think/loop_gate.flag (the 800-token VAL loop gate rule), re-exported for the live decoder."""
    return bool(C.loop_stats(list(ids)[-at:], n=n, window=at, min_repeats=min_repeats)["loop"])


# --------------------------------------------------------------------------------------------------------- stats
def tok_stats(x: Sequence[float]) -> dict:
    a = np.asarray(x, float)
    if len(a) == 0:
        return dict(mean=None, median=None, p95=None, max=None)
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.quantile(a, 0.95)),
                max=float(a.max()))


def option_row(name: str, ids: Sequence[str], res: Dict[str, dict], off_acc: Dict[str, float], n_boot: int = 10000,
               **extra) -> dict:
    """res[id] = {correct, tokens, fired, loop, cap_hit}; off_acc[id] = thinking-off correctness (same scorer)."""
    acc = np.array([float(res[i]["correct"]) for i in ids])
    off = np.array([float(off_acc[i]) for i in ids])
    ci = C.bootstrap_diff(acc, off, n_boot=n_boot, seed=0)
    toks = [float(res[i]["tokens"]) for i in ids]
    return dict(name=name, n=len(ids), acc=float(acc.mean()), gains=int(((acc == 1) & (off == 0)).sum()),
                losses=int(((acc == 0) & (off == 1)).sum()), diff=ci["diff"], lo=ci["lo"], hi=ci["hi"],
                trigger_rate=float(np.mean([bool(res[i].get("fired", False)) for i in ids])),
                loop_rate=float(np.mean([bool(res[i].get("loop", False)) for i in ids])),
                cap_rate=float(np.mean([bool(res[i].get("cap_hit", False)) for i in ids])),
                tokens=tok_stats(toks), **extra)


RATIO_MAX = 1.15                 # the selection gate's token cut (fu_core / qset_nudge), applied only to --token-cut-options


def gate_reasons(row: dict, base: dict, token_cut: bool = False) -> List[str]:
    why = []
    if token_cut and row["tokens"]["mean"] > RATIO_MAX * base["tokens"]["mean"] + 1e-9:
        why.append("tokens")
    if row["loop_rate"] > base["loop_rate"] + 1e-12:
        why.append("loop")
    if row["cap_rate"] > base["cap_rate"] + 1e-12:
        why.append("cap")
    if not row["acc"] > base["acc"] + 1e-12:
        why.append("not_above_off")
    return why


def select(rows: Sequence[dict], base: dict, token_cut: bool = False) -> Optional[dict]:
    """Selection gate (module docstring); the 1.15x token cut only if `token_cut` (decision D2: --token-cut-options).
    Returns the pick or None (no pick)."""
    ok = [r for r in rows if not gate_reasons(r, base, token_cut)]
    if not ok:
        return None
    order = {id(r): i for i, r in enumerate(rows)}
    return sorted(ok, key=lambda r: (-r["acc"], r["tokens"]["mean"], order[id(r)]))[0]


# --------------------------------------------------------------------------------------------------------- options
def cap_rec(rec: dict, cap: int, loop_cfg: Optional[dict] = None) -> dict:
    """A record seen at a smaller cap (think_steer.make_record's derived-cap rule, think_steer.py:736-745): a row
    with n_gen >= cap is a cap hit there (wrong, no answer, tokens truncated to cap); shorter rows are unchanged."""
    n = int(rec["n_gen"])
    if n < int(cap):
        return rec
    ids = list(rec["token_ids"])[:int(cap)]
    loop = bool(C.loop_stats(ids, loop_cfg["n"], loop_cfg["window"], loop_cfg["min_repeats"])["loop"]) \
        if loop_cfg else bool(rec.get("loop"))
    out = dict(rec, token_ids=ids, n_gen=int(cap), correct=False, cap_hit=True, pred=None, answer_text=None,
               loop=loop, derived_cap=int(cap))
    if "n_dec" in rec:
        out["n_dec"] = min(int(rec["n_dec"]), int(cap))
    return out


def rec_final(rec: dict) -> Optional[Fraction]:
    if rec.get("cap_hit") or rec.get("loop") or rec.get("pred") is None:
        return None
    return final_value(rec["pred"])


def rec_view(rec: dict, piece, rule: str) -> BranchView:
    """A generation record (think_steer.make_record format: token_ids, pred, correct, loop, cap_hit) -> BranchView.
    A looped / capped / unanswered record has final None."""
    return branch_view(rec["token_ids"], piece, rule, rec_final(rec), True, correct=bool(rec["correct"]),
                       loop=bool(rec.get("loop")), cap_hit=bool(rec.get("cap_hit")), pred=rec.get("pred"))


def _untriggered(views, tr) -> dict:
    b0 = views[0]
    return dict(correct=b0.correct, tokens=tr.spent, fired=False, loop=b0.loop, cap_hit=b0.cap_hit)


def derive_b(views: Sequence[BranchView], on_rec: dict, cmp: Cmp, policy: str, n_agree: int) -> dict:
    """(b) thinking-on: on a trigger every branch stops and the stored thinking-on answer is returned (same sampling;
    its tokens are added). Else branch 0's answer."""
    tr = trigger(views, cmp, policy, n_agree)
    if not tr.fired:
        return _untriggered(views, tr)
    return dict(correct=bool(on_rec["correct"]), tokens=tr.spent + int(on_rec["n_gen"]), fired=True,
                loop=bool(on_rec.get("loop")), cap_hit=bool(on_rec.get("cap_hit")), t=tr.t)


def derive_a0(views: Sequence[BranchView], nudge_rec: dict, cmp: Cmp, policy: str, n_agree: int) -> dict:
    """a0: on a trigger, restart the whole answer with the answer-start nudge (the stored as|L11:raw/qhard arm)."""
    tr = trigger(views, cmp, policy, n_agree)
    if not tr.fired:
        return _untriggered(views, tr)
    return dict(correct=bool(nudge_rec["correct"]), tokens=tr.spent + int(nudge_rec["n_gen"]), fired=True,
                loop=bool(nudge_rec.get("loop")), cap_hit=bool(nudge_rec.get("cap_hit")), t=tr.t)


def a_request(views: Sequence[BranchView], cmp: Cmp, policy: str, n_agree: int) -> Optional[int]:
    """Option (a)'s rewind point (branch-0 tokens kept) for this question, or None if it does not trigger."""
    tr = trigger(views, cmp, policy, n_agree)
    return tr.rewind if tr.fired else None


def derive_a(views: Sequence[BranchView], cont: Optional[dict], cmp: Cmp, policy: str, n_agree: int) -> dict:
    """(a): on a trigger, branch 0 rewinds to tr.rewind tokens and re-decodes with the nudge; `cont` is that
    continuation's record (n_new = tokens generated after the rewind). Tokens = every branch until the decision +
    the re-decoded tokens."""
    tr = trigger(views, cmp, policy, n_agree)
    if not tr.fired:
        return _untriggered(views, tr)
    if cont is None:
        raise KeyError("missing (a) continuation")
    if int(cont["rewind"]) != int(tr.rewind):
        raise ValueError("(a) continuation rewind point differs from the trigger's")
    return dict(correct=bool(cont["correct"]), tokens=tr.spent + int(cont["n_new"]), fired=True,
                loop=bool(cont.get("loop")), cap_hit=bool(cont.get("cap_hit")), t=tr.t, rewind=tr.rewind)


def derive_c_end(views: Sequence[BranchView]) -> dict:
    """(c) under the end-of-answer rule: no intermediate disagreement exists, so (c) = majority vote of the K final
    answers (ties -> branch 0); every branch runs to its end."""
    i, tie = majority_final([b.final for b in views])
    src = views[i]
    fired = detect(views, Cmp("end", "end", 0)) is not None
    return dict(correct=src.correct, tokens=int(sum(b.n_gen for b in views)), fired=fired, loop=src.loop,
                cap_hit=src.cap_hit, tie=tie)


def on_numbers(ids: Sequence[int], piece) -> Callable[[object, int], bool]:
    """on_has(value, t): does `value` appear among the thinking-on branch's numbers known within its first t tokens
    (every number, trace included)?"""
    text, ends = token_text(ids, piece)
    known = [(v, known_at(c, ends)) for v, c in checkpoints(text, "any", closed_all=True)]

    def has(v, t):
        return any(kv == v and kt <= t for kv, kt in known)
    return has


D_VARIANTS = ("d1", "d2", "d2e", "d2s", "d2v", "d3")


def derive_d(off: BranchView, nudge: BranchView, on: BranchView, on_has: Callable[[object, int], bool],
             variant: str, cmp: Cmp) -> dict:
    """(d) mixed-hypothesis consensus from ONE full run (off, nudge, on decoded to their ends; a question's rows
    decode in lockstep from the same step, so a stop at step t keeps min(len, t) tokens of each row).
       d1    final vote of the 3 answers; 3-way tie / no majority -> on. Cost = all three in full.
       d2    off/nudge checkpoint cascade under `cmp`: no event through their finals -> off's answer, on stopped at
             t = max(len_off, len_nudge) (its partial trace counts); first event at t -> off and nudge stop, on runs
             to its answer.
       d2e   d2 under the end-of-answer rule (off/nudge always run to their finals; finals compared as VALUES).
       d2s   d2e with the finals compared as raw prediction STRINGS: the reviewer's CPU reference definition exactly
             ("18" and "18.00" disagree).
       d2v   end-of-answer; on a disagreement return whichever of off / nudge matches on's answer, else on's.
       d3    d2, but at the event prefer the off/nudge value that appears among on's numbers known by t: if exactly
             one of the two offending values does, its branch continues alone to its final (on stops at t);
             otherwise on runs to its answer."""
    if variant == "d1":
        i, tie = majority_final([off.final, nudge.final, on.final])
        if tie:
            i = 2
        src = (off, nudge, on)[i]
        return dict(correct=src.correct, tokens=off.n_gen + nudge.n_gen + on.n_gen,
                    fired=detect([off, nudge], Cmp("end", "end", 0)) is not None, loop=src.loop,
                    cap_hit=src.cap_hit, tie=tie)
    if variant == "d2s":
        agree = off.pred is not None and off.pred == nudge.pred
        t = max(off.n_gen, nudge.n_gen)
        if agree:
            return dict(correct=off.correct, tokens=off.n_gen + nudge.n_gen + min(on.n_gen, t), fired=False,
                        loop=off.loop, cap_hit=off.cap_hit)
        return dict(correct=on.correct, tokens=off.n_gen + nudge.n_gen + on.n_gen, fired=True, loop=on.loop,
                    cap_hit=on.cap_hit, t=t)
    if variant in ("d2e", "d2v"):
        cmp = Cmp("end", "end", 0)
    pair = [off, nudge]
    ev = detect(pair, cmp)
    if ev is None:
        t = max(off.n_gen, nudge.n_gen)
        return dict(correct=off.correct, tokens=off.n_gen + nudge.n_gen + min(on.n_gen, t), fired=False,
                    loop=off.loop, cap_hit=off.cap_hit)
    if variant in ("d2", "d2e"):
        return dict(correct=on.correct, tokens=spent(pair, ev.t) + on.n_gen, fired=True, loop=on.loop,
                    cap_hit=on.cap_hit, t=ev.t)
    if variant == "d2v":
        src = on
        for b in pair:
            if _same(b.final, on.final):
                src = b
                break
        return dict(correct=src.correct, tokens=spent(pair, ev.t) + on.n_gen, fired=True, loop=src.loop,
                    cap_hit=src.cap_hit, t=ev.t)
    if variant == "d3":
        cand = _event_values(pair, ev)
        hits = [i for i, v in enumerate(cand) if v is not None and on_has(v, ev.t)]
        if len(hits) == 1:
            w, o = pair[hits[0]], pair[1 - hits[0]]
            return dict(correct=w.correct, tokens=w.n_gen + min(o.n_gen, ev.t) + min(on.n_gen, ev.t), fired=True,
                        loop=w.loop, cap_hit=w.cap_hit, t=ev.t, lookahead=True)
        return dict(correct=on.correct, tokens=spent(pair, ev.t) + on.n_gen, fired=True, loop=on.loop,
                    cap_hit=on.cap_hit, t=ev.t, lookahead=False)
    raise ValueError(f"unknown (d) variant {variant!r}")


def _event_values(pair: Sequence[BranchView], ev: Event) -> List[Optional[Fraction]]:
    """The two OFFENDING values of a 2-branch event: pos -> both values at checkpoint k; contain -> the value v of
    branch i that j lacks, and j's latest value known at t_v (its final if finished by then); finals -> the finals."""
    if ev.values is not None:
        return [None if (x is _NONE or x is None) else x for x in ev.values]
    out: List[Optional[Fraction]] = [None, None]
    if not ev.offenses:
        return out
    i, j, v, tv = ev.offenses[0]
    if v is None:
        return [pair[0].final, pair[1].final]
    out[i] = v
    b = pair[j]
    if b.finished and b.n_gen <= tv:
        out[j] = b.final
    else:
        ks = [x for x, t in b.cps if t <= tv]
        out[j] = ks[-1] if ks else None
    return out


def d_reference(off_rec: dict, nudge_rec: dict, on_rec: dict, strings: bool = False) -> dict:
    """the reviewer's CPU end-of-answer reference from STORED final answers (independent samples): d2 = off and nudge agree
    -> off's answer, else on's; tokens = off + nudge + (on in full if they disagree, else min(on, max(off, nudge))).
    strings=True compares the raw prediction strings (the reviewer's exact definition), else the scorer's values."""
    if strings:
        agree = off_rec.get("pred") is not None and off_rec.get("pred") == nudge_rec.get("pred")
    else:
        agree = _same(rec_final(off_rec), rec_final(nudge_rec))
    t = max(int(off_rec["n_gen"]), int(nudge_rec["n_gen"]))
    on_t = int(on_rec["n_gen"]) if not agree else min(int(on_rec["n_gen"]), t)
    src = off_rec if agree else on_rec
    return dict(correct=bool(src["correct"]), tokens=int(off_rec["n_gen"]) + int(nudge_rec["n_gen"]) + on_t,
                fired=not agree, loop=bool(src.get("loop")), cap_hit=bool(src.get("cap_hit")))


# --------------------------------------------------------------------------------------------------------- records
def make_record(gen: Sequence[int], finish: Optional[str], decode: Callable[[List[int]], str], style,
                thinking: bool, gold: str, loop_cfg: dict, task: str = "gsm8k", **meta) -> dict:
    """think_steer.make_record's scoring (think_steer.py:714-748) for one decoded row: split thinking / answer
    (think_core.split_generated), answer text = decode(answer ids) (skip_special_tokens), the pair's scorer, the
    tail loop detector. finish: "stop" | "length" (cap) | "loop_gate" (the 800-token val gate; counted as a cap-length
    loop like loop_gate.override) | "stopped" (the decoder stopped the branch: its partial answer never counts).
    Cap hits and gated rows are WRONG; n_gen = the real number of generated tokens (fair cost)."""
    gen = [int(x) for x in gen]
    sp = C.split_generated(gen, style, thinking)
    ans = None if sp["answer_ids"] is None else decode(list(sp["answer_ids"])).strip()
    if finish == "stopped":
        ans = None
    sc = T.score(task, ans, gold)
    ls = C.loop_stats(gen, loop_cfg["n"], loop_cfg["window"], loop_cfg["min_repeats"])
    gated = finish == "loop_gate"
    cap_hit = finish in ("length", "loop_gate")
    return dict(meta, token_ids=gen, n_gen=len(gen), finish_reason=finish, answer_text=ans, pred=sc["pred"],
                extract=sc["extract"], correct=bool(sc["correct"] and not cap_hit), correct_raw=bool(sc["correct"]),
                n_think=int(sp["n_think"]), think_closed=sp["think_closed"], cap_hit=bool(cap_hit),
                loop=bool(ls["loop"] or gated), gated=gated, stopped=finish == "stopped")


# --------------------------------------------------------------------------------------------------------- rng
def stream_hash(seed: int, group: str, stream: str) -> int:
    """32-bit id of one RNG stream (question x stream name x base seed)."""
    return int(hashlib.sha1(f"{int(seed)}|{group}|{stream}".encode()).hexdigest()[:8], 16)


def key_seed(h: int, position: int) -> int:
    """Per (stream, generated-token position) key seed: mlx_vlm ar._position_seed's mixing (generate/ar.py:78-85)
    applied to (stream hash, position). A row's draw at position p depends only on (seed, question, stream, p), so a
    branch samples the same noise whatever else is in the batch (re-prefilled continuations, derived options)."""
    x = (int(h) ^ 0x9E3779B9) & 0xFFFFFFFF
    x = (x ^ ((int(position) + 1) * 0xC2B2AE35)) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    return int(x & 0xFFFFFFFF)


def push_weight(k: int, fade: Optional[float]) -> float:
    """Nudge weight at decode offset k from the push position (k = 0: the push position itself). fade None = the
    answer-start-only push (as|...: weight 1 at k = 0, 0 after); else fu_core.fade_weight's linear fade
    w(k) = max(0, 1 - k / D) (think_followups item 2)."""
    if fade is None:
        return 1.0 if k == 0 else 0.0
    return FC.fade_weight(int(k), float(fade), "linear")
# BC_SPEEDUP_BEGIN rev 5: incremental live views. Exact (identical BranchViews); excluded from the content keys.
#     Everything between these two marker lines is a SPEEDUP ONLY: the store content key (branch_compare.St.code) and
#     the queue run key (CODEV) hash these files with every such block removed (strip_speedup / the queue's sed), so
#     the keys equal rev 4's and a resume reuses the stored rows. README "Rev 5".


_SPEEDUP_MARK = "# BC_SPEEDUP" + "_"          # never write the full marker literal outside a marker line


def strip_speedup(data: bytes) -> bytes:
    """`data` with every marker block removed, line by line exactly as the queue's
    `sed '/<begin marker>/,/<end marker>/d'` (a block starts at a line holding the begin marker and ends at the NEXT
    line holding the end marker; an unterminated block runs to the end)."""
    begin, end = (_SPEEDUP_MARK + "BEGIN").encode(), (_SPEEDUP_MARK + "END").encode()
    parts = data.split(b"\n")
    last = parts.pop()                              # b"" when the data ends with a newline
    keep, skip = [], False
    for ln in [x + b"\n" for x in parts] + ([last] if last else []):
        if skip:
            if end in ln:
                skip = False
            continue
        if begin in ln:
            skip = True
            continue
        keep.append(ln)
    return b"".join(keep)


_runs_rev4 = _runs                              # kept for the tests (rev 4 == rev 6 on every text rev 4 finishes)


def _runs(text: str, closed_all: bool):
    """rev 4's _runs, except for a character with str.isdigit() outside RUN_CHARS (e.g. "²", "₁", "①", "٣", "５"):
    rev 6 skips it as a separator, where rev 4 yielded the empty run [i, i) forever (a silent hang). rev 4 terminates
    on a text iff it holds no such char, and on every such text this is rev 4's path step for step (audit rev 5 M1).
    It also matches the scorer: tasks._NUM's \\d does not match "²". (Rebinds the global checkpoints() calls.)"""
    i, n = 0, len(text)
    while i < n:
        if text[i].isdigit() or (text[i] == "." and i + 1 < n and text[i + 1].isdigit()):
            j = i
            while j < n and text[j] in RUN_CHARS:
                j += 1
            if j == i:                              # a non-ASCII digit: a separator (rev 4 hung here)
                i += 1
                continue
            yield i, j, (j < n) or closed_all
            i = j
        else:
            i += 1


_VC_ATTR = "_bc_view_cache"


class ViewCache:
    """checkpoints() + known_at() of ONE append-only live text (an IncText: text only grows, ends[-1] == len(text)),
    kept across calls. Exactness (README "Rev 5"):
      * a digit run [s, e) with e < len(text) is closed by text[e] (not in RUN_CHARS) and never changes; its sign
        lookback, NUM matches, values and eq prefix (text before the match start) only read text[:e];
      * the full scan of _runs reaches i = e after every run, so it can resume at the end of the last closed run;
        positions skipped before an open run or a trailing "." are re-scanned on the next call;
      * known_at(c, ends) is the first token with ends > c: fixed once ends[-1] > c (ends only grows), which holds
        for every closed run (c = e < len(text) = ends[-1]) and every line close (a "\\n" index);
      * the open run at the text end (closed only by closed_all) and the last line group are computed per call."""

    def __init__(self):
        self.src = ""                 # the text of the last call (the cache is valid for its extensions only)
        self.n_ends = 0
        self.last_end = 0
        self.pos = 0                  # resume point of the run scan (every char before it is decided)
        self.open: Optional[Tuple[int, int]] = None       # (start, scanned end) of the run touching the text end
        self.any: List[Tuple[Fraction, int]] = []          # closed numbers (value, known_at), rule "any"
        self.eq: List[Tuple[Fraction, int]] = []           # the subset after "=" (rule "eq")
        self.line: List[Tuple[Fraction, int]] = []         # closed line groups emitted so far (rule "line")
        self.lcur: Optional[Tuple[Fraction, int]] = None   # (value, match start) of the last number not yet emitted
        self.nls: List[int] = []                           # "\n" positions
        self.nl_scan = 0
        self.first: Dict[Fraction, Tuple[int, int]] = {}   # value -> (t of its FIRST number, max t up to it)
        self.tmax: Optional[int] = None

    def valid(self, text: str, ends: Sequence[int]) -> bool:
        # ends must extend the cached ends too. Only the count and the last cached entry are checked, not the whole
        # prefix: an in-place edit of an IncText that kept the text but changed an earlier ends entry would go
        # unseen. The Engine never does that (IncText only appends; clone, park / re-admit and pre rows each build a
        # NEW IncText: bc_mlx _new_live, run, _clone), so the check is a guard, not a proof (audit N1).
        return (len(ends) >= self.n_ends and len(text) >= len(self.src) and text.startswith(self.src)
                and (self.n_ends == 0 or ends[self.n_ends - 1] == self.last_end))

    def _nl_after(self, st: int) -> int:
        """Index of the first "\\n" at or after `st` in the text scanned so far, -1 if none."""
        import bisect
        k = bisect.bisect_left(self.nls, st)
        return self.nls[k] if k < len(self.nls) else -1

    def _line_step(self, cur, line_out: list, v, st: int, ends):
        """checkpoints(rule="line")'s loop for one more number (v, st); returns the new pending number."""
        if cur is not None:
            le = self._nl_after(cur[1])
            if le != -1 and st > le:
                line_out.append((cur[0], known_at(le, ends)))
        return (v, st)

    def _parse_run(self, text: str, s: int, e: int):
        """[(value, match start, eq?)] of the run [s, e) (checkpoints' body: sign lookback, NUM matches, eq prefix)."""
        start = s - 1 if (s > 0 and text[s - 1] == "-" and (s == 1 or text[s - 2] in _SIGN_OK)) else s
        out = []
        for m in NUM.finditer(text[start:e]):
            v = num_value(m.group(0))
            if v is None:
                continue
            st = start + m.start()
            out.append((v, st, bool(_EQ_PREFIX.search(text[max(0, st - 24):st]))))
        return out

    def _close(self, text: str, ends, s: int, e: int):
        ka = known_at(e, ends)
        for v, st, is_eq in self._parse_run(text, s, e):
            self.any.append((v, ka))
            self.tmax = ka if self.tmax is None else max(self.tmax, ka)
            if v not in self.first:
                self.first[v] = (ka, self.tmax)
            if is_eq:
                self.eq.append((v, ka))
            self.lcur = self._line_step(self.lcur, self.line, v, st, ends)

    def advance(self, text: str, ends: Sequence[int]) -> None:
        n = len(text)
        k = text.find("\n", self.nl_scan)
        while k != -1:
            self.nls.append(k)
            k = text.find("\n", k + 1)
        self.nl_scan = n
        i = self.pos
        if self.open is not None:                   # continue the run that touched the old end
            s, j = self.open
            while j < n and text[j] in RUN_CHARS:
                j += 1
            if j == n:
                self.open = (s, j)
                i = n                               # still open: nothing after it
            else:
                self.open = None
                self._close(text, ends, s, j)
                i = j
        while i < n:
            c = text[i]
            if c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit()):
                j = i
                while j < n and text[j] in RUN_CHARS:
                    j += 1
                if j == i:                          # a non-ASCII digit: a separator, as in _runs (fixed: no lookahead)
                    i += 1
                    continue
                if j == n:
                    self.open = (i, j)
                    i = n
                    break
                self._close(text, ends, i, j)
                i = j
            elif c == "." and i + 1 == n:           # may start a run once a digit follows: decide next call
                break
            else:
                i += 1
        self.pos = i if self.open is None else n
        self.src, self.n_ends, self.last_end = text, len(ends), (ends[-1] if ends else 0)

    def index(self, nums_tail: Sequence[Tuple[Fraction, int]]) -> Dict[Fraction, Tuple[int, int]]:
        """value -> (t of its first entry in nums, max t over nums up to that entry) for nums = self.any + nums_tail
        (a copy: a view's index never changes after it is made)."""
        idx = dict(self.first)
        tm = self.tmax
        for v, t in nums_tail:
            tm = t if tm is None else max(tm, t)
            if v not in idx:
                idx[v] = (t, tm)
        return idx

    def views(self, text: str, ends: Sequence[int], rule: str, closed_all: bool):
        """(cps, nums, nums index) exactly as text_view builds cps / nums: [(value, known_at)] under `rule` and under
        "any"; the index is ViewCache.index of nums (bc_core._pool_check's fast path)."""
        tail = []                                   # the open run, closed by the finish
        if closed_all and self.open is not None:
            tail = self._parse_run(text, self.open[0], len(text))
        n_ka = known_at(len(text), ends)
        ntail = [(v, n_ka) for v, _, _ in tail]
        any_ = self.any + ntail
        idx = self.index(ntail)
        if rule == "end":
            return [], any_, idx
        if rule == "any":
            return list(any_), any_, idx
        if rule == "eq":
            return self.eq + [(v, n_ka) for v, _, e in tail if e], any_, idx
        if rule != "line":
            raise ValueError(f"unknown checkpoint rule {rule!r}")
        line = list(self.line)
        cur = self.lcur
        for v, st, _ in tail:
            cur = self._line_step(cur, line, v, st, ends)
        if cur is not None:
            le = self._nl_after(cur[1])
            if le != -1:
                line.append((cur[0], known_at(le, ends)))
            elif closed_all:
                line.append((cur[0], known_at(len(text), ends)))
        return line, any_, idx


def inc_text_view(inc: "IncText", rule: str, final: Optional[Fraction], finished: bool, **kw) -> BranchView:
    """text_view(inc.text, inc.ends, rule, final, finished) with the parse kept on the IncText (ViewCache): equal
    BranchView; per call it parses only the new chars (plus C-speed list / dict copies of the parsed numbers) instead of
    re-parsing the whole text. A text that is not a live IncText's (ends[-1] !=
    len(text)) or does not extend the cached one takes the reference path / a fresh cache."""
    text, ends = inc.text, inc.ends
    if rule not in RULES:
        raise ValueError(f"unknown checkpoint rule {rule!r}")
    if not ends or ends[-1] != len(text):
        return text_view(text, ends, rule, final, finished, **kw)
    vc = inc.__dict__.get(_VC_ATTR)
    if vc is None or not vc.valid(text, ends):
        vc = ViewCache()
        setattr(inc, _VC_ATTR, vc)
    vc.advance(text, ends)
    cps, nums, idx = vc.views(text, ends, rule, finished)
    bv = BranchView(cps, nums, len(ends), final, finished, **kw)
    bv._bc_first = idx                              # not a dataclass field: BranchView equality ignores it
    return bv


_pool_check_rev4 = _pool_check


def _pool_check(v, tv: int, B: BranchView, lag: int):
    """rev 4's _pool_check (the module global detect / confirm_times / resolve_majority call), O(1) on a view that
    carries its nums index (inc_text_view): rev 4 scans B.nums in order, stops at the first entry with t > deadline
    and returns the first entry equal to v before that, so v is found iff its FIRST entry p has max(t[0..p]) <=
    deadline, at max(t[p], tv); "anywhere in nums" is "v in index". Other views: rev 4's loop."""
    idx = getattr(B, "_bc_first", None)
    if idx is None or type(v) is not Fraction:
        return _pool_check_rev4(v, tv, B, lag)
    dl = tv + lag
    if B.finished and B.n_gen <= dl:
        found = v in idx or _same(B.final, v)
        return True, found, max(B.n_gen, tv)
    if B.n_gen >= dl:
        hit = idx.get(v)
        if hit is not None and hit[1] <= dl:
            return True, True, max(hit[0], tv)
        return True, False, dl
    return False, False, None

def view_cache_mode(env=None):
    """BC_VIEW_CACHE -> (mode, every): "1" (default) cached, "0" rev 4's full re-parse, "check:N" cached and compared
    with the full parse (views and the nums index) on every N-th view. A bad value raises BC_FAIL (branch_compare
    validates it at startup, audit N3)."""
    m = (os.environ if env is None else env).get("BC_VIEW_CACHE", "1").strip()
    if m in ("", "1"):
        return "1", 0
    if m == "0":
        return "0", 0
    if m.startswith("check:") and m[6:].isdigit() and int(m[6:]) > 0:
        return "check", int(m[6:])
    raise RuntimeError(f"BC_FAIL BC_VIEW_CACHE={m!r}: use 1, 0 or check:N")
# BC_SPEEDUP_END

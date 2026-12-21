"""Auto-scored reasoning tasks for the steering-instead-of-thinking pilot: local loaders, answer extraction,
exact-match scorers, and fixed fit / val / test splits.

No network: every loader reads a LOCAL file (.jsonl, .json or .parquet) given on the CLI. README.md lists the HF dataset
ids to download.

Tasks
    gsm8k    fields `question`, `answer` (gold = the text after the last "####"). Fit/val pool = the train file,
             test pool = the test file.
    math500  fields `problem`, and `answer` (MATH-500) or `solution` (MATH train; gold = the last \\boxed{} of the
             solution when there is no `answer` field). Fit/val pool = a MATH *train* file, test pool = MATH-500.
    math_l5  Hendrycks MATH, Level 5 only: fields `problem`, `solution`, `level` ("Level 5"), `type`. Fit/val pool = the
             MATH train file filtered to Level 5; test pool = the MATH *test* file filtered to Level 5, EXCLUDING every
             item whose problem text matches a MATH-500 problem (`--exclude-data`; match = `_qkey`: whitespace
             collapsed, lower-cased, exact). Hendrycks MATH has no ids, so test ids are `test:<row>` of the test file.

Prediction = the content of the LAST \\boxed{...} (or \\fbox{...}) in the answer text (the thinking trace is never
scored). GSM8K falls back to the last number in the answer text when there is no box (recorded as
`extract="last_number"`); MATH does not fall back (`extract="none"`, scored wrong).

Normalisation (ours; documented limitations in README.md):
    gsm8k    numeric: drop LaTeX separators (`{,}` `\\,` `\\!` ...) FIRST, then `,` `$` `%` whitespace, `\\text{..}`
             units and a trailing `.`; parse `a`, `a.b`, `-a`, `a/b`, `[-]\\frac{a}{b}`; correct iff the two values are
             equal as exact fractions.
    math500  string: `normalize_math` (our own implementation; ideas from lm_eval 0.4.8 hendrycks_math/utils.py read
             locally, see its docstring): \\left/\\right, \\displaystyle, separators/spacing, dfrac/tfrac, degrees, `$`,
             `\\%`, a trailing unit `\\text{cm}` after a number, `\\text{}` wrappers, a leading `x =`, letter choices
             `\\text{(C)}` = `(C)` = `C`, `\\sqrt2` = `\\sqrt{2}`, `\\frac12` = `\\frac{1}{2}`, `a/b` = `\\frac{a}{b}`,
             `x^{2}` = `x^2`, `\\frac{-a}{b}` = `-\\frac{a}{b}`, trailing `.`, whitespace, `.5` = `0.5`, `5.0` = `5`;
             correct iff the strings are equal, or both parse as numbers with equal values. No symbolic equivalence
             (`\\sqrt{8}` vs `2\\sqrt{2}`, reordered sets/intervals, equivalent expressions are WRONG).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

TASKS = ("gsm8k", "math500", "math_l5")
MATH_LIKE = ("math500", "math_l5")


def scorer_task(task: str) -> str:
    """The answer scorer of a task (math_l5 is scored exactly like math500)."""
    return "math500" if task in MATH_LIKE else task
DEFAULT_PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


# ------------------------------------------------------------------------------------------------------------ loading
def read_records(path: str) -> List[dict]:
    if path.endswith(".jsonl"):
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()]
    if path.endswith(".json"):
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, list) else d["data"]
    if path.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"unsupported data file {path!r} (.jsonl | .json | .parquet)")


def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def subjects(path: str) -> Optional[set]:
    """MATH subjects in a fit/val pool file (field `type` or `subject`), or None if the file has neither field."""
    recs = read_records(path)
    vals = {str(r.get("type") or r.get("subject")) for r in recs if (r.get("type") or r.get("subject"))}
    return vals or None


def gsm8k_gold(answer: str) -> str:
    if "####" not in answer:
        raise ValueError("GSM8K answer without '####'")
    return answer.rsplit("####", 1)[1].strip().replace(",", "")


def load_items(task: str, path: str, pool: str) -> List[dict]:
    """-> [{id, question, gold}] in file order. `pool` ("fitval" | "test") prefixes ids of files without ids."""
    recs = read_records(path)
    out = []
    for i, r in enumerate(recs):
        if task == "gsm8k":
            out.append(dict(id=f"{pool}:{i}", question=str(r["question"]).strip(), gold=gsm8k_gold(str(r["answer"]))))
        elif task in MATH_LIKE:
            if task == "math_l5" and str(r.get("level", "")).strip() != "Level 5":
                continue
            gold = r.get("answer")
            if gold is None or (isinstance(gold, float) and np.isnan(gold)):
                gold = last_boxed(str(r["solution"]))
            if gold is None:
                continue                                   # MATH train item without a boxed answer: unusable
            iid = r.get("unique_id") or f"{pool}:{i}"
            out.append(dict(id=str(iid), question=str(r["problem"]).strip(), gold=str(gold).strip()))
        else:
            raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    ids = [o["id"] for o in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate item ids")
    return out


def exclude_overlap(items: Sequence[dict], exclude: Sequence[dict]) -> Tuple[List[dict], int]:
    """Drop items whose question matches any `exclude` question (`_qkey`: whitespace collapsed, lower-cased)."""
    ex = {_qkey(e["question"]) for e in exclude}
    keep = [it for it in items if _qkey(it["question"]) not in ex]
    return keep, len(items) - len(keep)


def count_level(path: str, level: int = 5) -> int:
    """Items of a MATH-style file at `level` (field `level`: int 5 in MATH-500, "Level 5" in Hendrycks MATH)."""
    return sum(str(r.get("level", "")).strip() in (str(level), f"Level {level}") for r in read_records(path))


def half_width_for_n(n: int, p_disc: float = 0.5, z: float = 1.96) -> float:
    """Normal-approximation half-width of the paired accuracy-difference CI at n items and discordance p_disc."""
    import math
    return z * math.sqrt(p_disc / n)


def n_for_ci(p_disc: float, half_width: Optional[float] = None, z: float = 1.96) -> int:
    """Test-set size for a paired item-level 95% CI of an accuracy difference (the step-0 gate's CI).
    d_i = on_i - off_i is in {-1, 0, 1}, so E[d^2] = p_disc (the discordant-item share) and
    Var(d) = p_disc - (E d)^2 <= p_disc; the normal-approximation half-width is therefore <= z * sqrt(p_disc / n), and
    n = ceil(z^2 * p_disc / h^2). Default h = half_width_for_n(300, 0.5) = 0.080: the half-width of step 0's design
    (n_test = 300 at the worst case p_disc = 0.5). (ci_size.py additionally floors n at step 0's n.)"""
    import math
    h = half_width_for_n(300, 0.5, z) if half_width is None else float(half_width)
    p = min(max(float(p_disc), 1e-6), 1.0)
    return max(1, int(math.ceil(z * z * p / (h * h) - 1e-9)))   # -1e-9: float noise at integers


def user_prompt(question: str, suffix: str = DEFAULT_PROMPT_SUFFIX) -> str:
    return question.rstrip() + ("\n\n" + suffix if suffix else "")


# ------------------------------------------------------------------------------------------------------------- splits
def _qkey(q: str) -> str:
    return re.sub(r"\s+", " ", q).strip().lower()


def make_splits(fit_pool: Sequence[dict], test_pool: Sequence[dict], n_fit: int, n_val: int, n_test: int,
                seed: int) -> dict:
    """Deterministic: ids sorted, permuted with numpy default_rng(seed); fit = first n_fit, val = next n_val of the
    fit/val pool after dropping items whose question also occurs in the test pool (leak guard); test = first n_test
    of the permuted test pool (all of it if n_test <= 0 or larger than the pool)."""
    test_q = {_qkey(it["question"]) for it in test_pool}
    clean = sorted(it["id"] for it in fit_pool if _qkey(it["question"]) not in test_q)
    n_leak = len(fit_pool) - len(clean)
    if n_fit + n_val > len(clean):
        raise ValueError(f"n_fit + n_val = {n_fit + n_val} > {len(clean)} usable fit/val items")
    rng = np.random.default_rng(seed)
    perm = [clean[j] for j in rng.permutation(len(clean))]
    tids = sorted(it["id"] for it in test_pool)
    tperm = [tids[j] for j in np.random.default_rng(seed + 1).permutation(len(tids))]
    n_test = len(tids) if n_test <= 0 else min(n_test, len(tids))
    return dict(seed=seed, fit=perm[:n_fit], val=perm[n_fit:n_fit + n_val], test=tperm[:n_test],
                n_fit_pool=len(fit_pool), n_test_pool=len(test_pool), n_dropped_test_overlap=n_leak)


# ----------------------------------------------------------------------------------------------------------- extract
def _boxed_contents(text: str) -> List[str]:
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*", text):
        j = m.end()
        if j < len(text) and text[j] == "{":
            depth, k = 0, j
            while k < len(text):
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        out.append(text[j + 1:k])
                        break
                k += 1
        else:                                   # "\boxed 5" form: up to whitespace / $
            mm = re.match(r"([^\s$]+)", text[j:])
            if mm and m.group(0).startswith("\\boxed "):
                out.append(mm.group(1))
    return out


def last_boxed(text: str) -> Optional[str]:
    b = _boxed_contents(text or "")
    return b[-1].strip() if b else None


# A number in free text: a thousands-grouped number ("1,234.5", never followed by another digit or a ",ddd" group),
# else a plain integer / decimal. A trailing comma or full stop is never part of the match ("18," -> "18").
_NUM = re.compile(r"-?(?<![\d,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d]|,\d)|-?\d+(?:\.\d+)?|-?\.\d+")


_THOUSANDS_SEP = ("{,}", "\\,", "\\!", "\\ ", "\\;", "\\:")   # LaTeX thousands separators / thin spaces


def _strip_seps(t: str) -> str:
    """Remove LaTeX separators BEFORE plain commas, so "1{,}000" -> "1000" (not "1{}000" -> "000")."""
    for sep in _THOUSANDS_SEP:
        t = t.replace(sep, "")
    return t


def last_number(text: str) -> Optional[str]:
    m = _NUM.findall(_strip_seps(text or ""))
    return m[-1] if m else None


def parse_number(s: Optional[str]) -> Optional[Fraction]:
    if s is None:
        return None
    t = _strip_seps(s.strip())
    t = re.sub(r"\\(?:text|mathrm|textbf|mbox)\{[^{}]*\}", "", t)
    t = t.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    t = t.replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\.?", t):   # commas ONLY as thousands groups ("1,234.5");
        t = t.replace(",", "")                                    # "3,5,7" / "-2,1" stay unparsed (not numbers)
    t = t.rstrip(".")
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    m = (re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", t) or re.fullmatch(r"(-?)(-?\d+)/(-?\d+)", t))
    try:
        if m:
            den = int(m.group(3))
            if not den:
                return None
            v = Fraction(int(m.group(2)), den)
            return -v if m.group(1) else v
        if re.fullmatch(r"-?\d+(?:\.\d+)?|-?\.\d+", t):
            return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _fix_fracs(s: str) -> str:
    # \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}, \frac{1}2 -> \frac{1}{2}, \frac\pi4 -> \frac{\pi}{4}
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\\[a-zA-Z]+)(\d)", r"\\frac{\1}{\2}", s)
    return s


def _fix_sqrt(s: str) -> str:
    """\\sqrt2 -> \\sqrt{2}, \\sqrt x -> \\sqrt{x} (single character argument), as the MATH convention."""
    return re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)


_UNIT_TAIL = re.compile(r"^(.*?[0-9}])\s*\\(?:text|mbox|mathrm)\{\s*[A-Za-z][A-Za-z .]*\}(?:\^\{?[0-9]\}?)?$")
_CHOICE = re.compile(r"^\(?\s*([A-E])\s*\)?$")


def normalize_math(s: Optional[str]) -> Optional[str]:
    """Our own MATH answer normalisation. Its ideas (fix_sqrt, remove_right_units, fix_fracs, a/b -> frac, short
    `k =` prefix removal, \\left/\\right, degrees, \\$, \\%) follow lm_eval 0.4.8 `tasks/hendrycks_math/utils.py`
    (`strip_string`), READ FROM THE LOCAL FILE (sha256 8332e42f...); it is a re-implementation with deliberate changes,
    not a copy: units are removed only as a trailing \\text{<letters>} after a number (lm_eval splits at any
    "\\text{ ", which accepts "\\frac12\\text{ or }0.5"), plus letter choices, ^{x} -> ^x, \\frac{-a}{b} -> -\\frac{a}{b},
    \\displaystyle, and numeric equality in `is_correct`."""
    if s is None:
        return None
    t = str(s).strip().replace("\n", "")
    t = t.replace("\\\\", "\\") if "pmatrix" not in t and "matrix" not in t else t
    t = t.replace("\\left", "").replace("\\right", "")
    t = t.replace("\\displaystyle", "").replace("\\textstyle", "")
    t = _strip_seps(t)
    for sp in ("\\quad", "\\qquad", "~"):
        t = t.replace(sp, "")
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = re.sub(r"\^\s*\{?\\circ\}?", "", t).replace("°", "")
    t = t.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    t = t.strip()
    m = _UNIT_TAIL.match(t)                              # "5.4 \text{ cents}" -> "5.4"; "5\text{ cm}^2" -> "5"
    if m:
        t = m.group(1)
    t = re.sub(r"\\(?:text|textbf|mbox|mathrm)\{\s*([^{}]*?)\s*\}", r"\1", t)
    t = re.sub(r"^[a-zA-Z]\s*=\s*", "", t)               # "x = 5" -> "5"
    t = t.rstrip(".").strip()
    c = _CHOICE.match(t)                                 # "\text{(C)}" / "(C)" / "C" -> "C"
    if c:
        return c.group(1)
    t = _fix_sqrt(t)
    t = re.sub(r"\s+", "", t)
    t = _fix_fracs(t)
    t = re.sub(r"\^\{([^{}])\}", r"^\1", t)              # x^{2} -> x^2
    # \frac{-35}{9} -> -\frac{35}{9}, only at the start or after = + * / ( [ , (never after a variable:
    # x\frac{-1}{2} must not become x-\frac{1}{2})
    t = re.sub(r"(^|[=+*/(\[,])\\frac\{-([^{}]+)\}\{([^{}]+)\}", r"\1-\\frac{\2}{\3}", t)
    t = re.sub(r"^(-?\d+)/(\d+)$", r"\\frac{\1}{\2}", t)                    # 1/2 -> \frac{1}{2}
    t = re.sub(r"(^|[^\d])\.(\d)", r"\g<1>0.\2", t)       # ".5" -> "0.5"
    if re.fullmatch(r"-?\d+\.0+", t):
        t = t.split(".")[0]
    return t


def extract_prediction(task: str, answer_text: str) -> Tuple[Optional[str], str]:
    b = last_boxed(answer_text)
    if b is not None:
        return b, "boxed"
    if task == "gsm8k":
        n = last_number(answer_text)
        if n is not None:
            return n, "last_number"
    return None, "none"


def _is_list(s: str) -> bool:
    """Several numbers separated by "," or ";" (after removing thousands-grouped numbers): a list, not one answer."""
    t = _strip_seps(s)
    nums = _NUM.findall(t)
    return len(nums) > 1 and bool(re.search(r"[,;]", _NUM.sub("#", t)))


def is_correct(task: str, pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    if task == "gsm8k":
        p, g = parse_number(pred), parse_number(gold)
        if p is None and not _is_list(pred):
            n = last_number(pred)                        # "\boxed{18 dollars}" -> 18; never "\boxed{3, 5, 7}" -> 7
            p = parse_number(n) if n is not None else None
        return p is not None and g is not None and p == g
    if _math_eq(pred, gold):
        return True
    return _list_match(pred, gold)


def _math_eq(pred: str, gold: str) -> bool:
    pn, gn = normalize_math(pred), normalize_math(gold)
    if pn == gn:
        return True
    p, g = parse_number(pn), parse_number(gn)
    return p is not None and g is not None and p == g


def _split_list(s: str) -> Optional[List[str]]:
    """Top-level comma-separated items of an unordered answer list ("3, 5, 7"), or None. Answers wrapped in or
    containing brackets/parens/braces (intervals, tuples, coordinates, sets with \\{ \\}) are NOT split: their order
    can matter. Thousands separators are removed first, so "1{,}000" is one item."""
    t = _strip_seps(str(s)).strip().strip("$").strip()
    if re.search(r"[()\[\]]|\\[{}]|\\(left|right|langle|rangle)", t) or "," not in t:
        return None
    items, depth, cur = [], 0, ""
    for ch in t:                                         # split only at commas outside LaTeX {...} groups
        depth += (ch == "{") - (ch == "}")
        if ch == "," and depth == 0:
            items.append(cur.strip()); cur = ""
        else:
            cur += ch
    items.append(cur.strip())
    if len(items) < 2 or any(not x for x in items):
        return None
    if all(re.fullmatch(r"\d{3}", x) for x in items[1:]) and re.fullmatch(r"-?\d{1,3}", items[0]):
        return None                                      # "1,000" / "12,345": a grouped number, not a list
    return items


def _list_match(pred: str, gold: str) -> bool:
    """Order-insensitive list match (reviewer, user-approved 2026-11-30): equal-length multisets whose items pair up
    under `_math_eq`. Only used when BOTH answers are plain lists."""
    ps, gs = _split_list(pred), _split_list(gold)
    if ps is None or gs is None or len(ps) != len(gs):
        return False
    left = list(gs)
    for x in ps:
        j = next((i for i, y in enumerate(left) if _math_eq(x, y)), None)
        if j is None:
            return False
        left.pop(j)
    return True


def score(task: str, answer_text: Optional[str], gold: str) -> Dict[str, object]:
    task = scorer_task(task)
    if answer_text is None:                              # no answer produced (e.g. still thinking at the cap)
        return dict(pred=None, extract="no_answer", correct=False)
    pred, how = extract_prediction(task, answer_text)
    return dict(pred=pred, extract=how, correct=bool(is_correct(task, pred, gold)))

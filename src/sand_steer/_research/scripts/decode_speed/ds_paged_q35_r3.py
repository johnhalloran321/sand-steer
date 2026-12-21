"""decode_speed q35paged rev 3: the paged Qwen3.5 engine hardened against DS_PAGED_POOL_FULL (ds_paged_q35.py, rev 2, live
and UNCHANGED: install() patches its class at runtime; nothing changes before install()).

DIAGNOSIS (engine35 on Qwen3.5-0.8B, leg g_pool_relief: BC_MEM_FAIL DS_PAGED_POOL_FULL, 84 blocks; agrees with the
independent report legg_dd/REPORT.md, class A):
  * leg g overcommitted by construction: kv_budget 53,680 against an explicit 2,688-token pool (84 blocks)
    (ds_check_q35paged.py:289-292);
  * relief runs only in _enforce_budget (ds_paged_q35.py:511 -> ds_paged.py:824), after an admission wave or a decode
    step; admission checks only the budget (bc_mlx.py:300-307), which never bound, so each relief-parked row was
    re-admitted a step later (15 parks by step 561) and the overflow finally landed INSIDE a re-admission _prefill
    (:411 / :462), where no relief runs. ParkBound's "no admission until the next decode step" does not help when the
    budget is slack: the row comes back one step later (rev 2's README claim "parks once" held only because the CPU
    test's kv_budget 700 bound; corrected).

HARDENING (install(); rev 2's default pool kv_budget - state_tok + 2 blocks / row is KEPT -- the lean runs are sized on
it):
  1. an explicit paged_pool_tokens below _pool_target_tokens() is REFUSED (DS_PAGED_FAIL) unless the caller passes
     paged_pool_below_target=True (CPU diagnostics only);
  2. pool-aware capacity: _capacity = max(blocks + state_tok, ceil(kv_budget x (used_blocks + rows) / NB / rows)). The
     second term (the pool's fill in budget units) is below the first at the default size (it is at most about avg
     blocks + one block, x kv_budget / pool; the first adds state_tok), so production is unchanged; under a smaller pool
     pool pressure becomes budget pressure -- admission is blocked, unpinned rows park by the budget rule -- so
     admission can no longer overcommit the pool;
  3. the production-safety rule for the default sizing (legg_dd item 4): an admission wave of k = admit_rows rows can
     allocate at most (kv_budget - k x state_tok) + k x its own prompt blocks, so the pool holds every wave iff each
     fresh prompt <= prompt_limit = (pool - (kv_budget - k x state_tok)) // k. sizing() computes it (0.8B: q35prof main
     176,820 of a 179,200 pool -> 1,184 tokens; q35prof retry (loopfix's retry profile) 86,820 of 88,928 -> 1,024
     tokens, the lowest of all 0.8B profiles); _prefill REFUSES a fresh prompt above it
     (DS_PAGED_FAIL, loud, before any block is allocated). Re-admitted parked rows are budget-charged at their real
     capacity (sm_park) and exempt.
     k = the effective admission width: min(admit_rows, q35prof / q35xl's admission cap when it is active).
install() also registers paged35 and adds THIS file and the rev 3 driver (ds_check_q35paged_r3.py: it defines the
engine35 legs; rev 3.1, audit M1) to its fingerprint, so rev 2's kernel35 / engine35 files are stale under rev 3.1."""
from __future__ import annotations

import functools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# python -I from the repo or from the patch tree: this directory first, then $DS_ROOT's (the live repo's) decode_speed
_ROOT = os.environ.get("DS_ROOT") or os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (os.path.join(_ROOT, "scripts", "decode_speed"), HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import ds_paged_q35 as PQ                    # noqa: E402  (bootstraps ds_paths)
import ds_paged as DP                        # noqa: E402

R3_FILE = os.path.abspath(__file__)
R3_DRIVER = os.path.join(os.path.dirname(R3_FILE), "ds_check_q35paged_r3.py")      # rev 3.1 (audit M1)
STATE_TOK_08B = 1590
_SAVED: dict = {}
PROMPT_RULE = dict(on=True)          # rule 3 switch: only the synthetic memory legs (cap-length FRESH prompts) turn it off


from contextlib import contextmanager    # noqa: E402


@contextmanager
def prompt_rule_off(why: str):
    """Rule 3 off for the duration (ds_check_q35paged_r3's mem step: its cap-length rows are synthetic stand-ins for
    re-admitted rows, sized to the fail line; a POOL_FULL there is a measured failure, not a hidden one)."""
    old = PROMPT_RULE["on"]
    PROMPT_RULE.update(on=False, why=why)
    try:
        yield
    finally:
        PROMPT_RULE.update(on=old, why=None)


def sizing(kv_budget: int, max_rows: int, admit_rows: int, state_tok: int = STATE_TOK_08B,
           bs: int = DP.DEFAULT_BLOCK, pool_tokens: int = None) -> dict:
    """The default pool (rev 2's rule, block-rounded as PagedKVMixin.run allocates it), the worst budget-admissible
    allocation before a wave's own prompt blocks (kv_budget - k x state_tok) and the per-prompt limit that keeps every
    wave inside the pool."""
    k = max(1, min(int(admit_rows), int(max_rows)))
    target = max(int(kv_budget) - int(state_tok), bs) + 2 * int(max_rows) * bs
    pool = (-(-int(pool_tokens or target) // bs)) * bs
    worst = int(kv_budget) - k * int(state_tok)
    limit = (pool - worst) // k // bs * bs
    return dict(pool=pool, target=target, worst_admissible=worst, admit=k, prompt_limit=limit)


def sizing_problems(kv_budget: int, max_rows: int, admit_rows: int, max_prompt: int, state_tok: int = STATE_TOK_08B,
                    bs: int = DP.DEFAULT_BLOCK, pool_tokens: int = None) -> list:
    """Why (budget, rows, admit, longest fresh prompt, pool) could reach DS_PAGED_POOL_FULL; [] = it cannot."""
    z = sizing(kv_budget, max_rows, admit_rows, state_tok, bs, pool_tokens)
    out = []
    if pool_tokens and int(pool_tokens) < z["target"]:
        out.append(f"pool {pool_tokens} < the default sizing {z['target']}")
    if int(max_prompt) > z["prompt_limit"]:
        out.append(f"prompts up to {max_prompt} > the limit {z['prompt_limit']} (pool {z['pool']}, worst admissible "
                   f"{z['worst_admissible']} + {z['admit']} prompts)")
    return out


def capacity(self, caches) -> int:
    """Rule 2: max(real blocks + state, the pool's fill in budget units)."""
    v = self._pv(caches)
    n = len(v.tables) if v is not None else 0
    if not n:
        return 0
    real = -(-v.alloc_tokens() // n) + self.state_tok
    P = self.pool
    if P is None or not P.NB:
        return real
    press = -(-int(self.kv_budget) * (P.used_blocks() + n) // (P.NB * n))
    if press > real:
        self.stats["paged_pool_pressure"] = self.stats.get("paged_pool_pressure", 0) + 1
    return max(real, press)


def _wrap_init(orig):
    @functools.wraps(orig)
    def __init__(self, *a, paged_pool_below_target: bool = False, **kw):
        orig(self, *a, **kw)
        tgt = self._pool_target_tokens()
        below = self.paged_pool_tokens < tgt
        if below and not paged_pool_below_target:
            raise DP.PagedFail(f"DS_PAGED_FAIL paged_pool_tokens {self.paged_pool_tokens} < the default sizing {tgt} "
                               f"(kv_budget {self.kv_budget}): admission could overcommit the pool (rule 1)")
        k = min(int(self.admit_rows), PQ._admission_k() or int(self.admit_rows))     # q35prof's cap narrows waves
        z = sizing(self.kv_budget, self.max_rows, k, self.state_tok, self.paged_bs, self.paged_pool_tokens)
        self.paged_prompt_limit = z["prompt_limit"]
        self.stats.update(paged_r3=1, paged_prompt_limit=z["prompt_limit"], paged_pool_below_target=bool(below))
    return __init__


def _wrap_prefill(orig):
    @functools.wraps(orig)
    def _prefill(self, specs):
        lim = self.__dict__.get("paged_prompt_limit")
        if lim is not None and PROMPT_RULE["on"] and not self.stats.get("paged_pool_below_target"):
            long = [s for s in specs if s.resume is None and len(s.tokens) > lim]
            if long:
                raise DP.PagedFail(f"DS_PAGED_FAIL a fresh prompt of {max(len(s.tokens) for s in long)} tokens > the "
                                   f"pool's prompt limit {lim} (rule 3; pool {self.paged_pool_tokens}, kv_budget "
                                   f"{self.kv_budget}, admit_rows {self.admit_rows})")
        return orig(self, specs)
    return _prefill


def install():
    """Apply rules 1-3 to ds_paged_q35.PagedQ35Mixin (process-wide, idempotent), register paged35 and add this file to
    its fingerprint. -> the ds_speedups module."""
    DS = PQ.register()
    C = PQ.PagedQ35Mixin
    if not _SAVED:
        _SAVED.update(init=C.__dict__["__init__"], cap=C.__dict__["_capacity"], prefill=C.__dict__["_prefill"])
        C.__init__ = _wrap_init(_SAVED["init"])
        C._capacity = capacity
        C._prefill = _wrap_prefill(_SAVED["prefill"])
        C._ds_r3 = True
    for f in (R3_FILE, R3_DRIVER):
        if f not in DS.FP_FILES[PQ.SWITCH]:
            DS.FP_FILES[PQ.SWITCH] = tuple(DS.FP_FILES[PQ.SWITCH]) + (f,)
    return DS


def uninstall() -> None:
    import ds_speedups as DS
    if _SAVED:
        C = PQ.PagedQ35Mixin
        C.__init__, C._capacity, C._prefill = _SAVED["init"], _SAVED["cap"], _SAVED["prefill"]
        del C._ds_r3
        if PQ.SWITCH in DS.FP_FILES:
            DS.FP_FILES[PQ.SWITCH] = tuple(f for f in DS.FP_FILES[PQ.SWITCH] if f not in (R3_FILE, R3_DRIVER))
        _SAVED.clear()


def installed() -> bool:
    return bool(_SAVED)


def main(argv=None) -> int:
    """`launch <ds_launch args>`: ds_launch.main with paged35 registered AND rev 3 installed."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "launch":
        print("usage: ds_paged_q35_r3.py launch <ds_launch args>", flush=True)
        return 2
    install()
    import ds_launch
    return int(ds_launch.main(argv[1:]) or 0)


if __name__ == "__main__":
    sys.exit(main())

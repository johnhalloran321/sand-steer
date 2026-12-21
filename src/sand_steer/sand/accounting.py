"""The two execution settings' accounting (paper Sec. "Execution settings and accounting"; the
current paper states only Eq. casc -- the live accounting is Algorithm 1's lockstep cost, from an earlier draft's
Eq. live and branch_compare's derivation).

    n_d = max(n_off, n_nud);  A = 1 if the drafts' extracted prediction strings agree (None never agrees)
    live:      tokens = n_off + n_nud + A min(n_on, n_d) + (1 - A) n_on;   steps = A n_d + (1 - A) max(n_d, n_on)
    Eq. casc:  tokens = n_off + n_nud + (1 - A) n_on;                      steps = n_d + (1 - A) n_on

Port of sand_models/sm_core.py:486-500 (`sand_res`: "tokens" = cascade, "tokens_par" / "steps_par" = live) and
branch_compare/bc_core.py:858-871 (`d_reference(strings=True)`), which equals `derive_d(.., "d2s", ..)`
(bc_core.py:798-805). In the cascade setting n_on is only known where the drafts disagree; live tokens then need it
only through min(n_on, n_d), which the live controller produces directly."""
from __future__ import annotations

from typing import Optional


def agree(off_pred: Optional[str], nudge_pred: Optional[str]) -> bool:
    return off_pred is not None and off_pred == nudge_pred


def live(n_off: int, n_nud: int, n_on: int, a: bool) -> dict:
    n_d = max(int(n_off), int(n_nud))
    if a:
        return dict(tokens=int(n_off) + int(n_nud) + min(int(n_on), n_d), steps=n_d)
    return dict(tokens=int(n_off) + int(n_nud) + int(n_on), steps=max(n_d, int(n_on)))


def casc(n_off: int, n_nud: int, n_on: Optional[int], a: bool) -> dict:
    n_d = max(int(n_off), int(n_nud))
    if a:
        return dict(tokens=int(n_off) + int(n_nud), steps=n_d)
    if n_on is None:
        raise ValueError("a fired question needs its thinking-on length")
    return dict(tokens=int(n_off) + int(n_nud) + int(n_on), steps=n_d + int(n_on))

"""te_ridge_all: numpy-only pieces of stage ridge_edit_all (the ridge_edit closed-form edit at ALL decoder layers).
Nothing here loads a model or touches MLX. The solve, rank truncation, clamp, moments, hashes and random controls are
ridge_edit's (te_ridge, imported, not copied); this module adds only what the all-layer version needs:

  * edit SITES: one per (layer, module). Site id sid = 2 * layer + slot, slot 0 = self_attn.o_proj (attention output
    added to the residual stream), slot 1 = the layer-OUTPUT site (mlp.down_proj for arms "down" / "downo", the
    residual state h_l for arm "resid"). Ascending sid = forward order (o_proj of layer l runs before down_proj of
    layer l, which runs before anything of layer l + 1).
  * ARMS (revision 1 ablation, user-approved): "down" = down_proj at every layer (28 sites), "downo" = down_proj +
    o_proj at every layer (56 sites), "resid" = untied residual edit h -> h + U V^T h at every layer (28 sites; keys =
    the layer output the hook sees, ridge_edit's "resid" key kind).
  * BLOCKS of `block` consecutive layers (default 4 -> 7 blocks for 28 layers): keys and the top-layer state are
    re-collected (teacher-forced fit pass with every earlier block's edits installed) once per block, not per layer.
  * the SPLIT RULE (block_shares): every site of block b takes the share 1 / N_rem(b) of the residual measured at the
    start of block b, N_rem(b) = number of sites in blocks >= b. Derivation (README "Split rule"): if every site
    realises its share exactly and pushes add linearly, the residual after block b is (1 - n_b / N_rem(b)) times the
    residual before it = N_rem(b+1) / N_rem(b) times it, so it telescopes to residual_0 * N_rem(b) / S at block b; block
    b then moves n_b / S of the ORIGINAL residual, every site exactly 1 / S, and the blocks sum to the full residual
    (the last block takes all that remains: n_last / N_rem = 1). With block size 1 and one site per layer this is
    exactly ridge_edit's spread_shares(mode="count") and, on a contiguous layer range, MEMIT Eq. 20's 1 / (L - l + 1).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

import te_ridge as RG

ARMS = ("down", "downo", "resid")
SLOT_O, SLOT_OUT = 0, 1


def arm_list(s: str) -> List[str]:
    arms = [x.strip() for x in str(s).split(",") if x.strip()]
    if not arms or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms):
        raise ValueError(f"arms {s!r}: choose distinct names from {ARMS}")
    return arms


def out_kind(arm: str) -> str:
    """ridge_edit key kind of the arm's layer-output site ("down" reads down_proj's input, "resid" the layer output)."""
    return "resid" if arm == "resid" else "down"


def sites(arm: str, n_layers: int) -> List[int]:
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r}")
    out = []
    for l in range(n_layers):
        if arm == "downo":
            out.append(2 * l + SLOT_O)
        out.append(2 * l + SLOT_OUT)
    return out


def site_of(sid: int, arm: str) -> Tuple[int, str]:
    """sid -> (layer, module) with module in {"o", "down", "resid"}."""
    l, slot = divmod(int(sid), 2)
    if slot == SLOT_O:
        if arm != "downo":
            raise ValueError(f"sid {sid} is an o_proj site but arm {arm!r} has none")
        return l, "o"
    return l, out_kind(arm)


def key_dim(module: str, d_model: int, d_ff: int, d_attn: int) -> int:
    return dict(down=d_ff, o=d_attn, resid=d_model)[module]


def blocks(n_layers: int, block: int) -> List[List[int]]:
    """Consecutive layer blocks [0..block-1], [block..2 block-1], ...; the last block may be shorter."""
    if block < 1:
        raise ValueError("block size must be >= 1")
    return [list(range(s, min(s + block, n_layers))) for s in range(0, n_layers, block)]


def block_sites(arm: str, n_layers: int, block: int) -> List[List[int]]:
    ss = sites(arm, n_layers)
    return [[s for s in ss if s // 2 in bl] for bl in blocks(n_layers, block)]


def block_shares(arm: str, n_layers: int, block: int) -> List[float]:
    """Per block: the share 1 / N_rem(b) every site of the block takes of the residual measured at the block's start."""
    bs = block_sites(arm, n_layers, block)
    tot = sum(len(b) for b in bs)
    out, done = [], 0
    for b in bs:
        out.append(1.0 / (tot - done))
        done += len(b)
    return out


def realised_fractions(arm: str, n_layers: int, block: int) -> List[float]:
    """Fraction of the ORIGINAL residual each site moves when every site realises its share exactly and pushes add
    linearly (the idealised schedule; 1 / S for every site). Used by the tests and the README."""
    bs = block_sites(arm, n_layers, block)
    sh = block_shares(arm, n_layers, block)
    rem, out = 1.0, []
    for b, s in zip(bs, sh):
        out += [rem * s] * len(b)
        rem *= 1.0 - s * len(b)
    return out


def posthoc(e: dict, k: int) -> dict:
    """Lower rank k' from an in-chain rank-k factor edit (te_ridge.truncate: U = top-k eigenvectors of the solve's
    metric, sorted by eigenvalue; V = dW^T U): U[:, :k'], V[:, :k'] is EXACTLY te_ridge.truncate(dW, U_full, k'), the
    metric-optimal rank-k' truncation of the same site's full solution. The chain's later blocks were refreshed with
    the rank-k edits, so the k' row is a post-hoc variant (README)."""
    if e["kind"] != "factors":
        raise ValueError("post-hoc rank needs a factor edit")
    k = int(k)
    if not 1 <= k <= e["U"].shape[1]:
        raise ValueError(f"post-hoc rank {k} outside 1..{e['U'].shape[1]}")
    return dict(kind="factors", U=np.ascontiguousarray(e["U"][:, :k]), V=np.ascontiguousarray(e["V"][:, :k]))


def edits_sha(edits: Dict[int, dict]) -> str:
    return RG.cfg_hash({str(int(s)): RG.edit_sha(e) for s, e in sorted(edits.items())})


def site_key(base: dict, arm: str, lam: float, k, sid: int, share: float, prev: Dict[int, dict]) -> str:
    """Content key of one site's fitted edit: the settings, the targets / selection (in `base`), the site, its share and
    the arrays of EVERY earlier block's edit (they determine the refreshed keys and top-layer state)."""
    return RG.cfg_hash(dict(base, arm=arm, lam=float(lam), k=str(k), sid=int(sid), share=float(share),
                            prev={str(int(q)): RG.edit_sha(e) for q, e in sorted(prev.items())}))


def n_refresh(n_layers: int, block: int) -> int:
    """Refresh passes per chain (block 0 reads the shared unedited capture)."""
    return len(blocks(n_layers, block)) - 1


def param_count(arm: str, n_layers: int, d_model: int, d_ff: int, d_attn: int, k=None) -> int:
    """Free parameters of an arm: dense (k None / "full") or rank-k factors U (D x k) + V (F x k) per site."""
    tot = 0
    for sid in sites(arm, n_layers):
        F = key_dim(site_of(sid, arm)[1], d_model, d_ff, d_attn)
        tot += d_model * F if k in (None, "full") else int(k) * (d_model + F)
    return tot

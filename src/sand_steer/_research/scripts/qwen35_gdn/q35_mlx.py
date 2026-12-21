"""qwen35_gdn MLX layer: branch_compare's decoder (bc_mlx.Engine) made Qwen3.5-correct, plus per-row residual pushes at
several layers and the per-row GDN-state injection; and the fit-time captures. Only this module touches MLX.

Why a subclass (each item verified in mlx_vlm 0.8.0 source; README "Engine on Qwen3.5"):
  * caches: mlx_vlm qwen3_5 make_cache (language.py:2041-2042) gives ArraysCache(size=2) on GDN layers (conv window,
    S) and KVCache on full-attention layers; generate/ar._make_cache (ar.py:973-975) keeps the ArraysCache and sets its
    left_padding, KVCache -> BatchKVCache. ArraysCache.filter GATHERS every state array with the index array
    (cache.py:1232-1240: `c[batch_indices]`) and ArraysCache.extend concatenates (cache.py:1242-1271), so the Engine's
    fork (filter with repeats), retire (filter keep) and admit (extend) give every branch its OWN conv window and S.
    A GDN layer whose conv window has the wrong batch size silently restarts from zeros (language.py:1189-1195), so
    every cache in the list must follow every filter / extend: the Engine applies them to the whole list.
  * capacity: bc_mlx.Engine._capacity reads caches[0].keys; on Qwen3.5 caches[0] is an ArraysCache (no keys) and
    _BaseCache.size() returns 0 (cache.py:197-204), so the KV budget would NEVER bind. Q35Engine._capacity reads the
    first BatchKVCache and adds the fixed per-row GDN state as KV-token equivalents (STATE_TOK).
  * forward: bc_mlx calls lm.model(x, caches) positionally; Qwen3_5Model.__call__'s 2nd positional parameter is
    inputs_embeds (language.py:1308-1317). And LanguageModel.__call__ keeps STATEFUL rope bookkeeping (_rope_deltas /
    _position_ids, language.py:1740-1850) whose batch size goes stale when rows fork / retire. Q35LM calls
    Qwen3_5Model with cache= and position_ids=None: every full-attention layer then takes its per-row positions from
    the BatchKVCache offsets (language.py:1056-1063: offsets[:, None] + arange(L)), which is what the LanguageModel path
    computes for text-only input (rope deltas 0). Logits = the tied embedding (config tie_word_embeddings true) or
    lm_head.
  * GDN injection (state_steer protocol): prefill input[:-1] (unsteered), fork, add coef * dS_l to S_l of each
    injected row (fp32 state, fp32 direction; state_steer.MLXStateLM._clone_inject's arithmetic, per-head coefficient
    (B, H)), run the last prompt token, decode with no re-injection. Conv windows and the attention KV untouched.
    A state-injected row is never parked (a re-prefill could not re-inject), exactly like a pushed row.
  * residual push: one bc_mlx.RowPush per layer used, weight alpha at the answer-start column only (push_k == 0).
  * admission (known, harmless): on an EMPTY batch bc_mlx.Engine.run sizes the first wave without the state term
    (cur_len = 0), so a first wave can be over-admitted by the state equivalents; _enforce_budget then parks unpushed
    rows right after the prefill (results unchanged). Real waves have short prompts (review rev 1 #4).
  * RNG: the per-row key hashes (seed, QUESTION id, stream) (meta["qid"]), so one question's rows may sit in any group.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

import q35_core as Q   # noqa: F401  (sys.path set up)
import bc_core as B
import bc_mlx as M


# ------------------------------------------------------------------------------------------------- model wrapper
class Q35LM:
    """Callable stand-in for the LanguageModel inside the Engine: model(x, caches) for prefill chunks, __call__(x,
    cache=) -> logits (B, T, V)."""

    def __init__(self, lm):
        self.lm = lm
        self._inner = lm.model
        args = getattr(lm, "args", None)
        self.tied = bool(getattr(args, "tie_word_embeddings", True))

    def model(self, x, caches):
        return self._inner(x, cache=caches)

    def __call__(self, x, cache=None):
        out = self._inner(x, cache=cache)
        if self.tied:
            return self._inner.embed_tokens.as_linear(out)
        return self.lm.lm_head(out)


def kv_slots(caches) -> int:
    """Allocated KV slots of the first batch KV cache (BatchKVCache grows in steps of 256)."""
    for c in caches:
        k = getattr(c, "keys", None)
        if k is not None:
            return int(k.shape[2])
    return 0


def dims_of(b) -> dict:
    """Per-row memory facts from the loaded model (no config file needed)."""
    layers = b.layers
    gdn = [i for i, L in enumerate(layers) if getattr(L, "is_linear", False)]
    la = layers[gdn[0]].linear_attn
    attn = [i for i in range(len(layers)) if i not in set(gdn)]
    sa = layers[attn[0]].self_attn
    Hv, Dv, Dk = int(la.num_v_heads), int(la.head_v_dim), int(la.head_k_dim)
    conv_dim, conv_k = int(la.conv_dim), int(la.conv_kernel_size)
    kvh, hd = int(sa.num_key_value_heads), int(getattr(sa, "head_dim", 0) or 0)
    if not hd:
        hd = int(sa.k_proj.weight.shape[0]) // kvh
    state = len(gdn) * (Hv * Dv * Dk * 4 + (conv_k - 1) * conv_dim * 2)
    kv_tok = len(attn) * 2 * kvh * hd * 2
    return dict(gdn=gdn, attn=attn, Hv=Hv, Dv=Dv, Dk=Dk, state_bytes=state, kv_token_bytes=kv_tok,
                state_tok=int(math.ceil(state / kv_tok)))


# ------------------------------------------------------------------------------------------------- engine
class Q35Engine(M.Engine):
    """bc_mlx.Engine on Qwen3.5 (module docstring). Row interventions via RowSpec.meta:
        meta["qid"]    question id (RNG key and record id)
        meta["resid"]  (layer, alpha) or None: alpha * vec[layer] at the answer-start column
        meta["state"]  {gdn_layer: coef} or None: S_l += coef * dS_l before the answer-start column
    A row with either has spec.push set (so it is never parked); spec.push's own alpha is not used."""

    def __init__(self, b, piece, stop_ids, seed, make_rec, vecs: Optional[Dict[int, np.ndarray]] = None,
                 dS: Optional[Dict[int, np.ndarray]] = None, **kw):
        super().__init__(b, piece, stop_ids, seed, make_rec, push_layer=None, push_vec=None, **kw)
        import mlx.core as mx
        self.q = Q35LM(b.lm)
        self.d = dims_of(b)
        self.pushes = {int(L): M.RowPush(np.asarray(v, np.float32)) for L, v in (vecs or {}).items()}
        self.dS = {int(l): mx.array(np.asarray(v, np.float32)) for l, v in (dS or {}).items()}
        for l in self.dS:
            if l not in self.d["gdn"]:
                raise RuntimeError(f"BC_FAIL state direction for layer {l}, which is not a GDN layer")
        self.stats.update(injected_rows=0, state_tok=self.d["state_tok"])

    def run(self, groups, controller=None, on_group_done=None):
        """Engine.run keys a group's rows by RowSpec.branch (gstate[group][branch]): rows of one group MUST have
        distinct branches or they overwrite each other and the group finishes early. Branches are renumbered by
        position here (records carry their config in meta / make_rec, not the branch)."""
        import dataclasses
        G = []
        for g in groups:
            if len({r.group for r in g}) != 1:
                raise RuntimeError("BC_FAIL a group's rows must share one group id")
            G.append([dataclasses.replace(r, branch=j) for j, r in enumerate(g)])
        return super().run(G, controller=controller, on_group_done=on_group_done)

    # ---- model / capacity
    def _lm(self):
        return self.q

    def _capacity(self, caches) -> int:
        return kv_slots(caches) + self.d["state_tok"]

    # ---- pushes
    def _install(self):
        self.b._clear_controls()
        for L, p in self.pushes.items():
            self.b._control(L).intervention = p

    def _set_w(self, rows):
        if not self.pushes:
            return
        W = {L: np.zeros(len(rows), np.float64) for L in self.pushes}
        for i, r in enumerate(rows):
            rs = r.spec.meta.get("resid")
            if rs is not None and B.push_weight(r.push_k, None) != 0.0:
                L, alpha = int(rs[0]), float(rs[1])
                if L not in W:
                    raise RuntimeError(f"BC_PUSH_FAIL row {r.spec.key}: no vector for layer {L}")
                W[L][i] = alpha
        for L, p in self.pushes.items():
            p.W = W[L]

    def _clear_w(self):
        for p in self.pushes.values():
            p.W = None

    def _new_live(self, s):
        lv = super()._new_live(s)
        lv.h = B.stream_hash(self.seed, s.meta.get("qid", s.group), s.stream)
        return lv

    # ---- GDN-state injection on freshly forked rows (before their answer-start column)
    def _inject(self, caches, specs: Sequence) -> None:
        mx = self.mx
        H = self.d["Hv"]
        rows = [(s.meta.get("state") or {}) for s in specs]
        if not any(any(float(c) != 0.0 for c in st.values()) for st in rows):
            return
        for i, s in enumerate(specs):
            if rows[i] and s.resume is not None:
                raise RuntimeError(f"BC_FAIL state row {s.key} re-admitted from a park (cannot re-inject)")
        for l in self.d["gdn"]:
            C = np.zeros((len(specs), H), np.float32)
            for i, st in enumerate(rows):
                if l in st:
                    C[i, :] = np.broadcast_to(np.asarray(st[l], np.float32), (H,))
            if not any(l in st for st in rows):
                continue
            if l not in self.dS:
                raise RuntimeError(f"BC_FAIL no state direction for GDN layer {l}")
            # every row of the wave gets the add (zero coefficient = exact no-op in fp32: S + 0 * dS == S)
            caches[l][1] = caches[l][1] + mx.array(C)[:, :, None, None] * self.dS[l][None]
        self.stats["injected_rows"] += sum(1 for st in rows if any(float(c) != 0.0 for c in st.values()))

    def _prefill(self, specs):
        """bc_mlx.Engine._prefill with the Qwen3.5 forward and the GDN injection between fork and final column."""
        mx = self.mx
        from mlx_vlm.generate.ar import _make_cache
        lm = self._lm()
        uniq: Dict[tuple, int] = {}
        idx = []
        for s in specs:
            if len(s.tokens) < 2:
                raise RuntimeError(f"BC_FAIL row {s.key}: input shorter than 2 tokens")
            idx.append(uniq.setdefault(tuple(s.tokens[:-1]), len(uniq)))
        U = list(uniq)
        L = max(len(u) for u in U)
        pad = [L - len(u) for u in U]
        x = np.zeros((len(U), L), np.int32)
        for i, u in enumerate(U):
            x[i, pad[i]:] = u
        caches = _make_cache(self.b.lm, pad)
        self._clear_w()
        xa = mx.array(x)
        for s0 in range(0, L, self.prefill_step):
            lm.model(xa[:, s0:s0 + self.prefill_step], caches)
            mx.eval([c.state for c in caches])
        self.stats["prefill_tokens"] += int(sum(len(u) for u in U))
        ia = mx.array(np.asarray(idx, np.int32))
        for c in caches:
            c.filter(ia)
        self._inject(caches, specs)
        rows = [self._new_live(s) for s in specs]
        last = mx.array(np.asarray([[s.tokens[-1]] for s in specs], np.int32))
        self._set_w(rows)
        logits = lm(last, cache=caches)[:, -1, :]
        self._clear_w()
        toks = self._sample(rows, logits)
        for r, t in zip(rows, toks):
            r.push_k += 1
            self._accept(r, t)
        self.stats["final_rows"] += len(rows)
        return caches, rows


def gdn_state(caches, layer: int, row: int):
    """S of one row at one GDN layer (numpy float32 copy) for checks."""
    return np.array(caches[layer][1][row])


# ------------------------------------------------------------------------------------------------- captures (fit)
def resid_at_last(b, ids: Sequence[int], layers: Sequence[int]) -> Dict[int, np.ndarray]:
    """Output of each decoder layer in `layers` at the LAST position of `ids` (teacher-forced, unsteered): prefill
    ids[:-1] (MLXBackend._prefill_cache: single-row prompt cache, LanguageModel path), then one forward of ids[-1]
    with the backend's per-layer capture (_LayerControl.capture). float32 numpy, (hidden,) per layer."""
    mx = b.mx
    cache = b._prefill_cache(list(ids[:-1]))
    store: Dict[int, object] = {}
    try:
        for L in layers:
            b._control(int(L)).capture = {"store": store, "idx": int(L), "stop": False}
        b.lm(mx.array([[int(ids[-1])]]), cache=cache)
        mx.eval(list(store.values()))
        return {int(L): np.array(store[int(L)][0, -1].astype(mx.float32)) for L in layers}
    finally:
        b._clear_controls()
        del cache


def off_capture(ss_lm, b, ids: Sequence[int], layers: Sequence[int]):
    """One prefill of the thinking-off prompt[:-1]: (S per GDN layer as state_steer.MLXStateLM.read_states reads it at
    the injection point, residual outputs at `layers` at the answer start)."""
    mx = b.mx
    h = ss_lm.prefill(list(ids[:-1]))
    S = ss_lm.read_states(h)
    store: Dict[int, object] = {}
    try:
        for L in layers:
            b._control(int(L)).capture = {"store": store, "idx": int(L), "stop": False}
        b.lm(mx.array([[int(ids[-1])]]), cache=h[0])
        mx.eval(list(store.values()))
        res = {int(L): np.array(store[int(L)][0, -1].astype(mx.float32)) for L in layers}
    finally:
        b._clear_controls()
    return S, res


# ------------------------------------------------------------------------------------------------- memory
def estimate(d: dict, weights_gb: float, max_rows: int, kv_budget: int, kv_fail: int, vocab: int) -> dict:
    """Peak estimate (GB): weights + the KV-and-state fail line (token-row equivalents x KV bytes / token) + sampling
    temporaries (rows x vocab x fp32 x 6: logprobs, sort, cumsum, masks, scaled) + 0.6 GB activations / prefill
    slack."""
    kvst = kv_fail * d["kv_token_bytes"] / 1e9
    samp = max_rows * vocab * 4 * 6 / 1e9
    tot = weights_gb + kvst + samp + 0.6
    return dict(weights_gb=weights_gb, kv_state_fail_line_gb=round(kvst, 3), sampling_gb=round(samp, 3),
                slack_gb=0.6, total_gb=round(tot, 2), budget_gb=round(kv_budget * d["kv_token_bytes"] / 1e9, 3),
                state_mb_per_row=round(d["state_bytes"] / 1e6, 2), kv_kb_per_token=round(d["kv_token_bytes"] / 1e3, 2),
                state_tok=d["state_tok"])

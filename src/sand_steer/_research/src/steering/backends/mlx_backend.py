"""
MLX backend (default, Apple Silicon) on mlx_vlm -- serves the multimodal models
(Gemma 4, Qwen3.5) and text-only architectures (llama) through one API, so images
can be added later without changing backends.

Generation uses mlx_vlm's continuous-batching BatchGenerator. Steering is applied by
swapping the class of the target decoder layer for a subclass whose __call__ edits
the layer output; all attributes/weights stay on the original instance, so the
model's own forward (KV sharing, per-layer inputs, sliding windows, ...) is untouched.

Per-row interventions need to know which request occupies each batch row. The
BatchGenerator filters/extends rows by `uid` as sequences finish, so we wrap the
three methods that call the model (prefill `prompt_step`/`generate`, decode
`_step`) to publish the batch's current uid list; the steered layer reads it while
the graph is being built (MLX is lazy, so the vector is fixed at that moment).

Segment-aware steering (positions="answer", thinking on): only for a generate() call that uses that policy, a second
wrapper on GenerationBatch._step keeps per-uid "thinking closed" state ON DEVICE (_SegmentTracker): a row is closed
once its block's close token (steering/think_tokens.py, verified per model) has been FED as decode input, i.e. from
the forward that consumes the close token on. The per-row mask (mx bool [B], aligned with self.uids) is published as
_CURRENT_ANSWER and applied with mx.where inside the steered layer. No host sync: the mask is part of the step's
lazy graph, so mlx_vlm's decode-ahead pipelining is kept. Keyed by uid, so continuous batching (filter / extend)
is safe without wrapping those methods. Every other call (generated / all, scoring, extraction) runs exactly the
code it ran before: the wrapper returns straight into the original when no tracker is active.

Hidden-state extraction runs the language model directly on right-padded,
length-sorted batches. With causal attention, right padding cannot affect any real
token, so no mask is needed and results are exact; the forward is aborted right
after the deepest requested layer (no later layers, no LM head).
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from ..interventions import Intervention, RowStack, Steering, as_steering_list, uses_segments
from .base import Backend, Conversation, GenerationOutput, SamplingConfig, split_reasoning

# --------------------------------------------------------------------------
# Row-identity plumbing for per-row interventions.
# --------------------------------------------------------------------------
_CURRENT_ROWS: Optional[List[int]] = None
_CURRENT_PHASE: Optional[str] = None   # "chunk" | "final" | "decode" | None (direct forward)
_CURRENT_ANSWER = None                 # mx bool [B] answer-segment mask of the current decode step, or None
_SEGMENTS = None                       # the _SegmentTracker of the running generate() call, or None
_PATCHED = False
_SEG_PATCHED: set = set()


def _wrap_phase(cls, meth, phase):
    """Publish the batch's uid list and the forward phase while `cls.meth` runs (module level so CPU tests can wrap
    a fake batch class with the exact production wrapper)."""
    orig = getattr(cls, meth)

    def wrapped(self, *a, **k):
        global _CURRENT_ROWS, _CURRENT_PHASE
        if phase == "final" and any(getattr(self, "_right_pad_per_row", None) or []):
            # APC mixed prefill: the final column is not every row's last prompt token.
            raise RuntimeError("right-padded (APC) prefill is not supported with steering")
        prev, prev_phase = _CURRENT_ROWS, _CURRENT_PHASE
        _CURRENT_ROWS, _CURRENT_PHASE = list(self.uids), phase
        try:
            return orig(self, *a, **k)
        finally:
            _CURRENT_ROWS, _CURRENT_PHASE = prev, prev_phase

    wrapped.__wrapped__ = orig
    setattr(cls, meth, wrapped)


def _install_row_tracking():
    global _PATCHED
    if _PATCHED:
        return
    from mlx_vlm.generate import ar
    wrap = _wrap_phase

    # mlx_vlm prefill: prompt_step() consumes chunks that never include the last prompt token;
    # generate() then runs the REMAINING columns -- possibly several, not just one (needs_processing()
    # is False once the remainder is <= prefill_step_size) -- whose final column is the last prompt
    # token (rows left-padded), and samples the first token. GenerationBatch._step() is decode.
    # "generated" steering therefore edits only h[:, -1:] in the "final" phase (Intervention.steer_mlx),
    # which is correct however many columns that call carries.
    wrap(ar.GenerationBatch, "_step", "decode")
    wrap(ar.PromptProcessingBatch, "prompt_step", "chunk")
    wrap(ar.PromptProcessingBatch, "generate", "final")
    _PATCHED = True


class _SegmentTracker:
    """Per-uid thinking-segment state for one generate() call, on device (no host sync per step).

    step(uids, fed) -> mx bool [B]: True for rows whose close token is fed now or was fed earlier. Rows whose FIRST
    fed token is not an open id are treated as never thinking (closed from that step) when the model family opens
    the block itself (Gemma-4); with thinking off every row is closed from its first decode step."""

    EVAL_EVERY = 64

    def __init__(self, tt, thinking_on: bool):
        import mlx.core as mx
        self.mx, self.tt, self.thinking_on = mx, tt, bool(thinking_on)
        self.close_arr = mx.array(list(tt.close_ids), dtype=mx.int32)
        self.open_arr = mx.array(list(tt.open_ids), dtype=mx.int32) if tt.open_ids else None
        self.guard_on = self.thinking_on and tt.never_think_guard
        self.uids: List[int] = []
        self.closed = self.n_think = self.guard = None
        self.n_fed: Dict[int, int] = {}
        self.final: Dict[int, tuple] = {}
        self.n_steps = 0

    def _realign(self, uids):
        mx = self.mx
        cur = {}
        if self.closed is not None:
            cur = {u: (self.closed[i], self.n_think[i], self.guard[i]) for i, u in enumerate(self.uids)}
        keep = set(uids)
        for u, v in cur.items():
            if u not in keep:
                self.final[u] = v                       # row left the batch (finished): keep its lazy values
        F, Z = mx.array(False), mx.array(0, dtype=mx.int32)
        rows = [cur.get(u) or self.final.pop(u, None) or (F, Z, F) for u in uids]
        self.closed = mx.stack([r[0] for r in rows])
        self.n_think = mx.stack([r[1] for r in rows])
        self.guard = mx.stack([r[2] for r in rows])
        self.uids = list(uids)

    def step(self, uids, fed):
        mx = self.mx
        uids = list(uids)
        if uids != self.uids or self.closed is None:
            self._realign(uids)
        first = [u not in self.n_fed for u in uids]
        for u in uids:
            self.n_fed[u] = self.n_fed.get(u, 0) + 1
        if not self.thinking_on:
            now = mx.ones((len(uids),), dtype=mx.bool_)
        else:
            t = fed.reshape(-1, 1).astype(mx.int32)
            now = mx.logical_or(self.closed, (t == self.close_arr[None, :]).any(axis=1))
            if self.guard_on and any(first):
                g = mx.logical_and(mx.array(first), mx.logical_not((t == self.open_arr[None, :]).any(axis=1)))
                g = mx.logical_and(g, mx.logical_not(now))
                now = mx.logical_or(now, g)
                self.guard = mx.logical_or(self.guard, g)
        self.n_think = self.n_think + mx.logical_not(now).astype(mx.int32)
        self.closed = now                               # evaluated with the step (the steered layer uses it)
        self.n_steps += 1
        if self.n_steps % self.EVAL_EVERY == 0:         # the counters are not in the step's graph: bound their
            mx.async_eval(self.n_think, self.guard)     # lazy chains without a host sync
        return now

    def stats(self) -> Dict[int, dict]:
        """uid -> {closed, n_unsteered (decode steps fed before the close token), n_fed, guard}. Forces evaluation;
        call once, after generation."""
        mx = self.mx
        vals = dict(self.final)
        if self.closed is not None:
            vals.update({u: (self.closed[i], self.n_think[i], self.guard[i]) for i, u in enumerate(self.uids)})
        out = {}
        if vals:
            us = list(vals)
            c = mx.stack([vals[u][0] for u in us]); n = mx.stack([vals[u][1] for u in us])
            g = mx.stack([vals[u][2] for u in us])
            mx.eval(c, n, g)
            for u, ci, ni, gi in zip(us, c.tolist(), n.tolist(), g.tolist()):
                out[u] = dict(closed=bool(ci), n_unsteered=int(ni), n_fed=self.n_fed.get(u, 0), guard=bool(gi))
        return out


def _install_segment_tracking(cls=None):
    """Wrap `cls._step` (default mlx_vlm GenerationBatch) once: while a tracker is active (_SEGMENTS), publish the
    step's answer mask from the tokens about to be fed (self._next_tokens, aligned with self.uids). The wrapper
    sits OUTSIDE the phase wrapper; with no tracker it calls straight through."""
    if cls is None:
        from mlx_vlm.generate import ar
        cls = ar.GenerationBatch
    if cls in _SEG_PATCHED:
        return
    orig = cls._step

    def _step(self, *a, **k):
        global _CURRENT_ANSWER
        tr = _SEGMENTS
        if tr is None:
            return orig(self, *a, **k)
        prev = _CURRENT_ANSWER
        _CURRENT_ANSWER = tr.step(self.uids, self._next_tokens)
        try:
            return orig(self, *a, **k)
        finally:
            _CURRENT_ANSWER = prev

    _step.__wrapped__ = orig
    cls._step = _step
    _SEG_PATCHED.add(cls)


def _clone_cache(cache: list, k: int) -> list:
    """Independent batch-k copy of a batch-1 prompt cache. MLX slice-assignment mutates
    shared array objects in place, so the arrays must be fresh copies, never aliases."""
    import mlx.core as mx
    from mlx.utils import tree_map

    def rep(x):
        if not isinstance(x, mx.array):
            return x
        return mx.repeat(x, k, axis=0) if k > 1 else mx.array(x)

    out = []
    for c in cache:
        c2 = copy.copy(c)
        c2.state = tree_map(rep, c.state)
        out.append(c2)
    return out


class _StopForward(Exception):
    pass


class _LayerControl:
    """Per-layer state read by the patched __call__."""

    def __init__(self):
        self.intervention: Optional[Intervention] = None
        self.uid_to_key: Dict[int, Hashable] = {}
        self.capture: Optional[dict] = None   # {"store": dict, "idx": int, "stop": bool}


_STEERED_CLASSES: Dict[type, type] = {}


def _steerable_class(cls: type) -> type:
    if cls in _STEERED_CLASSES:
        return _STEERED_CLASSES[cls]

    def __call__(self, *args, **kwargs):
        out = cls.__call__(self, *args, **kwargs)
        ctl: _LayerControl = self.__dict__.get("_steer_ctl")
        if ctl is None:
            return out
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out
        if ctl.intervention is not None:
            rows = None
            if _CURRENT_ROWS is not None:
                rows = [ctl.uid_to_key.get(u, u) for u in _CURRENT_ROWS]
            if _CURRENT_ANSWER is None:
                h = ctl.intervention.steer_mlx(h, rows, _CURRENT_PHASE)
            else:
                h = ctl.intervention.steer_mlx(h, rows, _CURRENT_PHASE, answer_mask=_CURRENT_ANSWER)
        if ctl.capture is not None:
            ctl.capture["store"][ctl.capture["idx"]] = h
            if ctl.capture["stop"]:
                raise _StopForward
        return (h,) + tuple(out[1:]) if is_tuple else h

    sub = type(f"Steerable{cls.__name__}", (cls,), {"__call__": __call__})
    _STEERED_CLASSES[cls] = sub
    return sub


def _find_layers(model):
    lm = getattr(model, "language_model", model)
    for path in (("model", "layers"), ("layers",), ("model", "model", "layers")):
        obj = lm
        try:
            for p in path:
                obj = getattr(obj, p)
            return lm, obj
        except AttributeError:
            continue
    raise AttributeError(f"Cannot find decoder layers on {type(model)}")


class MLXBackend(Backend):
    name = "mlx"

    def __init__(self, model_id: str, enable_thinking: bool = False, completion_batch_size: int = 32,
                 prefill_batch_size: int = 8, prefill_step_size: Optional[int] = None,
                 cache_limit_gb: Optional[float] = 1.0, text_only: bool = True, offload_ple: bool = True,
                 pre_eval=None):
        super().__init__(enable_thinking)
        import mlx.core as mx
        if cache_limit_gb is not None:
            # MLX keeps freed buffers for reuse; with many distinct batch shapes the cache
            # grows until the OS swaps (16 GB machines). Cap it.
            mx.set_cache_limit(int(cache_limit_gb * 1024 ** 3))
        from mlx_vlm import load
        _install_row_tracking()
        self.mx = mx
        self.model_id = model_id
        # Lazy load so offloaded/dropped weights are never materialized, then evaluate the rest.
        self.model, self.processor = load(model_id, lazy=True)
        from . import mlx_memory
        model_dir = self._model_dir(model_id)
        self.memory_savings = mlx_memory.apply(self.model, model_dir,
                                               offload=mlx_memory.OFFLOADABLE if offload_ple else (),
                                               text_only=text_only)
        if pre_eval is not None:       # mem_safety rev 10: e.g. drop layers BEFORE any weight is materialised
            self.pre_eval_info = pre_eval(self.model)
        mx.eval(self.model.parameters())
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.lm, self.layers = _find_layers(self.model)
        self.num_layers = len(self.layers)
        cfg = getattr(self.model.config, "text_config", None) or self.model.config
        self.hidden_size = int(getattr(cfg, "hidden_size", None) or cfg["hidden_size"])
        self.completion_batch_size = completion_batch_size
        self.prefill_batch_size = prefill_batch_size
        self.prefill_step_size = prefill_step_size
        self._controls: Dict[int, _LayerControl] = {}
        self.stop_tokens = self._stop_tokens()
        self.segment_log: List[dict] = []      # positions="answer" calls: per-conversation segment stats

    @staticmethod
    def _model_dir(model_id: str) -> str:
        if os.path.isdir(model_id):
            return model_id
        from huggingface_hub import snapshot_download
        return snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])

    # -------------------------------------------------------------- layers
    def _control(self, idx: int) -> _LayerControl:
        if idx not in self._controls:
            layer = self.layers[idx]
            layer.__class__ = _steerable_class(type(layer))
            ctl = _LayerControl()
            object.__setattr__(layer, "_steer_ctl", ctl)  # plain attribute, not a parameter
            self._controls[idx] = ctl
        return self._controls[idx]

    def _clear_controls(self):
        for ctl in self._controls.values():
            ctl.intervention = None
            ctl.capture = None
            ctl.uid_to_key = {}

    # ---------------------------------------------------------------- chat
    def _stop_tokens(self) -> set:
        ids = set()
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if eos is not None:
            ids.update(eos if isinstance(eos, list) else [eos])
        path = getattr(self.model.config, "_name_or_path", None)
        try:
            from huggingface_hub import snapshot_download
            p = path if path and os.path.isdir(path) else snapshot_download(self.model_id,
                                                                             allow_patterns=["generation_config.json"])
            with open(os.path.join(p, "generation_config.json")) as f:
                e = json.load(f).get("eos_token_id")
            if e is not None:
                ids.update(e if isinstance(e, list) else [e])
        except Exception:
            pass
        return ids

    def chat_text(self, messages: Conversation, add_generation_prompt: bool = True) -> str:
        kw = {"enable_thinking": self.enable_thinking}
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                      add_generation_prompt=add_generation_prompt, **kw)
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                      add_generation_prompt=add_generation_prompt)

    def chat_tokens(self, messages: Conversation, add_generation_prompt: bool = True) -> List[int]:
        text = self.chat_text(messages, add_generation_prompt)
        # The template already carries BOS; don't add a second one.
        return self.tokenizer.encode(text, add_special_tokens=False)

    # ------------------------------------------------------------ generate
    def _prompt_kwargs(self, ids: List[int]) -> dict:
        """Per-row prompt kwargs the BatchGenerator needs (inputs_embeds and any
        model-specific extras, e.g. Gemma-4 per-layer inputs). Text-only: no pixels."""
        if not hasattr(self.model, "get_input_embeddings"):
            return {}
        eo = self.model.get_input_embeddings(self.mx.array([ids]), None)
        d = eo.to_dict() if hasattr(eo, "to_dict") else {"inputs_embeds": eo}
        return {k: v for k, v in d.items() if v is not None}

    def generate(self, conversations: Sequence[Conversation], sampling: SamplingConfig,
                 steering=None, row_keys: Optional[Sequence[Hashable]] = None,
                 desc: str = "generate", show_progress: bool = True) -> List[GenerationOutput]:
        """`steering`: None, a Steering, or a list of Steering at distinct layers."""
        global _SEGMENTS
        from mlx_vlm.generate.ar import BatchGenerator
        from mlx_vlm.sample_utils import make_sampler

        mx = self.mx
        mx.random.seed(sampling.seed)
        prompts = [self.chat_tokens(c) for c in conversations]
        n = len(prompts)
        if n == 0:
            return []
        row_keys = list(row_keys) if row_keys is not None else list(range(n))

        self._clear_controls()
        tracker = None
        steer_list = as_steering_list(steering)
        if any(uses_segments(st.intervention) for st in steer_list):
            from ..think_tokens import check_tokenizer, think_tokens_for
            tt = think_tokens_for(self.model_id)       # unknown model -> UnknownThinkModel (loud)
            check_tokenizer(tt, self.tokenizer)
            _install_segment_tracking()
            tracker = _SegmentTracker(tt, self.enable_thinking)
        ctls = []
        for st in steer_list:                          # one or more layers (multi-layer methods)
            c = self._control(st.layer)
            c.intervention = st.intervention
            ctls.append(c)

        sampler = make_sampler(temp=sampling.temperature, top_p=sampling.top_p if sampling.top_p < 1 else 0.0,
                               top_k=sampling.top_k) if sampling.temperature > 0 else None
        gen_kwargs = dict(prefill_batch_size=min(self.prefill_batch_size, n),
                          completion_batch_size=min(self.completion_batch_size, n),
                          stop_tokens=self.stop_tokens, compute_logprobs=False)
        if self.prefill_step_size is not None:
            gen_kwargs["prefill_step_size"] = self.prefill_step_size
        gen = BatchGenerator(self.model.language_model if hasattr(self.model, "language_model") else self.model,
                             self.processor, sampler=sampler, max_tokens=sampling.max_new_tokens, **gen_kwargs)
        try:
            # Longest prompts first: better packing for continuous batching.
            order = sorted(range(n), key=lambda i: -len(prompts[i]))
            ordered = [prompts[i] for i in order]
            uids = gen.insert(ordered, [sampling.max_new_tokens] * n,
                              prompt_kwargs=[self._prompt_kwargs(p) for p in ordered])
            uid_to_idx = {u: order[j] for j, u in enumerate(uids)}
            for c in ctls:
                c.uid_to_key = {u: row_keys[i] for u, i in uid_to_idx.items()}
            tokens: Dict[int, List[int]] = {u: [] for u in uids}
            finish: Dict[int, Optional[str]] = {}
            pbar = None
            if show_progress:
                from tqdm import tqdm
                pbar = tqdm(total=n, desc=desc, leave=False)
            _SEGMENTS = tracker
            while gen.has_work:
                _, responses = gen.next()
                for r in responses:
                    if r.finish_reason != "stop":
                        tokens[r.uid].append(r.token)
                    if r.finish_reason is not None:
                        finish[r.uid] = r.finish_reason
                        if pbar is not None:
                            pbar.update(1)
            if pbar is not None:
                pbar.close()
        finally:
            _SEGMENTS = None
            gen.close()
            self._clear_controls()
        if tracker is not None:
            st = tracker.stats()
            self.segment_log.append(dict(desc=desc, thinking_on=bool(self.enable_thinking), family=tracker.tt.family,
                                         rows=[dict(st.get(u, dict(closed=False, n_unsteered=0, n_fed=0, guard=False)),
                                                    row=i) for u, i in sorted(uid_to_idx.items(), key=lambda x: x[1])]))

        outs: List[Optional[GenerationOutput]] = [None] * n
        for u, i in uid_to_idx.items():
            toks = [t for t in tokens[u] if t not in self.stop_tokens]
            raw = self.tokenizer.decode(toks, skip_special_tokens=False)
            clean = self.tokenizer.decode(toks, skip_special_tokens=True)
            answer, reasoning = split_reasoning(raw)
            if reasoning is None:
                answer = clean.strip()
            outs[i] = GenerationOutput(answer, raw, reasoning, len(prompts[i]), len(tokens[u]), finish.get(u),
                                       token_ids=list(tokens[u]))
        return outs  # type: ignore[return-value]

    # ------------------------------------------------------------- extract
    def extract(self, token_lists: Sequence[Sequence[int]], layers: Sequence[int],
                spans: Optional[Sequence[Tuple[int, int]]] = None,
                max_tokens_per_batch: int = 4096, max_rows: int = 64,
                show_progress: bool = True) -> Dict[int, np.ndarray]:
        mx = self.mx
        layers = sorted(set(int(l) for l in layers))
        deepest = layers[-1]
        n = len(token_lists)
        lengths = np.array([len(t) for t in token_lists])
        if spans is None:
            spans = [(int(L) - 1, int(L)) for L in lengths]
        out = {l: np.zeros((n, self.hidden_size), dtype=np.float32) for l in layers}

        self._clear_controls()
        store: Dict[int, object] = {}
        for l in layers:
            self._control(l).capture = {"store": store, "idx": l, "stop": l == deepest}

        order = np.argsort(-lengths, kind="stable")
        batches, cur = [], []
        for i in order:
            if cur and (len(cur) + 1 > max_rows or lengths[cur[0]] * (len(cur) + 1) > max_tokens_per_batch):
                batches.append(cur)
                cur = []
            cur.append(int(i))
        if cur:
            batches.append(cur)

        it = batches
        if show_progress and len(batches) > 1:
            from tqdm import tqdm
            it = tqdm(batches, desc="extract", leave=False)
        pad = self.tokenizer.pad_token_id or 0
        try:
            for idx in it:
                L = int(lengths[idx[0]])
                ids = np.full((len(idx), L), pad, dtype=np.int32)
                pool = np.zeros((len(idx), L, 1), dtype=np.float32)
                for r, i in enumerate(idx):
                    t = token_lists[i]
                    ids[r, :len(t)] = t
                    s, e = spans[i]
                    if not (0 <= s < e <= len(t)):
                        raise ValueError(f"span {spans[i]} out of range for sequence of length {len(t)}")
                    pool[r, s:e, 0] = 1.0 / (e - s)
                store.clear()
                try:
                    self.lm(mx.array(ids))
                except _StopForward:
                    pass
                P = mx.array(pool)
                pooled = {l: (store[l].astype(mx.float32) * P).sum(axis=1) for l in layers}
                mx.eval(list(pooled.values()))
                for l in layers:
                    out[l][idx] = np.array(pooled[l])
        finally:
            self._clear_controls()
            mx.clear_cache()
        return out

    # --------------------------------------------------------------- stats
    # ------------------------------------------------------------- scoring
    def _prefill_cache(self, prefix: Sequence[int], prefill_chunk: int = 2048):
        mx = self.mx
        from mlx_vlm.models.cache import make_prompt_cache
        self._clear_controls()
        cache = make_prompt_cache(self.lm)
        p = mx.array([list(prefix)], dtype=mx.int32)
        for s in range(0, p.shape[1], prefill_chunk):
            self.lm(p[:, s:s + prefill_chunk], cache=cache, logits_to_keep=1)
            mx.eval([c.state for c in cache])
        return cache

    @staticmethod
    def _layer_rows(layer, rows) -> Dict[int, List[Optional[Intervention]]]:
        """Group spec -> {layer: [intervention or None per row]}. `layer` is an int/None with `rows`
        a list (single-layer group), or a dict {layer: rows} for multi-layer configs."""
        if isinstance(layer, dict):
            return layer
        if layer is None or all(r is None for r in rows):
            return {}
        return {int(layer): list(rows)}

    def _forward_rows(self, tokens: Sequence[int], k: int, layer_rows: Dict[int, List[Optional[Intervention]]],
                      cache=None, phase: Optional[str] = "decode"):
        """k-row forward of `tokens` (on a cloned `cache` if given) with RowStack interventions;
        returns full next-token log-probs (k, V) at the last position."""
        mx = self.mx
        global _CURRENT_PHASE
        ctls = []
        for l, rows in layer_rows.items():
            if len(rows) != k:
                raise ValueError(f"layer {l}: {len(rows)} row interventions for {k} rows")
            live = [r for r in rows if r is not None]
            if live:
                pos = {r.positions for r in live}
                if len(pos) != 1:
                    raise ValueError(f"layer {l}: rows mix positions policies {pos}")
                c = self._control(l)
                c.intervention = RowStack(list(rows), positions=pos.pop())   # the rows' own policy
                ctls.append(c)
        prev, _CURRENT_PHASE = _CURRENT_PHASE, phase
        try:
            o = self.lm(mx.broadcast_to(mx.array([list(tokens)], dtype=mx.int32), (k, len(tokens))),
                        cache=None if cache is None else _clone_cache(cache, k), logits_to_keep=1)
        finally:
            _CURRENT_PHASE = prev
            for c in ctls:
                c.intervention = None
        lg = (o.logits if hasattr(o, "logits") else o)[:, -1].astype(mx.float32)
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

    def _group_logprobs(self, cache, suffix: Sequence[int], layer, rows):
        """Suffix forward on the shared prefix cache; steered rows steer every suffix position
        (decode-phase semantics). `layer`/`rows`: see _layer_rows."""
        k = len(rows) if not isinstance(layer, dict) else len(next(iter(layer.values())))
        return self._forward_rows(suffix, k, self._layer_rows(layer, rows), cache=cache, phase="decode")

    def score_full(self, tokens: Sequence[int], layer_rows: Dict[int, List[Optional[Intervention]]], k: int,
                   targets: Sequence[int]) -> np.ndarray:
        """Log-probs of `targets` after `tokens` for k configs, each steering EVERY position of the
        sequence (positions="all", e.g. CAST's ActAdd): no prefix sharing is possible, so the whole
        sequence runs once per row. Returns (k, len(targets))."""
        mx = self.mx
        self._clear_controls()
        lp = self._forward_rows(tokens, k, layer_rows, cache=None, phase=None)
        return np.array(lp[:, mx.array(list(targets), dtype=mx.int32)])

    def score_continuations(self, prefix: Sequence[int], suffix: Sequence[int],
                            groups: Sequence[Tuple[Optional[int], Sequence[Optional[Intervention]]]],
                            targets: Sequence[int], prefill_chunk: int = 2048) -> List[np.ndarray]:
        """Log-probs of `targets` at the final position of prefix+suffix under many steering
        configs that share one UNSTEERED prefix (prefilled once, KV cache cloned per group).

        The suffix is "last prompt token + forced continuation", so a steered row steers every
        suffix position -- exactly what positions="generated" does during generation.
        groups[g] = (layer or None, [intervention or None per row]); one batched forward per
        group. Returns [(len(rows_g), len(targets)) float32] in group order."""
        mx = self.mx
        cache = self._prefill_cache(prefix, prefill_chunk)
        tgt = mx.array(list(targets), dtype=mx.int32)
        return [np.array(self._group_logprobs(cache, suffix, layer, rows)[:, tgt]) for layer, rows in groups]

    def score_sequences(self, prefix: Sequence[int], suffixes: Sequence[Sequence[int]],
                        groups: Sequence[Tuple[Optional[int], Sequence[Optional[Intervention]]]],
                        prefill_chunk: int = 2048, max_rows: int = 48) -> List[np.ndarray]:
        """Summed log-prob of each suffix's tokens after its first (suffix = last prompt token +
        continuation, e.g. a TruthfulQA answer option) under many steering configs sharing one
        unsteered prefix. Steered rows steer every suffix position (positions="generated").
        Returns [(len(rows_g), len(suffixes)) float32] in group order."""
        mx = self.mx
        global _CURRENT_PHASE
        cache = self._prefill_cache(prefix, prefill_chunk)
        n = len(suffixes)
        L = max(len(s) for s in suffixes)
        toks = np.zeros((n, L), dtype=np.int32)
        mask = np.zeros((n, L - 1), dtype=np.float32)
        for j, s in enumerate(suffixes):
            toks[j, :len(s)] = s
            mask[j, :len(s) - 1] = 1.0                   # predict s[1:] from s[:-1]
        out = []
        for layer, rows in groups:
            lr = self._layer_rows(layer, rows)
            k = len(rows) if not isinstance(layer, dict) else len(next(iter(layer.values())))
            res = np.zeros((k, n), dtype=np.float32)
            per = max(1, max_rows // n)                  # configs per forward
            for c0 in range(0, k, per):
                cs = list(range(c0, min(k, c0 + per)))
                kk = len(cs) * n
                ctls = []
                for l, rws in lr.items():
                    sub = [rws[c] for c in cs for _ in range(n)]
                    live = [r for r in sub if r is not None]
                    if live:
                        c = self._control(l)
                        c.intervention = RowStack(sub, positions=live[0].positions)
                        ctls.append(c)
                prev, _CURRENT_PHASE = _CURRENT_PHASE, "decode"
                try:
                    o = self.lm(mx.array(np.tile(toks, (len(cs), 1))), cache=_clone_cache(cache, kk))
                    lg = (o.logits if hasattr(o, "logits") else o)[:, :-1].astype(mx.float32)
                    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                    tgt = mx.array(np.tile(toks[:, 1:], (len(cs), 1)))
                    tl = mx.take_along_axis(lp, tgt[..., None], axis=-1)[..., 0]
                    s = np.array(mx.sum(tl * mx.array(np.tile(mask, (len(cs), 1))), axis=-1))
                finally:
                    _CURRENT_PHASE = prev
                    for c in ctls:
                        c.intervention = None
                res[cs] = s.reshape(len(cs), n)
            out.append(res)
        return out

    # ------------------------------------------------- all-positions (RepE) fast scorer (opt-in, new)
    @staticmethod
    def _repeat_rows_cache(cache: list, c0: int, c1: int, n: int) -> list:
        """Fresh copy of rows c0:c1 of a batch cache, each row repeated n times consecutively (row (c - c0) * n + j
        = source row c): mx.repeat on axis 0. Fresh arrays, never aliases (see _clone_cache). Metadata (offset,
        RotatingKVCache._idx, ...) is shallow-copied from the source, as in _clone_cache."""
        import mlx.core as mx
        from mlx.utils import tree_map

        def rep(x):
            if not isinstance(x, mx.array):
                return x
            x = x[c0:c1]
            return mx.repeat(x, n, axis=0) if n > 1 else mx.array(x)

        out = []
        for c in cache:
            c2 = copy.copy(c)
            c2.state = tree_map(rep, c.state)
            out.append(c2)
        return out

    def _set_row_interventions(self, layer_rows):
        ctls = []
        from ..allpos import row_positions
        for l, rows in layer_rows.items():
            c = self._control(l)
            c.intervention = RowStack(list(rows), positions=row_positions(rows))
            ctls.append(c)
        return ctls

    def score_sequences_all_positions(self, prefix: Sequence[int], suffixes: Sequence[Sequence[int]],
                                      groups: Sequence[Tuple[Optional[int], Sequence[Optional[Intervention]]]],
                                      prefill_chunk: int = 2048, max_rows: int = 16,
                                      max_answer_rows: int = 64) -> List[np.ndarray]:
        """Opt-in fast equivalent of syco_steer.AllPositionsScorer over score_sequences (RepE control: every
        position but the first steered). For each row: log P(s[1:] | head, steered body, s[0]) with head =
        prefix[:1] prefilled UNSTEERED (_prefill_cache, as score_sequences does), body = prefix[1:].

          1. configs of ALL groups are flattened (group-then-row order) and run <= max_rows per body forward:
             body (k rows, identical tokens) on a fresh clone of the head cache, every row's interventions as a
             RowStack, phase "decode" (as score_sequences), logits_to_keep=1 -> no full-vocab head over the prompt
             (on Gemma-4 this also trims the KV-shared layers to the last position: they write no cache, so the
             cache is exact; the body logits are discarded anyway).
          2. per answer chunk (<= max_answer_rows = configs x n_suffixes rows): rows c0:c1 of the steered cache
             copied and repeated n_suffixes times (row (c - c0) * n + j = config c, suffix j), the right-padded
             suffixes forwarded with the same interventions; log-softmax at the positions predicting s[1:] only,
             padded positions masked out (causal, so pads after real tokens cannot affect them).
        Same return layout as score_sequences: [(len(rows_g), len(suffixes)) float32] in group order. Splitting
        the steered sequence into two forwards is exact for KVCache, RotatingKVCache (sliding window: the second
        concat-update keeps max_size - 1 + S keys and the mask is the same window rule) and ArraysCache (linear
        attention conv / recurrent states carried across calls); only bf16 batch-composition noise differs."""
        from ..allpos import chunk_layer_rows, flatten_groups, pad_suffixes, split_groups
        mx = self.mx
        global _CURRENT_PHASE
        prefix = list(prefix)
        if len(prefix) < 2:     # same fallback as AllPositionsScorer
            return self.score_sequences(prefix, suffixes, groups)
        if len({tuple(s[:1]) for s in suffixes}) != 1:
            raise ValueError("all-positions scoring needs every suffix to start with the same (last prompt) token")
        configs, sizes = flatten_groups(groups)
        n = len(suffixes)
        toks, mask = pad_suffixes(suffixes)
        scores = np.zeros((len(configs), n), dtype=np.float32)
        if toks.shape[1] < 2:
            return split_groups(scores, sizes)
        head, body = prefix[:1], prefix[1:]
        cache = self._prefill_cache(head, prefill_chunk)
        max_rows = max(1, int(max_rows))
        per_ans = max(1, int(max_answer_rows) // n)
        tgt_all, mask_all = toks[:, 1:], mask
        try:
            for b0 in range(0, len(configs), max_rows):
                chunk = configs[b0:b0 + max_rows]
                k = len(chunk)
                ctls = self._set_row_interventions(chunk_layer_rows(chunk))
                prev, _CURRENT_PHASE = _CURRENT_PHASE, "decode"
                try:
                    bcache = _clone_cache(cache, k)
                    p = mx.broadcast_to(mx.array([body], dtype=mx.int32), (k, len(body)))
                    for s in range(0, len(body), prefill_chunk):
                        self.lm(p[:, s:s + prefill_chunk], cache=bcache, logits_to_keep=1)
                        mx.eval([c.state for c in bcache])
                finally:
                    _CURRENT_PHASE = prev
                    for c in ctls:
                        c.intervention = None
                for a0 in range(0, k, per_ans):
                    a1 = min(k, a0 + per_ans)
                    m = a1 - a0
                    ctls = self._set_row_interventions(chunk_layer_rows(chunk[a0:a1], repeat=n))
                    prev, _CURRENT_PHASE = _CURRENT_PHASE, "decode"
                    try:
                        acache = self._repeat_rows_cache(bcache, a0, a1, n)
                        o = self.lm(mx.array(np.tile(toks, (m, 1))), cache=acache)
                        lg = (o.logits if hasattr(o, "logits") else o)[:, :-1].astype(mx.float32)
                        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                        tgt = mx.array(np.tile(tgt_all, (m, 1)))
                        tl = mx.take_along_axis(lp, tgt[..., None], axis=-1)[..., 0]
                        sc = np.array(mx.sum(tl * mx.array(np.tile(mask_all, (m, 1))), axis=-1))
                    finally:
                        _CURRENT_PHASE = prev
                        for c in ctls:
                            c.intervention = None
                    scores[b0 + a0:b0 + a1] = sc.reshape(m, n)
                del bcache
        finally:
            self._clear_controls()
        return split_groups(scores, sizes)

    def next_token_kl(self, prefix: Sequence[int], suffix: Sequence[int],
                      groups: Sequence[Tuple[Optional[int], Sequence[Optional[Intervention]]]],
                      prefill_chunk: int = 2048, same_shape_baseline: bool = False) -> List[np.ndarray]:
        """KL(p_unsteered || p_steered) of the next-token distribution at the end of
        prefix+suffix, per row (Arditi et al.'s KL filter, at the first generated token).

        same_shape_baseline: the unsteered reference is an extra zero-vector row INSIDE each group's
        forward (batch k+1), not a separate batch-1 forward, so batch-shape numerics cancel and an
        all-zero intervention has KL exactly 0 (audit T10). Default False = legacy batch-1 baseline."""
        mx = self.mx
        cache = self._prefill_cache(prefix, prefill_chunk)
        out = []
        if same_shape_baseline:
            for layer, rows in groups:
                if isinstance(layer, dict):
                    lay = {l: [None] + list(r) for l, r in layer.items()}
                    lp = self._group_logprobs(cache, suffix, lay, next(iter(lay.values())))
                else:
                    lp = self._group_logprobs(cache, suffix, layer, [None] + list(rows))
                base = lp[:1]
                out.append(np.array(mx.sum(mx.exp(base) * (base - lp[1:]), axis=-1)))
            return out
        base = self._group_logprobs(cache, suffix, None, [None])           # (1, V)
        pb = mx.exp(base)
        for layer, rows in groups:
            lp = self._group_logprobs(cache, suffix, layer, rows)
            out.append(np.array(mx.sum(pb * (base - lp), axis=-1)))
        return out

    def reset_peak_memory(self) -> None:
        self.mx.reset_peak_memory()

    def peak_memory_mb(self) -> float:
        return self.mx.get_peak_memory() / 1024 / 1024

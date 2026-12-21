"""decode_speed helpers used by the Qwen3.5 paged-engine drivers (ds_check_q35paged.py, ds_check_q35paged_r3.py).

This is a SUBSET of the research repository's ds_check.py (its gate / ladder driver, which is not shipped): the
definitions below are copied from it unchanged, in its order, and nothing else of it is here. The drivers import this
module as `ds_check` for exactly these names: state, stage_state, longest_val_ids, capture_restart_safe, top_compact,
cap_cache, write_json (+ gate_switch), EPS, CloneAt, DSFail, fail, STAGES, MODEL; qpaged_from_padded is the pure helper
the quantized paged-cache tests use. No step, parser or main().
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("DS_ROOT") or os.path.abspath(os.path.join(HERE, "..", ".."))   # DS_ROOT: tests from the patch tree
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(ROOT, "scripts", "sand_models"))
import ds_paths                                   # noqa: E402  rev 6: one explicit path bootstrap (python -I)
ds_paths.bootstrap(ROOT)

MODEL = "qwen3-1.7b"
EPS = {"float32": 2.0 ** -23, "bfloat16": 2.0 ** -8, "float16": 2.0 ** -11}


class DSFail(RuntimeError):
    pass


def fail(msg):
    print(f"DS_FAIL {msg}", flush=True)
    raise DSFail(msg)


def gate_switch(path, obj):
    """rev 14 (production bug: q35prof_<model>.json was written WITHOUT a fingerprint, so ds_speedups.check_result
    refused the passed gate and the 2B ran the baseline profile): the switch whose fingerprint a GATE file must carry,
    for every gate file ds_speedups reads -- kernel.json / engine.json (paged's global prerequisites),
    parity_<switch>_<stage>_<model>.json, q35prof_<model>.json -- else None (not a gate file)."""
    b = os.path.basename(path)
    if b.startswith("q35prof_"):
        return "q35prof"
    if b.startswith("q35xl_"):                     # rev 17
        return "q35xl"
    if b.startswith("parity_"):
        sw = obj.get("switch") if isinstance(obj, dict) else None
        return sw or b[len("parity_"):].split("_", 1)[0]
    if b.startswith(("kernel", "engine")):
        return (obj.get("switch") if isinstance(obj, dict) else None) or "paged"
    return None


def write_json(path, obj):
    sw = gate_switch(path, obj) if isinstance(obj, dict) else None
    if sw is not None:
        import ds_speedups as DSS                  # gate files carry the fingerprint of the switch they hold for
        obj = dict(obj, fingerprint=DSS.fingerprint(sw))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=float)
    os.replace(tmp, path)


def state(out, model=MODEL, extra=()):
    """sand_models' state for `model` (Qwen3-1.7B by default: prompts, sampling, records, engine settings), with its
    own out root under OUT (never sand_models' outputs). `extra`: further sand_models arguments (rev 21c: the guard
    lines of the 11.0 GiB steps)."""
    import sand_models as SMS
    a = SMS.build_parser().parse_args(["--step", "key", "--model", model, "--out-root", os.path.join(out, "sm_state")]
                                      + list(extra))
    return SMS.make_state(a)


def top_compact(key, t, v):
    """rev 10 (live: engine parity 14.9 GB, q35prof parity +200 MB/s host growth): sm_parity._top's semantics -- the
    top-TOPK ids (np.argpartition) and their float32 values, all row_verdict needs (worst |diff| over the alone top-32,
    the alone top-2 margin at the first difference) -- but OWNING copies. sm_parity._top returns
    `np.argpartition(-v, TOPK)[:TOPK]`, a VIEW that keeps the whole vocab-size int64 array alive (1.2 MB per position for
    Qwen3, 2.0 MB for Qwen3.5) for every captured row and step."""
    import sm_parity as PY
    ids = np.argpartition(-v, PY.TOPK)[:PY.TOPK].copy()
    return ids, np.array(v[ids], dtype=np.float32)


def capture_restart_safe(engine, reduce):
    """sm_parity.capture whose per-row list restarts with the row: a RESTART (sm_mlx.RestartMixin) re-prefills the
    original spec and samples again from position 0 under the same key, so the aborted attempt's entries are dropped
    (audit M1); a PARK resumes the sample count and keeps them. Entry t is then position t of the final attempt."""
    import sm_parity as PY
    cap = PY.capture(engine, reduce)
    orig = getattr(engine, "_restart_spec", None)
    if orig is not None:
        def rs(r, _orig=orig):
            cap.pop(r.spec.key, None)
            return _orig(r)
        engine._restart_spec = rs
    return cap


def cap_cache(cache_gib: float) -> int:
    """MLX buffer-cache limit (memory only; MLX v0.32.4 allocator: whether freed buffers are pooled). Called AFTER every
    model load: MLXBackend.__init__ resets it to 1 GiB."""
    import mlx.core as mx
    return mx.set_cache_limit(int(cache_gib * 2 ** 30))


def qpaged_from_padded(mx, k, v, pads, bits, group, bs=32, impl="metal", nblk=64, shuffle=True):
    """rev 22.4: a one-layer QUANTIZED pool loaded from padded K / V quantized as BatchQuantizedKVCache does."""
    import ds_paged_q as QP
    R, H, ctx, D = k.shape
    n_blocks = sum(-(-(ctx - p) // bs) for p in pads) + 2 * R
    P = QP.QPagedPool(mx, 1, H, D, n_blocks, bs, impl, nblk, fmt=[dict(bits=bits, group=group, rot=False)])
    if shuffle:
        np.random.default_rng(0).shuffle(P.free)
    view = P.new_view()
    view.load_batch([NS(keys=tuple(mx.quantize(k, group_size=group, bits=bits)),
                        values=tuple(mx.quantize(v, group_size=group, bits=bits)), _idx=ctx,
                        left_padding=mx.array(pads), bits=bits, group_size=group)])
    table = np.zeros((R, max(len(t) for t in view.tables)), np.int32)
    for r, t in enumerate(view.tables):
        table[r, :len(t)] = t
    return P, view, mx.array(table), mx.array(np.asarray(view.lens, np.int32))


class CloneAt:
    """Clone branch 0 into every other branch once, at the first lockstep time >= 64 (branch 2's cap is 16, so it has
    FINISHED by then and re-enters the batch as a copy: bc_mlx.Engine._clone's re-entry path)."""

    def __init__(self):
        self.done = set()

    def free(self, gid):
        return False

    def __call__(self, gid, rows, now):
        if gid in self.done or now < 64 or rows[0].finish is not None:
            return []
        self.done.add(gid)
        return [("clone", b, 0) for b in sorted(rows) if b != 0]


STAGES = ("sand_models", "sand_math500_models")


def stage_state(a):
    """The STAGE's own state for the model (rev 4, audit M2: parity per (model, stage)): its engine class (S.engine),
    its prompts and its thinking-on cap. sand_models: its St / GemmaGuardSt / Q35CardSt / MiniCPMSt on GSM8K val
    (cap SC.CAP_ON = 8,192, or the model's registry caps); sand_math500_models: smm.make_state (MathMixin over the same
    class; SMM's engine incl. the guard it adds to Qwen3-0.6B) on MATH-500 level-4 test items (cap 16,384). Own out
    roots under OUT (never the stages' outputs)."""
    if a.stage == "sand_models":
        S = state(a.out, a.model)
        return S, longest_val_ids(S, a.model), "val"
    if a.stage == "sand_math500_models":
        sys.path.insert(0, os.path.join(ROOT, "scripts", "sand_math500_models"))
        import smm
        sa = smm.build_parser().parse_args(["--step", "key", "--model", a.model,
                                            "--out-root", os.path.join(a.out, "smm_state", a.stage)])
        S = smm.make_state(sa)
        ids = [q for q in S.ids("test") if S.level_of.get(q) in (4, "4", "Level 4")]   # the longest thinking
        return S, ids or list(S.ids("test")), "test"
    fail(f"unknown stage {a.stage!r}; parity runs for {STAGES}")


def longest_val_ids(S, model):
    """rev 4 review #5: GSM8K val ids ordered by their stored thinking-on length (sand_models' own val_base_on rows of
    this model, else of Qwen3-0.6B: a length proxy), longest first, so the parity rows reach long KV; split order if no
    stored rows. Reads ids and lengths only."""
    import glob
    val = list(S.splits["val"])
    for m in (model, "qwen3-0.6b"):
        n = {}
        for f in glob.glob(os.path.join("outputs", "sand_models", m, "gsm8k", "gens", "val_base_on_*.jsonl")):
            for line in open(f):
                try:
                    r = json.loads(line)
                except Exception:              # noqa: BLE001
                    continue
                for rec in (r.get("recs") or {}).values() if isinstance(r.get("recs"), dict) else []:
                    n[r.get("id")] = max(n.get(r.get("id"), 0), int(rec.get("n_gen") or 0))
        if n:
            return sorted(val, key=lambda q: -n.get(q, -1))
    return val

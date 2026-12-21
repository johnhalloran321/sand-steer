"""FAKE backend for CPU tests of scripts/think (no weights, no MLX).

Char-level tokenizer with the real special-token strings of both template families; chat templates that reproduce
the thinking on/off endings of the Qwen3.5 and Gemma-4 chat_template.jinja files; a scripted generator; and a toy
"hidden state" whose THINK_DIR component is 1 iff the sequence ends inside/after a closed thinking block with >= 9
trace tokens. Steering follows the repo's position policy exactly: every intervention's own `span()` is asked for
the prefill call (phase "final", whole prompt) and for each decode step (phase "decode"), as mlx_backend does, and the
steered absolute positions are recorded.

Correctness rule of the scripted generator: thinking-on answers are always right; thinking-off answers are right for
items whose question number is even, or when the steering displacement at the last prompt token has a THINK_DIR
component >= 1.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "scripts", "think"))

from steering.backends.base import GenerationOutput          # noqa: E402
from steering.interventions import AddVector, PerRowAddVector, as_steering_list   # noqa: E402

SPECIALS = ["<think>", "</think>", "<|think|>", "<|channel>", "<channel|>", "<|turn>", "<turn|>", "<|im_start|>",
            "<|im_end|>", "<eos>"]
SPECIAL_ID = {s: 200 + k for k, s in enumerate(SPECIALS)}
ID_SPECIAL = {v: k for k, v in SPECIAL_ID.items()}
D, N_LAYERS = 64, 8
THINK_DIR = np.zeros(D, np.float32)
THINK_DIR[3] = 1.0
SCALE = 2.0


class FakeTok:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            for s in SPECIALS:
                if text.startswith(s, i):
                    out.append(SPECIAL_ID[s])
                    i += len(s)
                    break
            else:
                out.append(min(ord(text[i]), 199))
                i += 1
        return out

    def decode(self, ids, skip_special_tokens=True):
        return "".join(("" if skip_special_tokens else ID_SPECIAL[t]) if t in ID_SPECIAL else chr(t) for t in ids)

    def convert_tokens_to_ids(self, s):
        return SPECIAL_ID[s]


def _think_component(seq):
    """1 iff the last thinking block (opened by <think> / <|channel>) is closed and holds >= 9 tokens (the
    empty Gemma block "<|channel>thought\\n<channel|>" holds 8)."""
    seq = list(seq)
    for op, ed in ((SPECIAL_ID["<think>"], SPECIAL_ID["</think>"]), (SPECIAL_ID["<|channel>"], SPECIAL_ID["<channel|>"])):
        if ed in seq:
            e = len(seq) - 1 - seq[::-1].index(ed)
            o = max([k for k in range(e) if seq[k] == op], default=None)
            if o is not None and e - o - 1 >= 9:
                return 1.0
    return 0.0


class FakeBackend:
    name = "fake"

    def __init__(self, family="qwen", seed=0, trace_len=12, answer_pad=0, permute=False, thinks=None):
        """family: "qwen" (Qwen3.5 / MiniCPM5 template), "qwen3" (Qwen3: the model opens <think> itself),
        "granite" (Granite-4.2: off "<think></think>"), "gemma", "lfm" (no thinking switch; `thinks` says whether
        this checkpoint reasons: LFM2.5 Thinking=True / Instruct=False)."""
        self.family = family
        self.thinks = thinks
        self.enable_thinking = False
        self.tokenizer = FakeTok()
        self.num_layers, self.hidden_size = N_LAYERS, D
        r = np.random.default_rng(seed)
        self.E = r.normal(size=(256, D)).astype(np.float32) * 0.1
        self.E[:, 3] = 0.0
        self.trace_len, self.answer_pad = trace_len, answer_pad
        self.permute = permute          # execute rows in a shuffled order (as the MLX backend sorts by length)
        self._perm_rng = np.random.default_rng(seed + 99)
        self.calls = {"generate": 0, "extract": 0, "rows": 0}
        self.steered_positions = []     # per generate row: (prompt_len, steered absolute positions)

    # ---------------------------------------------------------------- chat
    def chat_text(self, messages, add_generation_prompt=True):
        c = messages[-1]["content"]
        t = f"<|im_start|>user\n{c}<|im_end|>\n<|im_start|>assistant\n"
        if self.family == "qwen":
            return t + ("<think>\n" if self.enable_thinking else "<think>\n\n</think>\n\n")
        if self.family == "minicpm":                 # MiniCPM5 chat_template.jinja (README quotes; flag always given)
            return t + ("<think>\n" if self.enable_thinking else "<think>\n\n</think>\n\n")
        if self.family == "qwen3":                   # Qwen3: tokenizer_config.json chat_template (README quotes)
            return t + ("" if self.enable_thinking else "<think>\n\n</think>\n\n")
        if self.family == "granite":                 # Granite-4.2 chat_template.jinja (README quotes)
            return t + ("<think>\n" if self.enable_thinking else "<think></think>")
        if self.family == "lfm":                     # LFM2.5: no switch, the same prompt in both modes
            return t
        if self.family == "r1":                      # R1-Distill tokenizer_config chat_template: no switch, always
            return f"<bos><|im_start|>user{c}<|im_start|>assistant<think>\n"   # ends "<｜Assistant｜><think>\n"
        if self.family == "qwenmath":                # Qwen2.5-Math-Instruct: an optional system turn, no think tags
            sysm = [m["content"] for m in messages if m["role"] == "system"]
            st = f"<|im_start|>system\n{sysm[0]}<|im_end|>\n" if sysm else ""
            return st + t
        sysblk = "<|turn>system\n<|think|>\n<turn|>\n" if self.enable_thinking else ""
        return sysblk + f"<|turn>user\n{c}<turn|>\n<|turn>model\n"

    def chat_tokens(self, messages, add_generation_prompt=True):
        return self.tokenizer.encode(self.chat_text(messages, add_generation_prompt))

    # ------------------------------------------------------------ generate
    @staticmethod
    def _disp(st, key):
        iv = st.intervention
        if isinstance(iv, AddVector):
            return iv.alpha * np.asarray(iv.vector, np.float32)
        if isinstance(iv, PerRowAddVector):
            v = iv.vectors.get(key)
            return np.zeros(D, np.float32) if v is None else iv.alpha * np.asarray(v, np.float32)
        raise TypeError(type(iv))

    def generate(self, conversations, sampling, steering=None, row_keys=None, desc="", show_progress=False):
        self.calls["generate"] += 1
        sts = as_steering_list(steering)
        row_keys = list(row_keys) if row_keys is not None else list(range(len(conversations)))
        order = list(range(len(conversations)))
        if self.permute:
            order = [int(i) for i in self._perm_rng.permutation(len(order))]
        outs = [None] * len(order)
        for idx in order:
            cv, key = conversations[idx], row_keys[idx]
            self.calls["rows"] += 1
            prompt = self.chat_tokens(cv)
            q = cv[-1]["content"]
            num = int(q.split("#")[1].split(" ")[0])
            gold = int(q.split("=")[1].split("?")[0]) if "=" in q else num
            # steering at the last prompt token
            boost = 0.0
            steered = []
            for st in sts:
                sp = st.intervention.span(len(prompt), "final")
                if sp == "last":
                    steered.append(len(prompt) - 1)
                    boost += float(self._disp(st, key) @ THINK_DIR)
                elif sp == "all":
                    steered.extend(range(len(prompt)))
                    boost += float(self._disp(st, key) @ THINK_DIR)
            thinking = self.thinks if self.thinks is not None else self.enable_thinking
            right = thinking or num % 2 == 0 or boost >= 1.0
            ans = f"The answer is \\boxed{{{gold if right else gold + 1}}}." + " ." * self.answer_pad
            if "loop" in q and thinking:
                body = "again and again " * 400
                text = {"gemma": "<|channel>thought\n", "qwen3": "<think>\n", "lfm": "<think>"}.get(self.family, "") + body
            elif thinking:
                trace = "x" * self.trace_len
                text = {"qwen": f"{trace}\n</think>\n\n{ans}", "minicpm": f"{trace}\n</think>\n\n{ans}", "qwen3": f"<think>\n{trace}\n</think>\n\n{ans}",
                        "granite": f"{trace}</think>{ans}", "lfm": f"<think>{trace}</think>{ans}",
                        "r1": f"{trace}\n</think>\n\n{ans}",
                        "gemma": f"<|channel>thought\n{trace}<channel|>{ans}"}[self.family]
            else:
                text = ans
            ids = self.tokenizer.encode(text)
            finish = "stop"
            # mlx_vlm (generate/ar.py GenerationBatch.next): the stop token counts toward max_tokens and is checked
            # first, so n content tokens + stop finish "stop" iff n + 1 <= cap; otherwise "length" after cap tokens
            if len(ids) + 1 > sampling.max_new_tokens:
                ids, finish = ids[:sampling.max_new_tokens], "length"
            for st in sts:                                  # decode steps
                for k in range(len(ids)):
                    if st.intervention.span(1, "decode") == "all":
                        steered.append(len(prompt) + k)
            self.steered_positions.append((len(prompt), sorted(set(steered))))
            raw = self.tokenizer.decode(ids, skip_special_tokens=False)
            outs[idx] = GenerationOutput(text=raw, raw_text=raw, reasoning=None, n_prompt_tokens=len(prompt),
                                         n_generated_tokens=len(ids), finish_reason=finish, token_ids=list(ids))
        return outs

    # -------------------------------------------------------------- extract
    def hidden(self, seq, layer):
        """Toy output of `layer` at the LAST position of `seq`."""
        seq = list(seq)
        h = self.E[seq[-1]] + 0.01 * (layer + 1) * self.E[seq].mean(0) + 5.0 * np.eye(D, dtype=np.float32)[0]
        return (h + SCALE * _think_component(seq) * THINK_DIR).astype(np.float32)

    def extract(self, token_lists, layers, spans=None, max_tokens_per_batch=4096, show_progress=False):
        self.calls["extract"] += 1
        assert spans is None
        return {l: np.stack([self.hidden(t, l) for t in token_lists]) for l in layers}


def write_gsm8k(path, n, offset=0, loop_every=0):
    import json
    with open(path, "w") as f:
        for k in range(n):
            num = offset + k
            q = f"Question #{num} : what is 3+{num}={num + 3}?" + (" loop" if loop_every and k % loop_every == 0 else "")
            f.write(json.dumps({"question": q, "answer": f"work\n#### {num + 3:,}"}) + "\n")


def args_for(tmp, **kw):
    a = dict(model="qwen3.5-2b", task="gsm8k", fit_data=os.path.join(tmp, "train.jsonl"),
             test_data=os.path.join(tmp, "test.jsonl"), out_root=os.path.join(tmp, "out"), n_fit=10, n_val=8,
             n_test=12, caps_off="40,80", caps_on="80,160", arm_layers="2,4", oracle_layers="", extract_layers="",
             strengths="raw,0.05", n_boot=500, chunk_rows=5)
    a.update(kw)
    argv = []
    for k, v in a.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return argv


__all__ = ["FakeBackend", "FakeTok", "SPECIAL_ID", "THINK_DIR", "write_gsm8k", "args_for", "SimpleNamespace"]

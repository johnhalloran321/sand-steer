"""
Thinking-block token ids per model, for segment-aware steering (positions="answer", interventions.py).

Only VERIFIED entries are listed. Each was read on 2026-11-29 from the cached MLX snapshot's tokenizer.json
(`added_tokens`) and chat_template.jinja (see research-notes/patches/d2think/README.md, "Close-token
facts", for the quotes). A model that is not listed fails loudly (UnknownThinkModel): guessing a close id would
silently steer the trace (or never steer at all).

    close_ids     feeding any of these ids as decode input closes the block: that forward and every later one is
                  in the answer segment
    open_ids      ids that open a block in GENERATED text (Gemma-4: the model writes "<|channel>thought\\n" itself)
    prompt_opens  the thinking-on prompt itself opens the block (Qwen3.5: "...<|im_start|>assistant\\n<think>\\n"), so
                  every generated token starts inside it and the never-think guard does not apply
    tokens        id -> token string; checked against the LOADED tokenizer at generation time (check_tokenizer)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


class UnknownThinkModel(ValueError):
    pass


@dataclass(frozen=True)
class ThinkTokens:
    family: str
    close_ids: Tuple[int, ...]
    open_ids: Tuple[int, ...]
    prompt_opens: bool
    tokens: Tuple[Tuple[int, str], ...]
    source: str

    @property
    def never_think_guard(self) -> bool:
        """Rows whose FIRST generated token is not an open id never think: treated as closed from that step."""
        return (not self.prompt_opens) and bool(self.open_ids)


_GEMMA4 = dict(family="gemma4_channel", close_ids=(101,), open_ids=(100,), prompt_opens=False,
               tokens=((100, "<|channel>"), (101, "<channel|>")))
_QWEN35 = dict(family="qwen35_think_tag", close_ids=(248069,), open_ids=(248068,), prompt_opens=True,
               tokens=((248068, "<think>"), (248069, "</think>")))

# registry short name (steering.models.MODELS) -> verified ids
VERIFIED: Dict[str, ThinkTokens] = {
    "gemma-4-e2b-it": ThinkTokens(**_GEMMA4, source="mlx-community/gemma-4-e2b-it-bf16 @ fb0b166b: tokenizer.json "
                                                    "added_tokens 100 '<|channel>', 101 '<channel|>'; "
                                                    "chat_template.jinja:183 '<|think|>' system flag"),
    "gemma-4-e4b-it-8bit": ThinkTokens(**_GEMMA4, source="mlx-community/gemma-4-e4b-it-8bit @ 4255b21b: tokenizer.json "
                                                         "added_tokens 100 '<|channel>', 101 '<channel|>'"),
    "qwen3.5-2b": ThinkTokens(**_QWEN35, source="mlx-community/Qwen3.5-2B-bf16 @ fb270110: tokenizer.json added_tokens "
                                                "248068 '<think>', 248069 '</think>'; chat_template.jinja:149-150 "
                                                "generation prompt ends '<think>\\n' when enable_thinking"),
    "qwen3.5-4b": ThinkTokens(**_QWEN35, source="mlx-community/Qwen3.5-4B-bf16 @ 491fdc7c: tokenizer.json added_tokens "
                                                "248068 '<think>', 248069 '</think>'; chat_template.jinja:149-150"),
}


def think_tokens_for(model_id: str) -> ThinkTokens:
    """Registry name, MLX repo or HF repo -> ThinkTokens; anything else raises UnknownThinkModel."""
    from .models import resolve
    name = resolve(model_id).name
    if name not in VERIFIED:
        raise UnknownThinkModel(
            f"positions='answer' needs verified thinking-block token ids for {model_id!r} (registry name {name!r}); "
            f"verified: {sorted(VERIFIED)}. Read the close/open ids from that model's tokenizer.json + "
            f"chat_template.jinja and add them to steering/think_tokens.py:VERIFIED.")
    return VERIFIED[name]


def check_tokenizer(tt: ThinkTokens, tokenizer) -> None:
    """The loaded tokenizer must map every listed token string to the listed id (and back): a mismatch means the
    snapshot differs from the verified one -> raise, never guess."""
    bad = []
    for i, s in tt.tokens:
        got: Optional[int] = None
        try:
            got = tokenizer.convert_tokens_to_ids(s)
        except Exception as e:          # noqa: BLE001
            bad.append(f"{s!r}: convert_tokens_to_ids raised {type(e).__name__}")
            continue
        if got != i:
            bad.append(f"{s!r} -> {got} (verified {i})")
        try:
            enc = tokenizer.encode(s, add_special_tokens=False)
        except Exception:               # noqa: BLE001
            enc = None
        if enc is not None and list(enc) != [i]:
            bad.append(f"encode({s!r}) = {list(enc)} (verified single id [{i}])")
    if bad:
        raise UnknownThinkModel(f"{tt.family}: loaded tokenizer disagrees with the verified ids: {bad}")

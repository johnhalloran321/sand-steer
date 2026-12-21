"""UI-free chat session. SAND on / off is fixed when the session is created (no setter): with SAND, every user turn
is answered by Algorithm 1 in the LIVE setting (sand_steer.sand.runner.run_live: thinking-off draft, nudged draft and
thinking-on decode in lockstep; thinking-on is halted when both drafts finish with the same extracted answer, else its
answer is returned). Without SAND the turn is one plain decode (thinking off, or on if `plain_thinking`).

Answers are extracted as on GSM8K (tasks.extract_prediction: last \\boxed{}, else the last number); the paper's prompt
suffix ("Please reason step by step, and put your final answer within \\boxed{}.") is appended to the newest user turn
for decoding when `append_suffix` (default), so the drafts' answers are comparable. History keeps the visible answers
(thinking traces are never fed back)."""
from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional

DEFAULT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


class ChatSession:
    def __init__(self, setup, render_conv: Callable[[List[dict], bool], List[int]], sand: bool,
                 nudge: Optional[dict], opts, plain_thinking: bool = False, append_suffix: bool = True,
                 suffix: str = DEFAULT_SUFFIX):
        if sand and nudge is None:
            raise ValueError("SAND needs a nudge artifact")
        self._sand = bool(sand)
        self.setup, self.nudge, self.opts = setup, nudge, opts
        self.plain_thinking, self.append_suffix, self.suffix = bool(plain_thinking), bool(append_suffix), suffix
        self.history: List[dict] = []
        self._convs: Dict[str, List[dict]] = {}
        self._ids = itertools.count()
        self._render_conv = render_conv
        setup.render = lambda qid, thinking: list(render_conv(self._convs[qid], thinking))
        setup.gold = lambda qid: ""
        setup.task = "gsm8k"

    @property
    def sand(self) -> bool:            # fixed for the session's lifetime
        return self._sand

    def _turn(self, text: str) -> str:
        qid = f"turn{next(self._ids)}"
        msg = text.rstrip() + ("\n\n" + self.suffix if self.append_suffix and self.suffix else "")
        self._convs[qid] = self.history + [dict(role="user", content=msg)]
        return qid

    def ask(self, text: str) -> dict:
        from ..sand import runner
        qid = self._turn(text)
        if self._sand:
            out = runner.run_live(self.setup, [qid], self.nudge, self.opts)
            r, rec = out["results"][qid], out["records"][qid]
            chosen = rec["off"] if not r["fired"] else rec["on"]
            reply = dict(answer=chosen.get("answer_text") or "", route="think" if r["fired"] else "agree",
                         drafts=[rec["off"].get("pred"), rec["nudge"].get("pred")], pred=r["pred"],
                         tokens_live=r["live"]["tokens"] if r.get("live") else None)
        else:
            which = "on" if self.plain_thinking else "off"
            recs = runner.decode_groups(self.setup, [[self.setup.row(qid, which)]], None, self.opts)
            rec = recs[qid][0]
            reply = dict(answer=rec.get("answer_text") or "", route="plain-" + which, pred=rec.get("pred"),
                         tokens=int(rec["n_gen"]))
        self.history += [dict(role="user", content=text), dict(role="assistant", content=reply["answer"])]
        return reply

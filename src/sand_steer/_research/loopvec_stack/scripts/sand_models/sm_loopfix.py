"""loopfix_08b: the Qwen3.5-0.8B LOOP-FIXED variant "qwen3.5-0.8b-loopfix" for sand_models, as NEW code only.

No existing file changes (scope rule: every other model's code path, keys and stores stay byte-identical; tested). The
variant exists only in a process started through THIS launcher, which (1) adds the registry entry to sm_core.MODELS /
MEM_CAL in memory, (2) routes make_state for the variant to LoopfixSt and (3) extends check_key for LoopfixSt only;
then runs sand_models.main unchanged:

    python scripts/sand_models/sm_loopfix.py --model qwen3.5-0.8b-loopfix --step <step> [sand_models args]

rev 3 (user's new direction): the pick is the RELEASED fix, Astra's edit from Hugging Face
RikiyaT/Qwen3.5-0.8B-weight-space-programming (two bf16 down_proj tensors, sha256-verified; loopfix.py --step onboard),
not a reproduced LP. Two variants: qwen3.5-0.8b-loopfix (thinking-on cap 32,768) and qwen3.5-0.8b-loopfix-c8k
(cap 8,192, the user-decision alternative). Their step0 gate is REPORT-ONLY (write_step0).
Variant = the base Qwen3.5-0.8B snapshot (same repo, facts, template, stop ids) + the loopfix_08b PICK overlay
(lf_mlx.OverlayManager, applied in memory after the load; the snapshot is never written). The pick is read from
outputs/loopfix_08b/qwen3.5-0.8b-loopfix/gsm8k/pick.json, written by loopfix.py --step register ONLY after the val gate
passed; its content sha256 is in the model key (so every store, prompt table and step0 key is the edited model's).
ONE model: thinking-on and thinking-off both run on the edited model (Barry evaluates only thinking-on; README).

Settings (README "Variant settings"): thinking-on = Barry's eval protocol (think35: T 0.6, top-p 0.95, top-k 20,
presence 1.5, 32,768 new tokens), the regime the edit was fitted and selected in; thinking-off = the base 0.8B
registry's Qwen3-style off sampling (T 0.7, top-p 0.8, top-k 20), presence 0, cap 8,192. Decoder profile sized to the
stage's 9.2 GiB memguard line (README "Memory"), with decode_speed's admission cap 2 and MLX cache clamp 0.25 GiB
entered before the load (scheduling only).
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import sys
from contextlib import ExitStack
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sand_models as SMD     # noqa: E402  (unchanged; sets sys.path via sm_core)

SC = SMD.SC
ROOT = SC.ROOT
LIVE = SC.LIVE
for _r in (ROOT, LIVE):
    for _p in ("scripts/loopfix_08b", "scripts/decode_speed"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)

NAME = "qwen3.5-0.8b-loopfix"            # thinking-on cap 32,768 (the card's / Barry's protocol)
NAME_C8K = "qwen3.5-0.8b-loopfix-c8k"    # rev 3 decision alternative: thinking-on cap 8,192 (our other models' cap)
NAMES = (NAME, NAME_C8K)
BASE = "qwen3.5-0.8b"
PICK = "outputs/loopfix_08b/qwen3.5-0.8b-loopfix/gsm8k/pick.json"
WSLP_PRESENCE = dict(off=0.0, on=1.5)
CAPS = dict(off=8192, on=32768)
DS_SCHED = dict(admit=2, cache_gib=0.25)
# 9.2 GiB line (stage memguard). sm_core.mem_peak, UNcapped waves (the preflight's view): 2.99 + 1.257e-5 * 200,000 +
# 0.042 * 8 + 1.49e-5 * min(200,000, 8 * 16,640) + 1.05 + 0.3 = 9.17 GiB; with the admission cap 2 / cache 0.25 that
# the load enters: 6.90 GiB. 190,000 token-rows hold 5 rows at the 32,768 cap (35,072 each incl. the GDN state).
DECODER = dict(main=dict(max_rows=12, admit_rows=2, kv_budget=180000, kv_fail_token_rows=220000),
               retry=dict(max_rows=8, admit_rows=2, kv_budget=90000, kv_fail_token_rows=120000))
# rev 4: = decode_speed's q35prof profile for qwen3.5-0.8b (ds_speedups.Q35_PROFILES; its MEM_MODEL: 2.99 + 1.14e-5 x
# 220,000 + 0.042 x 12 + 0.976 + 0.55 = 7.53 GiB <= the 9.2 GiB stage line), with q35prof's admission cap 2 and
# cache clamp 0.25 GiB entered by LoopfixSt.load. 180,000 token-rows hold 5 rows at the 32,768 cap.


def entry(cap_on: int = 32768) -> dict:
    """rev 3: preapproved / post_step0_ack OFF: the user's rev 3 direction runs the full pipeline on the edited model,
    and the step0 gate is REPORT-ONLY for this variant (write_step0 below); the 24-item probe is skipped so step0
    always decodes its full test baselines (they are SAND's test rows)."""
    m = copy.deepcopy(SC.MODELS[BASE])
    for k in ("qwen3_style", "settings_label", "card_values"):   # no settings_label: sand_models' summary_md would
        m.pop(k, None)                                           # print the base's "presence 0" / card values

    m.update(loopfix=dict(base=BASE, pick=PICK, layers=[15, 19], stage="loopfix_08b"), wslp_presence=dict(WSLP_PRESENCE),
             caps=dict(off=CAPS["off"], on=int(cap_on)), decoder=copy.deepcopy(DECODER), on_rows=12,
             preapproved=False, post_step0_ack=False, step0_report_only=True,
             loopfix_label="Barry think35 thinking-on (T0.6/0.95/20, presence 1.5, 32,768); Qwen3-style off, cap 8,192")
    return m


def register() -> None:
    for nm, cap in ((NAME, 32768), (NAME_C8K, 8192)):
        if nm not in SC.MODELS:
            SC.MODELS[nm] = entry(cap)
        if nm not in SC.MEM_CAL and BASE in SC.MEM_CAL:
            SC.MEM_CAL[nm] = dict(SC.MEM_CAL[BASE])


def _lc():
    import lf_core as LC
    return LC


def pick_path() -> str:
    return os.path.join(ROOT, PICK)


def load_pick(path: Optional[str] = None, dcode: Optional[str] = None) -> dict:
    """The registered pick: refuses a missing pick, a pick whose gate did not pass, a pick registered under another
    decode key (dcode given), or an overlay whose content sha differs from the recorded one."""
    LC = _lc()
    p = path or pick_path()
    if not os.path.exists(p):
        SC.fail(f"{NAME}: no registered loopfix pick ({p}); run loopfix_08b (logs/queue_loopfix_08b.sh) first")
    d = json.load(open(p))
    if not (d.get("verified") is True or d.get("gate", {}).get("passed")):
        SC.fail(f"{NAME}: the loopfix pick in {p} is not verified (rev 3 onboard) and passed no gate")
    if dcode is not None and not d.get("verified") and d.get("stage_key", {}).get("dcode") != dcode:   # LP picks only
        SC.fail(f"{NAME}: the loopfix pick in {p} was registered under decode key "
                f"{d.get('stage_key', {}).get('dcode')} != the current {dcode} (re-run loopfix_08b)")
    ovp = d["overlay"] if os.path.isabs(d["overlay"]) else os.path.join(os.path.dirname(p), d["overlay"])
    return LC.load_overlay(ovp, want_sha=d["sha"])


class LoopfixSt(SMD.Q35CardSt):
    """Q35CardSt's engine (GDN-aware, per-mode presence, memory guard, parks) on the base snapshot + an overlay.
    overlay="pick" (sand_models runs): the registered pick; otherwise the loopfix stage sets it (None = base)."""

    def __init__(self, a, out_root: Optional[str] = None, overlay="pick"):
        SMD.St.__init__(self, a, out_root=out_root)       # NOT Q35CardSt.__init__ (the card's settings do not apply)
        if (SC.CAP_OFF, SC.CAP_ON) != (self.m["caps"]["off"], self.m["caps"]["on"]):
            SC.fail(f"{self.name}: caps {SC.CAP_OFF} / {SC.CAP_ON} != {self.m['caps']}")
        if self.m["sampling"] != SC.MODELS[BASE]["sampling"]:
            SC.fail(f"{self.name}: sampling differs from {BASE}'s registry sampling")
        if self.suffix != SMD.T.DEFAULT_PROMPT_SUFFIX:
            SC.fail("the pair's prompt suffix differs from the GSM8K default")
        self.ov = load_pick(dcode=self.dcode) if overlay == "pick" else overlay
        self._ovm = None
        self._ds = None

    def _extra_decode_files(self):
        import sm_q35 as SQ
        return SQ.files()

    def _extra_decode_srcs(self):
        """Only what changes decoded tokens (review rev 1 #2): the overlay arithmetic and this class's decode methods,
        by source; selection / gate / report code and docstrings never re-key the stores."""
        return SMD.Q35CardSt._extra_decode_srcs(self) + [s.encode() for s in decode_srcs()] + \
            [SC.canon(dict(DS_SCHED=DS_SCHED, presence=self.m["wslp_presence"])).encode()]

    def _sampling(self):
        out = SMD.St._sampling(self)                     # registry sampling, presence 0 (no think_steer entry)
        for md in ("off", "on"):
            out[md]["presence_penalty"] = float(self.m["wslp_presence"][md])
        return out

    def model_key(self) -> dict:
        k = SMD.St.model_key(self)
        return dict(k, loopfix_overlay=(self.ov["sha"] if self.ov else "none"))

    def load(self):
        if self.b is not None:
            return self.b
        import ds_speedups as DS
        self._ds = ExitStack()                           # before load_backend: its set_cache_limit is clamped
        self._ds.enter_context(DS.cache_limit(DS_SCHED["cache_gib"]))
        self._ds.enter_context(DS.admission_cap(DS_SCHED["admit"]))
        SMD.St.load(self)
        import lf_mlx as LM
        self._ovm = LM.OverlayManager(self.b.layers)
        self._ovm.apply(self.ov)
        if self.ov is not None:
            print(f"LOOPFIX_OVERLAY {self.name} {self.ov['kind']} {self.ov.get('name')} sha {self.ov['sha'][:16]}",
                  flush=True)
        return self.b

    def set_overlay(self, ov: Optional[dict]):
        """loopfix stage only: switch the overlay (one model load per step). Changes model_key -> new store keys."""
        self.ov = ov
        if self._ovm is not None:
            self._ovm.apply(ov)


def decode_srcs():
    import lf_core as LC
    import lf_mlx as LM
    fns = [LM.OverlayManager, LM.make_bias_down, LC.rank1_weight, LC.overlay_sha, LC.load_overlay,
           LoopfixSt.__init__, LoopfixSt._sampling, LoopfixSt.model_key, LoopfixSt.load, LoopfixSt.set_overlay]
    return [inspect.getsource(f) for f in fns]


_ORIG_MAKE_STATE = SMD.make_state
_ORIG_CHECK_KEY = SMD.check_key


_ORIG_WRITE_STEP0 = SMD.write_step0


def write_step0(S, g: dict):
    """rev 3 (user): the step0 gate is REPORT-ONLY for the loopfix variants: a failing health / gap verdict is kept in
    step0.json (gate_report_only) and the model continues (fit / val / test), so SAND's handling of the residual
    truncation is measured. Every other model: unchanged."""
    if isinstance(S, LoopfixSt) and S.m.get("step0_report_only") and not g.get("cont") and not g.get("hold"):
        g = dict(g, gate_report_only=dict(cont=False, reason=g.get("reason")), cont=True,
                 reason=f"REPORT-ONLY step0 gate (loopfix variant): {g.get('reason')}")
        print(f"LOOPFIX_STEP0_REPORT_ONLY {S.name}: {g['gate_report_only']['reason']}", flush=True)
    return _ORIG_WRITE_STEP0(S, g)


def make_state(a, out_root: Optional[str] = None):
    if a.model in NAMES:
        return LoopfixSt(a, out_root=out_root)
    return _ORIG_MAKE_STATE(a, out_root=out_root)


def check_key(S, kind: str) -> str:
    k = _ORIG_CHECK_KEY(S, kind)
    if not isinstance(S, LoopfixSt):
        return k
    src = "".join(decode_srcs()) + SC.canon(S.model_key())
    return hashlib.sha1((k + src).encode()).hexdigest()[:12]


def install() -> None:
    register()
    SMD.make_state = make_state
    SMD.check_key = check_key
    SMD.write_step0 = write_step0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--model" not in argv or argv[argv.index("--model") + 1] not in NAMES:
        SC.fail(f"sm_loopfix.py runs only --model {' / '.join(NAMES)} (every other model: sand_models.py, unchanged)")
    install()
    return SMD.main(argv)


if __name__ == "__main__":
    sys.exit(main())

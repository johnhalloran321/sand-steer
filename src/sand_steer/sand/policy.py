"""The deploy scheduling policy of the paged engine (QuickSAND), composed onto a built engine.

    park "youngest"   when rows x (capacity + one block) exceed the KV budget, park the free row (no pushed nudge draft,
                      a group the controller lets go) with the FEWEST generated tokens first, i.e. the row that is
                      cheapest to re-prefill; then the engine's own rule (park the longest) runs. "longest": the
                      engine's rule only.
    readmit "alloc"   after every decode step a parked row re-enters as soon as the rows after admission x (mean
                      ALLOCATED tokens + one block) + the admission margins fit the budget, so it never triggers a park
                      right away; the engine's own admission test (rows x the longest row) runs as well. "engine": the
                      engine's test only.
    fallback order    (runner): the cascade's thinking-on pass admits the fired questions in order of decreasing draft
                      length, longest first (LPT), rather than by prompt length.

Port of the research deploy policy (decode_speed ds_eff.DeployPolicyMixin / deploy_engine). Not ported: the research's
scoped GROW fix for the MATH engine it does not use here; the guard floor is set in engines._guard.
"""
from __future__ import annotations

from typing import Dict

PARK = ("youngest", "longest")
READMIT = ("alloc", "engine")
FALLBACK_ORDER = ("draft", "prompt")


class DeployPolicyMixin:
    sand_policy: Dict[str, str] = {}

    def _enforce_budget(self, caches, live, controller):
        if self.sand_policy.get("park") == "youngest":
            caches, live = self._park_youngest(caches, live, controller)
        return super()._enforce_budget(caches, live, controller)

    def _park_youngest(self, caches, live, controller):
        free_fn = getattr(controller, "free", lambda g: True) if controller is not None else (lambda g: True)
        while caches is not None and len(live) > 1 and \
                len(live) * (self._capacity(caches) + self.paged_bs) > self.kv_budget:
            free = [i for i, r in enumerate(live) if r.spec.push is None and free_fn(r.spec.group)]
            if not free:
                break
            i = min(free, key=lambda j: (len(live[j].gen), -j))
            self.parked.append([self._resume_spec(live[i])])
            self.parked_groups.add(live[i].spec.group)
            caches, live = self._drop(caches, live, [i])
            self.stats["parks"] += 1
            self.stats["deploy_youngest_parks"] = self.stats.get("deploy_youngest_parks", 0) + 1
        return caches, live

    def _readmit_alloc(self, caches, live, gstate):
        bs = self.paged_bs
        tot = int(caches[0].view.alloc_tokens())
        adm, marg = [], 0
        for pg in list(self.parked):
            n2 = len(live) + len(adm) + len(pg)
            t2 = tot + sum(-(-len(s.tokens) // bs) * bs for s in pg)
            m2 = marg + self.margin * len(pg)
            if n2 <= self.max_rows and n2 * (-(-t2 // n2) + bs) + m2 <= self.kv_budget:
                self.parked.remove(pg)
                adm.extend(pg)
                tot, marg = t2, m2
        if not adm:
            return caches, live
        nc, nrows = self._prefill(adm)
        self.stats["admits"] += 1
        self.stats["deploy_alloc_readmits"] = self.stats.get("deploy_alloc_readmits", 0) + len(adm)
        for r in nrows:
            gstate[r.spec.group][r.spec.branch] = r
        for i_c in range(len(caches)):
            caches[i_c].extend(nc[i_c])
        live = live + nrows
        del nc
        return caches, live

    def _after_step(self, caches, live, gstate, done, events, controller, on_group_done):
        caches, live = super()._after_step(caches, live, gstate, done, events, controller, on_group_done)
        if self.sand_policy.get("readmit") == "alloc" and self.parked and caches is not None and live:
            n0 = len(live)
            caches, live = self._readmit_alloc(caches, live, gstate)
            if len(live) > n0:                         # rows that finished on their first token leave now
                caches, live = super()._after_step(caches, live, gstate, done, events, controller, on_group_done)
        return caches, live


_CLASSES: Dict[type, type] = {}


def apply(e, park: str = "youngest", readmit: str = "alloc"):
    """Compose DeployPolicyMixin onto a built PAGED engine in place and set its policy."""
    import ds_paged as DP
    if park not in PARK or readmit not in READMIT:
        raise SystemExit(f"SAND_FAIL policy park={park!r} readmit={readmit!r}; park in {PARK}, readmit in {READMIT}")
    if not isinstance(e, DP.PagedKVMixin):
        raise SystemExit(f"SAND_FAIL the deploy policy needs the paged engine, not {type(e).__name__}")
    c = type(e)
    if c not in _CLASSES:
        _CLASSES[c] = type(f"Deploy{c.__name__}", (DeployPolicyMixin, c), {})
    e.__class__ = _CLASSES[c]
    e.sand_policy = dict(park=park, readmit=readmit)
    e.stats["deploy_policy"] = dict(e.sand_policy)
    return e

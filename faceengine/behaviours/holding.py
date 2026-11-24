"""Built-in behaviour `holding_object` (episode): a hand on a cup, bottle, remote... (docs/EXTENSIONS_SPEC.md §9.6).

Score 1 when a fresh detection of `holding_classes` contains a wrist (either one) or lies within 0.3 x shoulder
width of one, 0 otherwise; None when the detections are not fresh or no wrist is visible. It needs no class of
its own: holding_classes are always in the active vocabulary (§19.2).

details: {"object": the class seen in hand most often during the episode}.
"""
from __future__ import annotations

import logging
from collections import Counter

from . import kp
from .base import EpisodeBehaviour, behaviour

log = logging.getLogger("faceengine.behaviours")

REACH = 0.3                 # x shoulder width


@behaviour("holding_object")
class HoldingObject(EpisodeBehaviour):
    params = {"min_s": "holding_min_s", "gap_s": "holding_gap_s", "classes": "holding_classes"}

    def __init__(self, cfg, p):
        super().__init__(cfg, p)
        self.classes = tuple(kp.split_list(getattr(p, "classes", "")))

    def held(self, p, ctx) -> str | None:
        """The class of the object nearest to a wrist within reach, or None. Raises nothing for missing data."""
        ws = kp.wrists(getattr(p, "pose", None))
        if not ws:
            return None
        r = REACH * kp.body_scale(p, ctx.W, ctx.H)
        best, best_d = None, None
        for o, b in kp.fresh_objects(ctx, self.classes):
            for w in ws:
                d = kp.point_box_dist(w, b)
                if d <= r and (best_d is None or d < best_d):
                    best, best_d = o.cls, d
        return best

    def score(self, p, ctx):
        if not kp.objects_fresh(ctx) or not kp.wrists(getattr(p, "pose", None)):
            return None
        cls = self.held(p, ctx)
        if cls is None:
            return 0.0
        self.per.setdefault(p.pkey, Counter())[cls] += 1
        return 1.0

    def details(self, p, ctx):
        c = self.per.get(p.pkey)
        if not c:
            return {}
        return {"object": c.most_common(1)[0][0]}

    def ended(self, pkey):
        self.per.pop(pkey, None)

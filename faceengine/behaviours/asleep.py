"""Built-in behaviour `asleep` (episode): lying still on a couch or bed (docs/EXTENSIONS_SPEC.md §9.6).

Score 1 when ALL hold, 0 when one fails, None when it cannot tell:
    - the posture is lying (posture.posture_of, shared through p.tags)
    - the person is in a couch/bed zone (p.zone_kinds), or overlaps a fresh couch/bed detection
    - the keypoint-motion EMA is below `motion`: the mean displacement of the keypoints confident in two
      consecutive samples, in normalised display units (dx/W, dy/H)

details: {"place": the couch/bed zone (else the first zone)}.
"""
from __future__ import annotations

import logging

import numpy as np

from . import kp
from .base import EpisodeBehaviour, behaviour
from .posture import posture_of

log = logging.getLogger("faceengine.behaviours")

SLEEP_KINDS = ("couch", "bed")
MOTION_ALPHA = 0.3          # EMA weight of the newest displacement
MIN_COMMON_KPS = 3          # keypoints confident in both samples needed for a displacement


@behaviour("asleep")
class Asleep(EpisodeBehaviour):
    params = {"min_s": "asleep_min_s", "gap_s": "asleep_gap_s", "motion": "asleep_motion",
              "lying_angle": "lying_angle", "sitting_knee_deg": "sitting_knee_deg"}

    def motion(self, p, ctx) -> float | None:
        """Update and return the person's keypoint-motion EMA (None until two usable samples were seen).
        self.per[pkey] = (previous normalised xy (17x2), previous confident mask, ema)."""
        pose = getattr(p, "pose", None)
        if pose is None:
            return None
        xy = np.asarray(pose[:, :2], np.float64) / np.array([max(1, ctx.W), max(1, ctx.H)], np.float64)
        okm = np.asarray(pose[:, 2], np.float64) > kp.CONF
        prev = self.per.get(p.pkey)
        ema = None
        if prev is not None:
            pxy, pok, ema = prev
            both = okm & pok
            if int(both.sum()) >= MIN_COMMON_KPS:
                d = float(np.hypot(*(xy[both] - pxy[both]).T).mean())
                ema = d if ema is None else (1.0 - MOTION_ALPHA) * ema + MOTION_ALPHA * d
        self.per[p.pkey] = (xy, okm, ema)
        return ema

    def on_bed(self, p, ctx) -> bool:
        if set(getattr(p, "zone_kinds", ()) or ()) & set(SLEEP_KINDS):
            return True
        objs = kp.fresh_objects(ctx, SLEEP_KINDS)
        if not objs:
            return False
        pb = kp.person_box_px(p, ctx.W, ctx.H)
        pa = kp.area(pb)
        hips = kp.hips_mid(getattr(p, "pose", None)) if getattr(p, "pose", None) is not None else None
        for _o, b in objs:
            if hips is not None and kp.in_box(hips, b):
                return True
            ia = kp.inter_area(pb, b)
            if ia > 0.0 and ia >= 0.3 * min(pa, kp.area(b)):
                return True
        return False

    def score(self, p, ctx):
        m = self.motion(p, ctx)                 # always updated, so the EMA is warm when they lie down
        post = posture_of(p, ctx, self.p.lying_angle, self.p.sitting_knee_deg)
        if post is None:
            return None
        if post != "lying" or not self.on_bed(p, ctx):
            return 0.0
        if m is None:
            return None
        return 1.0 if m < float(self.p.motion) else 0.0

    def details(self, p, ctx):
        z = kp.first_zone(p, ctx, SLEEP_KINDS)
        return {"place": z} if z else {}

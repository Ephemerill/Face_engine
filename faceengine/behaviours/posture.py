"""Built-in behaviours `posture` (state: standing | sitting | lying) and `lying_down` (episode).

posture_of(p, ctx, lying_angle, sitting_knee_deg) is the shared geometry (docs/EXTENSIONS_SPEC.md §9.6):

    lying     the shoulder-mid -> hip-mid vector is more than lying_angle from vertical, or the person box is
              wider than 1.3 x its height (with the hips visible)
    sitting   the hip-knee-ankle angle is below sitting_knee_deg, or the hips-to-knee vertical drop is below
              0.35 x torso length
    standing  otherwise
    None      the hips are not visible (or, when not lying, neither knee is: seated or standing cannot be told)

It is computed once per person per frame and shared through p.tags["posture"] (posture, lying_down, asleep).
"""
from __future__ import annotations

import logging

from . import kp
from .base import EpisodeBehaviour, StateBehaviour, behaviour

log = logging.getLogger("faceengine.behaviours")

POSTURES = ("standing", "sitting", "lying")


def classify_pose(pose, box_px, lying_angle: float = 60.0, sitting_knee_deg: float = 130.0) -> str | None:
    """Pure posture geometry on one 17x3 px pose and its px xyxy box."""
    if pose is None or not kp.hips_visible(pose):
        return None
    ang = kp.torso_angle(pose)
    if ang is not None and ang > lying_angle:
        return "lying"
    if box_px is not None:
        w, h = float(box_px[2] - box_px[0]), float(box_px[3] - box_px[1])
        if h > 1e-6 and w / h > 1.3:
            return "lying"
    if not kp.knees_visible(pose):
        return None
    knee = kp.knee_angle(pose)
    if knee is not None and knee < sitting_knee_deg:
        return "sitting"
    drop, tl = kp.hip_knee_drop(pose), kp.torso_len(pose)
    if drop is not None and tl is not None and tl > 1e-6 and drop < 0.35 * tl:
        return "sitting"
    return "standing"


def posture_of(p, ctx, lying_angle: float, sitting_knee_deg: float) -> str | None:
    """The person's posture this frame (cached in p.tags["posture"])."""
    def calc():
        pose = getattr(p, "pose", None)
        if pose is None:
            return None
        return classify_pose(pose, kp.person_box_px(p, ctx.W, ctx.H), lying_angle, sitting_knee_deg)
    return kp.cached(p, "posture", calc)


@behaviour("posture")
class Posture(StateBehaviour):
    """state_changed(what="posture", data.from/to) once a new posture holds for posture_hold_s."""

    params = {"hold_s": "posture_hold_s", "lying_angle": "lying_angle", "sitting_knee_deg": "sitting_knee_deg"}

    def classify(self, p, ctx):
        return posture_of(p, ctx, self.p.lying_angle, self.p.sitting_knee_deg)


@behaviour("lying_down")
class LyingDown(EpisodeBehaviour):
    """An episode while the person is lying (score 1 lying, 0 another posture, None when it cannot tell)."""

    params = {"min_s": "lying_min_s", "gap_s": "lying_gap_s", "lying_angle": "lying_angle",
              "sitting_knee_deg": "sitting_knee_deg"}

    def score(self, p, ctx):
        post = posture_of(p, ctx, self.p.lying_angle, self.p.sitting_knee_deg)
        if post is None:
            return None
        return 1.0 if post == "lying" else 0.0

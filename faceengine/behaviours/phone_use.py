"""Built-in behaviour `phone_use` (episode): a phone in hand while looking down (docs/EXTENSIONS_SPEC.md §9.6).

    near       1.0 when a fresh "cell phone" centre is within hand_r x shoulder width of either wrist, falling
               linearly to 0 at twice that radius; 0.7 when no wrist is visible and the phone lies in the upper
               60 % of the person box
    head_down  with a face: pitch_sign x face.pitch > pitch; without one: the nose sits below the ear midpoint by
               more than 0.12 x shoulder width
    score      0.65 near + 0.35 head_down while the scene detections are fresh. With no fresh detections (scene off
               or stale): 0.45 when both wrists are together in front of the torso, below the nose, and the head is
               down (an occluded phone), else None

on_thr is 0.7 here (not the base 0.6): a phone in hand with a level head scores 0.65, which keeps a running
episode alive (>= off_thr) but does not start one; the occluded-phone fallback (0.45) likewise only sustains.

The Face.pitch sign is unverified: check it with tools/replay_events.py and flip it with
`--set phone_pitch_sign=-1` if needed.
"""
from __future__ import annotations

import logging

import numpy as np

from . import kp
from .base import EpisodeBehaviour, behaviour

log = logging.getLogger("faceengine.behaviours")

PHONE = "cell phone"


@behaviour("phone_use")
class PhoneUse(EpisodeBehaviour):
    needs = (PHONE,)
    params = {"min_s": "phone_min_s", "gap_s": "phone_gap_s", "pitch": "phone_pitch",
              "pitch_sign": "phone_pitch_sign", "hand_r": "phone_hand_r"}
    on_thr = 0.7

    # ------------------------------------------------------------------ cues
    def near(self, p, ctx, sw: float, ws: list[np.ndarray]) -> float:
        phones = kp.fresh_objects(ctx, (PHONE,))
        if not phones:
            return 0.0
        r = max(1.0, float(self.p.hand_r) * sw)
        best = 0.0
        pb = kp.person_box_px(p, ctx.W, ctx.H)
        for _o, b in phones:
            c = kp.box_center(b)
            if ws:
                d = min(float(np.hypot(*(c - w))) for w in ws)
                v = 1.0 if d <= r else max(0.0, 1.0 - (d - r) / r)
            else:
                upper = pb[1] + 0.6 * (pb[3] - pb[1])
                v = 0.7 if (pb[0] <= c[0] <= pb[2] and pb[1] <= c[1] <= upper) else 0.0
            best = max(best, v)
            if best >= 1.0:
                break
        return best

    def head_down(self, p, sw: float) -> bool:
        face = getattr(p, "face", None)
        pitch = getattr(face, "pitch", None) if face is not None else None
        if pitch is not None:
            return float(self.p.pitch_sign) * float(pitch) > float(self.p.pitch)
        return bool(kp.head_down_kp(getattr(p, "pose", None), sw))

    def occluded_phone(self, p, sw: float, ws: list[np.ndarray]) -> bool:
        """Both wrists together (< 0.5 x shoulder width), in front of the torso and below the nose."""
        pose = getattr(p, "pose", None)
        if pose is None or len(ws) < 2:
            return False
        if float(np.hypot(*(ws[0] - ws[1]))) >= 0.5 * sw:
            return False
        nose, sh, hp = kp.pt(pose, kp.NOSE), kp.shoulders_mid(pose), kp.hips_mid(pose)
        if nose is None or sh is None:
            return False
        m = (ws[0] + ws[1]) * 0.5
        if min(float(ws[0][1]), float(ws[1][1])) <= float(nose[1]):
            return False
        xs = [float(pose[i, 0]) for i in (kp.L_SH, kp.R_SH) if kp.ok(pose, i)]
        x_lo, x_hi = (min(xs), max(xs)) if len(xs) == 2 else (float(sh[0]) - 0.5 * sw, float(sh[0]) + 0.5 * sw)
        pad = 0.25 * sw
        if not (x_lo - pad <= float(m[0]) <= x_hi + pad):
            return False
        bottom = float(hp[1]) + 0.25 * sw if hp is not None else float(sh[1]) + 2.0 * sw
        return float(m[1]) <= bottom

    # ------------------------------------------------------------------ plugin API
    def score(self, p, ctx):
        pose = getattr(p, "pose", None)
        sw = kp.body_scale(p, ctx.W, ctx.H)
        ws = kp.wrists(pose)
        down = self.head_down(p, sw)
        if kp.objects_fresh(ctx):
            return 0.65 * self.near(p, ctx, sw, ws) + 0.35 * (1.0 if down else 0.0)
        if down and self.occluded_phone(p, sw, ws):
            return 0.45
        return None

    def details(self, p, ctx):
        return {"object": PHONE}

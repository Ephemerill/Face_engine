"""Guided profile completion ("Face ID style" setup).

The session walks one person through the head angles their profile is missing. For every capture:
  1. the head pose must be clearly inside the requested angle (not on a boundary),
  2. the frame must be clean at capture time (no hand, nothing cut off, nobody else in the crop, still),
  3. it must be the same person as the profile (unless the profile is still nearly empty and the user
     pointed at themselves),
  4. it must pass the full template check (occlusion, eDifFIQA utility, eyes, crowding) in the curator.
Only then is it stored, and the UI moves on. Rejections surface as a hint telling the user what to fix.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .gallery import CELL_NEED, fuse, pose_cell

# front first, then the four sides, then the corners
ORDER = [4, 3, 5, 1, 7, 0, 2, 6, 8]

HINTS = {
    "occluded": "Something is covering your face. Move your hand away.",
    "truncated": "Your face is partly out of the picture. Move back into frame.",
    "crowded": "Someone else is too close. Give yourself a little space.",
    "blurry": "Hold still for a moment.",
    "exposure": "The light on your face is too dim or too bright.",
    "low_quality": "Come a little closer and face the light.",
    "eyes_closed": "Keep your eyes open.",
    "identity": "That doesn't look like this person. Look at the camera.",
    "duplicate": "Move your head a little.",
}

# how far inside a pose cell a capture must be (stored cells split at yaw +-0.10, pitch +-0.08)
YAW_IN, YAW_OUT, PITCH_IN, PITCH_OUT = 0.075, 0.125, 0.06, 0.10
YAW_MAX, PITCH_MAX = 0.40, 0.30       # beyond this the face is too turned to be a useful template


def strict_cell(yaw: float, pitch: float) -> int:
    """Pose cell if the pose is clearly inside one (not near a boundary, not too extreme), else -1."""
    if abs(yaw) > YAW_MAX or abs(pitch) > PITCH_MAX:
        return -1
    yi = 1 if abs(yaw) <= YAW_IN else (0 if yaw < -YAW_OUT else (2 if yaw > YAW_OUT else -1))
    pi = 1 if abs(pitch) <= PITCH_IN else (0 if pitch < -PITCH_OUT else (2 if pitch > PITCH_OUT else -1))
    return -1 if yi < 0 or pi < 0 else pi * 3 + yi


class GuidedEnrollment:
    def __init__(self, cfg, gallery, curator, ident: int, subject_key: int | None = None):
        self.cfg, self.g, self.curator = cfg, gallery, curator
        self.ident = ident
        self.subject_key = subject_key     # body track the user pointed at (None = whoever is recognised)
        self.lock = threading.Lock()
        self.active = True
        self.started = time.time()
        self.need = [int(n) for n in CELL_NEED]
        self.start_have = self.have()
        self.added = [0] * 9
        self.pending = 0
        self.rejected = 0
        self.hint = ""
        self.hint_ts = 0.0
        self.yaw = self.pitch = 0.0
        self.cell = -1
        self.visible = False
        self.seen_ts = 0.0
        self.last_capture = 0.0
        self.recent: list[np.ndarray] = []
        self._pending: list[int] = []
        self.done_ts = 0.0

    # ------------------------------------------------------------------ state
    def have(self) -> list[int]:
        return self.g.coverage(self.ident)

    def target(self) -> int:
        h = self.have()
        for c in ORDER:
            if h[c] < self.need[c]:
                return c
        return -1

    @property
    def complete(self) -> bool:
        return self.target() < 0

    def progress(self) -> float:
        h = self.have()
        tot = sum(self.need)
        return sum(min(h[c], self.need[c]) for c in range(9)) / tot

    def _hint(self, key: str):
        self.hint, self.hint_ts = HINTS.get(key, ""), time.time()

    # ------------------------------------------------------------------ per-frame pose (detection thread)
    def on_pose(self, yaw: float, pitch: float, ts: float):
        self.yaw, self.pitch = float(yaw), float(pitch)
        self.cell = strict_cell(yaw, pitch)
        self.visible, self.seen_ts = True, time.time()

    def tick(self):
        if self.visible and time.time() - self.seen_ts > 0.6:
            self.visible = False
        if self.hint and time.time() - self.hint_ts > 2.5:
            self.hint = ""
        if self.active and self.complete and not self.pending and not self.done_ts:
            self.done_ts = time.time()

    # ------------------------------------------------------------------ candidate (recognition thread)
    def wants(self, yaw: float, pitch: float) -> bool:
        """Is a frame at this pose worth recognising right now? (lets the engine prioritise it)"""
        c = strict_cell(yaw, pitch)
        return self.active and c >= 0 and self.have()[c] < self.need[c]

    def offer(self, smp, ts: float):
        cfg = self.cfg
        with self.lock:
            if not self.active or self.pending >= 2 or ts - self.last_capture < 0.30:
                return
            cell = strict_cell(smp.yaw, smp.pitch)
            if cell < 0 or self.have()[cell] + self.pending_in(cell) >= self.need[cell]:
                return
            if smp.ctx is not None:
                veto = smp.ctx.veto(cfg)
                if veto:
                    self._hint(veto)
                    return
            n = self.g.count(self.ident)
            if n >= 3:      # enough of a profile to check it is really them
                score = self.g.score_for(self.ident, smp.ada, smp.arc)
                m = self.g.match(smp.ada, smp.arc)
                if score < cfg.guide_min_score or (m is not None and m.identity != self.ident
                                                   and m.score > score + 0.05):
                    self._hint("identity")
                    return
            f = fuse(smp.ada, smp.arc)
            if any(float(f @ r) > 0.94 for r in self.recent):
                self._hint("duplicate")
                return
            self.last_capture = ts
            self.recent = (self.recent + [f])[-12:]
            self._pending.append(cell)
            self.pending = len(self._pending)
        self.curator.submit(self.ident, smp, "guided", guided=lambda ok, why, c=cell: self._result(ok, why, c))

    def pending_in(self, cell: int) -> int:
        return self._pending.count(cell)

    def _result(self, ok: bool, why: str, cell: int):
        with self.lock:
            if cell in self._pending:
                self._pending.remove(cell)
            self.pending = len(self._pending)
            if ok:
                self.added[cell] += 1
                self.hint = ""
            else:
                self.rejected += 1
                self._hint(why)

    def stop(self):
        self.active = False

    # ------------------------------------------------------------------ UI snapshot
    def snapshot(self, name: str, mirrored: bool) -> dict:
        self.tick()
        have, tgt = self.have(), self.target()
        left, right = ("left", "right") if mirrored else ("right", "left")   # user's own left/right
        words = {4: "Look straight at the camera", 3: f"Slowly turn your head to the {left}",
                 5: f"Slowly turn your head to the {right}", 1: "Tilt your head up a little",
                 7: "Tilt your head down a little", 0: f"Look up and to the {left}",
                 2: f"Look up and to the {right}", 6: f"Look down and to the {left}",
                 8: f"Look down and to the {right}"}
        if tgt < 0:
            instruction = "Profile complete"
        elif not self.visible:
            instruction = "Stand in front of the camera"
        else:
            instruction = words[tgt]
        return dict(active=self.active, ident=self.ident, name=name, target=tgt, cell=self.cell,
                    have=have, need=self.need, yaw=self.yaw, pitch=self.pitch, visible=self.visible,
                    hint=self.hint if self.visible else "", instruction=instruction,
                    added=int(sum(self.added)), rejected=self.rejected, pending=self.pending,
                    progress=self.progress(), complete=tgt < 0, bound=self.subject_key is not None)

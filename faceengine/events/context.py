"""Per-frame analysis contracts: PersonCtx (one view), FrameCtx (one analysed frame) and the Analyser base.

The feed (events/feed.py) builds one FrameCtx per analysed frame and runs the selected analysers in `order`
(presence 10, zones 20, behaviours 30). Coordinates are normalised to the DISPLAY frame (0..1, mirrored like the
picture the user sees). Views and arrays are live references into the engine's result: treat them as read-only.
(docs/EXTENSIONS_SPEC.md §9.1)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import numpy as np


def _no_emit(*_a, **_kw) -> None:
    return None


@dataclass(slots=True)
class PersonCtx:
    pkey: str                             # presence key ("id:3" / "anon:7"), events.model.pkey_of
    vkey: int                             # View.key (NOT stable: relinks, re-attach, swaps change it)
    view: object                          # identity.View, READ-ONLY (live reference)
    kind: str                             # View.kind ("person" | "face" ...)
    identity: int | None
    name: str                             # View.label snapshot
    unnamed: bool
    contact: bool
    face_own: bool
    box_n: np.ndarray                     # (4,) normalised display xyxy
    pose: np.ndarray | None               # 17x3 px (read-only); None for kind == "face"
    face: object | None                   # Face seen this frame (yaw, pitch, box)
    feet: tuple[float, float] | None      # normalised: mean ankles conf>0.4, else box bottom-centre; None for "face"
    hips: tuple[float, float] | None      # mean kps 11/12 conf>0.4, else box (cx, y1+0.6h)
    center: tuple[float, float]
    shoulder_w: float | None              # normalised |k5-k6|x when both conf>0.4
    zones: set[str] = field(default_factory=set)        # place ids (filled by zones)
    zone_kinds: set[str] = field(default_factory=set)
    tags: dict = field(default_factory=dict)            # shared per-frame cache between plugins

    def point(self, anchor: str) -> tuple[float, float] | None:
        """The anchor point a Landmark asks for: "feet" | "hips" | "center" (unknown -> center)."""
        if anchor == "feet":
            return self.feet
        if anchor == "hips":
            return self.hips
        return self.center


@dataclass(slots=True)
class FrameCtx:
    res: object                           # the FrameResult (duck-typed: .frame .idx .ts .views .src .analysed)
    ts: float                             # source clock
    wall: float                           # epoch s (capture-time estimate)
    W: int                                # frame width / height in px
    H: int
    live: bool                            # camera / stream (False: a video file)
    scene: str                            # place scene slug (scene.types.place_scene_key)
    hour: int                             # local hour of `wall`
    people: list[PersonCtx] = field(default_factory=list)          # every view this frame
    present: set[str] = field(default_factory=set)                 # confirmed pkeys (after presence)
    entered: list[str] = field(default_factory=list)               # pkeys confirmed THIS step
    left: list[tuple[str, PersonCtx | None]] = field(default_factory=list)   # pkeys that left THIS step (+ last ctx)
    renames: list[tuple[str, str]] = field(default_factory=list)   # (old_pkey, new_pkey) THIS step
    objects: tuple = ()                   # SceneObjects (fresh: same src, age <= scene_hold_s), normalised display
    objects_age: float | None = None      # s since the detections (None: scene off / stale)
    placement: object | None = None       # scene.types.Placement for the current frame (None: no places / lost)
    active: dict[str, set[str]] = field(default_factory=dict)     # pkey -> active episode names (previous step)
    emit: Callable[..., None] = _no_emit  # bus.emit with scene/ts/wall pre-filled

    def person(self, pkey: str) -> PersonCtx | None:
        """The first PersonCtx with this presence key (None: not in view this frame)."""
        for p in self.people:
            if p.pkey == pkey:
                return p
        return None

    def is_active(self, pkey: str, name: str) -> bool:
        """Was episode `name` running for `pkey` at the previous step (cross-plugin conditions)?"""
        return name in self.active.get(pkey, ())


class Analyser:
    """A per-frame pipeline stage: `@ANALYSERS.register("presence") class PresenceTracker(Analyser)`.
    The feed sorts the selected analysers by `order` and calls each through its own ErrorBudget."""

    name: str = ""
    order: int = 50

    def __init__(self, cfg, services: Any = None):        # services may be None in tests
        self.cfg = cfg
        self.services = services

    def process(self, ctx: FrameCtx) -> None:
        """One analysed frame."""

    def on_cut(self, kind: str, ctx: FrameCtx | None) -> None:
        """kind: "source" (a new camera / file: flush everything) or "gen" (seek / reset: clear view-key maps)."""

    def tick(self, wall: float, live: bool) -> None:
        """About 1 Hz, also while no frames arrive."""

    def close(self, reason: str, ctx: FrameCtx | None) -> None:
        """Shutdown: flush open episodes / stays / presences."""

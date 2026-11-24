"""Zones, doors and tripwires: per-person membership of the places in the current Placement (analyser order 20).

    zone_entered / zone_left(duration) / zone_dwell(duration)   per (person, zone) stay, with hysteresis
    door_crossed {direction, method: line | appear | vanish}    doors (line threshold, or appear / vanish at a door)
    line_crossed {direction, method: line}                      kind == "line" tripwires

(docs/EXTENSIONS_SPEC.md §9.5)

Inputs: ctx.placement (None or status "lost": entering and door / line events are suppressed and every open stay
is closed with zone_left data.reason "view_lost", data.uncertain), ctx.people (only confirmed pkeys when the
presence analyser runs), ctx.entered / ctx.left (door appear / vanish, immediate zone_left) and ctx.renames (state
moves to the new pkey). Durations use the source clock (ctx.ts). Fills PersonCtx.zones / zone_kinds with the
zones whose stay is entered (between zone_entered and zone_left).

Line sides: walking p0 -> p1 as drawn (y down), "left" is the walker's left. Placement lines are only x-flipped
on a mirrored display, so the "inside" side is inverted when Placement.mirror is set (scene.landmarks docstring).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..events.context import Analyser, FrameCtx, PersonCtx
from ..plugins import ANALYSERS

log = logging.getLogger("faceengine.zones")

LINE_EXTEND = 0.10               # a crossing must hit the line segment extended by 10 % at each end
_FAR = -1.0                      # signed distance reported for a point well outside a polygon's bounding box


@dataclass
class _Stay:
    name: str
    kind: str
    inside: bool = False         # hysteresis state
    run_start: float = 0.0       # first inside sample of the current (not yet entered) run
    entered: bool = False
    start: float = 0.0           # stay start (ts of the first inside sample)
    last_in: float = 0.0
    out_since: float | None = None
    dwell_next: float = math.inf


@dataclass
class _Cross:
    cur_side: int = 0            # side of the current run of beyond-margin samples
    count: int = 0
    run_pt: tuple | None = None  # first point of the current run
    stable: int = 0              # confirmed side
    stable_pt: tuple | None = None   # last beyond-margin point on the confirmed side
    last_cross: float = -math.inf


@dataclass
class _Person:
    identity: int | None = None
    name: str = ""
    unnamed: bool = False
    last_ts: float = 0.0
    stays: dict[str, _Stay] = field(default_factory=dict)
    cross: dict[str, _Cross] = field(default_factory=dict)
    near: dict[str, float] = field(default_factory=dict)       # door id -> last ts the anchor was in / near it
    method: dict[str, str] = field(default_factory=dict)       # door id -> "line" | "edge" for this visit


@dataclass
class _Geo:
    lm: object
    contour: np.ndarray | None   # (N,1,2) float32 display, normalised
    bbox: np.ndarray | None      # x1, y1, x2, y2
    line: np.ndarray | None      # 2x2 display
    in_sign: int = 1             # sign of the signed line distance on the "inside" side


def _presence_selected(spec) -> bool:
    terms = [t.strip().lower() for t in str(spec or "").split(",") if t.strip()]
    if "-presence" in terms:
        return False
    return "all" in terms or "presence" in terms


def line_side(line: np.ndarray, pt) -> float:
    """Signed distance of pt to the infinite line p0 -> p1 (normalised units). Negative = the walker's left."""
    p0, p1 = line[0], line[1]
    dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    n = math.hypot(dx, dy)
    if n < 1e-9:
        return 0.0
    return (dx * (pt[1] - p0[1]) - dy * (pt[0] - p0[0])) / n


def crosses_segment(line: np.ndarray, a, b, sa: float, sb: float, extend: float = LINE_EXTEND) -> bool:
    """Does the motion a -> b (signed distances sa, sb of opposite sign) cross the line segment, extended by
    `extend` of its length at each end?"""
    if sa == sb:
        return False
    k = sa / (sa - sb)
    x = (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)
    p0, p1 = line[0], line[1]
    d = (float(p1[0] - p0[0]), float(p1[1] - p0[1]))
    L2 = d[0] * d[0] + d[1] * d[1]
    if L2 < 1e-12:
        return False
    t = ((x[0] - p0[0]) * d[0] + (x[1] - p0[1]) * d[1]) / L2
    return -extend <= t <= 1.0 + extend


@ANALYSERS.register("zones")
class ZoneTracker(Analyser):
    name = "zones"
    order = 20

    def __init__(self, cfg, services=None):
        super().__init__(cfg, services)
        self.require_present = _presence_selected(getattr(cfg, "analysers", "all"))
        self._people: dict[str, _Person] = {}
        self._pl = None
        self._zones: dict[str, _Geo] = {}
        self._doors: dict[str, _Geo] = {}          # kind door with an outline (appear / vanish)
        self._lines: dict[str, _Geo] = {}          # crossing landmarks with a line
        self._emit = None
        self.suspended = False

    # ------------------------------------------------------------------ geometry
    def _set_placement(self, pl, ctx: FrameCtx | None) -> None:
        old_zones, old_lines = self._zones, self._lines
        zones, doors, lines = {}, {}, {}
        m = max(float(self.cfg.zone_margin), float(self.cfg.door_margin)) + 1e-6
        for lm in getattr(pl, "landmarks", ()):
            poly = pl.polys.get(lm.id)
            line = pl.lines.get(lm.id)
            contour = bbox = None
            if poly is not None and len(poly) >= 3:
                p = np.asarray(poly, np.float32).reshape(-1, 2)
                contour = p.reshape(-1, 1, 2).copy()
                bbox = np.array([p[:, 0].min() - m, p[:, 1].min() - m, p[:, 0].max() + m, p[:, 1].max() + m])
            ln = np.asarray(line, np.float64).reshape(2, 2) if line is not None else None
            sign = 1 if lm.inside == "right" else -1
            if getattr(pl, "mirror", False):
                sign = -sign
            g = _Geo(lm, contour, bbox, ln, sign)
            if lm.zone and contour is not None:
                zones[lm.id] = g
            if lm.kind == "door" and contour is not None:
                doors[lm.id] = g
            if lm.crossing and ln is not None:
                lines[lm.id] = g
        for zid in set(old_zones) - set(zones):
            self._close_zone(zid, ctx, "removed")
        for lid, g in old_lines.items():
            ng = lines.get(lid)
            if ng is None or ng.in_sign != g.in_sign or not np.allclose(ng.line, g.line, atol=1e-6):
                for st in self._people.values():
                    st.cross.pop(lid, None)
        self._zones, self._doors, self._lines = zones, doors, lines
        self._pl = pl

    @staticmethod
    def _dist(g: _Geo, pt) -> float:
        b = g.bbox
        if pt[0] < b[0] or pt[0] > b[2] or pt[1] < b[1] or pt[1] > b[3]:
            return _FAR
        return float(cv2.pointPolygonTest(g.contour, (float(pt[0]), float(pt[1])), True))

    @staticmethod
    def _anchor(p: PersonCtx, lm):
        if p.kind == "face" and lm.anchor != "center":
            return None                                 # face-only subjects count for center-anchored places only
        return p.point(lm.anchor)

    # ------------------------------------------------------------------ emit helpers
    def _fire(self, ctx: FrameCtx | None, type: str, pkey: str, st: _Person, lm_id: str, name: str, kind: str,
              **kw) -> None:
        emit = ctx.emit if ctx is not None else self._emit
        if emit is None:
            return
        try:
            emit(type, subject=pkey, identity=st.identity, name=st.name or None, unnamed=st.unnamed, place=lm_id,
                 place_name=name, place_kind=kind, **kw)
        except Exception:
            log.exception("zones: emit %s failed", type)

    def _close_stay(self, ctx, pkey: str, st: _Person, zid: str, s: _Stay, reason: str, **data) -> None:
        if s.entered:
            self._fire(ctx, "zone_left", pkey, st, zid, s.name, s.kind, duration=max(0.0, s.last_in - s.start),
                       data={"reason": reason, **data})

    def _close_zone(self, zid: str, ctx, reason: str) -> None:
        for pkey, st in self._people.items():
            s = st.stays.pop(zid, None)
            if s is not None:
                self._close_stay(ctx, pkey, st, zid, s, reason)

    def _close_all(self, ctx, reason: str, **data) -> None:
        for pkey, st in self._people.items():
            for zid, s in list(st.stays.items()):
                self._close_stay(ctx, pkey, st, zid, s, reason, **data)
            st.stays.clear()
            st.cross.clear()

    # ------------------------------------------------------------------ renames
    def _apply_renames(self, renames) -> None:
        moved: list[tuple[str, _Person]] = []
        for old, new in renames:
            if old == new:
                continue
            st = self._people.pop(old, None)
            if st is not None:
                moved.append((new, st))
        for new, st in moved:
            cur = self._people.get(new)
            if cur is None:
                self._people[new] = st
                continue
            for zid, s in st.stays.items():                 # merge: keep the earlier stay of each zone
                c = cur.stays.get(zid)
                if c is None or (s.entered and (not c.entered or s.start < c.start)):
                    cur.stays[zid] = s
            for k, v in st.near.items():
                cur.near[k] = max(v, cur.near.get(k, -math.inf))
            for k, v in st.method.items():
                cur.method.setdefault(k, v)
            for k, v in st.cross.items():
                cur.cross.setdefault(k, v)
            cur.last_ts = max(cur.last_ts, st.last_ts)

    # ------------------------------------------------------------------ leaving the view
    def _stale(self, ts: float) -> list[str]:
        """pkeys without a sample for zone_leave_s + presence_leave_s (only used without the presence analyser)."""
        timeout = float(self.cfg.zone_leave_s) + float(getattr(self.cfg, "presence_leave_s", 3.0))
        return [k for k, st in self._people.items() if ts - st.last_ts > timeout]

    def _leave(self, ctx, pkey: str, st: _Person, last) -> None:
        """`pkey` left the view (already popped from _people): close its stays, vanish through a door."""
        if last is not None:
            st.identity, st.name, st.unnamed = last.identity, last.name, bool(last.unnamed)
        for zid, s in st.stays.items():
            self._close_stay(ctx, pkey, st, zid, s, "left_view")
        edge_s = float(self.cfg.door_edge_s)
        for did, g in self._doors.items():
            t_near = st.near.get(did)
            if t_near is None or st.method.get(did) == "line" or st.last_ts - t_near > edge_s:
                continue
            self._fire(ctx, "door_crossed", pkey, st, did, g.lm.name, g.lm.kind, direction="out",
                       data={"method": "vanish"})

    # ------------------------------------------------------------------ Analyser
    def process(self, ctx: FrameCtx) -> None:
        self._emit = ctx.emit
        if ctx.renames:
            self._apply_renames(ctx.renames)
        pl = ctx.placement
        if pl is None or getattr(pl, "status", "ok") == "lost":
            if not self.suspended:
                self.suspended = True
                self._close_all(ctx, "view_lost", uncertain=True)
            for pkey, _last in ctx.left:
                self._people.pop(pkey, None)
            if not self.require_present:
                for pkey in self._stale(float(ctx.ts)):   # stays are already closed: just forget them
                    self._people.pop(pkey, None)
            self._pl = None
            self._zones, self._doors, self._lines = {}, {}, {}
            return
        self.suspended = False
        if pl is not self._pl:
            self._set_placement(pl, ctx)
        cfg = self.cfg
        ts = float(ctx.ts)
        zm, dm = float(cfg.zone_margin), float(cfg.door_margin)
        enter_s, leave_s = float(cfg.zone_enter_s), float(cfg.zone_leave_s)
        dwell_def, dwell_rep = float(cfg.zone_dwell_s), float(cfg.dwell_repeat_s)
        n_conf, cooldown = max(1, int(cfg.door_confirm_n)), float(cfg.door_cooldown_s)
        gate = self.require_present
        seen: dict[str, PersonCtx] = {}
        for p in ctx.people:
            if p.pkey in seen or (gate and p.pkey not in ctx.present):
                continue
            seen[p.pkey] = p
            st = self._people.get(p.pkey)
            if st is None:
                st = self._people[p.pkey] = _Person()
            st.identity, st.name, st.unnamed, st.last_ts = p.identity, p.name, bool(p.unnamed), ts
            # ---- zones
            for zid, g in self._zones.items():
                lm = g.lm
                pt = self._anchor(p, lm)
                if pt is None:
                    continue
                d = self._dist(g, pt)
                s = st.stays.get(zid)
                prev = s.inside if s is not None else False
                inside = True if d >= zm else (False if d <= -zm else prev)
                if s is None:
                    if not inside:
                        continue
                    s = st.stays[zid] = _Stay(lm.name, lm.kind, run_start=ts)
                if inside:
                    if not s.inside and not s.entered:
                        s.run_start = ts
                    s.inside, s.last_in, s.out_since = True, ts, None
                    if not s.entered and ts - s.run_start >= enter_s:
                        s.entered, s.start = True, s.run_start
                        thr = float(lm.dwell_s or 0.0) or dwell_def
                        s.dwell_next = thr if thr > 0 else math.inf
                        self._fire(ctx, "zone_entered", p.pkey, st, zid, lm.name, lm.kind)
                    if s.entered and ts - s.start >= s.dwell_next:
                        dur = ts - s.start
                        self._fire(ctx, "zone_dwell", p.pkey, st, zid, lm.name, lm.kind, duration=dur)
                        if dwell_rep > 0:
                            while s.dwell_next <= dur:
                                s.dwell_next += dwell_rep
                        else:
                            s.dwell_next = math.inf
                else:
                    if s.inside:
                        s.out_since = ts
                    s.inside = False
                    if not s.entered:
                        del st.stays[zid]
                    elif s.out_since is not None and ts - s.out_since >= leave_s:
                        self._close_stay(ctx, p.pkey, st, zid, s, "outside")
                        del st.stays[zid]
            # ---- doors (appear / vanish proximity)
            for did, g in self._doors.items():
                pt = self._anchor(p, g.lm) or p.center
                if self._dist(g, pt) >= -dm:
                    st.near[did] = ts
            # ---- lines
            for lid, g in self._lines.items():
                lm = g.lm
                pt = self._anchor(p, lm)
                if pt is None:
                    continue
                sd = line_side(g.line, pt)
                if abs(sd) < dm:
                    continue                                # inside the margin: neutral
                side = 1 if sd > 0 else -1
                c = st.cross.get(lid)
                if c is None:
                    c = st.cross[lid] = _Cross()
                if side != c.cur_side:
                    c.cur_side, c.count, c.run_pt = side, 1, (pt[0], pt[1], sd)
                else:
                    c.count += 1
                if side == c.stable:
                    c.stable_pt = (pt[0], pt[1], sd)
                    continue
                if c.count < n_conf:
                    continue
                if c.stable == 0:
                    c.stable, c.stable_pt = side, (pt[0], pt[1], sd)
                    continue
                a, b = c.stable_pt, c.run_pt
                hit = a is not None and b is not None and crosses_segment(g.line, a, b, a[2], b[2])
                c.stable, c.stable_pt = side, (pt[0], pt[1], sd)
                if not hit:
                    continue
                if ts - c.last_cross < cooldown:
                    continue
                if lm.kind != "line" and st.method.get(lid) == "edge":
                    continue                                # this visit already counted by appear / vanish
                c.last_cross = ts
                direction = "in" if side == g.in_sign else "out"
                if lm.kind == "line":
                    self._fire(ctx, "line_crossed", p.pkey, st, lid, lm.name, lm.kind, direction=direction,
                               data={"method": "line"})
                else:
                    st.method[lid] = "line"
                    self._fire(ctx, "door_crossed", p.pkey, st, lid, lm.name, lm.kind, direction=direction,
                               data={"method": "line"})
        # ---- appear at a door
        for pkey in ctx.entered:
            p = seen.get(pkey)
            st = self._people.get(pkey)
            if p is None or st is None:
                continue
            for did, g in self._doors.items():
                if st.method.get(did):
                    continue
                pt = self._anchor(p, g.lm) or p.center
                if self._dist(g, pt) >= -dm:
                    st.method[did] = "edge"
                    self._fire(ctx, "door_crossed", pkey, st, did, g.lm.name, g.lm.kind, direction="in",
                               data={"method": "appear"})
        # ---- left the view: close stays, vanish through a door
        for pkey, last in ctx.left:
            st = self._people.pop(pkey, None)
            if st is not None:
                self._leave(ctx, pkey, st, last)
        if not self.require_present:
            # no presence analyser fills ctx.left: a pkey without samples for the timeout has left the view
            for pkey in self._stale(ts):
                self._leave(ctx, pkey, self._people.pop(pkey), None)
        # ---- per-person zone sets for behaviours
        for p in ctx.people:
            st = self._people.get(p.pkey)
            if st is None:
                continue
            for zid, s in st.stays.items():
                if s.entered:
                    p.zones.add(zid)
                    p.zone_kinds.add(s.kind)

    def on_cut(self, kind: str, ctx: FrameCtx | None) -> None:
        self._close_all(ctx, "cut")
        if kind == "source":
            self._people.clear()
            self._pl = None
            self._zones, self._doors, self._lines = {}, {}, {}
        else:
            for st in self._people.values():
                st.near.clear()
                st.method.clear()

    def close(self, reason: str, ctx: FrameCtx | None) -> None:
        self._close_all(ctx, reason or "shutdown")
        self._people.clear()

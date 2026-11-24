"""Places: the landmark store (doors, zones, furniture, tripwires) of each scene and detector proposals.

    PlacesStore(cfg)                     data/places/<slug>.json (+ <slug>.ref.jpg), atomic saves with a .bak
    propose_from_detections(objs, ...)   SceneObjects -> unconfirmed Landmark proposals in reference space
    apply_H, mirror_x, to_display, to_reference, validate_poly, validate_line, poly_iou, order_quad, norm_boxes

(docs/EXTENSIONS_SPEC.md §10.5, §10.4 "Proposals", coordinate convention §9.4)

Coordinates. Landmarks are stored normalised (0..1) in REFERENCE, UNMIRRORED (sensor) space. `H` maps reference
to the current unmirrored view; display = mirror_x(apply_H(H, p)) when the camera is mirrored, else apply_H(H, p).
A mirrored line is only x-flipped (its endpoints keep their order), so the side named by `Landmark.inside` is the
OTHER side on a mirrored display: consumers (zones.py) flip the side when `Placement.mirror` is set.
Line sides: walking from p0 to p1 as drawn on the picture (y down), "left" is on the walker's left hand.

Threading. Every public method is thread-safe (`lock`, an RLock). The lock is never held during file IO: saves
take a snapshot under the lock and write it outside, debounced by 0.5 s on a small timer thread ("places-save").
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, fields as dc_fields
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from .types import Landmark, Placement, slugify

log = logging.getLogger("faceengine.places")

FILE_VERSION = 1
STATUSES = ("ok", "moved", "lost", "unaligned")
ANCHORS = ("feet", "hips", "center")
SIDES = ("left", "right")
NAME_MAX = 40
KIND_MAX = 24
POLY_MIN, POLY_MAX = 3, 32
COORD_LO, COORD_HI = -0.1, 1.1
REF_MAX_W = 1280                  # reference JPEG width cap
REF_JPEG_Q = 90
SAVE_DELAY_S = 0.5                # save debounce
SAVE_RETRY_MAX_S = 30.0           # a failed save is retried with a doubling delay up to this
REPLACE_TRIES = 3                 # os.replace attempts (Windows sharing violations from scanners / indexers)
REPLACE_WAIT_S = 0.05
PROPOSAL_IOU = 0.3                # proposals overlapping an existing place more than this are dropped
_CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float64)

# detector class -> landmark kind (rules / behaviours use kinds: "fridge" in zone_kinds, couch/bed for asleep)
KIND_OF_CLASS = {"refrigerator": "fridge", "fridge": "fridge", "dining table": "table", "sofa": "couch",
                 "couch": "couch", "bed": "bed", "door": "door", "tv": "tv"}
CLASS_OF_KIND = {"fridge": "refrigerator", "table": "dining table"}
_LABELS = {"tv": "TV", "fridge": "Fridge", "table": "Table"}


# ---------------------------------------------------------------------------------------------- geometry
def apply_H(H, pts) -> np.ndarray:
    """Nx2 float32: the points mapped through the 3x3 homography H (None = identity)."""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    if H is None:
        return p.astype(np.float32)
    Hm = np.asarray(H, np.float64).reshape(3, 3)
    q = p @ Hm[:, :2].T + Hm[:, 2]
    w = q[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return (q[:, :2] / w).astype(np.float32)


def mirror_x(pts) -> np.ndarray:
    """A float32 copy with x -> 1 - x (normalised coordinates)."""
    a = np.array(pts, np.float32, copy=True).reshape(-1, 2)
    a[:, 0] = 1.0 - a[:, 0]
    return a


def to_display(pts_ref, H, mirror: bool) -> np.ndarray:
    """Reference (unmirrored) normalised points -> normalised display points."""
    p = apply_H(H, pts_ref)
    return mirror_x(p) if mirror else p


def to_reference(pts_display, H, mirror: bool) -> np.ndarray:
    """Inverse of to_display: unmirror, then H^-1. Raises ValueError for a singular H."""
    p = np.array(pts_display, np.float32, copy=True).reshape(-1, 2)
    if mirror:
        p = mirror_x(p)
    if H is None:
        return p
    try:
        Hi = np.linalg.inv(np.asarray(H, np.float64).reshape(3, 3))
    except np.linalg.LinAlgError:
        raise ValueError("The view alignment is broken; set the reference again.") from None
    return apply_H(Hi, p)


def corner_shift(Ha, Hb=None) -> tuple[float, float]:
    """(median, max) displacement of the unit-square corners between H_a and H_b (None = identity)."""
    a = apply_H(Ha, _CORNERS).astype(np.float64)
    b = apply_H(Hb, _CORNERS).astype(np.float64)
    d = np.linalg.norm(a - b, axis=1)
    return float(np.median(d)), float(d.max())


def _orient(a, b, c) -> int:
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)


def _on_seg(a, b, c) -> bool:
    return (min(a[0], b[0]) - 1e-12 <= c[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= c[1] <= max(a[1], b[1]) + 1e-12)


def segments_intersect(p1, p2, p3, p4) -> bool:
    """Closed segments p1p2 and p3p4 touch or cross."""
    o1, o2, o3, o4 = _orient(p1, p2, p3), _orient(p1, p2, p4), _orient(p3, p4, p1), _orient(p3, p4, p2)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and _on_seg(p1, p2, p3)) or (o2 == 0 and _on_seg(p1, p2, p4))
            or (o3 == 0 and _on_seg(p3, p4, p1)) or (o4 == 0 and _on_seg(p3, p4, p2)))


def _self_intersects(a: np.ndarray) -> bool:
    n = len(a)
    for i in range(n):
        p1, p2 = a[i], a[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue                                   # adjacent edges share a vertex
            if segments_intersect(p1, p2, a[j], a[(j + 1) % n]):
                return True
    return False


def _area(a: np.ndarray) -> float:
    x, y = a[:, 0], a[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def validate_poly(poly) -> np.ndarray:
    """Nx2 float32 or ValueError (user-facing): 3-32 points within [-0.1, 1.1], no self-intersection."""
    try:
        a = np.asarray(poly, np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError("A place outline must be a list of (x, y) points.") from None
    n = len(a)
    if not POLY_MIN <= n <= POLY_MAX:
        raise ValueError(f"A place outline needs {POLY_MIN} to {POLY_MAX} points (it has {n}).")
    if not np.isfinite(a).all():
        raise ValueError("A place outline has an invalid point.")
    if (a < COORD_LO).any() or (a > COORD_HI).any():
        raise ValueError("Keep the outline inside the picture.")
    if _self_intersects(a):
        raise ValueError("The outline crosses itself; move a point so the edges do not cross.")
    if abs(_area(a)) < 1e-5:
        raise ValueError("The outline is too small.")
    return a.astype(np.float32)


def validate_line(line) -> np.ndarray:
    """2x2 float32 or ValueError (user-facing)."""
    try:
        a = np.asarray(line, np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError("A line must be two (x, y) points.") from None
    if len(a) != 2:
        raise ValueError(f"A line needs exactly 2 points (it has {len(a)}).")
    if not np.isfinite(a).all():
        raise ValueError("A line has an invalid point.")
    if (a < COORD_LO).any() or (a > COORD_HI).any():
        raise ValueError("Keep the line inside the picture.")
    if float(np.linalg.norm(a[1] - a[0])) < 0.01:
        raise ValueError("The line is too short.")
    return a.astype(np.float32)


def poly_iou(a, b, res: int = 256) -> float:
    """Area IoU of two polygons (rasterised on a res x res grid over their joint bounding box)."""
    pa = np.asarray(a, np.float64).reshape(-1, 2)
    pb = np.asarray(b, np.float64).reshape(-1, 2)
    if len(pa) < 3 or len(pb) < 3:
        return 0.0
    lo = np.minimum(pa.min(0), pb.min(0))
    hi = np.maximum(pa.max(0), pb.max(0))
    if (pa.max(0) < pb.min(0)).any() or (pb.max(0) < pa.min(0)).any():
        return 0.0
    span = np.maximum(hi - lo, 1e-9)
    s = (res - 1) / span
    ma = np.zeros((res, res), np.uint8)
    mb = np.zeros((res, res), np.uint8)
    cv2.fillPoly(ma, [np.round((pa - lo) * s).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((pb - lo) * s).astype(np.int32)], 1)
    inter = int(np.count_nonzero(ma & mb))
    union = int(np.count_nonzero(ma | mb))
    return inter / union if union else 0.0


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def order_quad(q) -> np.ndarray:
    """4x2 float32 ordered clockwise on screen (y down), starting at the top-left-most point."""
    q = np.asarray(q, np.float64).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    start = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -start, axis=0).astype(np.float32)


def quad_from_points(pts) -> np.ndarray:
    """A 4-point outline of a contour (normalised Nx2): approxPolyDP(0.02 x perimeter) when that gives a convex
    quad, else the minAreaRect corners."""
    p = (np.asarray(pts, np.float64).reshape(-1, 2) * 1000.0).astype(np.float32).reshape(-1, 1, 2)
    peri = cv2.arcLength(p, True)
    approx = cv2.approxPolyDP(p, 0.02 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        q = approx.reshape(4, 2)
    else:
        q = cv2.boxPoints(cv2.minAreaRect(p))
    return order_quad(np.asarray(q, np.float64) / 1000.0)


def quad_from_mask(mask) -> np.ndarray | None:
    """The 4-point outline (normalised by the mask's own size) of the largest blob of a binary mask."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.ndim != 2 or not m.any():
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    h, w = m.shape
    c[:, 0] /= max(1, w)
    c[:, 1] /= max(1, h)
    if len(c) < 3:
        return None
    return quad_from_points(c)


def box_quad(box) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in np.asarray(box).reshape(4))
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


def bbox_of(pts) -> np.ndarray:
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], np.float64)


def norm_boxes(boxes, w: int, h: int, mirror: bool = False) -> list[tuple[float, float, float, float]]:
    """Person boxes in DISPLAY pixels of a w x h frame -> normalised UNMIRRORED xyxy. Boxes whose coordinates are
    all within [-0.5, 1.5] are taken as already normalised (a pixel box that small is meaningless)."""
    out: list[tuple[float, float, float, float]] = []
    if boxes is None:
        return out
    for b in boxes:
        try:
            x1, y1, x2, y2 = (float(v) for v in np.asarray(b, np.float64).reshape(-1)[:4])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
            x1, x2 = x1 / max(1, w), x2 / max(1, w)
            y1, y2 = y1 / max(1, h), y2 / max(1, h)
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        if mirror:
            x1, x2 = 1.0 - x2, 1.0 - x1
        out.append((x1, y1, x2, y2))
    return out


def kind_for_class(cls: str) -> str:
    return KIND_OF_CLASS.get(str(cls).lower(), slugify(cls, "_") or "zone")


def class_for(lm: Landmark) -> str:
    """The detector class a landmark can be re-found by ("" = none)."""
    return lm.cls or CLASS_OF_KIND.get(lm.kind, lm.kind if lm.kind not in ("zone", "line") else "")


def kind_label(kind: str) -> str:
    return _LABELS.get(kind, str(kind).replace("_", " ").capitalize() or "Place")


def apply_kind_defaults(lm: Landmark, kind: str) -> None:
    """Flags that follow from a kind: doors and lines are crossings (not zones), couch / bed use the hips."""
    old = lm.kind
    lm.kind = kind
    if kind == "door":
        lm.zone, lm.crossing = False, True
    elif kind == "line":
        lm.zone, lm.crossing = False, True
    elif lm.poly is not None:
        lm.zone = True
        lm.crossing = lm.line is not None and lm.crossing
    if kind in ("couch", "bed"):
        lm.anchor = "hips"
    elif old in ("couch", "bed") and lm.anchor == "hips":
        lm.anchor = "feet"


def copy_landmark(lm: Landmark, readonly: bool = False) -> Landmark:
    kw = {f.name: getattr(lm, f.name) for f in dc_fields(Landmark)}
    for k in ("poly", "line"):
        if kw[k] is not None:
            a = np.array(kw[k], np.float32, copy=True).reshape(-1, 2)
            if readonly:
                a.flags.writeable = False
            kw[k] = a
    return Landmark(**kw)


def _clean_name(name) -> str:
    s = " ".join(str(name or "").split())
    if not s:
        raise ValueError("Give the place a name.")
    if len(s) > NAME_MAX:
        raise ValueError(f"Names can be at most {NAME_MAX} characters.")
    return s


def _clean_kind(kind) -> str:
    k = slugify(str(kind or ""), "_")[:KIND_MAX]
    if not k:
        raise ValueError("Choose what kind of place this is.")
    return k


def _safe_slug(slug) -> str:
    s = re.sub(r"[^0-9A-Za-z_.-]+", "-", str(slug or "")).strip(".-")[:80]
    if not s:
        raise ValueError("invalid scene slug")
    return s


# ---------------------------------------------------------------------------------------------- proposals
def _existing_of(existing, placement) -> tuple[list[Landmark], Any, bool]:
    lms: list[Landmark] = []
    H, mirror = None, False
    if isinstance(existing, PlacesStore):
        lms = existing.landmarks()
        H = existing.H()
    elif isinstance(existing, Placement):
        lms = list(existing.landmarks)
        H, mirror = existing.H, bool(existing.mirror)
    elif existing is not None and not isinstance(existing, (str, bytes)):
        lms = [lm for lm in existing if isinstance(lm, Landmark)]
    if placement is not None:
        H, mirror = placement.H, bool(placement.mirror)
    return lms, H, mirror


def propose_from_detections(objs, existing=None, classes=None, placement=None, masks=None, now: float | None = None,
                            iou_drop: float = PROPOSAL_IOU) -> list[Landmark]:
    """Unconfirmed Landmark proposals (reference space) for detections of `classes` (default: the store's
    cfg.landmark_classes, else the Config default).

    objs       SceneObjects, normalised DISPLAY coordinates (obj.poly = mask contour on proposal passes)
    existing   a PlacesStore, a Placement, an iterable of Landmarks, or None / a scene slug (no existing places)
    placement  the Placement the detections were made under (display -> reference: unmirror, H^-1); defaults to
               the Placement given as `existing`, else the store's H without mirroring
    masks      optional binary masks aligned with objs (each covering the whole display frame)

    Outline: the mask contour through approxPolyDP(0.02 x perimeter), minAreaRect if that is not a 4-point quad,
    the box quad without a mask. Proposals overlapping an existing place (or a stronger proposal) by IoU > iou_drop
    are dropped. Doors get line = the bottom edge (inside = the room side, below) and crossing=True; couch / bed
    anchor on the hips. Never raises for one bad detection (it is skipped)."""
    lms, H, mirror = _existing_of(existing, placement)
    if classes is None:
        cfg = getattr(existing, "cfg", None)
        from ..config import Config
        classes = getattr(cfg, "landmark_classes", None) or Config.landmark_classes
    if isinstance(classes, str):
        classes = [c.strip() for c in classes.split(",") if c.strip()]
    wanted = {str(c).lower() for c in classes}
    now = time.time() if now is None else float(now)
    taken = [lm.poly for lm in lms if lm.poly is not None]
    objs = list(objs or ())
    out: list[Landmark] = []
    for i in sorted(range(len(objs)), key=lambda k: -float(getattr(objs[k], "conf", 0.0))):
        o = objs[i]
        cls = str(getattr(o, "cls", ""))
        if cls.lower() not in wanted:
            continue
        try:
            quad = None
            poly = getattr(o, "poly", None)
            if poly is not None and len(poly) >= 3:
                quad = quad_from_points(poly)
            elif masks is not None and i < len(masks) and masks[i] is not None:
                quad = quad_from_mask(masks[i])
            if quad is None:
                quad = box_quad(o.box)
            ref = np.clip(to_reference(quad, H, mirror), 0.0, 1.0)
            ref = validate_poly(order_quad(ref))
        except Exception as e:
            log.debug("proposal for %s skipped: %s", cls, e)
            continue
        if any(poly_iou(ref, p) > iou_drop for p in taken):
            continue
        kind = kind_for_class(cls)
        lm = Landmark(id=f"proposal_{len(out) + 1}", name=kind_label(kind), kind=kind, poly=ref, source="detector",
                      cls=cls, conf=float(getattr(o, "conf", 0.0)), confirmed=False, created=now, updated=now)
        if kind == "door":
            bottom = ref[np.argsort(ref[:, 1])[-2:]]
            bottom = bottom[np.argsort(bottom[:, 0])]
            lm.line = bottom.astype(np.float32)           # left -> right, so "right" is below: the room side
            lm.inside = "right"
            lm.zone, lm.crossing = False, True
        elif kind in ("couch", "bed"):
            lm.anchor = "hips"
        taken.append(ref)
        out.append(lm)
    return out


# ---------------------------------------------------------------------------------------------- store
@dataclass(frozen=True)
class Reference:
    """The reference view the aligner matches against."""
    image: np.ndarray                                     # BGR, UNMIRRORED, <= 1280 px wide (read-only)
    people: tuple[tuple[float, float, float, float], ...]  # normalised unmirrored person boxes at capture
    version: int                                          # bumps on every set_reference / open_scene
    captured: float


class PlacesStore:
    """Landmarks of the open scene, its reference view and the current alignment (§10.5).

    `version` bumps on every change (landmarks, alignment, status, reference, scene); placement(mirror) is cached
    per (version, mirror). `ref_version` bumps when the reference view changes. Set `frame_provider` to a callable
    returning (frame_bgr_display, mirror, person_boxes_px) or None: a confirmed landmark then sets the reference
    automatically when none exists (§10.5; retried on every confirmed write until one exists). A failed save is
    retried with a doubling delay. Errors meant for the user are ValueErrors."""

    def __init__(self, cfg, clock: Callable[[], float] = time.time, save_delay: float = SAVE_DELAY_S):
        self.cfg = cfg
        self.dir = Path(getattr(cfg, "places_dir", "data/places"))
        self.lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._idle = threading.Condition(self.lock)       # signalled when an in-flight save finishes
        self._inflight = 0
        self.clock = clock
        self.save_delay = float(save_delay)
        self.version = 0
        self.ref_version = 0
        self.scene = ""
        self.frame_wh: tuple[int, int] = (0, 0)
        self.frame_provider: Callable[[], Any] | None = None
        self.saves = 0                                    # completed file writes (health / tests)
        self._reset_state()
        self._timer: threading.Timer | None = None
        self._dirty = False
        self._save_fails = 0                              # consecutive failed saves (retry backoff)

    def _reset_state(self) -> None:
        self._lms: list[Landmark] = []
        self._H = np.eye(3)
        self._status = "unaligned"
        self._inliers = 0
        self._align_updated = 0.0
        self._ref_meta: dict | None = None
        self._ref_img: np.ndarray | None = None
        self._ref_people: tuple = ()
        self._corrupt = False                             # main file unreadable: moved aside, never overwritten
        self._cache: dict[tuple[int, bool], Placement] = {}

    # ------------------------------------------------------------------ paths / IO
    def _path(self, slug: str, suffix: str) -> Path:
        return self.dir / f"{slug}{suffix}"

    def _read(self, slug: str) -> tuple[dict | None, bool]:
        """(data, main_corrupt). Falls back to .bak when the main file is missing or unreadable."""
        main, bak = self._path(slug, ".json"), self._path(slug, ".json.bak")
        corrupt = False
        for p in (main, bak):
            if not p.exists():
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(d, dict) or not isinstance(d.get("landmarks", []), list):
                    raise ValueError("not a places file")
                if p is bak:
                    log.warning("places %s: using the backup %s", slug, bak.name)
                return d, corrupt
            except Exception as e:
                log.warning("places %s: %s is unreadable (%s)", slug, p.name, e)
                if p is main:
                    corrupt = True
        return None, corrupt

    def _read_ref(self, slug: str, data: dict | None) -> np.ndarray | None:
        meta = (data or {}).get("reference") or {}
        name = meta.get("image") if isinstance(meta, dict) else None
        if not name:
            return None
        p = self.dir / Path(str(name)).name
        try:
            buf = np.fromfile(str(p), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        except Exception:
            img = None
        if img is None:
            log.warning("places %s: reference image %s is missing or unreadable", slug, p.name)
        return img

    @staticmethod
    def _replace(src: Path, dst: Path) -> None:
        """os.replace, retried briefly on PermissionError (a scanner / indexer / backup tool holding the file)."""
        for k in range(REPLACE_TRIES):
            try:
                os.replace(src, dst)
                return
            except PermissionError:
                if k == REPLACE_TRIES - 1:
                    raise
                time.sleep(REPLACE_WAIT_S)

    def _write_json(self, slug: str, payload: dict, corrupt: bool) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        main, bak, tmp = self._path(slug, ".json"), self._path(slug, ".json.bak"), self._path(slug, ".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
        if main.exists():
            if corrupt:
                aside = self._path(slug, f".corrupt-{int(time.time())}.json")
                self._replace(main, aside)
                log.warning("places %s: unreadable file kept as %s", slug, aside.name)
            else:
                self._replace(main, bak)
        self._replace(tmp, main)

    def _write_bytes(self, path: Path, data: bytes) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        self._replace(tmp, path)

    # ------------------------------------------------------------------ load / save
    def open_scene(self, slug: str, frame_wh=None) -> None:
        """Load the places of a scene (falls back to .bak; an unreadable file is never overwritten: it is moved
        aside on the next save). Saves the previous scene first. The same slug again only updates frame_wh."""
        slug = _safe_slug(slug)
        with self.lock:
            if slug == self.scene:
                if frame_wh:
                    self.frame_wh = (int(frame_wh[0]), int(frame_wh[1]))
                return
        self.flush()
        data, corrupt = self._read(slug)
        ref_img = self._read_ref(slug, data)
        with self.lock:
            self._reset_state()
            self.scene = slug
            self._corrupt = corrupt
            self.frame_wh = (int(frame_wh[0]), int(frame_wh[1])) if frame_wh else (0, 0)
            if data:
                self._apply(data, ref_img)
            self.version += 1
            self.ref_version += 1
            self._dirty = False
        log.info("places %s: %d landmark(s), status %s", slug, len(self._lms), self.status())

    def _apply(self, d: dict, ref_img: np.ndarray | None) -> None:
        if not self.frame_wh or self.frame_wh == (0, 0):
            fr = d.get("frame")
            if isinstance(fr, (list, tuple)) and len(fr) == 2:
                self.frame_wh = (int(fr[0]), int(fr[1]))
        for raw in d.get("landmarks") or []:
            try:
                lm = Landmark.from_dict(raw)
                for k in ("poly", "line"):                 # lenient: clip rather than lose a stored place
                    a = getattr(lm, k)
                    if a is not None:
                        setattr(lm, k, np.clip(np.asarray(a, np.float32), COORD_LO, COORD_HI))
                lm = self._validated(lm, check_name=False)
                if any(x.id == lm.id for x in self._lms):
                    raise ValueError(f"duplicate id {lm.id}")
                self._lms.append(lm)
            except Exception as e:
                log.warning("places %s: skipping landmark %r (%s)", self.scene,
                            raw.get("id") if isinstance(raw, dict) else raw, e)
        al = d.get("alignment") or {}
        try:
            H = np.asarray(al.get("H", np.eye(3)), np.float64).reshape(3, 3)
            if np.isfinite(H).all() and abs(H[2, 2]) > 1e-12:
                self._H = H / H[2, 2]
        except Exception:
            log.warning("places %s: bad alignment H ignored", self.scene)
        st = al.get("status", "ok")
        self._status = st if st in STATUSES else "ok"
        self._inliers = int(al.get("inliers", 0) or 0)
        self._align_updated = float(al.get("updated", 0.0) or 0.0)
        meta = d.get("reference")
        if isinstance(meta, dict) and ref_img is not None:
            self._ref_meta = dict(meta)
            ref_img = np.ascontiguousarray(ref_img)
            ref_img.flags.writeable = False
            self._ref_img = ref_img
            self._ref_people = tuple(tuple(float(v) for v in b[:4]) for b in meta.get("people") or []
                                     if isinstance(b, (list, tuple)) and len(b) >= 4)

    def _payload(self) -> dict:
        return {"version": FILE_VERSION, "scene": self.scene, "frame": list(self.frame_wh),
                "reference": dict(self._ref_meta) if self._ref_meta else None,
                "alignment": {"H": [[round(float(v), 8) for v in row] for row in self._H],
                              "status": self._status, "inliers": int(self._inliers),
                              "updated": float(self._align_updated)},
                "landmarks": [lm.to_dict() for lm in self._lms]}

    def _changed(self) -> None:
        """Under the lock: bump the version, drop cached placements, schedule a debounced save."""
        self.version += 1
        self._cache = {}
        if not self.scene:
            return
        self._dirty = True
        if self._timer is None:
            t = threading.Timer(self.save_delay, self._save_now)
            t.name = "places-save"
            t.daemon = True
            self._timer = t
            t.start()

    def _save_now(self) -> None:
        with self.lock:
            self._timer = None
            if not self._dirty or not self.scene:
                return
            slug, payload, corrupt = self.scene, self._payload(), self._corrupt
            self._dirty = False
            self._inflight += 1
        try:
            with self._io_lock:
                self._write_json(slug, payload, corrupt)
            self.saves += 1
            with self.lock:
                self._save_fails = 0
                if self.scene == slug:
                    self._corrupt = False
        except Exception:
            with self.lock:
                self._save_fails += 1
                delay = min(SAVE_RETRY_MAX_S, max(0.05, self.save_delay) * 2 ** min(self._save_fails, 10))
                log.exception("places %s: save failed (attempt %d); retrying in %.1f s", slug, self._save_fails,
                              delay)
                if self.scene == slug:
                    self._dirty = True
                    if self._timer is None:              # nothing else will save it: retry on our own
                        t = threading.Timer(delay, self._save_now)
                        t.name = "places-save"
                        t.daemon = True
                        self._timer = t
                        t.start()
        finally:
            with self._idle:
                self._inflight -= 1
                self._idle.notify_all()

    def flush(self, timeout: float = 5.0) -> None:
        """Write pending changes now (cancels the debounce timer) and wait for a save already in flight."""
        with self.lock:
            t, self._timer = self._timer, None
        if t is not None:
            t.cancel()
        self._save_now()
        with self._idle:
            self._idle.wait_for(lambda: self._inflight == 0, timeout)

    def close(self) -> None:
        self.flush()

    # ------------------------------------------------------------------ reads
    def landmarks(self) -> list[Landmark]:
        """Copies of every stored landmark (confirmed or not)."""
        with self.lock:
            return [copy_landmark(lm) for lm in self._lms]

    def get(self, id: str) -> Landmark | None:
        with self.lock:
            lm = self._find(id)
            return copy_landmark(lm) if lm is not None else None

    def H(self) -> np.ndarray:
        with self.lock:
            return self._H.copy()

    def status(self) -> str:
        with self.lock:
            return self._status if self._ref_img is not None else "unaligned"

    def reference(self) -> Reference | None:
        with self.lock:
            if self._ref_img is None:
                return None
            return Reference(self._ref_img, self._ref_people, self.ref_version,
                             float((self._ref_meta or {}).get("captured", 0.0) or 0.0))

    @property
    def needs_reference(self) -> bool:
        """A confirmed landmark exists but no reference view was captured yet."""
        with self.lock:
            return self._ref_img is None and any(lm.confirmed for lm in self._lms)

    def placement(self, mirror: bool) -> Placement:
        """The confirmed landmarks mapped into the current display frame (cached per (version, mirror))."""
        mirror = bool(mirror)
        with self.lock:
            key = (self.version, mirror)
            p = self._cache.get(key)
            if p is not None:
                return p
            H = self._H.copy()
            polys: dict[str, np.ndarray] = {}
            lines: dict[str, np.ndarray] = {}
            lms: list[Landmark] = []
            for lm in self._lms:
                if not lm.confirmed:
                    continue
                if lm.poly is not None:
                    a = to_display(lm.poly, H, mirror)
                    a.flags.writeable = False
                    polys[lm.id] = a
                if lm.line is not None:
                    a = to_display(lm.line, H, mirror)
                    a.flags.writeable = False
                    lines[lm.id] = a
                lms.append(copy_landmark(lm, readonly=True))
            H.flags.writeable = False
            status = self._status if self._ref_img is not None else "unaligned"
            p = Placement(self.version, self.scene, H, mirror, status, polys, lines, tuple(lms))
            self._cache = {k: v for k, v in self._cache.items() if k[0] == self.version}
            self._cache[key] = p
            return p

    # ------------------------------------------------------------------ writes
    def _find(self, id: str) -> Landmark | None:
        for lm in self._lms:
            if lm.id == id:
                return lm
        return None

    def _need(self, id: str) -> Landmark:
        lm = self._find(id)
        if lm is None:
            raise ValueError("That place no longer exists.")
        return lm

    def _unique_id(self, name: str, skip: str | None = None) -> str:
        base = slugify(name, "_")[:40] or "place"
        ids = {lm.id for lm in self._lms if lm.id != skip}
        if base not in ids:
            return base
        n = 2
        while f"{base}_{n}" in ids:
            n += 1
        return f"{base}_{n}"

    def _check_name_free(self, name: str, skip: str | None) -> None:
        low = name.casefold()
        for lm in self._lms:
            if lm.id != skip and lm.name.casefold() == low:
                raise ValueError(f"There is already a place called \"{lm.name}\".")

    def _validated(self, lm: Landmark, check_name: bool = True) -> Landmark:
        lm = copy_landmark(lm)
        lm.name = _clean_name(lm.name)
        lm.kind = _clean_kind(lm.kind)
        lm.id = str(lm.id or "").strip()
        if lm.poly is not None:
            lm.poly = validate_poly(lm.poly)
        if lm.line is not None:
            lm.line = validate_line(lm.line)
        if lm.poly is None and lm.line is None:
            raise ValueError("A place needs an outline or a line.")
        if lm.anchor not in ANCHORS:
            raise ValueError(f"Anchor must be one of {', '.join(ANCHORS)}.")
        if lm.inside not in SIDES:
            raise ValueError("Inside must be \"left\" or \"right\".")
        lm.dwell_s = max(0.0, float(lm.dwell_s or 0.0))
        lm.conf = float(lm.conf or 0.0)
        lm.zone, lm.crossing = bool(lm.zone and lm.poly is not None), bool(lm.crossing)
        if check_name:
            self._check_name_free(lm.name, lm.id or None)
        return lm

    def upsert(self, lm: Landmark) -> Landmark:
        """Add or replace (by id) a landmark in REFERENCE space. An empty id gets a unique slug of the name.
        Returns a copy of the stored landmark. Raises ValueError (user-facing) on invalid input."""
        with self.lock:
            v = self._validated(lm)
            if not v.id:
                v.id = self._unique_id(v.name)
            now = self.clock()
            cur = self._find(v.id)
            # every confirmed write retries the automatic reference until one exists (the first try may have had
            # no frame yet)
            want_ref = v.confirmed and self._ref_img is None
            v.created = (cur.created if cur is not None and cur.created else v.created) or now
            v.updated = now
            if cur is not None:
                self._lms[self._lms.index(cur)] = v
            else:
                self._lms.append(v)
            self._changed()
            out = copy_landmark(v)
        if want_ref:
            self._auto_reference()
        return out

    def remove(self, id: str) -> None:
        with self.lock:
            self._lms.remove(self._need(id))
            self._changed()

    def rename(self, id: str, name: str) -> None:
        with self.lock:
            lm = self._need(id)
            name = _clean_name(name)
            self._check_name_free(name, id)
            lm.name, lm.updated = name, self.clock()
            self._changed()

    def set_kind(self, id: str, kind: str) -> None:
        with self.lock:
            lm = self._need(id)
            kind = _clean_kind(kind)
            if kind not in ("door", "line") and lm.poly is None:
                raise ValueError("Draw an outline first: only doors and lines can be a line alone.")
            apply_kind_defaults(lm, kind)
            lm.updated = self.clock()
            self._changed()

    def set_points(self, id: str, pts_display, placement: Placement | None = None) -> None:
        """New outline from DISPLAY points (normalised), mapped back through `placement` (unmirror, H^-1); without
        a placement the store's H and no mirroring are used. Clears needs_review."""
        with self.lock:
            lm = self._need(id)
            H, mirror = (placement.H, placement.mirror) if placement is not None else (self._H, False)
            poly = validate_poly(to_reference(pts_display, H, mirror))
            lm.poly, lm.needs_review, lm.updated = poly, False, self.clock()
            if lm.kind not in ("door", "line"):
                lm.zone = True
            self._changed()

    def set_line(self, id: str, pts_display, placement: Placement | None = None) -> None:
        """New threshold / tripwire from 2 DISPLAY points (p0 -> p1 as drawn on the unmirrored view); sets
        crossing=True. On a mirrored display the drawn direction is the mirror image, so `inside` keeps meaning
        the side of the reference line (flip_inside swaps it)."""
        with self.lock:
            lm = self._need(id)
            H, mirror = (placement.H, placement.mirror) if placement is not None else (self._H, False)
            line = validate_line(to_reference(pts_display, H, mirror))
            lm.line, lm.crossing, lm.needs_review, lm.updated = line, True, False, self.clock()
            self._changed()

    def flip_inside(self, id: str) -> None:
        with self.lock:
            lm = self._need(id)
            lm.inside = "right" if lm.inside == "left" else "left"
            lm.updated = self.clock()
            self._changed()

    def set_needs_review(self, flag: bool = True, ids: Iterable[str] | None = None) -> int:
        """Mark (or clear) needs_review on the given ids (None = every confirmed landmark). Returns how many
        changed."""
        with self.lock:
            want = None if ids is None else set(ids)
            n = 0
            for lm in self._lms:
                if (want is None and lm.confirmed) or (want is not None and lm.id in want):
                    if lm.needs_review != bool(flag):
                        lm.needs_review = bool(flag)
                        n += 1
            if n:
                self._changed()
            return n

    def confirm(self, proposal: Landmark, name: str, kind: str | None = None) -> Landmark:
        """Store a proposal as a confirmed landmark with a unique id from the name slug. The (new) kind's defaults
        are applied (doors / lines cross and are not zones, couch / bed anchor on the hips)."""
        lm = copy_landmark(proposal)
        lm.name = _clean_name(name)
        apply_kind_defaults(lm, _clean_kind(kind) if kind else _clean_kind(lm.kind))
        lm.confirmed, lm.needs_review = True, False
        lm.id, lm.created = "", 0.0                       # upsert picks the unique id under its lock
        return self.upsert(lm)

    def set_reference(self, frame_bgr_display, mirror: bool, person_boxes=()) -> None:
        """The current view becomes the reference: an UNMIRRORED JPEG (q90, <= 1280 px wide) plus the person boxes
        (display px, masked by the aligner). The current H is baked into every stored outline and line (so the
        places stay where they are on screen), then H = I and status ok."""
        img = np.asarray(frame_bgr_display)
        if img.ndim != 3 or img.shape[0] < 8 or img.shape[1] < 8:
            raise ValueError("No camera picture to use as the reference.")
        h, w = img.shape[:2]
        people = norm_boxes(person_boxes, w, h, mirror)
        if mirror:
            img = cv2.flip(img, 1)
        if w > REF_MAX_W:
            img = cv2.resize(img, (REF_MAX_W, max(1, round(h * REF_MAX_W / w))), interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, REF_JPEG_Q])
        if not ok:
            raise ValueError("Could not encode the reference picture.")
        img.flags.writeable = False
        with self.lock:
            if not self.scene:
                raise ValueError("No camera view is open.")
            slug = self.scene
            H = self._H.copy()
            if not np.allclose(H, np.eye(3), atol=1e-9):
                for lm in self._lms:
                    if lm.poly is not None:
                        lm.poly = np.clip(apply_H(H, lm.poly), COORD_LO, COORD_HI)
                    if lm.line is not None:
                        lm.line = np.clip(apply_H(H, lm.line), COORD_LO, COORD_HI)
            now = self.clock()
            self._H = np.eye(3)
            self._status, self._inliers, self._align_updated = "ok", 0, now
            self._ref_img, self._ref_people = img, tuple(people)
            self._ref_meta = {"image": f"{slug}.ref.jpg", "captured": now, "wh": [img.shape[1], img.shape[0]],
                              "people": [[round(v, 5) for v in b] for b in people]}
            self.frame_wh = (int(w), int(h))
            self.ref_version += 1
            self._changed()
        try:
            with self._io_lock:
                self._write_bytes(self._path(slug, ".ref.jpg"), buf.tobytes())
        except Exception:
            log.exception("places %s: could not write the reference image", slug)
        log.info("places %s: reference set (%dx%d, %d person box(es) masked)", slug, img.shape[1], img.shape[0],
                 len(people))

    def _auto_reference(self) -> None:
        fp = self.frame_provider
        if fp is None:
            log.info("places %s: place confirmed without a reference; it is set with the next set_reference or "
                     "confirmed place", self.scene)
            return
        try:
            got = fp()
            if got is not None:
                frame, mirror, boxes = got
                if frame is not None:
                    self.set_reference(frame, bool(mirror), boxes)
        except Exception:
            log.exception("places %s: automatic reference failed", self.scene)

    def set_alignment(self, H, status: str = "ok", inliers: int = 0) -> None:
        """Store the reference -> current homography (normalised, unmirrored) and the status."""
        Hm = np.asarray(H, np.float64).reshape(3, 3)
        if not np.isfinite(Hm).all() or abs(Hm[2, 2]) < 1e-12:
            raise ValueError("invalid homography")
        Hm = Hm / Hm[2, 2]
        if status not in STATUSES:
            raise ValueError(f"unknown alignment status '{status}'")
        with self.lock:
            same = np.allclose(Hm, self._H, atol=1e-9) and status == self._status
            self._inliers = int(inliers)
            if same:
                return
            self._H, self._status, self._align_updated = Hm, status, self.clock()
            self._changed()

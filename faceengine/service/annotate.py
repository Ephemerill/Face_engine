"""The small annotated frame for the web viewer and notification snapshots (docs/EXTENSIONS_SPEC.md §13.5).

    img = draw_small(res, placement, scene_latest, width=960, active=feed_active)
    jpg = annotated_jpeg(res, services, cfg)          # the same, from a Services object, JPEG-encoded

draw_small resizes FIRST (the resize makes the copy; `res.frame` is never written), then draws places (zone fills,
door / line strokes with a chevron toward the inside), detected objects (thin boxes + name), and people (box, label,
behaviour tags from the feed's `active` map). It has its own small palette and never imports faceengine.ui (which
imports the engine).
"""
from __future__ import annotations

import colorsys
import logging

import cv2
import numpy as np

from ..events.model import pkey_of

log = logging.getLogger("faceengine.annotate")

FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR
GREY = (160, 160, 160)
WHITE = (255, 255, 255)
ACCENT = (255, 150, 10)          # zones (blue)
ORANGE = (20, 140, 255)          # doors / lines
PURPLE = (200, 90, 175)          # couch / bed
OBJECT = (90, 220, 120)          # detected objects (green)
ZONE_ALPHA = 0.14


def person_color(key: int, known: bool) -> tuple[int, int, int]:
    """A stable colour per subject (golden-ratio hue walk); unknown people are grey."""
    if not known:
        return GREY
    h = (int(key) * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.70, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def kind_color(kind: str) -> tuple[int, int, int]:
    if kind in ("door", "line"):
        return ORANGE
    if kind in ("couch", "bed"):
        return PURPLE
    return ACCENT


def label(img: np.ndarray, text: str, x: int, y: int, color, scale: float = 0.45, thick: int = 1) -> None:
    """A filled tag with dark or light text (by the tag's luminance), kept inside the image."""
    if not text:
        return
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    H, W = img.shape[:2]
    x = int(max(0, min(x, W - tw - 6)))
    y = int(max(th + 4, min(y, H - 2)))
    cv2.rectangle(img, (x, y - th - 5), (x + tw + 6, y + base - 1), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    tc = (20, 20, 20) if lum > 140 else WHITE
    cv2.putText(img, text, (x + 3, y - 2), FONT, scale, tc, thick, cv2.LINE_AA)


def _px(a, W: int, H: int) -> np.ndarray:
    p = np.asarray(a, np.float32).reshape(-1, 2) * np.float32([W, H])
    return np.round(p).astype(np.int32)


def _chevron(img, line_px: np.ndarray, inside: str, mirror: bool, color) -> None:
    """A small arrow at the line's midpoint pointing to the "inside" side (scene.zones.line_side convention: the
    right side of p0 -> p1 is the normal (-dy, dx); a mirrored display swaps the sides)."""
    p0, p1 = line_px[0].astype(np.float32), line_px[1].astype(np.float32)
    d = p1 - p0
    n = float(np.hypot(d[0], d[1]))
    if n < 4:
        return
    sign = 1.0 if inside == "right" else -1.0
    if mirror:
        sign = -sign
    nv = np.float32([-d[1], d[0]]) / n * sign
    tv = d / n
    m = (p0 + p1) * 0.5
    L = max(8.0, min(18.0, n * 0.15))
    tip = m + nv * L
    a = m + nv * (L * 0.35) + tv * (L * 0.45)
    b = m + nv * (L * 0.35) - tv * (L * 0.45)
    cv2.line(img, tuple(np.round(m).astype(int)), tuple(np.round(tip).astype(int)), color, 2, cv2.LINE_AA)
    cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(tip).astype(int)), color, 2, cv2.LINE_AA)
    cv2.line(img, tuple(np.round(b).astype(int)), tuple(np.round(tip).astype(int)), color, 2, cv2.LINE_AA)


def _draw_places(img: np.ndarray, placement) -> None:
    H, W = img.shape[:2]
    lms = list(getattr(placement, "landmarks", ()) or ())
    polys = getattr(placement, "polys", {}) or {}
    lines = getattr(placement, "lines", {}) or {}
    mirror = bool(getattr(placement, "mirror", False))
    filled = False
    over = img.copy()
    for lm in lms:
        poly = polys.get(lm.id)
        if poly is None or len(poly) < 3 or not getattr(lm, "zone", True):
            continue
        cv2.fillPoly(over, [_px(poly, W, H)], kind_color(lm.kind))
        filled = True
    if filled:
        cv2.addWeighted(over, ZONE_ALPHA, img, 1.0 - ZONE_ALPHA, 0, img)
    for lm in lms:
        col = kind_color(lm.kind)
        poly = polys.get(lm.id)
        pts = None
        if poly is not None and len(poly) >= 3:
            pts = _px(poly, W, H)
            cv2.polylines(img, [pts], True, col, 1 if getattr(lm, "needs_review", False) else 2, cv2.LINE_AA)
        ln = lines.get(lm.id)
        lpx = None
        if ln is not None and len(ln) == 2:
            lpx = _px(ln, W, H)
            cv2.line(img, tuple(lpx[0]), tuple(lpx[1]), col, 2, cv2.LINE_AA)
            if getattr(lm, "crossing", False):
                _chevron(img, lpx, getattr(lm, "inside", "left"), mirror, col)
        anchor = pts if pts is not None else lpx
        if anchor is not None:
            c = anchor.reshape(-1, 2).mean(axis=0)
            name = str(getattr(lm, "name", "") or lm.id)
            (tw, _), _ = cv2.getTextSize(name, FONT, 0.4, 1)
            label(img, name, int(c[0] - tw / 2), int(c[1]), col, 0.4)


def _draw_objects(img: np.ndarray, objects) -> None:
    H, W = img.shape[:2]
    for o in objects:
        try:
            b = np.asarray(o.box, np.float32).reshape(4) * np.float32([W, H, W, H])
        except Exception:
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in b)
        cv2.rectangle(img, (x1, y1), (x2, y2), OBJECT, 1, cv2.LINE_AA)
        label(img, f"{o.cls} {float(o.conf):.2f}", x1, y1 - 1, OBJECT, 0.38)


def _draw_people(img: np.ndarray, views, s: float, active: dict | None) -> None:
    for v in sorted(views or (), key=lambda v: getattr(v, "identity", None) is not None):
        known = getattr(v, "identity", None) is not None
        try:
            col = person_color(int(getattr(v, "color_key", 0) or 0), known)
        except (TypeError, ValueError):
            col = GREY
        kind = getattr(v, "kind", "person")
        face = getattr(v, "face", None)
        box = np.asarray(v.box, np.float32).reshape(4) * s
        if kind == "face" and face is not None:
            box = np.asarray(face.box, np.float32).reshape(4) * s
        x1, y1, x2, y2 = (int(round(float(c))) for c in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if known else 1, cv2.LINE_AA)
        if face is not None and kind != "face":
            fb = (np.asarray(face.box, np.float32).reshape(4) * s).round().astype(int)
            cv2.rectangle(img, (int(fb[0]), int(fb[1])), (int(fb[2]), int(fb[3])), col, 1, cv2.LINE_AA)
        label(img, str(getattr(v, "label", "") or ""), x1, y1 - 2, col, 0.48 if known else 0.42)
        if active:
            try:
                tags = active.get(pkey_of(v))
            except Exception:
                tags = None
            if tags:
                label(img, " / ".join(sorted(str(t).replace("_", " ") for t in tags)), x1, y2 + 14,
                      (60, 60, 60), 0.4)


def draw_small(res, placement=None, scene=None, width: int = 960, active: dict | None = None,
               show_objects: bool = True, show_zones: bool = True, max_age: float | None = 2.5) -> np.ndarray | None:
    """A new BGR image of `res.frame` scaled down to `width` (never up) with places, objects and people drawn.

    placement: scene.types.Placement in display coordinates (or None); scene: the newest SceneResult (used only
    when it belongs to this result's source and is at most `max_age` seconds of source time old); active: the
    feed's {pkey: {behaviour names}}. Returns None when the result has no frame."""
    frame = getattr(res, "frame", None)
    if frame is None or getattr(frame, "ndim", 0) < 2:
        return None
    h, w = frame.shape[:2]
    s = min(1.0, float(width) / float(w)) if width and w else 1.0
    if s < 1.0:
        img = cv2.resize(frame, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    else:
        img = frame.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    try:
        if show_zones and placement is not None and getattr(placement, "status", "") != "lost":
            _draw_places(img, placement)
    except Exception:
        log.exception("drawing places failed")
    try:
        if show_objects and scene is not None and getattr(scene, "src_id", None) == id(getattr(res, "src", None)):
            age = float(getattr(res, "ts", 0.0)) - float(getattr(scene, "ts", 0.0))
            if max_age is None or -0.05 <= age <= max_age:
                _draw_objects(img, getattr(scene, "objects", ()) or ())
    except Exception:
        log.exception("drawing objects failed")
    try:
        _draw_people(img, getattr(res, "views", ()), s, active)
    except Exception:
        log.exception("drawing people failed")
    return img


def placement_of(services, res):
    scene = getattr(services, "scene", None)
    pl = getattr(scene, "placement", None) if scene is not None else None
    if callable(pl):
        pl = pl()
    if pl is None:
        places = getattr(services, "places", None)
        if places is not None:
            try:
                pl = places.placement(bool(getattr(getattr(res, "src", None), "mirror", False)))
            except Exception:
                pl = None
    if pl is not None:                                 # a live mirror toggle: flip what the scene worker built
        mirror = bool(getattr(getattr(res, "src", None), "mirror", False))
        if bool(getattr(pl, "mirror", mirror)) != mirror:
            try:
                pl = _flipped(pl, mirror)
            except Exception:
                pl = None
    return pl


def _flipped(pl, mirror: bool):
    """The Placement with display x flipped (only the display mapping changes on a mirror toggle, §9.4)."""
    import dataclasses

    def flip(a):
        b = np.array(a, np.float32, copy=True).reshape(-1, 2)
        b[:, 0] = 1.0 - b[:, 0]
        return b
    return dataclasses.replace(pl, mirror=mirror, polys={k: flip(v) for k, v in pl.polys.items()},
                               lines={k: flip(v) for k, v in pl.lines.items()})


def annotate_services(res, services, cfg, width: int | None = None) -> np.ndarray | None:
    """draw_small with everything taken from a Services object (scene, places, feed) and cfg (web_width,
    show_objects, show_zones, scene_hold_s)."""
    scene = getattr(services, "scene", None)
    latest = getattr(scene, "latest", None) if scene is not None else None
    feed = getattr(services, "feed", None)
    ctx = getattr(feed, "last_ctx", None) if feed is not None else None
    active = getattr(ctx, "active", None) if ctx is not None else None
    return draw_small(res, placement_of(services, res), latest,
                      width=int(width if width is not None else getattr(cfg, "web_width", 960)),
                      active=active, show_objects=bool(getattr(cfg, "show_objects", True)),
                      show_zones=bool(getattr(cfg, "show_zones", True)),
                      max_age=float(getattr(cfg, "scene_hold_s", 2.5)))


def encode_jpeg(img: np.ndarray | None, quality: int = 75) -> bytes | None:
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(max(10, min(100, quality)))])
    return buf.tobytes() if ok else None


def annotated_jpeg(res, services, cfg, width: int | None = None) -> bytes | None:
    """The annotated, JPEG-encoded newest frame (rules snapshots, /snapshot.jpg). None without a frame."""
    if res is None:
        return None
    return encode_jpeg(annotate_services(res, services, cfg, width), int(getattr(cfg, "web_jpeg_q", 75)))

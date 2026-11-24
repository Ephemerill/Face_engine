"""Keypoint and geometry helpers shared by the behaviour plugins (docs/EXTENSIONS_SPEC.md §9.6).

All geometry is done in PIXELS of the analysed frame (isotropic, so angles and distances are meaningful):
`PersonCtx.pose` is 17x3 px (COCO order), scene object boxes are converted from normalised display coordinates
with `box_px`. A keypoint counts when its confidence is above `CONF` (0.35).

Wrists are always checked BOTH (9 and 10): the left/right naming of the pose model and the face model differ
(identity.py notes it), and a phone in either hand counts the same.

numpy only: no cv2, no engine import.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np

CONF = 0.35

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
WRISTS = (L_WR, R_WR)
LEGS = ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK))

_MISS = object()


def cached(p, key: str, fn: Callable[[], object]):
    """Per-frame memo in `p.tags` (shared between plugins: e.g. the posture is computed once per person)."""
    tags = getattr(p, "tags", None)
    if tags is None:
        return fn()
    v = tags.get(key, _MISS)
    if v is _MISS:
        v = fn()
        tags[key] = v
    return v


# ---------------------------------------------------------------------------------------------- keypoints
def ok(pose, i: int, conf: float = CONF) -> bool:
    return pose is not None and float(pose[i, 2]) > conf


def pt(pose, i: int, conf: float = CONF) -> np.ndarray | None:
    """Keypoint i as a float (x, y) px array, or None when missing / not confident."""
    if not ok(pose, i, conf):
        return None
    return np.asarray(pose[i, :2], np.float64)


def mid(pose, i: int, j: int, conf: float = CONF) -> np.ndarray | None:
    """Mean of keypoints i and j; one confident side is enough; None when neither is visible."""
    a, b = pt(pose, i, conf), pt(pose, j, conf)
    if a is None:
        return b
    if b is None:
        return a
    return (a + b) * 0.5


def wrists(pose, conf: float = CONF) -> list[np.ndarray]:
    """Every confident wrist (0, 1 or 2), left/right naming ignored."""
    out = []
    for i in WRISTS:
        w = pt(pose, i, conf)
        if w is not None:
            out.append(w)
    return out


def shoulders_mid(pose) -> np.ndarray | None:
    return mid(pose, L_SH, R_SH)


def hips_mid(pose) -> np.ndarray | None:
    return mid(pose, L_HIP, R_HIP)


def hips_visible(pose) -> bool:
    return ok(pose, L_HIP) or ok(pose, R_HIP)


def torso_len(pose) -> float | None:
    """Shoulder-mid to hip-mid distance (px)."""
    s, h = shoulders_mid(pose), hips_mid(pose)
    if s is None or h is None:
        return None
    return float(np.hypot(*(s - h)))


def torso_angle(pose) -> float | None:
    """Angle (degrees, 0..90) of the shoulder-mid -> hip-mid vector from vertical: 0 upright, 90 horizontal.
    Upside down counts as vertical (the axis matters, not the direction)."""
    s, h = shoulders_mid(pose), hips_mid(pose)
    if s is None or h is None:
        return None
    dx, dy = float(h[0] - s[0]), float(h[1] - s[1])
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return None
    return math.degrees(math.acos(min(1.0, abs(dy) / n)))


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    """Angle ABC in degrees."""
    u, v = a - b, c - b
    nu, nv = float(np.hypot(*u)), float(np.hypot(*v))
    if nu < 1e-6 or nv < 1e-6:
        return None
    cos = float(np.dot(u, v)) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def knee_angle(pose) -> float | None:
    """The smaller hip-knee-ankle angle of the two legs (degrees; 180 = straight). A leg missing its own hip uses
    the hip midpoint. None when no leg has a confident knee and ankle."""
    if pose is None:
        return None
    hm = hips_mid(pose)
    best = None
    for hip, knee, ank in LEGS:
        k, a = pt(pose, knee), pt(pose, ank)
        h = pt(pose, hip)
        if h is None:
            h = hm
        if k is None or a is None or h is None:
            continue
        ang = _angle(h, k, a)
        if ang is not None and (best is None or ang < best):
            best = ang
    return best


def knees_visible(pose) -> bool:
    return ok(pose, L_KNEE) or ok(pose, R_KNEE)


def hip_knee_drop(pose) -> float | None:
    """Vertical px from the hip midpoint down to the HIGHER confident knee (small when seated: the thighs are
    roughly horizontal). None without hips or knees."""
    h = hips_mid(pose)
    if h is None:
        return None
    ys = [float(pose[i, 1]) for i in (L_KNEE, R_KNEE) if ok(pose, i)]
    if not ys:
        return None
    return min(ys) - float(h[1])


def shoulder_px(p, W: int) -> float | None:
    """Shoulder width in px: PersonCtx.shoulder_w (normalised x) when the feed filled it, else |k5 - k6|."""
    sw = getattr(p, "shoulder_w", None)
    if sw is not None and sw > 0:
        return float(sw) * W
    pose = getattr(p, "pose", None)
    a, b = pt(pose, L_SH), pt(pose, R_SH)
    if a is not None and b is not None:
        d = float(np.hypot(*(a - b)))
        if d > 1.0:
            return d
    return None


def body_scale(p, W: int, H: int) -> float:
    """A px length that scales with the person: the shoulder width, else 0.6 x torso length, else 0.5 x the box
    width (never below 4 px)."""
    sw = shoulder_px(p, W)
    if sw is not None:
        return max(4.0, sw)
    tl = torso_len(getattr(p, "pose", None))
    if tl is not None and tl > 1.0:
        return max(4.0, 0.6 * tl)
    b = person_box_px(p, W, H)
    return max(4.0, 0.5 * float(b[2] - b[0]))


def head_down_kp(pose, sw_px: float | None) -> bool | None:
    """Body-keypoint head-down cue: the nose sits below the ear midpoint by more than 0.12 x shoulder width.
    None when the nose or both ears (or the scale) are missing."""
    if pose is None or not sw_px:
        return None
    nose, ears = pt(pose, NOSE), mid(pose, L_EAR, R_EAR)
    if nose is None or ears is None:
        return None
    return float(nose[1] - ears[1]) > 0.12 * float(sw_px)


# ---------------------------------------------------------------------------------------------- boxes
def box_px(box_n, W: int, H: int) -> np.ndarray:
    """Normalised display xyxy -> px xyxy (float64)."""
    b = np.asarray(box_n, np.float64).reshape(4)
    return b * np.array([W, H, W, H], np.float64)


def person_box_px(p, W: int, H: int) -> np.ndarray:
    return box_px(p.box_n, W, H)


def in_box(point, box, margin: float = 0.0) -> bool:
    x, y = float(point[0]), float(point[1])
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin


def point_box_dist(point, box) -> float:
    """Euclidean px distance from a point to a box (0 inside)."""
    x, y = float(point[0]), float(point[1])
    dx = max(box[0] - x, 0.0, x - box[2])
    dy = max(box[1] - y, 0.0, y - box[3])
    return math.hypot(dx, dy)


def box_center(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], np.float64)


def inter_area(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return float(w * h) if w > 0 and h > 0 else 0.0


def area(b) -> float:
    return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))


# ---------------------------------------------------------------------------------------------- scene / places
def objects_fresh(ctx) -> bool:
    """True when the frame carries detections from a current scene pass (the feed sets objects_age=None when the
    scene detector is off, or its newest result is from another source or older than scene_hold_s)."""
    return getattr(ctx, "objects_age", None) is not None


def fresh_objects(ctx, classes: Iterable[str]) -> list[tuple[object, np.ndarray]]:
    """[(SceneObject, box px)] of the given classes; [] when the detections are not fresh."""
    if not objects_fresh(ctx):
        return []
    want = set(classes)
    out = []
    for o in getattr(ctx, "objects", ()) or ():
        if getattr(o, "cls", None) in want:
            out.append((o, box_px(o.box, ctx.W, ctx.H)))
    return out


def split_list(v) -> list[str]:
    """A comma string (Config list field) or a sequence -> stripped non-empty names."""
    if isinstance(v, (list, tuple, set, frozenset)):
        return [str(s).strip() for s in v if str(s).strip()]
    return [s.strip() for s in str(v or "").split(",") if s.strip()]


def zone_info(ctx, zid: str | None) -> tuple[str | None, str | None, str | None]:
    """(place id, place name, place kind) for a zone id, names from the current Placement when available."""
    if not zid:
        return None, None, None
    pl = getattr(ctx, "placement", None)
    lm = None
    if pl is not None:
        get = getattr(pl, "get", None)
        try:
            lm = get(zid) if get is not None else None
        except Exception:
            lm = None
    if lm is None:
        return zid, None, None
    return zid, getattr(lm, "name", None) or None, getattr(lm, "kind", None) or None


def first_zone(p, ctx=None, kinds: Iterable[str] | None = None) -> str | None:
    """The person's first current zone (sorted ids, so it is deterministic). With `kinds`, a zone of one of those
    kinds is preferred when the Placement can tell."""
    zones = sorted(getattr(p, "zones", ()) or ())
    if not zones:
        return None
    if kinds and ctx is not None:
        want = set(kinds)
        for z in zones:
            if zone_info(ctx, z)[2] in want:
                return z
    return zones[0]

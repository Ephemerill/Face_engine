"""Decoding of the YOLOE-26 seg end-to-end head, and the letterbox maths around it (docs/EXTENSIONS_SPEC.md §10.3).

The exported detector (scene/export.py) has two outputs:

    output0  (1, 300, 38) float   NMS-free top-300 rows: x1, y1, x2, y2 (network-input pixels), score, class index,
                                  32 mask coefficients
    output1  (1, 32, h/4, w/4)    mask prototypes (optional: a detect-only export has none)

`decode_e2e_seg` turns them into SceneObjects with boxes normalised to the source (display) frame. Masks are only
computed when asked (proposal passes): sigmoid(coeffs @ proto) per kept row, cropped to its box, thresholded at 0.5;
the largest contour becomes a normalised polygon.

numpy only at import; cv2 is imported lazily for mask upsampling / contours (masks=True).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .types import SceneObject

log = logging.getLogger("faceengine.scene")

NM = 32                          # mask coefficients per row
ROW = 6 + NM                     # x1 y1 x2 y2 score cls + coefficients
MAX_POLY = 32                    # PlacesStore accepts 3-32 points


def input_size(frame_w: int, frame_h: int, long_side: int) -> tuple[int, int]:
    """Network input (w, h): the frame's aspect at `long_side`, both sides rounded up to multiples of 32
    (the same rule as persons.input_size, kept here so the scene package never imports the person pipeline)."""
    s = long_side / max(frame_w, frame_h)
    return (max(32, int(np.ceil(frame_w * s / 32)) * 32), max(32, int(np.ceil(frame_h * s / 32)) * 32))


@dataclass(frozen=True)
class Letterbox:
    """A W x H frame resized by `gain` to nw x nh and centred in a w x h canvas at (px, py) (Ultralytics LetterBox,
    the same maths as persons.NativePersonTracker.detect)."""
    W: int
    H: int
    w: int
    h: int
    nw: int
    nh: int
    px: int
    py: int

    @classmethod
    def fit(cls, W: int, H: int, w: int, h: int) -> "Letterbox":
        gain = min(h / H, w / W)
        nw, nh = max(round(W * gain), 1), max(round(H * gain), 1)
        px, py = round((w - nw) / 2 - 0.1), round((h - nh) / 2 - 0.1)
        return cls(int(W), int(H), int(w), int(h), int(nw), int(nh), int(px), int(py))

    @property
    def identity(self) -> bool:
        """True when the frame fills the canvas exactly (no resize, no padding)."""
        return (self.nw, self.nh, self.px, self.py) == (self.W, self.H, 0, 0) and (self.w, self.h) == (self.W, self.H)

    def to_norm(self, xy: np.ndarray) -> np.ndarray:
        """Canvas pixel coordinates (..., 2k) laid out x, y, x, y ... -> normalised frame coordinates."""
        a = np.asarray(xy, np.float32)
        k = a.shape[-1] // 2
        off = np.tile(np.float32([self.px, self.py]), k)
        sc = np.tile(np.float32([self.nw, self.nh]), k)
        return (a - off) / sc

    def to_canvas(self, xy_norm: np.ndarray) -> np.ndarray:
        """Inverse of to_norm."""
        a = np.asarray(xy_norm, np.float32)
        k = a.shape[-1] // 2
        off = np.tile(np.float32([self.px, self.py]), k)
        sc = np.tile(np.float32([self.nw, self.nh]), k)
        return a * sc + off


def class_conf(names: list[str], default: float, conf_for=None) -> np.ndarray:
    """Per-class thresholds (len(names),): conf_for(name) (a VocabSource.conf_for) when it gives a number, else
    `default`. Never raises."""
    out = np.full(len(names), float(default), np.float32)
    if conf_for is None:
        return out
    for i, n in enumerate(names):
        try:
            c = conf_for(n)
        except Exception:
            c = None
        if c is not None:
            try:
                out[i] = float(c)
            except (TypeError, ValueError):
                pass
    return out


def check_layout(det_shape, proto_shape, w: int, h: int) -> str | None:
    """None if the outputs look like the YOLOE-26 seg end-to-end head at a (w, h) input, else the reason."""
    det_shape = tuple(int(s) for s in det_shape)
    if len(det_shape) != 3 or det_shape[0] != 1 or det_shape[2] != ROW:
        return f"detections {det_shape}, expected (1, N, {ROW})"
    if proto_shape is not None:
        proto_shape = tuple(int(s) for s in proto_shape)
        want = (1, NM, h // 4, w // 4)
        if proto_shape != want:
            return f"prototypes {proto_shape}, expected {want}"
    return None


def decode_e2e_seg(det: np.ndarray, proto: np.ndarray | None, conf, names: list[str], geom: Letterbox,
                   masks: bool = False) -> tuple[list[SceneObject], list[np.ndarray] | None]:
    """Rows -> SceneObjects (boxes normalised to the source frame, clipped to [0, 1]).

    conf   a float, or a per-class array (class_conf) indexed by the class column
    masks  compute masks (needs `proto`): returns (objects with .poly, [bool (nh, nw) mask per object]) where a
           mask covers the whole frame at detector resolution; otherwise (objects, None).
    Rows with a class index outside `names` or an empty box are dropped."""
    rows = np.asarray(det, np.float32).reshape(-1, ROW)
    nc = len(names)
    if nc == 0 or rows.shape[0] == 0:
        return [], ([] if masks else None)
    cls = np.rint(rows[:, 5]).astype(np.int64)
    ok = (cls >= 0) & (cls < nc)
    thr = np.asarray(conf, np.float32)
    if thr.ndim == 0:
        keep = ok & (rows[:, 4] >= float(thr))
    else:
        if thr.shape[0] != nc:
            raise ValueError(f"per-class conf has {thr.shape[0]} entries for {nc} classes")
        keep = ok & (rows[:, 4] >= thr[np.clip(cls, 0, nc - 1)])
    sel = np.nonzero(keep)[0]
    if sel.size == 0:
        return [], ([] if masks else None)
    boxes = geom.to_norm(rows[sel, :4]).clip(0.0, 1.0)
    good = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    sel, boxes = sel[good], boxes[good]
    if sel.size == 0:
        return [], ([] if masks else None)
    want_masks = masks and proto is not None
    mask_list: list[np.ndarray] | None = None
    polys: list[np.ndarray | None] = [None] * len(sel)
    if want_masks:
        mask_list, polys = _masks(rows[sel], proto, geom)
    objs = [SceneObject(names[int(cls[i])], float(rows[i, 4]), boxes[j], polys[j]) for j, i in enumerate(sel)]
    if masks and mask_list is None:
        mask_list = []
    return objs, mask_list


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _masks(rows: np.ndarray, proto: np.ndarray, geom: Letterbox) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
    """Per kept row: a bool (nh, nw) mask of the frame content region, and its largest contour as a normalised poly."""
    import cv2
    p = np.asarray(proto, np.float32)
    p = p.reshape(p.shape[-3], p.shape[-2], p.shape[-1]) if p.ndim == 4 else p
    nm, mh, mw = p.shape
    prob = _sigmoid(rows[:, 6:6 + nm] @ p.reshape(nm, -1)).reshape(-1, mh, mw)
    out_masks: list[np.ndarray] = []
    out_polys: list[np.ndarray | None] = []
    for k in range(prob.shape[0]):
        full = cv2.resize(prob[k], (geom.w, geom.h), interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = rows[k, :4]
        bx1, by1 = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
        bx2, by2 = min(int(np.ceil(x2)), geom.w), min(int(np.ceil(y2)), geom.h)
        m = np.zeros((geom.h, geom.w), np.uint8)
        if bx2 > bx1 and by2 > by1:
            m[by1:by2, bx1:bx2] = full[by1:by2, bx1:bx2] > 0.5
        content = m[geom.py:geom.py + geom.nh, geom.px:geom.px + geom.nw]
        out_masks.append(content.astype(bool))
        out_polys.append(mask_poly(content))
    return out_masks, out_polys


def mask_poly(mask: np.ndarray, max_points: int = MAX_POLY) -> np.ndarray | None:
    """Largest external contour of a (h, w) mask as a normalised Nx2 polygon (3 <= N <= max_points), or None."""
    import cv2
    m = np.ascontiguousarray(mask, np.uint8)
    if not m.any():
        return None
    h, w = m.shape[:2]
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    eps = 0.005 * peri
    approx = cv2.approxPolyDP(c, eps, True)
    while len(approx) > max_points and eps < peri:
        eps *= 1.6
        approx = cv2.approxPolyDP(c, eps, True)
    pts = approx.reshape(-1, 2).astype(np.float32)
    if len(pts) < 3:
        x, y, bw, bh = cv2.boundingRect(c)
        pts = np.float32([[x, y], [x + bw - 1, y], [x + bw - 1, y + bh - 1], [x, y + bh - 1]])
    return ((pts + 0.5) / np.float32([w, h])).clip(0.0, 1.0)

"""Face detection (SCRFD-10GF), 5-point alignment, quality assessment and recognition embeddings."""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .backends import Model, specialize_onnx
from .config import MODELS, Config

log = logging.getLogger("faceengine.faces")

# Canonical ArcFace 112x112 landmark template (left eye, right eye, nose, left mouth, right mouth).
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


@dataclass
class Face:
    box: np.ndarray            # x1,y1,x2,y2 (source pixels)
    kps: np.ndarray            # 5x2
    score: float
    chip: np.ndarray | None = None   # aligned 112x112 BGR
    quality: float = 0.0             # is this a good *photo* (size, pose, sharpness, light)? -> learning
    recog_q: float = -1.0            # is it worth *recognising* (pose, minimum size)? -1 = use `quality`
    q_parts: dict = field(default_factory=dict)
    subject: int | None = None       # key of the subject it belongs to
    M: np.ndarray | None = None      # 2x3 frame -> chip alignment
    ctx: object = None               # quality.CaptureContext
    track: object = None             # identity.FaceTrack this detection belongs to
    media_pos: float | None = None   # time in a video file (None for live sources)
    yaw: float = 0.0                 # signed: nose offset / eye distance (|0.45| ~ profile)
    pitch: float = 0.0               # signed: nose position along eye->mouth axis minus frontal (0.55)


# ----------------------------------------------------------------------------------------------
def nms_faces(boxes: np.ndarray, scores: np.ndarray, kps: np.ndarray, conf: float, iou: float):
    """Greedy NMS over raw detections (possibly merged from several passes). Returns kept indices."""
    if not len(boxes):
        return np.zeros(0, int)
    xywh = np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou)
    return np.array(idx).reshape(-1)


class SCRFD:
    """InsightFace SCRFD (boxes + 5 landmarks). `size` is the network input: an int (square) or (width,
    height). A rectangular input matched to the camera aspect wastes no pixels on letterbox padding."""

    def __init__(self, devices: str, size=640, conf: float = 0.5, nms: float = 0.4, model: str = "scrfd_10g.onnx"):
        self.w, self.h = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        assert self.w % 32 == 0 and self.h % 32 == 0, "SCRFD input sides must be multiples of 32"
        self.conf, self.nms = conf, nms
        path = specialize_onnx(MODELS / model, self.w, self.h)     # exports with baked-in feature-map sizes
        self.model = Model(path, devices, (1, 3, self.h, self.w), batch_outputs=False, name=path.stem)
        self.strides = (8, 16, 32)
        self.canvas = np.zeros((self.h, self.w, 3), np.uint8)      # reused: one caller thread per instance
        self.fill = (0, 0)
        self.last = None            # the resized image of the last call (a view into the canvas) + its scale
        self.last_scale = 1.0
        self.centers = {}
        for s in self.strides:
            yy, xx = np.mgrid[: self.h // s, : self.w // s]
            c = (np.stack([xx, yy], -1).reshape(-1, 2) * s).astype(np.float32)
            self.centers[s] = np.repeat(c, 2, axis=0)  # 2 anchors per location

    def infer(self, img: np.ndarray, conf: float | None = None):
        """Raw thresholded detections in source-image coordinates (before NMS):
        (boxes Nx4, scores N, landmarks Nx5x2)."""
        conf = self.conf if conf is None else conf
        h, w = img.shape[:2]
        scale = min(self.w / w, self.h / h)
        nw, nh = min(self.w, int(round(w * scale))), min(self.h, int(round(h * scale)))
        canvas = self.canvas
        if (nw, nh) != self.fill:
            canvas[:] = 0
            self.fill = (nw, nh)
        if (nw, nh) == (w, h):
            canvas[:nh, :nw] = img
        else:       # area filter only when really shrinking (it is 2-4x the cost of bilinear)
            canvas[:nh, :nw] = cv2.resize(img, (nw, nh),
                                          interpolation=cv2.INTER_AREA if scale < 0.6 else cv2.INTER_LINEAR)
        self.last, self.last_scale = canvas[:nh, :nw], scale
        outs = self.model.image(canvas)
        groups = {}        # (rows, last dim) -> array; last dim 1 = score, 4 = box, 10 = landmarks
        for o in outs:
            o = o.reshape(-1, o.shape[-1])
            groups[(o.shape[0], o.shape[1])] = o
        boxes, scores, kpss = [], [], []
        for s in self.strides:
            n = (self.h // s) * (self.w // s) * 2
            sc = groups[(n, 1)][:, 0]
            keep = np.where(sc >= conf)[0]
            if not len(keep):
                continue
            c = self.centers[s][keep]
            d = groups[(n, 4)][keep] * s
            k = groups[(n, 10)][keep].reshape(-1, 5, 2) * s
            boxes.append(np.concatenate([c - d[:, :2], c + d[:, 2:]], 1))
            kpss.append(c[:, None, :] + k)
            scores.append(sc[keep])
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        return (np.concatenate(boxes) / scale).astype(np.float32), np.concatenate(scores).astype(np.float32), \
            (np.concatenate(kpss) / scale).astype(np.float32)

    def detect(self, img: np.ndarray, conf: float | None = None) -> list[Face]:
        h, w = img.shape[:2]
        boxes, scores, kpss = self.infer(img, conf)
        idx = nms_faces(boxes, scores, kpss, self.conf if conf is None else conf, self.nms)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        return [Face(boxes[i], kpss[i], float(scores[i])) for i in idx]


def det_input_size(frame_w: int, frame_h: int, long_side: int) -> tuple[int, int]:
    """Detector input (w, h) for a source: same aspect as the frame, long side capped at `long_side`,
    never upscaled, both sides multiples of 32."""
    s = min(1.0, long_side / max(frame_w, frame_h))
    return (max(32, int(np.ceil(frame_w * s / 32)) * 32), max(32, int(np.ceil(frame_h * s / 32)) * 32))


class FaceDetector:
    """Face detector that sizes itself to whatever source is attached (any resolution / aspect ratio).
    One compiled engine per input shape, built on first use and cached on disk."""

    def __init__(self, cfg: Config, frame_w: int | None = None, frame_h: int | None = None,
                 long_side: int | None = None):
        self.cfg = cfg
        self.long_side = long_side or cfg.face_det_size
        self.dets: dict[tuple[int, int], SCRFD] = {}
        self.lock = threading.Lock()
        self.building = False
        self.current: SCRFD | None = None
        if frame_w and frame_h:
            self.get(frame_w, frame_h)

    def get(self, frame_w: int, frame_h: int) -> SCRFD:
        key = det_input_size(frame_w, frame_h, self.long_side)
        d = self.dets.get(key)
        if d is None:
            with self.lock:
                d = self.dets.get(key)
                if d is None:
                    self.building = True
                    try:
                        d = SCRFD(self.cfg.dev_face_det, key, self.cfg.face_conf, model=self.cfg.face_det_model + ".onnx")
                    finally:
                        self.building = False
                    self.dets[key] = d
        self.current = d
        return d

    def detect(self, frame: np.ndarray) -> list[Face]:
        return self.get(frame.shape[1], frame.shape[0]).detect(frame)

    @property
    def device(self) -> str:
        return self.current.model.device if self.current else "?"

    @property
    def input_size(self) -> tuple[int, int]:
        return (self.current.w, self.current.h) if self.current else (0, 0)


def head_roi(box: np.ndarray, kps: np.ndarray | None, zoom: float = 3.0):
    """Square region around a person's head from pose keypoints: (cx, cy, side, face_width) or None when
    the pose shows no head keypoints (person seen from behind). `face_width` is floored at 12 px so the
    region is never degenerate; the 5th value is the un-floored estimate (for "too small to bother")."""
    if kps is None:
        return None
    vis = kps[:5, 2] > 0.3
    if not vis.any():
        return None
    c = kps[:5][vis, :2].mean(0)
    d = lambda a, b: float(np.linalg.norm(kps[a, :2] - kps[b, :2]))   # noqa: E731
    if kps[3, 2] > 0.3 and kps[4, 2] > 0.3:
        fw = d(3, 4)                           # ear to ear
    elif kps[1, 2] > 0.3 and kps[2, 2] > 0.3:
        fw = 2.3 * d(1, 2)                     # eye to eye
    else:
        fw = 0.0
    # turned heads collapse those distances: never go below what the body implies
    floor = 0.11 * float(box[3] - box[1])
    if kps[5, 2] > 0.3 and kps[6, 2] > 0.3:
        floor = max(floor, 0.42 * d(5, 6))
    est = max(fw, min(floor, 0.5 * float(box[2] - box[0])))
    if not np.isfinite(est) or not np.isfinite(c).all():
        return None
    fw = max(est, 12.0)
    return float(c[0]), float(c[1]), zoom * fw, fw, est


class FaceFinder:
    """Two-pass face detection.

    Pass 1 looks at the whole frame (finds faces of people the body detector missed), plus a cheap
    low-resolution look for very close faces, which are too big for the detector at full size.
    Pass 2 looks again at each tracked person's head, cropped from the full-resolution frame and resized so
    the face is ~85 px for the detector - its best operating size whatever the distance. That is what makes
    small, far-away faces detectable and gives them accurate landmarks for alignment. (A single resolution
    cannot do both: on WIDER FACE a larger input gains +7 AP on small faces and loses 3 on large ones.)
    """

    def __init__(self, cfg: Config, frame_w: int | None = None, frame_h: int | None = None):
        self.cfg = cfg
        self.full = FaceDetector(cfg, frame_w, frame_h)
        self.coarse = FaceDetector(cfg, frame_w, frame_h, cfg.face_det_coarse) if cfg.face_det_coarse else None
        crop_model = cfg.face_crop_model if (MODELS / f"{cfg.face_crop_model}.onnx").exists() else cfg.face_det_model
        self.crop = SCRFD(cfg.dev_face_det, cfg.face_crop_size, cfg.face_crop_conf, model=crop_model + ".onnx")
        self.n_crops = 0
        self._frame = 0
        self._zoomed: dict[int, int] = {}      # person track -> frame of its last magnified look

    @property
    def device(self) -> str:
        return self.full.device

    @property
    def building(self) -> bool:
        return self.full.building or (self.coarse is not None and self.coarse.building)

    @property
    def input_size(self):
        return self.full.input_size

    BIG = 150.0     # px in the pass-1 input: above this the low-res look takes over (WIDER: AP falls there)

    def pass1(self, frame: np.ndarray):
        W, H = frame.shape[1], frame.shape[0]
        d = self.full.get(W, H)
        s1 = min(d.w / W, d.h / H)
        work, f = frame, 1
        if s1 <= 0.4:                                         # big frame: decimate once (cheap, exact area filter)
            f = int(0.8 / s1)
            work = cv2.resize(frame, (W // f, H // f), interpolation=cv2.INTER_AREA)
            fx, fy = W / work.shape[1], H / work.shape[0]
        b, sc, k = d.infer(work, self.cfg.face_conf)
        if f > 1:
            b = b * np.float32([fx, fy, fx, fy])
            k = k * np.float32([fx, fy])
        raw = (b, sc, k)
        if self.coarse is None:
            return raw
        c = self.coarse.get(W, H)
        if c.w >= d.w or d.last is None:                      # small source: both looks are the same size
            return raw
        up = 1.0 / d.last_scale * (W / work.shape[1])         # pass-1 input pixels -> frame pixels
        b, sc, k = c.infer(np.ascontiguousarray(d.last), self.cfg.face_conf)   # (the already-resized pass-1 image)
        b, k = b * np.float32(up), k * np.float32(up)
        big = (b[:, 2] - b[:, 0]) * s1 >= self.BIG            # only faces pass 1 sees too large
        if not big.any():
            return raw
        # where both saw the face, prefer the look in which it had a normal size
        return (np.concatenate([raw[0], b[big]]), np.concatenate([raw[1], np.minimum(sc[big] + 0.03, 1.0)]),
                np.concatenate([raw[2], k[big]]))

    def pass2(self, frame: np.ndarray, persons, raw1):
        """Magnified look at each person's head. Returns raw detections in frame coordinates."""
        cfg = self.cfg
        H, W = frame.shape[:2]
        S = self.crop.w
        s1 = min(self.full.current.w / W, self.full.current.h / H) if self.full.current else 1.0
        b1, sc1, _ = raw1
        rois = []
        self._frame += 1
        for pi, p in enumerate(persons):
            r = head_roi(p.box, p.kps, cfg.face_crop_zoom)
            if r is None:
                continue
            cx, cy, side, fw, est = r
            if est < cfg.face_crop_min_head:
                continue                                   # too small to recognise even when magnified
            size1 = fw * s1                                # face width as pass 1 saw it
            if size1 >= 56 and len(b1):                    # pass 1 saw it at a good size: keep its result,
                w1 = b1[:, 2] - b1[:, 0]                   # if that really is this head (place and scale)
                mine = (np.abs((b1[:, 0] + b1[:, 2]) / 2 - cx) < 0.75 * fw) & \
                       (np.abs((b1[:, 1] + b1[:, 3]) / 2 - cy) < 0.75 * fw) & (w1 > 0.4 * fw) & (w1 < 2.5 * fw)
                if (mine & (sc1 >= 0.6)).any():
                    continue
            key = getattr(p, "track_id", pi)
            rois.append((self._zoomed.get(key, -1), fw, cx, cy, side, key))
        # a bounded number of magnified looks per frame keeps the frame time flat in a crowd: whoever has
        # waited longest goes first (then smallest = farthest); the rest are followed by their tracks meanwhile
        rois.sort(key=lambda r: (r[0], r[1]))
        if len(self._zoomed) > 256:
            self._zoomed = {k: v for k, v in self._zoomed.items() if self._frame - v < 300}
        boxes, scores, kpss = [], [], []
        for _, fw, cx, cy, side, key in rois[: cfg.face_crop_max]:
            self._zoomed[key] = self._frame
            x0, y0 = cx - side / 2, cy - side / 2
            M = np.float32([[S / side, 0, -x0 * S / side], [0, S / side, -y0 * S / side]])
            crop = cv2.warpAffine(frame, M, (S, S), flags=cv2.INTER_LINEAR if side < S else cv2.INTER_AREA,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(127, 127, 127))
            b, sc, k = self.crop.infer(crop, cfg.face_crop_conf)
            if not len(b):
                continue
            f = side / S
            b = b * f + np.float32([x0, y0, x0, y0])
            k = k * f + np.float32([x0, y0])
            boxes.append(b)
            scores.append(np.minimum(sc + (0.03 if side < S else 0.0), 1.0))   # magnified = better landmarks
            kpss.append(k)
        self.n_crops = min(len(rois), cfg.face_crop_max)
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        return np.concatenate(boxes), np.concatenate(scores), np.concatenate(kpss)

    def merge(self, frame: np.ndarray, raw1, raw2) -> list[Face]:
        H, W = frame.shape[:2]
        boxes = np.concatenate([raw1[0], raw2[0]])
        scores = np.concatenate([raw1[1], raw2[1]])
        kpss = np.concatenate([raw1[2], raw2[2]])
        idx = nms_faces(boxes, scores, kpss, min(self.cfg.face_conf, self.cfg.face_crop_conf), 0.4)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H - 1)
        return [Face(boxes[i], kpss[i], float(scores[i])) for i in idx]

    def detect(self, frame: np.ndarray, persons=()) -> list[Face]:
        raw1 = self.pass1(frame)
        return self.merge(frame, raw1, self.pass2(frame, persons, raw1))


# ----------------------------------------------------------------------------------------------
def _umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (rotation, uniform scale, translation) src->dst. Returns 2x3."""
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    var = (sc ** 2).sum() / n
    s = (S * np.diag(D)).sum() / var
    t = mu_d - s * R @ mu_s
    return np.hstack([s * R, t[:, None]]).astype(np.float32)


_CHIP_CORNERS = np.array([[0, 0, 1], [112, 0, 1], [112, 112, 1], [0, 112, 1]], np.float64)


def align(img: np.ndarray, kps: np.ndarray, return_matrix: bool = False):
    M = _umeyama(kps.astype(np.float64), ARCFACE_DST.astype(np.float64))
    M0 = M.copy()
    scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
    src = img
    if scale < 0.5:  # big face: pre-shrink (area filter) to avoid aliasing in the warp - only the face region
        H, W = img.shape[:2]
        c = (cv2.invertAffineTransform(M) @ _CHIP_CORNERS.T).T          # the chip's footprint in the image
        x0, y0 = max(0, int(np.floor(c[:, 0].min())) - 4), max(0, int(np.floor(c[:, 1].min())) - 4)
        x1, y1 = min(W, int(np.ceil(c[:, 0].max())) + 4), min(H, int(np.ceil(c[:, 1].max())) + 4)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            n = max(2, int(0.75 / scale))       # whole-number decimation (fast, exact area filter); the warp
            src = cv2.resize(img[y0:y1, x0:x1], ((x1 - x0) // n, (y1 - y0) // n), interpolation=cv2.INTER_AREA)
            fx, fy = src.shape[1] / (x1 - x0), src.shape[0] / (y1 - y0)
            M = M.copy()
            # (a decimated pixel's centre is at block centre: source = x0 + (r + 0.5) / fx - 0.5)
            M[:, 2] += M[:, :2] @ np.array([x0 + 0.5 / fx - 0.5, y0 + 0.5 / fy - 0.5], np.float64)
            M[:, 0] /= fx
            M[:, 1] /= fy
    chip = cv2.warpAffine(src, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (chip, M0) if return_matrix else chip


def assess_quality(face: Face) -> float:
    """Geometric/photometric quality in [0,1] from size, pose (landmark geometry), sharpness, det score."""
    k = face.kps
    le, re, nose, lm, rm = k
    eye_d = float(np.linalg.norm(re - le)) + 1e-6
    # size: inter-ocular distance; ~>=40px is good for 112 recognition
    q_size = float(np.clip((eye_d - 8) / 32, 0, 1))
    # yaw: nose horizontal offset from eye midpoint, relative to eye distance
    eye_mid = (le + re) / 2
    mouth_mid = (lm + rm) / 2
    axis = mouth_mid - eye_mid
    axis_n = axis / (np.linalg.norm(axis) + 1e-6)
    perp = np.array([axis_n[1], -axis_n[0]])
    yaw_s = float(np.dot(nose - (eye_mid + mouth_mid) / 2, perp)) / eye_d       # 0 frontal, ~±0.5 = profile
    q_yaw = float(np.clip(1 - abs(yaw_s) / 0.55, 0, 1))      # recognisers handle ~45deg well
    # pitch: nose position along eye->mouth axis (frontal ~0.55)
    t = float(np.dot(nose - eye_mid, axis_n)) / (np.linalg.norm(axis) + 1e-6)
    q_pitch = float(np.clip(1 - abs(t - 0.55) / 0.4, 0, 1))
    face.yaw, face.pitch = yaw_s, t - 0.55
    # roll is handled by alignment; sharpness on the aligned chip
    q_sharp = 1.0
    if face.chip is not None:
        g = cv2.cvtColor(face.chip[16:100, 16:96], cv2.COLOR_BGR2GRAY)
        lv = cv2.Laplacian(g, cv2.CV_32F).var()
        q_sharp = float(np.clip((lv - 15) / 120, 0, 1))
        mean = g.mean()
        q_light = float(np.clip(min(mean - 25, 235 - mean) / 40, 0, 1))
    else:
        q_light = 1.0
    q_det = float(np.clip((face.score - 0.45) / 0.35, 0, 1))
    q = (q_size ** 0.7) * (q_yaw ** 0.8) * (q_pitch ** 0.5) * (0.35 + 0.65 * q_sharp) * (0.4 + 0.6 * q_light) * (0.5 + 0.5 * q_det)
    face.q_parts = dict(size=q_size, yaw=q_yaw, pitch=q_pitch, sharp=q_sharp, light=q_light, det=q_det)
    face.quality = float(q)
    # Recognition gate. Deliberately not the photo quality: a small, soft, far-away face makes a poor
    # template but is still safely recognisable against good stored photos (tools/eval_lowres.py: with a
    # clean gallery the impostor ceiling stays at ~0.28 down to 19 px faces; only the hit rate falls).
    # So only pose, light and a minimum size count here - sharpness and "bigger is better" do not.
    r_size = float(np.clip((eye_d - 5.0) / 4.0, 0, 1))          # 0 below ~13 px faces, full from ~22 px
    face.recog_q = float((r_size ** 0.5) * (q_yaw ** 0.8) * (q_pitch ** 0.5) * (0.4 + 0.6 * q_light) * (0.5 + 0.5 * q_det))
    return face.quality


# ----------------------------------------------------------------------------------------------
def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


class FaceEmbedder:
    """AdaFace IR-101 (WebFace12M) on the RTX + ArcFace R100 (Glint360K) on the NPU, run concurrently.

    Returns per-model L2-normalised embeddings; the gallery fuses them (mean of cosines), which is more
    accurate than either model alone because their training data and losses differ.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        nb = 2 if cfg.flip_tta else 4   # face+flip per call: no padded work on the busy GPU
        self.ada = Model(MODELS / "adaface_ir101_wf12m.onnx", cfg.dev_adaface, (nb, 3, 112, 112), name="adaface")
        self.arc = None
        if cfg.use_arcface:
            dev = cfg.dev_arcface
            b = 1 if "NPU" in dev.split(",")[0] else 4
            self.arc = Model(MODELS / "arcface_r100_glint360k.onnx", dev, (b, 3, 112, 112), name="arcface")
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="embed")

    @staticmethod
    def _prep(chips: list[np.ndarray]) -> np.ndarray:
        x = np.stack(chips)[..., ::-1].astype(np.float32)          # BGR->RGB
        x = (x - 127.5) / 127.5
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    def _run_ada(self, x):
        n = x.shape[0]
        if self.cfg.flip_tta:
            x = np.concatenate([x, x[..., ::-1]], 0)
        e = self.ada(x)[0]
        norm = np.linalg.norm(e[:n], axis=1)
        if self.cfg.flip_tta:
            e = l2n(e[:n]) + l2n(e[n:])
        return l2n(e[:n]), norm

    def embed(self, chips: list[np.ndarray]):
        """-> (ada Nx512, arc Nx512 or None, ada_norm N)"""
        x = self._prep(chips)
        fa = self.pool.submit(self._run_ada, x)
        fb = self.pool.submit(lambda: l2n(self.arc(x)[0])) if self.arc is not None else None
        ada, norm = fa.result()
        arc = fb.result() if fb is not None else None
        return ada, arc, norm


class BodyReID:
    """OSNet-AIN x1.0 person re-identification features (runs on the Intel iGPU by default)."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
    STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

    def __init__(self, cfg: Config):
        self.model = Model(MODELS / "osnet_ain_x1_0.onnx", cfg.dev_reid, (1, 3, 256, 128), name="osnet")

    def embed(self, frame: np.ndarray, boxes: list[np.ndarray]) -> np.ndarray:
        h, w = frame.shape[:2]
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = [int(v) for v in b]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            c = frame[y1:y2, x1:x2]
            if c.size == 0:
                c = np.zeros((256, 128, 3), np.uint8)
            c = cv2.resize(c, (128, 256), interpolation=cv2.INTER_LINEAR)
            crops.append(c[..., ::-1].astype(np.float32))
        x = (np.stack(crops) - self.MEAN) / self.STD
        f = self.model(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))[0]
        return l2n(f)

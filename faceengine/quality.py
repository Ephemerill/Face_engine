"""Face quality judgement for template selection.

Every chip signal is computed from the 112x112 ArcFace-aligned chip alone, so the same judge gates new
templates *and* audits chips already stored; live capture adds context the chip can't show.

Checks run cheapest-first and stop at the first failure (most rejects cost ~1 ms):
  1. pixel cues (CPU, ~1 ms)
       truncated   face ran off the frame: edge replication leaves runs of identical lines from a border
       blurry      directional blur (gradient anisotropy) or a smeared region (3x3 regional sharpness)
       exposure    face too dark / bright / flat
  2. occlusion (NPU, ~11 ms)  OFIQ face-occlusion segmentation (ISO/IEC 29794-5 reference implementation):
                   fraction of the face below the eyes covered by hands / objects / other people
  3. utility (NPU, ~32 ms)    eDifFIQA(L) predicted recognition utility (best method in the PreFIQs 2026
                   cross-benchmark); also the stored quality score used to rank/replace templates
  4. parts + crowd (CPU, only for chips that passed so far)
       eyes_closed BiSeNet face parser: no visible eye where an aligned face must have them
       crowded     a second face detected inside the chip
Capture context (live only): face outside the frame, a hand (wrist/forearm keypoints of anyone) over
the face, another face intruding into the crop, fast motion.

Thresholds were calibrated on hand-labelled real chips (tests/data/template_labels.json,
tools/eval_quality.py, tools/eval_learned.py).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .backends import Model
from .config import MODELS

log = logging.getLogger("faceengine.quality")

# Canonical landmark positions in the 112x112 chip (same template as the aligner)
L_EYE, R_EYE, NOSE, L_MOUTH, R_MOUTH = (38.3, 51.7), (73.5, 51.5), (56.0, 71.7), (41.5, 92.4), (70.7, 92.2)

# BiSeNet / CelebAMask-HQ classes (yakhyo/face-parsing)
P_SKIN, P_LEYE, P_REYE, P_GLASS, P_NOSE, P_MOUTH, P_ULIP, P_LLIP = 1, 4, 5, 6, 10, 11, 12, 13

# Allowed run of identical lines per border before it counts as truncation (real chips: truncated faces
# run 26-45 rows from the bottom; a plain wall above/beside the head runs <= 22).
STREAK_ALLOW = {"bottom": 24, "top": 30, "right": 28, "left": 28}

# ArcFace chip -> OFIQ 616x616 aligned frame (similarity fit of the landmark templates), then OFIQ's
# 96 px crop per side (424x424) resized to the 224x224 occlusion-network input.
_S, _TX, _TY = 3.1966, 129.10, 106.81
M_OCC = (np.float32([[_S, 0, _TX - 96], [0, _S, _TY - 96]]) * (224 / 424.0)).astype(np.float32)


def _core_mask() -> np.ndarray:
    """Face area below the eyes (nose, mouth, cheeks, chin) - where hands and objects hurt recognition.
    Hair over the forehead and glasses frames are deliberately excluded."""
    m = np.zeros((112, 112), np.uint8)
    cv2.ellipse(m, (56, 76), (30, 32), 0, 0, 360, 1, -1)
    m[:46] = 0
    return m.astype(bool)


_CORE = _core_mask()


@dataclass
class ChipQuality:
    truncated: float = 0.0     # >= 1.0: cut off by the frame edge
    sharp_min: float = 9.0     # weakest regional sharpness
    aniso: float = 0.0         # 0 isotropic .. 1 fully directional
    luma: float = 128.0
    contrast: float = 30.0
    occlusion: float = -1.0    # fraction of the lower/central face occluded (-1 = not computed)
    fiqa: float = -1.0         # eDifFIQA(L) recognition utility (higher = better)
    eyes_vis: float = -1.0     # parser: visible eye (or glasses) fraction where eyes must be
    nose_vis: float = -1.0
    mouth_vis: float = -1.0
    crowd: float = 0.0         # score of the strongest *other* face in the chip
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        d = {k: getattr(self, k) for k in ("truncated", "sharp_min", "aniso", "luma", "contrast", "occlusion", "fiqa",
                                           "eyes_vis", "nose_vis", "mouth_vis", "crowd")}
        d.update({k: v for k, v in self.extra.items() if not k.startswith("_")})
        return d


# ------------------------------------------------------------------------------------------- pixel cues
def streak_run(chip: np.ndarray, tol: float = 3.0) -> float:
    """Truncation score: longest run of near-identical lines from a border, relative to that border's
    allowance (>= 1.0 means the face was cut off by the frame edge). JPEG noise -> tolerance."""
    g = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best = 0.0
    for side, arr in (("bottom", g[::-1]), ("top", g), ("right", g.T[::-1]), ("left", g.T)):
        d = np.abs(np.diff(arr, axis=0)).mean(1)
        run = 0
        for v in d:
            if v >= tol:
                break
            run += 1
        best = max(best, run / STREAK_ALLOW[side])
    return best


def sharpness_grid(chip: np.ndarray) -> tuple[float, float]:
    """(min cell sharpness, anisotropy): contrast-normalised gradient energy on a 3x3 face grid."""
    g = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    y0, y1, x0, x1 = 30, 104, 22, 90
    hs, ws = (y1 - y0) // 3, (x1 - x0) // 3
    cells = []
    for i in range(3):
        for j in range(3):
            sl = (slice(y0 + i * hs, y0 + (i + 1) * hs), slice(x0 + j * ws, x0 + (j + 1) * ws))
            cells.append(np.sqrt(gx[sl] ** 2 + gy[sl] ** 2).mean() / (g[sl].std() + 8.0))
    ex, ey = float((gx[y0:y1, x0:x1] ** 2).mean()), float((gy[y0:y1, x0:x1] ** 2).mean())
    return float(np.min(cells)), abs(ex - ey) / (ex + ey + 1e-6)


def exposure(chip: np.ndarray) -> tuple[float, float]:
    g = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)[34:100, 26:86]
    return float(g.mean()), float(g.std())


def pixel_cues(chip: np.ndarray) -> ChipQuality:
    q = ChipQuality()
    q.truncated = streak_run(chip)
    q.sharp_min, q.aniso = sharpness_grid(chip)
    q.luma, q.contrast = exposure(chip)
    return q


# ------------------------------------------------------------------------------------------- judge
@dataclass
class CaptureContext:
    """What the live pipeline knows about a face at capture time, beyond the chip itself."""
    out_of_frame: float = 0.0   # fraction of the chip's face region outside the camera frame
    hand: float = 0.0           # fraction of the face box covered by hand discs (anyone's wrists)
    intrusion: float = 0.0      # fraction of the chip covered by other faces / heads
    motion: float = 0.0         # eye-midpoint speed, inter-ocular distances per frame (30 fps)

    def veto(self, cfg) -> str | None:
        if self.out_of_frame > cfg.qc_out_of_frame:
            return "truncated"
        if self.hand > cfg.qc_hand:
            return "occluded"
        if self.intrusion > cfg.qc_intrusion:
            return "crowded"
        if self.motion > cfg.qc_motion:
            return "blurry"
        return None


@dataclass
class Baseline:
    """A person's own normal values. Beards/moustaches read as 'occlusion' and narrow or smiling eyes read
    as 'closed' to the models, so these two checks are relative to what is normal *for this person*."""
    occ_thr: float | None = None
    eye_thr: float | None = None
    sharp_thr: float | None = None     # camera-relative (soft or low-resolution cameras)
    fiqa_thr: float | None = None

    @staticmethod
    def from_values(cfg, occ: list[float], eyes: list[float]) -> "Baseline":
        b = Baseline()
        occ = [v for v in occ if v >= 0]
        eyes = [v for v in eyes if v >= 0]
        if len(occ) >= 6:      # 25th percentile ~ this person's clean level, robust to frequent hands
            b.occ_thr = max(cfg.qc_occlusion, float(np.percentile(occ, 25)) + cfg.qc_occlusion_margin)
        if len(eyes) >= 6:
            if float(np.percentile(eyes, 25)) < cfg.qc_eyes_reliable:
                b.eye_thr = -1.0   # the parser often misses this person's (open) eyes: don't judge eyes
            else:              # eyes normally visible -> a zero reading is a blink / closed eyes
                b.eye_thr = min(cfg.qc_eyes_vis, cfg.qc_eyes_rel * float(np.percentile(eyes, 75)))
        return b


def relative_floor(values, cap: float, floor: float, pct: float, margin: float = 0.0, min_n: int = 30) -> float:
    """Quality threshold that follows what a source can deliver: its `pct`-th percentile (minus margin),
    never above the calibrated threshold `cap` and never below the absolute `floor`."""
    if len(values) < min_n:
        return cap
    return float(min(cap, max(floor, np.percentile(values, pct) - margin)))


class CameraProfile:
    """Running picture of what the current camera can deliver. The calibrated thresholds stay in force on
    a good camera; on a soft, noisy or low-resolution one they relax toward that camera's better frames
    (down to absolute floors) so profiles still get built - and are upgraded automatically whenever a
    better camera sees the same person, because replacement is decided on the eDifFIQA scale."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.q = deque(maxlen=600)        # geometric quality of every recognised face
        self.sharp = deque(maxlen=400)    # regional sharpness of every template candidate
        self.fiqa = deque(maxlen=400)     # eDifFIQA utility of candidates that got that far

    def observe_q(self, q: float):
        self.q.append(q)

    def observe(self, cq: "ChipQuality"):
        self.sharp.append(cq.sharp_min)
        if cq.fiqa >= 0:
            self.fiqa.append(cq.fiqa)

    def q_template(self) -> float:
        return relative_floor(self.q, self.cfg.q_min_template, self.cfg.q_template_floor, 60, min_n=40)

    def q_pool(self) -> float:
        return relative_floor(self.q, self.cfg.q_pool, self.cfg.q_pool_floor, 50, min_n=40)

    def sharp_min(self) -> float:
        return relative_floor(self.sharp, self.cfg.qc_sharp_min, self.cfg.qc_sharp_floor, 30)

    def fiqa_min(self) -> float:
        return relative_floor(self.fiqa, self.cfg.qc_fiqa_min, self.cfg.qc_fiqa_floor, 40, 0.02)

    def summary(self) -> dict:
        return dict(q_template=round(self.q_template(), 3), sharp_min=round(self.sharp_min(), 3),
                    fiqa_min=round(self.fiqa_min(), 3), samples=len(self.q))


def judge_chip(q: ChipQuality, cfg, ctx: CaptureContext | None = None,
               base: Baseline | None = None) -> tuple[bool, str]:
    """Template acceptance. Returns (ok, reason). Signals left at their defaults are not used."""
    occ_thr = base.occ_thr if base and base.occ_thr is not None else cfg.qc_occlusion
    eye_thr = base.eye_thr if base and base.eye_thr is not None else cfg.qc_eyes_vis
    sharp_thr = base.sharp_thr if base and base.sharp_thr is not None else cfg.qc_sharp_min
    fiqa_thr = base.fiqa_thr if base and base.fiqa_thr is not None else cfg.qc_fiqa_min
    if ctx is not None:
        v = ctx.veto(cfg)
        if v:
            return False, v
    if not (cfg.qc_luma_min <= q.luma <= cfg.qc_luma_max) or q.contrast < cfg.qc_contrast_min:
        return False, "exposure"
    if q.truncated >= 1.0:
        return False, "truncated"
    if q.aniso >= cfg.qc_aniso or q.sharp_min < sharp_thr:
        return False, "blurry"
    if q.occlusion >= occ_thr:
        return False, "occluded"
    if 0 <= q.fiqa < fiqa_thr:
        return False, "low_quality"
    if 0 <= q.mouth_vis < cfg.qc_mouth_vis or 0 <= q.nose_vis < cfg.qc_nose_vis:
        return False, "occluded"
    if 0 <= q.eyes_vis < eye_thr:
        return False, "eyes_closed"
    if q.crowd >= cfg.qc_crowd:
        return False, "crowded"
    return True, "ok"


# ------------------------------------------------------------------------------------------- models
class ChipAnalyzer:
    """Learned checks, placed off the latency-critical GPUs: occlusion + utility on the NPU, parser and
    crowd detector on 2 CPU threads. Only template candidates and audits ever reach this."""

    def __init__(self, cfg):
        from .faces import SCRFD
        self.cfg = cfg
        npu, cpu, th = cfg.dev_quality_npu, cfg.dev_quality_cpu, cfg.quality_cpu_threads
        self.occ = Model(MODELS / "ofiq_occlusion.onnx", npu, (1, 3, 224, 224), name="ofiq_occlusion")
        self.fiqa = Model(MODELS / "ediffiqa_L.onnx", npu, (1, 3, 112, 112), name="ediffiqa_L")
        self.parser = Model(MODELS / "faceparse_r18.onnx", cpu, (1, 3, 512, 512), name="faceparse", cpu_threads=th)
        self.det = SCRFD(cpu, size=320, conf=0.45)
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        yy, xx = np.mgrid[:112, :112]

        def ell(c, rx, ry):
            return ((xx - c[0]) / rx) ** 2 + ((yy - c[1]) / ry) ** 2 <= 1
        self.m_eyes = ell(L_EYE, 9, 5) | ell(R_EYE, 9, 5)
        self.m_nose = ell((NOSE[0], NOSE[1] - 4), 7, 9)
        self.m_mouth = ell(((L_MOUTH[0] + R_MOUTH[0]) / 2, (L_MOUTH[1] + R_MOUTH[1]) / 2), 13, 6)
        self.kernel = np.ones((3, 3), np.uint8)

    @property
    def devices(self):
        return dict(occlusion=self.occ.device, fiqa=self.fiqa.device, parser=self.parser.device)

    def occlusion(self, chip) -> tuple[float, np.ndarray]:
        x = cv2.warpAffine(chip, M_OCC, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        blob = cv2.dnn.blobFromImage(x, 1 / 255.0, (224, 224), 0, swapRB=True)
        occ224 = (self.occ(blob)[-1].reshape(224, 224) < 0).astype(np.uint8)   # OFIQ: logit >= 0 is face
        occ = cv2.warpAffine(occ224, cv2.invertAffineTransform(M_OCC), (112, 112), flags=cv2.INTER_NEAREST)
        occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, self.kernel)                # drop thin glasses frames
        return float(occ[_CORE].mean()), occ

    def utility(self, chip) -> float:
        x = cv2.cvtColor(chip, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = ((x / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        return float(self.fiqa(np.ascontiguousarray(x))[0].ravel()[0])

    def parts(self, chip):
        rgb = cv2.cvtColor(cv2.resize(chip, (512, 512), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255 - self.mean) / self.std).transpose(2, 0, 1)[None]
        lab = self.parser(np.ascontiguousarray(x))[0][0].argmax(0).astype(np.uint8)
        lab = cv2.resize(lab, (112, 112), interpolation=cv2.INTER_NEAREST)
        eyes = float(np.isin(lab, (P_LEYE, P_REYE, P_GLASS))[self.m_eyes].mean())
        nose = float((lab == P_NOSE)[self.m_nose].mean())
        mouth = float(np.isin(lab, (P_MOUTH, P_ULIP, P_LLIP))[self.m_mouth].mean())
        return eyes, nose, mouth

    def crowd(self, chip) -> float:
        canvas = np.full((320, 320, 3), 127, np.uint8)                          # neutral fill: no mirrored faces
        canvas[48:272, 48:272] = cv2.resize(chip, (224, 224), interpolation=cv2.INTER_CUBIC)
        faces = self.det.detect(canvas)
        if len(faces) < 2:
            return 0.0
        main = min(faces, key=lambda f: np.hypot(*((f.box[:2] + f.box[2:]) / 2 - (160, 165))))
        return max(f.score for f in faces if f is not main)

    def analyze(self, chip, ctx: CaptureContext | None = None, early_stop: bool = True,
                always_fiqa: bool = False, base: Baseline | None = None) -> tuple[ChipQuality, bool, str]:
        """Run checks cheapest-first. Returns (signals, ok, reason)."""
        cfg = self.cfg
        q = pixel_cues(chip)
        ok, why = judge_chip(q, cfg, ctx, base)
        if not ok and early_stop and not always_fiqa:
            return q, ok, why
        q.occlusion, occ_mask = self.occlusion(chip)
        q.extra["_occ_mask"] = occ_mask
        q.fiqa = self.utility(chip)
        ok, why = judge_chip(q, cfg, ctx, base)
        if not ok and early_stop:
            return q, ok, why
        q.eyes_vis, q.nose_vis, q.mouth_vis = self.parts(chip)
        q.crowd = self.crowd(chip)
        ok, why = judge_chip(q, cfg, ctx, base)
        return q, ok, why


# ------------------------------------------------------------------------------------------- live context
def _chip_face_points() -> np.ndarray:
    ys, xs = np.mgrid[24:108:7, 18:96:7]
    return np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)


_FACE_PTS = _chip_face_points()


def out_of_frame_fraction(M: np.ndarray, frame_w: int, frame_h: int) -> float:
    """Fraction of the chip's face region whose source pixels fall outside the camera frame."""
    IM = cv2.invertAffineTransform(M)
    src = _FACE_PTS @ IM[:, :2].T + IM[:, 2]
    outside = (src[:, 0] < 0) | (src[:, 1] < 0) | (src[:, 0] >= frame_w) | (src[:, 1] >= frame_h)
    return float(outside.mean())


def intrusion_fraction(M: np.ndarray, others, head_points=()) -> float:
    """Fraction of the chip covered by other faces' boxes (expanded 1.25x) mapped through the alignment;
    another person's eye/nose keypoint landing inside the chip counts as full intrusion."""
    chip_quad = np.array([[0, 0], [112, 0], [112, 112], [0, 112]], np.float32)
    area = 0.0
    for b in others:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        w, h = (b[2] - b[0]) * 1.25, (b[3] - b[1]) * 1.25
        corners = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                            [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)
        quad = (corners @ M[:, :2].T + M[:, 2]).astype(np.float32)
        a, _ = cv2.intersectConvexConvex(quad, chip_quad)
        area += max(0.0, float(a))
    for p in head_points:
        c = np.asarray(p, np.float32) @ M[:, :2].T + M[:, 2]
        if 0 <= c[0] < 112 and 0 <= c[1] < 112:
            return 1.0
    return min(1.0, area / (112 * 112))


def hand_overlap(face_box: np.ndarray, poses) -> float:
    """Fraction of the face box covered by hand discs from wrist (9, 10) / elbow (7, 8) keypoints of every
    visible person: hand centre = wrist + 0.35 * forearm, radius ~ hand size."""
    fw = float(face_box[2] - face_box[0])
    discs = []
    for P in poses:
        if P is None:
            continue
        for wi, ei in ((9, 7), (10, 8)):
            if P[wi, 2] < 0.3:
                continue
            w = P[wi, :2]
            if P[ei, 2] >= 0.3:
                fv = w - P[ei, :2]
                discs.append((w + 0.35 * fv, max(0.45 * float(np.linalg.norm(fv)), 0.5 * fw)))
            else:
                discs.append((w, 0.6 * fw))
    if not discs:
        return 0.0
    gx, gy = np.meshgrid(np.linspace(face_box[0], face_box[2], 10), np.linspace(face_box[1], face_box[3], 10))
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    covered = np.zeros(len(pts), bool)
    for c, r in discs:
        covered |= ((pts - c) ** 2).sum(1) <= r * r
    return float(covered.mean())


def debug_save(cfg, chip, tag: str):
    """Dev aid: keep a copy of a judged chip, named by its verdict (cfg.debug_curation_dir)."""
    if not getattr(cfg, "debug_curation_dir", "") or chip is None:
        return
    from pathlib import Path
    d = Path(cfg.debug_curation_dir)
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"{time.time():.3f}_{tag}.jpg"), chip)


# ------------------------------------------------------------------------------------------- curator
class Curator(threading.Thread):
    """Background worker: every template candidate gets the full check before it is stored, and the
    final keep/replace decision is made on the eDifFIQA utility scale."""

    def __init__(self, cfg, gallery):
        super().__init__(daemon=True, name="curator")
        self.cfg, self.g = cfg, gallery
        self.analyzer = ChipAnalyzer(cfg)
        self.q = queue.Queue(maxsize=48)
        self.lock = threading.Lock()
        self.running = True
        self.ms = 0.0
        self.checked = self.accepted = 0
        self.hist: dict[int, dict] = {}       # ident -> recent occlusion / eye values of its candidates
        self.cam = CameraProfile(cfg)         # what the current camera can deliver

    def new_camera(self):
        """A different camera has different optics: its quality statistics start over."""
        self.cam.reset()

    def baseline(self, ident) -> Baseline:
        h = self.hist.get(ident)
        b = Baseline.from_values(self.cfg, list(h["occ"]), list(h["eye"])) if h else Baseline()
        b.sharp_thr, b.fiqa_thr = self.cam.sharp_min(), self.cam.fiqa_min()
        return b

    def _remember(self, ident, q: ChipQuality):
        if ident is None:
            return
        h = self.hist.setdefault(ident, {"occ": deque(maxlen=60), "eye": deque(maxlen=60)})
        if q.occlusion >= 0:
            h["occ"].append(q.occlusion)
        if q.eyes_vis >= 0:
            h["eye"].append(q.eyes_vis)

    def check(self, chip, ctx=None, always_fiqa=False, ident=None, base=None, observe=True):
        t = time.perf_counter()
        if base is None:
            base = self.baseline(ident)
        with self.lock:
            q, ok, why = self.analyzer.analyze(chip, ctx, always_fiqa=always_fiqa, base=base)
        self._remember(ident, q)
        if observe:                     # (False for re-examined photos: they would skew the camera profile)
            self.cam.observe(q)
        dt = (time.perf_counter() - t) * 1000
        self.ms = 0.9 * self.ms + 0.1 * dt if self.ms else dt
        return ok, why, q

    def submit(self, ident: int, smp, source: str, guided=None):
        """Queue a candidate. `guided(ok, reason)` is called with the outcome for user-driven captures."""
        try:
            self.q.put_nowait((ident, smp, source, guided))
        except queue.Full:
            if guided:
                guided(False, "busy")   # background learning: dropping a candidate is otherwise harmless

    def run(self):
        while self.running:
            try:
                ident, smp, source, guided = self.q.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                self._process(ident, smp, source, guided)
            except Exception:              # an identity merged/deleted mid-check, a bad chip, ...
                log.exception("template candidate failed")
                if guided:
                    try:
                        guided(False, "error")
                    except Exception:
                        log.exception("guided callback failed")

    def _process(self, ident, smp, source, guided):
        from .learning import KEPT, UPGRADE, judge
        cfg, g = self.cfg, self.g
        chip = smp.chip
        if ident not in g.names or chip is None:
            if guided:
                guided(False, "gone")
            return
        ok, why, q = self.check(chip, getattr(smp, "ctx", None), ident=ident)
        if ident not in g.names:           # merged or deleted while the check ran
            if guided:
                guided(False, "gone")
            return
        self.checked += 1
        debug_save(cfg, chip, f"{ident}_{'pass' if ok else why}")
        if guided:
            g.bump_stat(ident, "seen")
        if not ok:
            g.bump_stat(ident, why)
            log.debug("candidate for %s rejected: %s", g.names.get(ident, ident), why)
            if guided:
                guided(False, why)
            return
        if guided:
            # the user is deliberately filling this angle: keep it unless it duplicates a stored view;
            # in a full cell it replaces the weakest photo
            from .gallery import CELL_CAP, pose_cell
            with g.lock:
                idx, cells, counts = g.cells(ident)
                dup = len(idx) and float(g.similarities(smp.ada, smp.arc)[idx].max()) >= 0.94
                replace = None
                cell = pose_cell(smp.yaw, smp.pitch)
                if not dup and counts[cell] >= CELL_CAP[cell]:
                    in_cell = np.flatnonzero(cells == cell)
                    replace = int(g.t_id[idx[in_cell[int(np.argmin(g.t_q[idx[in_cell]]))]]])
            if dup:
                g.bump_stat(ident, "redundant")
                guided(False, "duplicate")
                return
            self.accepted += 1
            g.bump_stat(ident, "kept")
            g.add_template(ident, smp.ada, smp.arc, q.fiqa, chip, source, cfg.max_templates,
                           smp.yaw, smp.pitch, replace_tid=replace)
            guided(True, "ok")
            return
        # final capacity / replacement decision on the utility scale (stored quality = eDifFIQA)
        verdict, replace = judge(g, cfg, ident, smp.ada, smp.arc, q.fiqa, smp.yaw, smp.pitch,
                                 check_consistency=False, q_min=self.cam.fiqa_min(),
                                 upgrade_dup=cfg.upgrade_dup, upgrade_cell=cfg.upgrade_cell)
        g.bump_stat(ident, verdict)
        if verdict in (KEPT, UPGRADE):
            self.accepted += 1
            g.add_template(ident, smp.ada, smp.arc, q.fiqa, chip, source, cfg.max_templates,
                           smp.yaw, smp.pitch, replace_tid=replace)

    def stop(self):
        self.running = False

    # ---------------------------------------------------------------- retroactive audit
    def audit(self, min_keep: int = 3, dry_run: bool = False, progress=None) -> dict:
        """Re-judge every stored template with the full check; delete the bad ones (never stripping a
        person below `min_keep`), and re-score the survivors on the eDifFIQA utility scale.

        Two passes: (1) chip checks; (2) recognition-utility outliers, computed *only among the photos that
        passed (1)* - otherwise a profile dominated by bad photos makes its clean photos look like the
        outliers. A survivor is an outlier if it is much less similar to its own person than its siblings
        are (robust z < -3) or nearly as similar to someone else (margin < 0.15).
        """
        g = self.g
        with g.lock:
            rows = g.db.execute("SELECT id, identity_id, chip FROM templates WHERE chip IS NOT NULL").fetchall()
            ids = g.t_id.tolist()
            t_ada, t_arc, has_arc = g.t_ada.copy(), np.nan_to_num(g.t_arc), g.t_has_arc.copy()

        def sims(rows_a, rows_b):
            # same fusion as the matcher: mean of the two models' cosines, AdaFace alone where one side
            # has no ArcFace embedding
            sa = t_ada[rows_a] @ t_ada[rows_b].T
            both = has_arc[rows_a][:, None] & has_arc[rows_b][None, :]
            return np.where(both, (sa + t_arc[rows_a] @ t_arc[rows_b].T) / 2, sa)
        pos = {t: i for i, t in enumerate(ids)}
        # pass 0: raw signals of every chip (no early stop) -> each person's own baseline
        sig = {}
        for n, (tid, ident, chip_b) in enumerate(rows):
            chip = cv2.imdecode(np.frombuffer(chip_b, np.uint8), cv2.IMREAD_COLOR)
            with self.lock:
                q, _, _ = self.analyzer.analyze(chip, early_stop=False)
            sig[tid] = (ident, q)
            if progress:
                progress(n + 1, len(rows))
        bases = {}
        for ident in {v[0] for v in sig.values()}:
            qs = [q for i, q in sig.values() if i == ident]
            b = Baseline.from_values(self.cfg, [q.occlusion for q in qs], [q.eyes_vis for q in qs])
            # a profile built on a low-grade camera keeps its better photos instead of losing everything
            b.fiqa_thr = relative_floor([q.fiqa for q in qs if q.fiqa >= 0], self.cfg.qc_fiqa_min,
                                        self.cfg.qc_fiqa_floor, 40, 0.02, min_n=6)
            b.sharp_thr = relative_floor([q.sharp_min for q in qs], self.cfg.qc_sharp_min,
                                         self.cfg.qc_sharp_floor, 30, min_n=6)
            bases[ident] = b
        verdict = {}                    # tid -> [ident, ok, why, fiqa]
        for tid, (ident, q) in sig.items():
            ok, why = judge_chip(q, self.cfg, None, bases[ident])
            verdict[tid] = [ident, ok, why, q.fiqa]
        passing = [t for t, v in verdict.items() if v[1] and t in pos]
        owner = {t: verdict[t][0] for t in passing}
        for ident in set(owner.values()):
            mine = [t for t in passing if owner[t] == ident]
            if len(mine) < 4:
                continue
            others = [t for t in passing if owner[t] != ident]
            rm = [pos[t] for t in mine]
            S = sims(rm, rm)
            np.fill_diagonal(S, -9)
            k = min(5, len(mine) - 1)
            mated = np.sort(S, 1)[:, ::-1][:, :k].mean(1)
            if others:
                nonm = np.sort(sims(rm, [pos[t] for t in others]), 1)[:, ::-1][:, :3].mean(1)
            else:
                nonm = np.full(len(mine), -1.0)
            med = np.median(mated)
            mad = np.median(np.abs(mated - med)) * 1.4826 + 1e-3
            for j, t in enumerate(mine):
                if (mated[j] - med) / mad < -3.0 or mated[j] - nonm[j] < 0.15:
                    verdict[t][1], verdict[t][2] = False, "inconsistent"
        by_ident = {}
        for tid, (ident, ok, why, fq) in verdict.items():
            by_ident.setdefault(ident, []).append((tid, ok, why, fq))
        removed, reasons = [], {}
        for ident, lst in by_ident.items():
            bad = sorted((x for x in lst if not x[1]), key=lambda x: -x[3])
            spare = max(0, min_keep - (len(lst) - len(bad)))   # never strip a person bare: keep best bad ones
            drop = bad[spare:]
            for tid, _, why, _ in drop:
                removed.append(tid)
                reasons[why] = reasons.get(why, 0) + 1
            if not dry_run:
                for tid, _, _, _ in drop:
                    g.delete_template(tid)
                    g.bump_stat(int(ident), "removed")
                dropped = {d[0] for d in drop}
                for tid, _, _, fq in lst:
                    if tid not in dropped and fq >= 0:
                        g.update_quality(tid, fq)
        if not dry_run:
            g.flush_stats()
        return dict(checked=len(rows), removed=len(removed), reasons=reasons, removed_ids=removed,
                    verdicts={t: v[2] for t, v in verdict.items()})

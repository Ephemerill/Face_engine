"""View alignment: keeps the stored places on the right spot when the camera is bumped or re-mounted.

    ViewAligner(cfg, store).step(frame_bgr_display, mirror, person_boxes_px, now) -> [(event_type, fields), ...]

Each returned event is (type, Event keyword fields), to be emitted as `emit(type, **fields)`; the payload lives in
fields["data"] (e.g. {"shift", "inliers", "method"}). (docs/EXTENSIONS_SPEC.md §10.6)

    1. Cheap gate every align_check_s: a 160 px wide grey thumbnail of the UNMIRRORED frame, people masked
       (boxes dilated by 10 %), mean absolute difference against the last accepted view. The full match runs only
       above align_diff, every align_full_s, on request(), or while a shift is pending / matches are failing.
    2. Full match: grey at align_width, CLAHE, ORB(align_features) with people masked; the reference features are
       computed once per reference version. BFMatcher Hamming knn k=2 + Lowe ratio 0.75, findHomography RANSAC
       3 px, converted to normalised coordinates (reference -> current, unmirrored).
    3. Accept: inliers >= align_min_inliers, inlier ratio >= 0.25, det(H[:2,:2]) in [0.7, 1.4], every corner moves
       < 0.25. A change against the stored H of at least align_shift for align_confirm consecutive estimates that
       agree within 0.005 is applied (store.set_alignment + landmarks_realigned). A lighting change gives the
       stored H again: no event.
    4. align_fail_n consecutive failures: status lost + view_lost (zones pause). With align_auto_redetect the next
       step that brings fresh detections (step(..., objects=...) or redetect(objects, mirror)) re-finds the doors
       and furniture: >= 2 class matches -> H from their box corners, 1 door at IoU > 0.5 -> translation + scale,
       otherwise every landmark gets needs_review and landmark_lost is emitted. A fit within align_shift of the
       stored H only restores status ok (no event). A loss persisted before a restart keeps its redetect attempt.
    5. After a successful redetect ORB failures do not count while the gate sees no change against the redetected
       view (ORB could not match it before either: low texture, IR night view); an ORB match or a gate difference
       above align_diff ends that.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .landmarks import apply_H, bbox_of, box_iou, class_for, corner_shift, norm_boxes

log = logging.getLogger("faceengine.align")

THUMB_W = 160
LOWE = 0.75
RANSAC_PX = 3.0
MIN_RATIO = 0.25
DET_LO, DET_HI = 0.7, 1.4
MAX_CORNER_MOVE = 0.25
AGREE = 0.005                    # consecutive estimates must agree within this (normalised corner distance)
DILATE = 0.10                    # person boxes grow by this fraction of their size on each side
MIN_VALID = 0.2                  # gate: fraction of unmasked thumbnail pixels needed for a difference
REDETECT_DIST = 0.35             # redetect: max centre distance (normalised) of a class match
REDETECT_DET = (0.6, 1.6)
REDETECT_MOVE = 0.4


@dataclass
class AlignResult:
    H: np.ndarray                # 3x3 reference -> current, normalised, unmirrored (H[2,2] = 1)
    inliers: int
    matches: int                 # good (ratio-test) matches
    ratio: float                 # inliers / matches
    shift: float                 # median corner displacement against the reference (identity)
    max_move: float
    det: float
    ok: bool
    reason: str = ""
    ms: float = 0.0


@dataclass
class _Feats:
    pts: np.ndarray              # Nx2 px in the prepared image
    des: np.ndarray | None
    wh: tuple[int, int]


@dataclass
class _Cur:
    gray: np.ndarray             # unmirrored grey at <= align_width
    mask: np.ndarray             # 255 = usable, 0 = person
    thumb: np.ndarray
    tmask: np.ndarray


def people_mask(boxes_n, w: int, h: int, dilate: float = DILATE) -> np.ndarray:
    """uint8 h x w: 255 everywhere except the (dilated) normalised boxes."""
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in boxes_n:
        bw, bh = x2 - x1, y2 - y1
        a = int(math.floor(max(0.0, x1 - dilate * bw) * w))
        b = int(math.floor(max(0.0, y1 - dilate * bh) * h))
        c = int(math.ceil(min(1.0, x2 + dilate * bw) * w))
        d = int(math.ceil(min(1.0, y2 + dilate * bh) * h))
        if c > a and d > b:
            m[b:d, a:c] = 0
    return m


def _thumb_size(w: int, h: int) -> tuple[int, int]:
    return THUMB_W, max(1, round(THUMB_W * h / max(1, w)))


def masked_mad(a: np.ndarray, b: np.ndarray, ma: np.ndarray, mb: np.ndarray) -> float | None:
    """Mean absolute difference over the pixels unmasked in both (None: too little left to compare)."""
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        mb = cv2.resize(mb, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    valid = (ma > 0) & (mb > 0)
    if valid.mean() < MIN_VALID:
        return None
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16))[valid].mean())


class ViewAligner:
    """See the module docstring. `state`: unaligned | ok | moved | lost. `last`: inliers, shift, method, checked,
    diff, ms, reason (for health / the GUI). Not thread-safe: one caller (the scene worker) runs step();
    request() may be called from any thread."""

    def __init__(self, cfg, store, clock=time.monotonic):
        self.cfg = cfg
        self.store = store
        self.clock = clock
        self.state = "unaligned"
        self.last: dict = {"inliers": 0, "shift": 0.0, "method": "", "checked": 0.0, "diff": None, "ms": 0.0,
                           "reason": ""}
        self.needs_redetect = False
        self.full_runs = 0
        self._ref_version: int | None = None
        self._ref_feats: _Feats | None = None
        self._base_thumb: np.ndarray | None = None
        self._base_mask: np.ndarray | None = None
        self._last_check = -math.inf
        self._last_full = -math.inf
        self._force = False
        self._fails = 0
        self._redetected = False         # the view was re-found by detections; ORB cannot confirm it (see _apply)
        self._pending: list[np.ndarray] = []
        self._cur: _Cur | None = None
        self._orb = None
        self._orb_n = 0
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    # ------------------------------------------------------------------ public
    def request(self) -> None:
        """Run a full match at the next step."""
        self._force = True

    def reset(self) -> None:
        """Forget the reference features (they are recomputed at the next step)."""
        self._ref_version = None

    def step(self, frame_bgr_display, mirror: bool, person_boxes_px, now: float,
             objects=None) -> list[tuple[str, dict]]:
        """One alignment step on the newest frame (display orientation). `objects`: fresh SceneObjects (display,
        normalised) used for the redetect fallback when it is pending. Never raises."""
        events: list[tuple[str, dict]] = []
        try:
            ref = self.store.reference()
            if ref is None:
                self.state, self._ref_version = "unaligned", None
                return events
            if ref.version != self._ref_version:
                self._load_reference(ref)
            if frame_bgr_display is None:
                return events
            due = self._force or now - self._last_check >= float(self.cfg.align_check_s)
            redo = self.needs_redetect and objects is not None
            if not due and not redo:
                return events
            cur = self._prepare(frame_bgr_display, mirror, person_boxes_px)
            self._cur = cur
            if due:
                self._last_check = now
                events += self._check(cur, now)
            if self.needs_redetect and objects is not None:
                events += self.redetect(objects, mirror)
        except Exception:
            log.exception("alignment step failed")
        return events

    def estimate(self, ref_gray, cur_gray, mask=None, ref_mask=None) -> AlignResult | None:
        """Pure: the reference -> current homography of two grey images (any size; prepared at align_width).
        None when no homography can be computed; AlignResult(ok=False, reason) when it fails acceptance."""
        t0 = time.perf_counter()
        rf = self._features(ref_gray, ref_mask)
        cf = self._features(cur_gray, mask)
        r = self._solve(rf, cf)
        if r is not None:
            r.ms = (time.perf_counter() - t0) * 1000.0
        return r

    # ------------------------------------------------------------------ preparation
    def _orb_get(self):
        n = int(self.cfg.align_features)
        if self._orb is None or n != self._orb_n:
            self._orb, self._orb_n = cv2.ORB_create(nfeatures=n), n
        return self._orb

    def _shrink(self, img: np.ndarray, interp=cv2.INTER_AREA) -> np.ndarray:
        aw = max(64, int(self.cfg.align_width))
        h, w = img.shape[:2]
        if w > aw:
            return cv2.resize(img, (aw, max(1, round(h * aw / w))), interpolation=interp)
        return img

    def _features(self, gray, mask=None) -> _Feats | None:
        if gray is None:
            return None
        g = np.asarray(gray)
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        g = self._shrink(np.ascontiguousarray(g, dtype=np.uint8))
        h, w = g.shape[:2]
        m = None
        if mask is not None:
            m = np.asarray(mask, np.uint8)
            if m.shape[:2] != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        g = self._clahe.apply(g)
        kps, des = self._orb_get().detectAndCompute(g, m)
        if des is None or not kps:
            return _Feats(np.zeros((0, 2), np.float32), None, (w, h))
        return _Feats(np.float32([k.pt for k in kps]), des, (w, h))

    def _solve(self, rf: _Feats | None, cf: _Feats | None) -> AlignResult | None:
        if rf is None or cf is None or rf.des is None or cf.des is None or len(rf.des) < 8 or len(cf.des) < 8:
            return None
        pairs = self._bf.knnMatch(cf.des, rf.des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < LOWE * p[1].distance]
        if len(good) < 8:
            return None
        src = rf.pts[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        dst = cf.pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        Hp, inl = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX, maxIters=2000, confidence=0.995)
        if Hp is None or inl is None or not np.isfinite(Hp).all():
            return None
        rw, rh = rf.wh
        cw, ch = cf.wh
        Hn = np.diag([1.0 / cw, 1.0 / ch, 1.0]) @ Hp @ np.diag([float(rw), float(rh), 1.0])
        if abs(Hn[2, 2]) < 1e-12:
            return None
        Hn = Hn / Hn[2, 2]
        inliers = int(np.count_nonzero(inl))
        ratio = inliers / max(1, len(good))
        det = float(np.linalg.det(Hn[:2, :2]))
        shift, max_move = corner_shift(Hn)
        reasons = []
        if inliers < int(self.cfg.align_min_inliers):
            reasons.append(f"{inliers} inliers")
        if ratio < MIN_RATIO:
            reasons.append(f"inlier ratio {ratio:.2f}")
        if not DET_LO <= det <= DET_HI:
            reasons.append(f"scale {det:.2f}")
        if not max_move < MAX_CORNER_MOVE:
            reasons.append(f"corner moved {max_move:.2f}")
        return AlignResult(Hn, inliers, len(good), ratio, shift, max_move, det, not reasons, ", ".join(reasons))

    def _load_reference(self, ref) -> None:
        img = ref.image
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else np.asarray(img)
        g = self._shrink(g)
        h, w = g.shape[:2]
        rmask = people_mask(ref.people, w, h)
        self._ref_feats = self._features(g, rmask)
        tw, th = _thumb_size(w, h)
        self._base_thumb = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
        self._base_mask = people_mask(ref.people, tw, th)
        self._ref_version = ref.version
        self._fails, self._pending, self._force = 0, [], True
        self._redetected = False
        lost = self.store.status() == "lost"
        self.state = "lost" if lost else "ok"
        # a loss persisted before a restart still gets its one redetect attempt
        self.needs_redetect = lost and bool(self.cfg.align_auto_redetect)
        log.info("aligner: reference v%d loaded (%d features)", ref.version,
                 0 if self._ref_feats is None else len(self._ref_feats.pts))

    def _prepare(self, frame, mirror: bool, person_boxes_px) -> _Cur:
        frame = np.asarray(frame)
        h, w = frame.shape[:2]
        small = self._shrink(frame)
        if mirror:
            small = cv2.flip(small, 1)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else np.ascontiguousarray(small)
        boxes = norm_boxes(person_boxes_px, w, h, mirror)
        gh, gw = gray.shape[:2]
        tw, th = _thumb_size(gw, gh)
        return _Cur(gray, people_mask(boxes, gw, gh), cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA),
                    people_mask(boxes, tw, th))

    # ------------------------------------------------------------------ the check
    def _check(self, cur: _Cur, now: float) -> list[tuple[str, dict]]:
        diff = None
        if self._base_thumb is not None:
            diff = masked_mad(cur.thumb, self._base_thumb, cur.tmask, self._base_mask)
        self.last.update(checked=now, diff=diff)
        if self._redetected and diff is not None and diff > float(self.cfg.align_diff):
            self._redetected = False                        # a real change since the redetect: ORB decides again
        full = (self._force or (diff is not None and diff > float(self.cfg.align_diff))
                or now - self._last_full >= float(self.cfg.align_full_s)
                or self._fails > 0 or bool(self._pending) or self.state in ("moved", "lost"))
        if not full:
            self.last["method"] = "gate"
            return []
        self._force = False
        self._last_full = now
        self.full_runs += 1
        t0 = time.perf_counter()
        r = self._solve(self._ref_feats, self._features(cur.gray, cur.mask))
        ms = (time.perf_counter() - t0) * 1000.0
        self.last.update(ms=ms, method="orb")
        return self._apply(r, cur)

    def _apply(self, r: AlignResult | None, cur: _Cur) -> list[tuple[str, dict]]:
        events: list[tuple[str, dict]] = []
        if r is None or not r.ok:
            self._pending = []
            self.last.update(inliers=0 if r is None else r.inliers,
                             reason="no match" if r is None else r.reason)
            if self._redetected:
                # ORB could not match this view before the redetect either (low texture, IR night view, a move
                # beyond ORB's limit): while the gate sees no change since the redetect, the redetect stands.
                return events
            self._fails += 1
            if self._fails >= int(self.cfg.align_fail_n) and self.state != "lost":
                self.state = "lost"
                self.store.set_alignment(self.store.H(), "lost", 0)
                self.needs_redetect = bool(self.cfg.align_auto_redetect)
                log.warning("aligner: view lost after %d failed matches (%s)", self._fails, self.last["reason"])
                events.append(("view_lost", {"level": "notice",
                                             "data": {"fails": self._fails, "reason": self.last["reason"]}}))
            return events
        self._fails = 0
        self._redetected = False
        self.last.update(inliers=r.inliers, reason="")
        H_now = self.store.H()
        delta, _ = corner_shift(r.H, H_now)
        self.last["shift"] = round(delta, 5)
        if delta < float(self.cfg.align_shift):
            self._pending = []
            self._settle(cur)
            if self.store.status() != "ok":
                self.store.set_alignment(H_now, "ok", r.inliers)
                log.info("aligner: view matches the places again (%d inliers)", r.inliers)
            if self.store.set_needs_review(False):
                log.info("aligner: places verified again; review flags cleared")
            return events
        if self._pending and corner_shift(self._pending[-1], r.H)[1] <= AGREE:
            self._pending.append(r.H)
        else:
            self._pending = [r.H]
        if len(self._pending) < max(1, int(self.cfg.align_confirm)):
            if self.state != "lost":
                self.state = "moved"
                if self.store.status() == "ok":
                    self.store.set_alignment(H_now, "moved", r.inliers)
            return events
        self.store.set_alignment(r.H, "ok", r.inliers)
        self._pending = []
        self._settle(cur)
        self.store.set_needs_review(False)
        log.info("aligner: places realigned (shift %.3f, %d inliers)", delta, r.inliers)
        events.append(("landmarks_realigned", {"data": {"shift": round(delta, 4), "inliers": r.inliers,
                                                        "method": "orb"}}))
        return events

    def _settle(self, cur: _Cur | None) -> None:
        """The current view is consistent with the stored H: it becomes the gate's comparison view."""
        self.state = "ok"
        self.needs_redetect = False
        self._fails = 0
        if cur is not None:
            self._base_thumb, self._base_mask = cur.thumb, cur.tmask

    # ------------------------------------------------------------------ redetect fallback
    def redetect(self, objects, mirror: bool) -> list[tuple[str, dict]]:
        """Re-find stored doors / furniture among fresh detections (display, normalised) after the view was lost.
        One attempt per loss."""
        self.needs_redetect = False
        events: list[tuple[str, dict]] = []
        H_last = self.store.H()
        lms = [lm for lm in self.store.landmarks() if lm.confirmed and lm.poly is not None and class_for(lm)]
        dets = []
        for o in objects or ():
            try:
                x1, y1, x2, y2 = (float(v) for v in np.asarray(o.box).reshape(4))
            except Exception:
                continue
            if mirror:
                x1, x2 = 1.0 - x2, 1.0 - x1
            dets.append((str(o.cls).lower(), np.array([x1, y1, x2, y2])))
        cand = []
        for li, lm in enumerate(lms):
            pred = bbox_of(apply_H(H_last, lm.poly))
            pc = (pred[:2] + pred[2:]) * 0.5
            cls = class_for(lm).lower()
            for di, (dc, box) in enumerate(dets):
                if dc != cls:
                    continue
                iou = box_iou(pred, box)
                dist = float(np.linalg.norm((box[:2] + box[2:]) * 0.5 - pc))
                if iou > 0.0 or dist < REDETECT_DIST:
                    cand.append((dist, -iou, li, di, iou))
        cand.sort()
        used_l, used_d, matches = set(), set(), []
        for dist, _, li, di, iou in cand:
            if li in used_l or di in used_d:
                continue
            used_l.add(li)
            used_d.add(di)
            matches.append((lms[li], dets[di][1], iou))
        H_new, fit = None, ""
        if len(matches) >= 2:
            src = np.concatenate([_box_corners(bbox_of(lm.poly)) for lm, _, _ in matches])
            dst = np.concatenate([_box_corners(box) for _, box, _ in matches])
            Hm, _ = cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), 0)
            if Hm is not None and np.isfinite(Hm).all() and abs(Hm[2, 2]) > 1e-12:
                H_new, fit = Hm / Hm[2, 2], "homography"
        elif len(matches) == 1 and matches[0][0].kind == "door" and matches[0][2] > 0.5:
            lm, box, _ = matches[0]
            pred = bbox_of(apply_H(H_last, lm.poly))
            pw, ph = max(1e-6, pred[2] - pred[0]), max(1e-6, pred[3] - pred[1])
            s = math.sqrt(max(1e-12, (box[2] - box[0]) * (box[3] - box[1])) / (pw * ph))
            pc, dc = (pred[:2] + pred[2:]) * 0.5, (box[:2] + box[2:]) * 0.5
            T = np.array([[s, 0.0, dc[0] - s * pc[0]], [0.0, s, dc[1] - s * pc[1]], [0.0, 0.0, 1.0]])
            H_new, fit = T @ H_last, "translate_scale"
            H_new = H_new / H_new[2, 2]
        if H_new is not None:
            det = float(np.linalg.det(H_new[:2, :2]))
            _, max_move = corner_shift(H_new)
            if not (REDETECT_DET[0] <= det <= REDETECT_DET[1] and max_move < REDETECT_MOVE):
                log.info("aligner: redetect fit rejected (scale %.2f, corner move %.2f)", det, max_move)
                H_new = None
        if H_new is not None:
            shift, _ = corner_shift(H_new, H_last)
            self._pending = []
            self._settle(self._cur)
            self._redetected = True
            self.last.update(method="redetect", shift=round(shift, 5), reason="")
            if shift < float(self.cfg.align_shift):
                # the places are where they were: the view is back, nothing moved
                self.store.set_alignment(H_last, "ok", 0)
                log.info("aligner: places re-found where they were from %d detection match(es) (%s)",
                         len(matches), fit)
                return events
            self.store.set_alignment(H_new, "ok", 0)
            log.info("aligner: places realigned from %d detection match(es) (%s)", len(matches), fit)
            events.append(("landmarks_realigned", {"data": {"shift": round(shift, 4), "inliers": 0,
                                                            "method": "redetect", "matches": len(matches),
                                                            "fit": fit}}))
            return events
        n = self.store.set_needs_review(True)
        log.warning("aligner: places could not be re-found (%d match(es)); %d marked for review", len(matches), n)
        events.append(("landmark_lost", {"level": "notice", "data": {"matches": len(matches), "review": n}}))
        return events


def _box_corners(b) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in b)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)

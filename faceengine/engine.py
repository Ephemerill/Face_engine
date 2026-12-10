"""Threaded pipeline.

 camera thread ──► detect thread ─────────────────────────────► latest FrameResult ──► UI (main thread)
                    │ YOLO26-pose + BoT-SORT (RTX, TensorRT)  ┐
                    │ SCRFD face det (RTX, TensorRT)          ┘ run concurrently on separate CUDA streams
                    │ align + quality (CPU), associate, identity update
                    ├──► recognition thread: AdaFace (RTX) ∥ ArcFace (NPU)  ──► IdentityManager
                    └──► re-id thread:       OSNet-AIN (Intel iGPU)         ──► IdentityManager
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .camera import CUT_GAP, Camera, scene_key
from .config import MODELS, Config
from .faces import BodyReID, FaceEmbedder, FaceFinder, align, assess_quality
from .clustering import Clusterer
from .gallery import Gallery
from .identity import IdentityManager, PersonDet, RecogJob, ReidJob
from .quality import CaptureContext, Curator, intrusion_fraction, out_of_frame_fraction
from . import redact
from .redact import mask_text, mask_url

log = logging.getLogger("faceengine.engine")
AUDIT_VERSION = 1          # bump when the template quality judge changes -> stored photos are re-audited


def PersonTracker(cfg: Config, frame_w: int | None = None, frame_h: int | None = None):
    """The person detector + tracker: the direct TensorRT path when it is available, else Ultralytics'."""
    if cfg.yolo_native:
        try:
            from .persons import NativePersonTracker
            return NativePersonTracker(cfg, frame_w, frame_h)
        except Exception as e:
            log.warning("direct YOLO path unavailable (%s); using the Ultralytics runtime", str(e).splitlines()[0][:200])
    return UltralyticsPersonTracker(cfg)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


class UltralyticsPersonTracker:
    building = False

    def __init__(self, cfg: Config):
        from ultralytics import YOLO
        self.cfg = cfg
        # prefer the end-to-end (NMS-free) export: classical NMS merges overlapping people
        # TensorRT engines need an NVIDIA GPU; the OpenVINO export (setup_models.py on other hardware) runs on
        # Intel iGPU / NPU / CPU
        cands = [MODELS / f"{cfg.yolo_model}-e2e.engine", MODELS / f"{cfg.yolo_model}.engine",
                 MODELS / f"{cfg.yolo_model}-e2e_openvino_model", MODELS / f"{cfg.yolo_model}.pt"]
        if not _cuda_available():
            cands = [p for p in cands if p.suffix != ".engine"]
        path = next((p for p in cands if p.exists()), f"{cfg.yolo_model}.pt")
        self.model = YOLO(str(path), task="pose")
        s = str(path)
        self.end2end = s.endswith(("-e2e.engine", "-e2e_openvino_model", ".pt"))
        self.device_name = ("trt:0 (ultralytics)" if s.endswith(".engine") else
                            "openvino (ultralytics)" if s.endswith("_openvino_model") else "torch")
        ycfg = MODELS / "_cache" / "tracker.yaml"
        ycfg.parent.mkdir(parents=True, exist_ok=True)
        ycfg.write_text(
            "tracker_type: botsort\n"
            "track_high_thresh: 0.30\ntrack_low_thresh: 0.10\nnew_track_thresh: 0.40\n"
            f"track_buffer: {cfg.tracker_buffer}\nmatch_thresh: 0.80\nfuse_score: True\n"
            f"gmc_method: {cfg.tracker_gmc}\nproximity_thresh: 0.5\nappearance_thresh: 0.8\n"
            "with_reid: False\nmodel: auto\n")
        self.tracker_cfg = str(ycfg)
        self._reset = False

    def reset(self):
        """Start tracking from scratch on the next frame (new camera / scene)."""
        self._reset = True

    def __call__(self, frame) -> list[PersonDet]:
        persist, self._reset = not self._reset, False
        r = self.model.track(frame, persist=persist, tracker=self.tracker_cfg, conf=self.cfg.person_conf, iou=0.6,
                             classes=[0], imgsz=self.cfg.yolo_imgsz, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.int().cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else [None] * len(ids)
        return [PersonDet(int(i), b.astype(np.float32), float(c), k) for i, b, c, k in zip(ids, boxes, conf, kps)]


@dataclass
class FrameResult:
    frame: np.ndarray
    idx: int
    ts: float
    views: list
    timings: dict = field(default_factory=dict)
    src: object = None                # the Camera that produced the frame (results of a previous source are stale)
    analysed: bool = True             # False: a preview / warm-up publish (views=[] means "not analysed", not "nobody")
    gen: int | None = None            # ids.gen that produced the views (stamped after any cut for this frame)


class StageTimer:
    def __init__(self):
        self.v = {}

    def add(self, k, ms):
        self.v[k] = ms if k not in self.v else 0.9 * self.v[k] + 0.1 * ms


class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.gallery = Gallery(cfg.db_path)
        self.ids = IdentityManager(cfg, self.gallery)
        self.clusterer = Clusterer(cfg, self.gallery, self.ids._event,
                                   on_merge=lambda src, dst: self.ids.identity_removed(src, into=dst))
        self.timer = StageTimer()
        self.running = False
        self.result: FrameResult | None = None
        self.result_cond = threading.Condition()
        self.recog_q: queue.Queue = queue.Queue(maxsize=24)
        self.reid_q: queue.Queue = queue.Queue(maxsize=16)
        self.fps_det = 0.0
        self._det_times = deque(maxlen=30)
        self.audit_state = dict(running=False)
        self.stop_at_eof = True           # run.py: a finished video file ends the run. The app keeps waiting.
        self.ended = False                # a file source reached its end
        self._switch_lock = threading.Lock()
        self._person_next = None          # a body detector built in the background, installed between frames
        self._person_lock = threading.Lock()
        self.person_swap = dict(state="", model="", msg="")     # live body-model switch, for the UI
        self._load_models()

    def _load_models(self):
        cfg = self.cfg
        t0 = time.perf_counter()
        # Load in parallel: TensorRT, OpenVINO NPU and iGPU compiles are independent.
        with ThreadPoolExecutor(4) as ex:
            f_person = ex.submit(PersonTracker, cfg, cfg.cam_width, cfg.cam_height)
            f_det = ex.submit(FaceFinder, cfg, cfg.cam_width, cfg.cam_height)
            f_emb = ex.submit(FaceEmbedder, cfg)
            f_reid = ex.submit(BodyReID, cfg) if cfg.use_reid else None
            self.person = f_person.result()
            self.person_model = (cfg.yolo_model, int(cfg.yolo_imgsz))      # what self.person runs
            self.facedet = f_det.result()
            self.embedder = f_emb.result()
            self.reid = f_reid.result() if f_reid else None
        self.curator = Curator(cfg, self.gallery)
        self.ids.curator = self.curator
        self.clusterer.curator = self.curator
        self.devices = {
            "person": self.person.device_name,
            "face det": self.facedet.device,
            "adaface": self.embedder.ada.device,
            "arcface": self.embedder.arc.device if self.embedder.arc else "off",
            "reid": self.reid.model.device if self.reid else "off",
            "quality": self.curator.analyzer.devices["fiqa"],
            "parser": self.curator.analyzer.devices["parser"],
        }
        log.info("models ready in %.1fs: %s", time.perf_counter() - t0, self.devices)
        self.face_pool = ThreadPoolExecutor(1, thread_name_prefix="facedet")

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        cfg = self.cfg
        self.camera = self._open_source(cfg.source)
        self.ids.clock = self.clock
        self.ids.enter_scene(scene_key(self.camera.source))
        self.camera.start()
        self.running = True
        self.threads = [threading.Thread(target=self._detect_loop, name="detect", daemon=True),
                        threading.Thread(target=self._recog_loop, name="recog", daemon=True)]
        if self.reid:
            self.threads.append(threading.Thread(target=self._reid_loop, name="reid", daemon=True))
        for t in self.threads:
            t.start()
        self.clusterer.start()
        self.curator.start()
        if self.cfg.audit_version < AUDIT_VERSION:
            threading.Thread(target=self.run_audit, kwargs=dict(first_run=True), daemon=True, name="audit").start()

    def _mode(self) -> tuple[int, int]:
        """Capture mode to request from a local camera."""
        return (2560, 1440) if self.cfg.long_range else (self.cfg.cam_width, self.cfg.cam_height)

    def _open_source(self, source: str) -> Camera:
        # A video file is held on its first frame until that frame has been through the pipeline (detector
        # builds for a new frame shape must not eat the start of it). In the app (stop_at_eof False) a
        # finished file waits on its last frame for a replay instead of ending.
        cfg = self.cfg
        redact.DEFAULT_ENV_FILE = cfg.secrets_env         # where Camera looks up ${VAR} values (read at each open)
        cam = Camera(source,*self._mode(), cfg.cam_fps, cfg.mirror, hold_at_end=not self.stop_at_eof, warmup=True,
                     open_timeout_ms=cfg.cam_open_timeout_ms, read_timeout_ms=cfg.cam_read_timeout_ms,
                     reconnect_after_s=cfg.cam_reconnect_after_s, reconnect_max_s=cfg.cam_reconnect_max_s)
        if getattr(self, "camera", None) is not None:     # a switch is a cut: time moves on (see CUT_GAP)
            gap = self.clock() + CUT_GAP - cam.clock()
            if gap > 0:
                cam.advance(gap)
        return cam

    def clock(self) -> float:
        """The current source's time base (frame timestamps): stands still while a video is paused."""
        cam = getattr(self, "camera", None)
        return cam.clock() if cam is not None else time.perf_counter()

    def switch_source(self, source: str) -> str:
        """Switch to another camera / stream / video file while running. Returns '' on success or an error
        message."""
        cfg = self.cfg
        with self._switch_lock:
            old = self.camera
            same_device = source.partition("|")[0] == old.source and not old.is_file
            if same_device:                   # a webcam can only be opened once: release it first
                old.stop()
                old.join(timeout=3)
            try:
                cam = self._open_source(source)
            except Exception as e:
                log.warning("could not open %s: %s", mask_url(source), mask_text(str(e)))
                if same_device:               # put the previous source back
                    try:
                        self.camera = self._open_source(cfg.source)
                        self.camera.start()
                    except Exception:
                        log.exception("could not reopen %s", mask_url(cfg.source))
                return mask_text(str(e))
            self.camera = cam                 # the detect thread notices and resets tracking between frames
            cam.start()
            old.stop()
            self.ended = False
            cfg.source = source
        log.info("switched source to %s (%s, %dx%d)", mask_url(source), cam.name, cam.width, cam.height)
        return ""

    # ------------------------------------------------------------------ body detector (live switch)
    def set_person_model(self, name: str, imgsz: int | None = None) -> None:
        """Switch the body detector (YOLO26-pose size / input) while running. The new one is built in the
        background - seconds when its TensorRT engine is cached, minutes the first time - and installed between
        two frames by the detect thread, keeping the tracker (so track ids, and the names on them, carry over).
        The old one keeps running until then; on failure it simply stays."""
        imgsz = int(imgsz or self.cfg.yolo_imgsz)
        want = (str(name), imgsz)
        if want == getattr(self, "person_model", None) and self._person_next is None:
            self.person_swap = dict(state="", model=name, msg="")
            return
        cur = getattr(self, "person", None)
        if cur is not None and getattr(cur, "cfg", None) is self.cfg and getattr(self, "person_model", None):
            import copy
            pinned = copy.copy(self.cfg)           # the running detector keeps its own model name / size (it may
            pinned.yolo_model, pinned.yolo_imgsz = self.person_model   # build a shape for a new camera meanwhile)
            cur.cfg = pinned
        with self._person_lock:
            if self.person_swap.get("state") == "building":
                self._person_want = want           # picked up when the build in progress has finished
                return
            self._person_want = want
            self.person_swap = dict(state="building", model=name, msg="")
        threading.Thread(target=self._build_person, daemon=True, name="person-swap").start()

    def _build_person(self) -> None:
        import copy
        while True:
            with self._person_lock:
                want = self._person_want
            name, imgsz = want
            cfg = copy.copy(self.cfg)               # its own copy: the running detector's cfg stays as it was
            cfg.yolo_model, cfg.yolo_imgsz = name, imgsz
            cam = getattr(self, "camera", None)
            W = getattr(cam, "width", None) or cfg.cam_width
            H = getattr(cam, "height", None) or cfg.cam_height
            t0 = time.perf_counter()
            try:
                new = PersonTracker(cfg, W, H)
                err = ""
            except Exception as e:
                new, err = None, str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                log.exception("could not load body detector %s@%d", name, imgsz)
            with self._person_lock:
                if self._person_want != want:       # changed again while building: build the newest
                    continue
                if new is None:
                    self.person_swap = dict(state="error", model=name, msg=err)
                    return
                self._person_next = (new, want, time.perf_counter() - t0)
                return

    def _maybe_swap_person(self) -> None:
        """Detect thread, between frames: install a body detector built by set_person_model."""
        nxt = self._person_next
        if nxt is None:
            return
        with self._person_lock:
            nxt, self._person_next = self._person_next, None
        if nxt is None:
            return
        new, want, build_s = nxt
        old = self.person
        if hasattr(old, "tracker") and hasattr(new, "tracker") and hasattr(new, "_tcls"):
            new.tracker = old.tracker                # same tracks, same ids: names stay on the right people
        self.person, self.person_model = new, want
        self.devices["person"] = new.device_name
        self.person_swap = dict(state="ok", model=want[0], msg="")
        log.info("body detector now %s at %d px on %s (ready in %.1f s)", want[0], want[1], new.device_name, build_s)

    def stop(self):
        self.running = False
        with self.result_cond:            # wake every latest() / next_result() waiter at once
            self.result_cond.notify_all()
        self.clusterer.stop()
        self.curator.stop()
        self.camera.stop()
        for t in self.threads:
            t.join(timeout=2)
        self.gallery.flush_stats()

    def run_audit(self, first_run: bool = False) -> dict:
        """Re-judge every stored template with the current quality checks (background thread)."""
        if self.audit_state.get("running"):
            return {}
        self.audit_state = dict(running=True, done=0, total=0)

        def prog(i, n):
            self.audit_state.update(done=i, total=n)
        try:
            res = self.curator.audit(progress=prog)
        except Exception:
            log.exception("audit failed")
            res = {}
        self.audit_state = dict(running=False, result=res)
        if res:
            log.info("photo audit: checked %d, removed %d %s", res["checked"], res["removed"], res["reasons"])
            if res["removed"]:
                self.ids._event(f"Removed {res['removed']} low-quality photos from profiles")
            self.cfg.save_setting("audit_version", AUDIT_VERSION)
        return res

    def latest(self, after_idx: int, timeout=0.5) -> FrameResult | None:
        with self.result_cond:
            self.result_cond.wait_for(lambda: (self.result is not None and self.result.idx > after_idx)
                                      or not self.running, timeout)
            return self.result

    def next_result(self, prev, timeout=0.5) -> FrameResult | None:
        """The newest result if it is not `prev` (object identity: immune to idx restarting at 0 on a new
        source, and to a preview and its analysed version sharing an idx). None on timeout / stop."""
        with self.result_cond:
            self.result_cond.wait_for(lambda: self.result is not prev or not self.running, timeout)
            r = self.result
            return r if r is not prev else None

    # ------------------------------------------------------------------ detect thread
    def _faces(self, frame, raw1, persons):
        """Pass 2 (magnified look at each tracked head), merge with pass 1, then align + assess."""
        t = time.perf_counter()
        faces = self.facedet.merge(frame, raw1, self.facedet.pass2(frame, persons, raw1))
        H, W = frame.shape[:2]
        out = []
        for f in faces:
            w = f.box[2] - f.box[0]
            if w < self.cfg.min_face_px:
                continue
            f.chip, f.M = align(frame, f.kps, return_matrix=True)
            assess_quality(f)
            f.ctx = CaptureContext(out_of_frame=out_of_frame_fraction(f.M, W, H))
            out.append(f)
        for f in out:   # other faces intruding into this face's crop (needs all detections)
            others = [o.box for o in faces if o is not f]
            if others:
                f.ctx.intrusion = intrusion_fraction(f.M, others)
        self.timer.add("face zoom", (time.perf_counter() - t) * 1000)
        return out

    def _pass1(self, frame):
        t = time.perf_counter()
        raw = self.facedet.pass1(frame)
        self.timer.add("face det", (time.perf_counter() - t) * 1000)
        return raw

    def _cut(self):
        """The picture jumped (new source, or a seek in a video): every track starts from scratch."""
        self.person.reset()
        self.ids.reset_tracks()
        self.facedet._zoomed.clear()

    def _detect_loop(self):
        last, cam, seg = -1, self.camera, 0
        while self.running:
            if cam is not self.camera:          # source was switched: start from scratch, between frames
                last, cam, seg = -1, self.camera, 0
                try:
                    self._cut()
                    self.ids.enter_scene(scene_key(cam.source))
                    self.curator.new_camera()
                except Exception:               # must never kill the detect thread (running would stay True)
                    log.exception("source switch reset failed")
            try:
                got = cam.read(last, timeout=1.0, with_meta=True)
            except Exception:
                log.exception("camera read failed")
                time.sleep(0.1)
                continue
            if got is None:
                if cam.eof and cam is self.camera:
                    self.ended = True
                    if self.stop_at_eof:
                        self.running = False
                        with self.result_cond:
                            self.result_cond.notify_all()
                        break
                    time.sleep(0.05)            # the app: wait for a replay / another source
                continue
            frame, idx, ts, fseg, preview, media_pos = got
            last = idx
            self.ended = False
            if fseg != seg:                     # sought within the video: a cut, same scene
                seg = fseg
                self._cut()
            if preview or cam.warming:
                # Show the frame at once, without boxes. Scrubbing a paused video: analyse nothing
                # (recognition answers after a frame is published, so a lone still would only ever show
                # "Unknown", and every still would become a one-photo tracklet of the same faces in the
                # unknown-people pool). A video's first frame: it is analysed next, which can take minutes
                # when the detectors are built for a new frame size - meanwhile the picture is the video's,
                # not the previous source's last frame with its (clickable) people.
                self._publish_result(FrameResult(frame, idx, ts, [], dict(self.timer.v), cam, analysed=False,
                                                 gen=self.ids.gen))
                if preview:
                    continue
            try:
                self._process(frame, idx, ts, cam, media_pos if cam.is_file else None)
            finally:
                if cam.warming:                 # first frame is through (models built): start playing
                    cam.end_warmup()

    def _publish_result(self, res: FrameResult):
        with self.result_cond:
            self.result = res
            self.result_cond.notify_all()

    def _process(self, frame, idx, ts, cam=None, media_pos=None):
        t0 = time.perf_counter()
        self._maybe_swap_person()
        fut = self.face_pool.submit(self._pass1, frame)      # whole-frame face pass, alongside YOLO
        try:
            persons = self.person(frame)
        except Exception:
            log.exception("person tracker failed")
            persons = []
        t1 = time.perf_counter()
        self.timer.add("person", (t1 - t0) * 1000)
        try:
            try:
                raw1 = fut.result()
            except Exception:
                log.exception("whole-frame face pass failed")
                raw1 = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32))
            faces = self._faces(frame, raw1, persons)
            if media_pos is not None:           # where in the video (replayed footage is not new evidence)
                for f in faces:
                    f.media_pos = media_pos
            views, rjobs, bjobs = self.ids.update(ts, persons, faces)
        except Exception:                   # one bad frame must never end the pipeline
            log.exception("frame %d failed", idx)
            return
        for j in rjobs:
            self._put(self.recog_q, j, self.ids.on_face_dropped)
        for j in bjobs:
            self._put(self.reid_q, (j, frame), lambda it: self.ids.on_body_dropped(it[0]))
        t2 = time.perf_counter()
        self.timer.add("frame", (t2 - t0) * 1000)
        self._det_times.append(t2)
        if len(self._det_times) > 1:
            self.fps_det = (len(self._det_times) - 1) / (self._det_times[-1] - self._det_times[0])
        self._publish_result(FrameResult(frame, idx, ts, views, dict(self.timer.v), cam, gen=self.ids.gen))

    @staticmethod
    def _put(q: queue.Queue, item, on_drop):
        while True:
            try:
                q.put_nowait(item)
                return
            except queue.Full:
                try:
                    on_drop(q.get_nowait())   # drop the oldest job; newer evidence is more useful
                except queue.Empty:
                    pass

    # ------------------------------------------------------------------ recognition thread
    def _recog_loop(self):
        while self.running:
            try:
                first = self.recog_q.get(timeout=0.2)
            except queue.Empty:
                continue
            jobs = [first]
            deadline = time.perf_counter() + 0.004
            while len(jobs) < 4 and time.perf_counter() < deadline:
                try:
                    jobs.append(self.recog_q.get(timeout=0.001))
                except queue.Empty:
                    pass
            now = self.clock()                  # (stands still while a video is paused)
            fresh = []
            for j in jobs:
                if now - j.ts < 1.0 and j.gen == self.ids.gen:
                    fresh.append(j)
                else:
                    self.ids.on_face_dropped(j)
            if not fresh:
                continue
            t = time.perf_counter()
            try:
                ada, arc, norm = self.embedder.embed([j.face.chip for j in fresh])
            except Exception:
                log.exception("embedding failed")
                for j in fresh:
                    self.ids.on_face_dropped(j)
                continue
            self.timer.add("recog", (time.perf_counter() - t) * 1000)
            self.timer.add("recog/face", (time.perf_counter() - t) * 1000 / len(fresh))
            for i, j in enumerate(fresh):
                try:
                    if j.gen != self.ids.gen:      # the source was switched while embedding
                        self.ids.on_face_dropped(j)
                    else:
                        self.ids.on_face(j, ada[i], None if arc is None else arc[i], float(norm[i]))
                except Exception:
                    log.exception("recognition result failed")

    # ------------------------------------------------------------------ re-id thread
    def _reid_loop(self):
        while self.running:
            try:
                job, frame = self.reid_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.clock() - job.ts > 1.0 or job.gen != self.ids.gen:
                self.ids.on_body_dropped(job)
                continue
            t = time.perf_counter()
            try:
                feat = self.reid.embed(frame, [job.box])[0]
            except Exception:
                log.exception("re-id failed")
                self.ids.on_body_dropped(job)
                continue
            self.timer.add("reid", (time.perf_counter() - t) * 1000)
            try:
                if job.gen != self.ids.gen:
                    self.ids.on_body_dropped(job)
                else:
                    self.ids.on_body(job, feat)
            except Exception:
                log.exception("re-id result failed")

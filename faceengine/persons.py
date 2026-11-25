"""Person detection + pose + tracking on a direct TensorRT path.

YOLO26-pose (NMS-free end-to-end head) is exported to ONNX with an input shaped like the camera frame
(e.g. 640x384 for 16:9 instead of a 640x640 letterbox: ~40% less work for the same picture), run through
our own TensorRT runner (uint8 upload, normalisation on the GPU), decoded here (the end-to-end head
needs no NMS: 300 rows of box, score, class, 17 keypoints) and tracked with Ultralytics' BoT-SORT.
The Ultralytics predictor wrapper costs ~10 ms of Python per frame on top of ~8 ms of inference; this path
does the same job in about half the time. `engine.PersonTracker` falls back to the wrapper if anything
here is unavailable.
"""
from __future__ import annotations

import logging
import shutil
import threading

import cv2
import numpy as np

from .backends import CACHE, Model
from .config import MODELS, Config
from .identity import PersonDet

log = logging.getLogger("faceengine.persons")


def input_size(frame_w: int, frame_h: int, long_side: int) -> tuple[int, int]:
    """Network input (w, h): the frame's aspect at `long_side`, both sides rounded up to multiples of 32."""
    s = long_side / max(frame_w, frame_h)
    return (max(32, int(np.ceil(frame_w * s / 32)) * 32), max(32, int(np.ceil(frame_h * s / 32)) * 32))


_export_lock = threading.Lock()


def export_onnx(name: str, w: int, h: int):
    """ONNX of models/<name>.pt with the end-to-end head and a static (h, w) input; cached."""
    out = CACHE / "onnx" / f"{name}-e2e_{w}x{h}.onnx"
    with _export_lock:
        if out.exists():
            return out
        from ultralytics import YOLO
        pt = MODELS / f"{name}.pt"
        if not pt.exists() and name.startswith("yolo26") and name.endswith("-pose"):
            # an official size picked in Settings -> Body detector: fetch it (once) straight into models/
            from ultralytics.utils.downloads import attempt_download_asset
            log.info("downloading %s.pt", name)
            try:
                attempt_download_asset(str(pt))
            except Exception as e:
                log.warning("could not download %s.pt: %s", name, str(e).splitlines()[0][:160] if str(e) else e)
        if not pt.exists():
            raise FileNotFoundError(f"{pt} (run setup_models.py --yolo {name})")
        out.parent.mkdir(parents=True, exist_ok=True)
        work = out.with_suffix(".pt")
        shutil.copy(pt, work)
        try:
            # nms=False is what selects the NMS-free head in this Ultralytics version
            made = YOLO(str(work)).export(format="onnx", imgsz=[h, w], nms=False, simplify=True)
        finally:
            work.unlink(missing_ok=True)
        if str(made) != str(out):
            shutil.move(str(made), out)
        log.info("exported %s", out.name)
    return out


class NativePersonTracker:
    def __init__(self, cfg: Config, frame_w: int | None = None, frame_h: int | None = None):
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace
        self.cfg = cfg
        self.models: dict[tuple[int, int], Model] = {}
        self.failed: set[tuple[int, int]] = set()
        self.lock = threading.Lock()
        self.building = False
        self.current: Model | None = None
        ycfg = CACHE / "tracker.yaml"
        ycfg.parent.mkdir(parents=True, exist_ok=True)
        ycfg.write_text(
            "tracker_type: botsort\n"
            "track_high_thresh: 0.30\ntrack_low_thresh: 0.10\nnew_track_thresh: 0.40\n"
            f"track_buffer: {cfg.tracker_buffer}\nmatch_thresh: 0.80\nfuse_score: True\n"
            f"gmc_method: {cfg.tracker_gmc}\nproximity_thresh: 0.5\nappearance_thresh: 0.8\n"
            "with_reid: False\nmodel: auto\n")
        self._targs = IterableSimpleNamespace(**YAML.load(str(ycfg)))
        self._tcls = TRACKER_MAP[self._targs.tracker_type]
        self.tracker = self._tcls(args=self._targs)
        self._reset = False
        self._canvas = None
        self._geom = None
        self.get(frame_w or cfg.cam_width, frame_h or cfg.cam_height)

    @property
    def device_name(self) -> str:
        return self.current.device if self.current else "?"

    def get(self, frame_w: int, frame_h: int) -> Model:
        key = input_size(frame_w, frame_h, self.cfg.yolo_imgsz)
        m = self.models.get(key)
        if m is None and key in self.failed and self.models:
            m = self.current or next(iter(self.models.values()))     # letterboxed into a shape that works
        if m is None:
            with self.lock:
                m = self.models.get(key)
                if m is None:
                    self.building = True
                    try:
                        path = export_onnx(self.cfg.yolo_model, *key)
                        m = Model(path, self.cfg.dev_person, (1, 3, key[1], key[0]), batch_outputs=False,
                                  name=path.stem)
                        out = m.image(np.full((key[1], key[0], 3), 114, np.uint8), 0.0, 1 / 255.0)
                        if len(out) != 1 or out[0].reshape(-1).size % 57 or out[0].reshape(-1, 57).shape[0] > 1000:
                            raise RuntimeError(f"unexpected YOLO output {[o.shape for o in out]} (not end-to-end pose)")
                        self.models[key] = m
                    except Exception as e:
                        if not self.models:
                            raise                 # nothing to fall back on: the caller uses the other runtime
                        # tried once per shape; the frame is letterboxed into an existing model instead
                        log.warning("no person model for %dx%d input (%s); using %s", key[0], key[1],
                                    str(e).splitlines()[0][:160], (self.current or next(iter(self.models.values()))).label)
                        self.failed.add(key)
                        m = self.current or next(iter(self.models.values()))
                    finally:
                        self.building = False
        self.current = m
        return m

    def reset(self):
        """Start tracking from scratch on the next frame (new camera / scene)."""
        self._reset = True

    def detect(self, frame: np.ndarray):
        """Untracked detections: (boxes Nx4, scores N, keypoints Nx17x3) in frame pixels."""
        H, W = frame.shape[:2]
        m = self.get(W, H)
        h, w = m.shape[2], m.shape[3]
        gain = min(h / H, w / W)                                   # Ultralytics LetterBox, centred
        nw, nh = max(round(W * gain), 1), max(round(H * gain), 1)
        px, py = round((w - nw) / 2 - 0.1), round((h - nh) / 2 - 0.1)
        geom = (w, h, nw, nh, px, py)
        if geom != self._geom:
            self._canvas = np.full((h, w, 3), 114, np.uint8)
            self._geom = geom
        self._canvas[py:py + nh, px:px + nw] = frame if (nw, nh) == (W, H) else \
            cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        out = m.image(self._canvas, 0.0, 1 / 255.0)[0].reshape(-1, 57)
        d = out[(out[:, 4] >= self.cfg.person_conf) & (out[:, 5] == 0)]
        gx, gy = nw / W, nh / H
        boxes = (d[:, :4] - np.float32([px, py, px, py])) / np.float32([gx, gy, gx, gy])
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
        kps = d[:, 6:].reshape(-1, 17, 3).copy()
        kps[..., 0] = (kps[..., 0] - px) / gx
        kps[..., 1] = (kps[..., 1] - py) / gy
        return boxes.astype(np.float32), d[:, 4].astype(np.float32), kps.astype(np.float32)

    def __call__(self, frame: np.ndarray) -> list[PersonDet]:
        from ultralytics.engine.results import Boxes
        if self._reset:
            self._reset = False
            self.tracker = self._tcls(args=self._targs)
        boxes, scores, kps = self.detect(frame)
        H, W = frame.shape[:2]
        dets = Boxes(np.concatenate([boxes, scores[:, None], np.zeros((len(boxes), 1), np.float32)], 1), (H, W))
        tracks = self.tracker.update(dets, frame)
        if len(tracks) == 0:
            return []
        return [PersonDet(int(t[4]), t[:4].astype(np.float32), float(t[5]), kps[int(t[-1])]) for t in tracks]

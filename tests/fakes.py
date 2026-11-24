"""Shared CPU-only test doubles for the extension tests (no test_* names here).

    mk_view(...)        an identity.View built positionally (person / face, standing | sitting | lying pose)
    pose(kind, ...)     a 17x3 COCO keypoint array (left keypoints on the image right, as for a person facing us)
    mk_res(...)         a FrameResult-like SimpleNamespace
    FakeCam, FakeEngine (with or without next_result), FakeThread
    Collect             an Emitter recording Events
    ManualClock         a settable clock: clock(), clock.advance(dt)
    textured(seed, wh)  a deterministic textured BGR image (corners for ORB)
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from faceengine.events.model import Event  # noqa: E402

# ---------------------------------------------------------------------------------------------- poses
# COCO order: 0 nose, 1/2 eyes, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees,
# 15/16 ankles (odd = the person's left = the image right for someone facing the camera).
# Offsets in units of the standing height, relative to the hip midpoint (y down).
_STANDING = np.array([
    [0.00, -0.45], [0.02, -0.47], [-0.02, -0.47], [0.045, -0.46], [-0.045, -0.46],
    [0.11, -0.34], [-0.11, -0.34], [0.14, -0.19], [-0.14, -0.19], [0.15, -0.06], [-0.15, -0.06],
    [0.07, 0.00], [-0.07, 0.00], [0.07, 0.22], [-0.07, 0.22], [0.07, 0.44], [-0.07, 0.44]], np.float32)
# seated, thighs pointing to the image right (knee angle ~95 deg, knees barely below the hips)
_SITTING = _STANDING.copy()
_SITTING[11:13, 0] = (0.03, -0.03)
_SITTING[13:15] = ((0.21, 0.02), (0.17, 0.02))
_SITTING[15:17] = ((0.21, 0.25), (0.17, 0.25))


def _lying() -> np.ndarray:
    # the standing pose turned 90 deg: head to the image left, feet to the right, torso horizontal
    p = _STANDING.copy()
    return np.stack([p[:, 1], p[:, 0]], axis=1)


_LYING = _lying()
_KINDS = {"standing": _STANDING, "sitting": _SITTING, "lying": _LYING}


def pose(kind: str = "standing", x: float = 200.0, y: float = 600.0, scale: float = 600.0,
         conf: float = 0.9) -> np.ndarray:
    """17x3 (x, y, conf) px keypoints with the hip midpoint at (x, y); `scale` = standing height in px."""
    off = _KINDS[kind]
    out = np.empty((17, 3), np.float32)
    out[:, 0] = x + off[:, 0] * scale
    out[:, 1] = y + off[:, 1] * scale
    out[:, 2] = conf
    return out


def _box_of(kps: np.ndarray, scale: float) -> np.ndarray:
    m = 0.06 * scale
    v = kps[kps[:, 2] > 0.1]
    x1, y1 = v[:, 0].min() - m, v[:, 1].min() - 1.4 * m       # the head top is above the eyes
    x2, y2 = v[:, 0].max() + m, v[:, 1].max() + 0.5 * m
    return np.array([x1, y1, x2, y2], np.float32)


def mk_face(cx: float, top: float, w: float, pitch: float = 0.0, yaw: float = 0.0, score: float = 0.9):
    """A faces.Face with a box of width `w` whose top edge is at `top`."""
    from faceengine.faces import Face
    h = 1.25 * w
    box = np.array([cx - w / 2, top, cx + w / 2, top + h], np.float32)
    kps = np.array([[cx - 0.2 * w, top + 0.40 * h], [cx + 0.2 * w, top + 0.40 * h], [cx, top + 0.58 * h],
                    [cx - 0.16 * w, top + 0.76 * h], [cx + 0.16 * w, top + 0.76 * h]], np.float32)
    return Face(box=box, kps=kps, score=score, quality=0.8, yaw=yaw, pitch=pitch)


def mk_view(key: int, ident: int | None = None, anon: int | None = None, x: float = 200.0, kind: str = "person",
            pose="standing", face=None, pitch: float = 0.0, contact: bool = False, unnamed: bool = False,
            label: str | None = None, y: float = 600.0, scale: float = 600.0, face_own: bool = True,
            conf: float = 0.9):
    """identity.View(key, kind, box, pose, face, label, identity, conf, source, color_key, detail, unnamed,
    contact, face_own), built positionally. color_key = ident, else -anon (anon defaults to the key).

    pose: "standing" | "sitting" | "lying" | a 17x3 array | None. face: None, True (a Face at the head, with
    `pitch`) or a Face. kind="face": a face-only view (no pose, the box is the face box at x, y).
    Label: "Alice" for an identity ("Person <id>" when unnamed), else "Unknown #<anon>"."""
    from faceengine.identity import View
    if ident is None and anon is None:
        anon = abs(int(key)) or 1
    color_key = ident if ident is not None else -int(anon)
    if label is None:
        label = (f"Person {ident}" if unnamed else "Alice") if ident is not None else f"Unknown #{anon}"
    fw = 0.09 * scale
    if kind == "face":
        f = face if face is not None and face is not True else mk_face(x, y, fw, pitch=pitch)
        box, kps = f.box.copy(), None
    else:
        if isinstance(pose, str):
            kps = globals()["pose"](pose, x, y, scale)
        elif pose is None:
            kps = None
        else:
            kps = np.asarray(pose, np.float32)
        if kps is not None:
            box = _box_of(kps, scale)
        else:
            box = np.array([x - 0.15 * scale, y - 0.55 * scale, x + 0.15 * scale, y + 0.48 * scale], np.float32)
        if face is True:
            if kps is not None:
                nose = kps[0]
                f = mk_face(float(nose[0]), float(nose[1] - 0.06 * scale), fw, pitch=pitch)
            else:
                f = mk_face(x, float(box[1] + 0.02 * scale), fw, pitch=pitch)
        else:
            f = face
    source = "face" if ident is not None else None
    return View(key, kind, box, kps, f, label, ident, conf, source, color_key, "", unnamed, contact, face_own)


def mk_res(ts: float, views: list, idx: int = 0, src=None, analysed: bool = True, wh=(1920, 1080), frame=None):
    """A FrameResult-like namespace (frame is a lazily zeroed BGR image unless given)."""
    w, h = wh
    if frame is None:
        frame = np.zeros((h, w, 3), np.uint8)
    return SimpleNamespace(frame=frame, idx=idx, ts=ts, views=list(views), timings={}, src=src, analysed=analysed)


# ---------------------------------------------------------------------------------------------- clocks / emitters
class ManualClock:
    """clock() returns the current time; advance(dt) / set(t) move it."""

    def __init__(self, t: float = 1000.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def time(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += float(dt)
        return self.t

    def set(self, t: float) -> float:
        self.t = float(t)
        return self.t


class Collect:
    """An Emitter that records Events. Usable as `emit=collect` or `emit=collect.emit`."""

    def __init__(self, **defaults):
        self.events: list[Event] = []
        self.defaults = defaults
        self.lock = threading.Lock()

    def emit(self, type: str, **fields) -> None:
        ev = Event(type, **{**self.defaults, **fields})
        with self.lock:
            self.events.append(ev)

    __call__ = emit

    def publish(self, ev: Event) -> None:
        with self.lock:
            self.events.append(ev)

    def types(self) -> list[str]:
        return [e.type for e in self.events]

    def of(self, *types: str) -> list[Event]:
        return [e for e in self.events if e.type in types]

    def last(self, type: str | None = None) -> Event | None:
        evs = self.events if type is None else self.of(type)
        return evs[-1] if evs else None

    def clear(self) -> None:
        with self.lock:
            self.events.clear()

    def __len__(self) -> int:
        return len(self.events)


# ---------------------------------------------------------------------------------------------- camera / engine
class FakeCam:
    """Camera stand-in with the attributes the extensions read, and a Camera.health()-shaped dict."""

    def __init__(self, is_file: bool = False, paused: bool = False, warming: bool = False, mirror: bool = False,
                 name: str = "Camera 0", source: str = "0", wh=(1920, 1080), fps: float = 30.0):
        self.is_file, self.paused, self.warming, self.mirror = is_file, paused, warming, mirror
        self.name, self.source = name, source
        self.width, self.height = wh
        self.fps = fps
        self.eof = False
        self.pos = 0.0
        self.stalled = False
        self.stall_since: float | None = None
        self.reconnects = self.reconnect_failures = self.stalls = 0
        self.last_error = ""
        self.frames_total = 0
        self.last_frame_wall = time.time()
        self.last_frame_mono = time.perf_counter()
        self.running = True

    @property
    def kind(self) -> str:
        if self.is_file:
            return "file"
        return "local" if str(self.source).isdigit() else "stream"

    def health(self) -> dict:
        now = time.time()
        return dict(name=self.name, kind=self.kind, fps=self.fps, width=self.width, height=self.height,
                    stalled=self.stalled, stall_s=(now - self.stall_since) if self.stall_since else 0.0,
                    reconnects=self.reconnects, reconnect_failures=self.reconnect_failures, stalls=self.stalls,
                    last_error=self.last_error, frames_total=self.frames_total,
                    frame_age_s=now - self.last_frame_wall, paused=self.paused, warming=self.warming,
                    eof=self.eof, mirror=self.mirror)

    def stop(self) -> None:
        self.running = False


class FakeThread:
    def __init__(self, name: str, alive: bool = True):
        self.name, self.alive = name, alive

    def is_alive(self) -> bool:
        return self.alive


class FakeIds(SimpleNamespace):
    """IdentityManager stand-in. `_event` and `identity_removed` are CLASS methods, so a tap that sets an
    instance attribute shadows them and `del ids._event` restores them, exactly as with the real class."""

    def __init__(self, **kw):
        super().__init__(gen=0, events=deque(maxlen=6), notes=[], removed=[], lock=threading.RLock(),
                         session=time.strftime("%Y%m%d%H%M%S"), **kw)

    def _event(self, msg: str):
        self.notes.append(msg)
        self.events.append((time.time(), msg))

    def identity_removed(self, ident, into=None):
        self.removed.append((ident, into))
        return True


class FakeEngine:
    """Engine stand-in: result slot + condition, camera, clock, timer, ids/clusterer/gallery.
    FakeEngine(cam, next_result=False) has no next_result (the feed's getattr fallback path)."""

    def __init__(self, cam: FakeCam | None = None, clock=None, next_result: bool = True):
        self.camera = cam if cam is not None else FakeCam()
        self.result = None
        self.result_cond = threading.Condition()
        self.running = True
        self._clock = clock if clock is not None else time.perf_counter
        self.timer = SimpleNamespace(v={"frame": 30.0})
        self.fps_det = 25.0
        self.devices: dict[str, str] = {}
        self.threads = [FakeThread("detect"), FakeThread("recog"), FakeThread("reid")]
        self.ids = FakeIds()
        ids = self.ids
        self.clusterer = SimpleNamespace(on_event=ids._event,
                                         on_merge=lambda src, dst: ids.identity_removed(src, into=dst))
        self.gallery = SimpleNamespace(names={}, auto={})
        self.cfg = None
        self.published = 0
        if not next_result:
            self.__class__ = FakeEngineNoNext

    def clock(self) -> float:
        return self._clock()

    def publish(self, res):
        """Set the result slot (res.src defaults to the current camera) and wake waiters."""
        if getattr(res, "src", None) is None:
            res.src = self.camera
        with self.result_cond:
            self.result = res
            self.published += 1
            self.result_cond.notify_all()
        return res

    def next_result(self, prev, timeout: float = 0.5):
        with self.result_cond:
            self.result_cond.wait_for(lambda: self.result is not prev or not self.running, timeout)
            r = self.result
            return r if r is not prev else None

    def switch(self, cam: FakeCam) -> None:
        """A source switch: new camera, identity generation bump."""
        self.camera = cam
        self.ids.gen += 1

    def stop(self) -> None:
        self.running = False
        with self.result_cond:
            self.result_cond.notify_all()


class FakeEngineNoNext(FakeEngine):
    @property
    def next_result(self):
        raise AttributeError("next_result")


# ---------------------------------------------------------------------------------------------- images
def textured(seed: int = 0, wh=(640, 360)) -> np.ndarray:
    """Deterministic textured BGR uint8 image: blocky noise at three scales (many stable corners for ORB)."""
    w, h = wh
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for block, amp in ((32, 0.5), (8, 0.35), (2, 0.15)):
        gh, gw = -(-h // block), -(-w // block)
        g = rng.random((gh, gw, 3), dtype=np.float32)
        img += amp * np.repeat(np.repeat(g, block, axis=0), block, axis=1)[:h, :w]
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)

"""WP1: source health (reconnect policy, stalls, masking), engine hooks (next_result, stop wake-up, detect-loop
guard, FrameResult.analysed) and the shared logging setup. CPU only; no real camera or stream is opened (scripted
fake captures stand in for them).

    python tests/test_camera_health.py
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from faceengine import camera as camera_mod  # noqa: E402
from faceengine.camera import Camera, ReconnectPolicy  # noqa: E402
from faceengine.config import Config  # noqa: E402
from faceengine.engine import Engine, FrameResult  # noqa: E402
from faceengine.logsetup import setup_logging  # noqa: E402

SRC = "rtsp://u:p@h/x"
SECRET = "u:p@"
FRAME = np.zeros((48, 64, 3), np.uint8)
HEALTH_KEYS = {"name", "kind", "fps", "width", "height", "stalled", "stall_s", "reconnects", "reconnect_failures",
               "stalls", "last_error", "frames_total", "frame_age_s", "paused", "warming", "eof", "mirror"}


# ------------------------------------------------------------------------------------------------ fakes
class FakeCap:
    """A scripted cv2.VideoCapture: `frames` good reads (None = endless), then failed reads."""

    def __init__(self, frames: int | None = None, delay: float = 0.003):
        self.left, self.delay, self.released = frames, delay, False

    def read(self):
        time.sleep(self.delay)
        if self.released:
            return False, None
        if self.left is None:
            return True, FRAME.copy()
        if self.left > 0:
            self.left -= 1
            return True, FRAME.copy()
        return False, None

    def get(self, prop):
        return 0.0

    def set(self, prop, value):
        return True

    def isOpened(self):
        return True

    def release(self):
        self.released = True


class FlakyCamera(Camera):
    """Camera whose `_open` hands out scripted fake captures; once the script is used up every open fails with
    an UNMASKED message (as a cv2 / FFmpeg error could carry the URL)."""

    def __init__(self, source, script, **kw):
        self.fake_script = list(script)
        self.opens = 0
        super().__init__(source, **kw)

    def _open(self):
        self.opens += 1
        item = self.fake_script.pop(0) if self.fake_script else RuntimeError(f"could not open source {self.source}")
        if isinstance(item, Exception):
            raise item
        return item


def wait_until(pred, timeout=3.0, step=0.01) -> bool:
    t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


def stop(cam):
    cam.stop()
    cam.join(timeout=2)


# ------------------------------------------------------------------------------------------------ ReconnectPolicy
def test_reconnect_policy_table():
    p = ReconnectPolicy(2.0, 30.0)
    assert not p.should_reconnect(101.9, 100.0), "no reconnect before after_s without frames"
    assert p.should_reconnect(102.0, 100.0)
    waits = [p.on_result(False, 102.0 + k) for k in range(7)]
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0], waits
    now = 200.0
    p.on_result(False, now)
    assert not p.should_reconnect(now + 29.0, 100.0), "a failed reopen waits out its backoff"
    assert p.should_reconnect(now + 30.0, 100.0)
    p.on_frame(now)
    assert p.backoff == 1.0 and p.next_try == 0.0, "a frame resets the backoff"
    assert p.on_result(False, now) == 1.0
    # a successful reopen waits after_s for frames before trying again, and resets the backoff
    assert p.on_result(True, 300.0) == 0.0 and p.backoff == 1.0
    assert not p.should_reconnect(301.0, 100.0) and p.should_reconnect(302.0, 100.0)
    q = ReconnectPolicy(0.5, 0.75)
    assert q.on_result(False, 0.0) == 0.75, "the cap bounds the very first wait too"
    # floors: 0 / negative settings must not make a tight open loop
    for after, mx in ((0.0, 0.0), (-5.0, -1.0), (0.1, 0.1)):
        z = ReconnectPolicy(after, mx)
        assert z.after_s == ReconnectPolicy.MIN_AFTER_S and z.max_s == ReconnectPolicy.MIN_WAIT_S, (after, mx)
        waits = [z.on_result(False, 10.0 + k) for k in range(4)]
        assert all(w >= ReconnectPolicy.MIN_WAIT_S for w in waits), waits
        assert not z.should_reconnect(10.2, 10.0), "a stall needs at least MIN_AFTER_S without frames"
        assert z.on_result(True, 20.0) == 0.0 and not z.should_reconnect(20.3, 0.0), \
            "a good reopen waits MIN_AFTER_S for frames before the next try"


def test_zero_reconnect_settings_do_not_spin():
    class NoFrames(FakeCap):
        def __init__(self):
            super().__init__(0, delay=0.001)

    class Many(list):                                                # an endless supply of opens with no frames
        def pop(self, i=-1):
            return NoFrames()

        def __bool__(self):
            return True
    cam = FlakyCamera(SRC, [FakeCap(1)], reconnect_after_s=0.0, reconnect_max_s=0.0)
    cam.fake_script = Many()
    cam.start()
    try:
        time.sleep(2.0)
        assert cam.opens <= 6, f"opens that deliver no frames are paced ({cam.opens} in 2 s)"
        assert cam.reconnects >= 2 and cam.stalls == 1, cam.health()
    finally:
        stop(cam)
    cam = FlakyCamera(SRC, [FakeCap(1)], reconnect_after_s=0.0, reconnect_max_s=0.0)   # every reopen fails
    cam.start()
    try:
        time.sleep(2.0)
        assert 2 <= cam.reconnect_failures <= 6, f"failed reopens are paced ({cam.reconnect_failures} in 2 s)"
    finally:
        stop(cam)


# ------------------------------------------------------------------------------------------------ Camera health
def test_name_and_health_are_masked():
    cam = FlakyCamera(SRC, [FakeCap(None)])
    try:
        assert cam.name == "rtsp://***@h/x", cam.name
        assert cam.source == SRC, "the source itself is kept (it is needed to reopen)"
        h = cam.health()
        assert set(h) == HEALTH_KEYS, set(h) ^ HEALTH_KEYS
        assert h["kind"] == "stream" and h["name"] == cam.name and SECRET not in repr(h)
        assert h["width"] == 64 and h["height"] == 48 and not h["stalled"] and h["stall_s"] == 0.0
    finally:
        cam.cap.release()


def test_stall_then_reconnect_recovers():
    cam = FlakyCamera(SRC, [FakeCap(5), FakeCap(None)], reconnect_after_s=0.3, reconnect_max_s=2.0)
    cam.start()
    try:
        assert wait_until(lambda: cam.stalls == 1, 3.0), "the stall is detected"
        assert wait_until(lambda: cam.reconnects == 1 and not cam.stalled, 3.0), cam.health()
        n0 = cam.frames_total
        assert wait_until(lambda: cam.frames_total > n0 + 5, 2.0), "frames flow again after the reopen"
        h = cam.health()
        assert h["stalls"] == 1 and h["reconnects"] == 1 and h["reconnect_failures"] == 0, h
        assert h["last_error"] == "" and h["stall_s"] == 0.0 and cam.stall_since is None
        assert h["frame_age_s"] < 0.5
        assert cam.opens == 2
    finally:
        stop(cam)


def test_long_stall_decays_fps_counts_once_and_masks_errors():
    cam = FlakyCamera(SRC, [FakeCap(400, delay=0.004)], reconnect_after_s=0.2, reconnect_max_s=0.3)
    cam.start()
    try:
        assert wait_until(lambda: cam.fps > 0, 4.0), "fps is measured while frames flow"
        assert wait_until(lambda: cam.stalled, 4.0), "then the source stalls"
        time.sleep(1.4)
        h = cam.health()
        assert h["fps"] == 0.0, f"a stalled source must not report a stale fps ({h['fps']})"
        assert h["stalled"] and h["stalls"] == 1, f"one stall however many failed reopens ({h['stalls']})"
        assert h["reconnect_failures"] >= 2 and h["reconnects"] == 0, h
        assert h["stall_s"] > 1.0, h["stall_s"]
        assert SECRET not in h["last_error"] and "***@h" in h["last_error"], h["last_error"]
        assert h["frame_age_s"] > 1.0
    finally:
        stop(cam)


def test_stop_interrupts_a_long_backoff():
    cam = FlakyCamera(SRC, [FakeCap(1)], reconnect_after_s=0.4, reconnect_max_s=60.0)
    cam.start()
    try:
        assert wait_until(lambda: cam.frames_total == 1, 2.0)    # (a frame resets the backoff: set it after)
        assert cam.reconnect_failures == 0
        cam.reconnect_policy.backoff = 30.0                     # the next failed reopen waits 30 s
        assert wait_until(lambda: cam.reconnect_failures == 1, 3.0), "a reopen failed and the backoff began"
        time.sleep(0.3)
        assert cam.reconnect_failures == 1 and cam.reconnect_policy.next_try - time.perf_counter() > 25, \
            "it is waiting out the 30 s backoff"
        t0 = time.perf_counter()
        cam.stop()
        cam.join(timeout=2.0)
        dt = time.perf_counter() - t0
        assert not cam.is_alive() and dt < 0.5, f"stop() must cut the backoff short ({dt:.2f} s)"
    finally:
        stop(cam)


def test_a_raising_read_is_a_failed_read():
    class Boom(FakeCap):
        """One good frame (the constructor's), then every read raises."""

        def read(self):
            if self.left:
                return super().read()
            time.sleep(self.delay)
            raise cv2.error(f"read failed on {SRC}")

    cam = FlakyCamera(SRC, [Boom(1), FakeCap(None)], reconnect_after_s=0.2)
    cam.start()
    try:
        assert wait_until(lambda: cam.reconnects == 1 and not cam.stalled, 3.0), cam.health()
        assert cam.is_alive(), "the grab thread survives a raising read"
        assert cam.stalls == 1 and cam.last_error == ""
    finally:
        stop(cam)


def test_an_unprocessable_frame_is_a_failed_read():
    class Empty(FakeCap):
        """One good frame (the constructor's), then ok=True with an empty frame, forever."""

        def read(self):
            if self.left:
                return super().read()
            time.sleep(self.delay)
            return True, np.zeros((0, 0, 3), np.uint8)

    # jpeg=40: _post re-encodes, which raises on an empty frame - it must not end the grab thread
    cam = FlakyCamera(SRC + "|sim=jpeg=40", [Empty(1), FakeCap(None)], reconnect_after_s=0.5)
    cam.start()
    try:
        assert wait_until(lambda: cam.reconnects == 1 and not cam.stalled, 3.0), cam.health()
        assert cam.is_alive() and cam.stalls == 1 and cam.opens == 2
        n0 = cam.frames_total
        assert wait_until(lambda: cam.frames_total > n0 + 5, 2.0), "frames flow from the reopened capture"
    finally:
        stop(cam)

    def bad_post(fr):
        raise cv2.error(f"post-processing failed on {SRC}")
    cam = FlakyCamera(SRC, [FakeCap(None)], reconnect_after_s=0.5)
    cam._post = bad_post                                             # (set after the constructor's first frame)
    cam.start()
    try:
        assert wait_until(lambda: cam.stalls == 1 and cam.reconnect_failures >= 1, 3.0), cam.health()
        assert cam.is_alive(), "a raising _post is a failed read, not the end of the thread"
        assert SECRET not in cam.health()["last_error"]
    finally:
        stop(cam)


def test_a_transient_read_error_clears_when_frames_flow():
    class Hiccup(FakeCap):
        """Endless frames, except that the 3rd read raises once."""
        n = 0

        def read(self):
            self.n += 1
            if self.n == 3:
                raise cv2.error(f"transient decode error on {SRC}")
            return super().read()

    cam = FlakyCamera(SRC, [Hiccup(None)], reconnect_after_s=2.0)
    cam.start()
    try:
        assert wait_until(lambda: cam.frames_total > 20, 2.0)
        h = cam.health()
        assert h["last_error"] == "" and not h["stalled"] and h["stalls"] == 0 and h["reconnects"] == 0, h
    finally:
        stop(cam)


def _fake_videocapture(record, accept_params=True):
    class VC:
        def __init__(self, *a):
            if len(a) > 2 and not accept_params:
                raise TypeError("no params constructor")
            record.append(a)
            self.cap = FakeCap(None)

        def __getattr__(self, k):
            return getattr(self.cap, k)
    return VC


def test_stream_open_passes_timeouts_and_expands_placeholders():
    tmpl = "rtsp://${FE_TEST_USER}:${FE_TEST_PASS}@h/x"
    os.environ["FE_TEST_USER"], os.environ["FE_TEST_PASS"] = "u", "p"
    real = cv2.VideoCapture
    try:
        rec: list = []
        camera_mod.cv2.VideoCapture = _fake_videocapture(rec)
        cam = Camera(tmpl, open_timeout_ms=8000, read_timeout_ms=5000)
        url, api, params = rec[0]
        assert url == SRC and api == cv2.CAP_FFMPEG, "${VAR} is expanded for the capture only"
        assert params == [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000], params
        assert cam.source == tmpl and cam.name == tmpl and "p@" not in cam.name, "the template is what is kept"
        cam.cap.release()

        rec.clear()
        camera_mod.cv2.VideoCapture = _fake_videocapture(rec, accept_params=False)
        cam = Camera(SRC, open_timeout_ms=8000, read_timeout_ms=5000)
        assert rec == [(SRC, cv2.CAP_FFMPEG)], "an OpenCV without the params constructor falls back"
        cam.cap.release()

        rec.clear()
        camera_mod.cv2.VideoCapture = _fake_videocapture(rec)
        cam = Camera(SRC)
        assert rec == [(SRC, cv2.CAP_FFMPEG)], "no timeouts: the plain constructor, as before"
        cam.cap.release()
    finally:
        camera_mod.cv2.VideoCapture = real
        os.environ.pop("FE_TEST_USER", None)
        os.environ.pop("FE_TEST_PASS", None)


def test_unopenable_stream_error_is_masked():
    real = cv2.VideoCapture

    class Closed(FakeCap):
        def isOpened(self):
            return False
    try:
        camera_mod.cv2.VideoCapture = lambda *a: Closed()
        try:
            Camera(SRC, open_timeout_ms=100)
        except RuntimeError as e:
            assert SECRET not in str(e) and "***@h" in str(e), str(e)
        else:
            raise AssertionError("expected an error")
    finally:
        camera_mod.cv2.VideoCapture = real


def test_file_health_counts_frames():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "c.avi")
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
        for i in range(30):
            w.write(np.full((48, 64, 3), 4 * i, np.uint8))
        w.release()
        cam = Camera(path, hold_at_end=True)
        cam.start()
        try:
            assert wait_until(lambda: cam.frames_total >= 5, 3.0)
            h = cam.health()
            assert h["kind"] == "file" and h["name"] == "c.avi" and h["frame_age_s"] < 0.5, h
            assert wait_until(lambda: cam.eof, 3.0)
            assert cam.health()["eof"] and not cam.health()["stalled"]
        finally:
            stop(cam)


# ------------------------------------------------------------------------------------------------ Engine hooks
def bare_engine():
    """An Engine without models: just the result slot and what stop() touches."""
    eng = Engine.__new__(Engine)
    eng.result = None
    eng.result_cond = threading.Condition()
    eng.running = True
    noop = SimpleNamespace(stop=lambda: None)
    eng.clusterer, eng.curator, eng.camera = noop, noop, noop
    eng.threads = []
    eng.gallery = SimpleNamespace(flush_stats=lambda: None)
    return eng


def test_body_detector_live_switch_keeps_tracker():
    """Settings -> Body detector: the new model is built in the background and installed between frames with the
    old tracker (same track ids); a failed build leaves the old one running; a change mid-build builds the newest."""
    import faceengine.engine as engine_mod
    from faceengine.config import Config

    built = []
    gate = threading.Event()

    class FakeTracker:
        def __init__(self, cfg, w, h):
            gate.wait(2)
            if cfg.yolo_model == "broken-pose":
                raise RuntimeError("no such model\nmore")
            built.append((cfg.yolo_model, cfg.yolo_imgsz, w, h))
            self.cfg, self.tracker, self._tcls = cfg, object(), object
            self.device_name = f"trt:0 {cfg.yolo_model}"

    eng = bare_engine()
    eng.cfg = Config()
    eng.cfg.yolo_model, eng.cfg.yolo_imgsz = "m-pose", 640
    eng.camera = SimpleNamespace(width=1920, height=1080, stop=lambda: None)
    old = FakeTracker.__new__(FakeTracker)
    old.cfg, old.tracker, old._tcls, old.device_name = eng.cfg, object(), object, "trt:0 m"
    eng.person, eng.person_model, eng.devices = old, ("m-pose", 640), {"person": "trt:0 m"}
    eng._person_next, eng._person_lock = None, threading.Lock()
    eng.person_swap = dict(state="", model="", msg="")
    real = engine_mod.PersonTracker
    engine_mod.PersonTracker = FakeTracker
    try:
        eng.cfg.yolo_model = "l-pose"                    # Bridge.setSetting saves first, then switches
        eng.set_person_model("l-pose", 640)
        assert eng.person_swap["state"] == "building"
        assert old.cfg is not eng.cfg and old.cfg.yolo_model == "m-pose"    # the running one is pinned
        eng.set_person_model("x-pose", 640)              # changed again mid-build: only the newest is installed
        gate.set()
        deadline = time.time() + 3
        while eng._person_next is None and time.time() < deadline:
            time.sleep(0.01)
        eng._maybe_swap_person()
        assert eng.person_model == ("x-pose", 640) and eng.person.tracker is old.tracker
        assert eng.devices["person"] == "trt:0 x-pose" and eng.person_swap["state"] == "ok"
        assert built[-1] == ("x-pose", 640, 1920, 1080)
        eng.set_person_model("x-pose", 640)              # already running: nothing to do
        assert eng._person_next is None and eng.person_swap["state"] == ""
        cur = eng.person
        eng.set_person_model("broken-pose", 640)
        deadline = time.time() + 3
        while eng.person_swap["state"] == "building" and time.time() < deadline:
            time.sleep(0.01)
        eng._maybe_swap_person()
        assert eng.person is cur and eng.person_swap["state"] == "error" and "no such model" in eng.person_swap["msg"]
    finally:
        engine_mod.PersonTracker = real
        gate.set()


def test_frame_result_analysed_default_and_positional():
    r = FrameResult(FRAME, 3, 1.5, [], {"frame": 1.0}, None)
    assert r.analysed is True and r.idx == 3 and r.timings == {"frame": 1.0}
    assert FrameResult(FRAME, 0, 0.0, []).analysed is True
    assert FrameResult(FRAME, 0, 0.0, [], {}, None, False).analysed is False
    assert FrameResult(FRAME, 0, 0.0, [], analysed=False).analysed is False


def test_next_result_identity_timeout_and_stop():
    eng = bare_engine()
    r1 = FrameResult(FRAME, 0, 0.0, [], analysed=False)              # a preview ...
    eng._publish_result(r1)
    assert eng.next_result(None, 0.1) is r1
    t0 = time.perf_counter()
    assert eng.next_result(r1, 0.15) is None, "nothing new: None on timeout"
    assert time.perf_counter() - t0 >= 0.12
    r2 = FrameResult(FRAME, 0, 0.0, [])                              # ... and its analysed version, same idx
    threading.Timer(0.05, eng._publish_result, (r2,)).start()
    t0 = time.perf_counter()
    got = eng.next_result(r1, 2.0)
    assert got is r2 and got.idx == r1.idx and time.perf_counter() - t0 < 1.0
    r3 = FrameResult(FRAME, 0, 5.0, [])                              # idx restarting at 0 on a new source
    eng._publish_result(r3)
    assert eng.next_result(r2, 0.1) is r3

    out = {}

    def waiter(key, fn):
        t = time.perf_counter()
        out[key] = (fn(), time.perf_counter() - t)
    ths = [threading.Thread(target=waiter, args=("next", lambda: eng.next_result(r3, 5.0))),
           threading.Thread(target=waiter, args=("latest", lambda: eng.latest(99, 5.0)))]
    for t in ths:
        t.start()
    time.sleep(0.1)
    eng.stop()
    for t in ths:
        t.join(2.0)
    assert out["next"][0] is None and out["next"][1] < 0.5, out
    assert out["latest"][0] is r3 and out["latest"][1] < 0.5, out


def test_detect_loop_survives_read_and_switch_errors():
    eng = bare_engine()
    eng.stop_at_eof, eng.ended = True, False

    def bad_reset():
        raise RuntimeError("tracker reset failed")
    eng.person = SimpleNamespace(reset=bad_reset)
    eng.ids = SimpleNamespace(reset_tracks=lambda: None, enter_scene=lambda k: None)
    eng.curator = SimpleNamespace(new_camera=lambda: None, stop=lambda: None)
    cam_b = SimpleNamespace(source="1", eof=True, warming=False, is_file=False,
                            read=lambda *a, **k: None)
    calls = []

    def read_a(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError(f"capture broke on {SRC}")
        eng.camera = cam_b                                           # a switch happens meanwhile
        return None
    cam_a = SimpleNamespace(source="0", eof=False, warming=False, is_file=False, read=read_a)
    eng.camera = cam_a
    lg = logging.getLogger("faceengine.engine")
    was = lg.disabled
    lg.disabled = True                                               # (the two logged tracebacks are expected)
    try:
        th = threading.Thread(target=eng._detect_loop, daemon=True)
        th.start()
        th.join(3.0)
    finally:
        lg.disabled = was
    assert not th.is_alive(), "the loop went on past both errors and ended at the new source's EOF"
    assert len(calls) == 2 and eng.ended and not eng.running


# ------------------------------------------------------------------------------------------------ logging
def _remove_ours():
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_fe", False):
            root.removeHandler(h)
            h.close()


def test_setup_logging_is_idempotent_and_redacts():
    root = logging.getLogger()
    level0 = root.level
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "sub" / "fe.log"
        cfg = Config()
        try:
            setup_logging(cfg, log_file=f)
            cfg.log_level = "warning"
            setup_logging(cfg, log_file=f)
            ours = [h for h in root.handlers if getattr(h, "_fe", False)]
            files = [h for h in ours if isinstance(h, logging.FileHandler)]
            assert len(files) == 1 and len(ours) <= 2, ours
            assert root.level == logging.WARNING
            setup_logging(cfg, log_file=f, level="DEBUG")
            assert root.level == logging.DEBUG and logging.getLogger("ultralytics").level == logging.ERROR
            lg = logging.getLogger("faceengine.test")
            stream = [h for h in root.handlers if getattr(h, "_fe", False) and not isinstance(h, logging.FileHandler)]
            for h in stream:
                h.setLevel(logging.CRITICAL)                          # keep the expected traceback off the console
            lg.warning("opening %s", SRC)
            try:
                raise RuntimeError(f"could not open source {SRC}")
            except RuntimeError:
                lg.exception("failed")
        finally:
            _remove_ours()
            root.setLevel(level0)
        text = f.read_text(encoding="utf-8")
        assert "opening rtsp://***@h/x" in text and "Traceback" in text, text
        assert SECRET not in text, text


def test_shared_log_file_rollover_never_drops_records():
    from faceengine.logsetup import SharedRotatingFileHandler
    errors = []

    class Counting(SharedRotatingFileHandler):
        def handleError(self, record):
            errors.append(record)

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "fe.log"
        a = Counting(f, maxBytes=500, backupCount=2, encoding="utf-8", retry_s=0.0)
        b = Counting(f, maxBytes=500, backupCount=2, encoding="utf-8", retry_s=0.0)  # (as another process would)
        for h in (a, b):
            h.setFormatter(logging.Formatter("%(message)s"))
        lines = [f"line {i:04d} " + "x" * 40 for i in range(200)]
        for i, s in enumerate(lines):
            (a if i % 2 else b).handle(logging.makeLogRecord({"msg": s, "levelno": logging.INFO}))
        if os.name == "nt":
            assert a.rollover_failures + b.rollover_failures > 0, "the shared file could not be renamed"
        b.close()
        a.handle(logging.makeLogRecord({"msg": "after", "levelno": logging.INFO}))   # alone again: it rotates
        a.close()
        text = "".join(p.read_text(encoding="utf-8") for p in sorted(Path(tmp).glob("fe.log*")))
        assert not errors, f"{len(errors)} records dropped"
        missing = [s for s in lines if s not in text]
        if os.name == "nt":                                          # (POSIX renames freely: backups roll off)
            assert not missing, f"{len(missing)} lines lost"
        assert "after" in text and (Path(tmp) / "fe.log.1").exists(), "rotation resumes once the file is free"


def test_gui_bad_settings_file_is_logged_not_a_silent_crash():
    from faceengine import logsetup
    from faceengine.gui import app
    real_setup, real_settings, real_stderr = logsetup.setup_logging, Config.SETTINGS, sys.stderr
    root = logging.getLogger()
    level0 = root.level
    with tempfile.TemporaryDirectory() as tmp:
        log_file, settings = Path(tmp) / "fe.log", Path(tmp) / "settings.json"
        try:
            logsetup.setup_logging = lambda cfg, *a, **k: real_setup(cfg, log_file=log_file)
            Config.SETTINGS = settings
            sys.stderr = None                                        # as under pythonw
            for body, want in (('{"cam_width": "abc"}', "invalid literal"), ("{not json", "bad configuration"),
                               (f'{{"cam_width": "{SRC}"}}', "***@h")):
                settings.write_text(body)
                assert app.main([]) == 2, body
                text = log_file.read_text(encoding="utf-8")
                assert "bad configuration" in text and want in text, text
                assert SECRET not in text, text
        finally:
            sys.stderr = real_stderr
            logsetup.setup_logging, Config.SETTINGS = real_setup, real_settings
            _remove_ours()
            root.setLevel(level0)


def test_run_py_config_error_exits_2_and_is_logged_masked():
    log = ROOT / "data" / "faceengine.log"
    size0 = log.stat().st_size if log.exists() else 0
    for args, want in ((["--set", "nosuchkey=1"], "nosuchkey"), (["--set", f"cam_width={SRC}"], "***@h")):
        p = subprocess.run([sys.executable, str(ROOT / "run.py"), *args], capture_output=True, text=True,
                           timeout=120, cwd=str(ROOT))
        assert p.returncode == 2, (p.returncode, p.stderr[-2000:])
        assert SECRET not in p.stderr, p.stderr
        data = log.read_bytes()
        new = (data[size0:] if len(data) >= size0 else data).decode("utf-8", "replace")   # (it may have rotated)
        assert "bad configuration" in new and want in new, new[-2000:]
        assert SECRET not in new
        size0 = len(data)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

"""Video sources: local cameras (any resolution / aspect), network streams (RTSP / HTTP) and files.

A grabber thread always holds the newest frame, so inference never processes stale data - which is
also what keeps latency low on network streams. Local cameras are opened at the best mode they really
deliver; streams reconnect automatically.

Video files play at their native rate, like a camera, and can be paused, sought and replayed. The
camera's clock (`Camera.clock`, the time base of every frame timestamp) stands still while a file is
paused, so to the rest of the engine a pause is simply time that did not happen: nobody "leaves" while
the picture is frozen, and nothing in flight is judged stale when it resumes.

Source strings
    "0", "1", ...            local camera by index (see list_cameras())
    "rtsp://...", "http://"  network stream
    "clip.mp4"               file (played at its native rate)
    "<source>|sim=<spec>"    test aid: degrade the feed to emulate a lower-grade camera, e.g.
                             "0|sim=640x360", "0|sim=1280x720,noise=6,blur=1.2,jpeg=40"
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("faceengine.camera")

# Clock time inserted at every cut (a seek, or a switch to another source). Pooled faces are kept apart
# as "different people seen at the same moment" when their timestamps nearly coincide (clustering.py: ranges
# within 1 s, samples within 0.3 s); without the gap the track that ends at a seek and the one that starts
# right after it - usually the same person - would look simultaneous and could never be grouped.
CUT_GAP = 1.5

VIDEO_EXTS = (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts",
              ".3gp", ".flv", ".ogv")


@dataclass
class CameraInfo:
    index: int
    name: str


def list_cameras() -> list[CameraInfo]:
    """Local cameras with their device names (DirectShow order == OpenCV CAP_DSHOW index)."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return [CameraInfo(i, n) for i, n in enumerate(FilterGraph().get_input_devices())]
    except Exception:
        out = []
        for i in range(4):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                out.append(CameraInfo(i, f"Camera {i}"))
            cap.release()
        return out


def is_stream(source: str) -> bool:
    return "://" in source


def is_local(source: str) -> bool:
    return source.isdigit()


def is_file(source: str) -> bool:
    """A video file (anything that is neither a camera index nor a stream URL)."""
    s = source.partition("|sim=")[0]
    return bool(s) and not is_local(s) and not is_stream(s)


def scene_key(source: str) -> str:
    """What 'the same scene' means for identity memory: every camera / stream shows the real world around
    this computer ("live"); each video file is a world of its own."""
    if not is_file(source):
        return "live"
    return "file:" + os.path.normcase(os.path.abspath(source.partition("|sim=")[0]))


def _fs_path(path: str) -> str:
    """OpenCV's FFmpeg backend cannot open non-ASCII paths on Windows: fall back to the 8.3 short name."""
    if os.name != "nt" or path.isascii():
        return path
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, len(buf))
        if 0 < n < len(buf) and buf.value.isascii():
            return buf.value
    except Exception:
        pass
    return path


class Degrade:
    """Emulates a lower-grade camera (resolution, sensor noise, soft optics, compression)."""

    def __init__(self, spec: str):
        self.size, self.noise, self.blur, self.jpeg = None, 0.0, 0.0, 0
        for part in spec.split(","):
            part = part.strip()
            if "x" in part and "=" not in part:
                w, h = part.split("x")
                self.size = (int(w), int(h))
            elif part.startswith("noise="):
                self.noise = float(part[6:])
            elif part.startswith("blur="):
                self.blur = float(part[5:])
            elif part.startswith("jpeg="):
                self.jpeg = int(part[5:])
        self.rng = np.random.default_rng(0)

    def __call__(self, fr: np.ndarray) -> np.ndarray:
        if self.size and (fr.shape[1], fr.shape[0]) != self.size:
            fr = cv2.resize(fr, self.size, interpolation=cv2.INTER_AREA)
        if self.blur:
            fr = cv2.GaussianBlur(fr, (0, 0), self.blur)
        if self.noise:
            fr = np.clip(fr.astype(np.float32) + self.rng.normal(0, self.noise, fr.shape), 0, 255).astype(np.uint8)
        if self.jpeg:
            fr = cv2.imdecode(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg])[1], cv2.IMREAD_COLOR)
        return fr


class Camera(threading.Thread):
    """`hold_at_end`: a finished file waits (paused on its last frame) for a seek / replay instead of
    ending the thread. `warmup`: a file shows its first frame and holds until `end_warmup()` - the engine
    calls it once that frame has been through the pipeline, so detector builds for a new frame shape (a
    few minutes, once) never eat the start of the video."""

    def __init__(self, source: str, width: int = 1920, height: int = 1080, fps: int = 30, mirror: bool = False,
                 hold_at_end: bool = False, warmup: bool = False):
        super().__init__(daemon=True, name="camera")
        source, _, sim = source.partition("|sim=")
        self.source = source
        self.degrade = Degrade(sim) if sim else None
        self.want = (width, height, fps)
        self.is_file = not is_local(source) and not is_stream(source)
        self.mirror = mirror and is_local(source)
        self.name = os.path.basename(source) if self.is_file else source
        self.cap = self._open()
        self.frame = None
        self.idx = -1
        self.ts = 0.0
        self.cond = threading.Condition()
        self.running = True
        self.fps = 0.0
        self.eof = False
        self.native_fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        if not (0 < self.native_fps < 1000):
            self.native_fps = float(fps)
        # ---- file playback state (commands arrive from other threads; the capture is only touched here)
        self.hold_at_end = hold_at_end and self.is_file
        self._ctl = threading.Lock()
        self._wake = threading.Event()
        self._seek_to: float | None = None
        self._paused = False
        self._warming = warmup and self.is_file
        self._held_since: float | None = None      # perf_counter when the clock stopped (None: running)
        self._held_total = 0.0                     # clock time removed by past holds
        self.segment = 0                           # +1 at every seek: the frames after it are a cut
        self._frame_meta = (0, False, 0.0)         # (segment, preview, media time) of the newest frame
        self._analysed: tuple[int, float] | None = None   # (segment, ts) of the newest non-preview frame
        self.pos = 0.0                             # media time (s) of the newest frame
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) if self.is_file else 0
        self.duration = float(n) / self.native_fps if n and n > 0 else 0.0
        ok, fr = self.cap.read()
        if not ok or fr is None:
            raise RuntimeError(f"no frames from source {source}")
        self._first_pos = self._media_pos(0)
        fr = self._post(fr)
        self.height, self.width = fr.shape[:2]
        self._first = fr
        self._update_hold()
        log.info("source %s (%s): %dx%d%s", source, self.name, self.width, self.height,
                 f", {self.duration:.1f} s at {self.native_fps:.2f} fps" if self.is_file else "")

    # ------------------------------------------------------------------ opening
    def _open(self):
        w, h, fps = self.want
        if is_local(self.source):
            idx = int(self.source)
            names = {c.index: c.name for c in list_cameras()}
            self.name = names.get(idx, f"Camera {idx}")
            for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
                cap = cv2.VideoCapture(idx, api)
                if not cap.isOpened():
                    continue
                # MJPG first: most USB cameras only reach full resolution at 30 fps in MJPG
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, fr = cap.read()        # the driver falls back to the nearest mode it supports
                if ok and fr is not None:
                    return cap
                cap.release()
            raise RuntimeError(f"could not open camera {self.source}")
        if is_stream(self.source):
            # low-latency network capture: TCP transport, no demuxer buffering
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                                  "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;200000")
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            if not os.path.isfile(self.source):
                raise RuntimeError(f"file not found: {self.source}")
            cap = cv2.VideoCapture(_fs_path(self.source))
        if not cap.isOpened():
            raise RuntimeError(f"could not open source {self.source}")
        return cap

    def _post(self, fr):
        if self.degrade is not None:
            fr = self.degrade(fr)
        if self.mirror:
            fr = cv2.flip(fr, 1)
        return fr

    def _media_pos(self, frames_read: int) -> float:
        """Media time of the frame just read (container timestamp; frame count as a fallback)."""
        ms = self.cap.get(cv2.CAP_PROP_POS_MSEC) if self.is_file else 0.0
        if ms and ms > 0:
            return ms / 1000.0
        return frames_read / self.native_fps if self.native_fps else 0.0

    # ------------------------------------------------------------------ clock and playback control
    def clock(self) -> float:
        """Time base of this source's frames: perf_counter, minus every moment playback was held."""
        with self._ctl:
            if self._held_since is not None:
                return self._held_since - self._held_total
            return time.perf_counter() - self._held_total

    def _update_hold(self):
        with self._ctl:                   # flags read under the lock: the last caller applies the current state
            held = self._paused or self._warming or (self.eof and self.hold_at_end)
            now = time.perf_counter()
            if held and self._held_since is None:
                self._held_since = now
            elif not held and self._held_since is not None:
                self._held_total += now - self._held_since
                self._held_since = None

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def warming(self) -> bool:
        return self._warming

    def pause(self):
        if self.is_file and not self._paused:
            self._paused = True
            self._update_hold()
            self._wake.set()

    def resume(self):
        if self.is_file and self._paused:
            self._paused = False
            self._update_hold()
            self._wake.set()

    def end_warmup(self):
        if self._warming:
            self._warming = False
            self._update_hold()
            self._wake.set()

    def seek(self, seconds: float):
        """Jump to `seconds` of media time (files only). Rapid calls coalesce: only the newest is done."""
        if not self.is_file:
            return
        t = max(0.0, float(seconds))
        if self.duration:
            t = min(t, max(0.0, self.duration - 0.05))
        with self._ctl:
            self._seek_to = t
        self.pos = t                      # what the UI shows right away (the frame follows shortly)
        self._wake.set()

    def _do_seek(self, t: float):
        self.cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = self.cap.read()
        self.segment += 1                 # the frames after a seek are a cut (see CUT_GAP, _publish)
        # scrubbing / stepping while paused: shown, not analysed. (Not during warm-up: then this frame
        # replaces the first one, and the engine must analyse it - that is what ends the warm-up.)
        preview = self._paused and not self._warming
        if not ok or fr is None:          # past the last decodable frame
            self.eof = True
            self._update_hold()
            with self.cond:
                self.cond.notify_all()
            return
        pos = self._media_pos(int(round(t * self.native_fps)) + 1)
        self.eof = False
        self._update_hold()
        self._publish(self._post(fr), pos, preview)

    def _publish(self, fr, pos: float, preview: bool = False):
        if not preview and self._analysed is not None and self._analysed[0] != self.segment:
            # first analysed frame after a cut: at least CUT_GAP after the last analysed one. Applied once
            # per cut, however many seeks (scrubbing) came in between - so the clock never runs away.
            need = self._analysed[1] + CUT_GAP - self.clock()
            if need > 0:
                self.advance(need)
        ts = self.clock()
        if not preview:
            self._analysed = (self.segment, ts)
        with self.cond:
            self.frame, self.idx, self.ts = fr, self.idx + 1, ts
            self._frame_meta = (self.segment, preview, pos)
            self.cond.notify_all()
        self.pos = pos

    def advance(self, seconds: float):
        """Move this source's clock forward by `seconds` (a cut: see CUT_GAP)."""
        with self._ctl:
            self._held_total -= seconds

    # ------------------------------------------------------------------ grab loop
    def run(self):
        try:
            if self.is_file:
                self._run_file()
            else:
                self._run_live()
        finally:
            self.cap.release()

    def _run_live(self):
        t_last, n = time.perf_counter(), 0
        fails = 0
        first = self._first
        self._first = None
        while self.running:
            if first is not None:
                ok, fr, first = True, first, None
            else:
                ok, fr = self.cap.read()
                if ok and fr is not None:
                    fr = self._post(fr)
            if not ok or fr is None:
                fails += 1
                time.sleep(0.02)
                if fails > 100:           # ~2 s without frames: reconnect (camera unplugged / stream dropped)
                    log.warning("source %s stalled; reconnecting", self.source)
                    try:
                        self.cap.release()
                        self.cap = self._open()
                    except Exception as e:
                        log.warning("reconnect failed: %s", e)
                        time.sleep(1.0)
                    fails = 0
                continue
            fails = 0
            now = time.perf_counter()
            with self.cond:
                self.frame, self.idx, self.ts = fr, self.idx + 1, self.clock()
                self.cond.notify_all()
            n += 1
            if now - t_last >= 1.0:
                self.fps, t_last, n = n / (now - t_last), now, 0

    def _run_file(self):
        period = 1.0 / self.native_fps if self.native_fps > 0 else 0.0
        t_last, n = time.perf_counter(), 0
        frames_read = 1
        self._publish(self._first, self._first_pos)
        self._first = None
        next_t = time.perf_counter() + period
        while self.running:
            with self._ctl:
                seek, self._seek_to = self._seek_to, None
            if seek is not None:
                try:
                    self._do_seek(seek)
                except Exception:
                    log.exception("seek to %.2f s failed", seek)
                frames_read = int(round(seek * self.native_fps)) + 1
                next_t = time.perf_counter() + period
                continue
            if self._paused or self._warming or self.eof:
                self._wake.wait(0.1)
                self._wake.clear()
                next_t = time.perf_counter() + period
                t_last, n = time.perf_counter(), 0
                continue
            d = next_t - time.perf_counter()      # play at real-time speed
            if d > 0:
                self._wake.wait(d)               # (a pause / seek command cuts the wait short)
                self._wake.clear()
                continue
            ok, fr = self.cap.read()
            if not ok or fr is None:
                self.eof = True
                self._update_hold()
                with self.cond:
                    self.cond.notify_all()
                if not self.hold_at_end:
                    break
                continue
            frames_read += 1
            self._publish(self._post(fr), self._media_pos(frames_read))
            n += 1
            now = time.perf_counter()
            if now - t_last >= 1.0:
                self.fps, t_last, n = n / (now - t_last), now, 0
            next_t += period
            if next_t < now - 0.25:              # decoding fell behind: don't race to catch up
                next_t = now

    def read(self, after_idx: int, timeout: float = 1.0, with_meta: bool = False):
        """Block until a frame newer than `after_idx` exists. Returns (frame, idx, ts) or None.
        With `with_meta`: (frame, idx, ts, segment, preview, media_pos) - `preview` marks a frame shown by a
        seek while paused (scrubbing): it is for display only and is not analysed. `media_pos` is the
        frame's time in a video file (seconds; 0 for live sources)."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.idx > after_idx or self.eof or not self.running, timeout):
                return None
            if self.idx <= after_idx:
                return None
            if with_meta:
                return (self.frame, self.idx, self.ts) + self._frame_meta
            return self.frame, self.idx, self.ts

    def stop(self):
        self.running = False
        self._wake.set()
        with self.cond:
            self.cond.notify_all()

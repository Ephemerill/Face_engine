"""Bridge between the inference engine (background threads) and the QML UI (main thread).

The UI thread only: resizes the newest frame to the on-screen pixel size, copies it into a GPU video
frame (~1-2 ms), and diffs small list models. Everything heavy stays in the engine threads.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import (QAbstractListModel, QByteArray, QModelIndex, QObject, QPoint, QSize, Qt, QTimer, QUrl,
                            Property, Signal, Slot)
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat, QVideoSink
from PySide6.QtQuick import QQuickImageProvider

from ..camera import VIDEO_EXTS, is_file, is_local
from ..config import Config
from ..redact import has_credentials, mask_text, mask_url, unmask

log = logging.getLogger("faceengine.gui")

PALETTE = ["#0A84FF", "#30D158", "#BF5AF2", "#FF9F0A", "#FF375F", "#40C8E0", "#5E5CE6", "#FFD60A",
           "#66D4CF", "#FF453A", "#64D2FF", "#AC8E68"]

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".tif", ".tiff", ".gif")

STRICTNESS = {"relaxed": (0.32, 0.44), "balanced": (0.36, 0.48), "strict": (0.42, 0.54)}


def color_for(ident: int | None) -> str:
    return "#FFFFFF" if ident is None else PALETTE[(ident * 7) % len(PALETTE)]


def relative(ts: float) -> str:
    if not ts:
        return "never"
    d = time.time() - ts
    if d < 60:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)} min ago"
    if d < 86400:
        return f"{int(d // 3600)} h ago"
    if d < 172800:
        return "yesterday"
    return datetime.fromtimestamp(ts).strftime("%b %d")


# ------------------------------------------------------------------------------------------------
class KeyedModel(QAbstractListModel):
    """List model synced from python dicts by key: in-place updates, inserts and removes (animatable)."""

    countChanged = Signal()

    def __init__(self, roles: list[str], parent=None):
        super().__init__(parent)
        self._roles = ["key"] + [r for r in roles if r != "key"]
        self._rid = {r: Qt.UserRole + 1 + i for i, r in enumerate(self._roles)}
        self._items: list[dict] = []

    def roleNames(self):
        return {v: QByteArray(k.encode()) for k, v in self._rid.items()}

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._items)

    def data(self, index, role):
        if not index.isValid() or index.row() >= len(self._items):
            return None
        name = self._roles[role - Qt.UserRole - 1]
        return self._items[index.row()].get(name)

    @Property(int, notify=countChanged)
    def count(self):
        return len(self._items)

    def items(self):
        return self._items

    @staticmethod
    def _py(d: dict) -> dict:
        """numpy scalars reach QML as opaque objects - convert to native python numbers."""
        return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in d.items()}

    def sync(self, new: list[dict], keep_order=False):
        new = [self._py(x) for x in new]
        old_keys = [x["key"] for x in self._items]
        new_keys = [x["key"] for x in new]
        if keep_order and [k for k in old_keys if k in set(new_keys)] + \
                [k for k in new_keys if k not in set(old_keys)] != new_keys:
            self.beginResetModel()
            self._items = [dict(x) for x in new]
            self.endResetModel()
            self.countChanged.emit()
            return
        nk = set(new_keys)
        for i in range(len(self._items) - 1, -1, -1):
            if self._items[i]["key"] not in nk:
                self.beginRemoveRows(QModelIndex(), i, i)
                self._items.pop(i)
                self.endRemoveRows()
        pos = {x["key"]: i for i, x in enumerate(self._items)}
        for x in new:
            i = pos.get(x["key"])
            if i is None:
                continue
            cur = self._items[i]
            changed = [self._rid[k] for k, v in x.items() if k in self._rid and cur.get(k) != v]
            if changed:
                cur.update(x)
                ix = self.index(i)
                self.dataChanged.emit(ix, ix, changed)
        for x in new:
            if x["key"] not in pos:
                n = len(self._items)
                self.beginInsertRows(QModelIndex(), n, n)
                self._items.append(dict(x))
                self.endInsertRows()
        if len(old_keys) != len(self._items):
            self.countChanged.emit()


class FaceImages(QQuickImageProvider):
    """image://faces/t/<template id>  and  image://faces/p/<pool id>"""

    def __init__(self, bridge):
        super().__init__(QQuickImageProvider.ImageType.Image)
        self.bridge = bridge

    def requestImage(self, id_, size, requested):
        img = QImage()
        g = self.bridge.gallery
        if g is not None:
            kind, _, num = id_.partition("/")
            num = num.split("?")[0]
            try:
                data = g.chip_bytes(int(num)) if kind == "t" else g.pool_chip_bytes(int(num))
            except (ValueError, TypeError):
                data = None
            if data:
                img.loadFromData(data)
        if img.isNull():
            img = QImage(112, 112, QImage.Format.Format_ARGB32)
            img.fill(Qt.GlobalColor.transparent)
        if size is not None:
            size.setWidth(img.width())
            size.setHeight(img.height())
        return img


# ------------------------------------------------------------------------------------------------
class Bridge(QObject):
    statusChanged = Signal()
    statsChanged = Signal()
    galleryChanged = Signal()
    settingsChanged = Signal()
    selectionChanged = Signal()
    guideChanged = Signal()
    camerasChanged = Signal()
    videoChanged = Signal()
    toast = Signal(str, str)          # text, kind (info|success|warn)

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.engine = None
        self.gallery = None
        self.services = None                     # service.runtime.Services (events, places, scene, web), or None
        self._boot_lock = threading.Lock()       # boot thread hand-over vs shutdown()
        self._quitting = False                   # shutdown() ran: a start-up still running stops what it began
        self._boot_thread: threading.Thread | None = None
        self._status, self._error = "loading", ""
        self._sink: QVideoSink | None = None
        self._extra_sinks: list[QVideoSink] = []      # other live views (Objects page), fed the same frame
        self._vp = (1280, 720)
        self._last_idx = -1
        self._frame_w, self._frame_h = 1920, 1080
        self._stats = {}
        self._sel: int = 0
        self._gal_version = -1
        self._sugg_sig = None
        self._avatars: dict[int, int | None] = {}
        self._gone: dict[int, float] = {}
        self._ev_seen = 0.0
        self._ui_frames: list[float] = []
        self._guide: dict = {"active": False}
        self._cameras: list = []
        self._switching = False
        # the camera / stream to go back to after a video (a video is never saved as the startup source)
        self._live_source = cfg.source if not is_file(cfg.source) else self._saved_source()
        self._video: dict = {"active": False}
        self._video_t = 0.0
        self._video_seen: set[int] = set()       # identities recognised during the current video
        self._video_before: set[int] = set()     # gallery identities that existed when it started
        self._video_cam = None                   # the file Camera the current video session belongs to
        self._video_pool0 = 0                    # newest pool row when it started
        self._scrub_resume = False
        self._switch_target = ""                 # source being switched to (while _switching)
        self._returning = False                  # the switch in progress is "Back to camera"
        self.liveModel = KeyedModel(["bx", "by", "bw", "bh", "fx", "fy", "fw", "fh", "hasFace", "label", "sub", "color",
                                     "known", "unnamed", "ident", "avatar", "alive", "source", "conf", "kind", "faceSeen",
                                     "contact"])
        self.peopleModel = KeyedModel(["name", "count", "avatar", "strength", "lastSeen", "color"])
        self.unknownModel = KeyedModel(["name", "count", "avatar", "faces", "color"])
        self.suggestModel = KeyedModel(["a", "b", "aName", "bName", "aAvatar", "bAvatar", "bNamed", "sim"])
        self._apply_strictness()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.timer.start(5)
        self.slow = QTimer(self)
        self.slow.timeout.connect(self._slow_tick)
        self.slow.start(400)

    # ------------------------------------------------------------------ boot
    def boot(self):
        def run():
            eng = svc = None
            try:
                from ..engine import Engine
                eng = Engine(self.cfg)
                if self._quitting:                   # quit during model loading: never start it
                    return
                eng.stop_at_eof = False
                eng.start()
                if not self._quitting:
                    svc = self._make_services(eng)
                with self._boot_lock:                # hand over to shutdown(), unless it already ran
                    if not self._quitting:
                        self.services = svc
                        self.engine, self.gallery = eng, eng.gallery
                        self._status = "running"
                        return
                log.info("quit while starting: stopping what the start-up began")
                self._stop_started(svc, eng)
            except Exception as e:  # surfaced in the UI
                log.exception("engine failed to start")
                self._error = mask_text(str(e).splitlines()[0])[:300]
                self._status = "error"
        self._boot_thread = threading.Thread(target=run, daemon=True, name="boot")
        self._boot_thread.start()

    def _attach_services(self, eng):
        """Start the event services for `eng` and hold them (self.services; None when they failed)."""
        self.services = self._make_services(eng)
        return self.services

    def _make_services(self, eng):
        """Event services (bus, places, scene, health, web viewer): optional, the app works without them."""
        try:
            from ..service.runtime import attach_services
            return attach_services(eng, self.cfg, mode="gui")
        except Exception:
            log.exception("event services failed to start; the app works without them")
            return None

    @staticmethod
    def _stop_started(svc, eng) -> None:
        if svc:
            try:
                svc.stop()
            except Exception:
                log.exception("stopping the event services failed")
        if eng:
            eng.stop()

    @Slot()
    def shutdown(self):
        self.timer.stop()
        self.slow.stop()
        with self._boot_lock:                        # a start-up still running stops what it began itself
            self._quitting = True
            svc, eng = self.services, self.engine
        self._stop_started(svc, eng)
        t = self._boot_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)                      # let it finish stopping (service_stopping, sinks closed)

    # ------------------------------------------------------------------ properties
    @Property(str, notify=statusChanged)
    def status(self):
        return self._status

    @Property(str, notify=statusChanged)
    def error(self):
        return self._error

    @Property("QVariantMap", notify=statsChanged)
    def stats(self):
        return self._stats

    @Property(int, notify=selectionChanged)
    def selected(self):
        return self._sel

    @selected.setter
    def selected(self, k):
        if k != self._sel:
            self._sel = k
            self.selectionChanged.emit()

    @Property(QObject, constant=True)
    def live(self):
        return self.liveModel

    @Property(QObject, constant=True)
    def people(self):
        return self.peopleModel

    @Property(QObject, constant=True)
    def unknown(self):
        return self.unknownModel

    @Property(QObject, constant=True)
    def suggestions(self):
        return self.suggestModel

    # ------------------------------------------------------------------ cameras
    @Property("QVariantList", notify=camerasChanged)
    def cameras(self):
        return self._cameras

    @Slot()
    def refreshCameras(self):
        from ..camera import list_cameras
        cur = self.cfg.source.partition("|")[0]
        self._cameras = [dict(source=str(c.index), name=c.name, current=str(c.index) == cur) for c in list_cameras()]
        self.camerasChanged.emit()

    @Slot(str)
    def setCamera(self, source):
        """Switch to a local camera index or a stream URL (opening can take a moment: done off the UI thread)."""
        source = source.strip()
        if "***" in source:                 # the masked prefill resubmitted: the real URL it stands for
            real = unmask(source, (self.cfg.source, self._live_source))
            if real is None:
                self.toast.emit("Type the stream password again (or use ${CAM_PASS} in the URL)", "info")
                return
            source = real
        if not self.engine or not source or self._switching:
            return
        self._switching = True
        self._switch_target = source

        def run():
            err = self.engine.switch_source(source)
            self._switch_result = (source, err)
        threading.Thread(target=run, daemon=True, name="switch-camera").start()

    def _poll_switch(self):
        res = getattr(self, "_switch_result", None)
        if res is None:
            return
        self._switch_result, self._switching = None, False
        source, err = res
        returning, self._returning = self._returning, False
        if getattr(self, "_reopen_pending", False):
            self._reopen_pending = False
            if not err and is_local(source.partition("|")[0]):     # (long-range applies to local cameras only)
                self.setCamera(self.cfg.source)
        if err:
            self.toast.emit(f"Couldn't open that {'video' if is_file(source) else 'source'}: {mask_text(err)[:80]}",
                            "info")
        elif is_file(source):
            if self._guide.get("active"):
                self.cancelGuide()          # guided setup is for the person in front of the camera
            self.toast.emit(f"Playing {self.engine.camera.name}", "success")
            self._last_idx = -1
        else:
            if not returning:               # back from a video: nothing was chosen (keeps a CLI-only source unsaved)
                if not has_credentials(source):
                    self.cfg.save_setting("source", source)
                else:                       # never written to settings.json with a literal password
                    self.cfg.source = source
                    self.toast.emit("Stream password not saved: use ${CAM_USER}/${CAM_PASS} placeholders to keep it",
                                    "info")
            self._live_source = source
            self.toast.emit(f"Now using {self.engine.camera.name}", "success")
            self._last_idx = -1
        self._update_video(force=True)
        self.refreshCameras()

    def _saved_source(self) -> str:
        try:
            src = str(json.loads(self.cfg.SETTINGS.read_text()).get("source", "0"))
        except Exception:
            src = "0"
        return src if src and not is_file(src) else "0"

    # ------------------------------------------------------------------ video files
    @Property("QVariantMap", notify=videoChanged)
    def video(self):
        return self._video

    @Slot(str, result=bool)
    def isVideoUrl(self, url):
        """A local video file (a dropped web link is not one: it would only fail as a missing file)."""
        if "://" in url and not url.startswith("file:"):
            return False
        return self._local_path(url).lower().endswith(VIDEO_EXTS)

    @staticmethod
    def _local_path(url: str) -> str:
        url = (url or "").strip()
        if url.startswith("file:"):
            return QUrl(url).toLocalFile()
        return url

    @Slot(str)
    def importVideo(self, url):
        """Play a video file as the source: it is analysed exactly like the camera (recognition, learning,
        grouping of unknown faces), in real time."""
        path = self._local_path(url)
        if not path:
            return
        if not self.engine:
            self.toast.emit("Still starting up - try again in a moment", "info")
            return
        if self._switching:
            self.toast.emit("Still switching sources - try again in a moment", "info")
            return
        if not os.path.isfile(path):
            self.toast.emit("That file doesn't exist any more", "info")
            return
        if path.lower().endswith(IMAGE_EXTS):
            self.toast.emit("That's a photo - pick a video file", "info")
            return
        self.selected = 0
        self.setCamera(os.path.abspath(path))

    @Slot()
    def backToCamera(self):
        if self.engine and self.engine.camera.is_file and not self._switching:
            self._returning = True
            self.setCamera(self._live_source or "0")

    @Slot()
    def videoToggle(self):
        cam = self._file_cam()
        if cam is None:
            return
        if cam.eof:
            self.videoRestart()
        elif cam.paused:
            cam.resume()
        else:
            cam.pause()
        self._update_video(force=True)

    @Slot()
    def videoRestart(self):
        cam = self._file_cam()
        if cam is not None:
            cam.resume()
            cam.seek(0.0)
            self._update_video(force=True)

    @Slot(float)
    def videoSeek(self, seconds):
        cam = self._file_cam()
        if cam is not None:
            cam.seek(seconds)
            self._update_video(force=True)

    @Slot(float)
    def videoSkip(self, delta):
        cam = self._file_cam()
        if cam is not None:
            cam.seek(max(0.0, cam.pos + delta))
            self._update_video(force=True)

    @Slot()
    def videoScrubStart(self):
        """The user grabbed the scrubber: hold playback while they drag (frames are shown, not analysed)."""
        cam = self._file_cam()
        if cam is not None:
            self._scrub_resume = not cam.paused and not cam.eof
            cam.pause()
            self._update_video(force=True)

    @Slot(float)
    def videoScrubEnd(self, seconds):
        cam = self._file_cam()
        if cam is not None:
            if self._scrub_resume:
                cam.resume()            # first, so the frame at the new position is a normal, analysed one
            cam.seek(seconds)
            self._scrub_resume = False
            self._update_video(force=True)

    @Slot(bool)
    def videoHold(self, on):
        """Hold a playing video while a dialog about someone in it is open; resume when it closes."""
        cam = self._file_cam()
        if on:
            self._hold_resume = cam is not None and not cam.paused and not cam.eof
            if self._hold_resume:
                cam.pause()
        elif getattr(self, "_hold_resume", False):
            self._hold_resume = False
            if cam is not None and cam.paused:
                cam.resume()
        self._update_video(force=True)

    def _file_cam(self):
        e = self.engine
        if e is None or self._switching or not e.camera.is_file:
            return None
        return e.camera

    def _start_video_session(self, cam):
        g = self.gallery
        self._video_cam = cam
        self._video_seen = set()
        self._video_before = set(g.names) if g is not None else set()
        self._video_pool0 = g.pool_max_id() if g is not None else 0

    def _update_video(self, force=False):
        now = time.perf_counter()
        if not force and now - self._video_t < 0.1:
            return
        self._video_t = now
        e = self.engine
        cam = e.camera if e is not None else None
        if cam is None or not cam.is_file:
            v = {"active": False}
        else:
            if cam is not self._video_cam:       # a new video (however it was started)
                self._start_video_session(cam)
            g = self.gallery
            names = list(g.names)
            new = [i for i in names if i not in self._video_before and not g.hidden.get(i)]
            # people it already knew when the video started (still in the gallery: merges / deletes drop out)
            known = {i for i in self._video_seen if i in self._video_before and i in g.names and not g.hidden.get(i)}
            ended = bool(cam.eof)
            v = dict(active=True, name=cam.name, path=cam.source, pos=round(float(cam.pos), 2),
                     dur=round(float(cam.duration), 2), paused=bool(cam.paused), ended=ended,
                     warming=bool(cam.warming), switching=self._switching,
                     seen=len(known), newPeople=len(new), newUnnamed=sum(1 for i in new if g.auto.get(i)),
                     pending=g.pool_count_since(self._video_pool0) if ended else 0)
        if v != self._video:
            self._video = v
            self.videoChanged.emit()

    # ------------------------------------------------------------------ window placement
    @Slot(int, int, result="QVariantMap")
    def screenArea(self, x, y):
        """Usable area (without the taskbar) of the screen containing point (x, y), in logical pixels."""
        scr = QGuiApplication.screenAt(QPoint(int(x), int(y))) or QGuiApplication.primaryScreen()
        if scr is None:
            return dict(x=0, y=0, w=1280, h=720)
        r = scr.availableGeometry()
        return dict(x=r.x(), y=r.y(), w=r.width(), h=r.height())

    @Property("QVariantMap", notify=guideChanged)
    def guide(self):
        return self._guide

    @Slot(int, int)
    def startGuide(self, ident, key):
        """Begin guided profile setup for `ident`; `key` is the live subject the user clicked (0 = none)."""
        if self.engine:
            ids = self.engine.ids
            s = ids.subjects.get(int(key)) if key else None
            # only lock onto the clicked person if they are currently identified as this profile
            ids.start_guide(int(ident), int(key) if s is not None and s.identity == int(ident) else None)

    @Slot(int)
    def guideBind(self, key):
        if self.engine and self.engine.ids.bind_guide(int(key)):
            self.toast.emit("Got it - follow the prompts", "info")

    @Slot()
    def cancelGuide(self):
        if self.engine:
            gd = self.engine.ids.guide
            added = int(sum(gd.added)) if gd else 0
            self.engine.ids.stop_guide()
            if self._guide.get("active"):
                self._guide = {"active": False}
                self.guideChanged.emit()
            if added:
                self._done(f"Added {added} photos to the profile")

    def _update_guide(self):
        e = self.engine
        gd = e.ids.guide
        if gd is not None and gd.ident not in e.gallery.names:
            e.ids.stop_guide()
            gd = None
        if gd is None:
            if self._guide.get("active"):
                self._guide = {"active": False}
                self.guideChanged.emit()
            return
        mirrored = bool(self.cfg.mirror) and e.camera.source.isdigit()
        self._guide = self._py_map(gd.snapshot(e.gallery.names.get(gd.ident, ""), mirrored))
        self.guideChanged.emit()
        if gd.done_ts and time.time() - gd.done_ts > 3.5:      # let the "complete" state show, then close
            self.cancelGuide()

    @staticmethod
    def _py_map(d: dict) -> dict:
        out = {}
        for k, v in d.items():
            if isinstance(v, np.generic):
                v = v.item()
            elif isinstance(v, (list, tuple)):
                v = [x.item() if isinstance(x, np.generic) else x for x in v]
            out[k] = v
        return out

    @Property(int, notify=galleryChanged)
    def galleryVersion(self):
        return self._gal_version

    @Property("QVariantMap", notify=settingsChanged)
    def settings(self):
        c = self.cfg
        return dict(source=mask_url(c.source), mirror=c.mirror, learn_known=c.learn_known,
                    group_unknowns=c.group_unknowns, use_reid=c.use_reid, strictness=c.strictness,
                    show_faces=c.show_faces, show_unknown=c.show_unknown, long_range=c.long_range,
                    show_zones=bool(getattr(c, "show_zones", True)), show_objects=bool(getattr(c, "show_objects", True)),
                    http_enable=bool(getattr(c, "http_enable", False)),
                    scene_enable=bool(getattr(c, "scene_enable", True)),
                    scene_hz=float(getattr(c, "scene_hz", 1.0)),
                    yolo_model=str(c.yolo_model), yolo_imgsz=int(c.yolo_imgsz),
                    scene_governor=bool(getattr(c, "scene_governor", True)),
                    events_enable=bool(getattr(c, "events_enable", True)),
                    notify_dry_run=bool(getattr(c, "notify_dry_run", True)))

    # ------------------------------------------------------------------ video
    @Slot(QObject)
    def setVideoSink(self, sink):
        self._sink = sink

    @Slot(QObject)
    def addVideoSink(self, sink):
        """A second live view (the Objects page). It gets the same QVideoFrame as Live: no extra conversion."""
        if sink is not None and sink is not self._sink and sink not in self._extra_sinks:
            self._extra_sinks.append(sink)

    @Slot(QObject)
    def removeVideoSink(self, sink):
        if sink in self._extra_sinks:
            self._extra_sinks.remove(sink)

    @Slot(float, float)
    def setViewport(self, w, h):
        self._vp = (max(64, int(w)), max(64, int(h)))

    def _push_frame(self, frame: np.ndarray):
        if self._sink is None:
            return
        H, W = frame.shape[:2]
        s = min(self._vp[0] / W, self._vp[1] / H, 1.0)
        if s >= 0.9:            # near native: let the GPU scale (filtered) - no CPU resize at all
            img, tw, th = frame, W, H
        else:                   # shrink to the on-screen size first: less to convert and upload
            tw, th = max(2, int(W * s) & ~1), max(2, int(H * s) & ~1)
            img = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR if s >= 0.5 else cv2.INTER_AREA)
        fmt = QVideoFrameFormat(QSize(tw, th), QVideoFrameFormat.PixelFormat.Format_BGRX8888)
        vf = QVideoFrame(fmt)
        if not vf.map(QVideoFrame.MapMode.WriteOnly):
            return
        bpl = vf.bytesPerLine(0)
        dst = np.frombuffer(vf.bits(0), np.uint8, count=bpl * th).reshape(th, bpl)[:, : tw * 4].reshape(th, tw, 4)
        cv2.cvtColor(img, cv2.COLOR_BGR2BGRA, dst=dst)    # SIMD, releases the GIL, writes straight into the frame
        vf.unmap()
        self._sink.setVideoFrame(vf)
        for extra in self._extra_sinks:
            try:
                extra.setVideoFrame(vf)
            except RuntimeError:        # its QML item was destroyed
                self._extra_sinks.remove(extra)
                break

    # ------------------------------------------------------------------ per-frame tick (UI thread)
    def _tick(self):
        if self._status == "loading" or self.engine is None:
            if self._status != getattr(self, "_shown_status", None):
                self._shown_status = self._status
                self.statusChanged.emit()
            return
        if getattr(self, "_shown_status", None) != self._status:
            self._shown_status = self._status
            self.statusChanged.emit()
        res = self.engine.result
        if res is None or res.idx == self._last_idx:
            if self._video.get("active") or getattr(self.engine.camera, "is_file", False):
                self._update_video()     # paused / finished / warming: no new frames, state still changes
            return
        self._last_idx = res.idx
        t0 = time.perf_counter()
        self._frame_h, self._frame_w = res.frame.shape[:2]
        self._push_frame(res.frame)
        t1 = time.perf_counter()
        self._update_live(res)
        self._update_guide()
        self._update_video()
        now = time.perf_counter()
        self._ui_ms = 0.9 * getattr(self, "_ui_ms", 0) + 0.1 * (now - t0) * 1000
        self._ui_push_ms = 0.9 * getattr(self, "_ui_push_ms", 0) + 0.1 * (t1 - t0) * 1000
        self._ui_frames = [t for t in self._ui_frames if now - t < 1.0] + [now]

    def _update_live(self, res):
        W, H = float(self._frame_w), float(self._frame_h)
        items, now = [], time.perf_counter()
        g = self.gallery
        # (only this video's own analysed frames count towards its summary)
        video = res.src is not None and res.src is self._video_cam and res.src is self.engine.camera
        for v in res.views:
            known = v.identity is not None
            if known and video and v.face is not None:
                self._video_seen.add(int(v.identity))
            if not known and not self.cfg.show_unknown:
                continue
            b = v.box
            fb = v.face.box if v.face is not None else b
            if v.source == "body":
                sub = "Re-identified by appearance"
            elif known and v.unnamed:
                sub = "Unnamed · tap to name"
            elif known:
                sub = f"{v.conf * 100:.0f}% match"
            else:
                sub = "Getting to know…" if self.cfg.group_unknowns else "Unknown"
            label = v.label if known else "Unknown"
            if not known and v.face is None and getattr(v, "contact", False):
                label = sub = ""     # a faceless, unidentified body tangled with someone: box only, no label
            if known and v.identity not in self._avatars:
                self._avatars[v.identity] = g.avatar(v.identity)
            items.append(dict(key=int(v.key), bx=b[0] / W, by=b[1] / H, bw=(b[2] - b[0]) / W, bh=(b[3] - b[1]) / H,
                              fx=fb[0] / W, fy=fb[1] / H, fw=(fb[2] - fb[0]) / W, fh=(fb[3] - fb[1]) / H,
                              hasFace=v.face is not None and self.cfg.show_faces,
                              faceSeen=v.face is not None and getattr(v, "face_own", True),
                              contact=bool(getattr(v, "contact", False)), label=label, sub=sub,
                              color=color_for(v.identity) if known else "#FFFFFF", known=known,
                              unnamed=bool(v.unnamed), ident=int(v.identity or 0),
                              avatar=int(self._avatars.get(v.identity) or 0) if known else 0, alive=True,
                              source=v.source or "", conf=float(v.conf), kind=v.kind))
        present = {x["key"] for x in items}
        # keep vanished subjects briefly (alive=False) so QML can fade them out
        for x in self.liveModel.items():
            k = x["key"]
            if k not in present:
                t0 = self._gone.setdefault(k, now)
                if now - t0 < 0.35:
                    items.append(dict(x, alive=False))
            else:
                self._gone.pop(k, None)
        self._gone = {k: t for k, t in self._gone.items() if now - t < 1.0}
        self.liveModel.sync(items)

    # ------------------------------------------------------------------ slow tick: stats, gallery, events
    def _slow_tick(self):
        e = self.engine
        if e is None:
            return
        self._poll_switch()
        if not self._cameras and not getattr(self, "_cams_listed", False):
            self._cams_listed = True
            self.refreshCameras()
        t = e.timer.v
        pend = e.clusterer.pending
        self._stats = dict(
            fps=round(e.fps_det, 1), camFps=round(e.camera.fps, 1), uiFps=len(self._ui_frames),
            person=round(t.get("person", 0), 1), face=round(t.get("face det", 0), 1),
            recog=round(t.get("recog/face", 0), 1), reid=round(t.get("reid", 0), 1),
            frame=round(t.get("frame", 0), 1), aspect=self._frame_w / max(1, self._frame_h), devices=e.devices, pendingFaces=pend[0], pendingPeople=pend[1],
            tracking=len(e.ids.subjects), remembered=len(e.ids.memory),
            cameraName=e.camera.name, cameraRes=f"{e.camera.width} × {e.camera.height}",
            detInput="{} × {}".format(*e.facedet.input_size), switching=self._switching,
            detBuilding=bool(e.facedet.building or getattr(e.person, "building", False)),
            bodyModel=str(getattr(e, "person_model", ("", 0))[0]),
            bodySwap=dict(getattr(e, "person_swap", None) or {}),
            camQuality=e.curator.cam.summary(),
            curatorMs=round(e.curator.ms, 0), auditRunning=bool(e.audit_state.get("running")),
            auditDone=int(e.audit_state.get("done", 0)), auditTotal=int(e.audit_state.get("total", 0)),
            auditResult=self._audit_text(e.audit_state.get("result")),
            named=sum(1 for i in list(e.gallery.names) if not e.gallery.auto.get(i)),
            unnamed=sum(1 for i in list(e.gallery.names)
                        if e.gallery.auto.get(i) and not e.gallery.hidden.get(i)))
        self._stats["uiMs"] = round(getattr(self, "_ui_ms", 0), 2)
        self._stats["uiPushMs"] = round(getattr(self, "_ui_push_ms", 0), 2)
        if int(time.time()) % 5 == 0:
            log.debug("ui thread %.2f ms/frame (video %.2f) | pipeline %.1f fps frame %.1f ms person %.1f face %.1f",
                      self._stats["uiMs"], self._stats["uiPushMs"], e.fps_det, t.get("frame", 0), t.get("person", 0),
                      t.get("face det", 0))
        self.statsChanged.emit()
        g = self.gallery
        sig = tuple(e.clusterer.suggestions)
        if g.version != self._gal_version or sig != self._sugg_sig:
            self._gal_version, self._sugg_sig = g.version, sig
            self._avatars.clear()
            self._refresh_gallery()
            self.galleryChanged.emit()
        for ts, msg in list(e.ids.events):
            if ts > self._ev_seen:
                self._ev_seen = ts
                if msg.startswith(("New person", "Merged", "Re-identified")):
                    self.toast.emit(msg, "success" if msg.startswith("New") else "info")

    def _refresh_gallery(self):
        g = self.gallery
        ppl = g.people()
        named = sorted((p for p in ppl if not p["auto"] and not p["hidden"]), key=lambda p: p["name"].lower())
        self.peopleModel.sync([dict(key=p["id"], name=p["name"], count=p["n"], avatar=p["avatar"] or 0,
                                    strength=p["strength"], lastSeen=relative(p["last_seen"]),
                                    color=color_for(p["id"])) for p in named], keep_order=True)
        unk = sorted((p for p in ppl if p["auto"] and not p["hidden"]), key=lambda p: -p["stats"].get("seen", p["n"]))
        self.unknownModel.sync([dict(key=p["id"], name=p["name"], count=p["n"], avatar=p["avatar"] or 0,
                                     faces=int(p["stats"].get("seen", p["n"])), color=color_for(p["id"]))
                                for p in unk], keep_order=True)
        sugg = []
        for a, b, s in self.engine.clusterer.suggestions:
            if a in g.names and b in g.names:
                sugg.append(dict(key=a * 100000 + b, a=a, b=b, aName=g.names[a], bName=g.names[b],
                                 aAvatar=g.avatar(a) or 0, bAvatar=g.avatar(b) or 0, bNamed=not g.auto[b], sim=s))
        self.suggestModel.sync(sugg)

    # ------------------------------------------------------------------ actions
    def _done(self, msg, kind="success"):
        self.toast.emit(msg, kind)
        self._gal_version = -1   # force refresh on next slow tick
        self.engine.clusterer.wake.set()

    @Slot(int, str)
    def nameSubject(self, key, name):
        if self.engine and name.strip():
            msg = self.engine.ids.name_subject(key, name.strip())
            if msg.startswith(("no ", "subject gone", "nothing")):
                self.toast.emit(msg[0].upper() + msg[1:], "info")
            else:
                self._done(msg)

    @Slot(int, str)
    def nameIdentity(self, ident, name):
        g, name = self.gallery, name.strip()
        if not g or not name or ident not in g.names:
            return
        other = g.find(name)
        if other is not None and other != ident:
            g.merge(ident, other, self.cfg.max_templates)
            self._remap(ident, other)
            self._done(f"Added to {g.names[other]}")
        else:
            g.rename(ident, name)
            self._done(f"Named {name}")

    @Slot(int, int)
    def merge(self, src, dst):
        g = self.gallery
        if g and src in g.names and dst in g.names and src != dst:
            g.merge(src, dst, self.cfg.max_templates)
            self._remap(src, dst)
            self._done(f"Merged into {g.names[dst]}")

    def _remap(self, src, dst):
        self.engine.ids.identity_removed(src, into=dst)

    @Slot(int, int)
    def confirmSame(self, a, b):
        g = self.gallery
        if not g or a not in g.names or b not in g.names:
            return
        if g.auto[a] and not g.auto[b]:
            src, dst = a, b
        elif g.auto[b] and not g.auto[a]:
            src, dst = b, a
        else:
            src, dst = (a, b) if g.count(a) <= g.count(b) else (b, a)
        self.merge(src, dst)

    @Slot(int, int)
    def notSame(self, a, b):
        if self.gallery:
            self.gallery.add_not_same(a, b)
            self.engine.clusterer.suggestions = [t for t in self.engine.clusterer.suggestions
                                                 if {t[0], t[1]} != {a, b}]
            self._gal_version = -1

    @Slot(int)
    def hideIdentity(self, ident):
        if self.gallery:
            self.gallery.set_hidden(ident, True)
            self._done("Hidden. They won't appear in Unknown people again.", "info")

    @Slot(int)
    def deleteIdentity(self, ident):
        g = self.gallery
        if g and ident in g.names:
            nm = g.names[ident]
            ids = self.engine.ids
            with ids.lock:                      # no frame may see the identity half-deleted
                g.delete(ident)
                ids.identity_removed(ident)
            self._done(f"Deleted {nm}", "info")

    @Slot(int)
    def removeTemplate(self, tid):
        if self.gallery:
            self.gallery.delete_template(int(tid))
            self._gal_version = -1

    @Slot(int, result="QVariantMap")
    def person(self, ident):
        g = self.gallery
        if not g or ident not in g.names:
            return {}
        st = g.stats.get(ident, {})
        tpl = [dict(tid=r[0], q=round(r[1] or 0, 2), source=r[4] or "") for r in g.templates_of(ident)]
        return dict(id=ident, name=g.names[ident], unnamed=g.auto[ident], count=len(tpl),
                    avatar=g.avatar(ident) or 0, strength=g.strength(ident), coverage=g.coverage(ident),
                    lastSeen=relative(g.last_seen.get(ident, 0)), color=color_for(ident), templates=tpl,
                    seen=int(st.get("seen", 0)), kept=int(st.get("kept", 0)), upgrade=int(st.get("upgrade", 0)),
                    redundant=int(st.get("redundant", 0)), saturated=int(st.get("saturated", 0)),
                    blurry=int(sum(st.get(k, 0) for k in ("blurry", "truncated", "exposure", "low_quality"))),
                    occluded=int(st.get("occluded", 0)), eyesClosed=int(st.get("eyes_closed", 0)),
                    crowded=int(st.get("crowded", 0)), inconsistent=int(st.get("inconsistent", 0)),
                    removed=int(st.get("removed", 0)))

    @Slot(str, int, result="QVariantList")
    def nameSuggestions(self, prefix, exclude):
        g = self.gallery
        if not g or not prefix.strip():
            return []
        p = prefix.strip().lower()
        out = [dict(id=i, name=n, avatar=g.avatar(i) or 0) for i, n in list(g.names.items())
               if not g.auto.get(i, True) and i != exclude and n.lower().startswith(p)]
        return sorted(out, key=lambda d: d["name"].lower())[:5]

    @Slot(result="QVariantList")
    def namedPeople(self):
        g = self.gallery
        if not g:
            return []
        return sorted((dict(id=i, name=n, avatar=g.avatar(i) or 0) for i, n in list(g.names.items())
                       if not g.auto.get(i, True)), key=lambda d: d["name"].lower())

    @staticmethod
    def _audit_text(res):
        if not res:
            return ""
        if not res.get("removed"):
            return f"Checked {res['checked']} photos - all good"
        names = {"occluded": "covered", "blurry": "blurry", "truncated": "cut off", "eyes_closed": "eyes closed",
                 "crowded": "another face", "low_quality": "low quality", "exposure": "badly lit",
                 "inconsistent": "inconsistent"}
        parts = ", ".join(f"{v} {names.get(k, k)}" for k, v in sorted(res["reasons"].items(), key=lambda kv: -kv[1]))
        return f"Removed {res['removed']} of {res['checked']} photos ({parts})"

    @Slot()
    def runAudit(self):
        if self.engine and not self.engine.audit_state.get("running"):
            threading.Thread(target=self.engine.run_audit, daemon=True, name="audit").start()

    @Slot(str, "QVariant")
    def setSetting(self, key, value):
        self.cfg.save_setting(key, value)
        if key == "strictness":
            self._apply_strictness()
        if key == "group_unknowns" and self.engine:
            self.engine.clusterer.wake.set()
        if key in ("yolo_model", "yolo_imgsz") and self.engine:
            try:
                self.engine.set_person_model(self.cfg.yolo_model, self.cfg.yolo_imgsz)
            except Exception:
                log.exception("body detector switch failed")
        if key == "mirror" and self.engine:
            self.engine.camera.mirror = bool(value) and self.engine.camera.source.isdigit()
        target = self._switch_target if self._switching else (self.engine.camera.source if self.engine else "")
        if key == "long_range" and self.engine and is_local(target.partition("|")[0]):
            if self._switching:
                self._reopen_pending = True           # applied when the switch in progress has finished
            else:
                self.setCamera(self.cfg.source)       # reopen the camera in the other mode
        if self.services:
            try:
                live = self.services.on_setting(key, value)
            except Exception:
                log.exception("services could not apply %s", key)
                live = False
            if key == "http_enable" and bool(value) and not live:
                err = (getattr(self.services, "errors", None) or {}).get("http", "")
                self.toast.emit(f"Web viewer couldn't start{': ' + mask_text(err)[:80] if err else ''}", "info")
        self.settingsChanged.emit()

    def _apply_strictness(self):
        a, s = STRICTNESS.get(self.cfg.strictness, STRICTNESS["balanced"])
        self.cfg.t_accept, self.cfg.t_strong = a, s

"""ServicesBridge: the QML face of the event services (context property "svc"; docs/EXTENSIONS_SPEC.md §14.1, §19.4).

`bridge.services` (service.runtime.Services) is read lazily: it is None until the engine has booted, and stays
None when the services failed to start. Every property then has an empty / default value of the same shape, so the
pages render and say what is missing.

UI thread (a 400 ms QTimer, `tick()`):
    - drains a bus Subscription(300) into `events` (append-only, capped at 200 rows; notice / warn events and
      rule_fired also become toasts, at most one per 3 s) and the toast-notifier deque (rules `notify: toast`)
    - resyncs `places` when the Placement version, the mirror or the frozen still changes: live display-normalised
      outlines (poly / line, for ZoneOverlay) plus the same outlines on the still (spoly / sline, for the editors)
    - polls the place-proposal Future, the vocabulary revision, the newest scene detections and the state maps
Writes (PlacesStore / VocabStore) run in order on one worker thread; the SQLite leaderboard on its own short-lived
thread every 30 s. Their results and user-facing errors come back through the timer (toasts). Slots never block.

Coordinates: every outline handed to QML is normalised to the displayed picture (mirrored when the camera is).
Edits on the still are mapped back with the still's own placement (its H and mirror at capture time), so a view
that was realigned after the capture still edits the right places.

Image providers: PlacesImages ("places": still / ref) and VocabImages ("vocab": <entry id> crop thumbnails).
Never imports faceengine.engine.
"""
from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Property, Signal, Slot
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtQuick import QQuickImageProvider

from .bridge import KeyedModel, relative

log = logging.getLogger("faceengine.gui.services")

TICK_MS = 400
EVENTS_MAX = 200                      # rows kept in the events model
SUB_MAXLEN = 300                      # bus subscription buffer
TOAST_GAP_S = 3.0                     # at most one event toast per this
BOARD_S = 30.0                        # leaderboard refresh
TIME_REFRESH_S = 15.0                 # relative times in the events list
PLUGINS_S = 2.0
PROPOSE_TIMEOUT_S = 30.0
STILL_MAX_W = 1280                    # image://places/still is downscaled to this width
OBJECTS_STALE_MIN_S = 4.0             # detections older than max(this, 2.5 passes) are not drawn
STILL_SCENE_MAX_AGE_S = 5.0           # a still is frozen on the last scene-analysed frame when it is this fresh
BOARD_METRICS = ("phone_minutes", "couch_hours", "fridge_visits")
DEFAULT_QUAD = [[0.38, 0.36], [0.62, 0.36], [0.62, 0.64], [0.38, 0.64]]
DEFAULT_LINE = [[0.36, 0.62], [0.64, 0.62]]
PROPOSAL_KINDS = ("door", "zone", "couch", "bed", "fridge")
FILTERS = ("all", "people", "places", "activity", "system")

# event category -> (filter group, icon)
_GROUP = {"presence": ("people", "people"), "identity": ("people", "face"), "place": ("places", "door"),
          "behaviour": ("activity", "walk"), "scene": ("system", "cube"), "health": ("system", "bolt"),
          "service": ("system", "info"), "rules": ("system", "bell")}
_ACTIVITY_SCENE = ("object_appeared", "object_gone")
_KIND_COLOR = {"door": "#FF9F0A", "line": "#FF9F0A", "couch": "#BF5AF2", "bed": "#BF5AF2", "fridge": "#40C8E0"}
_ZONE_COLOR = "#0A84FF"
_OBJ_COLOR = {"builtin": "#64D2FF", "text": "#30D158", "visual": "#BF5AF2"}
_KIND_ICON = {"door": "door", "line": "line", "couch": "couch", "bed": "couch", "fridge": "fridge"}
_TOASTS: deque = deque(maxlen=20)     # (rule, title, text) from the "toast" notifier (notify thread -> UI timer)


# ---------------------------------------------------------------------------------------------- pure helpers
def register_toast_notifier() -> bool:
    """Register NOTIFIERS["toast"] once (rules can then `notify: toast`); delivered even in dry-run mode."""
    try:
        from ..events.notify import Notifier
        from ..plugins import NOTIFIERS
    except Exception:
        log.exception("toast notifier unavailable")
        return False
    if "toast" in NOTIFIERS:
        return True

    class ToastNotifier(Notifier):
        """Shows the message as a toast in the desktop app."""
        bypass_dry_run = True

        def send(self, msg) -> None:
            _TOASTS.append((str(getattr(msg, "rule", "") or ""), str(getattr(msg, "title", "") or ""),
                            str(getattr(msg, "text", "") or "")))

    try:
        NOTIFIERS.register("toast")(ToastNotifier)
    except ValueError:                                   # registered meanwhile by someone else
        pass
    return True


def device_label(dev: str | None) -> str:
    """A backends device string as the UI names it: "ov:GPU.0" -> "iGPU", "trt:0" -> "RTX · TensorRT"."""
    d = str(dev or "").lower()
    if not d:
        return ""
    if "trt" in d or "tensorrt" in d:
        return "RTX · TensorRT"
    if "npu" in d:
        return "NPU"
    if "gpu" in d:
        return "iGPU"
    if "cuda" in d:
        return "RTX"
    if "cpu" in d:
        return "CPU"
    return str(dev)


def behaviour_selection(spec: str, names: list[str]) -> set[str]:
    """The behaviour names a `behaviours` spec selects ("all", "all,-x", "a,b", "none"), as Registry.select."""
    chosen: list[str] = []
    known = set(names)
    for term in str(spec or "").split(","):
        term = term.strip()
        if not term or term.lower() == "none":
            continue
        if term.lower() == "all":
            chosen += [n for n in names if n not in chosen]
            continue
        neg = term.startswith("-")
        name = term[1:].strip() if neg else term
        if name not in known:
            continue
        if neg:
            chosen = [n for n in chosen if n != name]
        elif name not in chosen:
            chosen.append(name)
    return set(chosen)


def behaviour_spec(enabled: set[str], names: list[str]) -> str:
    """The canonical spec for a selection: "all" or "all,-x,-y" (new plugins are then on by default)."""
    off = [n for n in names if n not in enabled]
    if names and len(off) == len(names):
        return "none"
    return "all" + "".join(f",-{n}" for n in off)


def event_group(ev) -> tuple[str, str]:
    """(filter group, icon) of an Event: people | places | activity | system."""
    from ..events.model import EVENT_TYPES
    et = EVENT_TYPES.get(getattr(ev, "type", ""))
    cat = et.category if et is not None else "service"
    if ev.type in _ACTIVITY_SCENE:
        return "activity", "cube"
    return _GROUP.get(cat, ("system", "info"))


def _fmt_s(s: float) -> str:
    s = max(0.0, float(s))
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        m, r = divmod(int(round(s)), 60)
        return f"{m} min" + (f" {r} s" if r and m < 10 else "")
    return f"{s / 3600:.1f} h"


def event_detail(ev) -> str:
    """The secondary line of an event row: duration / place / confidence / reason, whatever the event has."""
    parts: list[str] = []
    d = ev.data or {}
    if ev.place_name and ev.type not in ("zone_entered", "zone_left", "zone_dwell", "door_crossed", "line_crossed"):
        parts.append(str(ev.place_name))
    if ev.duration is not None and ev.type not in ("person_left_view", "zone_left", "behaviour_ended",
                                                   "source_recovered", "pipeline_recovered", "zone_dwell"):
        parts.append(_fmt_s(ev.duration))
    near = d.get("near_name")
    if near:
        parts.append(f"near {near}")
    if ev.conf is not None and ev.type in _ACTIVITY_SCENE:
        parts.append(f"{float(ev.conf) * 100:.0f}%")
    for k in ("reason", "error", "method"):
        v = d.get(k)
        if v and isinstance(v, (str, int, float)) and f"({v})" not in str(d.get("_title", "")):
            parts.append(str(v))
            break
    if ev.place_kind and not parts:
        parts.append(str(ev.place_kind).replace("_", " ").capitalize())
    if not parts:
        from ..events.model import EVENT_TYPES
        et = EVENT_TYPES.get(ev.type)
        parts.append((et.category if et else "event").capitalize())
    return " · ".join(parts)[:160]


def event_title(ev, render) -> str:
    """The feed title: the type's template with behaviour names readable ("phone_use" -> "phone use") and no
    dangling ":" when an optional field is empty ("Object detector ok: ")."""
    from dataclasses import replace
    if isinstance(ev.what, str) and "_" in ev.what:
        ev = replace(ev, what=ev.what.replace("_", " "))
    t = render(ev).strip()
    return t[:-1].rstrip() if t.endswith(":") else t


def inside_below(line_ref) -> str:
    """The `inside` side ("left" / "right" of p0 -> p1, y down) that lies below the line: the room side of a
    door threshold drawn at the bottom of the door."""
    p = np.asarray(line_ref, np.float64).reshape(2, 2)
    dx, dy = p[1] - p[0]
    return "left" if -dx > 0 else "right"         # left normal = (dy, -dx): its y is -dx


def flip_side(side: str) -> str:
    return "right" if side == "left" else "left"


def _bottom_edge(poly_ref) -> np.ndarray:
    """The two lowest corners of an outline, left -> right (the door threshold propose_from_detections uses)."""
    p = np.asarray(poly_ref, np.float32).reshape(-1, 2)
    b = p[np.argsort(p[:, 1])[-2:]]
    return b[np.argsort(b[:, 0])].astype(np.float32)


def unique_name(base: str, taken) -> str:
    low = {str(t).casefold() for t in taken}
    if base.casefold() not in low:
        return base
    n = 2
    while f"{base} {n}".casefold() in low:
        n += 1
    return f"{base} {n}"


def _pts(a) -> list:
    if a is None:
        return []
    return [[round(float(x), 5), round(float(y), 5)] for x, y in np.asarray(a, np.float64).reshape(-1, 2)]


def _clean_pts(pts, n_min: int, n_max: int) -> np.ndarray:
    """Points from QML ([[x, y], ...] or [{x, y}]) as an Nx2 float32 array; ValueError when unusable."""
    out = []
    try:
        for p in list(pts or []):
            if isinstance(p, dict):
                out.append((float(p.get("x")), float(p.get("y"))))
            else:
                out.append((float(p[0]), float(p[1])))
    except (TypeError, ValueError, IndexError, KeyError):
        raise ValueError("That outline isn't valid.") from None
    a = np.asarray(out, np.float32).reshape(-1, 2)
    if not n_min <= len(a) <= n_max or not np.isfinite(a).all():
        raise ValueError("That outline isn't valid.")
    return a


def _qv(v: Any) -> Any:
    """A QML-safe copy: numpy scalars / arrays to python, tuples to lists, non-str dict keys to str."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _qv(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_qv(x) for x in v]
    if isinstance(v, float) and v != v:
        return None
    return v


def _bgr_qimage(img: np.ndarray, max_w: int = 0) -> QImage:
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] != 3:
        return QImage()
    h, w = a.shape[:2]
    if max_w and w > max_w:
        a = cv2.resize(a, (max_w, max(1, round(h * max_w / w))), interpolation=cv2.INTER_AREA)
        h, w = a.shape[:2]
    a = np.ascontiguousarray(a, np.uint8)
    return QImage(a.data, w, h, int(a.strides[0]), QImage.Format.Format_BGR888).copy()


def _first(e: BaseException) -> str:
    s = str(getattr(e, "reason", "") or e).strip()
    return s.splitlines()[0][:160] if s else type(e).__name__


class _Still:
    """The frozen frame the Places / Objects pages edit on, with the placement it was captured under."""

    def __init__(self, frame: np.ndarray, mirror: bool, H: np.ndarray, boxes: list, version: int,
                 src_id: int | None = None, objects=()):
        self.frame = frame
        self.mirror = bool(mirror)
        self.H = np.asarray(H, np.float64).reshape(3, 3).copy()
        self.boxes = boxes
        self.version = version
        self.wall = time.time()
        self.qimage: QImage | None = None
        self.src_id = src_id                    # id() of the camera it was taken from (cleared on a source switch)
        self.objects = tuple(objects)           # scene detections of exactly this frame (empty when none matched)

    @property
    def placement(self) -> SimpleNamespace:
        return SimpleNamespace(H=self.H, mirror=self.mirror)


# ---------------------------------------------------------------------------------------------- the bridge
class ServicesBridge(QObject):
    """See the module docstring. `inline=True` runs writes synchronously (tests); `timer=False` leaves ticking to
    the caller."""

    stateChanged = Signal()
    boardChanged = Signal()
    vocabChanged = Signal()
    pluginsChanged = Signal()

    def __init__(self, bridge, parent=None, inline: bool = False, timer: bool = True,
                 clock: Callable[[], float] = time.monotonic):
        super().__init__(parent)
        self.bridge = bridge
        self.cfg = getattr(bridge, "cfg", None)
        self.clock = clock
        self.inline = inline
        self.eventsModel = KeyedModel(["type", "title", "detail", "time", "icon", "level", "category", "group",
                                       "name", "ident", "place", "wall"])
        self.placesModel = KeyedModel(["name", "kind", "poly", "line", "inside", "spoly", "sline", "sinside",
                                       "confirmed", "needsReview", "color", "zone", "crossing", "icon", "label"])
        self.proposalsModel = KeyedModel(["cls", "kind", "kindIndex", "poly", "line", "inside", "conf", "name",
                                          "color"])
        roles = ["name", "kind", "enabled", "userEnabled", "required", "reason", "events", "active", "state",
                 "stateKind", "stateText", "examples", "thumb", "order", "conf"]
        self.vocabModel = KeyedModel(roles)
        self.vocabCommonModel = KeyedModel(roles)
        self.vocabWordsModel = KeyedModel(roles)
        self.vocabObjectsModel = KeyedModel(roles)
        self.objectsModel = KeyedModel(["cls", "name", "conf", "x1", "y1", "x2", "y2", "kind", "entryId", "color"])
        self.stillObjectsModel = KeyedModel(["cls", "name", "conf", "x1", "y1", "x2", "y2", "kind", "entryId",
                                             "color"])
        self._svc_seen: Any = False
        self._sub = None
        self._ev_rows: deque = deque(maxlen=EVENTS_MAX)
        self._ev_n = 0
        self._ev_dirty = False
        self._ev_time_t = 0.0
        self._filter = "all"
        self._toast_t = -1e18
        self._results: deque = deque()
        self._dirty = False
        self._still: _Still | None = None
        self._still_n = 0
        self._editing = False
        self._pl_key: Any = None
        self._props: dict[str, Any] = {}
        self._prop_line_set: set[str] = set()     # proposals whose door line the user dragged by hand
        self._prop_n = 0
        self._prop_fut = None
        self._prop_t = 0.0
        self._shifted_wall = 0.0
        self._vocab_rev: Any = None
        self._common_order: list[str] = []
        self._common_on = 0
        self._vstate_counts = (0, 0)
        self._lat_seen: Any = None
        self._obj_shown = False
        self._board: dict = self._empty_board()
        self._board_t = -1e18
        self._board_pending: dict | None = None
        self._board_busy = False
        self._plugins: list = []
        self._plugins_t = -1e18
        self._state: dict = self._default_state()
        self._health: dict = {}
        self._vstate: dict = self._default_vstate()
        self._pool = None if inline else concurrent.futures.ThreadPoolExecutor(max_workers=1,
                                                                              thread_name_prefix="svc-write")
        self._closed = False
        register_toast_notifier()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        if timer:
            self.timer.start(TICK_MS)

    # ------------------------------------------------------------------ models / properties
    @Property(QObject, constant=True)
    def events(self):
        return self.eventsModel

    @Property(QObject, constant=True)
    def places(self):
        return self.placesModel

    @Property(QObject, constant=True)
    def proposals(self):
        return self.proposalsModel

    @Property(QObject, constant=True)
    def vocab(self):
        return self.vocabModel

    @Property(QObject, constant=True)
    def vocabCommon(self):
        return self.vocabCommonModel

    @Property(QObject, constant=True)
    def vocabWords(self):
        return self.vocabWordsModel

    @Property(QObject, constant=True)
    def vocabObjects(self):
        return self.vocabObjectsModel

    @Property(QObject, constant=True)
    def sceneObjects(self):
        return self.objectsModel

    @Property(QObject, constant=True)
    def stillObjects(self):
        """Detections of exactly the frozen still's frame (empty when the still is not a scene-analysed frame)."""
        return self.stillObjectsModel

    @Property("QVariantMap", notify=stateChanged)
    def state(self):
        return self._state

    @Property("QVariantMap", notify=stateChanged)
    def health(self):
        return self._health

    @Property("QVariantMap", notify=vocabChanged)
    def vocabState(self):
        return self._vstate

    @Property("QVariantMap", notify=boardChanged)
    def board(self):
        return self._board

    @Property("QVariantList", notify=pluginsChanged)
    def plugins(self):
        return self._plugins

    # ------------------------------------------------------------------ defaults
    @staticmethod
    def _default_state() -> dict:
        return {"ready": False, "eventsOn": False, "scene": {"state": "off", "reason": "", "device": "",
                                                              "deviceLabel": "", "hz": 0.0, "progress": ""},
                "align": {"status": "unaligned", "inliers": 0, "shiftedAgo": "", "text": "Places unavailable"},
                "stillVersion": 0, "hasStill": False, "stillW": 16, "stillH": 9, "refVersion": 0,
                "editing": False, "webUrl": "", "proposing": False, "placeCount": 0, "needsReference": False,
                "placesReady": False, "errors": []}

    @staticmethod
    def _default_vstate() -> dict:
        return {"ready": False, "state": "off", "label": "Starting…", "detail": "", "busy": False, "count": 0,
                "device": "", "deviceLabel": "", "hz": 0.0, "elapsed": 0, "wordsSetup": "", "command": "",
                "warning": "", "canOptimize": False, "commonOn": 0, "commonTotal": 0}

    @staticmethod
    def _empty_board() -> dict:
        return {"ready": False, "phone_minutes": [], "couch_hours": [], "fridge_visits": []}

    # ------------------------------------------------------------------ plumbing
    def _services(self):
        return getattr(self.bridge, "services", None)

    def _engine(self):
        return getattr(self.bridge, "engine", None)

    def _toast(self, text: str, kind: str = "info") -> None:
        try:
            self.bridge.toast.emit(str(text), kind)
        except Exception:
            log.debug("toast failed", exc_info=True)

    def _submit(self, what: str, fn: Callable[[], Any], ok: str | Callable[[Any], str | None] | None = None) -> None:
        """Run a store write off the UI thread (in order). ValueError messages are user-facing toasts."""
        def job():
            try:
                r = fn()
            except ValueError as e:
                self._results.append(("info", str(e) or f"Couldn't {what}"))
            except KeyError:
                self._results.append(("info", "That item no longer exists"))
            except Exception:
                log.exception("%s failed", what)
                self._results.append(("info", f"Couldn't {what} (see the log)"))
            else:
                msg = ok(r) if callable(ok) else ok
                if msg:
                    self._results.append(("success", msg))
            self._dirty = True
        if self.inline or self._pool is None:
            job()
            return
        try:
            self._pool.submit(job)
        except RuntimeError:                               # shut down
            pass

    @Slot()
    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.timer.stop()
        s = self._services()
        if self._sub is not None and s is not None and getattr(s, "bus", None) is not None:
            try:
                s.bus.unsubscribe(self._sub)
            except Exception:
                pass
        self._sub = None
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ the 400 ms tick
    @Slot()
    def tick(self) -> None:
        try:
            self._tick()
        except Exception:
            log.exception("services tick failed")

    def _tick(self) -> None:
        s = self._services()
        if s is not self._svc_seen:
            self._attach(s)
        self._drain_results()
        self._drain_toasts()
        try:
            self._check_still_source()
        except Exception:
            log.exception("still source check failed")
        if s is None:
            return
        now = self.clock()
        for step in (self._drain_events, self._sync_places, self._poll_proposals, self._sync_vocab,
                     self._sync_objects, self._update_state, self._update_board, self._update_plugins):
            try:
                step(s, now)
            except Exception:
                log.exception("services tick step %s failed", step.__name__)

    def _attach(self, s) -> None:
        old = self._svc_seen if self._svc_seen is not False else None
        if self._sub is not None and old is not None and getattr(old, "bus", None) is not None:
            try:
                old.bus.unsubscribe(self._sub)
            except Exception:
                pass
        self._sub = None
        self._svc_seen = s
        self._pl_key = self._vocab_rev = self._lat_seen = None
        self._board_t = self._plugins_t = -1e18
        if s is None:
            return
        bus = getattr(s, "bus", None)
        if bus is not None:
            self._sub = bus.subscribe(maxlen=SUB_MAXLEN)

    def _drain_results(self) -> None:
        while self._results:
            kind, text = self._results.popleft()
            self._toast(text, kind)

    def _drain_toasts(self) -> None:
        if not _TOASTS:
            return
        rule, title, text = _TOASTS.popleft()           # one per tick: the toasts stack on screen anyway
        self._toast_t = self.clock()
        self._toast(title if title and title != rule else (text or title), "info")

    # ------------------------------------------------------------------ events
    def _drain_events(self, s, now: float) -> None:
        sub = self._sub
        if sub is not None:
            evs = sub.get(0)
            for ev in evs:
                self._on_event(ev, now)
        if self._ev_dirty or now - self._ev_time_t >= TIME_REFRESH_S:
            self._ev_dirty = False
            self._ev_time_t = now
            self._sync_events()

    def _on_event(self, ev, now: float) -> None:
        from ..events.model import render_title
        if ev.level == "debug":
            return
        if ev.type == "landmarks_realigned":
            self._shifted_wall = float(ev.wall or time.time())
        group, icon = event_group(ev)
        title = event_title(ev, render_title)
        self._ev_n += 1
        from ..events.model import EVENT_TYPES
        et = EVENT_TYPES.get(ev.type)
        self._ev_rows.append(dict(key=self._ev_n, type=ev.type, title=title, detail=event_detail(ev), time="",
                                  icon=icon, level=ev.level, category=et.category if et else "",
                                  group=group, name=ev.name or "", ident=int(ev.identity or 0),
                                  place=ev.place_name or "", wall=float(ev.wall or time.time())))
        self._ev_dirty = True
        if (ev.level in ("notice", "warn") or ev.type == "rule_fired") and now - self._toast_t >= TOAST_GAP_S:
            self._toast_t = now
            self._toast(title, "info")

    def _sync_events(self) -> None:
        f = self._filter
        rows = [dict(r, time=relative(r["wall"])) for r in self._ev_rows if f == "all" or r["group"] == f]
        self.eventsModel.sync(rows, keep_order=True)

    @Slot(str)
    def setEventFilter(self, name: str) -> None:
        name = name if name in FILTERS else "all"
        if name != self._filter:
            self._filter = name
            self._sync_events()

    # ------------------------------------------------------------------ places
    def _mirror(self) -> bool:
        cam = getattr(self._engine(), "camera", None)
        return bool(getattr(cam, "mirror", False))

    def _sync_places(self, s, now: float) -> None:
        from ..scene.landmarks import kind_label, to_display
        store = getattr(s, "places", None)
        if store is None:
            if self.placesModel.count:
                self.placesModel.sync([])
            return
        mirror = self._mirror()
        st = self._still
        key = (store.version, mirror, st.version if st else 0, st.H.tobytes() if st else b"")
        if key == self._pl_key and not self._dirty:
            return
        self._dirty = False
        self._pl_key = key
        pl = store.placement(mirror)
        rows = []
        for lm in pl.landmarks:
            poly, line = pl.polys.get(lm.id), pl.lines.get(lm.id)
            if st is not None:
                spoly = to_display(lm.poly, st.H, st.mirror) if lm.poly is not None else None
                sline = to_display(lm.line, st.H, st.mirror) if lm.line is not None else None
                sinside = flip_side(lm.inside) if st.mirror else lm.inside
            else:
                spoly, sline, sinside = poly, line, flip_side(lm.inside) if mirror else lm.inside
            rows.append(dict(key=lm.id, name=lm.name, kind=lm.kind, poly=_pts(poly), line=_pts(line),
                             inside=flip_side(lm.inside) if mirror else lm.inside, spoly=_pts(spoly),
                             sline=_pts(sline), sinside=sinside, confirmed=bool(lm.confirmed),
                             needsReview=bool(lm.needs_review), color=_KIND_COLOR.get(lm.kind, _ZONE_COLOR),
                             zone=bool(lm.zone), crossing=bool(lm.crossing), icon=_KIND_ICON.get(lm.kind, "zone"),
                             label=kind_label(lm.kind)))
        self.placesModel.sync(rows, keep_order=True)
        self._sync_proposals()

    def _edit_placement(self, s):
        """The placement display points are mapped back through: the still's, else the live one."""
        if self._still is not None:
            return self._still.placement
        store = getattr(s, "places", None)
        return store.placement(self._mirror()) if store is not None else None

    def _store(self):
        s = self._services()
        store = getattr(s, "places", None) if s is not None else None
        if store is None:
            self._toast("Places aren't available (see the log)")
        return store

    @Slot()
    def captureStill(self) -> None:
        """Freeze the newest camera frame (+ its placement) for editing: image://places/still?v=N."""
        self.freezeStill(True)

    @Slot(bool)
    def freezeStill(self, prefer_scene: bool) -> None:
        """Freeze a frame for editing. prefer_scene: use the object detector's last analysed frame when it is fresh,
        so its boxes fit the picture exactly (click-to-track); otherwise the newest frame, i.e. exactly what the live
        view shows at the moment the user pressed (drag-a-box on the live Objects page)."""
        eng = self._engine()
        res = getattr(eng, "result", None)
        frame = getattr(res, "frame", None)
        if eng is None or frame is None:
            self._toast("No camera picture yet - try again in a moment")
            return
        s = self._services()
        # prefer the frame the object detector last analysed, so its boxes (click-to-track) fit the picture exactly
        objects: tuple = ()
        pair = self._scene_pair(s, eng) if prefer_scene else None
        if pair is not None:
            lat, res = pair
            frame = res.frame
            objects = tuple(lat.objects)
        src = getattr(res, "src", None)
        mirror = bool(getattr(src if src is not None else eng.camera, "mirror", False))
        store = getattr(s, "places", None) if s is not None else None
        H = np.eye(3)
        if store is not None:
            try:
                H = np.asarray(store.placement(mirror).H, np.float64)
            except Exception:
                log.exception("placement for the still failed")
        boxes = [tuple(float(c) for c in v.box[:4]) for v in (getattr(res, "views", None) or ())
                 if getattr(v, "box", None) is not None]
        self._still_n += 1
        owner = src if src is not None else getattr(eng, "camera", None)
        self._still = _Still(np.array(frame, np.uint8, copy=True), mirror, H, boxes, self._still_n,
                             src_id=id(owner) if owner is not None else None, objects=objects)
        self.stillObjectsModel.sync(self._object_rows(objects, getattr(s, "vocab", None) if s is not None else None))
        self._pl_key = None
        if s is not None:
            self._sync_places(s, self.clock())
            self._update_state(s, self.clock())
        else:
            self._emit_state_still()

    @staticmethod
    def _scene_pair(s, eng):
        """(SceneResult, engine result) of the object detector's newest pass when it is recent and from the current
        camera, else None."""
        sc = getattr(s, "scene", None) if s is not None else None
        fn = getattr(sc, "latest_pair", None)
        if fn is None:
            return None
        try:
            pair = fn()
        except Exception:
            return None
        if pair is None:
            return None
        lat, res = pair
        cam = getattr(eng, "camera", None)
        if cam is not None and lat.src_id != id(cam):
            return None
        if time.time() - float(lat.wall) > STILL_SCENE_MAX_AGE_S:
            return None
        return pair

    @Slot(float)
    def refreshStill(self, max_age_s: float) -> None:
        """Capture a still when there is none or it is older than max_age_s (a page re-opened after a long gap)."""
        st = self._still
        if st is None or time.time() - st.wall > float(max_age_s):
            self.captureStill()

    @Slot()
    def releaseStill(self) -> None:
        """Back to live: drop the frozen still (Objects page after Track / Cancel)."""
        if self._still is None:
            return
        self._still = None
        self.stillObjectsModel.sync([])
        self._pl_key = None
        self._dirty = True
        self._emit_state_still()

    def _check_still_source(self) -> None:
        """Drop the still when the source switched: it shows the previous camera's picture."""
        st = self._still
        if st is None or st.src_id is None:
            return
        cam = getattr(self._engine(), "camera", None)
        if cam is None or id(cam) == st.src_id:
            return
        self._still = None
        self.stillObjectsModel.sync([])
        self._pl_key = None
        self._dirty = True
        self._emit_state_still()

    def _emit_state_still(self) -> None:
        st = self._still
        d = dict(self._state)
        d.update(stillVersion=st.version if st else 0, hasStill=st is not None,
                 stillW=int(st.frame.shape[1]) if st else 16, stillH=int(st.frame.shape[0]) if st else 9)
        if d != self._state:
            self._state = d
            self.stateChanged.emit()

    def still_qimage(self) -> QImage:
        st = self._still
        if st is None:
            return QImage()
        if st.qimage is None:
            st.qimage = _bgr_qimage(st.frame, STILL_MAX_W)
        return st.qimage

    def ref_qimage(self) -> QImage:
        s = self._services()
        store = getattr(s, "places", None) if s is not None else None
        ref = store.reference() if store is not None else None
        if ref is None:
            return QImage()
        img = ref.image
        if self._mirror():
            img = cv2.flip(np.asarray(img), 1)
        return _bgr_qimage(img, STILL_MAX_W)

    @Slot(bool)
    def setEditing(self, on: bool) -> None:
        self._editing = bool(on)

    @Slot()
    def proposePlaces(self) -> None:
        s = self._services()
        sc = getattr(s, "scene", None) if s is not None else None
        if sc is None:
            self._toast("Object detection is off: turn it on in Settings to find doors and furniture")
            return
        if self._prop_fut is not None:
            return
        if self._still is None:
            self.captureStill()
        try:
            self._prop_fut = sc.request_proposals()
        except Exception as e:
            self._toast(f"Can't look for places right now: {_first(e)}")
            return
        self._prop_t = self.clock()
        self._update_state(s, self._prop_t)

    def _poll_proposals(self, s, now: float) -> None:
        fut = self._prop_fut
        if fut is None:
            return
        if not fut.done():
            if now - self._prop_t > PROPOSE_TIMEOUT_S:
                self._prop_fut = None
                fut.cancel()
                self._toast("Finding places took too long - try again")
            return
        self._prop_fut = None
        try:
            lms = list(fut.result() or [])
        except Exception as e:
            self._toast(f"Can't look for places right now: {_first(e)}")
            return
        self._prop_n += 1
        self._props = {f"p{self._prop_n}_{i}": lm for i, lm in enumerate(lms)}
        self._prop_line_set.clear()
        self._sync_proposals()
        if not lms:
            self._toast("No new doors or furniture found in view")
        else:
            self._toast(f"Found {len(lms)} suggestion{'s' if len(lms) != 1 else ''} - confirm the ones you want",
                        "success")

    def _sync_proposals(self) -> None:
        from ..scene.landmarks import kind_label, to_display
        st = self._still
        s = self._services()
        if st is not None:
            H, mirror = st.H, st.mirror
        else:
            store = getattr(s, "places", None) if s is not None else None
            if store is None:
                self.proposalsModel.sync([])
                return
            pl = store.placement(self._mirror())
            H, mirror = pl.H, pl.mirror
        rows = []
        for k, lm in self._props.items():
            kind = lm.kind if lm.kind in PROPOSAL_KINDS else "zone"
            rows.append(dict(key=k, cls=lm.cls or lm.kind, kind=kind, kindIndex=PROPOSAL_KINDS.index(kind),
                             poly=_pts(to_display(lm.poly, H, mirror)) if lm.poly is not None else [],
                             line=_pts(to_display(lm.line, H, mirror)) if lm.line is not None else [],
                             inside=flip_side(lm.inside) if mirror else (lm.inside or "left"),
                             conf=round(float(lm.conf or 0.0), 3), name=kind_label(kind),
                             color=_KIND_COLOR.get(kind, _ZONE_COLOR)))
        self.proposalsModel.sync(rows, keep_order=True)

    @Slot(str, str, str)
    def confirmProposal(self, key: str, name: str, kind: str) -> None:
        lm = self._props.get(key)
        store = self._store()
        if lm is None or store is None:
            return
        kind = kind if kind in PROPOSAL_KINDS else lm.kind

        def run():
            out = store.confirm(lm, name, kind)
            self._props.pop(key, None)
            self._prop_line_set.discard(key)
            return out
        self._submit("save that place", run, ok=lambda lm2: f"Added {lm2.name}")

    @Slot(str)
    def dismissProposal(self, key: str) -> None:
        self._prop_line_set.discard(key)
        if self._props.pop(key, None) is not None:
            self._sync_proposals()

    @Slot(str, "QVariantList")
    def setProposalPoints(self, key: str, pts) -> None:
        """Reshape a suggestion's outline. A door's threshold follows the new bottom edge (as the detector
        derived it) until its line is dragged by hand; a flipped inside side stays flipped."""
        from ..scene.landmarks import to_reference, validate_poly
        lm = self._props.get(key)
        s = self._services()
        pl = self._edit_placement(s) if s is not None else None
        if lm is None or pl is None:
            return
        try:
            lm.poly = validate_poly(to_reference(_clean_pts(pts, 3, 32), pl.H, pl.mirror))
        except ValueError as e:
            self._toast(str(e))
        else:
            if lm.line is not None and key not in self._prop_line_set:
                was_below = (lm.inside or "left") == inside_below(lm.line)
                lm.line = _bottom_edge(lm.poly)
                lm.inside = inside_below(lm.line) if was_below else flip_side(inside_below(lm.line))
        self._sync_proposals()

    @Slot(str, "QVariantList")
    def setProposalLine(self, key: str, pts) -> None:
        """Drag a suggested door's threshold endpoints (display-normalised); kept on Confirm."""
        from ..scene.landmarks import to_reference
        lm = self._props.get(key)
        s = self._services()
        pl = self._edit_placement(s) if s is not None else None
        if lm is None or pl is None or lm.line is None:
            return
        try:
            lm.line = np.asarray(to_reference(_clean_pts(pts, 2, 2), pl.H, pl.mirror), np.float32).reshape(2, 2)
        except ValueError as e:
            self._toast(str(e))
        else:
            self._prop_line_set.add(key)
        self._sync_proposals()

    @Slot(str)
    def flipProposal(self, key: str) -> None:
        """Swap which side of a suggested door is inside."""
        lm = self._props.get(key)
        if lm is not None and lm.line is not None:
            lm.inside = flip_side(lm.inside or "left")
            self._sync_proposals()

    @Slot(str)
    def addPlace(self, kind: str) -> None:
        """A new place in the middle of the picture: a quad (doors also get the bottom edge as threshold, a
        "line" is a tripwire alone)."""
        from ..scene.landmarks import apply_kind_defaults, kind_label, to_reference
        from ..scene.types import Landmark
        store = self._store()
        s = self._services()
        pl = self._edit_placement(s) if s is not None else None
        if store is None or pl is None:
            return
        kind = str(kind or "zone").strip().lower() or "zone"

        def run():
            names = [lm.name for lm in store.landmarks()]
            name = unique_name(kind_label(kind) if kind != "line" else "Tripwire", names)
            poly = None if kind == "line" else to_reference(DEFAULT_QUAD, pl.H, pl.mirror)
            lm = Landmark(id="", name=name, kind=kind, poly=poly, source="manual", confirmed=True)
            if kind in ("door", "line"):
                pts = [DEFAULT_QUAD[3], DEFAULT_QUAD[2]] if kind == "door" else DEFAULT_LINE
                lm.line = to_reference(pts, pl.H, pl.mirror)
                lm.inside = inside_below(lm.line)
            apply_kind_defaults(lm, kind)
            return store.upsert(lm)
        self._submit("add a place", run, ok=lambda lm: f"Added {lm.name}: drag its corners to fit")

    @Slot(str, "QVariantList")
    def setPoints(self, pid: str, pts) -> None:
        store = self._store()
        s = self._services()
        pl = self._edit_placement(s) if s is not None else None
        if store is None or pl is None:
            return
        try:
            a = _clean_pts(pts, 3, 32)
        except ValueError as e:
            self._toast(str(e))
            return
        self._submit("move that outline", lambda: store.set_points(pid, a, placement=pl))

    @Slot(str, "QVariantList")
    def setLine(self, pid: str, pts) -> None:
        store = self._store()
        s = self._services()
        pl = self._edit_placement(s) if s is not None else None
        if store is None or pl is None:
            return
        try:
            a = _clean_pts(pts, 2, 2)
        except ValueError as e:
            self._toast(str(e))
            return
        self._submit("move that line", lambda: store.set_line(pid, a, placement=pl))

    @Slot(str)
    def flipDoor(self, pid: str) -> None:
        store = self._store()
        if store is not None:
            self._submit("flip that door", lambda: store.flip_inside(pid))

    @Slot(str, str)
    def renamePlace(self, pid: str, name: str) -> None:
        store = self._store()
        if store is not None:
            self._submit("rename that place", lambda: store.rename(pid, name))

    @Slot(str, str)
    def setPlaceKind(self, pid: str, kind: str) -> None:
        store = self._store()
        if store is not None:
            self._submit("change that place", lambda: store.set_kind(pid, kind))

    @Slot(str)
    def deletePlace(self, pid: str) -> None:
        store = self._store()
        if store is None:
            return
        lm = store.get(pid)
        self._submit("delete that place", lambda: store.remove(pid),
                     ok=f"Deleted {lm.name}" if lm is not None else None)

    @Slot()
    def setReference(self) -> None:
        """The frozen still becomes the reference view (captured first when there is none)."""
        store = self._store()
        if store is None:
            return
        if self._still is None:
            self.captureStill()
        st = self._still
        if st is None:
            return

        def run():
            # set_reference bakes the store's CURRENT H into the outlines; the reference image is the still, so
            # bake the still's H (the view may have been realigned since the capture)
            if not np.allclose(store.H(), st.H, atol=1e-9):
                store.set_alignment(st.H, "ok")
            store.set_reference(st.frame, st.mirror, st.boxes)
            st.H = np.eye(3)                       # the still IS the reference now
            self._pl_key = None
        self._submit("set the reference view", run, ok="Reference set: places now follow camera moves")

    @Slot()
    def realignNow(self) -> None:
        s = self._services()
        al = getattr(getattr(s, "scene", None), "aligner", None) if s is not None else None
        if al is None:
            self._toast("View alignment isn't running")
            return
        try:
            al.request()
            self._toast("Re-checking the view…")
        except Exception:
            log.exception("realign request failed")

    # ------------------------------------------------------------------ vocabulary (§19.4)
    def _vocab(self):
        s = self._services()
        v = getattr(s, "vocab", None) if s is not None else None
        if v is None:
            self._toast("The object list isn't available (see the log)")
        return v

    @staticmethod
    def _entry_state(e: dict) -> tuple[str, str]:
        st = str(e.get("state") or "")
        if st.startswith("needs setup"):
            return "setup", "Needs setup"
        if st.startswith("error"):
            return "error", st.partition(":")[2].strip()[:80] or "Couldn't learn it"
        if st == "pending":
            return "pending", "Learning…"
        return "", ""

    def _sync_vocab(self, s, now: float, force: bool = False) -> None:
        v = getattr(s, "vocab", None)
        if v is None:
            return
        # without a rebuilder (object detection off at start-up) nothing learns a new entry: say so, not "Learning…"
        learner = getattr(s, "rebuilder", None) is not None
        rev = (v.entries_rev(), learner)
        if rev == self._vocab_rev and not force:
            return
        self._vocab_rev = rev
        entries = v.entries()
        rows = []
        for e in entries:
            sk, stext = self._entry_state(e)
            if sk == "pending" and not learner:
                sk, stext = "off", "Turn on object detection to learn it"
            rows.append(dict(key=e["id"], name=e["name"], kind=e["kind"], enabled=bool(e.get("enabled")),
                             userEnabled=bool(e.get("user_enabled")), required=bool(e.get("required")),
                             reason=e.get("reason") or "", events=bool(e.get("events")), active=bool(e.get("active")),
                             state=e.get("state") or "", stateKind=sk, stateText=stext,
                             examples=int(e.get("examples", 0) or 0),
                             thumb=f"{e['id']}?v={int(e.get('examples', 0) or 0)}", order=0,
                             conf=float(e.get("conf") or 0.0)))           # 0 = the global scene_conf
        common = [r for r in rows if r["kind"] == "builtin"]
        known = set(self._common_order)
        ids = {r["key"] for r in common}
        if not self._common_order:
            self._resort(common)
        else:
            self._common_order = [k for k in self._common_order if k in ids] + \
                                 [r["key"] for r in common if r["key"] not in known]
        rank = {k: i for i, k in enumerate(self._common_order)}
        for r in common:
            r["order"] = rank.get(r["key"], 0)
        common.sort(key=lambda r: r["order"])
        self.vocabModel.sync(rows, keep_order=True)
        self.vocabCommonModel.sync(common, keep_order=True)
        self.vocabWordsModel.sync([r for r in rows if r["kind"] == "text"], keep_order=True)
        self.vocabObjectsModel.sync([r for r in rows if r["kind"] == "visual"], keep_order=True)
        self._vstate_counts = (sum(1 for r in common if r["enabled"]), len(common))

    def _resort(self, common: list[dict]) -> None:
        on = [r["key"] for r in common if r["enabled"]]
        off = [r["key"] for r in common if not r["enabled"]]
        self._common_order = on + off
        self._common_on = len(on)

    @Slot()
    def resortVocab(self) -> None:
        """Enabled common things first (called when the Objects page is shown, so rows never jump under a click)."""
        common = [dict(key=x["key"], enabled=x["enabled"]) for x in self.vocabCommonModel.items()]
        if not common:
            return
        self._resort(common)
        s = self._services()
        if s is not None:
            self._sync_vocab(s, self.clock(), force=True)
            self._update_vstate(s)

    @Slot(str, bool)
    def setVocabEnabled(self, eid: str, on: bool) -> None:
        v = self._vocab()
        if v is not None:
            self._submit("change the object list", lambda: v.set_enabled(eid, bool(on)))

    @Slot(str, bool)
    def setVocabEvents(self, eid: str, on: bool) -> None:
        v = self._vocab()
        if v is not None:
            self._submit("change that object", lambda: v.set_events(eid, bool(on)),
                         ok=None)

    @Slot(str, float)
    def setVocabConf(self, eid: str, conf: float) -> None:
        """Per-entry confidence (0.01..0.99); 0 or less = back to the global scene_conf. No rebuild needed: the
        detector re-reads per-class confidence on the next vocabulary version."""
        v = self._vocab()
        if v is None:
            return
        c = None if conf is None or float(conf) <= 0 else float(conf)
        self._submit("change that object's confidence", lambda: v.set_conf(eid, c), ok=None)

    def _learns(self) -> bool:
        """True when a VocabRebuilder runs (object detection was on at start-up), so new entries get learnt."""
        s = self._services()
        return s is not None and getattr(s, "rebuilder", None) is not None

    @Slot(str)
    def addVocabText(self, name: str) -> None:
        v = self._vocab()
        if v is None:
            return
        clean = " ".join(str(name or "").split())
        ok = (f"Looking for “{clean}” - the detector updates in the background" if self._learns() else
              f"Saved “{clean}” - turn on object detection to start looking for it")
        self._submit("add that word", lambda: v.add_text(clean), ok=ok)

    @Slot(str, float, float, float, float)
    def addVisualPrompt(self, name: str, x1: float, y1: float, x2: float, y2: float) -> None:
        """Track the object in the box (normalised to the still) as `name`."""
        v = self._vocab()
        st = self._still
        if v is None:
            return
        if st is None:
            self._toast("Capture the view first, then drag a box around the object")
            return
        clean = " ".join(str(name or "").split())
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        ok = (f"Tracking “{clean}” - learning it in the background (about a minute)" if self._learns() else
              f"Saved “{clean}” - turn on object detection to learn and track it")
        self._submit("track that object", lambda: v.add_visual(clean, st.frame, box), ok=ok)

    @Slot(str, str)
    def renameVocab(self, eid: str, name: str) -> None:
        v = self._vocab()
        if v is not None:
            self._submit("rename that object", lambda: v.rename(eid, name))

    @Slot(str)
    def removeVocab(self, eid: str) -> None:
        v = self._vocab()
        if v is None:
            return
        e = v.get(eid)
        self._submit("remove that object", lambda: v.remove(eid),
                     ok=f"Stopped looking for “{e['name']}”" if e else None)

    @Slot()
    def retryVocab(self) -> None:
        v = self._vocab()
        if v is not None:
            self._submit("retry", v.retry, ok="Trying again…")

    @Slot()
    def optimizeScene(self) -> None:
        s = self._services()
        rb = getattr(s, "rebuilder", None) if s is not None else None
        if rb is None:
            self._toast("The object list builder isn't running")
            return
        try:
            rb.optimize()
            self._toast("Optimizing for the RTX GPU: this takes a few minutes and briefly uses video memory")
        except Exception:
            log.exception("optimize failed")

    @Slot(str, result="QVariantList")
    def visualNames(self, prefix: str):
        s = self._services()
        v = getattr(s, "vocab", None) if s is not None else None
        if v is None:
            return []
        p = str(prefix or "").strip().casefold()
        try:
            names = v.visual_names()
        except Exception:
            return []
        out = [n for n in names if not p or n.casefold().startswith(p)]
        return [n for n in out if n.casefold() != p][:4]

    def vocab_qimage(self, eid: str) -> QImage:
        s = self._services()
        v = getattr(s, "vocab", None) if s is not None else None
        if v is None:
            return QImage()
        img = v.thumbnail(eid, 0, 88)
        return _bgr_qimage(img) if img is not None else QImage()

    # ------------------------------------------------------------------ detections
    def _sync_objects(self, s, now: float) -> None:
        sc = getattr(s, "scene", None)
        lat = getattr(sc, "latest", None) if sc is not None else None
        eng = self._engine()
        cam = getattr(eng, "camera", None)
        stale = lat is None or (cam is not None and lat.src_id != id(cam))
        if not stale:
            try:
                hz = float(sc.hz_eff)
            except Exception:
                hz = 1.0
            stale = time.time() - float(lat.wall) > max(OBJECTS_STALE_MIN_S, 2.5 / max(hz, 1e-3))
        if stale:
            if self._obj_shown:
                self._obj_shown = False
                self._lat_seen = None
                self.objectsModel.sync([])
            return
        if lat is self._lat_seen:
            return
        self._lat_seen = lat
        self._obj_shown = True
        self.objectsModel.sync(self._object_rows(lat.objects, getattr(s, "vocab", None)))

    @staticmethod
    def _object_rows(objects, v) -> list[dict]:
        rows, seen = [], {}
        for o in sorted(objects, key=lambda o: (o.cls, float(o.box[0]))):
            n = seen.get(o.cls, 0)
            seen[o.cls] = n + 1
            e = None
            if v is not None:
                try:
                    e = v.entry_for(o.cls)
                except Exception:
                    e = None
            kind = (e or {}).get("kind", "builtin")
            b = [float(x) for x in o.box[:4]]
            rows.append(dict(key=f"{o.cls}#{n}", cls=o.cls, name=(e or {}).get("name", o.cls),
                             conf=round(float(o.conf), 3), x1=max(0.0, b[0]), y1=max(0.0, b[1]), x2=min(1.0, b[2]),
                             y2=min(1.0, b[3]), kind=kind, entryId=(e or {}).get("id", o.cls),
                             color=_OBJ_COLOR.get(kind, _OBJ_COLOR["builtin"])))
        return rows

    # ------------------------------------------------------------------ state maps
    def _scene_map(self, s) -> dict:
        sc = getattr(s, "scene", None)
        if sc is None:
            return {"state": "off", "reason": "object detection is off", "device": "", "deviceLabel": "", "hz": 0.0,
                    "targetHz": 0.0, "slowed": False, "progress": "", "classes": 0}
        try:
            h = dict(sc.health())
        except Exception:
            h = {"state": str(getattr(sc, "state", "?")), "reason": str(getattr(sc, "reason", ""))}
        dev = str(h.get("device") or "")
        hz = round(float(h.get("hz_eff") or 0.0), 2)
        target = round(float(h.get("hz_target") or hz), 2)
        return {"state": str(h.get("state", "?")), "reason": str(h.get("reason") or ""), "device": dev,
                "deviceLabel": device_label(dev), "hz": hz, "targetHz": target,
                "slowed": bool(h.get("governed", True)) and hz < target * 0.95,
                "progress": str(h.get("progress") or ""), "classes": int(h.get("classes") or 0)}

    def _align_map(self, s) -> dict:
        store = getattr(s, "places", None)
        if store is None:
            return {"status": "unaligned", "inliers": 0, "shiftedAgo": "", "text": "Places unavailable"}
        status = store.status()
        al = getattr(getattr(s, "scene", None), "aligner", None)
        last = getattr(al, "last", None) or {}
        inliers = int(last.get("inliers", 0) or 0)
        ago = relative(self._shifted_wall) if self._shifted_wall else ""
        if status == "ok":
            text = f"Aligned · {inliers} matches" if inliers else "Aligned"
        elif status == "moved":
            text = f"View moved · re-aligned {ago}" if ago else "View moved · re-aligned"
        elif status == "lost":
            text = "Lost · review places"
        else:
            text = "No reference view yet" if not store.landmarks() else "Set a reference view"
        return {"status": status, "inliers": inliers, "shiftedAgo": ago, "text": text}

    def _update_state(self, s, now: float) -> None:
        store = getattr(s, "places", None)
        st = self._still
        try:
            web = s.web_url()
        except Exception:
            web = ""
        d = {"ready": True, "eventsOn": getattr(s, "bus", None) is not None and bool(getattr(s, "feed", None)),
             "scene": self._scene_map(s), "align": self._align_map(s),
             "stillVersion": st.version if st else 0, "hasStill": st is not None,
             "stillW": int(st.frame.shape[1]) if st else 16, "stillH": int(st.frame.shape[0]) if st else 9,
             "refVersion": int(getattr(store, "ref_version", 0) or 0), "editing": self._editing,
             "webUrl": web, "proposing": self._prop_fut is not None,
             "placeCount": self.placesModel.count, "placesReady": store is not None,
             "needsReference": bool(getattr(store, "needs_reference", False)) if store is not None else False,
             "errors": sorted(getattr(s, "errors", {}) or {})}
        hm = getattr(s, "health", None)
        health = {}
        if hm is not None:
            try:
                health = _qv(hm.snapshot())
            except Exception:
                log.debug("health snapshot failed", exc_info=True)
        changed = False
        if d != self._state:
            self._state = d
            changed = True
        if health != self._health:
            self._health = health
            changed = True
        if changed:
            self.stateChanged.emit()
        self._update_vstate(s)

    def _update_vstate(self, s) -> None:
        sm = self._state.get("scene") or self._scene_map(s)
        rb = getattr(s, "rebuilder", None)
        rst: dict = {}
        if rb is not None:
            try:
                rst = dict(rb.status())
            except Exception:
                rst = {}
        on, total = self._vstate_counts
        active = sum(1 for x in self.vocabModel.items() if x.get("active"))
        count = int(sm.get("classes") or 0) or active
        state, label, detail, command = "ok", "", "", ""
        rstate = str(rst.get("state") or "")
        busy = rstate in ("waiting", "embedding", "exporting") or sm["state"] == "rebuilding"
        if getattr(s, "scene", None) is None:
            state, label, detail = "off", "Object detection is off", "Turn it on in Settings › Events & service"
        elif busy:
            el = float(rst.get("elapsed_s") or 0.0)
            state, label = "busy", f"Updating… {el:.0f} s" if el >= 1 else "Updating…"
            detail = str(rst.get("text") or sm.get("progress") or "Building the new object list in the background")
        elif sm["state"] == "missing":
            state, label = "setup", "Needs setup"
            detail = sm["reason"] or "The object detector hasn't been set up yet"
            command = _command_in(detail)
        elif sm["state"] == "error":
            state, label, detail = "error", "Object detector error", sm["reason"]
        elif sm["state"] == "starting":
            state, label, detail = "busy", "Starting…", "The object detector loads a few seconds after start-up"
        elif rstate == "failed":
            state, label = "error", f"{count} things · update failed"
            detail = str(rst.get("last_error") or rst.get("text") or "")
        else:
            parts = [f"{count} thing{'s' if count != 1 else ''}"]
            if sm.get("deviceLabel"):
                parts.append(sm["deviceLabel"])
            if sm.get("hz"):
                parts.append(f"{sm['hz']:.1f} Hz")
            label = " · ".join(parts)
            detail = str(rst.get("warning") or "")
        words = str(rst.get("needs_setup") or "")
        d = {"ready": True, "state": state, "label": label, "detail": detail, "busy": state == "busy",
             "count": count, "device": sm.get("device", ""), "deviceLabel": sm.get("deviceLabel", ""),
             "hz": sm.get("hz", 0.0), "targetHz": sm.get("targetHz", 0.0), "slowed": bool(sm.get("slowed")),
             "sceneState": sm.get("state", "off"),
             "elapsed": int(float(rst.get("elapsed_s") or 0.0)), "wordsSetup": words,
             "command": command or words, "warning": str(rst.get("warning") or ""),
             "canOptimize": state == "ok" and rb is not None and "TensorRT" not in str(sm.get("deviceLabel")),
             "commonOn": self._common_on, "commonTotal": total, "enabledNow": on}
        if d != self._vstate:
            self._vstate = d
            self.vocabChanged.emit()

    # ------------------------------------------------------------------ leaderboard
    def _update_board(self, s, now: float) -> None:
        pend = self._board_pending
        if pend is not None:
            self._board_pending = None
            self._apply_board(pend)
        store = getattr(s, "store", None)
        if store is None or self._board_busy or now - self._board_t < BOARD_S:
            return
        self._board_t = now
        self._board_busy = True

        def run():
            out: dict = {}
            try:
                for m in BOARD_METRICS:
                    try:
                        out[m] = store.leaderboard(m)[:3]
                    except KeyError:
                        out[m] = []
            except Exception:
                log.exception("leaderboard failed")
            finally:
                self._board_pending = out
                self._board_busy = False
        if self.inline:
            run()
            self._apply_board(self._board_pending or {})
            self._board_pending = None
        else:
            threading.Thread(target=run, name="svc-board", daemon=True).start()

    def _apply_board(self, raw: dict) -> None:
        g = getattr(self.bridge, "gallery", None)
        board = {"ready": True}
        for m in BOARD_METRICS:
            rows = []
            for subj, name, value in raw.get(m, []) or []:
                ident = 0
                if isinstance(subj, str) and subj.startswith("id:"):
                    try:
                        ident = int(subj[3:])
                    except ValueError:
                        ident = 0
                avatar = 0
                if ident and g is not None:
                    try:
                        avatar = int(g.avatar(ident) or 0)
                    except Exception:
                        avatar = 0
                v = float(value)
                text = f"{v:.0f} min" if m == "phone_minutes" else f"{v:.1f} h" if m == "couch_hours" else f"{v:.0f}"
                rows.append({"name": str(name), "value": v, "text": text, "ident": ident, "avatar": avatar})
            board[m] = rows
        if board != self._board:
            self._board = board
            self.boardChanged.emit()

    # ------------------------------------------------------------------ plugins (behaviours)
    def _runner(self, s):
        feed = getattr(s, "feed", None)
        for a in getattr(feed, "analysers", None) or ():
            if hasattr(a, "plugins") and hasattr(a, "slots"):
                return a
        return None

    def _update_plugins(self, s, now: float, force: bool = False) -> None:
        if not force and now - self._plugins_t < PLUGINS_S:
            return
        self._plugins_t = now
        rows = []
        try:
            from ..plugins import BEHAVIOURS
        except Exception:
            return
        runner = self._runner(s)
        running: dict[str, dict] = {}
        if runner is not None:
            try:
                running = {r["name"]: r for r in runner.plugins()}
            except Exception:
                log.debug("plugins() failed", exc_info=True)
        names = BEHAVIOURS.names()
        wanted = behaviour_selection(getattr(self.cfg, "behaviours", "all"), names)
        for n in names:
            r = running.get(n, {})
            ran = bool(r.get("enabled")) if runner is not None else n in wanted
            state = str(r.get("state", "ok" if ran else "off"))
            rows.append({"name": n, "title": n.replace("_", " ").capitalize(), "enabled": n in wanted,
                         "running": ran, "state": state, "kind": str(r.get("kind", "")),
                         "reason": str(r.get("reason", "") or ""), "builtin": bool(r.get("builtin", True)),
                         "pending": (n in wanted) != ran})
        if rows != self._plugins:
            self._plugins = rows
            self.pluginsChanged.emit()

    @Slot(str, bool)
    def setPluginEnabled(self, name: str, on: bool) -> None:
        """Saved as cfg.behaviours ("all,-x,..."); applied on the next start."""
        from ..plugins import BEHAVIOURS
        names = BEHAVIOURS.names()
        sel = behaviour_selection(getattr(self.cfg, "behaviours", "all"), names)
        if on:
            sel.add(name)
        else:
            sel.discard(name)
        try:
            self.cfg.save_setting("behaviours", behaviour_spec(sel, names))
        except Exception:
            log.exception("saving behaviours failed")
            self._toast("Couldn't save that setting")
            return
        s = self._services()
        if s is not None:
            self._update_plugins(s, self.clock(), force=True)
        self._toast("Takes effect after a restart")

    # ------------------------------------------------------------------ misc slots
    @Slot(result=str)
    def webUrl(self) -> str:
        s = self._services()
        try:
            return s.web_url() if s is not None else ""
        except Exception:
            return ""

    @Slot(result=str)
    def eventsFolder(self) -> str:
        from pathlib import Path
        p = Path(getattr(self.cfg, "events_dir", "") or "data/events")
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return QUrl.fromLocalFile(str(p.resolve())).toString()

    @Slot(str)
    def copyText(self, text: str) -> None:
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(str(text))
            self._toast("Copied", "success")


def _command_in(text: str) -> str:
    """A shell command inside a reason ("... run: python -m ..."), for the copy button."""
    s = str(text or "")
    for marker in ("uv pip", "python ", ".venv\\Scripts\\python", "python.exe"):
        i = s.find(marker)
        if i >= 0:
            return s[i:].strip().rstrip(".")
    return ""


# ---------------------------------------------------------------------------------------------- image providers
class PlacesImages(QQuickImageProvider):
    """image://places/still?v=N (the frozen frame) and image://places/ref?v=N (the reference view)."""

    def __init__(self, svc: ServicesBridge):
        super().__init__(QQuickImageProvider.ImageType.Image)
        self.svc = svc

    def requestImage(self, id_, size, requested):
        what = str(id_).partition("?")[0]
        try:
            img = self.svc.still_qimage() if what == "still" else self.svc.ref_qimage() if what == "ref" else QImage()
        except Exception:
            log.exception("places image %s failed", what)
            img = QImage()
        if img.isNull():
            img = QImage(16, 9, QImage.Format.Format_RGB32)
            img.fill(Qt.GlobalColor.black)
        if size is not None:
            size.setWidth(img.width())
            size.setHeight(img.height())
        return img


class VocabImages(QQuickImageProvider):
    """image://vocab/<entry id>?v=N: the crop of a visual entry's first example."""

    def __init__(self, svc: ServicesBridge):
        super().__init__(QQuickImageProvider.ImageType.Image)
        self.svc = svc

    def requestImage(self, id_, size, requested):
        eid = str(id_).partition("?")[0]
        try:
            img = self.svc.vocab_qimage(eid)
        except Exception:
            log.exception("vocab image %s failed", eid)
            img = QImage()
        if img.isNull():
            img = QImage(88, 88, QImage.Format.Format_ARGB32)
            img.fill(Qt.GlobalColor.transparent)
        if size is not None:
            size.setWidth(img.width())
            size.setHeight(img.height())
        return img

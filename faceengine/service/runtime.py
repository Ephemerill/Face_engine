"""Service runtime: wires the event layer, scene, places, vocabulary, health and the web viewer to a running Engine
(docs/EXTENSIONS_SPEC.md §13.1, §13.3, §19.7).

    svc = attach_services(engine, cfg, mode="headless" | "gui" | "display")   # after engine.start()
    ... svc.on_setting("scene_enable", False) ... svc.stop()                   # before engine.stop()
    code = run_service(cfg, args)                                              # run.py --no-display / --serve

attach_services builds every component in its own try/except with a log line, so a piece that fails (a package
not built, a missing model, a taken port) is simply None and the rest runs:

    bus -> sinks (jsonl, stdout [headless], ring, store) -> NotifyDispatcher -> RuleEngine + EventStore.tick
    -> PlacesStore (scene of the current source) -> VocabStore -> SceneWorker + VocabRebuilder (scene_enable)
    -> FrameFeed (analysers) -> identity taps -> HealthMonitor -> WebServer (http_enable) -> service_started

With events_enable off only the bus + ring (for health events / the web viewer), places, scene and health run.

Services.stop() order: feed.close (flushes lefts / ends) -> scene + rebuilder -> http -> health -> notify ->
service_stopping -> bus.stop (drain, flush, close sinks) -> store.close -> untap -> places / flush.

Only this module touches the Engine object (received as a parameter); it never imports faceengine.engine at module
level (run_service imports it when it builds one).
"""
from __future__ import annotations

import importlib
import logging
import os
import signal
import sys
import threading
import time
from typing import Any, Callable

from ..redact import mask_text
from .health import HEARTBEAT_S, write_heartbeat

log = logging.getLogger("faceengine.service")

BUILTIN_MODULES = ("faceengine.events.sinks", "faceengine.events.notify", "faceengine.events.presence",
                   "faceengine.scene.zones", "faceengine.behaviours", "faceengine.events.stats")
PIPELINE_LOG_S = 2.0
LOOP_S = 0.5
DRAIN_WAIT_S = 1.0            # stop(): time the bus gets to deliver the feed's final events before notify stops
LIVE_SETTINGS = ("scene_enable", "scene_hz", "scene_governor", "http_enable", "notify_dry_run", "show_objects",
                 "show_zones")


def load_builtins() -> None:
    """Import the built-in sinks, notifiers, analysers and metrics so their registries are filled. A module that
    fails to import (a package not built yet, a missing dependency) is logged and skipped."""
    for mod in BUILTIN_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as e:                      # noqa: BLE001 - optional stages: absent is fine
            log.warning("built-in module %s unavailable: %s", mod, mask_text(str(e)))


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _step(what: str, fn: Callable[[], Any], errors: dict[str, str]):
    """Run one construction step; a failure is logged and recorded, never raised."""
    try:
        return fn()
    except Exception as e:                          # noqa: BLE001 - one failing piece leaves it None
        errors[what] = mask_text(f"{type(e).__name__}: {e}")[:300]
        log.exception("service component %s failed to start; continuing without it", what)
        return None


class _SourceWatcher:
    """Bus processor: on `source_changed` re-open the PlacesStore scene of the new source (only needed while no
    SceneWorker runs; the worker opens it itself). The file IO runs on a short-lived thread, never on the bus."""

    name = "source-watcher"

    def __init__(self, services: "Services"):
        self.services = services

    def on_events(self, batch, now=None) -> None:
        if not any(ev.type == "source_changed" for ev in batch):
            return
        svc = self.services
        if svc.places is None or svc.scene is not None:
            return
        threading.Thread(target=svc.reopen_places, name="places-open", daemon=True).start()


class Services:
    """The running service components (any may be None). See the module docstring."""

    def __init__(self, cfg, engine, mode: str, run: str = ""):
        self.cfg = cfg
        self.engine = engine
        self.mode = mode
        self.run = run
        self.bus = None
        self.ring = None
        self.jsonl = None
        self.store = None
        self.notify = None
        self.rules = None
        self.places = None
        self.vocab = None
        self.scene = None
        self.rebuilder = None
        self.feed = None
        self.untap: Callable[[], None] | None = None
        self.health = None
        self.http = None
        self.errors: dict[str, str] = {}
        self.started = time.time()
        self._lock = threading.RLock()
        self._stopped = False

    # ------------------------------------------------------------------ helpers
    def emit(self, type_: str, **fields) -> None:
        bus = self.bus
        if bus is not None:
            bus.emit(type_, **fields)

    def scene_slug(self) -> str:
        """The current place slug (Event.scene): the PlacesStore scene, else the key of the current camera."""
        p = self.places
        if p is not None and getattr(p, "scene", ""):
            return str(p.scene)
        try:
            from ..scene.types import place_scene_key
            cam = getattr(self.engine, "camera", None)
            return place_scene_key(cam) if cam is not None else ""
        except Exception:                           # noqa: BLE001
            return ""

    def frame_size(self) -> tuple[int, int]:
        cam = getattr(self.engine, "camera", None)
        w, h = int(getattr(cam, "width", 0) or 0), int(getattr(cam, "height", 0) or 0)
        if not (w and h):
            res = getattr(self.engine, "result", None)
            fr = getattr(res, "frame", None)
            if fr is not None and getattr(fr, "ndim", 0) >= 2:
                h, w = int(fr.shape[0]), int(fr.shape[1])
        return w, h

    def reopen_places(self) -> None:
        """Open the places of the current source (the bus' source watcher calls it on a thread)."""
        p = self.places
        if p is None:
            return
        try:
            from ..scene.types import place_scene_key
            cam = getattr(self.engine, "camera", None)
            if cam is None:
                return
            w, h = self.frame_size()
            p.open_scene(place_scene_key(cam), (w, h) if w and h else None)
        except Exception:
            log.exception("could not open the places of the new source")

    def frame_for_places(self):
        """PlacesStore.frame_provider: (display frame, mirror, person boxes px) of the newest result, or None."""
        eng = self.engine
        res = getattr(eng, "result", None)
        if res is None or getattr(res, "frame", None) is None:
            return None
        if getattr(res, "src", None) is not getattr(eng, "camera", None):
            return None
        boxes = [tuple(float(c) for c in v.box[:4]) for v in (res.views or ()) if getattr(v, "box", None) is not None]
        return res.frame, bool(getattr(res.src, "mirror", False)), boxes

    def snapshot_jpeg(self) -> bytes | None:
        """The newest annotated frame as JPEG (rule `snapshot: true` actions, /snapshot.jpg)."""
        from .annotate import annotated_jpeg
        try:
            return annotated_jpeg(getattr(self.engine, "result", None), self, self.cfg)
        except Exception:
            log.exception("snapshot failed")
            return None

    def web_url(self) -> str:
        h = self.http
        return h.url if h is not None else ""

    # ------------------------------------------------------------------ optional pieces (also started live)
    def start_scene(self) -> None:
        """SceneWorker (+ VocabRebuilder when a VocabStore exists). Used at attach and by on_setting."""
        with self._lock:
            if self.scene is not None or self._stopped:
                return
            from ..scene.worker import SceneWorker
            sc = SceneWorker(self.cfg, self.engine, emit=self.bus, store=self.places, vocab=self.vocab)
            sc.start()
            self.scene = sc
            if self.feed is not None:
                self.feed.scene = sc
            if self.vocab is not None and self.rebuilder is None:
                self.rebuilder = _step("vocab rebuilder", self._make_rebuilder, self.errors)

    def _make_rebuilder(self):
        from ..scene.rebuild import VocabRebuilder
        rb = VocabRebuilder(self.cfg, self.vocab, emit=self.bus, reload=self.scene, frame_size=self.frame_size)
        rb.start()
        return rb

    def start_http(self) -> bool:
        with self._lock:
            if self.http is not None or self._stopped:
                return self.http is not None
            from .http import WebServer
            web = WebServer(self.cfg, self)
            try:
                web.start()
            except Exception as e:                  # a taken port, a missing token on a LAN host
                self.errors["http"] = mask_text(str(e))[:300]
                log.error("web viewer not started: %s", mask_text(str(e)))
                try:
                    web.stop()
                except Exception:
                    pass
                return False
            self.http = web
            self.errors.pop("http", None)
            return True

    def stop_http(self) -> None:
        with self._lock:
            web, self.http = self.http, None
        if web is not None:
            try:
                web.stop()
            except Exception:
                log.exception("web viewer stop failed")

    # ------------------------------------------------------------------ live settings
    def on_setting(self, key: str, value) -> bool:
        """Apply a setting the GUI changed. True when it took effect live; False when it needs a restart."""
        try:
            if key == "scene_enable":
                on = _truthy(value)
                if self.scene is not None:
                    self.scene.set_enabled(on)
                elif on:
                    _step("scene", self.start_scene, self.errors)
                return True
            if key in ("scene_hz", "scene_governor"):
                if self.scene is not None:
                    self.scene.set_rate()             # cfg already holds the new value (Bridge.setSetting)
                return True
            if key == "http_enable":
                if _truthy(value):
                    return self.start_http()
                self.stop_http()
                return True
            if key == "notify_dry_run":
                if self.notify is not None:
                    self.notify.set_dry_run(_truthy(value))
                return True
            if key in ("show_objects", "show_zones"):
                return True                         # annotate reads cfg on every frame
        except Exception:
            log.exception("applying setting %s failed", key)
            return False
        return False

    # ------------------------------------------------------------------ stop
    def stop(self) -> None:
        """Stop everything in dependency order (see the module docstring). Idempotent; never raises."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        t0 = time.perf_counter()

        def guarded(what: str, fn: Callable[[], Any]) -> None:
            try:
                fn()
            except Exception:
                log.exception("stopping %s failed", what)

        if self.feed is not None:
            guarded("feed", lambda: self.feed.close("shutdown"))
        if self.scene is not None:
            def stop_scene():
                self.scene.stop()
                if self.scene.is_alive():
                    self.scene.join(2.0)
            guarded("scene", stop_scene)
        if self.rebuilder is not None:
            def stop_rebuilder():
                self.rebuilder.stop()
                if self.rebuilder.is_alive():
                    self.rebuilder.join(2.0)
            guarded("vocab rebuilder", stop_rebuilder)
        self.stop_http()
        if self.health is not None:
            guarded("health", self.health.stop)
        bus = self.bus
        if bus is not None and bus.is_alive():      # let rules see the feed's final lefts / ends before notify stops
            end = time.monotonic() + DRAIN_WAIT_S
            while bus.qsize and time.monotonic() < end:
                time.sleep(0.02)
        if self.notify is not None:
            guarded("notify", self.notify.stop)
        if bus is not None:
            guarded("service_stopping", lambda: bus.emit("service_stopping", data={"mode": self.mode}))
            guarded("bus", bus.stop)
        if self.store is not None:
            guarded("event store", self.store.close)
        if self.untap is not None:
            guarded("taps", self.untap)
        if self.places is not None:
            guarded("places", self.places.close)
        log.info("services stopped in %.1f s", time.perf_counter() - t0)

    def status(self) -> dict:
        return {"mode": self.mode, "run": self.run, "errors": dict(self.errors),
                "components": {k: getattr(self, k) is not None for k in
                               ("bus", "store", "rules", "notify", "places", "vocab", "scene", "rebuilder", "feed",
                                "health", "http")},
                "web_url": self.web_url()}


def attach_services(engine, cfg, mode: str) -> Services:
    """Build and start the services for a started Engine (mode: headless | gui | display). Never raises for a
    single component; see the module docstring."""
    from ..events.bus import EventBus, new_run_id
    load_builtins()
    run = new_run_id()
    svc = Services(cfg, engine, mode, run)
    err = svc.errors
    events_on = bool(getattr(cfg, "events_enable", True))

    # 1-2. bus (its scene_fn: the current place slug)
    svc.bus = EventBus(cfg, run, scene_fn=svc.scene_slug)
    bus = svc.bus

    # 3. sinks
    def ring():
        from ..events.sinks import RingSink
        r = RingSink(cfg)
        bus.add_sink(r)
        return r
    svc.ring = _step("ring", ring, err)
    if events_on:
        if getattr(cfg, "events_jsonl", True):
            def jsonl():
                from ..events.sinks import JsonlSink
                s = JsonlSink(cfg)
                bus.add_sink(s)
                return s
            svc.jsonl = _step("jsonl", jsonl, err)
        if getattr(cfg, "events_stdout", False) and mode == "headless":
            def stdout():
                from ..events.sinks import StdoutSink
                s = StdoutSink(cfg)
                bus.add_sink(s)
                return s
            _step("stdout", stdout, err)

        def store():
            from ..events.stats import EventStore
            st = EventStore(cfg, emit=bus.emit, gallery=getattr(engine, "gallery", None))
            bus.add_sink(st)
            bus.add_processor(st)                   # tick(): the daily summary
            return st
        svc.store = _step("store", store, err)

        # 4. notifications + rules
        def notify():
            from ..events.notify import NotifyDispatcher
            d = NotifyDispatcher(cfg, emit=bus.emit)
            d.start()
            return d
        svc.notify = _step("notify", notify, err)
        if getattr(cfg, "rules_enable", True):
            def rules():
                from ..events.rules import RuleEngine
                r = RuleEngine(cfg, bus.emit, svc.notify, svc.store)
                r.snapshot_fn = svc.snapshot_jpeg
                r.load()
                bus.add_processor(r)
                return r
            svc.rules = _step("rules", rules, err)
    bus.add_processor(_SourceWatcher(svc))
    _step("bus", bus.start, err)

    # 5. places
    def places():
        from ..scene.landmarks import PlacesStore
        from ..scene.types import place_scene_key
        p = PlacesStore(cfg)
        p.frame_provider = svc.frame_for_places
        w, h = svc.frame_size()
        p.open_scene(place_scene_key(engine.camera), (w, h) if w and h else None)
        return p
    svc.places = _step("places", places, err)

    # 5b. vocabulary (§19.2)
    def vocab():
        from ..scene.vocab import VocabStore
        return VocabStore(cfg)
    svc.vocab = _step("vocab", vocab, err)

    # 6. scene worker + vocabulary rebuilder
    if getattr(cfg, "scene_enable", True):
        _step("scene", svc.start_scene, err)

    # 7-8. feed + taps
    if events_on:
        def feed():
            from ..events.feed import FrameFeed, make_analysers
            f = FrameFeed(cfg, engine, bus.emit, make_analysers(cfg, svc), scene=svc.scene)
            f.start()
            return f
        svc.feed = _step("feed", feed, err)

        def taps():
            from ..events.taps import install_taps
            return install_taps(engine, bus, svc.feed)
        svc.untap = _step("taps", taps, err)

    # 9. health
    def health():
        from .health import HealthMonitor
        h = HealthMonitor(cfg, engine, services=svc, emit=bus, mode=mode, run=run)
        h.start()
        return h
    svc.health = _step("health", health, err)

    # 10. web viewer
    if getattr(cfg, "http_enable", False):
        _step("http", svc.start_http, err)

    # 11. started
    cam = getattr(engine, "camera", None)
    bus.emit("service_started", data={"mode": mode, "pid": os.getpid(),
                                      "source": mask_text(str(getattr(cam, "name", "") or "")),
                                      "web": svc.web_url(), "missing": sorted(err)})
    parts = [k for k, on in svc.status()["components"].items() if on]
    log.info("services started (%s, run %s): %s%s", mode, run, ", ".join(parts),
             f"; failed: {', '.join(sorted(err))}" if err else "")
    return svc


# ---------------------------------------------------------------------------------------------- service mode
def _install_signals(stop_evt: threading.Event) -> list[tuple[int, Any]]:
    """SIGINT plus SIGBREAK (Windows; the supervisor's CTRL_BREAK_EVENT) or SIGTERM: set stop_evt. Returns the
    previous handlers (restored by the caller). Only possible on the main thread."""
    if threading.current_thread() is not threading.main_thread():
        return []

    def handler(signum, frame):                     # noqa: ARG001
        if not stop_evt.is_set():
            log.info("signal %s: stopping", signum)
        stop_evt.set()
    old = []
    names = ["SIGINT", "SIGBREAK" if sys.platform == "win32" else "SIGTERM"]
    if sys.platform == "win32":
        names.append("SIGTERM")
    for name in names:
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            old.append((sig, signal.signal(sig, handler)))
        except (ValueError, OSError):
            pass
    return old


def _restore_signals(old: list[tuple[int, Any]]) -> None:
    for sig, h in old:
        try:
            signal.signal(sig, h)
        except (ValueError, OSError, TypeError):
            pass


def _pipeline_line(engine) -> None:
    res = getattr(engine, "result", None)
    t = getattr(res, "timings", None) or {}
    views = getattr(res, "views", None) or []
    people = ", ".join(f"{v.label}{'(' + v.source + ')' if v.source else ''}" for v in views) or "-"
    log.info("pipeline %.1f fps | person %.1f face %.1f recog %.1f/face reid %.1f ms | %s",
             float(getattr(engine, "fps_det", 0.0) or 0.0), t.get("person", 0), t.get("face det", 0),
             t.get("recog/face", 0), t.get("reid", 0), people)


class _Beat:
    """The heartbeat run_service writes itself while no HealthMonitor writes it: while start_with_retry waits for the
    source (state "starting") and when the monitor failed to build (state "unknown"), so the supervisor does not
    take a child that is alive but has no health thread for a hung one. At most every HEARTBEAT_S (a new state is
    written at once)."""

    def __init__(self, cfg, clock: Callable[[], float] = time.monotonic):
        self.path = str(getattr(cfg, "heartbeat_path", "") or "")
        self.clock = clock
        self._last = -1e18
        self._state = ""
        self.writes = 0

    def __call__(self, state: str) -> None:
        if not self.path:
            return
        now = self.clock()
        if state == self._state and now - self._last < HEARTBEAT_S:
            return
        self._last, self._state = now, state
        if write_heartbeat(self.path, {"pid": os.getpid(), "wall": time.time(), "mono": now, "state": state}):
            self.writes += 1


def start_with_retry(engine, cfg, stop_evt: threading.Event, sleep: Callable[[float], bool] | None = None,
                     beat: Callable[[str], None] | None = None) -> bool:
    """engine.start() with backoff 2, 4, ... up to service_retry_max_s (e.g. no first frame from a stream: the
    models are not reloaded). True once started; False when stop_evt was set first. `beat("starting")` is called
    before each attempt and every HEARTBEAT_S while waiting (the supervisor's heartbeat)."""
    def default_wait(d: float) -> bool:
        end = time.monotonic() + d
        while True:
            if beat is not None:
                beat("starting")
            rem = end - time.monotonic()
            if rem <= 0:
                return stop_evt.is_set()
            if stop_evt.wait(min(rem, HEARTBEAT_S)):
                return True

    wait = sleep or default_wait
    delay = 2.0
    cap = max(2.0, float(getattr(cfg, "service_retry_max_s", 60.0)))
    n = 0
    while not stop_evt.is_set():
        if beat is not None:
            beat("starting")
        try:
            engine.start()
            if n:
                log.info("engine started after %d retr%s", n, "y" if n == 1 else "ies")
            return True
        except Exception as e:                      # noqa: BLE001 - keep trying: the source may come back
            n += 1
            log.warning("engine start failed (%s); retrying in %.0f s", mask_text(str(e))[:300], delay)
            _cleanup_failed_start(engine)
            if wait(delay):
                break
            delay = min(cap, delay * 2)
    return False


def _cleanup_failed_start(engine) -> None:
    """A start() that raised after opening the camera must not leave it running before the next attempt."""
    cam = getattr(engine, "camera", None)
    if cam is not None and not getattr(engine, "running", False):
        try:
            cam.stop()
        except Exception:
            pass


def run_service(cfg, args, engine_factory: Callable[[Any], Any] | None = None,
                stop_evt: threading.Event | None = None) -> int:
    """Headless service mode (run.py --no-display / --serve). Returns the exit code: 0 intentional end (signal,
    --duration, EOF), 1 startup failure, 3 watchdog (health failed for watchdog_s). See §13.3."""
    stop_evt = stop_evt or threading.Event()
    old = _install_signals(stop_evt)
    try:
        return _run_service(cfg, args, engine_factory, stop_evt)
    finally:
        _restore_signals(old)


def _run_service(cfg, args, engine_factory, stop_evt: threading.Event) -> int:
    duration = getattr(args, "duration", None)
    if engine_factory is None:
        from ..engine import Engine
        engine_factory = Engine
    try:
        engine = engine_factory(cfg)
    except Exception:
        log.exception("startup failed")
        return 1
    beat = _Beat(cfg)
    if not start_with_retry(engine, cfg, stop_evt, beat=beat):
        log.info("stopped before the engine started")
        return 0
    t0 = time.monotonic()
    code = 0
    services = None
    try:                                             # always in service mode (events_enable only trims them)
        services = attach_services(engine, cfg, "headless")
    except Exception:
        log.exception("services failed to start; running the pipeline without them")
    watchdog = float(getattr(cfg, "watchdog_s", 60.0) or 0.0)
    last_log = 0.0
    try:
        while not stop_evt.wait(LOOP_S):
            now = time.monotonic()
            if now - last_log >= PIPELINE_LOG_S:
                last_log = now
                try:
                    _pipeline_line(engine)
                except Exception:
                    log.debug("pipeline line failed", exc_info=True)
            if duration is not None and now - t0 >= float(duration):
                log.info("duration of %.0f s reached", float(duration))
                break
            if not getattr(engine, "running", True):
                log.info("the source ended")
                break
            h = getattr(services, "health", None)
            if h is None or not getattr(h, "heartbeat", False):
                beat("unknown")                      # no monitor writes the heartbeat: this loop does
            if watchdog > 0 and h is not None:
                ff = h.fatal_for()
                if ff > watchdog:
                    reasons = "; ".join(h.snapshot().get("reasons", [])) or "?"
                    log.error("watchdog: unhealthy for %.0f s (%s); exiting with code 3", ff, reasons)
                    code = 3
                    break
    except KeyboardInterrupt:                       # no handler could be installed (not the main thread)
        pass
    grace = float(getattr(cfg, "shutdown_grace_s", 15.0) or 0.0)
    timer = None
    if grace > 0:
        def force_exit():
            log.error("shutdown took longer than %.0f s; forcing exit %d", grace, code)
            logging.shutdown()
            os._exit(code)
        timer = threading.Timer(grace, force_exit)
        timer.daemon = True
        timer.name = "shutdown-grace"
        timer.start()
    try:
        if services is not None:
            services.stop()
        try:
            engine.stop()
        except Exception:
            log.exception("engine stop failed")
    finally:
        if timer is not None:
            timer.cancel()
    log.info("service exiting with code %d", code)
    return code

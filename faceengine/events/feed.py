"""FrameFeed: the per-frame analysis loop (thread "feed") that turns engine results into FrameCtx steps.

    feed = FrameFeed(cfg, engine, bus.emit, make_analysers(cfg, services), scene=scene_worker)
    feed.start() ... feed.stop()            # stop() joins and flushes every analyser with close("shutdown")
    feed.process(res)                       # the synchronous core (tests, tools/replay_events.py)
    feed.post_alias("id:7", "id:3")         # thread-safe: a merge; presence/zones/behaviours transfer state

The loop takes the NEWEST result only (engine.next_result, or a polling fallback for an engine without it),
at most `events_hz` times a second, skips results of a previous source and preview / warm-up publishes, and
detects cuts: a new source object (flush everything, `source_changed`, on its first result even a preview) or
a bumped gen (`res.gen` when stamped, else `ids.gen`; a seek or a reset: view-key maps only). Analysers run
in `order` (presence 10, zones 20, behaviours 30), each behind its own ErrorBudget, and get `tick()` about
once a second (monotonic) even while no frames arrive. close() stops the loop before it flushes, so no step
runs after it. (docs/EXTENSIONS_SPEC.md §9.2)

Never imports faceengine.engine or faceengine.ui: FrameResult and the Engine are duck-typed.
"""
from __future__ import annotations

import dataclasses
import logging
import queue
import threading
import time
from typing import Any, Callable

import numpy as np

from ..plugins import ANALYSERS, ErrorBudget
from ..redact import mask_text
from ..scene.types import place_scene_key
from .context import Analyser, FrameCtx, PersonCtx
from .model import pkey_of

log = logging.getLogger("faceengine.feed")

KP_CONF = 0.4                 # keypoint confidence for feet / hips / shoulders (§9.1)


# ---------------------------------------------------------------------------------------------- people
def _mean_kps(pose, idx: tuple[int, ...], W: float, H: float) -> tuple[float, float] | None:
    """Normalised mean of the keypoints `idx` with conf > KP_CONF (None: none qualifies)."""
    if pose is None:
        return None
    sx = sy = 0.0
    n = 0
    for i in idx:
        if i < len(pose) and pose[i][2] > KP_CONF:
            sx += float(pose[i][0])
            sy += float(pose[i][1])
            n += 1
    if not n:
        return None
    return sx / n / W, sy / n / H


def build_people(views, W: int, H: int) -> list[PersonCtx]:
    """One PersonCtx per identity.View, coordinates normalised to the (display) frame. Pure: tests call it.

    feet: mean ankles (15/16) with conf > 0.4, else the box bottom-centre; None for a face-only view.
    hips: mean hips (11/12) with conf > 0.4, else (box cx, y1 + 0.6 h); None for a face-only view.
    shoulder_w: |k5 - k6|x / W when both shoulders have conf > 0.4."""
    W = float(W) if W else 1.0
    H = float(H) if H else 1.0
    scale = np.array([W, H, W, H], np.float32)
    out: list[PersonCtx] = []
    for v in views or ():
        box_n = np.asarray(v.box, np.float32).reshape(4) / scale
        x1, y1, x2, y2 = (float(c) for c in box_n)
        kind = getattr(v, "kind", "person") or "person"
        pose = getattr(v, "pose", None)
        if kind == "face":
            pose = None
        cx = (x1 + x2) * 0.5
        if kind == "face":
            feet = hips = None
        else:
            feet = _mean_kps(pose, (15, 16), W, H) or (cx, y2)
            hips = _mean_kps(pose, (11, 12), W, H) or (cx, y1 + 0.6 * (y2 - y1))
        shoulder_w = None
        if pose is not None and len(pose) > 6 and pose[5][2] > KP_CONF and pose[6][2] > KP_CONF:
            shoulder_w = abs(float(pose[5][0]) - float(pose[6][0])) / W
        out.append(PersonCtx(
            pkey=pkey_of(v), vkey=int(v.key), view=v, kind=kind, identity=v.identity, name=str(v.label or ""),
            unnamed=bool(getattr(v, "unnamed", False)), contact=bool(getattr(v, "contact", False)),
            face_own=bool(getattr(v, "face_own", True)), box_n=box_n, pose=pose, face=getattr(v, "face", None),
            feet=feet, hips=hips, center=(cx, (y1 + y2) * 0.5), shoulder_w=shoulder_w))
    return out


# ---------------------------------------------------------------------------------------------- analysers
def make_analysers(cfg, services: Any = None) -> list[Analyser]:
    """Instantiate the analysers selected by `cfg.analysers` (registry spec, "all,-x"), sorted by order.
    Importing the built-in modules registers them; a module that fails to import (a package not built yet,
    a missing dependency) only means its analyser is absent. One failing constructor never stops the rest."""
    from . import presence  # noqa: F401  (registers "presence")
    for mod in ("faceengine.scene.zones", "faceengine.behaviours"):
        try:
            __import__(mod)
        except Exception as e:                    # optional stages: absent is fine
            log.info("analyser module %s unavailable: %s", mod, e)
    out: list[Analyser] = []
    for cls in ANALYSERS.select(getattr(cfg, "analysers", "all")):
        try:
            out.append(cls(cfg, services))
        except Exception:
            log.exception("analyser %s failed to start; skipped", getattr(cls, "name", cls))
    out.sort(key=lambda a: getattr(a, "order", 50))
    return out


def _mirror_placement(pl, mirror: bool):
    """The Placement with display x flipped (a live mirror toggle changes only the display mapping, §9.4)."""
    def flip(a):
        b = np.array(a, np.float32, copy=True)
        if b.size:
            b.reshape(-1, 2)[:, 0] = 1.0 - b.reshape(-1, 2)[:, 0]
        b.flags.writeable = False
        return b
    return dataclasses.replace(pl, mirror=mirror, polys={k: flip(v) for k, v in pl.polys.items()},
                               lines={k: flip(v) for k, v in pl.lines.items()})


def _get(obj, name: str):
    """obj.name, called when it is a zero-argument method (scene.latest / scene.placement either way)."""
    v = getattr(obj, name, None)
    if callable(v):
        v = v()
    return v


class FrameFeed(threading.Thread):
    """Newest-only consumer of `engine.result`; see the module docstring."""

    def __init__(self, cfg, engine, emit: Callable[..., None], analysers: list[Analyser], scene=None):
        super().__init__(name="feed", daemon=True)
        self.cfg, self.engine, self._emit, self.scene = cfg, engine, emit, scene
        self.analysers = sorted(analysers, key=lambda a: getattr(a, "order", 50))
        self.budgets = {id(a): ErrorBudget(a.name or type(a).__name__, cfg.plugin_max_errors,
                                           on_disable=self._disabled) for a in self.analysers}
        self._aliases: queue.SimpleQueue = queue.SimpleQueue()
        self._stop_ev = threading.Event()
        self._lock = threading.RLock()        # one step / tick / close at a time (close may come from any thread)
        self._closed = False
        self._src = None                      # camera object of the last processed result
        self._gen = None
        self._gen_hold = None                 # a gen change seen on a result without .gen: held for one result
        self._anchor: tuple[float, float] | None = None   # (wall, time.monotonic()) of the last step
        self._scene_key = ""
        self._pl_cache: tuple | None = None   # (source placement, mirror, mirrored placement)
        self.last_ctx: FrameCtx | None = None
        self.feed_ms = 0.0                    # EMA of process() (health)
        self.steps = 0
        self.skipped_stale = 0                # results of a previous source
        self.skipped_preview = 0              # preview / warm-up publishes
        self.skipped_cut = 0                  # results held at a gen change (maybe the old gen's last one)
        self._last_tick = -1e18               # time.monotonic() of the last tick
        self._last_err = -1e18

    # ------------------------------------------------------------------ public
    def post_alias(self, old: str, new: str) -> None:
        """Thread-safe: `old` is now `new` (a merge). Applied at the next step (ctx.renames)."""
        if old and new and old != new:
            self._aliases.put((str(old), str(new)))

    def stats(self) -> dict:
        return dict(feed_ms=round(self.feed_ms, 3), steps=self.steps, skipped_stale=self.skipped_stale,
                    skipped_preview=self.skipped_preview, skipped_cut=self.skipped_cut,
                    analysers={a.name: dict(disabled=b.disabled, errors=b.total)
                               for a in self.analysers for b in (self.budgets[id(a)],)})

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the thread (if started) and flush every analyser with close("shutdown")."""
        self.close("shutdown", timeout)

    def close(self, reason: str = "shutdown", timeout: float = 2.0) -> None:
        """Stop the loop first (no step runs after the flush), then flush every analyser with close(reason).
        Idempotent: close() then stop(), or stop() alone, leave no open presence / stay / episode."""
        self._stop_ev.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
        if not self._lock.acquire(timeout=max(0.1, timeout)):
            log.warning("feed step still running at close; flushing anyway")
            locked = False
        else:
            locked = True
        try:
            if self._closed:
                return
            self._closed = True
            for a in self.analysers:
                self._call(a, a.close, reason, self.last_ctx)
        finally:
            if locked:
                self._lock.release()

    # ------------------------------------------------------------------ thread
    def run(self) -> None:
        prev = None
        next_t = 0.0
        hz = float(getattr(self.cfg, "events_hz", 10.0) or 0.0)
        period = 1.0 / hz if hz > 0 else 0.0
        wait = 0.25
        while not self._stop_ev.is_set() and not self._closed:
            try:
                t_call = time.monotonic()
                res = self._next(prev, wait)
                self._maybe_tick()
                if res is None:
                    # a stopped engine answers at once: wait out the timeout instead of spinning
                    left = wait - (time.monotonic() - t_call)
                    if left > 0.01:
                        self._stop_ev.wait(left)
                    continue
                if getattr(res, "src", None) is not getattr(self.engine, "camera", None):
                    prev = res                # stale: a result of the previous source
                    self.skipped_stale += 1
                    continue
                now = time.perf_counter()
                if now < next_t:
                    if self._stop_ev.wait(next_t - now):
                        break
                    newest = getattr(self.engine, "result", None)
                    if newest is not None and newest is not res and \
                            getattr(newest, "src", None) is getattr(self.engine, "camera", None):
                        res = newest
                t0 = time.perf_counter()
                self.process(res)
                prev = res
                next_t = t0 + period
            except Exception:
                now = time.monotonic()
                if now - self._last_err >= 10.0:
                    self._last_err = now
                    log.exception("feed step failed")
                self._stop_ev.wait(0.05)

    def _next(self, prev, timeout: float):
        """engine.next_result(prev) or, for an engine without it, a poll of `engine.result is not prev`."""
        eng = self.engine
        fn = getattr(eng, "next_result", None)
        if fn is not None:
            return fn(prev, timeout=timeout)
        cond = getattr(eng, "result_cond", None)
        end = time.perf_counter() + timeout
        while not self._stop_ev.is_set():
            r = getattr(eng, "result", None)
            if r is not None and r is not prev:
                return r
            left = end - time.perf_counter()
            if left <= 0:
                return None
            if cond is not None:
                with cond:
                    cond.wait(min(0.02, left))
            else:
                time.sleep(min(0.02, left))
        return None

    def _tick_wall(self) -> float:
        """A wall clock that a system clock step does not move: the last step's wall + monotonic time since."""
        a = self._anchor
        if a is None:
            return time.time()
        return a[0] + (time.monotonic() - a[1])

    def _maybe_tick(self, wall: float | None = None) -> None:
        mono = time.monotonic()                 # the 1 Hz gate: never time.time() (it can jump either way)
        if mono - self._last_tick < 1.0:
            return
        with self._lock:
            if self._closed:
                return
            self._last_tick = mono
            wall = self._tick_wall() if wall is None else float(wall)
            src = self._src if self._src is not None else getattr(self.engine, "camera", None)
            live = not bool(getattr(src, "is_file", False))
            for a in self.analysers:
                self._call(a, a.tick, wall, live)

    def tick(self, wall: float | None = None) -> None:
        """Tick every analyser now (tests; the thread ticks at about 1 Hz)."""
        self._last_tick = -1e18
        self._maybe_tick(wall)

    # ------------------------------------------------------------------ the synchronous core
    def process(self, res, now_wall: float | None = None) -> FrameCtx | None:
        """One step. Returns the FrameCtx, or None when the result is skipped (a preview / warm-up publish, a
        result held at a gen change) or the feed is closed.

        A new source is cut on its FIRST result, a preview included (§9.3: a switch flushes with reason
        source_changed, not source_lost after a long warm-up). A gen change uses `res.gen` (the generation
        that produced the result) when the engine stamps it; otherwise `engine.ids.gen` at processing time,
        and the result that first shows the change is held (skipped): it may be the old gen's last result,
        published just before the bump, whose view keys must not seed the new gen's map."""
        if self._closed:
            return None
        with self._lock:
            if self._closed:
                return None
            return self._process(res, now_wall)

    def _process(self, res, now_wall: float | None) -> FrameCtx | None:
        t0 = time.perf_counter()
        src = getattr(res, "src", None)
        analysed = getattr(res, "analysed", None)
        preview = analysed is False or (analysed is None and not res.views
                                        and (getattr(src, "paused", False) or getattr(src, "warming", False)))
        ids = getattr(self.engine, "ids", None)
        rgen = getattr(res, "gen", None)
        gen = getattr(ids, "gen", 0) if rgen is None else rgen
        new_source = src is not self._src
        if preview and not new_source:
            self.skipped_preview += 1
            return None
        if new_source:
            self._scene_key = self._place_key(src)
            self._pl_cache = None
        now_wall = time.time() if now_wall is None else float(now_wall)
        self._anchor = (now_wall, time.monotonic())
        live = not bool(getattr(src, "is_file", False))
        ts = float(res.ts)
        if live:
            clock = getattr(self.engine, "clock", None)
            lag = (clock() - ts) if callable(clock) else 0.0
            wall = now_wall - max(0.0, lag)
        else:
            wall = now_wall
        frame = getattr(res, "frame", None)
        if frame is not None and getattr(frame, "ndim", 0) >= 2:
            H, W = int(frame.shape[0]), int(frame.shape[1])
        else:
            W, H = int(getattr(src, "width", 0) or 1), int(getattr(src, "height", 0) or 1)
        ctx = FrameCtx(res=res, ts=ts, wall=wall, W=W, H=H, live=live, scene=self._scene_key,
                       hour=time.localtime(wall).tm_hour)
        ctx.emit = self._ctx_emit(ctx, src)
        # cuts (before the new frame is analysed)
        if new_source:
            if self._src is not None:
                for a in self.analysers:
                    self._call(a, a.on_cut, "source", ctx)
            self._src, self._gen, self._gen_hold = src, gen, None
            name = mask_text(str(getattr(src, "name", "") or ""))
            ctx.emit("source_changed", data={"name": name, "is_file": not live})
            if preview:
                self.skipped_preview += 1
                return None
        elif gen != self._gen:
            if rgen is None and self._gen_hold != gen:
                self._gen_hold = gen              # maybe the old gen's last result: cut on the next one
                self.skipped_cut += 1
                return None
            self._gen, self._gen_hold = gen, None
            for a in self.analysers:
                self._call(a, a.on_cut, "gen", ctx)
        ctx.people = build_people(res.views, W, H)
        ctx.objects, ctx.objects_age, ctx.placement = self._scene_data(res, src, ctx)
        while True:
            try:
                ctx.renames.append(self._aliases.get_nowait())
            except queue.Empty:
                break
        if self.last_ctx is not None:
            ctx.active = self.last_ctx.active      # behaviours replace it with this step's set
        for a in self.analysers:
            self._call(a, a.process, ctx)
        self.last_ctx = ctx
        self.steps += 1
        ms = (time.perf_counter() - t0) * 1000.0
        self.feed_ms = ms if self.steps == 1 else 0.9 * self.feed_ms + 0.1 * ms
        return ctx

    # ------------------------------------------------------------------ helpers
    def _ctx_emit(self, ctx: FrameCtx, src) -> Callable[..., None]:
        emit = self._emit
        is_file = bool(getattr(src, "is_file", False))

        def ctx_emit(type: str, **fields) -> None:
            fields.setdefault("scene", ctx.scene)
            fields.setdefault("ts", ctx.ts)
            fields.setdefault("wall", ctx.wall)
            if is_file:
                pos = getattr(src, "pos", None)
                if isinstance(pos, (int, float)):
                    data = dict(fields.get("data") or {})
                    data.setdefault("media_pos", round(float(pos), 3))
                    fields["data"] = data
            emit(type, **fields)
        return ctx_emit

    @staticmethod
    def _place_key(src) -> str:
        try:
            return place_scene_key(src) if src is not None else ""
        except Exception:
            log.exception("place_scene_key failed")
            return ""

    def _scene_data(self, res, src, ctx: FrameCtx) -> tuple[tuple, float | None, object | None]:
        sc = self.scene
        if sc is None:
            return (), None, None
        objects: tuple = ()
        age: float | None = None
        try:
            lat = _get(sc, "latest")
            if lat is not None and getattr(lat, "src_id", None) == id(src):
                a = ctx.ts - float(lat.ts)
                if -0.05 <= a <= float(getattr(self.cfg, "scene_hold_s", 2.5)):
                    objects, age = tuple(lat.objects), max(0.0, a)
        except Exception:
            log.exception("scene detections unavailable")
        pl = None
        try:
            pl = _get(sc, "placement")
            if pl is not None:
                pl_scene = getattr(pl, "scene", "")
                if pl_scene and ctx.scene and pl_scene != ctx.scene:
                    pl = None
                else:
                    mirror = bool(getattr(src, "mirror", False))
                    if bool(getattr(pl, "mirror", mirror)) != mirror:
                        c = self._pl_cache
                        if c is not None and c[0] is pl and c[1] == mirror:
                            pl = c[2]
                        else:
                            m = _mirror_placement(pl, mirror)
                            self._pl_cache = (pl, mirror, m)
                            pl = m
        except Exception:
            log.exception("placement unavailable")
            pl = None
        return objects, age, pl

    def _call(self, a: Analyser, fn, *args) -> None:
        b = self.budgets.get(id(a))
        if b is None:
            fn(*args)
        else:
            b.call(fn, *args)

    def _disabled(self, name: str, exc: BaseException | None = None) -> None:
        try:
            self._emit("plugin_disabled", what=name, level="warn",
                       data={"error": mask_text(f"{type(exc).__name__}: {exc}")[:200] if exc else ""})
        except Exception:
            log.exception("plugin_disabled event failed")

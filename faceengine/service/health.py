"""HealthMonitor (thread "health", 1 Hz): probes the camera and the pipeline, publishes an immutable snapshot, emits
edge-triggered health events and (headless mode) writes the heartbeat file the supervisor watches
(docs/EXTENSIONS_SPEC.md §13.2).

    mon = HealthMonitor(cfg, engine, services=svc, emit=bus.emit, mode="headless", run=run_id)
    mon.start() ... mon.snapshot() ... mon.fatal_for() ... mon.stop()
    mon.step(now)        # the synchronous core (tests): probe, classify, emit edges

States:
    failed     the detect thread is dead; or, on a live source whose camera is not stalled (nor warming up), no new
               result for health_result_age_s; or the camera has been stalled for more than cam_stall_fatal_s
    degraded   the camera is stalled; the pipeline fps is below health_fps_low on a live source; the scene detector
               is in error; a plugin is disabled
    ok         otherwise (paused files and files at EOF are ok)

Edge-triggered events (only on change): source_stalled, source_reconnected, source_recovered {duration: downtime},
pipeline_stalled, pipeline_recovered {duration}. A source switch resets the baselines without events.

The Engine and the services are duck-typed (engine.camera.health(), engine.result, engine.threads, engine.timer.v,
engine.fps_det, engine.clock(); services.bus / notify / scene / feed / rebuilder). Never imports the engine.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ..redact import mask_text

log = logging.getLogger("faceengine.health")

PERIOD_S = 1.0
HEARTBEAT_S = 2.0
VRAM_CACHE_S = 5.0


def _emitter(emit):
    if emit is None:
        return None
    return getattr(emit, "emit", emit)


def write_heartbeat(path, payload: dict) -> bool:
    """Atomically replace `path` with the JSON payload (write <path>.tmp, then os.replace). False on failure."""
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, p)
        return True
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


class _Vram:
    """VRAM use of GPU 0 through pynvml, cached VRAM_CACHE_S; None when unavailable (stops trying after a failure)."""

    def __init__(self):
        self._h = None
        self._dead = False
        self._at = -1e18
        self._val: dict | None = None

    def get(self, now: float) -> dict | None:
        if self._dead:
            return None
        if now - self._at < VRAM_CACHE_S:
            return self._val
        self._at = now
        try:
            import pynvml
            if self._h is None:
                pynvml.nvmlInit()
                self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(self._h)
            self._val = {"used": round(info.used / 2 ** 20), "total": round(info.total / 2 ** 20)}
        except Exception as e:                    # noqa: BLE001 - optional probe
            log.debug("VRAM probe unavailable: %s", e)
            self._dead, self._val = True, None
        return self._val


class HealthMonitor(threading.Thread):
    """See the module docstring. `services` may be None (tests); `emit` defaults to services.bus."""

    def __init__(self, cfg, engine, services=None, emit: Callable[..., None] | None = None, mode: str = "headless",
                 run: str = "", clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 heartbeat_path: str | os.PathLike | None = None, vram: bool = True):
        super().__init__(name="health", daemon=True)
        self.cfg = cfg
        self.engine = engine
        self.services = services
        self._emit_fn = _emitter(emit)
        self.mode = mode
        self.run_id = run or str(getattr(getattr(services, "bus", None), "run_id", "") or "")
        self.clock = clock
        self.wall = wall
        self.heartbeat_path = heartbeat_path if heartbeat_path is not None else getattr(cfg, "heartbeat_path", "")
        self.heartbeat = mode == "headless" and bool(self.heartbeat_path)
        self.heartbeats = 0
        self._vram = _Vram() if vram else None
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._t0 = clock()
        self._snap: dict | None = None
        # tracking state
        self._last_res = None
        self._res_changed = self._t0              # clock() when engine.result last changed identity
        self._build_since: float | None = None    # clock() when a detector engine build (TensorRT) was first seen
        self._cam = None
        self._stalled = False
        self._stall_wall: float | None = None
        self._reconnects = 0
        self._p_fail = False
        self._p_fail_wall: float | None = None
        self._state = "starting"
        self._failed_since: float | None = None
        self._last_hb = -1e18
        self._hb_errors = 0

    # ------------------------------------------------------------------ public
    def snapshot(self) -> dict:
        """The newest snapshot (computed at 1 Hz; treat as read-only). The first call before any step runs one."""
        s = self._snap
        if s is None:
            s = self.step()
        return s

    def fatal_for(self) -> float:
        """Seconds the state has been continuously failed (0 when it is not failed)."""
        fs = self._failed_since
        return 0.0 if fs is None else max(0.0, self.clock() - fs)

    @property
    def state(self) -> str:
        return self._state

    def stop(self, timeout: float = 2.0) -> None:
        self._halt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                self.step()
            except Exception:
                log.exception("health step failed")
            self._halt.wait(PERIOD_S)

    # ------------------------------------------------------------------ core
    def _emit(self, type_: str, **fields) -> None:
        fn = self._emit_fn
        if fn is None:
            bus = getattr(self.services, "bus", None)
            fn = getattr(bus, "emit", None)
        if fn is None:
            return
        try:
            fn(type_, **fields)
        except Exception:
            log.exception("health event %s failed", type_)

    def step(self, now: float | None = None) -> dict:
        """Probe, classify, emit edges, publish the snapshot, write the heartbeat when due. Returns the snapshot."""
        with self._lock:
            now = self.clock() if now is None else now
            snap = self._probe(now)
            self._snap = snap
            if self.heartbeat and now - self._last_hb >= HEARTBEAT_S:
                self._last_hb = now
                self._write_heartbeat(now, snap["state"])
            return snap

    def _write_heartbeat(self, now: float, state: str) -> None:
        ok = write_heartbeat(self.heartbeat_path, {"pid": os.getpid(), "wall": self.wall(), "mono": now,
                                                   "state": state})
        if ok:
            self.heartbeats += 1
            self._hb_errors = 0
        else:
            self._hb_errors += 1
            if self._hb_errors in (1, 10) or self._hb_errors % 300 == 0:
                log.warning("could not write the heartbeat file %s (%d failures)", self.heartbeat_path,
                            self._hb_errors)

    def _probe(self, now: float) -> dict:
        cfg, eng, svc = self.cfg, self.engine, self.services
        wall = self.wall()
        reasons: list[str] = []
        # --- camera
        cam = getattr(eng, "camera", None)
        camh: dict[str, Any] = {}
        if cam is not None:
            try:
                camh = dict(cam.health())
            except Exception as e:
                camh = {"name": mask_text(str(getattr(cam, "name", "") or "")), "error": mask_text(str(e))[:200]}
        live = camh.get("kind", "local") != "file"
        stalled = bool(camh.get("stalled", False))
        stall_s = float(camh.get("stall_s", 0.0) or 0.0)
        warming = bool(camh.get("warming", False))
        cam_name = mask_text(str(camh.get("name", "") or ""))
        # --- pipeline
        res = getattr(eng, "result", None)
        if res is not self._last_res:
            self._last_res = res
            self._res_changed = now
        # a first-frame detector build (new frame shape -> TensorRT engine) blocks the detect thread for minutes; it
        # is expected, so it holds off the stale-result check, up to supervise_boot_s (a truly hung build still trips)
        building = self._building(eng)
        if building:
            if self._build_since is None:
                self._build_since = now
            build_cap = float(getattr(cfg, "supervise_boot_s", 300.0))
            building = build_cap <= 0 or now - self._build_since <= build_cap
            if building:
                self._res_changed = now            # the result age restarts once the build is done
        else:
            self._build_since = None
        result_age = now - self._res_changed
        threads = getattr(eng, "threads", None) or []
        detect_alive = any(getattr(t, "name", "") == "detect" and t.is_alive() for t in threads)
        ended = bool(getattr(eng, "ended", False)) or bool(camh.get("eof", False))
        latency_ms = None
        if res is not None:
            try:
                latency_ms = round((float(eng.clock()) - float(res.ts)) * 1000.0, 1)
            except Exception:
                latency_ms = None
        timings = dict(getattr(getattr(eng, "timer", None), "v", {}) or {})
        fps = float(getattr(eng, "fps_det", 0.0) or 0.0)
        # --- edges: source
        if cam is not self._cam:                   # a new source: baselines only, no events
            self._cam = cam
            self._stalled = stalled
            self._stall_wall = (wall - stall_s) if stalled else None
            self._reconnects = int(camh.get("reconnects", 0) or 0)
            self._res_changed = now
            result_age = 0.0
        else:
            rc = int(camh.get("reconnects", 0) or 0)
            if stalled and not self._stalled:
                self._stalled = True
                self._stall_wall = wall - stall_s
                self._emit("source_stalled", level="warn", data={"name": cam_name, "kind": camh.get("kind", "")})
            if rc > self._reconnects:
                self._emit("source_reconnected", level="info", data={"name": cam_name, "reconnects": rc})
            self._reconnects = rc
            if not stalled and self._stalled:
                self._stalled = False
                down = max(0.0, wall - (self._stall_wall if self._stall_wall is not None else wall))
                self._stall_wall = None
                self._emit("source_recovered", level="notice", duration=round(down, 3), data={"name": cam_name})
        # --- classification
        failed: list[str] = []
        degraded: list[str] = []
        if not detect_alive and not ended:
            failed.append("detect thread is not running")
        limit = float(getattr(cfg, "health_result_age_s", 10.0))
        res_stale = live and not stalled and not warming and not building and not ended and result_age > limit
        if res_stale:
            failed.append(f"no new frame result for {result_age:.0f} s")
        fatal_s = float(getattr(cfg, "cam_stall_fatal_s", 600.0))
        if stalled and fatal_s > 0 and stall_s > fatal_s:
            failed.append(f"camera stalled for {stall_s:.0f} s")
        if stalled:
            degraded.append(f"camera {cam_name} stalled ({stall_s:.0f} s)" if cam_name else "camera stalled")
        if warming and live:
            degraded.append("camera warming up")
        if building:
            degraded.append("detector building (one-time)")
        low = float(getattr(cfg, "health_fps_low", 3.0))
        if live and not stalled and not warming and not building and detect_alive and low > 0 and fps < low:
            degraded.append(f"pipeline fps {fps:.1f} < {low:g}")
        scene = self._scene_health(svc)
        if scene.get("state") == "error":
            degraded.append(f"scene detector error: {scene.get('reason', '')}"[:160])
        plugins = self._plugins(svc)
        for name, st in plugins.items():
            if st == "disabled":
                degraded.append(f"plugin {name} disabled")
        # --- edges: pipeline
        p_fail = (not detect_alive and not ended) or res_stale
        if p_fail and not self._p_fail:
            self._p_fail, self._p_fail_wall = True, wall
            self._emit("pipeline_stalled", level="warn", data={"reasons": list(failed)})
        elif not p_fail and self._p_fail:
            self._p_fail = False
            down = max(0.0, wall - (self._p_fail_wall or wall))
            self._emit("pipeline_recovered", level="notice", duration=round(down, 3))
        state = "failed" if failed else ("degraded" if degraded else "ok")
        reasons = failed + degraded
        if state == "failed":
            if self._failed_since is None:
                self._failed_since = now
        else:
            self._failed_since = None
        if state != self._state and self._state != "starting":
            lvl = logging.WARNING if state != "ok" else logging.INFO
            log.log(lvl, "health %s -> %s%s", self._state, state, (": " + "; ".join(reasons)) if reasons else "")
        self._state = state
        snap = {
            "ok": state != "failed", "state": state, "reasons": reasons, "run": self.run_id,
            "uptime_s": round(now - self._t0, 1), "mode": self.mode, "updated": wall,
            "camera": camh,
            "pipeline": {"fps": round(fps, 2), "frame_ms": round(float(timings.get("frame", 0.0) or 0.0), 2),
                         "result_age_s": round(result_age, 2), "latency_ms": latency_ms,
                         "detect_alive": detect_alive, "ended": ended, "running": bool(getattr(eng, "running", False))},
            "timings": {k: round(float(v), 2) for k, v in timings.items() if isinstance(v, (int, float))},
            "queues": self._queues(eng, svc),
            "scene": scene,
            "feed_ms": self._feed_ms(svc),
            "plugins": plugins,
            "vocab": self._vocab(svc),
            "vram_mb": self._vram.get(now) if self._vram is not None else None,
            "devices": dict(getattr(eng, "devices", {}) or {}),
        }
        return snap

    # ------------------------------------------------------------------ sections
    @staticmethod
    def _building(eng) -> bool:
        """True while the face or person detector is building an engine for a new frame shape."""
        for name in ("facedet", "person"):
            try:
                if getattr(getattr(eng, name, None), "building", False) is True:
                    return True
            except Exception:
                continue
        return False

    @staticmethod
    def _qsize(q) -> int | None:
        try:
            return int(q.qsize())
        except Exception:
            return None

    def _queues(self, eng, svc) -> dict:
        out: dict[str, Any] = {"recog": self._qsize(getattr(eng, "recog_q", None)),
                               "reid": self._qsize(getattr(eng, "reid_q", None))}
        bus = getattr(svc, "bus", None)
        if bus is not None:
            out["events"] = int(getattr(bus, "qsize", 0) or 0)
            out["events_dropped"] = int(getattr(bus, "dropped", 0) or 0)
            out["events_seq"] = int(getattr(bus, "seq", 0) or 0)
            subs = getattr(bus, "subscriptions", ()) or ()
            out["subscriber_dropped"] = int(sum(getattr(s, "dropped", 0) for s in subs))
        notify = getattr(svc, "notify", None)
        if notify is not None:
            out["notify"] = int(getattr(notify, "qsize", 0) or 0)
            out["notify_dropped"] = int(getattr(notify, "dropped", 0) or 0)
            out["notify_rate_limited"] = int(getattr(notify, "rate_limited", 0) or 0)
        return out

    @staticmethod
    def _scene_health(svc) -> dict:
        scene = getattr(svc, "scene", None)
        if scene is None:
            return {"state": "off", "reason": "object detection is off"}
        try:
            fn = getattr(scene, "health", None)
            if fn is not None:
                return dict(fn())
            return {"state": str(getattr(scene, "state", "?")), "reason": str(getattr(scene, "reason", ""))}
        except Exception as e:
            return {"state": "error", "reason": mask_text(str(e))[:200]}

    @staticmethod
    def _feed_ms(svc) -> float | None:
        feed = getattr(svc, "feed", None)
        if feed is None:
            return None
        try:
            return round(float(feed.feed_ms), 3)
        except Exception:
            return None

    @staticmethod
    def _plugins(svc) -> dict[str, str]:
        """{name: ok | disabled | decimated | inactive}: every analyser's error budget, plus the behaviours."""
        feed = getattr(svc, "feed", None)
        out: dict[str, str] = {}
        if feed is None:
            return out
        try:
            budgets = getattr(feed, "budgets", {}) or {}
            for a in list(getattr(feed, "analysers", []) or []):
                b = budgets.get(id(a))
                name = str(getattr(a, "name", "") or type(a).__name__)
                out[name] = "disabled" if (b is not None and b.disabled) else "ok"
                fn = getattr(a, "status", None)
                if callable(fn) and out[name] != "disabled":
                    for k, v in dict(fn()).items():
                        out[str(k)] = str(v)
        except Exception:
            log.exception("plugin status unavailable")
        return out

    @staticmethod
    def _vocab(svc) -> dict | None:
        rb = getattr(svc, "rebuilder", None)
        if rb is None:
            return None
        try:
            st = dict(rb.status())
            return {k: st.get(k) for k in ("state", "text", "needs_setup", "warning", "builds", "failures",
                                           "last_error", "last_build_s") if k in st}
        except Exception:
            return None

"""WP8: service runtime, health monitor and supervisor (docs/EXTENSIONS_SPEC.md §13, §16). CPU-only: a FakeEngine,
temp dirs, tiny `python -c` children for the supervisor. Never touches data/ (every path is redirected).

Run: .venv\\Scripts\\python.exe tests\\test_service.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.config import Config  # noqa: E402
from faceengine.service import supervisor as sup  # noqa: E402
from faceengine.service.health import HealthMonitor, write_heartbeat  # noqa: E402
from fakes import Collect, FakeCam, FakeEngine, FakeThread, ManualClock, mk_res, mk_view  # noqa: E402


# ---------------------------------------------------------------------------------------------- helpers
def temp_cfg(tmp: str, **over) -> Config:
    """A Config whose every file path is inside `tmp` (data/ is never touched)."""
    cfg = Config()
    d = Path(tmp)
    (d / "plugins").mkdir(exist_ok=True)
    cfg.events_dir = str(d / "events")
    cfg.events_db = str(d / "events.db")
    cfg.places_dir = str(d / "places")
    cfg.vocab_path = str(d / "vocab" / "vocab.json")
    cfg.heartbeat_path = str(d / "run" / "heartbeat.json")
    cfg.rules_path = str(d / "rules.yaml")
    cfg.plugin_dir = str(d / "plugins")
    cfg.secrets_env = str(d / "secrets.env")
    cfg.scene_enable = False
    cfg.http_enable = False
    cfg.http_port = 0
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def sup_cfg(tmp: str, **over) -> SimpleNamespace:
    base = dict(supervise_boot_s=300.0, supervise_hang_s=60.0, supervise_backoff_max_s=120.0,
                supervise_healthy_s=600.0, shutdown_grace_s=2.0, heartbeat_path=str(Path(tmp) / "hb.json"))
    base.update(over)
    return SimpleNamespace(**base)


def run_sup(tmp: str, script: str, cfg, poll_s: float = 0.1, timeout: float = 20.0):
    counter = str(Path(tmp) / "count.txt")
    s = sup.Supervisor([], cfg=cfg, cmd=[sys.executable, "-c", script, counter, str(cfg.heartbeat_path)],
                       poll_s=poll_s, log_file=Path(tmp) / "supervisor.log")
    out: dict = {}

    def target():
        out["code"] = s.run()
    t = threading.Thread(target=target, daemon=True)
    t0 = time.monotonic()
    t.start()
    t.join(timeout)
    if t.is_alive():
        s.stop_evt.set()
        t.join(5)
        raise AssertionError(f"supervisor did not finish in {timeout} s (codes {s.codes})")
    return out["code"], s, time.monotonic() - t0


# A child script: argv[1] = run counter file, argv[2] = heartbeat path.
_COUNT = ("import sys, pathlib, time, json, os\n"
          "p = pathlib.Path(sys.argv[1]); n = int(p.read_text()) if p.exists() else 0; p.write_text(str(n + 1))\n")


# ---------------------------------------------------------------------------------------------- supervisor
def test_next_delay_table():
    cfg = SimpleNamespace(supervise_backoff_max_s=120.0, supervise_healthy_s=600.0)
    assert sup.next_delay(0, 5, 0, cfg) is None
    assert sup.next_delay(2, 5, 3, cfg) is None
    assert sup.next_delay(3, 5, 0, cfg) == 2.0 and sup.next_delay(3, 5, 6, cfg) == 2.0
    assert [sup.next_delay(1, 5, k, cfg) for k in range(8)] == [2, 4, 8, 16, 32, 64, 120, 120]
    assert sup.next_delay(-1, 5, 2, cfg) == 8.0                         # a crash / taskkill: backoff
    assert sup.next_delay(3221225786, 5, 1, cfg) == 4.0                 # STATUS_CONTROL_C_EXIT
    assert sup.next_delay(1, 600, 5, cfg) == 2.0                        # healthy uptime resets k
    assert sup.next_delay(1, 599, 5, cfg) == 64.0


def test_child_command_and_config():
    cmd = sup.child_command(["--supervise", "--serve", "--set", "supervise_hang_s=7"])
    assert cmd[0] == sys.executable and cmd[1].endswith("run.py")
    assert "--supervise" not in cmd and cmd.count("--no-display") == 1 and "--serve" in cmd
    assert sup.child_command(["--no-display"]).count("--no-display") == 1
    cfg = sup.supervisor_config(["--serve", "--set", "supervise_hang_s=7", "--set=supervise_boot_s=9",
                                 "--set", "nosuchkey=1"])
    assert cfg.supervise_hang_s == 7.0 and cfg.supervise_boot_s == 9.0
    with tempfile.TemporaryDirectory() as tmp:          # --config YAML: after settings.json, before --set (run.py)
        y = Path(tmp) / "svc.yaml"
        y.write_text("supervise_hang_s: 11\nsupervise_boot_s: 12\nheartbeat_path: custom/hb.json\n",
                     encoding="utf-8")
        for argv in (["--config", str(y)], [f"--config={y}"]):
            cfg = sup.supervisor_config(["--serve", *argv, "--set", "supervise_boot_s=5"])
            assert cfg.supervise_hang_s == 11.0 and cfg.supervise_boot_s == 5.0, argv
            assert sup.heartbeat_file(cfg) == sup.ROOT / "custom" / "hb.json"          # the child's cwd is ROOT
        assert (sup.supervisor_config(["--config", str(Path(tmp) / "missing.yaml")]).supervise_hang_s
                == sup.supervisor_config([]).supervise_hang_s)                         # a bad file: ignored
        # relative --config / --source files are made absolute for the child (cwd=ROOT)
        old = os.getcwd()
        os.chdir(tmp)
        try:
            cmd = sup.child_command(["--config", "svc.yaml", "--source=svc.yaml", "--set", "x=1"])
            assert cmd[cmd.index("--config") + 1] == str(y.resolve()), cmd
            assert f"--source={y.resolve()}" in cmd and "x=1" in cmd, cmd
            cmd = sup.child_command(["--source", "0", "--config", "nope.yaml"])
            assert cmd[cmd.index("--source") + 1] == "0" and cmd[cmd.index("--config") + 1] == "nope.yaml"
        finally:
            os.chdir(old)


def test_supervise_restarts_then_stops():
    with tempfile.TemporaryDirectory() as tmp:
        script = _COUNT + "sys.exit(1 if n == 0 else 0)\n"
        code, s, dt = run_sup(tmp, script, sup_cfg(tmp))
        assert code == 0 and s.codes == [1, 0] and s.spawns == 2, (code, s.codes)
        assert 1.9 <= dt < 8.0, dt                                      # one 2 s backoff
        log_text = (Path(tmp) / "supervisor.log").read_text(encoding="utf-8")
        assert "restarting in 2 s" in log_text


def test_supervise_usage_error_stops():
    with tempfile.TemporaryDirectory() as tmp:
        code, s, dt = run_sup(tmp, _COUNT + "sys.exit(2)\n", sup_cfg(tmp))
        assert code == 2 and s.codes == [2] and dt < 5.0


def test_supervise_kills_a_hung_child():
    with tempfile.TemporaryDirectory() as tmp:
        script = _COUNT + "time.sleep(60) if n == 0 else sys.exit(0)\n"   # first run: hangs, no heartbeat
        cfg = sup_cfg(tmp, supervise_boot_s=0.3, supervise_hang_s=0.3, shutdown_grace_s=1.0)
        code, s, dt = run_sup(tmp, script, cfg)
        assert code == 0 and s.hangs == 1 and s.spawns == 2 and s.codes[-1] == 0, (code, s.hangs, s.codes)
        assert dt < 8.0, dt


def test_supervise_fresh_heartbeat_is_not_a_hang():
    with tempfile.TemporaryDirectory() as tmp:
        script = _COUNT + ("hb = pathlib.Path(sys.argv[2])\n"
                           "for i in range(15):\n"
                           "    hb.write_text(json.dumps({'pid': os.getpid()})); time.sleep(0.1)\n"
                           "sys.exit(0)\n")
        cfg = sup_cfg(tmp, supervise_boot_s=0.2, supervise_hang_s=0.6)
        code, s, dt = run_sup(tmp, script, cfg)
        assert code == 0 and s.hangs == 0 and s.codes == [0], (s.hangs, s.codes)


def test_supervise_unwritable_heartbeat_turns_hang_detection_off():
    with tempfile.TemporaryDirectory() as tmp:
        blocker = Path(tmp) / "afile"
        blocker.write_text("x", encoding="utf-8")                        # its "directory" cannot be created
        script = _COUNT + "time.sleep(1.5); sys.exit(0)\n"
        cfg = sup_cfg(tmp, supervise_boot_s=0.2, supervise_hang_s=0.3, heartbeat_path=str(blocker / "hb.json"))
        code, s, dt = run_sup(tmp, script, cfg)
        assert code == 0 and s.hangs == 0 and s.codes == [0], (s.hangs, s.codes)
        assert "hang detection is off" in (Path(tmp) / "supervisor.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- health
def _health(tmp, eng, clock, **over):
    cfg = temp_cfg(tmp, **over)
    col = Collect()
    mon = HealthMonitor(cfg, eng, emit=col, mode="headless", run="r1", clock=clock, vram=False)
    return cfg, col, mon


def test_health_result_age_transitions():
    with tempfile.TemporaryDirectory() as tmp:
        clock = ManualClock(100.0)
        eng = FakeEngine()
        cfg, col, mon = _health(tmp, eng, clock)
        eng.publish(mk_res(0.0, []))
        s = mon.step()
        assert s["state"] == "ok" and s["ok"] and s["mode"] == "headless" and s["run"] == "r1", s
        for i in range(5):
            clock.advance(1.0)
            eng.publish(mk_res(float(i), []))
            assert mon.step()["state"] == "ok"
        assert col.types() == []
        clock.advance(cfg.health_result_age_s + 0.5)                     # no new result: pipeline stalled
        s = mon.step()
        assert s["state"] == "failed" and not s["ok"] and any("no new frame" in r for r in s["reasons"]), s
        clock.advance(2.0)
        mon.step()
        assert col.types() == ["pipeline_stalled"], col.types()          # edge-triggered: once
        assert 1.9 <= mon.fatal_for() <= 2.1
        eng.publish(mk_res(9.0, []))
        s = mon.step()
        assert s["state"] == "ok" and mon.fatal_for() == 0.0
        assert col.types() == ["pipeline_stalled", "pipeline_recovered"]
        mon.step()
        assert len(col) == 2


def test_health_detector_build_is_not_a_stall():
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as tmp:
        clock = ManualClock(100.0)
        eng = FakeEngine()
        eng.facedet = SimpleNamespace(building=True)
        eng.person = SimpleNamespace(building=False)
        cfg, col, mon = _health(tmp, eng, clock, supervise_boot_s=120.0)
        eng.publish(mk_res(0.0, []))
        for _ in range(10):                                              # 100 s of a first-frame TRT build
            clock.advance(10.0)
            s = mon.step()
            assert s["state"] == "degraded" and "detector building (one-time)" in s["reasons"], s
        assert mon.fatal_for() == 0.0 and col.types() == []
        eng.facedet.building = False                                     # done: the result age restarts now
        clock.advance(cfg.health_result_age_s - 1.0)
        assert mon.step()["state"] == "ok"
        clock.advance(2.0)
        assert mon.step()["state"] == "failed"
        # a build that outlasts supervise_boot_s counts as a hang again
        eng.publish(mk_res(1.0, []))
        eng.person.building = True
        mon.step()
        clock.advance(cfg.supervise_boot_s + 1.0)
        mon.step()
        clock.advance(cfg.health_result_age_s + 1.0)
        s = mon.step()
        assert s["state"] == "failed" and any("no new frame" in r for r in s["reasons"]), s


def test_health_camera_stall_reconnect_recover():
    with tempfile.TemporaryDirectory() as tmp:
        clock = ManualClock(100.0)
        cam = FakeCam(source="rtsp://***@cam/stream", name="rtsp://***@cam/stream")
        eng = FakeEngine(cam)
        cfg, col, mon = _health(tmp, eng, clock)
        eng.publish(mk_res(0.0, []))
        mon.step()
        cam.stalled, cam.stall_since = True, time.time() - 3.0
        clock.advance(20.0)                                              # results stop during a stall: not failed
        s = mon.step()
        assert s["state"] == "degraded" and any("stalled" in r for r in s["reasons"]), s
        mon.step()
        assert col.types() == ["source_stalled"]
        cam.reconnects = 1
        mon.step()
        assert col.types() == ["source_stalled", "source_reconnected"]
        cam.stalled, cam.stall_since = False, None
        eng.publish(mk_res(1.0, []))
        s = mon.step()
        assert s["state"] == "ok", s
        rec = col.last("source_recovered")
        assert rec is not None and rec.duration >= 2.9 and rec.data["name"] == "rtsp://***@cam/stream"
        mon.step()
        assert col.types() == ["source_stalled", "source_reconnected", "source_recovered"]
        # a stall beyond cam_stall_fatal_s is fatal
        cfg.cam_stall_fatal_s = 5.0
        cam.stalled, cam.stall_since = True, time.time() - 10.0
        assert mon.step()["state"] == "failed"


def test_health_detect_dead_and_files():
    with tempfile.TemporaryDirectory() as tmp:
        clock = ManualClock(100.0)
        eng = FakeEngine()
        cfg, col, mon = _health(tmp, eng, clock)
        eng.publish(mk_res(0.0, []))
        mon.step()
        eng.threads[0].alive = False
        s = mon.step()
        assert s["state"] == "failed" and "detect thread is not running" in s["reasons"]
        mon.step()
        assert col.types() == ["pipeline_stalled"]
        eng.threads[0] = FakeThread("detect")
        eng.publish(mk_res(1.0, []))
        assert mon.step()["state"] == "ok" and col.types()[-1] == "pipeline_recovered"
        # a paused file: no results for a long time is fine; low fps on a file too
        eng2 = FakeEngine(FakeCam(is_file=True, paused=True, name="clip.mp4", source="clip.mp4"))
        eng2.fps_det = 0.5
        _, col2, mon2 = _health(tmp, eng2, clock)
        eng2.publish(mk_res(0.0, []))
        mon2.step()
        clock.advance(120.0)
        assert mon2.step()["state"] == "ok" and col2.types() == []
        # low fps on a live source: degraded
        eng.fps_det = 1.0
        eng.publish(mk_res(2.0, []))
        s = mon.step()
        assert s["state"] == "degraded" and any("fps" in r for r in s["reasons"]), s


def test_health_snapshot_sections_and_scene_plugins():
    with tempfile.TemporaryDirectory() as tmp:
        clock = ManualClock(100.0)
        eng = FakeEngine()
        eng.recog_q = SimpleNamespace(qsize=lambda: 3)
        scene = SimpleNamespace(health=lambda: {"state": "error", "reason": "model missing", "device": ""})
        budget = SimpleNamespace(disabled=True)
        an = SimpleNamespace(name="behaviours", status=lambda: {"phone_use": "ok"})
        feed = SimpleNamespace(feed_ms=0.42, analysers=[an], budgets={id(an): budget})
        bus = SimpleNamespace(qsize=2, dropped=1, seq=10, subscriptions=(), run_id="rX", emit=lambda *a, **k: None)
        svc = SimpleNamespace(scene=scene, feed=feed, bus=bus, notify=None, rebuilder=None)
        cfg = temp_cfg(tmp)
        mon = HealthMonitor(cfg, eng, services=svc, mode="gui", clock=clock, vram=False)
        eng.publish(mk_res(0.0, []))
        s = mon.step()
        assert s["run"] == "rX" and s["queues"]["recog"] == 3 and s["queues"]["events_dropped"] == 1
        assert s["feed_ms"] == 0.42 and s["plugins"]["behaviours"] == "disabled"
        assert s["state"] == "degraded" and any("scene detector error" in r for r in s["reasons"])
        assert any("plugin behaviours disabled" in r for r in s["reasons"])
        json.dumps(s)                                                    # JSON-safe
        assert not Path(cfg.heartbeat_path).exists()                     # gui mode: no heartbeat


def test_heartbeat_written_atomically():
    with tempfile.TemporaryDirectory() as tmp:
        clock = ManualClock(100.0)
        eng = FakeEngine()
        cfg, col, mon = _health(tmp, eng, clock)
        hb = Path(cfg.heartbeat_path)
        eng.publish(mk_res(0.0, []))
        mon.step()
        d = json.loads(hb.read_text(encoding="utf-8"))
        assert d["pid"] == os.getpid() and d["state"] == "ok" and d["mono"] == 100.0 and d["wall"] > 0
        assert not hb.with_name(hb.name + ".tmp").exists()
        clock.advance(1.0)
        mon.step()
        assert mon.heartbeats == 1                                       # every 2 s, not every step
        clock.advance(1.0)
        mon.step()
        assert mon.heartbeats == 2 and json.loads(hb.read_text(encoding="utf-8"))["mono"] == 102.0
        assert write_heartbeat(Path(tmp) / "a" / "b.json", {"x": 1})
        # a reader never sees a partial file while the writer replaces it
        stop = threading.Event()
        bad = []

        def reader():
            while not stop.is_set():
                try:
                    json.loads(hb.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    pass
                except (PermissionError, ValueError) as e:
                    if isinstance(e, ValueError):
                        bad.append(e)
        t = threading.Thread(target=reader, daemon=True)
        t.start()
        for i in range(200):
            write_heartbeat(hb, {"pid": 1, "wall": time.time(), "mono": i, "state": "ok", "pad": "x" * 500})
        stop.set()
        t.join(2)
        assert not bad, bad[:1]


def test_health_thread_starts_and_stops():
    with tempfile.TemporaryDirectory() as tmp:
        eng = FakeEngine()
        cfg = temp_cfg(tmp)
        mon = HealthMonitor(cfg, eng, emit=Collect(), mode="headless", vram=False)
        try:
            mon.start()
            time.sleep(0.2)
            assert mon.snapshot()["state"] in ("ok", "failed", "degraded")
            assert Path(cfg.heartbeat_path).exists()
        finally:
            t0 = time.monotonic()
            mon.stop()
            assert not mon.is_alive() and time.monotonic() - t0 < 2.0


# ---------------------------------------------------------------------------------------------- runtime
def _get(url: str, timeout: float = 5.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_attach_services_fake_engine():
    from faceengine.service.runtime import attach_services
    with tempfile.TemporaryDirectory() as tmp:
        cfg = temp_cfg(tmp, events_hz=0.0)
        cam = FakeCam()
        eng = FakeEngine(cam)
        eng.gallery.names = {1: "Alice"}
        svc = attach_services(eng, cfg, "headless")
        try:
            assert svc.bus is not None and svc.ring is not None and svc.store is not None and svc.notify is not None
            assert svc.feed is not None and svc.health is not None and svc.places is not None
            assert svc.scene is None and svc.http is None and svc.untap is not None, svc.errors
            assert svc.places.scene == "cam-camera-0"
            assert svc.status()["components"]["feed"]
            for i in range(10):                                         # Alice walks in
                eng.publish(mk_res(i * 0.12, [mk_view(1, ident=1)], idx=i))
                time.sleep(0.12)
            eng.ids._event("New person found: Person 7 (5 faces)")       # through the tap
            # live settings: the web viewer on/off, dry-run
            assert svc.on_setting("http_enable", True) and svc.http is not None
            code, body = _get(svc.web_url() + "healthz")
            assert code in (200, 503) and json.loads(body)["state"] in ("ok", "degraded", "failed")
            svc.on_setting("http_enable", False)
            assert svc.http is None
            svc.on_setting("notify_dry_run", False)
            assert svc.notify.dry_run is False
            assert svc.on_setting("events_enable", False) is False      # needs a restart
        finally:
            t0 = time.monotonic()
            svc.stop()
            dt = time.monotonic() - t0
            svc.stop()                                                  # idempotent
        assert dt < 2.0, dt
        for t in threading.enumerate():
            assert t.name not in ("feed", "events", "health", "notify", "http", "mjpeg"), t.name
        assert "_event" not in vars(eng.ids)                              # untapped
        files = list(Path(cfg.events_dir).glob("events-*.jsonl"))
        assert files, "no JSONL file"
        types = [json.loads(line)["type"] for f in files for line in f.read_text(encoding="utf-8").splitlines()]
        assert types[0] == "service_started" and types[-1] == "service_stopping", types
        assert "person_entered_view" in types and "person_left_view" in types, types   # left: flushed at stop
        assert "person_promoted" in types
        assert Path(cfg.events_db).exists()


def test_attach_services_events_off_and_failing_piece():
    from faceengine.service import runtime
    with tempfile.TemporaryDirectory() as tmp:
        cfg = temp_cfg(tmp, events_enable=False)
        eng = FakeEngine()
        orig = runtime.Services.frame_size

        def boom(self):
            raise RuntimeError("no camera size")
        runtime.Services.frame_size = boom                              # places fail to open: the rest runs
        try:
            svc = runtime.attach_services(eng, cfg, "gui")
        finally:
            runtime.Services.frame_size = orig
        try:
            assert svc.places is None and "places" in svc.errors
            assert svc.feed is None and svc.store is None and svc.rules is None and svc.untap is None
            assert svc.bus is not None and svc.ring is not None and svc.health is not None
        finally:
            svc.stop()
        assert not Path(cfg.events_dir).exists()


class _StartEngine(FakeEngine):
    def __init__(self, fail: int = 0, **kw):
        super().__init__(**kw)
        self.fail = fail
        self.starts = 0
        self.stopped = False
        self.running = False

    def start(self):
        self.starts += 1
        if self.starts <= self.fail:
            raise RuntimeError("could not open source rtsp://u:secret@h/x")
        self.running = True

    def stop(self):
        self.stopped = True
        super().stop()


def test_start_with_retry_backoff_and_masking():
    from faceengine.service.runtime import start_with_retry
    cfg = SimpleNamespace(service_retry_max_s=5.0)
    eng = _StartEngine(fail=4)
    waits: list[float] = []
    stop = threading.Event()
    records: list[str] = []

    class H(logging.Handler):
        def emit(self, r):
            records.append(r.getMessage())
    h = H()
    logging.getLogger("faceengine.service").addHandler(h)
    try:
        assert start_with_retry(eng, cfg, stop, sleep=lambda d: waits.append(d) or False)
    finally:
        logging.getLogger("faceengine.service").removeHandler(h)
    assert eng.starts == 5 and waits == [2.0, 4.0, 5.0, 5.0], waits
    assert records and all("secret" not in m for m in records), records
    eng2 = _StartEngine(fail=99)
    stop.set()
    assert not start_with_retry(eng2, cfg, stop) and eng2.starts == 0


def test_heartbeat_while_the_source_is_down_and_without_health():
    from faceengine.service import runtime
    with tempfile.TemporaryDirectory() as tmp:
        cfg = temp_cfg(tmp, service_retry_max_s=60.0, shutdown_grace_s=10.0)
        hb = Path(cfg.heartbeat_path)
        # the camera is down at boot: start_with_retry keeps the supervisor's heartbeat fresh while it waits
        calls: list[str] = []
        stop = threading.Event()
        threading.Timer(2.5, stop.set).start()
        eng = _StartEngine(fail=99)
        assert not runtime.start_with_retry(eng, cfg, stop, beat=calls.append)
        assert eng.starts == 2 and len(calls) >= 4 and set(calls) == {"starting"}, (eng.starts, calls)
        beat = runtime._Beat(cfg)
        beat("starting")
        beat("starting")                                                 # throttled to HEARTBEAT_S
        assert beat.writes == 1 and json.loads(hb.read_text(encoding="utf-8"))["state"] == "starting"
        # the HealthMonitor failed to build: run_service's own loop writes the heartbeat
        hb.unlink()
        orig = runtime.attach_services

        def no_health(engine, c, mode):
            return SimpleNamespace(health=None, stop=lambda: None)
        runtime.attach_services = no_health
        try:
            code = runtime.run_service(cfg, SimpleNamespace(duration=1.0), engine_factory=lambda c: _StartEngine())
        finally:
            runtime.attach_services = orig
        assert code == 0 and json.loads(hb.read_text(encoding="utf-8"))["state"] == "unknown"


def test_run_service_duration_and_watchdog():
    from faceengine.service.runtime import run_service
    with tempfile.TemporaryDirectory() as tmp:
        cfg = temp_cfg(tmp, shutdown_grace_s=10.0)
        eng = _StartEngine()
        t0 = time.monotonic()
        code = run_service(cfg, SimpleNamespace(duration=1.0), engine_factory=lambda c: eng)
        assert code == 0 and eng.stopped and 0.9 <= time.monotonic() - t0 < 4.0
        # the source ends (engine.running turns False): exit 0
        eng = _StartEngine()

        def end_later():
            time.sleep(0.7)
            eng.running = False
        threading.Thread(target=end_later, daemon=True).start()
        assert run_service(cfg, SimpleNamespace(duration=None), engine_factory=lambda c: eng) == 0
        # the detect thread is dead: health failed for > watchdog_s -> exit 3
        cfg.watchdog_s = 0.5
        eng = _StartEngine()
        eng.threads[0].alive = False
        t0 = time.monotonic()
        code = run_service(cfg, SimpleNamespace(duration=10.0), engine_factory=lambda c: eng)
        assert code == 3 and time.monotonic() - t0 < 5.0, code
        # a model load failure: exit 1
        def bad(c):
            raise RuntimeError("model missing")
        assert run_service(cfg, SimpleNamespace(duration=1.0), engine_factory=bad) == 1
        # a stop request before the engine starts: exit 0
        ev = threading.Event()
        ev.set()
        assert run_service(cfg, SimpleNamespace(duration=1.0), engine_factory=lambda c: _StartEngine(fail=99),
                           stop_evt=ev) == 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname).1s %(name)s: %(message)s")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

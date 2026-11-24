"""WP2: event bus, sinks and notifiers (docs/EXTENSIONS_SPEC.md §8, §16). CPU-only, no engine, temp dirs only.

Run: .venv\\Scripts\\python.exe tests\\test_bus.py
"""
from __future__ import annotations

import datetime as dt
import io
import json
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.config import Config  # noqa: E402
from faceengine.events.bus import BATCH, EventBus, RateLimitedLog, Subscription, new_run_id  # noqa: E402
from faceengine.events.model import Event  # noqa: E402
from faceengine.events.notify import (DryRunNotifier, LogNotifier, Message, Notifier, NotifyDispatcher,  # noqa: E402
                                      PlaceholderNotifier)
from faceengine.events.sinks import JsonlSink, RingSink, StdoutSink, jsonl_files, read_jsonl  # noqa: E402
from faceengine.plugins import NOTIFIERS, SINKS  # noqa: E402
from fakes import Collect, ManualClock  # noqa: E402


# ---------------------------------------------------------------------------------------------- helpers
class ListSink:
    name = "list"

    def __init__(self):
        self.batches: list[list[Event]] = []
        self.flushes = 0
        self.closed = 0

    def write(self, batch):
        self.batches.append(list(batch))

    def flush(self):
        self.flushes += 1

    def close(self):
        self.closed += 1

    @property
    def events(self) -> list[Event]:
        return [e for b in self.batches for e in b]


class BadSink:
    name = "bad"

    def __init__(self):
        self.calls = 0

    def write(self, batch):
        self.calls += 1
        raise RuntimeError("sink exploded")

    def flush(self):
        raise RuntimeError("flush exploded")


class Proc:
    def __init__(self, raise_on_events=False):
        self.seen: list[Event] = []
        self.ticks: list[float] = []
        self.raise_on_events = raise_on_events

    def on_events(self, batch, now):
        if self.raise_on_events:
            raise ValueError("processor exploded")
        self.seen.extend(batch)

    def tick(self, now):
        self.ticks.append(now)


class Capture(logging.Handler):
    """Records formatted messages of one logger tree for the duration of a `with`."""

    def __init__(self, name: str = "faceengine"):
        super().__init__(logging.DEBUG)
        self.logger = logging.getLogger(name)
        self.msgs: list[str] = []

    def emit(self, record):
        self.msgs.append(record.getMessage())

    def __enter__(self):
        self._lvl, self._prop = self.logger.level, self.logger.propagate
        self.logger.addHandler(self)
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False                   # keep expected warnings out of the console
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self)
        self.logger.setLevel(self._lvl)
        self.logger.propagate = self._prop

    def count(self, text: str) -> int:
        return sum(text in m for m in self.msgs)


def cfg_with(**kw) -> Config:
    c = Config()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def mk_bus(**kw) -> EventBus:
    clock = kw.pop("clock", ManualClock(1_795_545_600.0))
    scene_fn = kw.pop("scene_fn", lambda: "cam-test")
    return EventBus(cfg_with(**kw), run="20261124-093011-4412", scene_fn=scene_fn, clock=clock)


def msg(rule="r1", text="hello", ev=None) -> Message:
    return Message(rule=rule, title="Title", text=text, event=ev or Event("rule_fired", subject="id:3"))


# ---------------------------------------------------------------------------------------------- bus
def test_seq_run_assignment_and_batching():
    bus = mk_bus()
    sink = ListSink()
    bus.add_sink(sink)
    for i in range(BATCH * 2 + 50):
        bus.emit("person_entered_view", subject=f"id:{i}", name="Alice")
    bus.publish(Event("zone_entered", wall=123.5, scene="kitchen", run="other-run"))
    assert bus.qsize == BATCH * 2 + 51
    assert bus.step() == BATCH and bus.step() == BATCH and bus.step() == 51 and bus.step() == 0
    assert [len(b) for b in sink.batches] == [BATCH, BATCH, 51]
    evs = sink.events
    assert [e.seq for e in evs] == list(range(1, len(evs) + 1)), "seq must be monotonic from 1"
    assert bus.seq == len(evs)
    assert all(e.run == "20261124-093011-4412" for e in evs[:-1])
    assert evs[0].wall == 1_795_545_600.0 and evs[0].scene == "cam-test"
    last = evs[-1]
    assert last.wall == 123.5 and last.scene == "kitchen" and last.run == "other-run", "preset fields are kept"
    assert bus.counts["person_entered_view"] == BATCH * 2 + 50 and bus.counts["zone_entered"] == 1
    rid = new_run_id(t=0.0, pid=42)
    assert rid.endswith("-42") and len(rid.split("-")) == 3


def test_full_queue_drops_oldest_and_counts():
    bus = mk_bus(events_queue=5)
    sink = ListSink()
    bus.add_sink(sink)
    for i in range(8):
        bus.emit("identity_note", data={"text": str(i)})
    assert bus.dropped == 3 and bus.qsize == 5
    bus.pump()
    assert [e.data["text"] for e in sink.events] == ["3", "4", "5", "6", "7"]
    assert bus.stats()["dropped"] == 3


def test_raising_sink_does_not_affect_others():
    bus = mk_bus()
    good1, bad, good2 = ListSink(), BadSink(), ListSink()
    bad_proc, proc = Proc(raise_on_events=True), Proc()
    for s in (good1, bad, good2):
        bus.add_sink(s)
    bus.add_processor(bad_proc)
    bus.add_processor(proc)
    sub = bus.subscribe()
    logging.getLogger("faceengine.events.bus").disabled = True
    try:
        for _ in range(5):
            bus.emit("door_crossed", direction="in")
            bus.step()
        bus.tick()                                      # BadSink.flush raises too
    finally:
        logging.getLogger("faceengine.events.bus").disabled = False
    assert len(good1.events) == 5 and len(good2.events) == 5 and len(proc.seen) == 5
    assert len(sub.get(0)) == 5
    assert bad.calls == 5
    assert bus.sink_errors["bad"] == 6 and bus.sink_errors["Proc"] == 5
    assert proc.ticks, "tick reached the good processor"


def test_emit_is_lenient_and_never_raises():
    bus = mk_bus()
    sink = ListSink()
    bus.add_sink(sink)
    with Capture("faceengine.events.bus") as cap:
        bus.emit("zone_entered", place="couch", bogus=1, data={"x": 2})     # unknown field -> data
        bus.emit("zone_entered", bogus=3)                                    # warned once per (type, field)
        bus.emit("my_custom_type", what="x")                                 # unregistered type: delivered
        bus.pump()
    evs = sink.events
    assert len(evs) == 3
    assert evs[0].place == "couch" and evs[0].data == {"x": 2, "bogus": 1}
    assert evs[1].data == {"bogus": 3}
    assert evs[2].type == "my_custom_type"
    assert cap.count("unknown field 'bogus'") == 1
    assert cap.count("'my_custom_type' is not registered") == 1


def test_scene_fn_failure_is_contained():
    def boom():
        raise RuntimeError("no places")
    bus = mk_bus(scene_fn=boom)
    sink = ListSink()
    bus.add_sink(sink)
    logging.getLogger("faceengine.events.bus").disabled = True
    try:
        bus.emit("person_entered_view")
        bus.pump()
    finally:
        logging.getLogger("faceengine.events.bus").disabled = False
    assert len(sink.events) == 1 and sink.events[0].scene == ""


def test_subscription_overflow_filter_and_wakeup():
    bus = mk_bus()
    sub = bus.subscribe(maxlen=3)
    only = bus.subscribe(maxlen=10, types={"zone_entered"})
    for i in range(5):
        bus.emit("person_entered_view", data={"i": i})
    bus.emit("zone_entered")
    bus.pump()
    got = sub.get(0)
    assert [e.type for e in got] == ["person_entered_view", "person_entered_view", "zone_entered"]
    assert sub.dropped == 3
    assert [e.type for e in only.get(0)] == ["zone_entered"] and only.dropped == 0
    assert sub.get(0) == [], "get() clears the buffer"
    t0 = time.perf_counter()
    assert sub.get(0.05) == [] and time.perf_counter() - t0 >= 0.04, "get waits for the timeout"
    # a waiting consumer is woken by delivery, and by unsubscribe
    out: list = []
    th = threading.Thread(target=lambda: out.append(sub.get(5.0)))
    th.start()
    time.sleep(0.05)
    bus.emit("zone_left")
    bus.pump()
    th.join(2)
    assert out and [e.type for e in out[0]] == ["zone_left"]
    th = threading.Thread(target=lambda: out.append(sub.get(5.0)))
    th.start()
    time.sleep(0.05)
    t0 = time.perf_counter()
    bus.unsubscribe(sub)
    th.join(2)
    assert not th.is_alive() and time.perf_counter() - t0 < 1.0 and out[-1] == []
    assert sub not in bus.subscriptions
    bus.emit("zone_left")
    bus.pump()
    assert sub.get(0) == [], "a closed subscription receives nothing"


def test_bus_thread_delivers_ticks_and_stops():
    bus = EventBus(cfg_with(), run="r-1")
    sink, proc = ListSink(), Proc()
    bus.add_sink(sink)
    bus.add_processor(proc)
    sub = bus.subscribe()
    bus.start()
    try:
        assert bus.name == "events" and bus.daemon
        bus.emit("service_started", data={"mode": "headless"})
        got = sub.get(2.0)
        assert [e.type for e in got] == ["service_started"] and got[0].seq == 1
        assert got[0].wall > 1e9, "wall filled from time.time()"
        deadline = time.time() + 2.5
        while not proc.ticks and time.time() < deadline:
            time.sleep(0.05)
        assert proc.ticks, "processors tick at >= 1 Hz without events"
        for _ in range(300):
            bus.emit("identity_note", level="debug")
    finally:
        t0 = time.perf_counter()
        bus.stop(drain_s=1.0)
        dt_stop = time.perf_counter() - t0
    assert not bus.is_alive() and dt_stop < 3.0
    assert len(sink.events) == 301, "stop drains the queue"
    assert sink.closed == 1 and sink.flushes >= 1
    bus.stop()                                           # idempotent
    assert sink.closed == 1
    bus.emit("zone_entered")                             # after stop: counted, not queued
    assert bus.late == 1 and bus.qsize == 0


def test_closed_subscription_never_blocks():
    """After unsubscribe / bus.stop every get() returns at once (buffered remainder first), also get(None)."""
    s = Subscription()
    s.offer([Event("a")])
    s.close()
    out: list = []

    def consume():
        for _ in range(3):
            out.append(s.get(None))

    th = threading.Thread(target=consume, daemon=True)
    t0 = time.perf_counter()
    th.start()
    th.join(1.0)
    assert not th.is_alive() and time.perf_counter() - t0 < 0.5, "get(None) on a closed subscription blocked"
    assert [[e.type for e in b] for b in out] == [["a"], [], []]
    t0 = time.perf_counter()
    assert s.get(1.0) == [] and s.get(1.0) == [] and time.perf_counter() - t0 < 0.1
    # a consumer looping on get(None) against a running bus ends promptly when the bus stops
    bus = EventBus(cfg_with(), run="r-sub")
    sub = bus.subscribe()
    calls: list = []

    def loop():
        while True:
            calls.append(sub.get(None))
            if sub.closed and len(calls) >= 3:
                return

    bus.start()
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    bus.emit("zone_entered")
    time.sleep(0.1)
    bus.stop()
    th.join(1.0)
    assert not th.is_alive(), "consumer still blocked after bus.stop()"
    assert sub.closed and any(b and b[0].type == "zone_entered" for b in calls)


class TickEmitter:
    """A processor whose tick() emits (like a RuleEngine `for:` timer coming due)."""

    def __init__(self, bus):
        self.bus = bus
        self.n = 0

    def tick(self, now):
        self.n += 1
        self.bus.emit("rule_fired", data={"tick": self.n})


def test_shutdown_tick_events_reach_sinks():
    for started in (False, True):
        bus = EventBus(cfg_with(), run="r-tick")
        sink = ListSink()
        bus.add_sink(sink)
        bus.add_processor(TickEmitter(bus))
        if started:
            bus.start()
            time.sleep(0.1)
        bus.stop()
        assert bus.late == 0, f"event from the shutdown tick dropped as late (started={started})"
        types = [e.type for e in sink.events]
        assert types and types[-1] == "rule_fired" and sink.closed == 1, (started, types)
        assert [e.seq for e in sink.events] == list(range(1, len(types) + 1))


def test_stop_without_start_drains_and_closes():
    bus = mk_bus()
    sink = ListSink()
    bus.add_sink(sink)
    bus.emit("zone_entered")
    bus.stop()
    assert len(sink.events) == 1 and sink.closed == 1 and bus.closed


def test_throughput_10k_events_three_sinks():
    tmp = tempfile.mkdtemp(prefix="fe_bus_perf_")
    cfg = cfg_with(events_dir=tmp, events_queue=20000)
    bus = EventBus(cfg, run="perf")
    jl = JsonlSink(cfg, today_fn=lambda: "2026-11-24")
    ring = RingSink(cfg)
    out = io.StringIO()
    bus.add_sink(jl)
    bus.add_sink(StdoutSink(cfg, stream=out))
    bus.add_sink(ring)
    t0 = time.perf_counter()
    bus.start()
    try:
        for i in range(10_000):
            bus.emit("behaviour_ended", subject="id:3", identity=3, name="Alice", what="phone_use",
                     duration=float(i), place="couch", place_name="Couch", data={"peak": 0.9, "reason": "off"})
        deadline = time.time() + 5
        while bus.seq < 10_000 and time.time() < deadline:
            time.sleep(0.005)
        elapsed = time.perf_counter() - t0
    finally:
        bus.stop()
    print(f"    10k events, 3 sinks: {elapsed * 1000:.0f} ms")
    assert bus.seq == 10_000 and bus.dropped == 0
    assert elapsed < 1.0, f"10k events took {elapsed:.2f} s"
    assert len(ring) == cfg.events_ring and out.getvalue().count("\n") == 10_000
    assert sum(1 for _ in read_jsonl(jl.path)) == 10_000


# ---------------------------------------------------------------------------------------------- jsonl
def test_jsonl_round_trip_non_ascii():
    tmp = Path(tempfile.mkdtemp(prefix="fe_jsonl_"))
    sink = JsonlSink(cfg_with(events_dir=str(tmp)), today_fn=lambda: dt.date(2026, 11, 24))
    evs = [Event("behaviour_ended", wall=1795545600.12, ts=8123.4, seq=1, run="r", scene="cam", subject="id:3",
                 identity=3, name="Zoë Ångström 李", place="couch", what="phone_use", duration=742.5,
                 data={"peak": 0.93, "reason": "off", "object": "cell phone"}),
           Event("person_entered_view", seq=2, run="r", name="Ünknown #7", unnamed=True, data={"view_key": 5})]
    sink.write(evs)
    sink.close()
    path = tmp / "events-2026-11-24.jsonl"
    assert sink.path == path and path.exists()
    raw = path.read_bytes()
    assert "Zoë Ångström 李".encode("utf-8") in raw, "non-ASCII is written as UTF-8, not escaped"
    assert raw.count(b"\n") == 2 and raw.endswith(b"\n")
    back = list(read_jsonl(path))
    assert [e.to_dict() for e in back] == [e.to_dict() for e in evs]
    assert json.loads(raw.splitlines()[0])["name"] == "Zoë Ångström 李"


def test_jsonl_torn_line_repair():
    tmp = Path(tempfile.mkdtemp(prefix="fe_jsonl_"))
    path = tmp / "events-2026-11-24.jsonl"
    path.write_bytes(b'{"type":"zone_entered","seq":1}\n{"type":"zone_le')       # crash mid-line
    sink = JsonlSink(cfg_with(events_dir=str(tmp)), today_fn=lambda: "2026-11-24")
    logging.getLogger("faceengine.events.sinks").disabled = True
    try:
        sink.write([Event("zone_left", seq=2, run="r")])
    finally:
        logging.getLogger("faceengine.events.sinks").disabled = False
    sink.close()
    lines = path.read_bytes().split(b"\n")
    assert lines[1] == b'{"type":"zone_le' and json.loads(lines[2])["type"] == "zone_left"
    assert [e.type for e in read_jsonl(path)] == ["zone_entered", "zone_left"], "the torn line is skipped"
    # a clean file gets no extra newline
    sink2 = JsonlSink(cfg_with(events_dir=str(tmp)), today_fn=lambda: "2026-11-24")
    sink2.write([Event("zone_entered", seq=3, run="r")])
    sink2.close()
    assert b"\n\n" not in path.read_bytes()


def test_jsonl_day_rotation_and_prune():
    tmp = Path(tempfile.mkdtemp(prefix="fe_jsonl_"))
    for name in ("events-2026-08-01.jsonl", "events-2026-08-01-1.jsonl", "events-2026-11-20.jsonl",
                 "notes.txt", "events-bad.jsonl"):
        (tmp / name).write_text('{"type":"zone_entered"}\n', encoding="utf-8")
    day = {"v": "2026-11-24"}
    sink = JsonlSink(cfg_with(events_dir=str(tmp), events_keep_days=30), today_fn=lambda: day["v"])
    logging.getLogger("faceengine.events.sinks").disabled = True
    try:
        sink.write([Event("zone_entered", seq=1, run="r")])
        names = sorted(p.name for p in tmp.iterdir())
        assert "events-2026-08-01.jsonl" not in names and "events-2026-08-01-1.jsonl" not in names, names
        assert {"events-2026-11-20.jsonl", "notes.txt", "events-bad.jsonl", "events-2026-11-24.jsonl"} <= set(names)
        day["v"] = "2026-12-21"                          # midnight passes: new file, 11-20 is now 31 days old
        sink.write([Event("zone_left", seq=2, run="r")])
        sink.close()
    finally:
        logging.getLogger("faceengine.events.sinks").disabled = False
    names = sorted(p.name for p in tmp.iterdir())
    assert "events-2026-11-20.jsonl" not in names and "events-2026-12-21.jsonl" in names, names
    assert [e.type for e in read_jsonl(tmp / "events-2026-11-24.jsonl")] == ["zone_entered"]
    assert [e.type for e in read_jsonl(tmp / "events-2026-12-21.jsonl")] == ["zone_left"]
    assert [p.name for p in jsonl_files(tmp)] == ["events-2026-11-24.jsonl", "events-2026-12-21.jsonl"]


def test_jsonl_size_roll():
    tmp = Path(tempfile.mkdtemp(prefix="fe_jsonl_"))
    sink = JsonlSink(cfg_with(events_dir=str(tmp)), today_fn=lambda: "2026-11-24", max_bytes=400)
    logging.getLogger("faceengine.events.sinks").disabled = True
    try:
        for i in range(30):
            sink.write([Event("identity_note", seq=i + 1, run="r", data={"text": f"note {i:03d}"})])
        sink.close()
        files = jsonl_files(tmp)
        assert len(files) >= 3 and files[0].name == "events-2026-11-24.jsonl"
        assert files[1].name == "events-2026-11-24-1.jsonl"
        assert all(p.stat().st_size <= 400 for p in files)
        seqs = [e.seq for p in files for e in read_jsonl(p)]
        assert seqs == list(range(1, 31)), "nothing lost or reordered across rolls"
        # a new sink continues the newest part, or the next one when it is full
        n_before = len(files)
        sink2 = JsonlSink(cfg_with(events_dir=str(tmp)), today_fn=lambda: "2026-11-24", max_bytes=400)
        sink2.write([Event("identity_note", seq=31, run="r")])
        sink2.close()
        files2 = jsonl_files(tmp)
        assert len(files2) in (n_before, n_before + 1) and sink2.path == files2[-1]
    finally:
        logging.getLogger("faceengine.events.sinks").disabled = False


def test_jsonl_io_error_reopens():
    tmp = Path(tempfile.mkdtemp(prefix="fe_jsonl_"))
    sink = JsonlSink(cfg_with(events_dir=str(tmp)), today_fn=lambda: "2026-11-24")
    sink.write([Event("zone_entered", seq=1)])

    class Broken:
        def write(self, b):
            raise OSError("disk full")

        def flush(self):
            pass

        def close(self):
            pass
    real = sink._f
    sink._f = Broken()
    try:
        sink.write([Event("zone_left", seq=2)])
        raise AssertionError("expected OSError")
    except OSError:
        pass
    real.close()
    assert sink._f is None
    sink.write([Event("zone_left", seq=3)])
    sink.close()
    assert [e.seq for e in read_jsonl(sink.path)] == [1, 3]


# ---------------------------------------------------------------------------------------------- stdout / ring
def test_stdout_title_rendering():
    out = io.StringIO()
    sink = StdoutSink(cfg_with(), stream=out)
    wall = time.mktime((2026, 11, 24, 9, 30, 11, 0, 0, -1))
    sink.write([Event("behaviour_ended", wall=wall, name="Alice", what="phone_use", duration=742.5),
                Event("person_entered_view", wall=wall),
                Event("identity_note", wall=wall, level="debug", data={"text": "hidden"}),
                Event("zone_left", wall=wall, name="Bob", place_name="Couch"),           # duration None -> "?"
                Event("no_such_type", wall=wall)])
    lines = out.getvalue().splitlines()
    assert lines[0] == "09:30:11 behaviour_ended  Alice stopped phone_use after 742 s", lines[0]
    assert lines[1] == "09:30:11 person_entered_view  Someone came into view"
    assert lines[2] == "09:30:11 zone_left  Bob left Couch after ? s"
    assert lines[3] == "09:30:11 no_such_type  no_such_type"
    assert len(lines) == 4, "debug events are not printed by default"
    # a console that cannot encode a name does not break the sink
    raw = io.BytesIO()
    cp = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
    StdoutSink(cfg_with(), stream=cp).write([Event("person_entered_view", wall=wall, name="Zoë")])
    cp.flush()
    assert raw.getvalue().decode("ascii").strip().endswith("Zo? came into view")


def test_ring_since_and_last():
    ring = RingSink(cfg_with(events_ring=5))
    ring.write([Event("zone_entered", seq=i) for i in range(1, 9)])
    assert len(ring) == 5 and ring.last_seq == 8
    assert [e.seq for e in ring.since(0)] == [4, 5, 6, 7, 8]
    assert [e.seq for e in ring.since(6)] == [7, 8]
    assert [e.seq for e in ring.since(4, limit=2)] == [5, 6], "paging returns the oldest after seq"
    assert ring.since(8) == [] and ring.since(100) == []
    assert [e.seq for e in ring.last(2)] == [7, 8] and len(ring.last(50)) == 5 and ring.last(0) == []
    assert RingSink(cfg_with()).maxlen == 1000


def test_sinks_registered():
    assert SINKS.get("jsonl") is JsonlSink and SINKS.get("stdout") is StdoutSink and SINKS.get("ring") is RingSink
    assert JsonlSink.name == "jsonl"
    assert NOTIFIERS.get("log") is LogNotifier and NOTIFIERS.get("dry_run") is DryRunNotifier


# ---------------------------------------------------------------------------------------------- notifiers
def test_dry_run_receives_routed_message():
    col = Collect()
    d = NotifyDispatcher(cfg_with(notify_dry_run=True), emit=col.emit)
    errs = d.configure({"log": {"type": "log"},
                        "phone": {"type": "ntfy", "server": "https://ntfy.sh", "token": "${NTFY_TOKEN}"}})
    assert errs == ["notifier 'phone': type 'ntfy' not implemented"], errs
    m = msg(text="Alice has been doom-scrolling")
    with Capture("faceengine.events.notify") as cap:
        assert d.submit("phone", m) and d.submit("log", m)
        assert d.pump() == 2
    assert [x.target for x in d.dry.sent] == ["phone", "log"]
    assert d.dry.sent[0].text == "Alice has been doom-scrolling" and d.dry.sent[0].rule == "r1"
    assert m.target == "", "the caller's Message is not mutated"
    assert cap.count("[dry-run] would send via phone: Alice has been doom-scrolling") == 1
    assert cap.count("NOTIFY[") == 0, "dry-run sends nothing for real"
    assert d.sent == 2 and col.events == []
    # live switch off: the log notifier now really runs
    d.set_dry_run(False)
    with Capture("faceengine.events.notify") as cap:
        d.submit("log", m)
        d.pump()
    assert cap.count("NOTIFY[r1] Alice has been doom-scrolling") == 1 and len(d.dry.sent) == 2


def test_unknown_notifier_type_becomes_placeholder():
    col = Collect()
    d = NotifyDispatcher(cfg_with(notify_dry_run=False), emit=col.emit)
    d.configure({"phone": {"type": "ntfy", "topic": "house"}, "chat": {"type": "discord"}})
    n = d.resolve("phone")
    assert isinstance(n, PlaceholderNotifier) and n.type_name == "ntfy" and n.instance == "phone"
    with Capture("faceengine.events.notify") as cap:
        for _ in range(3):
            d.submit("phone", msg())
        d.pump()
    assert cap.count("notifier type 'ntfy' not implemented") == 1, cap.msgs
    assert n.skipped == 3 and col.events == [], "a placeholder never produces notification_failed"
    assert d.has_target("phone") and d.has_target("log") and not d.has_target("nope")
    # a name that is neither an instance nor a type: warned once, notification_failed
    with Capture("faceengine.events.notify") as cap:
        d.submit("nope", msg())
        d.submit("nope", msg())
        d.pump()
    assert cap.count("unknown notifier 'nope'") == 1 and d.unknown == 2
    assert [e.type for e in col.events] == ["notification_failed"] * 2
    assert col.events[0].data == {"rule": "r1", "target": "nope", "error": "unknown notifier"}


def test_dispatcher_rate_limit():
    clock = ManualClock(100.0)
    d = NotifyDispatcher(cfg_with(notify_max_per_min=3), clock=clock)
    logging.getLogger("faceengine.events.notify").disabled = True
    try:
        res = [d.submit("log", msg(text=str(i))) for i in range(5)]
        assert res == [True, True, True, False, False] and d.rate_limited == 2 and d.qsize == 3
        clock.advance(30)
        assert not d.submit("log", msg()) and d.rate_limited == 3
        clock.advance(30.5)                               # the first three are > 60 s old
        assert d.submit("log", msg()) and d.submit("log", msg())
        assert d.pump() == 5 and d.sent == 5
    finally:
        logging.getLogger("faceengine.events.notify").disabled = False
    unlimited = NotifyDispatcher(cfg_with(notify_max_per_min=0))
    assert all(unlimited.submit("log", msg()) for _ in range(50)) and unlimited.rate_limited == 0


def test_dispatcher_queue_drops_oldest():
    d = NotifyDispatcher(cfg_with(notify_queue=2, notify_max_per_min=0))
    for i in range(4):
        d.submit("log", msg(text=str(i)))
    assert d.dropped == 2 and d.qsize == 2
    d.pump()
    assert [m.text for m in d.dry.sent] == ["2", "3"]


class _Boom(Notifier):
    def send(self, msg):
        raise ConnectionError("POST https://ntfy.sh/topic?token=abc123 failed")


class _Local(Notifier):
    bypass_dry_run = True

    def __init__(self, cfg, instance, options=None):
        super().__init__(cfg, instance, options)
        self.got: list[Message] = []

    def send(self, msg):
        self.got.append(msg)


class _Exploding(Notifier):
    def __init__(self, cfg, instance, options=None):
        raise ValueError("bad options")


def test_failed_send_emits_notification_failed_masked():
    NOTIFIERS.register("t_boom")(_Boom)
    NOTIFIERS.register("t_exploding")(_Exploding)
    try:
        col = Collect()
        d = NotifyDispatcher(cfg_with(notify_dry_run=False), emit=col.emit)
        logging.getLogger("faceengine.events.notify").disabled = True
        try:
            errs = d.configure({"phone": {"type": "t_boom"}, "broken": {"type": "t_exploding"}})
            assert len(errs) == 1 and "could not be set up" in errs[0]
            assert isinstance(d.resolve("broken"), PlaceholderNotifier)
            d.submit("phone", msg(rule="doomscroll"))
            d.submit("log", msg())
            d.pump()
        finally:
            logging.getLogger("faceengine.events.notify").disabled = False
        assert d.failed == 1 and d.sent == 1
        ev = col.last("notification_failed")
        assert ev is not None and ev.level == "warn" and ev.data["rule"] == "doomscroll"
        assert ev.data["target"] == "phone" and "ConnectionError" in ev.data["error"]
        assert "abc123" not in ev.data["error"] and "token=***" in ev.data["error"], ev.data["error"]
    finally:
        NOTIFIERS.unregister("t_boom")
        NOTIFIERS.unregister("t_exploding")


class _PathTokenBoom(Notifier):
    """Fails with its resolved token in the URL path and in a Bearer header (telegram / discord shapes)."""

    def send(self, msg):
        tok = self.option("token")
        raise ConnectionError(f"POST https://api.telegram.org/bot{tok}/sendMessage failed; "
                              f"401 Authorization: Bearer {self.option('bearer')}")


class _PathTokenExploding(Notifier):
    def __init__(self, cfg, instance, options=None):
        super().__init__(cfg, instance, options)
        raise ValueError(f"bad webhook https://discord.com/api/webhooks/1234/{self.option('url_token')}")


def test_failed_send_scrubs_resolved_secrets():
    NOTIFIERS.register("t_pathboom")(_PathTokenBoom)
    NOTIFIERS.register("t_pathexploding")(_PathTokenExploding)
    os.environ["FE_TEST_TOKEN"] = "123456:ABCdefSECRET"
    os.environ["FE_TEST_BEARER"] = "SECRETBEARERxyz"
    os.environ["FE_TEST_HOOK"] = "SECRETTOKENhook"
    try:
        col = Collect()
        d = NotifyDispatcher(cfg_with(notify_dry_run=False), emit=col.emit)
        with Capture("faceengine.events.notify") as cap:
            errs = d.configure({
                "tg": {"type": "t_pathboom", "token": "${FE_TEST_TOKEN}", "bearer": "Bearer=${FE_TEST_BEARER}"},
                "dc": {"type": "t_pathexploding", "url_token": "${FE_TEST_HOOK}"}})
            d.submit("tg", msg(rule="r-tg"))
            d.pump()
        assert d.failed == 1
        ev = col.last("notification_failed")
        err = ev.data["error"]
        assert "ConnectionError" in err and "bot***/sendMessage" in err, err
        assert "ABCdefSECRET" not in err and "SECRETBEARERxyz" not in err, err
        assert len(errs) == 1 and "SECRETTOKENhook" not in errs[0] and "webhooks/1234/***" in errs[0], errs
        logged = "\n".join(cap.msgs)
        assert "failed" in logged
        for secret in ("ABCdefSECRET", "SECRETBEARERxyz", "SECRETTOKENhook"):
            assert secret not in logged, f"{secret} logged"
        n = d.resolve("tg")
        assert n.secret_values()[0] == "Bearer=SECRETBEARERxyz" and "SECRETBEARERxyz" in n.secret_values()
    finally:
        for k in ("FE_TEST_TOKEN", "FE_TEST_BEARER", "FE_TEST_HOOK"):
            os.environ.pop(k, None)
        NOTIFIERS.unregister("t_pathboom")
        NOTIFIERS.unregister("t_pathexploding")


def test_bypass_dry_run_and_type_as_target():
    NOTIFIERS.register("t_local")(_Local)
    try:
        d = NotifyDispatcher(cfg_with(notify_dry_run=True))
        assert d.has_target("t_local") and "t_local" not in d.targets()
        d.submit("t_local", msg(text="toast!"))
        d.submit("log", msg())
        d.pump()
        n = d.resolve("t_local")
        assert isinstance(n, _Local) and [m.text for m in n.got] == ["toast!"] and n.got[0].target == "t_local"
        assert [m.target for m in d.dry.sent] == ["log"]
    finally:
        NOTIFIERS.unregister("t_local")


def test_notifier_option_expands_env_secrets():
    tmp = Path(tempfile.mkdtemp(prefix="fe_notify_"))
    env = tmp / "secrets.env"
    env.write_text("FE_TEST_FILE_TOKEN=from-file\n", encoding="utf-8")
    os.environ["FE_TEST_NTFY_TOKEN"] = "s3cret"
    try:
        n = Notifier(cfg_with(secrets_env=str(env)), "phone",
                     {"token": "${FE_TEST_NTFY_TOKEN}", "other": "${FE_TEST_FILE_TOKEN}", "port": 8080})
        assert n.option("token") == "s3cret" and n.option("other") == "from-file"
        assert n.option("port") == 8080 and n.option("missing", "d") == "d"
        assert n.options["token"] == "${FE_TEST_NTFY_TOKEN}", "stored options keep the placeholder"
        assert "s3cret" not in repr(n)
    finally:
        os.environ.pop("FE_TEST_NTFY_TOKEN", None)


def test_dispatcher_thread_delivers_and_stops():
    col = Collect()
    d = NotifyDispatcher(cfg_with(), emit=col.emit)
    d.start()
    try:
        assert d.name == "notify" and d.daemon
        for i in range(3):
            d.submit("log", msg(text=str(i)))
        deadline = time.time() + 2
        while len(d.dry.sent) < 3 and time.time() < deadline:
            time.sleep(0.02)
        assert [m.text for m in d.dry.sent] == ["0", "1", "2"]
    finally:
        t0 = time.perf_counter()
        d.stop()
        assert time.perf_counter() - t0 < 2.5 and not d.is_alive()
    assert not d.submit("log", msg()), "closed dispatcher refuses"
    d.stop()                                             # idempotent


def test_bus_and_dispatcher_wired():
    """notification_failed from the notify thread arrives on the bus like any other event."""
    NOTIFIERS.register("t_boom2")(_Boom)
    bus = EventBus(cfg_with(), run="wired")
    sub = bus.subscribe(types={"notification_failed"})
    d = NotifyDispatcher(cfg_with(notify_dry_run=False), emit=bus.emit)
    d.configure({"phone": {"type": "t_boom2"}})
    bus.start()
    d.start()
    logging.getLogger("faceengine.events.notify").disabled = True
    try:
        d.submit("phone", msg(rule="homecoming"))
        got = sub.get(3.0)
        assert [e.type for e in got] == ["notification_failed"] and got[0].data["rule"] == "homecoming"
        assert got[0].run == "wired" and got[0].seq >= 1
    finally:
        d.stop()
        bus.stop()
        logging.getLogger("faceengine.events.notify").disabled = False
        NOTIFIERS.unregister("t_boom2")


def test_rate_limited_log():
    lg = logging.getLogger("faceengine.events.test_rl")
    clock = ManualClock(0.0)
    rl = RateLimitedLog(lg, first=3, every_s=60.0, clock=clock)
    with Capture("faceengine.events.test_rl") as cap:
        for _ in range(10):
            try:
                raise RuntimeError("x")
            except RuntimeError:
                rl.exception("k", "boom")
        assert len(cap.msgs) == 3
        clock.advance(61)
        try:
            raise RuntimeError("x")
        except RuntimeError:
            rl.exception("k", "boom")
        assert len(cap.msgs) == 4 and "11 errors so far, 7 not logged" in cap.msgs[-1]


def test_subscription_standalone():
    s = Subscription(maxlen=2)
    s.offer([Event("a"), Event("b"), Event("c")])
    assert [e.type for e in s.get(0)] == ["b", "c"] and s.dropped == 1 and len(s) == 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname).1s %(name)s: %(message)s")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

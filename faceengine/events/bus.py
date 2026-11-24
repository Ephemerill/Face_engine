"""Event bus: the one place every emitter hands events to, and the thread ("events") that delivers them.

    bus = EventBus(cfg, run=new_run_id(), scene_fn=lambda: places.slug)
    bus.add_sink(RingSink(cfg)); bus.add_processor(rule_engine)
    sub = bus.subscribe(maxlen=256, types={"person_entered_view"})
    bus.start(); bus.emit("person_entered_view", subject="id:3", name="Alice"); ...; bus.stop()

`emit` / `publish` may be called from any thread (also inside `IdentityManager.lock`, via the taps) and are O(1):
the event goes into a bounded queue; when it is full the OLDEST event is dropped and counted (`dropped`). They never
raise. The bus thread takes batches of at most `BATCH` events, assigns `seq` (monotonic per run), `run`, `wall`
(when 0) and `scene` (when empty), then hands the batch to every sink, every processor and every subscription, in
that order. A sink or processor that raises is logged (rate-limited) and the others still get the batch. At least
once a second, also without events, processors get `tick(now)` and sinks `flush()`.

Sinks and processors run on the bus thread and must not block for more than a few ms; network work belongs to
notifiers (events/notify.py), which have their own thread.

The synchronous core (`step`, `pump`) lets tests drive the bus without starting the thread.
Stdlib only (docs/EXTENSIONS_SPEC.md §8).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter, deque
from dataclasses import fields
from typing import Any, Callable, Iterable

from .model import EVENT_TYPES, Event

log = logging.getLogger("faceengine.events.bus")

BATCH = 200                 # max events per delivery batch
WAIT_S = 0.25               # queue wait per loop (bounds the tick latency)
TICK_S = 1.0                # processors tick / sinks flush at least this often

_EVENT_FIELDS = frozenset(f.name for f in fields(Event))


def new_run_id(t: float | None = None, pid: int | None = None) -> str:
    """Run id "%Y%m%d-%H%M%S-<pid>" (local time)."""
    t = time.time() if t is None else t
    return f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(t))}-{os.getpid() if pid is None else pid}"


class RateLimitedLog:
    """Error logging that cannot flood the log: per key, the first `first` errors are logged with a traceback,
    then at most one line per `every_s` (with the number suppressed in between)."""

    def __init__(self, logger: logging.Logger, first: int = 3, every_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic):
        self.log, self.first, self.every_s, self.clock = logger, first, every_s, clock
        self.counts: Counter = Counter()
        self._last: dict[str, float] = {}
        self._quiet: Counter = Counter()

    def exception(self, key: str, msg: str, *args) -> None:
        self.counts[key] += 1
        n = self.counts[key]
        now = self.clock()
        if n <= self.first:
            self._last[key] = now
            self.log.exception(msg, *args)
            return
        if now - self._last.get(key, -1e18) >= self.every_s:
            self._last[key] = now
            skipped, self._quiet[key] = self._quiet[key], 0
            self.log.error(msg + " (%d errors so far, %d not logged)", *args, n, skipped, exc_info=True)
        else:
            self._quiet[key] += 1

    def warning(self, key: str, msg: str, *args) -> None:
        """Like exception() but without a traceback (for conditions, not exceptions)."""
        self.counts[key] += 1
        now = self.clock()
        if self.counts[key] <= self.first or now - self._last.get(key, -1e18) >= self.every_s:
            self._last[key] = now
            self.log.warning(msg, *args)


def _name_of(obj) -> str:
    return str(getattr(obj, "name", "") or type(obj).__name__)


# ---------------------------------------------------------------------------------------------- subscription
class Subscription:
    """A per-consumer buffer filled by the bus thread (SSE clients, the GUI timer). `get(timeout)` waits until
    something arrived (or the timeout / unsubscribe), then returns everything buffered and clears it. When the
    consumer falls behind, the oldest events are dropped and counted in `dropped`."""

    def __init__(self, maxlen: int = 256, types: set[str] | None = None):
        self.maxlen = max(1, int(maxlen))
        self.types = frozenset(types) if types else None
        self.dropped = 0
        self.closed = False
        self._q: deque[Event] = deque()
        self._lock = threading.Lock()
        self._ready = threading.Event()

    def offer(self, batch: Iterable[Event]) -> None:
        """Called by the bus thread. Never blocks."""
        types = self.types
        added = False
        with self._lock:
            if self.closed:
                return
            for ev in batch:
                if types is not None and ev.type not in types:
                    continue
                if len(self._q) >= self.maxlen:
                    self._q.popleft()
                    self.dropped += 1
                self._q.append(ev)
                added = True
        if added:
            self._ready.set()

    def get(self, timeout: float | None = None) -> list[Event]:
        """Everything buffered (oldest first), waiting up to `timeout` s for the first event. [] on timeout.
        Once the subscription is closed (unsubscribe, bus.stop) every call returns at once, without waiting:
        what was still buffered, then []. Consumers looping on get() should also check `closed`."""
        if not self.closed and (timeout is None or timeout > 0):
            self._ready.wait(timeout)
        with self._lock:
            out = list(self._q)
            self._q.clear()
            if not self.closed:                 # once closed, _ready stays set: later get() calls never block
                self._ready.clear()
        return out

    def __len__(self) -> int:
        return len(self._q)

    def close(self) -> None:
        with self._lock:
            self.closed = True
        self._ready.set()                       # wake a waiting consumer


# ---------------------------------------------------------------------------------------------- bus
class EventBus(threading.Thread):
    """See the module docstring. Counters for health: `seq`, `dropped`, `counts` (per type), `sink_errors`
    (per sink / processor name), `late` (emits after stop)."""

    def __init__(self, cfg, run: str, scene_fn: Callable[[], str] = lambda: "",
                 clock: Callable[[], float] = time.time, maxsize: int | None = None):
        super().__init__(name="events", daemon=True)
        self.cfg = cfg
        self.run_id = run
        self.scene_fn = scene_fn
        self.clock = clock
        self.maxsize = max(1, int(maxsize if maxsize is not None else getattr(cfg, "events_queue", 2048)))
        self.seq = 0
        self.dropped = 0
        self.late = 0
        self.counts: Counter = Counter()
        self.sink_errors: Counter = Counter()
        self._q: deque[Event] = deque()
        self._qlock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._closed = False
        self._step_lock = threading.Lock()      # step() from a test thread vs the bus thread
        self._sinks: tuple = ()
        self._processors: tuple = ()
        self._subs: tuple[Subscription, ...] = ()
        self._reg_lock = threading.Lock()
        self._drain_s = 1.0
        self._last_tick = time.monotonic()
        self._warned_types: set[str] = set()
        self._warned_fields: set[tuple[str, str]] = set()
        self._errlog = RateLimitedLog(log)

    # NOTE: threading.Thread.run is the loop, so the run id lives in `run_id` (Event.run is filled from it).

    # ------------------------------------------------------------------ producers (any thread)
    def emit(self, type: str, **fields) -> None:
        """Event(type, **fields) -> queue. Unknown field names go into `data` (warned once). Never raises."""
        try:
            try:
                ev = Event(type, **fields)
            except TypeError:
                ev = self._lenient(type, fields)
        except Exception:
            self._errlog.exception("emit", "could not build event %r", type)
            return
        self.publish(ev)

    def _lenient(self, type: str, fields: dict[str, Any]) -> Event:
        known = {k: v for k, v in fields.items() if k in _EVENT_FIELDS}
        extra = {k: v for k, v in fields.items() if k not in _EVENT_FIELDS}
        data = dict(known.pop("data", None) or {})
        for k, v in extra.items():
            data.setdefault(k, v)
            if (type, k) not in self._warned_fields:
                self._warned_fields.add((type, k))
                log.warning("event %s: unknown field '%s' moved into data", type, k)
        return Event(type, data=data, **known)

    def publish(self, ev: Event) -> None:
        """Queue a ready Event (O(1), never blocks). A full queue drops its oldest event."""
        if self._closed:
            self.late += 1
            return
        with self._qlock:
            if len(self._q) >= self.maxsize:
                self._q.popleft()
                self.dropped += 1
            self._q.append(ev)
        self._wake.set()

    @property
    def qsize(self) -> int:
        return len(self._q)

    # ------------------------------------------------------------------ consumers
    def add_sink(self, sink) -> None:
        """sink.write(batch: list[Event]); optional flush() and close()."""
        with self._reg_lock:
            self._sinks = self._sinks + (sink,)

    def remove_sink(self, sink) -> None:
        with self._reg_lock:
            self._sinks = tuple(s for s in self._sinks if s is not sink)

    def add_processor(self, p) -> None:
        """p.on_events(batch, now) and/or p.tick(now) (>= 1 Hz); both optional."""
        with self._reg_lock:
            self._processors = self._processors + (p,)

    def remove_processor(self, p) -> None:
        with self._reg_lock:
            self._processors = tuple(x for x in self._processors if x is not p)

    @property
    def sinks(self) -> tuple:
        return self._sinks

    @property
    def processors(self) -> tuple:
        return self._processors

    def subscribe(self, maxlen: int = 256, types: set[str] | None = None) -> Subscription:
        sub = Subscription(maxlen, types)
        with self._reg_lock:
            self._subs = self._subs + (sub,)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        with self._reg_lock:
            self._subs = tuple(s for s in self._subs if s is not sub)
        sub.close()

    @property
    def subscriptions(self) -> tuple[Subscription, ...]:
        return self._subs

    # ------------------------------------------------------------------ synchronous core
    def _take(self, n: int = BATCH) -> list[Event]:
        with self._qlock:
            k = min(n, len(self._q))
            batch = [self._q.popleft() for _ in range(k)]
            if not self._q:
                self._wake.clear()
        return batch

    def step(self, now: float | None = None) -> int:
        """Deliver one batch (<= BATCH queued events). Returns its size (0 when the queue was empty)."""
        with self._step_lock:
            batch = self._take()
            if batch:
                self._deliver(batch, self.clock() if now is None else now)
            return len(batch)

    def pump(self, now: float | None = None) -> int:
        """Deliver everything queued (including what delivery itself emits, up to 50 rounds). Returns the count."""
        total = 0
        for _ in range(50):
            n = self.step(now)
            if not n:
                break
            total += n
        return total

    def _scene(self) -> str:
        try:
            return str(self.scene_fn() or "")
        except Exception:
            self._errlog.exception("scene_fn", "event bus scene_fn failed")
            return ""

    def _deliver(self, batch: list[Event], now: float) -> None:
        scene = None
        run = self.run_id
        for ev in batch:
            self.seq += 1
            ev.seq = self.seq
            if not ev.run:
                ev.run = run
            if not ev.wall:
                ev.wall = now
            if not ev.scene:
                if scene is None:
                    scene = self._scene()
                ev.scene = scene
            self.counts[ev.type] += 1
            if ev.type not in EVENT_TYPES and ev.type not in self._warned_types:
                self._warned_types.add(ev.type)
                log.warning("event type '%s' is not registered (delivered anyway)", ev.type)
        for s in self._sinks:
            try:
                s.write(batch)
            except Exception:
                self._failed(s, "write")
        for p in self._processors:
            fn = getattr(p, "on_events", None)
            if fn is None:
                continue
            try:
                fn(batch, now)
            except Exception:
                self._failed(p, "on_events")
        for sub in self._subs:
            try:
                sub.offer(batch)
            except Exception:                   # a Subscription never raises; a duck-typed one might
                self._failed(sub, "offer")

    def _failed(self, obj, what: str) -> None:
        name = _name_of(obj)
        self.sink_errors[name] += 1
        self._errlog.exception(f"{name}.{what}", "event bus: %s.%s failed", name, what)

    def tick(self, now: float | None = None) -> None:
        """processors.tick(now) then sinks.flush(); the thread calls it at least once a second."""
        self._tick_processors(now)
        self.flush()

    def _tick_processors(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        for p in self._processors:
            fn = getattr(p, "tick", None)
            if fn is None:
                continue
            try:
                fn(now)
            except Exception:
                self._failed(p, "tick")

    def flush(self) -> None:
        for s in self._sinks:
            fn = getattr(s, "flush", None)
            if fn is None:
                continue
            try:
                fn()
            except Exception:
                self._failed(s, "flush")

    # ------------------------------------------------------------------ thread
    def run(self) -> None:                      # noqa: D401 (threading.Thread API)
        log.info("event bus started (run %s, queue %d)", self.run_id, self.maxsize)
        while not self._stopping.is_set():
            try:
                self._wake.wait(WAIT_S)
                if self._stopping.is_set():
                    break
                self.step()
                mono = time.monotonic()
                if mono - self._last_tick >= TICK_S:
                    self._last_tick = mono
                    self.tick()
            except Exception:                   # never let the bus thread die
                self._errlog.exception("loop", "event bus loop error")
                time.sleep(0.05)
        self._shutdown()

    def _shutdown(self) -> None:
        if self._closed:
            return
        deadline = time.monotonic() + max(0.0, self._drain_s)
        # drain, give processors a last tick (a due `for:` timer, a summary) and deliver what that emitted, all
        # while still open; only then refuse new events, deliver what raced in, flush and close the sinks
        self._drain(deadline)
        self._tick_processors()
        self._drain(deadline)
        self._closed = True
        self._drain(deadline)
        left = len(self._q)
        if left:
            log.warning("event bus stopped with %d undelivered events", left)
        self.flush()
        for s in self._sinks:
            fn = getattr(s, "close", None)
            if fn is None:
                continue
            try:
                fn()
            except Exception:
                self._failed(s, "close")
        for sub in self._subs:
            sub.close()
        log.info("event bus stopped (seq %d, dropped %d)", self.seq, self.dropped)

    def _drain(self, deadline: float) -> None:
        try:
            while self._q and time.monotonic() < deadline:
                self.step()
        except Exception:
            self._errlog.exception("drain", "event bus drain error")

    def stop(self, drain_s: float = 1.0) -> None:
        """Drain the queue (at most `drain_s`), tick + flush, close the sinks, wake subscribers; join(2).
        Safe to call more than once, and without the thread ever having been started."""
        self._drain_s = drain_s
        self._stopping.set()
        self._wake.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(max(0.0, drain_s) + 2.0)
            if self.is_alive():
                log.warning("event bus thread did not stop in time")
        elif not self.is_alive():
            self._shutdown()

    @property
    def closed(self) -> bool:
        return self._closed

    def stats(self) -> dict:
        """Cheap counters for health / the HTTP API."""
        return {"run": self.run_id, "seq": self.seq, "queued": len(self._q), "queue_max": self.maxsize,
                "dropped": self.dropped, "late": self.late, "subscribers": len(self._subs),
                "sink_errors": dict(self.sink_errors)}

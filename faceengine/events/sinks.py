"""Event sinks: where the bus writes every batch (docs/EXTENSIONS_SPEC.md §8).

    SINKS["jsonl"]   JsonlSink    <events_dir>/events-YYYY-MM-DD[-N].jsonl, one JSON object per line
    SINKS["stdout"]  StdoutSink   "HH:MM:SS type  <title>" per event (service mode)
    SINKS["ring"]    RingSink     in-memory replay buffer for SSE / the GUI (always installed)

A sink has `write(batch: list[Event])`, `flush()` and `close()`, all called on the bus thread only (RingSink's
readers are other threads, so it locks). Sinks must not block for more than a few ms. `read_jsonl` /
`jsonl_files` read the files back (stats rebuild, replay tools).

Stdlib only.
"""
from __future__ import annotations

import bisect
import datetime as _dt
import json
import logging
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import IO, Callable, Iterator

from ..plugins import SINKS
from .bus import RateLimitedLog
from .model import LEVELS, Event, render_title

log = logging.getLogger("faceengine.events.sinks")

_FILE_RE = re.compile(r"^events-(\d{4}-\d{2}-\d{2})(?:-(\d+))?\.jsonl$")


class Sink:
    """Base class. Subclasses register with `@SINKS.register("<name>")` and are built as `cls(cfg)`."""

    name: str = ""

    def __init__(self, cfg=None):
        self.cfg = cfg

    def write(self, batch: list[Event]) -> None:
        raise NotImplementedError

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def _day_str(v) -> str:
    """today_fn may return a date / datetime or a "YYYY-MM-DD" string."""
    if hasattr(v, "isoformat"):
        return v.isoformat()[:10]
    return str(v)[:10]


def _local_today() -> str:
    return time.strftime("%Y-%m-%d")


def jsonl_files(folder) -> list[Path]:
    """Every events-*.jsonl in `folder`, oldest first (date, then roll index)."""
    d = Path(folder)
    if not d.is_dir():
        return []
    out = []
    for p in d.iterdir():
        m = _FILE_RE.match(p.name)
        if m and p.is_file():
            out.append((m.group(1), int(m.group(2) or 0), p))
    return [p for _, _, p in sorted(out)]


def read_jsonl(path) -> Iterator[Event]:
    """Events of one JSONL file. Blank, torn or otherwise unparsable lines are skipped."""
    with open(path, "rb") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw.decode("utf-8"))
                if isinstance(d, dict) and "type" in d:
                    yield Event.from_dict(d)
            except (ValueError, TypeError, UnicodeDecodeError):
                continue


# ---------------------------------------------------------------------------------------------- jsonl
@SINKS.register("jsonl")
class JsonlSink(Sink):
    """Daily JSONL files in `events_dir` (local date from `today_fn`).

    - A file that reaches `events_max_mb` rolls to `events-YYYY-MM-DD-1.jsonl`, `-2`, ... (0 = never).
    - Files older than `events_keep_days` are deleted at open and at each date change (0 = keep all).
    - Opening an existing file whose last byte is not a newline (a line torn by a crash) writes "\\n" first.
    - Lines are written through a buffered binary handle (UTF-8, non-ASCII kept) and flushed once per batch.
    - An IO error closes the handle and propagates (the bus logs it); the next batch reopens the file.
    """

    def __init__(self, cfg=None, folder=None, today_fn: Callable[[], object] | None = None,
                 max_bytes: int | None = None, keep_days: int | None = None):
        super().__init__(cfg)
        self.folder = Path(folder if folder is not None else getattr(cfg, "events_dir"))
        self.today_fn = today_fn or _local_today
        if max_bytes is None:
            max_bytes = int(float(getattr(cfg, "events_max_mb", 50)) * 1_000_000)
        self.max_bytes = max(0, int(max_bytes))
        self.keep_days = int(keep_days if keep_days is not None else getattr(cfg, "events_keep_days", 90))
        self.path: Path | None = None
        self.written = 0
        self.skipped = 0
        self.pruned: list[str] = []
        self._f: IO[bytes] | None = None
        self._day = ""
        self._part = 0
        self._size = 0
        self._errlog = RateLimitedLog(log)

    # -------------------------------------------------------------- files
    def _name(self, day: str, part: int) -> Path:
        return self.folder / (f"events-{day}.jsonl" if part == 0 else f"events-{day}-{part}.jsonl")

    def _open(self, day: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        if day != self._day:
            self._prune(day)
        parts = [int(m.group(2) or 0) for p in self.folder.iterdir()
                 if (m := _FILE_RE.match(p.name)) and m.group(1) == day]
        part = max(parts) if parts else 0
        path = self._name(day, part)
        size = path.stat().st_size if path.exists() else 0
        if self.max_bytes and size >= self.max_bytes:
            part += 1
            path, size = self._name(day, part), 0
        self._open_path(path, size)
        self._day, self._part = day, part

    def _open_path(self, path: Path, size: int) -> None:
        torn = False
        if size > 0:
            with open(path, "rb") as f:
                f.seek(-1, 2)
                torn = f.read(1) != b"\n"
        self._f = open(path, "ab", buffering=1 << 16)
        self.path, self._size = path, size
        if torn:
            self._f.write(b"\n")
            self._size += 1
            log.warning("events file %s ended with a torn line; continuing on a new line", path.name)

    def _roll(self) -> None:
        self._close_file()
        self._part += 1
        path = self._name(self._day, self._part)
        self._open_path(path, path.stat().st_size if path.exists() else 0)
        log.info("events file rolled to %s", path.name)

    def _prune(self, day: str) -> None:
        if self.keep_days <= 0 or not self.folder.is_dir():
            return
        try:
            cutoff = (_dt.date.fromisoformat(day) - _dt.timedelta(days=self.keep_days)).isoformat()
        except ValueError:
            return
        for p in self.folder.iterdir():
            m = _FILE_RE.match(p.name)
            if not m or m.group(1) >= cutoff:
                continue
            try:
                p.unlink()
                self.pruned.append(p.name)
                log.info("pruned old events file %s", p.name)
            except OSError as e:
                log.warning("could not prune %s: %s", p.name, e)

    def _close_file(self) -> None:
        f, self._f = self._f, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass

    # -------------------------------------------------------------- sink API
    def write(self, batch: list[Event]) -> None:
        if not batch:
            return
        day = _day_str(self.today_fn())
        try:
            if self._f is None or day != self._day:
                self._close_file()
                self._open(day)
            f = self._f
            for ev in batch:
                try:
                    line = (ev.to_json() + "\n").encode("utf-8")
                except Exception:
                    self.skipped += 1
                    self._errlog.exception("encode", "event %s could not be serialised", getattr(ev, "type", "?"))
                    continue
                if self.max_bytes and self._size > 0 and self._size + len(line) > self.max_bytes:
                    self._roll()
                    f = self._f
                f.write(line)
                self._size += len(line)
                self.written += 1
            f.flush()
        except OSError:
            self._close_file()                  # reopen (with torn-line repair) on the next batch
            raise

    def flush(self) -> None:
        if self._f is not None:
            try:
                self._f.flush()
            except OSError:
                self._close_file()
                raise

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._close_file()


# ---------------------------------------------------------------------------------------------- stdout
@SINKS.register("stdout")
class StdoutSink(Sink):
    """One line per event: "HH:MM:SS type  <title>" (local time of ev.wall, title from the EventType template).
    Events below `min_level` (default "info", so debug notes are skipped) are not printed. The stream defaults to
    sys.stdout at write time (None under pythonw: nothing is written). Unencodable characters are replaced."""

    def __init__(self, cfg=None, stream: IO[str] | None = None, min_level: str = "info"):
        super().__init__(cfg)
        self.stream = stream
        self.min_rank = LEVELS.index(min_level) if min_level in LEVELS else 0

    def _out(self) -> IO[str] | None:
        return self.stream if self.stream is not None else sys.stdout

    @staticmethod
    def line(ev: Event) -> str:
        hms = time.strftime("%H:%M:%S", time.localtime(ev.wall or time.time()))
        return f"{hms} {ev.type}  {render_title(ev)}"

    def write(self, batch: list[Event]) -> None:
        out = self._out()
        if out is None:
            return
        lines = []
        for ev in batch:
            rank = LEVELS.index(ev.level) if ev.level in LEVELS else 1
            if rank >= self.min_rank:
                lines.append(self.line(ev))
        if not lines:
            return
        text = "\n".join(lines) + "\n"
        try:
            out.write(text)
        except UnicodeEncodeError:
            enc = getattr(out, "encoding", None) or "ascii"
            out.write(text.encode(enc, "replace").decode(enc, "replace"))
        self.flush()

    def flush(self) -> None:
        out = self._out()
        if out is not None:
            try:
                out.flush()
            except (OSError, ValueError):
                pass


# ---------------------------------------------------------------------------------------------- ring
@SINKS.register("ring")
class RingSink(Sink):
    """The newest `events_ring` events in memory (replay for SSE Last-Event-ID and /api/events, the GUI).
    Written by the bus thread, read by any thread."""

    def __init__(self, cfg=None, maxlen: int | None = None):
        super().__init__(cfg)
        n = maxlen if maxlen is not None else getattr(cfg, "events_ring", 1000)
        self.maxlen = max(1, int(n))
        self._q: deque[Event] = deque(maxlen=self.maxlen)
        self._lock = threading.Lock()

    def write(self, batch: list[Event]) -> None:
        with self._lock:
            self._q.extend(batch)

    def since(self, seq: int, limit: int = 500) -> list[Event]:
        """Events with `seq` greater than the given one, oldest first, at most `limit` (the OLDEST ones, so a
        client can page forward with the last seq it got)."""
        with self._lock:
            items = list(self._q)
        seqs = [e.seq for e in items]
        i = bisect.bisect_right(seqs, int(seq))
        return items[i:i + max(0, int(limit))]

    def last(self, n: int = 50) -> list[Event]:
        """The newest n events, oldest first."""
        n = max(0, int(n))
        with self._lock:
            if n >= len(self._q):
                return list(self._q)
            return list(self._q)[-n:] if n else []

    @property
    def last_seq(self) -> int:
        """seq of the newest event (0 when empty)."""
        with self._lock:
            return self._q[-1].seq if self._q else 0

    def __len__(self) -> int:
        return len(self._q)

    def clear(self) -> None:
        with self._lock:
            self._q.clear()

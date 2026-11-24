"""Event history and stats: the SQLite event store, declarative metrics, leaderboards and the daily summary
(docs/EXTENSIONS_SPEC.md §11.3).

    EventStore(cfg)                         sink "store": one executemany per bus batch into `events_db`
        .value(metric, subject, day)        one person's (or everyone's, subject=None) metric for a local date
        .leaderboard(metric, day, days)     [(subject, name, value)], best first, grouped by resolved subject
        .daily_summary(day)                 {"boards": {...}, "text": "..."}
        .tick(now)                          emits `daily_summary` once per local date at cfg.summary_time
        .close_dangling(current_run)        synthetic ends (data.reason="crash") for intervals a crash left open
                                            (runs not yet repaired only; a run with service_stopping is skipped)
        .rebuild_from_jsonl(folder)         re-import the JSONL event log
    Metric, METRICS                         `METRICS.register(name)(Metric(...))`, one line each
    python -m faceengine.events.stats [--day YYYY-MM-DD] [--metric phone_minutes] [--days 7] [--rebuild-from-jsonl]

The store is its own database (data/events.db, WAL, its own connection and lock). It never touches faces.db and has
no foreign keys: identities are merged and deleted, so every row keeps a name snapshot. Subjects are linked by
`aliases`: an anon subject that was promoted / recognised (per run) and a merged identity (global, run '*'), so
minutes an anon person collected before being recognised count for that person. Anon numbers restart every run,
so a subject that stayed anonymous is grouped per run (value(..., run=R) for anon:N counts only run R).

Days are LOCAL dates; an interval is credited to the day its end event was recorded.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from datetime import date as _date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

from ..plugins import METRICS, SINKS
from .model import EVENT_TYPES, Event

log = logging.getLogger("faceengine.stats")

ALIAS_MAX_HOPS = 8
BOARD_TOP = 3                         # entries per board in the daily summary
UNKNOWN_SUBJECT = "anon"              # leaderboard bucket for subjects that stayed anonymous
UNKNOWN_NAME = "Unknown"
NOT_STORED = frozenset({"identity_note"})
# start types whose open intervals close_dangling() ends after a crash (the end type comes from EVENT_TYPES)
DANGLING_STARTS = ("behaviour_started", "zone_entered", "person_entered_view")
ALIAS_REASONS = frozenset({"promoted", "recognised"})
META_DANGLING_HW = "dangling_hw"      # meta: runs are searched only among start / end rows at or after this wall
META_DANGLING_DONE = "dangling_done"  # meta: JSON list of the runs close_dangling() already repaired
DANGLING_DONE_KEEP = 500              # newest repaired runs remembered (older ones fall below the high-water mark)
DANGLING_HW_MARGIN_S = 86400.0        # the mark trails the current run's first wall by this (clock steps)
DANGLING_FIRST_RUNS = 3               # without a mark yet: the newest runs (by service_started) that are checked
SWAP_PAIR_S = 1.0                     # the reverse identity_changed of a swap is recorded within this
_COLS = ("run", "seq", "wall", "ts", "type", "subject", "identity", "name", "place", "place_kind", "what",
         "direction", "duration", "data")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(run TEXT, seq INTEGER, wall REAL, ts REAL, type TEXT, subject TEXT, identity INTEGER,
  name TEXT, place TEXT, place_kind TEXT, what TEXT, direction TEXT, duration REAL, data TEXT, PRIMARY KEY(run, seq));
CREATE INDEX IF NOT EXISTS ix_ev_type_wall ON events(type, wall);
CREATE INDEX IF NOT EXISTS ix_ev_subject ON events(subject, wall);
CREATE TABLE IF NOT EXISTS aliases(src TEXT, dst TEXT, run TEXT, wall REAL, PRIMARY KEY(src, run));
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
"""


# ---------------------------------------------------------------------------------------------- metrics
@dataclass(frozen=True)
class Metric:
    """kind: "sum_duration" (sum of `duration`, seconds x scale) | "count" (rows x scale). Filters are equality on
    the event columns; `data` keys match a column of that name (direction, place, ...) or a key of the JSON data."""
    name: str
    kind: str
    type: str
    what: str | None = None
    place_kind: str | None = None
    place: str | None = None
    data: dict | None = None
    unit: str = "min"
    scale: float = 1 / 60
    title: str = ""                   # board heading; defaults to the name with spaces

    @property
    def label(self) -> str:
        return self.title or self.name.replace("_", " ")


def metric(m: Metric) -> Metric:
    """Register a declarative metric under its own name."""
    return METRICS.register(m.name)(m)


phone_minutes = metric(Metric("phone_minutes", "sum_duration", "behaviour_ended", what="phone_use",
                              title="phone minutes"))
couch_hours = metric(Metric("couch_hours", "sum_duration", "zone_left", place_kind="couch", unit="h",
                            scale=1 / 3600, title="couch hours"))
sleep_hours = metric(Metric("sleep_hours", "sum_duration", "behaviour_ended", what="asleep", unit="h",
                            scale=1 / 3600, title="sleep hours"))
fridge_visits = metric(Metric("fridge_visits", "count", "zone_entered", place_kind="fridge", unit="", scale=1,
                              title="fridge visits"))
homecomings = metric(Metric("homecomings", "count", "door_crossed", data={"direction": "in"}, unit="", scale=1,
                            title="homecomings"))
seen_minutes = metric(Metric("seen_minutes", "sum_duration", "person_left_view", title="minutes in view"))


def get_metric(m) -> Metric:
    """A Metric, or a registered metric's name (KeyError lists the known ones)."""
    if isinstance(m, Metric):
        return m
    return METRICS.get(str(m))


# ---------------------------------------------------------------------------------------------- days
def parse_day(day) -> _date:
    """None -> today (local); "YYYY-MM-DD" / date / datetime -> date."""
    if day is None:
        return _date.today()
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, _date):
        return day
    return datetime.strptime(str(day).strip(), "%Y-%m-%d").date()


def day_range(day, days: int = 1) -> tuple[float, float]:
    """[start, end) epoch seconds covering `days` local dates ending with `day` (inclusive)."""
    d = parse_day(day)
    first = d - timedelta(days=max(1, int(days)) - 1)
    last = d + timedelta(days=1)
    return _local_midnight(first), _local_midnight(last)


def _local_midnight(d: _date) -> float:
    return time.mktime((d.year, d.month, d.day, 0, 0, 0, 0, 0, -1))


def _fmt_value(v: float, m: Metric) -> str:
    if not m.unit:
        return f"{v:.0f}"
    if m.unit == "h":
        return f"{v:.1f} h"
    return f"{v:.0f} {m.unit}"


# ---------------------------------------------------------------------------------------------- store
class EventStore:
    """SQLite event history (sink "store"). Thread-safe: every SQL call runs under `self.lock`; the connection
    is shared (`check_same_thread=False`). `emit` (settable) receives `daily_summary`; `gallery` (settable) gives
    current display names (`gallery.names`, read without its lock as elsewhere)."""

    def __init__(self, cfg, path: str | os.PathLike | None = None, emit: Callable[..., None] | None = None,
                 gallery=None, clock: Callable[[], float] = time.time,
                 local: Callable[[float], Any] = time.localtime):
        self.cfg = cfg
        self.path = str(path if path is not None else getattr(cfg, "events_db", ":memory:"))
        self.emit = emit
        self.gallery = gallery
        self.clock = clock
        self.local = local
        self.cap_s = float(getattr(cfg, "stats_dangling_cap_s", 3600.0))
        self.summary_time = str(getattr(cfg, "summary_time", "21:30") or "21:30")
        self.lock = threading.RLock()
        self.written = 0
        self.errors = 0
        self.last_dangling_scan = 0           # runs read by the last close_dangling()
        self._closed = False
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=5.0)
        with self.lock:
            if self.path != ":memory:":
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.executescript(SCHEMA)
            self.db.commit()
        self._summary_min = _summary_minute(self.summary_time)

    # ---------------------------------------------------------------- sink interface
    def write(self, batch: Iterable[Event]) -> int:
        """Store one bus batch (one executemany). identity_note and debug-level events are skipped. Returns the
        number of rows offered."""
        rows, aliases, started = [], [], []
        for ev in batch:
            if ev.type in NOT_STORED or ev.level == "debug":
                continue
            rows.append(_row(ev))
            d = ev.data or {}
            if ev.type == "identity_changed" and d.get("reason") in ALIAS_REASONS and d.get("from") and ev.subject:
                if str(d["from"]) != ev.subject:
                    aliases.append((str(d["from"]), ev.subject, ev.run, ev.wall))
            elif ev.type == "identity_merged" and d.get("src") is not None and d.get("dst") is not None:
                src, dst = _id_key(d["src"]), _id_key(d["dst"])
                if src != dst:
                    aliases.append((src, dst, "*", ev.wall))
            elif ev.type == "service_started":
                started.append(ev.run)
        if not rows:
            return 0
        with self.lock:
            if self._closed:
                return 0
            try:
                self.db.executemany(f"INSERT OR IGNORE INTO events({','.join(_COLS)}) "
                                    f"VALUES({','.join('?' * len(_COLS))})", rows)
                if aliases:
                    self.db.executemany("INSERT OR REPLACE INTO aliases(src, dst, run, wall) VALUES(?,?,?,?)",
                                        aliases)
                self.db.commit()
                self.written += len(rows)
            except sqlite3.Error:
                self.errors += 1
                self.db.rollback()
                raise
        if started:                         # a new run began: close what earlier runs left open (never the newest)
            try:
                self.close_dangling(started[-1])
            except Exception:
                log.exception("close_dangling failed")
        return len(rows)

    def flush(self) -> None:
        """Each write commits; nothing is buffered."""

    def close(self) -> None:
        with self.lock:
            if self._closed:
                return
            self._closed = True
            try:
                self.db.commit()
                self.db.close()
            except sqlite3.Error:
                log.exception("closing the event store failed")

    # ---------------------------------------------------------------- processor interface
    def on_events(self, batch, now: float | None = None) -> None:
        """Processor hook: rows arrive through write() (the sink side), so nothing to do here."""

    def tick(self, now: float | None = None) -> dict | None:
        """Emit `daily_summary` once per local date, at or after `summary_time`. The last date is kept in the DB
        (table meta), so a restart does not repeat it. Returns the summary when one was emitted."""
        now = self.clock() if now is None else now
        if self._summary_min is None or self._closed:
            return None
        tm = self.local(now)
        if tm.tm_hour * 60 + tm.tm_min < self._summary_min:
            return None
        today = time.strftime("%Y-%m-%d", tm)
        if self.get_meta("last_summary") == today:
            return None
        self.set_meta("last_summary", today)
        try:
            s = self.daily_summary(today)
        except Exception:
            log.exception("daily summary failed")
            return None
        if self.emit is not None:
            try:
                self.emit("daily_summary", wall=now, level="notice",
                          data={"day": today, "boards": s["boards"], "text": s["text"]})
            except Exception:
                log.exception("emitting daily_summary failed")
        return s

    # ---------------------------------------------------------------- meta
    def get_meta(self, k: str) -> str | None:
        with self.lock:
            r = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return r[0] if r else None

    def set_meta(self, k: str, v: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (k, str(v)))
            self.db.commit()

    # ---------------------------------------------------------------- aliases
    def _alias_map(self) -> dict[tuple[str, str], str]:
        with self.lock:
            rows = self.db.execute("SELECT src, dst, run FROM aliases").fetchall()
        return {(src, run): dst for src, dst, run in rows}

    def resolve(self, subject: str | None, run: str = "*", amap: dict | None = None) -> str | None:
        """Follow the alias chain (per-run aliases first, then global merges), at most 8 hops."""
        if not subject:
            return subject
        amap = self._alias_map() if amap is None else amap
        s, seen = subject, {subject}
        for _ in range(ALIAS_MAX_HOPS):
            nxt = amap.get((s, run)) or amap.get((s, "*"))
            if nxt is None or nxt in seen:
                break
            seen.add(nxt)
            s = nxt
        return s

    # ---------------------------------------------------------------- queries
    def _rows(self, m: Metric, start: float, end: float) -> list[tuple]:
        sql = ["SELECT run, subject, identity, name, duration, wall, data, direction, place, place_kind, what "
               "FROM events WHERE type=? AND wall>=? AND wall<?"]
        args: list[Any] = [m.type, start, end]
        for col in ("what", "place_kind", "place"):
            v = getattr(m, col)
            if v is not None:
                sql.append(f"AND {col}=?")
                args.append(v)
        with self.lock:
            rows = self.db.execute(" ".join(sql), args).fetchall()
        if m.data:
            rows = [r for r in rows if _data_match(r, m.data)]
        return rows

    def _grouped(self, m: Metric, start: float, end: float) -> dict[str, dict]:
        """resolved subject -> {value, name}. The name is the newest snapshot, preferring rows recorded under the
        resolved subject itself (so "Unknown #7" rows credited to id:12 do not name it). No subject -> "".
        Anon numbers restart every run, so a subject that stayed anonymous is keyed "anon:N@<run>"."""
        amap = self._alias_map()
        out: dict[str, dict] = {}
        for run, subj, _ident, name, dur, wall, _d, *_rest in self._rows(m, start, end):
            res = self.resolve(subj, run, amap) or ""
            key = _anon_key(res, run) if res.startswith("anon:") else res
            g = out.setdefault(key, {"value": 0.0, "name": None, "rank": None})
            g["value"] += (float(dur or 0.0) if m.kind == "sum_duration" else 1.0) * m.scale
            rank = (subj == res, float(wall or 0.0))
            if name and (g["rank"] is None or rank >= g["rank"]):
                g["name"], g["rank"] = name, rank
        return out

    def value(self, metric, subject: str | None, day=None, days: int = 1, run: str | None = None) -> float | int:
        """The metric for one subject (resolved through aliases) or, with subject None, everyone, over `days`
        local dates ending with `day` (default today). Anon numbers restart every run: with `run`, an anon subject
        is resolved through that run's aliases and only that run's rows count; without it, every run's anon:N of
        the window is summed. Count metrics with an integral scale return an int."""
        m = get_metric(metric)
        start, end = day_range(day, days)
        g = self._grouped(m, start, end)
        if subject is None:
            return _out_value(m, sum(x["value"] for x in g.values()))
        res = self.resolve(subject, run or "*") or ""
        if not res.startswith("anon:"):
            hit = g.get(res)
            return _out_value(m, hit["value"] if hit else 0.0)
        if run:
            hit = g.get(_anon_key(res, run))
            return _out_value(m, hit["value"] if hit else 0.0)
        return _out_value(m, sum(x["value"] for k, x in g.items() if k.partition("@")[0] == res))

    def leaderboard(self, metric, day=None, days: int = 1) -> list[tuple[str, str, float]]:
        """[(subject, name, value)] best first. Grouped by resolved subject; the name is the gallery's current name
        when a gallery is set, else the newest snapshot; subjects that stayed anonymous are bucketed as "Unknown"."""
        m = get_metric(metric)
        start, end = day_range(day, days)
        board: dict[str, list] = {}
        names = getattr(self.gallery, "names", None) or {}
        for subj, x in self._grouped(m, start, end).items():
            if not subj:
                continue
            if subj.startswith("anon:"):
                key, name = UNKNOWN_SUBJECT, UNKNOWN_NAME
            else:
                key, name = subj, x["name"] or subj
                if subj.startswith("id:"):
                    try:
                        gname = names.get(int(subj[3:]))
                    except (ValueError, AttributeError):
                        gname = None
                    if gname:
                        name = gname
            e = board.setdefault(key, [key, name, 0.0])
            e[2] += x["value"]
        out = [(k, n, _out_value(m, v)) for k, n, v in board.values() if v > 0]
        out.sort(key=lambda r: (-r[2], str(r[1]).casefold()))
        return out

    def daily_summary(self, day=None) -> dict:
        """{"boards": {metric: [{"subject","name","value","unit"}, ...top 3]}, "text": one readable line}."""
        d = parse_day(day)
        boards: dict[str, list[dict]] = {}
        parts: list[str] = []
        for name, m in METRICS.items():
            try:
                rows = self.leaderboard(m, d)[:BOARD_TOP]
            except Exception:
                log.exception("leaderboard %s failed", name)
                continue
            if not rows:
                continue
            boards[name] = [{"subject": s, "name": n, "value": round(v, 3), "unit": m.unit} for s, n, v in rows]
            parts.append(f"{m.label}: " + ", ".join(f"{n} {_fmt_value(v, m)}" for _s, n, v in rows))
        when = d.strftime("%a %d %b")
        text = f"{when}: " + "; ".join(parts) if parts else f"{when}: a quiet day, nothing to report"
        return {"boards": boards, "text": text}

    # ---------------------------------------------------------------- crash repair
    def close_dangling(self, current_run: str | None = None) -> int:
        """For every earlier run (not `current_run`) that ended without `service_stopping`: each started interval
        (behaviour / zone / in view) with no end gets a synthetic end row (data.reason="crash") at that run's last
        wall, its duration = last wall - start, capped at stats_dangling_cap_s. Returns the count.

        Starts are paired with ends inside the run in seq order, following every identity_changed of the run (any
        reason; a swap exchanges the two subjects once) the way behaviours / zones / presence rename their open
        episodes, so an episode that started as id:5 and ended as id:7 is closed. The synthetic end carries the
        subject the episode had at the end of the run (idempotent: a second pass finds it closed).

        Cost: only runs not yet repaired are read. Repaired runs are kept in meta (`dangling_done`) and only start /
        end rows at or after a wall high-water mark (`dangling_hw`: the current run's first wall minus
        DANGLING_HW_MARGIN_S) are searched for runs, so a restart reads about one run however long the history.
        Without a mark yet (a store from an earlier build) the newest DANGLING_FIRST_RUNS runs are checked; with no
        current run (a manual call) and no mark, the whole history is."""
        ends = {s: EVENT_TYPES[s].ends for s in DANGLING_STARTS if s in EVENT_TYPES and EVENT_TYPES[s].ends}
        if not ends:
            return 0
        types = list(ends) + list(ends.values())
        scan = types + ["identity_changed", "service_stopping"]
        q, qs = ",".join("?" * len(types)), ",".join("?" * len(scan))
        hw = _to_float(self.get_meta(META_DANGLING_HW))
        done = _load_list(self.get_meta(META_DANGLING_DONE))
        done_set = set(done)
        cur_first = None
        if current_run:
            with self.lock:
                cur_first = self.db.execute("SELECT MIN(wall) FROM events WHERE run=?", (current_run,)).fetchone()[0]
        recent: list[str] = []
        if hw is not None:
            floor = hw
        elif cur_first is not None:
            # no mark yet (a store written before it existed): earlier builds repaired every older run at each
            # start, so only the newest runs can still be open
            floor = float(cur_first) - DANGLING_HW_MARGIN_S
            with self.lock:
                recent = [r[0] for r in self.db.execute(
                    "SELECT run FROM events WHERE type='service_started' ORDER BY wall DESC LIMIT ?",
                    (DANGLING_FIRST_RUNS,)).fetchall()]
        else:
            floor = -1e18
        with self.lock:
            runs = [r[0] for r in self.db.execute(
                f"SELECT DISTINCT run FROM events WHERE type IN ({q}) AND wall>=?", [*types, floor]).fetchall()]
        runs = list(dict.fromkeys(recent + runs))
        amap = self._alias_map()
        new_rows: list[tuple] = []
        scanned, last_walls = 0, []
        for run in runs:
            if run == current_run or run in done_set:
                continue
            scanned += 1
            with self.lock:
                rows = self.db.execute(
                    f"SELECT {','.join(_COLS)} FROM events WHERE run=? AND type IN ({qs}) ORDER BY seq",
                    [run, *scan]).fetchall()
                last_wall, max_seq = self.db.execute(
                    "SELECT MAX(wall), MAX(seq) FROM events WHERE run=?", (run,)).fetchone()
            last_walls.append(float(last_wall or 0.0))
            done.append(run)
            done_set.add(run)
            open_ = self._open_intervals(run, rows, ends, amap)
            if open_ is None:                                # stopped cleanly: its ends were emitted on shutdown
                continue
            seq = int(max_seq or 0)
            for (start_t, _subj, _what, _place), starts in open_.items():
                for rec in starts:
                    seq += 1
                    dur = max(0.0, min(self.cap_s, float(last_wall or rec["wall"]) - float(rec["wall"])))
                    data = {"reason": "crash", "synthetic": True}
                    new_rows.append((run, seq, last_wall, None, ends[start_t], rec["subject"], rec["identity"],
                                     rec["name"], rec["place"], rec["place_kind"], rec["what"], rec["direction"],
                                     dur, json.dumps(data, separators=(",", ":"))))
        if cur_first is not None:
            new_hw = float(cur_first) - DANGLING_HW_MARGIN_S
        else:                                                # no current run: every run seen so far is repaired
            new_hw = max(last_walls + ([hw] if hw is not None else [])) - DANGLING_HW_MARGIN_S \
                if last_walls or hw is not None else None
        self.last_dangling_scan = scanned
        with self.lock:
            if new_rows:
                self.db.executemany(f"INSERT OR IGNORE INTO events({','.join(_COLS)}) "
                                    f"VALUES({','.join('?' * len(_COLS))})", new_rows)
            if scanned:
                self.db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)",
                                (META_DANGLING_DONE, json.dumps(done[-DANGLING_DONE_KEEP:])))
            if new_hw is not None:
                self.db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (META_DANGLING_HW, repr(new_hw)))
            self.db.commit()
        if new_rows:
            log.info("closed %d interval(s) left open by earlier runs", len(new_rows))
        return len(new_rows)

    def _open_intervals(self, run: str, rows: list[tuple], ends: dict[str, str],
                        amap: dict) -> dict[tuple, list[dict]] | None:
        """Pair one run's start / end rows (seq order) -> {(start type, subject, what, place): [open start rows]},
        or None when the run contains service_stopping. Subjects are resolved through the aliases and renamed by
        each identity_changed; an open row's subject / identity / name are updated to the new subject."""
        start_of = {e: s for s, e in ends.items()}
        open_: dict[tuple, list[dict]] = {}
        last_swap: tuple | None = None
        for r in rows:
            rec = dict(zip(_COLS, r))
            t = rec["type"]
            if t == "service_stopping":
                return None
            if t == "identity_changed":
                d = _load_dict(rec["data"])
                src, dst = d.get("from"), rec["subject"]
                if not src or not dst or str(src) == dst:
                    continue
                src = str(src)
                a, b = self.resolve(src, run, amap) or "", self.resolve(dst, run, amap) or ""
                new_info = {"subject": dst, "identity": rec["identity"], "name": rec["name"]}
                if not d.get("swap"):
                    last_swap = None
                    if a != b:
                        _rename_open(open_, {a: (b, new_info)})
                    continue
                if last_swap is not None and last_swap[:2] == (b, a) \
                        and abs(float(rec["wall"] or 0.0) - last_swap[2]) <= SWAP_PAIR_S:
                    last_swap = None                       # the reverse half of a swap already exchanged
                    continue
                last_swap = (a, b, float(rec["wall"] or 0.0))
                if a != b:
                    ident = int(src[3:]) if src.startswith("id:") and src[3:].isdigit() else None
                    old_info = {"subject": src, "identity": ident, "name": d.get("from_name")}
                    _rename_open(open_, {a: (b, new_info), b: (a, old_info)})
                continue
            subj = self.resolve(rec["subject"], run, amap) or ""
            if t in ends:
                open_.setdefault((t, subj, rec["what"] or "", rec["place"] or ""), []).append(rec)
                continue
            key = (start_of.get(t), subj, rec["what"] or "", rec["place"] or "")
            if open_.get(key):
                open_[key].pop(0)
            elif rec["place"] is None:                       # an end without place closes any open place
                for k in open_:
                    if k[:3] == key[:3] and open_[k]:
                        open_[k].pop(0)
                        break
        return open_

    # ---------------------------------------------------------------- JSONL import
    def rebuild_from_jsonl(self, folder=None, batch: int = 500) -> int:
        """Replace the events and aliases with the JSONL log in `folder` (default cfg.events_dir), in file order.
        Torn or non-JSON lines are skipped. Returns the number of events read."""
        folder = Path(folder if folder is not None else getattr(self.cfg, "events_dir", "."))
        files = sorted(folder.glob("events-*.jsonl"), key=_jsonl_order) if folder.is_dir() else []
        with self.lock:
            self.db.execute("DELETE FROM events")
            self.db.execute("DELETE FROM aliases")
            self.db.execute("DELETE FROM meta WHERE k = ?", (META_DANGLING_DONE,))
            # a full first pass: the rebuilt history is repaired as it is read back, run by run
            self.db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (META_DANGLING_HW, repr(-1e18)))
            self.db.commit()
        n, buf, bad = 0, [], 0
        for p in files:
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        buf.append(Event.from_dict(json.loads(line)))
                    except (ValueError, TypeError):
                        bad += 1
                        continue
                    n += 1
                    if len(buf) >= batch:
                        self.write(buf)
                        buf = []
        if buf:
            self.write(buf)
        if bad:
            log.warning("rebuild: skipped %d unreadable line(s)", bad)
        log.info("rebuilt the event store from %d file(s), %d event(s)", len(files), n)
        return n


SINKS.register("store")(EventStore)


# ---------------------------------------------------------------------------------------------- helpers
def _row(ev: Event) -> tuple:
    d = ev.to_dict().get("data")
    return (ev.run, int(ev.seq), float(ev.wall or 0.0), ev.ts, ev.type, ev.subject, ev.identity, ev.name, ev.place,
            ev.place_kind, ev.what, ev.direction, ev.duration,
            json.dumps(d, ensure_ascii=False, separators=(",", ":")) if d else None)


def _id_key(v) -> str:
    s = str(v)
    return s if ":" in s else f"id:{s}"


def _anon_key(subject: str, run: str | None) -> str:
    """Group key of a subject that stayed anonymous: anon numbers restart every run."""
    return f"{subject}@{run or ''}"


def _out_value(m: Metric, v: float) -> float | int:
    """Counts with an integral scale come back as int (a template "#{today_fridge_visits}" reads "#1")."""
    if m.kind == "count" and float(m.scale).is_integer():
        return int(round(v))
    return v


def _to_float(s: str | None) -> float | None:
    try:
        return float(s) if s is not None else None
    except ValueError:
        return None


def _load_list(s: str | None) -> list[str]:
    try:
        v = json.loads(s) if s else []
    except ValueError:
        return []
    return [str(x) for x in v] if isinstance(v, list) else []


def _load_dict(s: str | None) -> dict:
    try:
        v = json.loads(s) if s else {}
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


def _rename_open(open_: dict[tuple, list[dict]], mapping: dict[str, tuple[str, dict]]) -> None:
    """Move open intervals between subjects at once (a swap maps a -> b and b -> a). mapping: resolved subject ->
    (new resolved subject, {subject, identity, name} written into the moved rows; a None name keeps the old)."""
    moved: list[tuple[tuple, list[dict]]] = []
    for k in [k for k in open_ if k[1] in mapping]:
        lst = open_.pop(k)
        if not lst:
            continue
        new, info = mapping[k[1]]
        for rec in lst:
            rec["subject"], rec["identity"] = info["subject"], info["identity"]
            if info.get("name"):
                rec["name"] = info["name"]
        moved.append(((k[0], new, k[2], k[3]), lst))
    for nk, lst in moved:
        cur = open_.setdefault(nk, [])
        cur.extend(lst)
        cur.sort(key=lambda rec: int(rec["seq"] or 0))


_ROW_COLS = {"direction": 7, "place": 8, "place_kind": 9, "what": 10}


def _data_match(row: tuple, want: dict) -> bool:
    data = None
    for k, v in want.items():
        if k in _ROW_COLS:
            got = row[_ROW_COLS[k]]
        else:
            if data is None:
                try:
                    data = json.loads(row[6]) if row[6] else {}
                except ValueError:
                    data = {}
            got = data.get(k)
        if got != v and str(got) != str(v):
            return False
    return True


def _summary_minute(s: str) -> int | None:
    s = str(s or "").strip().lower()
    if s in ("", "off", "none"):
        return None
    try:
        h, m = s.split(":")
        h, m = int(h), int(m)
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError
        return h * 60 + m
    except ValueError:
        log.warning("summary_time %r is not HH:MM; the daily summary is off", s)
        return None


def _jsonl_order(p: Path):
    # events-YYYY-MM-DD.jsonl, then events-YYYY-MM-DD-1.jsonl, -2, ...
    stem = p.stem[len("events-"):]
    day, roll = stem[:10], stem[11:]
    return day, int(roll) if roll.isdigit() else 0


# ---------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m faceengine.events.stats", description="Event stats and leaderboards")
    ap.add_argument("--day", help="local date YYYY-MM-DD (default today)")
    ap.add_argument("--metric", help="one metric (default: all)")
    ap.add_argument("--days", type=int, default=1, help="window of days ending with --day")
    ap.add_argument("--rebuild-from-jsonl", action="store_true", help="rebuild the store from the JSONL log first")
    ap.add_argument("--db", help="event database (default cfg.events_db)")
    ap.add_argument("--events-dir", help="JSONL folder (default cfg.events_dir)")
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):        # names may not fit a cp1252 console
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    from ..config import Config
    cfg = Config()
    try:
        day = parse_day(a.day)
    except ValueError:
        print(f"bad --day {a.day!r} (use YYYY-MM-DD)", file=sys.stderr)
        return 2
    path = a.db or cfg.events_db
    if not a.rebuild_from_jsonl and not os.path.exists(path):
        print(f"(no event database at {path} yet)", file=sys.stderr)
        path = ":memory:"
    store = EventStore(cfg, path=path)
    try:
        if a.rebuild_from_jsonl:
            n = store.rebuild_from_jsonl(a.events_dir or cfg.events_dir)
            print(f"rebuilt {path} from {n} event(s)")
        try:
            metrics = [get_metric(a.metric)] if a.metric else [m for _n, m in METRICS.items()]
        except KeyError as e:
            print(str(e).strip("'\""), file=sys.stderr)
            return 2
        span = f"{day}" if a.days <= 1 else f"{day - timedelta(days=a.days - 1)} .. {day}"
        result = {m.name: store.leaderboard(m, day, a.days) for m in metrics}
        if a.json:
            print(json.dumps({"day": str(day), "days": a.days,
                              "boards": {k: [{"subject": s, "name": n, "value": v} for s, n, v in rows]
                                         for k, rows in result.items()}}, ensure_ascii=False, indent=2))
            return 0
        print(f"Stats for {span}")
        for m in metrics:
            rows = result[m.name]
            print(f"\n  {m.label}" + (f" ({m.unit})" if m.unit else ""))
            if not rows:
                print("    (none)")
            for i, (s, n, v) in enumerate(rows, 1):
                print(f"    {i:>2}. {n:<24} {_fmt_value(v, m):>10}   {s}")
        if a.days <= 1:
            print("\n" + store.daily_summary(day)["text"])
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())

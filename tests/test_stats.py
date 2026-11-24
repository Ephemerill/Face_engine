"""WP7 event store and stats: metrics, aliases, leaderboards, crash repair, daily summary, JSONL rebuild, CLI.

    python tests/test_stats.py
"""
from __future__ import annotations

import io
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.config import Config  # noqa: E402
from faceengine.events.model import Event  # noqa: E402
from faceengine.events.rules import RuleEngine  # noqa: E402
from faceengine.events.stats import METRICS, EventStore, day_range, main  # noqa: E402
from faceengine.plugins import SINKS  # noqa: E402
from fakes import Collect, ManualClock  # noqa: E402

DAY = "2026-11-24"


def lt(hh: int, mm: int = 0, day: int = 24) -> float:
    """Epoch seconds of a LOCAL time on 2026-11-<day> (days are local dates in the store)."""
    return time.mktime((2026, 11, day, hh, mm, 0, 0, 0, -1))


class Seq:
    """Builds events with bus-like run / seq numbering."""

    def __init__(self, run: str = "20261124-080000-1"):
        self.run, self.seq = run, 0

    def __call__(self, type_: str, wall: float, **kw) -> Event:
        self.seq += 1
        return Event(type_, wall=wall, seq=self.seq, run=self.run, **kw)


class Tmp:
    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="fe_stats_")
        self.cfg = Config()
        self.cfg.events_db = os.path.join(self.dir, "events.db")
        self.cfg.events_dir = os.path.join(self.dir, "events")
        self.stores: list[EventStore] = []

    def store(self, name: str = "events.db", **kw) -> EventStore:
        s = EventStore(self.cfg, path=os.path.join(self.dir, name), **kw)
        self.stores.append(s)
        return s

    def close(self):
        for s in self.stores:
            s.close()
        shutil.rmtree(self.dir, ignore_errors=True)


ALICE = dict(subject="id:3", identity=3, name="Alice")
BOB = dict(subject="id:4", identity=4, name="Bob")


def phone(ev: Seq, wall: float, minutes: float, who: dict) -> Event:
    return ev("behaviour_ended", wall, what="phone_use", duration=minutes * 60, **who)


# ============================================================================================== basics
def test_store_registered_and_schema():
    assert "store" in SINKS and SINKS.get("store") is EventStore
    assert {"phone_minutes", "couch_hours", "sleep_hours", "fridge_visits", "homecomings",
            "seen_minutes"} <= set(METRICS.names())
    t = Tmp()
    try:
        s = t.store()
        tables = {r[0] for r in s.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"events", "aliases", "meta"} <= tables
        assert s.db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        a, b = day_range(DAY)
        assert b - a in (86400, 82800, 90000) and time.localtime(a).tm_hour == 0
        a7, _ = day_range(DAY, 7)
        assert round((b - a7) / 86400) == 7
    finally:
        t.close()


def test_metrics_from_a_batch():
    t = Tmp()
    try:
        s = t.store()
        ev = Seq()
        batch = [
            ev("service_started", lt(8), data={"mode": "headless"}),
            phone(ev, lt(9), 10, ALICE), phone(ev, lt(10), 5.5, ALICE), phone(ev, lt(11), 3, BOB),
            ev("behaviour_ended", lt(11), what="holding_object", duration=600, **ALICE),
            ev("zone_left", lt(12), place="couch", place_kind="couch", duration=5400, **BOB),
            ev("zone_left", lt(13), place="desk", place_kind="desk", duration=3600, **BOB),
            ev("zone_entered", lt(1), place="fridge", place_kind="fridge", **ALICE),
            ev("zone_entered", lt(2), place="fridge", place_kind="fridge", **ALICE),
            ev("zone_entered", lt(3), place="fridge", place_kind="fridge", **BOB),
            ev("door_crossed", lt(18), place="front", direction="in", **ALICE),
            ev("door_crossed", lt(19), place="front", direction="out", **ALICE),
            ev("identity_note", lt(9), data={"text": "chatty"}),
            ev("person_entered_view", lt(9), level="debug", **ALICE),
            phone(ev, lt(9, day=23), 99, ALICE),                         # yesterday
        ]
        assert s.write(batch) == len(batch) - 2
        n = s.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert n == len(batch) - 2
        assert not s.db.execute("SELECT 1 FROM events WHERE type IN ('identity_note', 'person_entered_view')"
                                ).fetchall()
        assert abs(s.value("phone_minutes", "id:3", DAY) - 15.5) < 1e-9
        assert abs(s.value("phone_minutes", "id:4", DAY) - 3) < 1e-9
        assert abs(s.value("phone_minutes", None, DAY) - 18.5) < 1e-9
        assert abs(s.value("phone_minutes", "id:3", DAY, days=2) - 114.5) < 1e-9
        assert abs(s.value("couch_hours", "id:4", DAY) - 1.5) < 1e-9
        assert s.value("fridge_visits", "id:3", DAY) == 2 and s.value("fridge_visits", "id:4", DAY) == 1
        assert s.value("homecomings", "id:3", DAY) == 1
        assert s.value("phone_minutes", "id:99", DAY) == 0
        # re-writing the same (run, seq) rows is idempotent
        s.write(batch)
        assert s.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == n
        try:
            s.value("no_such_metric", None, DAY)
        except KeyError:
            pass
        else:
            raise AssertionError("unknown metric accepted")
    finally:
        t.close()


# ============================================================================================== aliases
def test_promoted_alias_credits_anon_minutes():
    t = Tmp()
    try:
        s = t.store()
        ev = Seq()
        s.write([phone(ev, lt(9), 4, dict(subject="anon:7", name="Unknown #7"))])
        s.write([ev("identity_changed", lt(9, 5), subject="id:12", identity=12, name="Person 12", unnamed=True,
                    data={"from": "anon:7", "from_name": "Unknown #7", "reason": "promoted"}),
                 phone(ev, lt(10), 6, dict(subject="id:12", identity=12, name="Person 12", unnamed=True))])
        assert abs(s.value("phone_minutes", "id:12", DAY) - 10) < 1e-9
        assert s.resolve("anon:7", ev.run) == "id:12" and s.resolve("anon:7", "other-run") == "anon:7"
        board = s.leaderboard("phone_minutes", DAY)
        assert board == [("id:12", "Person 12", 10.0)], board
        # a 'corrected' identity change does not alias
        s.write([ev("identity_changed", lt(11), **BOB, data={"from": "anon:8", "reason": "corrected"})])
        assert s.resolve("anon:8", ev.run) == "anon:8"
    finally:
        t.close()


def test_global_merge_alias_sums_two_ids():
    t = Tmp()
    try:
        s = t.store()
        a, b = Seq("run-a"), Seq("run-b")
        s.write([phone(a, lt(9), 7, dict(subject="id:7", identity=7, name="Person 7", unnamed=True))])
        s.write([phone(b, lt(10), 5, ALICE)])
        s.write([b("identity_merged", lt(11), data={"src": 7, "dst": 3})])
        assert s.resolve("id:7", "run-a") == "id:3"
        assert abs(s.value("phone_minutes", "id:3", DAY) - 12) < 1e-9
        assert abs(s.value("phone_minutes", "id:7", DAY) - 12) < 1e-9      # the old id resolves too
        board = s.leaderboard("phone_minutes", DAY)
        assert board == [("id:3", "Alice", 12.0)], board
        # a chain anon -> id:7 -> id:3, and a cycle does not hang
        s.write([a("identity_changed", lt(9, 30), subject="id:7", identity=7,
                   data={"from": "anon:2", "reason": "recognised"})])
        assert s.resolve("anon:2", "run-a") == "id:3"
        s.write([b("identity_merged", lt(12), data={"src": 3, "dst": 7})])
        assert s.resolve("id:7", "x") in ("id:3", "id:7")
    finally:
        t.close()


def test_leaderboard_order_gallery_names_and_unknown_bucket():
    t = Tmp()
    try:
        gallery = SimpleNamespace(names={3: "Alice Cooper", 4: "Bob"})
        s = t.store(gallery=gallery)
        ev = Seq()
        s.write([phone(ev, lt(9), 10, ALICE), phone(ev, lt(9), 25, BOB),
                 phone(ev, lt(9), 3, dict(subject="anon:1", name="Unknown #1")),
                 phone(ev, lt(9), 4, dict(subject="anon:2", name="Unknown #2")),
                 phone(ev, lt(9), 1, dict(subject="id:12", identity=12, name="Person 12", unnamed=True)),
                 phone(ev, lt(9), 0, dict(subject="id:13", identity=13, name="Person 13"))])
        board = s.leaderboard("phone_minutes", DAY)
        assert [r[1] for r in board] == ["Bob", "Alice Cooper", "Unknown", "Person 12"], board
        assert board[2] == ("anon", "Unknown", 7.0)
        s.gallery = None
        assert s.leaderboard("phone_minutes", DAY)[1][1] == "Alice"            # snapshot without a gallery
        assert s.leaderboard("phone_minutes", "2026-11-23") == []
    finally:
        t.close()


# ============================================================================================== crash repair
def test_close_dangling_caps_and_is_idempotent():
    t = Tmp()
    try:
        t.cfg.stats_dangling_cap_s = 1800.0
        s = t.store()
        a = Seq("run-a")
        s.write([a("service_started", lt(8)),
                 a("behaviour_started", lt(9), what="phone_use", place="couch", **ALICE),        # never ends
                 a("zone_entered", lt(9), place="couch", place_kind="couch", **BOB),            # never ends
                 a("zone_entered", lt(9, 30), place="desk", place_kind="desk", **ALICE),
                 a("zone_left", lt(9, 40), place="desk", place_kind="desk", duration=600, **ALICE),
                 a("behaviour_started", lt(9, 50), what="holding_object", **BOB),
                 a("behaviour_ended", lt(9, 52), what="holding_object", duration=120, **BOB),
                 a("person_entered_view", lt(9, 55), subject="anon:5", name="Unknown #5"),
                 a("identity_changed", lt(9, 56), **ALICE, data={"from": "anon:5", "reason": "recognised"}),
                 a("person_left_view", lt(9, 58), duration=180, **ALICE),     # ends anon:5's visit (renamed)
                 a("zone_left", lt(10), place="x", place_kind="x", duration=1, subject="id:9")])  # last wall
        b = Seq("run-b")
        s.write([b("service_started", lt(12)),
                 b("behaviour_started", lt(12, 1), what="phone_use", **ALICE)])       # current run: left alone
        rows = s.db.execute("SELECT type, subject, what, place, duration, wall, data, run FROM events "
                            "WHERE data LIKE '%crash%' ORDER BY seq").fetchall()
        got = sorted((r[0], r[1], r[2], r[3]) for r in rows)
        assert got == [("behaviour_ended", "id:3", "phone_use", "couch"),
                       ("zone_left", "id:4", None, "couch")], got
        for r in rows:
            assert r[4] == 1800.0 and r[5] == lt(10) and r[7] == "run-a"       # 3600 s capped to 1800
        assert abs(s.value("couch_hours", "id:4", DAY) - 0.5) < 1e-9
        assert s.close_dangling("run-b") == 0                                 # idempotent
        assert s.close_dangling() == 1                                        # run-b's start once b is "earlier"
    finally:
        t.close()


def _synthetic(s: EventStore) -> list[tuple]:
    return s.db.execute("SELECT run, type, subject, name, what, duration FROM events WHERE data LIKE '%crash%' "
                        "ORDER BY run, seq").fetchall()


def test_close_dangling_follows_identity_changes_and_skips_clean_stops():
    t = Tmp()
    try:
        s = t.store(gallery=SimpleNamespace(names={5: "Bob", 7: "Carl"}))
        # r1: corrected id:5 -> id:7 mid-episode, clean stop
        a = Seq("r1")
        s.write([a("service_started", lt(8)),
                 a("behaviour_started", lt(9), what="phone_use", subject="id:5", identity=5, name="Bob"),
                 a("identity_changed", lt(9, 5), subject="id:7", identity=7, name="Carl",
                   data={"from": "id:5", "from_name": "Bob", "reason": "corrected"}),
                 a("behaviour_ended", lt(9, 20), what="phone_use", duration=1200, subject="id:7", identity=7,
                   name="Carl"),
                 a("person_entered_view", lt(9, 30), **ALICE),
                 a("identity_changed", lt(9, 31), subject="anon:9", name="Unknown #9",
                   data={"from": "id:3", "from_name": "Alice", "reason": "hidden"}),
                 a("person_left_view", lt(9, 32), subject="anon:9", name="Unknown #9", duration=120),
                 a("service_stopping", lt(11))])
        # r2: crash; the same rename, but the episode never ends; and a swap whose ends are under the swapped names
        b = Seq("r2")
        s.write([b("service_started", lt(12)),
                 b("behaviour_started", lt(12, 1), what="phone_use", subject="id:5", identity=5, name="Bob"),
                 b("identity_changed", lt(12, 2), subject="id:7", identity=7, name="Carl",
                   data={"from": "id:5", "from_name": "Bob", "reason": "corrected"}),
                 b("zone_entered", lt(12, 3), place="couch", place_kind="couch", **ALICE),
                 b("zone_entered", lt(12, 3), place="couch", place_kind="couch", **BOB),
                 b("identity_changed", lt(12, 4), **BOB, data={"from": "id:3", "from_name": "Alice",
                                                               "reason": "corrected", "swap": True}),
                 b("identity_changed", lt(12, 4), **ALICE, data={"from": "id:4", "from_name": "Bob",
                                                                 "reason": "corrected", "swap": True}),
                 b("zone_left", lt(12, 10), place="couch", place_kind="couch", duration=420, **ALICE),
                 b("zone_left", lt(12, 11), place="couch", place_kind="couch", duration=480, **BOB),
                 b("zone_entered", lt(12, 20), place="x", place_kind="x", subject="id:8")])     # last wall
        c = Seq("r3")
        s.write([c("service_started", lt(13))])
        syn = sorted(_synthetic(s))
        # r1 stopped cleanly: nothing; r2: the renamed phone episode, closed under its CURRENT subject (and the
        # zone left open at the last wall), not the swapped couch visits
        assert syn == [("r2", "behaviour_ended", "id:7", "Carl", "phone_use", 19 * 60),
                       ("r2", "zone_left", "id:8", None, None, 0.0)], syn
        assert s.leaderboard("phone_minutes", DAY) == [("id:7", "Carl", 39.0)], s.leaderboard("phone_minutes", DAY)
        assert s.value("phone_minutes", "id:5", DAY) == 0
        assert s.leaderboard("seen_minutes", DAY) == [("anon", "Unknown", 2.0)]
        assert abs(s.value("couch_hours", "id:3", DAY) - 7 / 60) < 1e-9
        assert abs(s.value("couch_hours", "id:4", DAY) - 8 / 60) < 1e-9
        # idempotent, also when forced to re-read every run
        assert s.close_dangling("r3") == 0
        s.set_meta("dangling_done", "[]")
        s.set_meta("dangling_hw", "0")
        assert s.close_dangling("r3") == 0 and len(_synthetic(s)) == 2
    finally:
        t.close()


def test_close_dangling_reads_only_runs_not_yet_repaired():
    t = Tmp()
    try:
        s = t.store()
        for k in range(30):
            ev = Seq(f"run-{k:02d}")
            w = lt(0, 10) + k * 600
            s.write([ev("service_started", w),
                     ev("behaviour_started", w + 1, what="phone_use", **ALICE),
                     ev("behaviour_ended", w + 61, what="phone_use", duration=60, **ALICE),
                     ev("zone_entered", w + 70, place="couch", place_kind="couch", **BOB)])   # left open
            assert s.last_dangling_scan == (1 if k else 0), (k, s.last_dangling_scan)
        assert len(_synthetic(s)) == 29                                    # every run but the newest
        ev = Seq("run-new")
        s.write([ev("service_started", lt(6))])
        assert s.last_dangling_scan == 1 and len(_synthetic(s)) == 30
        assert float(s.get_meta("dangling_hw")) == lt(6) - 86400
        s.write([ev("zone_entered", lt(6, 1), place="couch", place_kind="couch", **BOB)])
        assert s.last_dangling_scan == 1                                   # only service_started triggers a pass
        assert s.close_dangling("run-new") == 0 and s.last_dangling_scan == 0
    finally:
        t.close()


def test_anon_subjects_are_scoped_per_run():
    t = Tmp()
    try:
        s = t.store()
        r1, r2 = Seq("r1"), Seq("r2")
        anon = dict(subject="anon:3", name="Unknown #3")
        s.write([phone(r1, lt(9), 30, anon)])
        s.write([phone(r2, lt(10), 5, anon)])
        assert abs(s.value("phone_minutes", "anon:3", DAY, run="r2") - 5) < 1e-9
        assert abs(s.value("phone_minutes", "anon:3", DAY, run="r1") - 30) < 1e-9
        assert abs(s.value("phone_minutes", "anon:3", DAY) - 35) < 1e-9          # no run: every run's anon:3
        assert s.value("phone_minutes", "anon:3", DAY, run="r9") == 0
        assert abs(s.value("phone_minutes", None, DAY) - 35) < 1e-9
        assert s.leaderboard("phone_minutes", DAY) == [("anon", "Unknown", 35.0)]
        # recognised later in r2: r2's anon:3 counts for id:3, r1's stays unknown
        s.write([r2("identity_changed", lt(10, 5), **ALICE, data={"from": "anon:3", "reason": "recognised"})])
        assert abs(s.value("phone_minutes", "anon:3", DAY, run="r2") - 5) < 1e-9
        assert abs(s.value("phone_minutes", "id:3", DAY) - 5) < 1e-9
        assert [(k, v) for k, _n, v in s.leaderboard("phone_minutes", DAY)] == [("anon", 30.0), ("id:3", 5.0)]
        # the rules engine passes the event's run
        rules_path = os.path.join(t.dir, "rules.yaml")
        Path(rules_path).write_text(
            "rules:\n  - name: r\n    when: {type: behaviour_ended, what: phone_use}\n    cooldown: 0\n"
            "    actions: [{message: '{name} {today_phone_minutes:.0f} today'}]\n", encoding="utf-8")
        eng = RuleEngine(t.cfg, Collect(), None, store=s, clock=ManualClock(lt(11)))
        assert eng.load(rules_path) == []
        out = eng.handle(Event("behaviour_ended", wall=lt(11), run="r3", seq=1, what="phone_use", duration=60,
                               subject="anon:3", name="Unknown #3"), lt(11))
        assert out[0][1].text == "Unknown #3 0 today", out[0][1].text
    finally:
        t.close()


def test_count_metrics_are_ints():
    t = Tmp()
    try:
        s = t.store()
        ev = Seq()
        s.write([ev("zone_entered", lt(1), place="fridge", place_kind="fridge", **ALICE)])
        v = s.value("fridge_visits", "id:3", DAY)
        assert v == 1 and isinstance(v, int), repr(v)
        assert isinstance(s.value("fridge_visits", None, DAY), int)
        assert s.leaderboard("fridge_visits", DAY) == [("id:3", "Alice", 1)]
        assert isinstance(s.leaderboard("fridge_visits", DAY)[0][2], int)
        assert isinstance(s.value("phone_minutes", "id:3", DAY), float)
        rules_path = os.path.join(t.dir, "rules.yaml")
        Path(rules_path).write_text(
            "rules:\n  - name: fridge_raid\n    when: {type: zone_entered, place_kind: fridge}\n    cooldown: 0\n"
            "    actions: [{message: 'Midnight snack #{today_fridge_visits} for {name}'}]\n", encoding="utf-8")
        eng = RuleEngine(t.cfg, Collect(), None, store=s, clock=ManualClock(lt(1, 1)))
        assert eng.load(rules_path) == []
        out = eng.handle(Event("zone_entered", wall=lt(1), run=ev.run, seq=1, place="fridge", place_kind="fridge",
                               **ALICE), lt(1, 1))
        assert out[0][1].text == "Midnight snack #1 for Alice", out[0][1].text
    finally:
        t.close()


# ============================================================================================== daily summary
def test_daily_summary_once_per_date_at_summary_time():
    t = Tmp()
    try:
        t.cfg.summary_time = "21:30"
        out = Collect()
        clock = ManualClock(lt(21, 0))
        s = t.store(emit=out, clock=clock)
        ev = Seq()
        s.write([phone(ev, lt(9), 42, ALICE), phone(ev, lt(10), 12, BOB),
                 ev("zone_entered", lt(1), place="fridge", place_kind="fridge", **BOB)])
        assert s.tick() is None and not out.events
        clock.set(lt(21, 30))
        summ = s.tick()
        assert summ is not None and len(out.of("daily_summary")) == 1
        ds = out.last("daily_summary")
        assert ds.data["day"] == DAY and ds.data["boards"]["phone_minutes"][0]["name"] == "Alice"
        assert "phone minutes: Alice 42 min, Bob 12 min" in ds.data["text"], ds.data["text"]
        assert "fridge visits: Bob 1" in ds.data["text"]
        clock.set(lt(23, 59))
        assert s.tick() is None and len(out.of("daily_summary")) == 1
        # the date survives a restart
        s.close()
        s2 = t.store(emit=out, clock=clock)
        assert s2.tick() is None and len(out.of("daily_summary")) == 1
        clock.set(lt(21, 31, day=25))
        assert s2.tick() is not None and len(out.of("daily_summary")) == 2
        assert "quiet day" in out.last("daily_summary").data["text"]
        empty = EventStore(t.cfg, path=":memory:")
        assert "quiet day" in empty.daily_summary(DAY)["text"]
        empty.close()
    finally:
        t.close()


def test_summary_time_off():
    t = Tmp()
    try:
        t.cfg.summary_time = "off"
        out = Collect()
        s = t.store(emit=out, clock=ManualClock(lt(23)))
        assert s.tick() is None and not out.events
    finally:
        t.close()


# ============================================================================================== JSONL rebuild
def _dump(s: EventStore) -> list[tuple]:
    ev = s.db.execute("SELECT * FROM events ORDER BY run, seq").fetchall()
    al = s.db.execute("SELECT * FROM aliases ORDER BY src, run").fetchall()
    return ev + [("alias",) + tuple(r) for r in al]


def test_rebuild_from_jsonl_equals_live_store():
    t = Tmp()
    try:
        live = t.store("live.db")
        os.makedirs(t.cfg.events_dir)
        a, b = Seq("run-a"), Seq("run-b")
        day1 = [a("service_started", lt(8, day=23)), phone(a, lt(9, day=23), 5, ALICE),
                a("behaviour_started", lt(10, day=23), what="phone_use", **BOB),
                a("person_entered_view", lt(10, day=23), subject="anon:3", name="Unknown #3"),
                a("identity_changed", lt(10, 1, day=23), **BOB, data={"from": "anon:3", "reason": "recognised"}),
                a("identity_note", lt(10, 2, day=23), data={"text": "x"})]
        day2 = [b("service_started", lt(8)), b("identity_merged", lt(9), data={"src": 4, "dst": 3}),
                phone(b, lt(9, 30), 2, BOB), b("zone_entered", lt(10), place="fridge", place_kind="fridge",
                                                 name="Zoë ✓", subject="id:5", identity=5)]
        files = {"events-2026-11-23.jsonl": day1[:3], "events-2026-11-23-1.jsonl": day1[3:],
                 "events-2026-11-24.jsonl": day2}
        for name, evs in files.items():
            with open(os.path.join(t.cfg.events_dir, name), "w", encoding="utf-8") as f:
                for e in evs:
                    f.write(e.to_json() + "\n")
        with open(os.path.join(t.cfg.events_dir, "events-2026-11-24.jsonl"), "a", encoding="utf-8") as f:
            f.write('{"type":"zone_entered","wall":1')                      # a torn last line
        for chunk in (day1[:2], day1[2:], day2[:1], day2[1:]):
            live.write(chunk)
        reb = t.store("rebuilt.db")
        reb.write([Seq("stale")("zone_entered", lt(1), **ALICE)])             # replaced by the rebuild
        n = reb.rebuild_from_jsonl(t.cfg.events_dir)
        assert n == len(day1) + len(day2)
        assert _dump(reb) == _dump(live)
        assert any("crash" in str(r) for r in _dump(live)), "run-a's open behaviour should be closed"
        assert reb.leaderboard("phone_minutes", DAY) == live.leaderboard("phone_minutes", DAY)
        names = [r[1] for r in reb.leaderboard("fridge_visits", DAY)]
        assert names == ["Zoë ✓"], names
    finally:
        t.close()


# ============================================================================================== integration / CLI
def test_rules_today_metric_from_the_store():
    t = Tmp()
    try:
        s = t.store()
        ev = Seq()
        s.write([phone(ev, lt(9), 30, ALICE), phone(ev, lt(10), 12.4, ALICE)])
        rules_path = os.path.join(t.dir, "rules.yaml")
        Path(rules_path).write_text(
            "rules:\n  - name: r\n    when: {type: behaviour_ended, what: phone_use}\n    cooldown: 0\n"
            "    actions: [{message: '{name}: {today_phone_minutes:.0f} min today'}]\n", encoding="utf-8")
        eng = RuleEngine(t.cfg, Collect(), None, store=s, clock=ManualClock(lt(11)))
        assert eng.load(rules_path) == []
        out = eng.handle(Event("behaviour_ended", wall=lt(11), what="phone_use", duration=60, **ALICE), lt(11))
        assert out and out[0][1].text == "Alice: 42 min today", out
    finally:
        t.close()


def test_cli_runs_against_an_empty_db():
    t = Tmp()
    try:
        db = os.path.join(t.dir, "missing.db")
        so, se = io.StringIO(), io.StringIO()
        with redirect_stdout(so), redirect_stderr(se):
            rc = main(["--day", DAY, "--db", db])
        assert rc == 0, se.getvalue()
        assert "phone minutes" in so.getvalue() and "(none)" in so.getvalue()
        assert not os.path.exists(db), "a read-only CLI run must not create the database"
        s = t.store("full.db")
        ev = Seq()
        s.write([phone(ev, lt(9), 30, ALICE)])
        s.close()
        so = io.StringIO()
        with redirect_stdout(so), redirect_stderr(io.StringIO()):
            assert main(["--day", DAY, "--db", os.path.join(t.dir, "full.db"), "--metric", "phone_minutes",
                         "--days", "7"]) == 0
        assert "Alice" in so.getvalue() and "30 min" in so.getvalue(), so.getvalue()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            assert main(["--day", "24/11/2026", "--db", db]) == 2
            assert main(["--day", DAY, "--db", db, "--metric", "nope"]) == 2
    finally:
        t.close()


def test_store_thread_safety_smoke():
    import threading
    t = Tmp()
    try:
        s = t.store()
        errs: list[BaseException] = []

        def writer(k: int):
            ev = Seq(f"run-{k}")
            try:
                for i in range(50):
                    s.write([phone(ev, lt(9), 1, ALICE)])
                    s.value("phone_minutes", "id:3", DAY)
            except BaseException as e:      # noqa: BLE001 - reported below
                errs.append(e)

        ths = [threading.Thread(target=writer, args=(k,), name=f"w{k}") for k in range(4)]
        for th in ths:
            th.start()
        for th in ths:
            th.join(10)
        assert not errs, errs
        assert abs(s.value("phone_minutes", "id:3", DAY) - 200) < 1e-9
    finally:
        t.close()


def test_closed_store_ignores_writes():
    t = Tmp()
    try:
        s = t.store()
        s.close()
        assert s.write([Seq()("zone_entered", lt(9), **ALICE)]) == 0
        s.close()
        try:
            s.db.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            pass
    finally:
        t.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

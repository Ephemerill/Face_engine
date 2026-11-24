"""WP7 rules engine: validation, matching, time windows, cooldown, quiet hours, `for:` timers, templates, reload.

    python tests/test_rules.py
"""
from __future__ import annotations

import calendar
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.config import Config  # noqa: E402
from faceengine.events.model import Event  # noqa: E402
from faceengine.events.rules import (RuleEngine, SafeFormatter, TimeWindow, parse_duration)  # noqa: E402
from fakes import Collect, ManualClock  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# 2026-11-24 is a Tuesday. All times below are UTC (the engine gets local=time.gmtime).
DAY = calendar.timegm((2026, 11, 24, 0, 0, 0))


def at(hh: int, mm: int = 0, day: int = 0) -> float:
    return DAY + day * 86400 + hh * 3600 + mm * 60


class FakeDispatcher:
    def __init__(self):
        self.sent: list[tuple[str, object]] = []
        self.configured: dict | None = None

    def submit(self, target, msg):
        self.sent.append((target, msg))

    def configure(self, notifiers):
        self.configured = notifiers


class FakeStore:
    def __init__(self, values: dict):
        self.values = values
        self.calls = 0

    def value(self, metric, subject, day, run=None):
        self.calls += 1
        self.last_run = run
        if metric not in self.values:
            raise KeyError(metric)
        return self.values[metric]


class Env:
    """A RuleEngine on a temp rules file, a ManualClock, gmtime as local time, a Collect emitter."""

    def __init__(self, text: str, now: float | None = None, store=None):
        self.dir = tempfile.mkdtemp(prefix="fe_rules_")
        self.path = os.path.join(self.dir, "rules.yaml")
        self.clock = ManualClock(at(12) if now is None else now)
        self.out = Collect()
        self.disp = FakeDispatcher()
        cfg = Config()
        cfg.rules_path = self.path
        self.eng = RuleEngine(cfg, self.out, self.disp, store=store, clock=self.clock, local=time.gmtime)
        self.write(text)
        self.errors = self.eng.load()

    def write(self, text: str) -> None:
        Path(self.path).write_text(text, encoding="utf-8")

    def ev(self, type_: str, wall: float | None = None, **kw) -> Event:
        return Event(type_, wall=self.clock() if wall is None else wall, **kw)

    def handle(self, type_: str, **kw):
        return self.eng.handle(self.ev(type_, **kw), self.clock())

    def fired(self) -> list[str]:
        return [e.data["rule"] for e in self.out.of("rule_fired")]

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def rules(*bodies: str, defaults: str = "  cooldown: 0\n  notify: [log]\n") -> str:
    return "version: 1\ndefaults:\n" + defaults + "rules:\n" + "".join(bodies)


ALICE = dict(subject="id:3", identity=3, name="Alice")
BOB = dict(subject="id:4", identity=4, name="Bob")
ANON = dict(subject="anon:7", name="Unknown #7")
UNNAMED = dict(subject="id:12", identity=12, name="Person 12", unnamed=True)


# ============================================================================================== parsing helpers
def test_parse_duration_and_windows():
    assert parse_duration("90s") == 90 and parse_duration("10m") == 600 and parse_duration("2h") == 7200
    assert parse_duration("1h30m") == 5400 and parse_duration(45) == 45 and parse_duration("1.5h") == 5400
    assert parse_duration("off") == 0 and parse_duration("500ms") == 0.5 and parse_duration("1d") == 86400
    for bad in ("abc", "-5", "10x", "", True, -1):
        try:
            parse_duration(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    w = TimeWindow.parse("23:30-07:30")
    assert w.contains(23 * 60 + 45) and w.contains(3 * 60) and not w.contains(12 * 60) and not w.contains(7 * 60 + 30)
    w2 = TimeWindow.parse("09:00-17:00")
    assert w2.contains(9 * 60) and not w2.contains(17 * 60) and not w2.contains(8 * 60)
    assert TimeWindow.parse("off") is None and TimeWindow.parse(False) is None and TimeWindow.parse(None) is None
    for bad in ("25:00-01:00", "10:00", "10:00-10:00", 450):
        try:
            TimeWindow.parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted window {bad!r}")


# ============================================================================================== validation
def test_bad_rule_skipped_others_load():
    text = rules(
        "  - name: good\n    when: {type: zone_entered}\n    actions: [{message: hi}]\n",
        "  - name: typo\n    when: {type: zone_entered, place_knd: couch}\n    actions: [{message: x}]\n",
        "  - name: nowhen\n    actions: [{message: x}]\n",
        "  - name: badfor\n    when: {type: zone_entered}\n    for: soon\n    actions: [{message: x}]\n",
        "  - name: badprio\n    when: {type: zone_entered}\n    actions: [{message: x, priority: loud}]\n",
        "  - name: good\n    when: {type: zone_left}\n    actions: [{message: dup}]\n",
        "  - when: {type: zone_left}\n    actions: [{message: noname}]\n",
        "  - name: good2\n    when: {type: [door_crossed, line_crossed], person: known}\n"
        "    actions: [{message: ok}]\n")
    env = Env(text)
    try:
        assert [r.name for r in env.eng.rules] == ["good", "good2"], [r.name for r in env.eng.rules]
        assert len(env.errors) == 6, env.errors
        joined = " | ".join(env.errors)
        for word in ("typo", "nowhen", "badfor", "badprio", "duplicate", "rule #7"):
            assert word in joined, (word, joined)
        assert "place_knd" in joined
    finally:
        env.close()


def test_parse_error_keeps_old_rules():
    env = Env(rules("  - name: a\n    when: {type: zone_entered}\n    actions: [{message: hi}]\n"))
    try:
        assert [r.name for r in env.eng.rules] == ["a"] and env.errors == []
        env.write("rules: [ {name: broken\n  when: :::\n")
        errs = env.eng.load()
        assert errs and [r.name for r in env.eng.rules] == ["a"]
        sup = env.out.last("rule_suppressed")
        assert sup is not None and sup.data["reason"] == "invalid" and sup.data["rule"] == "*"
        # a non-mapping document is also invalid and keeps the rules
        env.write("- just\n- a list\n")
        assert env.eng.load() and [r.name for r in env.eng.rules] == ["a"]
        # the old rules still work
        env.handle("zone_entered", **ALICE)
        assert env.fired() == ["a"]
    finally:
        env.close()


def test_missing_file_is_graceful_and_picked_up_later():
    d = tempfile.mkdtemp(prefix="fe_rules_")
    try:
        cfg = Config()
        cfg.rules_path = os.path.join(d, "rules.yaml")
        out, clock = Collect(), ManualClock(at(12))
        eng = RuleEngine(cfg, out, FakeDispatcher(), clock=clock, local=time.gmtime)
        assert eng.load() == [] and eng.rules == [] and not out.of("rule_suppressed")
        assert eng.handle(Event("zone_entered", wall=clock(), **ALICE), clock()) == []
        Path(cfg.rules_path).write_text(
            rules("  - name: a\n    when: {type: zone_entered}\n    actions: [{message: hi}]\n"), encoding="utf-8")
        clock.advance(6)
        eng.tick(clock())
        assert [r.name for r in eng.rules] == ["a"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_example_rules_file_loads_cleanly():
    docs = ROOT / "docs" / "rules.example.yaml"
    assert docs.is_file()
    data = ROOT / "data" / "rules.example.yaml"
    if data.is_file():
        assert data.read_bytes() == docs.read_bytes(), "data/rules.example.yaml differs from docs/"
    cfg = Config()
    disp = FakeDispatcher()
    eng = RuleEngine(cfg, Collect(), disp, local=time.gmtime)
    errs = eng.load(str(docs))
    assert errs == [], errs
    names = [r.name for r in eng.rules]
    assert {"doomscroll", "fridge_raid", "homecoming", "couch_potato", "nightly"} <= set(names), names
    assert disp.configured is not None and disp.configured["phone"]["token"] == "${NTFY_TOKEN}"
    dm = next(r for r in eng.rules if r.name == "doomscroll")
    assert dm.for_s == 600 and dm.cooldown_s == 1800 and dm.quiet is not None
    fr = next(r for r in eng.rules if r.name == "fridge_raid")
    assert fr.quiet is None and fr.actions[0].snapshot


# ============================================================================================== matching
def test_match_conditions():
    env = Env(rules(
        "  - name: not_alice\n    when: {type: zone_entered, person: '!Alice'}\n    actions: [{message: x}]\n",
        "  - name: unknowns\n    when: {type: zone_entered, person: unknown}\n    actions: [{message: x}]\n",
        "  - name: id7\n    when: {type: zone_entered, person: 'id:7'}\n    actions: [{message: x}]\n",
        "  - name: named\n    when: {type: zone_entered, person: [Alice, Bob]}\n    actions: [{message: x}]\n",
        "  - name: couch\n    when: {type: zone_entered, place_kind: couch}\n    actions: [{message: x}]\n",
        "  - name: phone\n    when: {type: behaviour_ended, what: phone_use, min_duration: 5m}\n"
        "    actions: [{message: x}]\n",
        "  - name: short\n    when: {type: behaviour_ended, max_duration: 30s}\n    actions: [{message: x}]\n",
        "  - name: door_in\n    when: {type: door_crossed, direction: in, place: front_door}\n"
        "    actions: [{message: x}]\n",
        "  - name: method\n    when: {type: door_crossed, data: {method: vanish}}\n    actions: [{message: x}]\n",
        "  - name: anyone\n    when: {type: zone_left, person: '*'}\n    actions: [{message: x}]\n"))
    try:
        def fired_for(type_, **kw):
            env.out.clear()
            env.handle(type_, **kw)
            return sorted(env.fired())

        assert fired_for("zone_entered", **ALICE, place_kind="kitchen") == ["named"]
        assert fired_for("zone_entered", **BOB, place_kind="couch") == ["couch", "named", "not_alice"]
        assert fired_for("zone_entered", **ANON) == ["not_alice", "unknowns"]
        assert fired_for("zone_entered", **UNNAMED) == ["not_alice", "unknowns"]
        assert fired_for("zone_entered", subject="id:7", identity=7, name="Carol") == ["id7", "not_alice"]
        # an event with no person does not satisfy "anyone but Alice"
        assert fired_for("zone_entered") == []
        assert fired_for("behaviour_ended", **ALICE, what="phone_use", duration=400) == ["phone"]
        assert fired_for("behaviour_ended", **ALICE, what="phone_use", duration=200) == []
        assert fired_for("behaviour_ended", **ALICE, what="Phone_Use", duration=20) == ["short"]
        assert fired_for("behaviour_ended", **ALICE, what="phone_use") == []      # no duration: neither
        assert fired_for("door_crossed", **ALICE, direction="in", place="front_door") == ["door_in"]
        assert fired_for("door_crossed", **ALICE, direction="out", place="front_door") == []
        assert fired_for("door_crossed", **ALICE, direction="out", data={"method": "vanish"}) == ["method"]
        assert fired_for("zone_left", **ANON) == ["anyone"] and fired_for("zone_left") == []
    finally:
        env.close()


def test_object_rule_matches_vocab_name_and_near_person():
    env = Env(rules("  - name: mug\n    when: {type: object_appeared, what: \"Sam's mug\", person: ['*', '!Sam']}\n"
                    "    actions: [{message: '{who} has the mug'}]\n"))
    try:
        d = {"entry_id": "v_81bd02", "name": "Sam's mug", "kind": "visual", "near_person": "id:3", "near_name": "Alice"}
        out = env.handle("object_appeared", what="v_81bd02", data=d, **ALICE)
        assert env.fired() == ["mug"] and out[0][1].text == "Alice has the mug"
        env.out.clear()
        env.handle("object_appeared", what="v_81bd02", data=d, subject="id:9", identity=9, name="Sam")
        env.handle("object_appeared", what="v_81bd02", data=d)                # nobody near
        assert env.fired() == []
    finally:
        env.close()


def test_object_for_timer_pairs_on_what_not_nearby_person():
    env = Env(rules("  - name: left_mug\n    when: {type: object_appeared, what: mug}\n    for: 10m\n"
                    "    actions: [{message: x}]\n"))
    try:
        # gone with nobody near (or someone else near) still ends the episode
        for gone in ({}, BOB, ALICE):
            env.handle("object_appeared", what="mug", **ALICE)
            assert len(env.eng.pending()) == 1
            env.handle("object_gone", what="mug", **gone)
            assert env.eng.pending() == [], gone
        env.handle("object_appeared", what="cup")                       # nobody near at appear
        env.handle("object_gone", what="cup", **BOB)
        assert env.eng.pending() == []
        # the nearby person walking out does not end the object's episode
        env.handle("object_appeared", what="mug", **ALICE)
        env.handle("person_left_view", **ALICE)
        assert len(env.eng.pending()) == 1
        env.clock.advance(601)
        env.eng.tick(env.clock())
        assert env.fired() == ["left_mug"]
        # an unrelated object's gone does not cancel the timer
        env.out.clear()
        env.handle("object_gone", what="mug")
        env.handle("object_appeared", what="mug")
        env.handle("object_gone", what="cup")
        assert len(env.eng.pending()) == 1
    finally:
        env.close()


def test_between_wraps_midnight_and_weekdays():
    env = Env(rules(
        "  - name: night\n    when: {type: zone_entered, between: '23:00-05:00'}\n    actions: [{message: x}]\n",
        "  - name: weekend\n    when: {type: zone_entered, weekdays: [sat, sun]}\n    actions: [{message: x}]\n",
        "  - name: tue\n    when: {type: zone_entered, weekdays: [tuesday]}\n    actions: [{message: x}]\n"))
    try:
        def fired_at(wall):
            env.out.clear()
            env.eng.handle(Event("zone_entered", wall=wall, **ALICE), wall)
            return sorted(env.fired())

        assert fired_at(at(23, 30)) == ["night", "tue"]          # Tuesday 23:30
        assert fired_at(at(4, 59)) == ["night", "tue"]
        assert fired_at(at(5, 0)) == ["tue"]
        assert fired_at(at(12)) == ["tue"]
        assert fired_at(at(12, day=4)) == ["weekend"]            # Saturday
        assert fired_at(at(2, day=5)) == ["night", "weekend"]    # Sunday 02:00
    finally:
        env.close()


def test_internal_and_rule_events_not_matched_unless_named():
    env = Env(rules(
        "  - name: everything\n    when: {type: '*'}\n    actions: [{message: x}]\n",
        "  - name: on_fired\n    when: {type: rule_fired}\n    actions: [{message: 'saw {rule}'}]\n"))
    try:
        env.eng.handle(Event("rule_suppressed", wall=env.clock(), data={"rule": "z", "reason": "quiet_hours"}))
        env.eng.handle(Event("notification_failed", wall=env.clock(), data={"rule": "z"}))
        assert env.fired() == []
        env.eng.handle(Event("rule_fired", wall=env.clock(), data={"rule": "other", "targets": ["log"]}))
        assert env.fired() == ["on_fired"]
        env.out.clear()
        # a rule never reacts to its own rule_fired (no feedback loop)
        env.eng.handle(Event("rule_fired", wall=env.clock(), data={"rule": "on_fired", "targets": ["log"]}))
        assert env.fired() == []
        env.handle("zone_entered", **ALICE)
        assert env.fired() == ["everything"]
    finally:
        env.close()


# ============================================================================================== cooldown / quiet
def test_cooldown_per_rule_and_subject():
    env = Env(rules("  - name: c\n    when: {type: zone_entered}\n    cooldown: 10m\n    actions: [{message: x}]\n"))
    try:
        env.handle("zone_entered", **ALICE)
        env.handle("zone_entered", **ALICE)
        env.handle("zone_entered", **BOB)
        assert env.fired() == ["c", "c"] and len(env.disp.sent) == 2
        env.clock.advance(599)
        env.handle("zone_entered", **ALICE)
        assert len(env.fired()) == 2
        env.clock.advance(2)
        env.handle("zone_entered", **ALICE)
        assert len(env.fired()) == 3 and env.eng.cooled == 2
    finally:
        env.close()


def test_quiet_hours_suppress_and_urgent_bypasses():
    text = rules(
        "  - name: q\n    when: {type: zone_entered}\n    actions: [{message: quiet}]\n",
        "  - name: u\n    when: {type: zone_entered}\n    actions: [{message: loud, priority: urgent}]\n",
        "  - name: loud_ok\n    when: {type: zone_entered}\n    quiet_hours: off\n    actions: [{message: x}]\n",
        defaults="  cooldown: 0\n  quiet_hours: '23:30-07:30'\n  notify: [log]\n")
    env = Env(text, now=at(2))
    try:
        env.handle("zone_entered", **ALICE)
        assert sorted(env.fired()) == ["loud_ok", "u"]
        sup = env.out.of("rule_suppressed")
        assert len(sup) == 1 and sup[0].data["rule"] == "q" and sup[0].data["reason"] == "quiet_hours"
        assert sorted(m.rule for _t, m in env.disp.sent) == ["loud_ok", "u"]
        assert next(m for _t, m in env.disp.sent if m.rule == "u").priority == "urgent"
        env.out.clear()
        env.clock.set(at(12))
        env.handle("zone_entered", **ALICE)
        assert sorted(env.fired()) == ["loud_ok", "q", "u"] and not env.out.of("rule_suppressed")
    finally:
        env.close()


# ============================================================================================== for: timers
FOR_RULE = rules("  - name: doom\n    when: {type: behaviour_started, what: phone_use, person: '*'}\n"
                 "    for: 10m\n    actions: [{notify: [log, phone],"
                 " message: '{name} scrolling for {elapsed_min:.0f} min on {place_name}'}]\n")


def test_for_fires_after_duration():
    env = Env(FOR_RULE)
    try:
        env.handle("behaviour_started", **ALICE, what="phone_use", place="couch", place_name="Couch")
        assert env.fired() == [] and len(env.eng.pending()) == 1
        env.clock.advance(599)
        assert env.eng.tick(env.clock()) == []
        env.clock.advance(2)
        out = env.eng.tick(env.clock())
        assert [t for t, _m in out] == ["log", "phone"]
        assert out[0][1].text == "Alice scrolling for 10 min on Couch", out[0][1].text
        assert env.fired() == ["doom"] and env.out.last("rule_fired").data["targets"] == ["log", "phone"]
        assert env.eng.pending() == []
        env.clock.advance(3600)
        assert env.eng.tick(env.clock()) == []           # fires once per episode
    finally:
        env.close()


def test_for_cancelled_by_paired_end_and_leave_and_cut():
    env = Env(FOR_RULE)
    try:
        env.handle("behaviour_started", **ALICE, what="phone_use", place="couch")
        env.handle("behaviour_started", **BOB, what="phone_use", place="couch")
        assert len(env.eng.pending()) == 2
        env.clock.advance(60)
        env.handle("behaviour_ended", **ALICE, what="holding_object", duration=60)   # other behaviour: no effect
        assert len(env.eng.pending()) == 2
        env.handle("behaviour_ended", **ALICE, what="phone_use", duration=60)        # end without place
        assert [k[1] for k in env.eng.pending()] == ["id:4"]
        env.handle("person_left_view", **BOB, duration=70)
        assert env.eng.pending() == []
        env.clock.advance(3600)
        assert env.eng.tick(env.clock()) == [] and env.fired() == []
        # a cut drops every timer
        env.handle("behaviour_started", **ALICE, what="phone_use")
        env.handle("source_changed", data={"name": "Camera 1"})
        assert env.eng.pending() == []
    finally:
        env.close()


def test_for_timer_follows_identity_change():
    env = Env(FOR_RULE)
    try:
        env.handle("behaviour_started", **ANON, what="phone_use")
        env.clock.advance(120)
        env.handle("identity_changed", **ALICE, data={"from": "anon:7", "from_name": "Unknown #7",
                                                      "reason": "recognised"})
        assert [k[1] for k in env.eng.pending()] == ["id:3"]
        env.clock.advance(500)
        out = env.eng.tick(env.clock())
        assert out and out[0][1].text.startswith("Alice scrolling for 10 min"), out
    finally:
        env.close()


def test_for_person_rechecked_against_the_current_subject():
    """`person:` is checked when the timer is due, against the subject the episode has by then."""
    env = Env(rules(
        "  - name: not_sam\n    when: {type: behaviour_started, what: phone_use, person: '!Sam'}\n    for: 10m\n"
        "    actions: [{message: '{name} on the phone {elapsed_min:.0f} min'}]\n",
        "  - name: sam\n    when: {type: behaviour_started, what: phone_use, person: Sam}\n    for: 10m\n"
        "    actions: [{message: '{name} on the phone {elapsed_min:.0f} min'}]\n"))
    try:
        t0 = env.clock()
        env.handle("behaviour_started", subject="anon:2", name="Unknown #2", what="phone_use")
        assert [k[0] for k in env.eng.pending()] == ["not_sam"]
        assert sorted(k[0] for k in env.eng.pending(dormant=True)) == ["not_sam", "sam"]
        env.clock.advance(120)
        env.handle("identity_changed", subject="id:9", identity=9, name="Sam",
                   data={"from": "anon:2", "from_name": "Unknown #2", "reason": "recognised"})
        assert env.eng.pending() == [("sam", "id:9", "phone_use", "")]
        env.clock.set(t0 + 11 * 60)
        out = env.eng.tick(env.clock())
        assert [m.text for _t, m in out] == ["Sam on the phone 11 min"], [m.text for _t, m in out]
        assert env.fired() == ["sam"]
        # the end of the episode drops the dormant timer of the rule that excludes Sam
        env.handle("behaviour_ended", subject="id:9", identity=9, name="Sam", what="phone_use", duration=700)
        assert env.eng.pending(dormant=True) == []
        # and a dormant timer whose subject never matches is not kept for ever
        env.handle("behaviour_started", subject="id:9", identity=9, name="Sam", what="phone_use")
        env.clock.advance(13 * 3600)
        out = env.eng.tick(env.clock())
        assert {m.rule for _t, m in out} == {"sam"} and env.eng.pending(dormant=True) == []
    finally:
        env.close()


def test_for_swap_exchanges_timers():
    env = Env(FOR_RULE)
    try:
        t0 = env.clock()
        env.handle("behaviour_started", **ALICE, what="phone_use")
        env.clock.advance(300)
        env.handle("behaviour_started", **BOB, what="phone_use")
        assert sorted(k[1] for k in env.eng.pending()) == ["id:3", "id:4"]
        # presence: the view showing "Alice" is Bob and vice versa (two events, same frame)
        env.handle("identity_changed", ts=50.0, **BOB, data={"from": "id:3", "from_name": "Alice",
                                                             "reason": "corrected", "swap": True})
        env.handle("identity_changed", ts=50.0, **ALICE, data={"from": "id:4", "from_name": "Bob",
                                                               "reason": "corrected", "swap": True})
        assert sorted(k[1] for k in env.eng.pending()) == ["id:3", "id:4"]
        env.clock.set(t0 + 601)
        out = env.eng.tick(env.clock())
        assert [m.text for t, m in out if t == "log"] == ["Bob scrolling for 10 min on ?"], out
        env.clock.set(t0 + 901)
        out = env.eng.tick(env.clock())
        assert [m.text for t, m in out if t == "log"] == ["Alice scrolling for 10 min on ?"], out
        assert env.eng.pending() == []
    finally:
        env.close()


def test_rule_event_chains_stop_after_one_step():
    """Two rules naming rule_fired with cooldown off do not trigger each other without end (real bus)."""
    from faceengine.events.bus import EventBus
    env = Env(rules(
        "  - name: a\n    when: {type: rule_fired}\n    actions: [{message: 'a saw {rule}'}]\n",
        "  - name: b\n    when: {type: [rule_fired, rule_suppressed]}\n    actions: [{message: 'b saw {rule}'}]\n",
        "  - name: seed\n    when: {type: door_crossed}\n    actions: [{message: door}]\n",
        "  - name: f1\n    when: {type: notification_failed}\n    actions: [{message: 'f1 {rule}'}]\n",
        "  - name: f2\n    when: {type: notification_failed}\n    actions: [{message: 'f2 {rule}'}]\n",
        defaults="  cooldown: 'off'\n  quiet_hours: 'off'\n  notify: [log]\n"))
    try:
        bus = EventBus(Config(), "run-chain", clock=env.clock)
        env.eng.emit = bus.emit
        bus.add_processor(env.eng)
        bus.emit("door_crossed", direction="in", place="front_door", **ALICE)
        for _ in range(50):
            bus.pump(env.clock())
        assert env.eng.fired == 3, env.eng.fired                  # seed, then a and b once each
        assert bus.qsize == 0
        # notification_failed carries no hop: it inherits the hop of the rule it names
        env.eng.fired = 0
        bus.emit("notification_failed", data={"rule": "seed", "target": "log", "error": "x"})
        for _ in range(50):
            bus.pump(env.clock())
        assert env.eng.fired == 2, env.eng.fired                  # f1 and f2 (plus their rule_fired: hop 2)
        bus.emit("notification_failed", data={"rule": "f1", "target": "log", "error": "x"})   # hop 2: ignored
        for _ in range(10):
            bus.pump(env.clock())
        assert env.eng.fired == 2, env.eng.fired
        # a rule never reacts to an internal event about itself
        env.eng._hop_of.clear()
        env.disp.sent.clear()
        env.eng.handle(Event("notification_failed", wall=env.clock(), data={"rule": "f1"}))
        assert env.eng.fired == 3 and [m.rule for _t, m in env.disp.sent] == ["f2"]
    finally:
        env.close()


# ============================================================================================== templates
def test_safe_formatter():
    f = SafeFormatter()
    fields = {"name": "Alice", "x": [1, 2], "n": 3.14159, "data": {"a": 1}, "none": None}
    assert f.render("{data.__class__}", fields) == "?"
    assert f.render("{x[0]}", fields) == "?"
    assert f.render("{name.__class__.__mro__}", fields) == "?"
    assert f.render("{nope} and {name}", fields) == "? and Alice"
    assert f.render("{n:.2f}|{n:>8.1f}|{name!r}", fields) == "3.14|     3.1|'Alice'"
    assert f.render("{none:.0f}", fields) == "?" and f.render("{name:.0f}", fields) == "Alice"
    assert f.render("{0}", fields) == "?" and f.render("{} {}", fields) == "? ?"
    assert f.render("{n:>99999999}", fields) == "?"
    assert f.render("unbalanced {", fields) == "unbalanced {"
    assert SafeFormatter.referenced("{a} {b.c} {d[0]:{w}} {today_x:.0f}") == {"a", "b", "d", "w", "today_x"}


def test_template_fields_and_today_metric():
    store = FakeStore({"phone_minutes": 42.4, "fridge_visits": 3})
    env = Env(rules(
        "  - name: t\n    when: {type: behaviour_ended}\n    actions: [{message: '{who} {what} {duration_min:.1f} min "
        "({today_phone_minutes:.0f} today, {today_nope}) at {time} on {date} {missing}', title: 'Hey {name}'}]\n",
        "  - name: s\n    when: {type: daily_summary}\n    actions: [{message: '{summary_text}'}]\n"),
        now=at(21, 5), store=store)
    try:
        out = env.handle("behaviour_ended", **ALICE, what="phone_use", duration=90)
        m = out[0][1]
        assert m.text == "Alice phone_use 1.5 min (42 today, ?) at 21:05 on 2026-11-24 ?", m.text
        assert m.title == "Hey Alice" and m.rule == "t" and m.event.type == "behaviour_ended"
        calls = store.calls
        env.handle("behaviour_ended", **ALICE, what="phone_use", duration=90)
        assert store.calls == calls, "today_<metric> should be cached for 5 s"
        env.clock.advance(6)
        env.handle("behaviour_ended", **ALICE, what="phone_use", duration=90)
        assert store.calls > calls
        out = env.handle("daily_summary", data={"text": "Tue: phone minutes: Alice 42 min", "boards": {}})
        assert out[0][1].text == "Tue: phone minutes: Alice 42 min"
        # the event's run scopes the lookup (anon numbers restart every run)
        env.eng.handle(Event("behaviour_ended", wall=env.clock(), run="r2", what="phone_use", duration=90, **ANON))
        assert store.last_run == "r2"
        # no store: today_* renders "?"
        env.eng.store = None
        env.eng._today_cache.clear()
        out = env.handle("behaviour_ended", **ALICE, what="phone_use", duration=90)
        assert "(? today" in out[0][1].text
    finally:
        env.close()


def test_snapshot_and_default_targets():
    env = Env(rules("  - name: s\n    when: {type: zone_entered}\n    actions: [{message: x, snapshot: true},"
                    " {notify: [phone], message: y}]\n", defaults="  cooldown: 0\n  notify: [log, toast]\n"))
    try:
        env.eng.snapshot_fn = lambda: b"jpeg"
        out = env.handle("zone_entered", **ALICE)
        assert [t for t, _m in out] == ["log", "toast", "phone"]
        assert out[0][1].snapshot is not None and out[0][1].snapshot() == b"jpeg" and out[2][1].snapshot is None
        assert env.out.last("rule_fired").data["targets"] == ["log", "toast", "phone"]
    finally:
        env.close()


# ============================================================================================== reload
def test_hot_reload_on_mtime():
    env = Env(rules("  - name: a\n    when: {type: zone_entered}\n    actions: [{message: hi}]\n"))
    try:
        assert [r.name for r in env.eng.rules] == ["a"]
        env.eng.tick(env.clock())                                   # schedules the next check in 5 s
        env.write(rules("  - name: b\n    when: {type: zone_left}\n    actions: [{message: bye}]\n"))
        st = os.stat(env.path)
        os.utime(env.path, (st.st_atime, st.st_mtime + 10))
        env.clock.advance(2)
        env.eng.tick(env.clock())
        assert [r.name for r in env.eng.rules] == ["a"], "checked at most every 5 s"
        env.clock.advance(4)
        env.eng.tick(env.clock())
        assert [r.name for r in env.eng.rules] == ["b"]
        # unchanged mtime: no reload (load count stays)
        before = env.eng.rules
        env.clock.advance(6)
        env.eng.tick(env.clock())
        assert env.eng.rules is before
    finally:
        env.close()


def test_reload_keeps_pending_and_cooldown_of_surviving_rules():
    env = Env(FOR_RULE)
    try:
        env.handle("behaviour_started", **ALICE, what="phone_use")
        env.write(FOR_RULE + "  - name: extra\n    when: {type: zone_entered}\n    actions: [{message: x}]\n")
        env.eng.load()
        assert len(env.eng.pending()) == 1
        env.write(rules("  - name: extra\n    when: {type: zone_entered}\n    actions: [{message: x}]\n"))
        env.eng.load()
        assert env.eng.pending() == []
    finally:
        env.close()


def test_disabled_rule_and_rules_enable():
    env = Env(rules("  - name: d\n    when: {type: zone_entered}\n    enabled: false\n    actions: [{message: x}]\n",
                    "  - name: e\n    when: {type: zone_entered}\n    actions: [{message: x}]\n"))
    try:
        env.handle("zone_entered", **ALICE)
        assert env.fired() == ["e"]
        env.eng.enabled = False
        env.out.clear()
        env.handle("zone_entered", **ALICE)
        assert env.fired() == []
    finally:
        env.close()


def test_on_events_survives_a_bad_event():
    env = Env(rules("  - name: a\n    when: {type: zone_entered, data: {k: 1}}\n    actions: [{message: hi}]\n"))
    try:
        bad = Event("zone_entered", wall=env.clock(), **ALICE)
        bad.data = None                                            # malformed: must not raise out of on_events
        good = Event("zone_entered", wall=env.clock(), data={"k": 1}, **BOB)
        env.eng.on_events([bad, good], env.clock())
        assert env.fired() == ["a"]
    finally:
        env.close()


def test_bus_store_dispatcher_integration():
    """The real EventBus (driven synchronously), EventStore sink, RuleEngine processor and NotifyDispatcher
    (queue only, thread not started): rule_fired lands in the store, the notification in the dispatcher queue,
    and the ntfy placeholder instance is built from the rules file."""
    from faceengine.events.bus import EventBus
    from faceengine.events.notify import NotifyDispatcher
    from faceengine.events.stats import EventStore
    d = tempfile.mkdtemp(prefix="fe_rules_bus_")
    store = None
    try:
        cfg = Config()
        cfg.rules_path = os.path.join(d, "rules.yaml")
        Path(cfg.rules_path).write_text(
            "notifiers:\n  log: {type: log}\n  phone: {type: ntfy, topic: t, token: '${NTFY_TOKEN}'}\n"
            "rules:\n  - name: home\n    when: {type: door_crossed, direction: in}\n    cooldown: 0\n"
            "    actions: [{notify: [log, phone], message: '{name} came home'}]\n", encoding="utf-8")
        clock = ManualClock(at(12))
        bus = EventBus(cfg, "run-test", clock=clock)
        store = EventStore(cfg, path=os.path.join(d, "events.db"), emit=bus.emit, clock=clock)
        disp = NotifyDispatcher(cfg, emit=bus.emit)
        eng = RuleEngine(cfg, bus.emit, disp, store=store, clock=clock, local=time.gmtime)
        assert eng.load() == []
        assert set(disp.targets()) == {"log", "phone"}
        bus.add_sink(store)
        bus.add_processor(eng)
        bus.add_processor(store)
        bus.emit("door_crossed", direction="in", place="front_door", **ALICE)
        bus.pump(clock())
        bus.pump(clock())
        types = [r[0] for r in store.db.execute("SELECT type FROM events ORDER BY seq")]
        assert types == ["door_crossed", "rule_fired"], types
        assert disp.submitted == 2
        bus.tick(clock())
    finally:
        if store is not None:
            store.close()
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

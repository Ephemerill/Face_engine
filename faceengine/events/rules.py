"""Rules: match bus events against `data/rules.yaml` and turn them into notifications (docs/EXTENSIONS_SPEC.md §11).

    RuleEngine(cfg, emit, dispatcher, store=None)   a bus processor (runs on the bus thread)
        .load(path) -> errors                         validate + swap; a bad rule is skipped, the rest load
        .handle(ev, now) -> [(target, Message)]       match one event, fire / start `for:` timers (tests call it)
        .on_events(batch, now) / .tick(now)           bus processor hooks: tick = hot reload + `for:` timers
    Rule, Action                                      one parsed rule / action
    SafeFormatter                                     message templates: no attribute / index access, unknown -> "?"
    parse_duration("1h30m") -> 5400.0                 90s | 10m | 2h | 1d | 1h30m | plain seconds
    TimeWindow.parse("23:30-07:30")                   local time of day, may wrap midnight; "off" -> None

The rules file is optional: without `data/rules.yaml` (config `rules_path`) the engine runs with no rules and picks
the file up as soon as it appears (mtime polled every 5 s). Copy `docs/rules.example.yaml` to start.

Semantics in short:
- A rule matches an event when every condition in `when:` holds. Events of internal types (rule_fired, ...) and
  types starting with "rule_" are only matched by a rule that names the type explicitly. A rule never reacts to
  internal events about itself, and rule events form chains of at most one step: rule_fired / rule_suppressed carry
  `data.hop` (1 for a rule fired by an ordinary event, +1 per rule event in between) and an internal event at hop
  >= 2 matches no rule, so two rules naming `rule_fired` cannot trigger each other without end.
- `for: 10m` starts a timer keyed (rule, subject, what, place) instead of firing. The paired end event
  (EVENT_TYPES[type].ends with the same key), `person_left_view` of the subject, or a cut (`source_changed`,
  `service_stopping`) cancels it; otherwise it fires at start + for with `elapsed_min`. `identity_changed` and
  `identity_merged` move a running timer to the new subject (a swap exchanges the two subjects' timers). The
  `person:` condition is checked against the CURRENT subject: a timer is kept for every episode that matches the
  rest of `when:`, and it only fires while the subject matches `person:` (so "!Sam" does not fire once anon:2 turns
  out to be Sam, and "Sam" fires for an episode that started as anon:2, timed from the original start).
- Cooldown is per (rule, subject), measured in wall time at fire time.
- Quiet hours are checked at fire time: a suppressed action emits `rule_suppressed` (reason quiet_hours) unless the
  action has `priority: urgent`.
- Firing emits `rule_fired {rule, targets}` and submits one Message per target to the NotifyDispatcher.
"""
from __future__ import annotations

import logging
import os
import re
import string
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import EVENT_TYPES, Event, title_fields

try:                                             # WP2's notifier Message; a compatible stand-in until it exists
    from .notify import Message
except ImportError:                              # pragma: no cover - depends on the build order
    @dataclass
    class Message:                               # type: ignore[no-redef]
        rule: str
        title: str
        text: str
        event: Event
        priority: str = "default"
        snapshot: Callable[[], bytes | None] | None = None

log = logging.getLogger("faceengine.rules")

RELOAD_CHECK_S = 5.0          # mtime poll interval of the rules file
TODAY_CACHE_S = 5.0           # cache of today_<metric> values
DEFAULT_COOLDOWN_S = 600.0    # used when neither the rule nor `defaults:` set one
DEFAULT_NOTIFY = ("log",)
PRIORITIES = ("min", "low", "default", "high", "urgent")
CUT_TYPES = ("source_changed", "service_stopping")
MAX_RULE_HOP = 1              # internal events at a higher hop match no rule (no rule_fired ping-pong)
DORMANT_MAX_S = 12 * 3600.0   # a `for:` timer whose subject does not match `person:` is dropped after for + this
SWAP_PAIR_S = 1.0             # the reverse identity_changed of a swap arrives within this (same frame)
WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}

RULE_KEYS = {"name", "when", "for", "cooldown", "quiet_hours", "actions", "enabled", "description"}
WHEN_KEYS = {"type", "person", "place", "place_kind", "what", "direction", "min_duration", "max_duration",
             "between", "weekdays", "data"}
ACTION_KEYS = {"notify", "message", "title", "priority", "snapshot"}
TOP_KEYS = {"version", "defaults", "notifiers", "rules"}
DEFAULT_KEYS = {"cooldown", "quiet_hours", "notify"}


class RuleError(ValueError):
    """A rule (or a value inside it) that does not validate."""


# ---------------------------------------------------------------------------------------------- durations / windows
_DUR_PART = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|m|min|mins|h|hr|hrs|d|day|days)?", re.I)
_DUR_SCALE = {"ms": 0.001, "s": 1.0, "sec": 1.0, "secs": 1.0, "m": 60.0, "min": 60.0, "mins": 60.0,
              "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "d": 86400.0, "day": 86400.0, "days": 86400.0}


def parse_duration(v) -> float:
    """Seconds from 90 | 90.5 | "90s" | "10m" | "2h" | "1d" | "1h30m" | "1.5h" | "500ms". "off" / "none" -> 0.
    Raises ValueError on anything else (negative values included)."""
    if isinstance(v, bool):
        raise ValueError(f"not a duration: {v!r}")
    if isinstance(v, (int, float)):
        if v < 0:
            raise ValueError(f"negative duration: {v!r}")
        return float(v)
    s = str(v or "").strip().lower()
    if s in ("off", "none", "0"):
        return 0.0
    if not s:
        raise ValueError("empty duration")
    pos, total = 0, 0.0
    s = s.replace(" ", "")
    while pos < len(s):
        m = _DUR_PART.match(s, pos)
        if not m or m.end() == pos:
            raise ValueError(f"not a duration: {v!r} (use 90s, 10m, 2h, 1h30m)")
        unit = (m.group(2) or "s").lower()
        total += float(m.group(1)) * _DUR_SCALE[unit]
        pos = m.end()
    return total


def _hhmm(s: str) -> int:
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", s)
    if not m:
        raise ValueError(f"not a time of day: {s!r} (use HH:MM)")
    h, mi = int(m.group(1)), int(m.group(2))
    if mi > 59 or h > 24 or (h == 24 and mi):
        raise ValueError(f"not a time of day: {s!r}")
    return h * 60 + mi


@dataclass(frozen=True)
class TimeWindow:
    """A local time-of-day range [start, end) in minutes; wraps midnight when start > end."""
    start: int
    end: int
    text: str = ""

    @staticmethod
    def parse(v) -> "TimeWindow | None":
        """ "HH:MM-HH:MM" -> TimeWindow; "off" / None / False (YAML `off` is a boolean) -> None."""
        if v is None or v is False or (isinstance(v, str) and v.strip().lower() in ("off", "none", "")):
            return None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            raise ValueError(f"time window {v!r} was read as a number: quote it, e.g. \"23:30-07:30\"")
        a, sep, b = str(v).partition("-")
        if not sep:
            raise ValueError(f"not a time window: {v!r} (use \"HH:MM-HH:MM\")")
        start, end = _hhmm(a), _hhmm(b)
        if start == end:
            raise ValueError(f"empty time window: {v!r}")
        return TimeWindow(start, end, str(v).strip())

    def contains(self, minute: int) -> bool:
        if self.start < self.end:
            return self.start <= minute < self.end
        return minute >= self.start or minute < self.end

    def contains_tm(self, tm) -> bool:
        return self.contains(tm.tm_hour * 60 + tm.tm_min)


# ---------------------------------------------------------------------------------------------- templates
_MAX_SPEC_WIDTH = 200


class SafeFormatter(string.Formatter):
    """str.format for user templates that never raises and never reaches beyond the given fields:
    a field name containing "." or "[" renders "?" (no `{data.__class__}`, no `{x[0]}`), an unknown key renders "?",
    format specs work (`{elapsed_min:.0f}`) and a spec that does not fit the value falls back to str(value).
    Absurd widths (> 200) render "?" so a template cannot allocate megabytes."""

    def get_field(self, field_name, args, kwargs):
        if "." in field_name or "[" in field_name:
            return "?", field_name
        return self.get_value(field_name, args, kwargs), field_name

    def get_value(self, key, args, kwargs):
        if isinstance(key, int):
            return "?"
        try:
            v = kwargs[key]
        except (KeyError, TypeError):
            return "?"
        return "?" if v is None else v

    def format_field(self, value, format_spec):
        if format_spec and any(int(n) > _MAX_SPEC_WIDTH for n in re.findall(r"\d+", format_spec)):
            return "?"
        try:
            return super().format_field(value, format_spec)
        except (TypeError, ValueError):
            return str(value)

    def convert_field(self, value, conversion):
        try:
            return super().convert_field(value, conversion)
        except (TypeError, ValueError):
            return "?"

    def render(self, template: str, fields: dict) -> str:
        try:
            return self.vformat(str(template), (), fields)
        except Exception:                       # "{" alone, recursion depth, ...: show the raw template
            return str(template)

    @staticmethod
    def referenced(template: str) -> set[str]:
        """Top-level field names a template uses (also inside nested format specs)."""
        out: set[str] = set()
        try:
            for _lit, name, spec, _conv in string.Formatter().parse(str(template)):
                if name:
                    out.add(re.split(r"[.\[]", name, 1)[0])
                if spec and "{" in spec:
                    out |= SafeFormatter.referenced(spec)
        except ValueError:
            pass
        return out


_FMT = SafeFormatter()


# ---------------------------------------------------------------------------------------------- rule model
@dataclass(frozen=True)
class PersonSpec:
    """One `person:` term: a name, id:N, anon, unknown, known, * (and `!` for exclusion)."""
    kind: str                   # name | id | anon | unknown | known | any
    value: str = ""
    neg: bool = False

    @staticmethod
    def parse(term) -> "PersonSpec":
        if isinstance(term, bool) or term is None:
            raise ValueError(f"bad person term {term!r}")
        s = str(term).strip()
        neg = s.startswith("!")
        if neg:
            s = s[1:].strip()
        if not s:
            raise ValueError(f"bad person term {term!r}")
        low = s.lower()
        if low == "*":
            return PersonSpec("any", "", neg)
        if low in ("anon", "unknown", "known"):
            return PersonSpec(low, "", neg)
        m = re.fullmatch(r"id:\s*(\d+)", low)
        if m:
            return PersonSpec("id", m.group(1), neg)
        if low.startswith("anon:"):
            return PersonSpec("subject", low, neg)
        return PersonSpec("name", s.casefold(), neg)

    def hit(self, ev: Event) -> bool:
        subj = ev.subject or ""
        has_person = bool(subj) or ev.identity is not None or bool(ev.name)
        if self.kind == "any":
            return has_person
        if self.kind == "id":
            return subj == f"id:{self.value}" or (ev.identity is not None and str(ev.identity) == self.value)
        if self.kind == "subject":
            return subj.lower() == self.value
        anon = subj.startswith("anon:") or (has_person and ev.identity is None and not subj.startswith("id:"))
        if self.kind == "anon":
            return anon
        if self.kind == "unknown":
            return anon or bool(ev.unnamed)
        if self.kind == "known":
            return has_person and not anon and not ev.unnamed
        return bool(ev.name) and ev.name.casefold() == self.value


def _str_set(v, key: str) -> frozenset[str] | None:
    if v is None:
        return None
    items = v if isinstance(v, (list, tuple)) else [v]
    out = set()
    for x in items:
        if isinstance(x, (dict, list, tuple)) or x is None:
            raise ValueError(f"{key}: expected a string or a list of strings, got {v!r}")
        out.add(str(x).strip().casefold())
    if not out:
        raise ValueError(f"{key}: empty list")
    return frozenset(out)


@dataclass
class Action:
    targets: tuple[str, ...]
    message: str | None = None          # None: the event's title
    title: str | None = None            # None: the rule name
    priority: str = "default"
    snapshot: bool = False


@dataclass
class Rule:
    name: str
    types: frozenset[str]               # {"*"} = every non-internal type
    actions: list[Action]
    persons: tuple[PersonSpec, ...] = ()
    place: frozenset[str] | None = None
    place_kind: frozenset[str] | None = None
    what: frozenset[str] | None = None
    direction: frozenset[str] | None = None
    min_duration: float | None = None
    max_duration: float | None = None
    between: tuple[TimeWindow, ...] = ()
    weekdays: frozenset[int] | None = None
    data: dict = field(default_factory=dict)
    for_s: float = 0.0
    cooldown_s: float = DEFAULT_COOLDOWN_S
    quiet: TimeWindow | None = None
    enabled: bool = True

    # ---- matching
    def matches(self, ev: Event, tm, persons: bool = True) -> bool:
        """All conditions hold for `ev`; `tm` is the local struct_time of the event. persons=False leaves out the
        `person:` condition (a `for:` timer checks it when it is due, against the current subject)."""
        if not self.enabled:
            return False
        if ev.type in self.types:
            pass
        elif "*" in self.types and not _is_internal(ev.type):
            pass
        else:
            return False
        if (ev.data or {}).get("rule") == self.name and _is_internal(ev.type):
            return False                          # never react to our own rule_fired / notification_failed / ...
        if persons and not self.person_ok(ev):
            return False
        if not _field_ok(self.place, ev.place) or not _field_ok(self.place_kind, ev.place_kind):
            return False
        if not _field_ok(self.direction, ev.direction):
            return False
        if self.what is not None and not _what_ok(self.what, ev):
            return False
        if self.min_duration is not None and (ev.duration is None or ev.duration < self.min_duration):
            return False
        if self.max_duration is not None and (ev.duration is None or ev.duration > self.max_duration):
            return False
        if self.between and not any(w.contains_tm(tm) for w in self.between):
            return False
        if self.weekdays is not None and tm.tm_wday not in self.weekdays:
            return False
        for k, want in self.data.items():
            if not _data_ok(ev, k, want):
                return False
        return True

    def person_ok(self, ev: Event) -> bool:
        return not self.persons or _person_ok(self.persons, ev)


def _is_internal(type_: str) -> bool:
    et = EVENT_TYPES.get(type_)
    return type_.startswith("rule_") or (et is not None and et.internal)


def _person_ok(specs: tuple[PersonSpec, ...], ev: Event) -> bool:
    pos = [s for s in specs if not s.neg]
    neg = [s for s in specs if s.neg]
    if any(s.hit(ev) for s in neg):
        return False
    if pos:
        return any(s.hit(ev) for s in pos)
    return PersonSpec("any").hit(ev)          # exclusions only: "anyone but ..." still needs a person


def _field_ok(want: frozenset[str] | None, got) -> bool:
    if want is None:
        return True
    if got is None:
        return False
    return "*" in want or str(got).casefold() in want


def _what_ok(want: frozenset[str], ev: Event) -> bool:
    """`what` matches the behaviour / object class; for object events also the vocabulary entry id and display
    name (a drag-a-box entry "Sam's mug" is matched by its name, §19.3)."""
    cands = [ev.what]
    if ev.type.startswith("object_"):
        d = ev.data or {}
        cands += [d.get("entry_id"), d.get("name")]
    for c in cands:
        if c is not None and ("*" in want or str(c).casefold() in want):
            return True
    return False


_COLUMN_FIELDS = ("subject", "identity", "name", "place", "place_name", "place_kind", "what", "direction",
                  "scene", "level", "unnamed", "conf")


def _data_ok(ev: Event, key: str, want) -> bool:
    d = ev.data or {}
    if key in d:
        got = d[key]
    elif key in _COLUMN_FIELDS:
        got = getattr(ev, key)
    else:
        return False
    if got == want:
        return True
    if isinstance(want, bool) or isinstance(got, bool):
        return False
    return got is not None and str(got) == str(want)


# ---------------------------------------------------------------------------------------------- parsing
def _parse_targets(v, key: str) -> tuple[str, ...]:
    items = v if isinstance(v, (list, tuple)) else [v]
    out = []
    for x in items:
        if not isinstance(x, str) or not x.strip():
            raise ValueError(f"{key}: notifier names must be non-empty strings, got {v!r}")
        out.append(x.strip())
    return tuple(out)


def _parse_action(a, defaults: dict) -> Action:
    if isinstance(a, str):
        a = {"message": a}
    if not isinstance(a, dict):
        raise ValueError(f"an action must be a mapping, got {a!r}")
    bad = set(a) - ACTION_KEYS
    if bad:
        raise ValueError(f"unknown action key(s) {sorted(bad)} (known: {sorted(ACTION_KEYS)})")
    targets = _parse_targets(a["notify"], "notify") if "notify" in a else defaults["notify"]
    if not targets:
        raise ValueError("an action needs at least one notify target")
    pri = str(a.get("priority", "default")).strip().lower()
    if pri not in PRIORITIES:
        raise ValueError(f"priority {pri!r} (known: {', '.join(PRIORITIES)})")
    msg = a.get("message")
    title = a.get("title")
    for k, v in (("message", msg), ("title", title)):
        if v is not None and not isinstance(v, str):
            raise ValueError(f"{k} must be a string")
    snap = a.get("snapshot", False)
    if not isinstance(snap, bool):
        raise ValueError("snapshot must be true or false")
    return Action(targets, msg, title, pri, snap)


def parse_rule(r, defaults: dict) -> Rule:
    """One `rules:` entry -> Rule. Raises RuleError with a readable message."""
    if not isinstance(r, dict):
        raise RuleError(f"a rule must be a mapping, got {type(r).__name__}")
    name = r.get("name")
    if not isinstance(name, str) or not name.strip():
        raise RuleError("a rule needs a non-empty `name`")
    name = name.strip()
    try:
        bad = set(r) - RULE_KEYS
        if bad:
            raise ValueError(f"unknown key(s) {sorted(bad)} (known: {sorted(RULE_KEYS)})")
        when = r.get("when")
        if not isinstance(when, dict) or "type" not in when:
            raise ValueError("`when:` must be a mapping with at least a `type`")
        bad = set(when) - WHEN_KEYS
        if bad:
            raise ValueError(f"unknown condition(s) {sorted(bad)} (known: {sorted(WHEN_KEYS)})")
        tv = when["type"]
        types = tv if isinstance(tv, (list, tuple)) else [tv]
        if not types or not all(isinstance(t, str) and t.strip() for t in types):
            raise ValueError(f"type: expected an event type name or a list of them, got {tv!r}")
        types = frozenset(t.strip() for t in types)
        unknown = sorted(t for t in types if t != "*" and t not in EVENT_TYPES)
        if unknown:
            log.warning("rule %s: event type(s) %s are not registered (yet); a plugin may emit them",
                        name, ", ".join(unknown))
        persons: tuple[PersonSpec, ...] = ()
        if "person" in when:
            pv = when["person"]
            terms = pv if isinstance(pv, (list, tuple)) else [pv]
            if not terms:
                raise ValueError("person: empty list")
            persons = tuple(PersonSpec.parse(t) for t in terms)
        between: tuple[TimeWindow, ...] = ()
        if "between" in when:
            bv = when["between"]
            wins = [TimeWindow.parse(x) for x in (bv if isinstance(bv, (list, tuple)) else [bv])]
            between = tuple(w for w in wins if w is not None)
        weekdays = None
        if "weekdays" in when:
            wv = when["weekdays"]
            days = set()
            for d in (wv if isinstance(wv, (list, tuple)) else [wv]):
                key = str(d).strip().lower()[:3]
                if key not in WEEKDAYS:
                    raise ValueError(f"weekdays: unknown day {d!r} (use mon, tue, ...)")
                days.add(WEEKDAYS[key])
            weekdays = frozenset(days)
        data = when.get("data") or {}
        if not isinstance(data, dict):
            raise ValueError("data: expected a mapping {key: value}")
        mn = parse_duration(when["min_duration"]) if "min_duration" in when else None
        mx = parse_duration(when["max_duration"]) if "max_duration" in when else None
        acts = r.get("actions")
        if acts is None:
            raise ValueError("a rule needs `actions:`")
        acts = acts if isinstance(acts, list) else [acts]
        if not acts:
            raise ValueError("`actions:` is empty")
        actions = [_parse_action(a, defaults) for a in acts]
        enabled = r.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be true or false")
        return Rule(
            name=name, types=types, actions=actions, persons=persons,
            place=_str_set(when.get("place"), "place"), place_kind=_str_set(when.get("place_kind"), "place_kind"),
            what=_str_set(when.get("what"), "what"), direction=_str_set(when.get("direction"), "direction"),
            min_duration=mn, max_duration=mx, between=between, weekdays=weekdays, data=dict(data),
            for_s=parse_duration(r["for"]) if r.get("for") is not None else 0.0,
            cooldown_s=parse_duration(r["cooldown"]) if "cooldown" in r else defaults["cooldown"],
            quiet=TimeWindow.parse(r["quiet_hours"]) if "quiet_hours" in r else defaults["quiet_hours"],
            enabled=enabled)
    except RuleError:
        raise
    except (ValueError, TypeError) as e:
        raise RuleError(f"rule {name}: {e}") from None


def parse_defaults(d) -> dict:
    if d is None:
        d = {}
    if not isinstance(d, dict):
        raise RuleError("`defaults:` must be a mapping")
    bad = set(d) - DEFAULT_KEYS
    if bad:
        raise RuleError(f"defaults: unknown key(s) {sorted(bad)} (known: {sorted(DEFAULT_KEYS)})")
    try:
        return {
            "cooldown": parse_duration(d["cooldown"]) if "cooldown" in d else DEFAULT_COOLDOWN_S,
            "quiet_hours": TimeWindow.parse(d.get("quiet_hours")),
            "notify": _parse_targets(d["notify"], "notify") if "notify" in d else DEFAULT_NOTIFY,
        }
    except (ValueError, TypeError) as e:
        raise RuleError(f"defaults: {e}") from None


# ---------------------------------------------------------------------------------------------- engine
@dataclass
class _Pending:
    rule: Rule
    ev: Event                    # the start event, moved to the current subject by identity changes
    start: float                 # wall
    hop: int = 0                 # hop of the start event (rule events only)


class RuleEngine:
    """A bus processor: `on_events(batch, now)` per bus batch, `tick(now)` at >= 1 Hz. Everything runs on the
    bus thread; `load()` may be called from any thread (state swaps under a lock).

    emit: `emit(type, **fields)` (bus.emit); dispatcher: `.submit(target, Message)` or None; store: an EventStore
    for `today_<metric>` fields, or None. `snapshot_fn` (settable) produces a lazy JPEG for `snapshot: true`
    actions."""

    def __init__(self, cfg, emit, dispatcher, store=None, clock: Callable[[], float] = time.time,
                 local: Callable[[float], Any] = time.localtime):
        self.cfg = cfg
        self.emit = emit
        self.dispatcher = dispatcher
        self.store = store
        self.clock = clock
        self.local = local
        self.enabled = bool(getattr(cfg, "rules_enable", True))
        self.path: str = str(getattr(cfg, "rules_path", "") or "")
        self.snapshot_fn: Callable[[], bytes | None] | None = None
        self.rules: list[Rule] = []
        self.notifiers: dict[str, dict] = {}       # instance name -> {type, ...options} from the rules file
        self.defaults: dict = parse_defaults(None)
        self.errors: list[str] = []
        self.loaded = False
        self.fired = 0
        self.suppressed = 0
        self.cooled = 0
        self._pending: dict[tuple, _Pending] = {}
        self._cooldown: dict[tuple[str, str], float] = {}
        self._today_cache: dict[tuple, tuple[float, Any]] = {}
        self._hop_of: dict[str, int] = {}          # rule -> hop of its last firing (for notification_failed, ...)
        self._last_swap: tuple | None = None       # (from, to, ts, wall) of the last swap identity_changed
        self._warned_targets: set[str] = set()
        self._mtime: float | None = None
        self._next_check = 0.0
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- loading
    def load(self, path=None) -> list[str]:
        """Validate and swap in the rules of `path` (default: cfg.rules_path). Returns the errors: a bad rule is
        skipped and the rest load; a YAML parse error (or a malformed file) keeps the previous rules and emits
        rule_suppressed {reason: "invalid"}. A missing file loads no rules (not an error)."""
        import yaml
        path = str(path or self.path or "")
        self.path = path
        self._mtime = _mtime(path)
        if not path or self._mtime is None:
            with self._lock:
                if self.rules or not self.loaded:
                    log.info("no rules file at %s (copy docs/rules.example.yaml there to add rules)", path or "?")
                self._swap([], {}, parse_defaults(None))
                self.errors = []
                self.loaded = True
            return []
        try:
            with open(path, encoding="utf-8") as f:
                doc = yaml.safe_load(f)
            if doc is None:
                doc = {}
            if not isinstance(doc, dict):
                raise RuleError("the rules file must be a mapping (version / defaults / notifiers / rules)")
            bad = set(doc) - TOP_KEYS
            if bad:
                raise RuleError(f"unknown top-level key(s) {sorted(bad)} (known: {sorted(TOP_KEYS)})")
            ver = doc.get("version", 1)
            if ver != 1:
                log.warning("rules file %s: version %r (this build reads version 1)", path, ver)
            defaults = parse_defaults(doc.get("defaults"))
            notifiers = doc.get("notifiers") or {}
            if not isinstance(notifiers, dict) or not all(
                    v is None or (isinstance(v, dict) and isinstance(v.get("type", ""), str))
                    for v in notifiers.values()):
                raise RuleError("`notifiers:` must map instance names to {type: ..., options}")
            notifiers = {str(k): dict(v or {}) for k, v in notifiers.items()}
            raw = doc.get("rules") or []
            if not isinstance(raw, list):
                raise RuleError("`rules:` must be a list")
        except (yaml.YAMLError, RuleError, OSError, UnicodeDecodeError) as e:
            msg = f"{os.path.basename(path)}: {_short(e)}"
            log.error("rules file invalid, keeping the previous %d rule(s): %s", len(self.rules), msg)
            self._emit("rule_suppressed", level="warn", data={"rule": "*", "reason": "invalid", "error": msg})
            self.errors = [msg]
            return [msg]
        errors: list[str] = []
        rules: list[Rule] = []
        seen: set[str] = set()
        for i, r in enumerate(raw):
            try:
                rule = parse_rule(r, defaults)
            except RuleError as e:
                errors.append(str(e) if isinstance(r, dict) and r.get("name") else f"rule #{i + 1}: {e}")
                continue
            if rule.name in seen:
                errors.append(f"rule {rule.name}: duplicate name (skipped)")
                continue
            seen.add(rule.name)
            rules.append(rule)
        for e in errors:
            log.warning("rules: %s", e)
        with self._lock:
            self._swap(rules, notifiers, defaults)
            self.errors = errors
            self.loaded = True
        self._check_targets()
        self._configure_dispatcher()
        log.info("loaded %d rule(s) from %s%s", len(rules), path, f" ({len(errors)} skipped)" if errors else "")
        return errors

    def _swap(self, rules: list[Rule], notifiers: dict, defaults: dict) -> None:
        by_name = {r.name: r for r in rules}
        for key, p in list(self._pending.items()):
            new = by_name.get(p.rule.name)
            if new is None or new.for_s <= 0:
                del self._pending[key]
            else:
                p.rule = new
        for key in [k for k in self._cooldown if k[0] not in by_name]:
            del self._cooldown[key]
        self.rules, self.notifiers, self.defaults = rules, notifiers, defaults

    def _check_targets(self) -> None:
        try:
            from ..plugins import NOTIFIERS
            types = set(NOTIFIERS.names())
        except Exception:
            types = set()
        known = set(self.notifiers) | types | {"log", "dry_run"}
        for r in self.rules:
            for a in r.actions:
                for t in a.targets:
                    if t not in known and t not in self._warned_targets:
                        self._warned_targets.add(t)
                        log.warning("rule %s: notifier '%s' is not defined under `notifiers:`", r.name, t)

    def _configure_dispatcher(self) -> None:
        """Hand the `notifiers:` block to the dispatcher (if it takes one)."""
        fn = getattr(self.dispatcher, "configure", None)
        if callable(fn):
            try:
                for msg in fn(dict(self.notifiers)) or ():
                    log.warning("rules notifiers: %s", msg)
            except Exception:
                log.exception("notify dispatcher rejected the notifiers block")

    # ---------------------------------------------------------------- processor hooks
    def on_events(self, batch, now: float | None = None) -> None:
        for ev in batch:
            try:
                self.handle(ev, now)
            except Exception:
                log.exception("rule evaluation failed for %s", getattr(ev, "type", "?"))

    def tick(self, now: float | None = None) -> list[tuple[str, Message]]:
        """Hot reload (mtime checked every 5 s) and due `for:` timers."""
        now = self.clock() if now is None else now
        if not self.enabled:
            return []
        if not self.loaded or now >= self._next_check:
            self._next_check = now + RELOAD_CHECK_S
            mt = _mtime(self.path)
            if not self.loaded or mt != self._mtime:
                try:
                    self.load(self.path)
                except Exception:
                    log.exception("rules reload failed")
        out: list[tuple[str, Message]] = []
        with self._lock:
            due = []
            for k, p in list(self._pending.items()):
                if now < p.start + p.rule.for_s:
                    continue
                if p.rule.person_ok(p.ev):
                    due.append(p)
                    del self._pending[k]
                elif now > p.start + p.rule.for_s + DORMANT_MAX_S:
                    del self._pending[k]           # never matched `person:`; the episode end was probably lost
        for p in due:
            try:
                out += self._fire(p.rule, p.ev, now, elapsed=now - p.start, hop=p.hop)
            except Exception:
                log.exception("rule %s: firing the for: timer failed", p.rule.name)
        return out

    # ---------------------------------------------------------------- matching
    def handle(self, ev: Event, now: float | None = None) -> list[tuple[str, Message]]:
        """Match one event: cancel / move pending timers, start new ones, fire immediate rules. Returns the
        (target, Message) pairs submitted to the dispatcher."""
        now = self.clock() if now is None else now
        if not self.enabled:
            return []
        self._lifecycle(ev)
        out: list[tuple[str, Message]] = []
        rules = self.rules
        if not rules:
            return out
        hop = self._hop(ev)
        if hop > MAX_RULE_HOP:
            return out                             # a rule event caused by a rule event: the chain stops here
        tm = self.local(ev.wall or now)
        for rule in rules:
            try:
                if rule.for_s > 0:
                    # the timer is kept even when `person:` does not hold yet: it is checked when due, against
                    # the subject the episode has by then (identity changes move the timer)
                    if not rule.matches(ev, tm, persons=False):
                        continue
                    key = (rule.name, ev.subject or "", ev.what or "", ev.place or "")
                    with self._lock:
                        if key not in self._pending:
                            self._pending[key] = _Pending(rule, ev, ev.wall or now, hop)
                    continue
                if not rule.matches(ev, tm):
                    continue
                out += self._fire(rule, ev, now, hop=hop)
            except Exception:
                log.exception("rule %s failed on %s", rule.name, ev.type)
        return out

    def _hop(self, ev: Event) -> int:
        """0 for an ordinary event; for an internal one its data.hop, else the hop of the rule it names."""
        if not _is_internal(ev.type):
            return 0
        d = ev.data or {}
        h = d.get("hop")
        if isinstance(h, int) and not isinstance(h, bool):
            return h
        r = d.get("rule")
        return self._hop_of.get(r, 0) if isinstance(r, str) else 0

    def _lifecycle(self, ev: Event) -> None:
        """Pending-timer bookkeeping for ends, leaves, cuts and identity changes."""
        t = ev.type
        if t == "identity_changed":
            with self._lock:
                self._identity_changed(ev)
            return
        if not self._pending:
            return
        with self._lock:
            if t in CUT_TYPES:
                self._pending.clear()
                return
            if t == "person_left_view" and ev.subject:
                # an object timer's subject is only whoever was nearest when it appeared: the object outlives them
                for k in [k for k, p in self._pending.items() if k[1] == ev.subject and not _object_pair(p.ev.type)]:
                    del self._pending[k]
                return
            if t == "identity_merged":
                d = ev.data or {}
                if d.get("src") is not None and d.get("dst") is not None:
                    dst = _id_key(d["dst"])
                    self._move(_id_key(d["src"]), dst, _who(dst))
                return
            for k, p in list(self._pending.items()):
                end = EVENT_TYPES.get(p.ev.type)
                if end is None or end.ends != t:
                    continue
                if k[2] != (ev.what or ""):
                    continue
                # object_* pairs on (what, place): the nearby person differs between appear and gone (or is absent)
                if not _object_pair(p.ev.type) and k[1] != (ev.subject or ""):
                    continue
                if ev.place is not None and k[3] != ev.place:
                    continue
                del self._pending[k]

    def _identity_changed(self, ev: Event) -> None:
        """Move the timers of data.from to the subject. A swap (data.swap; presence emits a -> b, then b -> a) is
        an exchange done on the first event; the paired reverse event is then a no-op."""
        d = ev.data or {}
        src, new = d.get("from"), ev.subject
        if not src or not new or str(src) == new:
            return
        src = str(src)
        if not d.get("swap"):
            self._last_swap = None
            if self._pending:
                self._move(src, new, (ev.identity, ev.name, ev.unnamed))
            return
        sw = self._last_swap
        if sw is not None and sw[0] == new and sw[1] == src and _same_moment(sw[2], sw[3], ev):
            self._last_swap = None                 # the reverse half of the swap just exchanged
            return
        self._last_swap = (src, new, ev.ts, ev.wall)
        if not self._pending:
            return
        a_side, b_side = self._take(src), self._take(new)
        a_who = (a_side[0][1].ev.identity, a_side[0][1].ev.name, a_side[0][1].ev.unnamed) if a_side else \
            _who(src, d.get("from_name"))
        for k, p in a_side:
            self._put(k, new, p, (ev.identity, ev.name, ev.unnamed))
        for k, p in b_side:
            self._put(k, src, p, a_who)

    def _take(self, subject: str) -> list[tuple[tuple, _Pending]]:
        return [(k, self._pending.pop(k)) for k in [k for k in self._pending if k[1] == subject]]

    def _move(self, old: str, new: str, who: tuple) -> None:
        for k, p in self._take(old):
            self._put(k, new, p, who)

    def _put(self, k: tuple, new: str, p: _Pending, who: tuple) -> None:
        """Re-insert timer `p` (old key k) under subject `new`; who = (identity, name, unnamed), None = keep.
        When the new subject already has a timer for the same rule / what / place, the earlier start wins."""
        nk = (k[0], new, k[2], k[3])
        cur = self._pending.get(nk)
        if cur is not None and cur.start <= p.start:
            return
        moved = Event.from_dict(p.ev.to_dict())
        moved.subject = new
        ident, name, unnamed = who
        if name:
            moved.name, moved.identity = name, ident
            moved.unnamed = bool(unnamed) if unnamed is not None else moved.unnamed
        elif new.startswith("id:") and new[3:].isdigit():
            moved.identity = int(new[3:])
        elif new.startswith("anon:"):
            moved.identity = None
        self._pending[nk] = _Pending(p.rule, moved, p.start, p.hop)

    def pending(self, dormant: bool = False) -> list[tuple]:
        """Keys of the running `for:` timers (rule, subject, what, place). Timers whose current subject does not
        match the rule's `person:` are left out unless dormant=True."""
        with self._lock:
            return [k for k, p in self._pending.items() if dormant or p.rule.person_ok(p.ev)]

    # ---------------------------------------------------------------- firing
    def _fire(self, rule: Rule, ev: Event, now: float, elapsed: float | None = None,
              hop: int = 0) -> list[tuple[str, Message]]:
        """hop: the hop of `ev` (0 for an ordinary event); the emitted rule events carry hop + 1."""
        ckey = (rule.name, ev.subject or "")
        last = self._cooldown.get(ckey)
        if last is not None and rule.cooldown_s > 0 and now - last < rule.cooldown_s:
            self.cooled += 1
            return []
        self._cooldown[ckey] = now
        tm_now = self.local(now)
        quiet = rule.quiet is not None and rule.quiet.contains_tm(tm_now)
        fields = None
        out: list[tuple[str, Message]] = []
        muted: list[str] = []
        for a in rule.actions:
            if quiet and a.priority != "urgent":
                muted += list(a.targets)
                continue
            if fields is None:
                fields = self._fields(rule, ev, now, elapsed)
            text = _FMT.render(a.message, fields) if a.message is not None else _event_text(ev)
            title = _FMT.render(a.title, fields) if a.title is not None else rule.name
            snap = self.snapshot_fn if a.snapshot else None
            for t in a.targets:
                msg = Message(rule=rule.name, title=title, text=text, event=ev, priority=a.priority, snapshot=snap)
                out.append((t, msg))
        base = dict(subject=ev.subject, identity=ev.identity, name=ev.name, unnamed=ev.unnamed, place=ev.place,
                    place_name=ev.place_name, place_kind=ev.place_kind, what=ev.what, ts=ev.ts)
        hop += 1
        self._hop_of[rule.name] = hop
        if muted:
            self.suppressed += 1
            self._emit("rule_suppressed", **base, data={"rule": rule.name, "reason": "quiet_hours",
                                                        "targets": muted, "event": ev.type, "hop": hop})
        if out:
            self.fired += 1
            targets = list(dict.fromkeys(t for t, _m in out))
            self._emit("rule_fired", **base, level="notice",
                       data={"rule": rule.name, "targets": targets, "event": ev.type, "text": out[0][1].text,
                             "hop": hop})
            sub = getattr(self.dispatcher, "submit", None)
            if callable(sub):
                for t, m in out:
                    try:
                        sub(t, m)
                    except Exception:
                        log.exception("rule %s: submit to %s failed", rule.name, t)
        return out

    def _fields(self, rule: Rule, ev: Event, now: float, elapsed: float | None) -> dict:
        f = title_fields(ev)
        f["rule"] = rule.name
        if ev.duration is not None:
            f["duration_min"] = ev.duration / 60.0
            f["duration_h"] = ev.duration / 3600.0
        if elapsed is not None:
            f["elapsed_s"] = elapsed
            f["elapsed_min"] = elapsed / 60.0
        tm = self.local(ev.wall or now)
        f["time"] = time.strftime("%H:%M", tm)
        f["date"] = time.strftime("%Y-%m-%d", tm)
        f["weekday"] = time.strftime("%a", tm)
        d = ev.data or {}
        if ev.type == "daily_summary" or "text" in d:
            f["summary_text"] = d.get("text", "")
        names = set()
        for a in rule.actions:
            for tpl in (a.message, a.title):
                if tpl:
                    names |= SafeFormatter.referenced(tpl)
        today = time.strftime("%Y-%m-%d", self.local(now))
        for n in names:
            if n.startswith("today_") and n not in f:
                f[n] = self._today(n[6:], ev.subject, today, now, ev.run)
        return f

    def _today(self, metric: str, subject: str | None, day: str, now: float, run: str = ""):
        """store.value(metric, subject, day, run=run): the run scopes anon subjects (anon numbers restart every
        run). Cached for TODAY_CACHE_S."""
        if self.store is None:
            return None
        key = (metric, subject, day, run or "")
        hit = self._today_cache.get(key)
        if hit is not None and now - hit[0] < TODAY_CACHE_S:
            return hit[1]
        try:
            v = self.store.value(metric, subject, day, run=run or None)
        except KeyError:
            v = None                               # unknown metric: renders "?"
        except Exception:
            log.exception("today_%s lookup failed", metric)
            v = None
        if len(self._today_cache) > 512:
            self._today_cache.clear()
        self._today_cache[key] = (now, v)
        return v

    def _emit(self, type_: str, **fields) -> None:
        if self.emit is None:
            return
        fields = {k: v for k, v in fields.items() if v is not None}
        try:
            self.emit(type_, **fields)
        except Exception:
            log.exception("rules: emitting %s failed", type_)


def _event_text(ev: Event) -> str:
    from .model import render_title
    return render_title(ev)


def _object_pair(typ: str) -> bool:
    """Object lifecycle timers (object_appeared ... object_gone) pair on what/place, not on the nearby person."""
    return str(typ).startswith("object_")


def _id_key(v) -> str:
    s = str(v)
    return s if ":" in s else f"id:{s}"


def _who(subject: str, name: str | None = None) -> tuple:
    """(identity, name, unnamed) known from a subject key alone; None = unknown (keep the timer's value)."""
    if subject.startswith("id:") and subject[3:].isdigit():
        return int(subject[3:]), name, None
    return None, name, (False if subject.startswith("anon:") else None)


def _same_moment(ts, wall, ev: Event) -> bool:
    if ts is not None and ev.ts is not None:
        return abs(float(ts) - float(ev.ts)) <= SWAP_PAIR_S
    return abs(float(wall or 0.0) - float(ev.wall or 0.0)) <= SWAP_PAIR_S


def _mtime(path: str) -> float | None:
    try:
        return os.stat(path).st_mtime if path else None
    except OSError:
        return None


def _short(e: Exception) -> str:
    s = " ".join(str(e).split())
    return (s[:300] + "...") if len(s) > 300 else s

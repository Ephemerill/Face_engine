"""Event model: the `Event` record every emitter produces, the registry of event types, and the presence key.

An Event is a flat, JSON-safe record (docs/EXTENSIONS_SPEC.md §6). Emitters call `emit(type, **fields)` on an
`Emitter` (the bus, or a FrameCtx.emit that pre-fills scene/ts/wall); the bus assigns `seq`, `run` and `wall`.
Every type is registered once with `event_type(...)`: its category, a one-line title template (rendered with
`render_title`), and optionally the type that `ends` it (rules `for:` timers, stats intervals).

Stdlib only: importing this never pulls in numpy, cv2 or the engine.
"""
from __future__ import annotations

import json
import logging
import math
import string
from dataclasses import dataclass, field, fields
from typing import Any, Protocol

log = logging.getLogger("faceengine.events")

LEVELS = ("debug", "info", "notice", "warn")


def _jsonable(v: Any) -> Any:
    """JSON-safe copy: numpy scalars/arrays (duck-typed, numpy is not imported), tuples/sets -> lists, dict keys
    -> str, non-finite floats -> None, anything else unknown -> str."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    mod = type(v).__module__
    if mod == "numpy" or mod.startswith("numpy."):
        if hasattr(v, "tolist") and getattr(v, "ndim", 0):
            return _jsonable(v.tolist())
        if hasattr(v, "item"):
            return _jsonable(v.item())
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((_jsonable(x) for x in v), key=str)
    return str(v)


@dataclass(slots=True)
class Event:
    type: str                       # a registered EventType name
    wall: float = 0.0               # epoch s (capture-time estimate); the bus fills time.time() if 0
    ts: float | None = None         # SOURCE clock (FrameResult.ts): durations are measured in it
    seq: int = 0                    # bus-assigned, monotonic per run
    run: str = ""                   # bus-assigned run id "%Y%m%d-%H%M%S-<pid>"
    scene: str = ""                 # place scene slug (scene.types.place_scene_key), never a URL
    subject: str | None = None      # stable presence key: "id:<identity>" | "anon:<n>"
    identity: int | None = None
    name: str | None = None         # label snapshot: "Alice" | "Person 12" | "Unknown #7"
    unnamed: bool = False
    place: str | None = None        # landmark id
    place_name: str | None = None
    place_kind: str | None = None   # door | zone | couch | fridge | bed | line | ...
    what: str | None = None         # behaviour name / object class
    direction: str | None = None    # "in" | "out"
    duration: float | None = None   # seconds of source time
    conf: float | None = None
    level: str = "info"             # debug | info | notice | warn
    data: dict = field(default_factory=dict)   # JSON-safe scalars/lists only

    def to_dict(self) -> dict:
        """None / False / empty fields and the default level are omitted; numpy scalars are converted."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if v is None or v is False or (isinstance(v, (str, dict, list, tuple)) and len(v) == 0):
                continue
            if f.name == "level" and v == "info":
                continue
            out[f.name] = _jsonable(v)
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def from_dict(d: dict) -> "Event":
        """Inverse of to_dict. Unknown keys (a newer writer) are ignored."""
        known = {f.name for f in fields(Event)}
        kw = {k: v for k, v in d.items() if k in known}
        kw["data"] = dict(kw.get("data") or {})
        return Event(**kw)


@dataclass(frozen=True)
class EventType:
    name: str
    category: str                   # presence | identity | place | behaviour | scene | health | service | rules
    title: str                      # feed / stdout template: fields of Event (+ data keys, + "who")
    ends: str | None = None         # pair partner (rules `for:`, stats intervals)
    internal: bool = False          # rules never match it unless the rule names it explicitly


EVENT_TYPES: dict[str, EventType] = {}
CATEGORIES = ("presence", "identity", "place", "behaviour", "scene", "health", "service", "rules")


def event_type(name: str, category: str, title: str, ends: str | None = None, internal: bool = False) -> EventType:
    """Register (or return the identical existing) event type. A different definition under a taken name
    replaces it, with a warning."""
    et = EventType(name, category, title, ends, internal)
    cur = EVENT_TYPES.get(name)
    if cur == et:
        return cur
    if cur is not None:
        log.warning("event type '%s' redefined (%s -> %s)", name, cur, et)
    EVENT_TYPES[name] = et
    return et


class Emitter(Protocol):
    def emit(self, type: str, **fields) -> None: ...


def pkey_of(view) -> str:
    """Stable presence key of an identity.View: "id:<identity>" or "anon:<n>" (View.color_key is -n for an
    unidentified subject). Hidden identities have identity=None, so they are anon, as the UI shows them."""
    return f"id:{view.identity}" if view.identity is not None else f"anon:{-int(view.color_key)}"


# ---------------------------------------------------------------------------------------------- titles
class _TitleFormatter(string.Formatter):
    """Never raises: attribute / index access and unknown keys render "?", a format spec that does not fit the
    value (None with ":.0f") falls back to str(value)."""

    def get_field(self, field_name, args, kwargs):
        if "." in field_name or "[" in field_name:
            return "?", field_name
        return kwargs.get(field_name, "?"), field_name

    def format_field(self, value, format_spec):
        try:
            return super().format_field(value, format_spec)
        except (TypeError, ValueError):
            return "?" if value is None else str(value)

    def convert_field(self, value, conversion):
        try:
            return super().convert_field(value, conversion)
        except (TypeError, ValueError):
            return "?"


_FMT = _TitleFormatter()


def title_fields(ev: Event) -> dict[str, Any]:
    """Template fields: `data` keys, overridden by every non-None Event field, plus `who` (name or "Someone")."""
    out: dict[str, Any] = {}
    for k, v in (ev.data or {}).items():
        if isinstance(k, str):
            out[k] = v
    for f in fields(ev):
        v = getattr(ev, f.name)
        if v is not None and f.name != "data":
            out[f.name] = v
    out["who"] = ev.name or "Someone"
    return out


def render_title(ev: Event, template: str | None = None) -> str:
    """The one-line human text of an event (stdout sink, GUI feed). Never raises."""
    if template is None:
        et = EVENT_TYPES.get(ev.type)
        template = et.title if et is not None else ev.type
    try:
        return _FMT.vformat(template, (), title_fields(ev))
    except Exception:                              # a malformed template ("{" alone) must not break a sink
        return ev.type


# ---------------------------------------------------------------------------------------------- built-ins
# Payload contract of object_appeared / object_gone (scene worker, §10.4 + §19.3), in `data`:
#   entry_id    VocabStore entry id ("door", "t_3f9a1c", "v_81bd02")
#   name        the entry's display name (also in `what`)
#   kind        builtin | text | visual
#   near_person presence key ("id:3" / "anon:7") of the nearest person, if within object_near_person body heights
#   near_name   that person's label snapshot
# When a person is near, the emitter also sets subject / identity / name to that person, so rules can match
# "Sam's mug appeared near Alex" with `person: Alex`. `what` is the class name, `conf` the detection score.
OBJECT_EVENT_DATA = ("entry_id", "name", "kind", "near_person", "near_name")
# scene_vocab_changed data: names (list), device, build_s.  scene_vocab_failed data: reason, tail (stderr tail),
# code (exit code).

_BUILTIN: tuple[tuple, ...] = (
    # presence
    ("person_entered_view", "presence", "{who} came into view", "person_left_view"),
    ("person_left_view", "presence", "{who} left the view after {duration:.0f} s"),
    ("identity_changed", "presence", "{from_name} is now {who} ({reason})"),
    ("unknown_appeared", "presence", "Someone new appeared: {who}"),
    # identity (taps)
    ("person_promoted", "identity", "New person found: {who}"),
    ("identity_merged", "identity", "Person {src} merged into {dst}"),
    ("identity_removed", "identity", "Person {identity} removed"),
    ("identity_note", "identity", "{text}"),
    # place
    ("zone_entered", "place", "{who} entered {place_name}", "zone_left"),
    ("zone_left", "place", "{who} left {place_name} after {duration:.0f} s"),
    ("zone_dwell", "place", "{who} has been at {place_name} for {duration:.0f} s"),
    ("door_crossed", "place", "{who} went {direction} through {place_name}"),
    ("line_crossed", "place", "{who} crossed {place_name} ({direction})"),
    ("landmark_proposed", "place", "Place suggested: {place_name}"),
    ("landmarks_realigned", "place", "Places realigned to the moved view ({method})"),
    ("landmark_lost", "place", "Places need review: the view changed"),
    ("view_lost", "place", "Camera view lost: places paused"),
    # behaviour
    ("behaviour_started", "behaviour", "{who} started {what}", "behaviour_ended"),
    ("behaviour_ended", "behaviour", "{who} stopped {what} after {duration:.0f} s"),
    ("state_changed", "behaviour", "{who}: {what} {from} -> {to}"),
    # scene
    ("object_appeared", "scene", "{what} appeared", "object_gone"),
    ("object_gone", "scene", "{what} gone"),
    ("scene_detector_state", "scene", "Object detector {state}: {reason}"),
    ("scene_vocab_changed", "scene", "Object list updated ({device}, built in {build_s:.0f} s)"),
    ("scene_vocab_failed", "scene", "Object list update failed: {reason}"),
    # health
    ("source_changed", "health", "Source: {name}"),
    ("source_stalled", "health", "Camera {name} stalled", "source_recovered"),
    ("source_reconnected", "health", "Camera {name} reconnected"),
    ("source_recovered", "health", "Camera {name} recovered after {duration:.0f} s"),
    ("pipeline_stalled", "health", "Pipeline stalled", "pipeline_recovered"),
    ("pipeline_recovered", "health", "Pipeline recovered after {duration:.0f} s"),
    ("plugin_disabled", "health", "Plugin {what} disabled ({error})"),
    # service
    ("service_started", "service", "Service started ({mode})"),
    ("service_stopping", "service", "Service stopping"),
    # rules
    ("rule_fired", "rules", "Rule {rule} fired", None, True),
    ("rule_suppressed", "rules", "Rule {rule} suppressed ({reason})", None, True),
    ("notification_failed", "rules", "Notification for {rule} failed ({error})", None, True),
    ("daily_summary", "rules", "{text}"),
)

for _row in _BUILTIN:
    event_type(*_row)
del _row
BUILTIN_EVENT_TYPES: tuple[str, ...] = tuple(r[0] for r in _BUILTIN)

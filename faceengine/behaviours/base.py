"""Behaviour plugin base classes and the episode / state trackers (docs/EXTENSIONS_SPEC.md §9.6).

    @behaviour("name")              registers a class in plugins.BEHAVIOURS (sets cls.name)
    Behaviour                       base: needs / params (built-ins) / defaults (drop-ins), per-person `per` dict
    EpisodeBehaviour                score(p, ctx) -> 0..1 | None; the runner turns it into behaviour_started/_ended
    StateBehaviour                  classify(p, ctx) -> str | None; the runner emits state_changed
    EpisodeTracker / StateTracker   the source-time hysteresis behind both (pure, tested directly)

All times are SOURCE time (FrameResult.ts), so a paused file never ends an episode and a replay is
deterministic. Trackers are keyed by presence key (pkey), so a rename (anon:7 -> id:12) transfers them.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..plugins import BEHAVIOURS

if TYPE_CHECKING:
    from ..events.context import FrameCtx, PersonCtx

log = logging.getLogger("faceengine.behaviours")


def behaviour(name: str):
    """Class decorator: `@behaviour("fridge_raid") class FridgeRaid(EpisodeBehaviour): ...`."""
    return BEHAVIOURS.register(name)


class Behaviour:
    """Base of every behaviour plugin.

    needs     scene classes the plugin requires; any missing from the vocabulary makes the plugin inactive
    params    built-ins: {local name: Config field} (tests assert every field exists)
    defaults  user drop-ins: {local name: default}, overridden with cfg.plugin_opts "name.key=value;..."

    `self.p` is the resolved parameter namespace. `self.per` is free per-person storage keyed by pkey: the runner
    moves it on renames (exchanges it on a swap, keeps the surviving key's on a merge) and drops it when the person
    leaves or on a cut (override forget / rename / merge / reset for anything kept elsewhere). A plain Behaviour
    (neither Episode nor State) gets `step(ctx, people)` once per evaluated frame and emits through ctx.emit
    itself."""

    name: str = ""
    kind: str = "custom"
    needs: tuple[str, ...] = ()
    params: dict[str, str] = {}
    defaults: dict = {}

    def __init__(self, cfg, p):
        self.cfg, self.p = cfg, p
        self.per: dict[str, Any] = {}

    def step(self, ctx: FrameCtx, people: dict[str, PersonCtx]) -> None:
        """Custom behaviours only: one evaluated frame; `people` = pkey -> PersonCtx of present, visible people."""

    def forget(self, pkey: str) -> None:
        self.per.pop(pkey, None)

    def rename(self, old: str, new: str) -> None:
        """`old` is now `new`. When both have state this is a swap (presence lists it both ways): exchange."""
        _move(self.per, old, new)

    def merge(self, old: str, new: str) -> None:
        """`old` was the same person as `new` (feed.post_alias): keep new's entry, else carry old's over; old's is
        gone either way. Override together with forget / rename for anything kept outside `per`."""
        if new in self.per:
            self.forget(old)
        else:
            self.rename(old, new)

    def reset(self) -> None:
        self.per.clear()


class EpisodeBehaviour(Behaviour):
    """An on/off behaviour with a duration (phone use, lying down, asleep...). Requires p.min_s and p.gap_s.

    score() returns 0..1, or None when it cannot tell (counts as a gap). details() is merged into the event data
    (sampled while the score holds, so the ended event carries the latest). ended(pkey) runs when an episode, or
    a candidate that never started, is over: reset per-episode bookkeeping there."""

    kind = "episode"
    on_thr: float = 0.6
    off_thr: float = 0.35

    def score(self, p: PersonCtx, ctx: FrameCtx) -> float | None:
        return None

    def details(self, p: PersonCtx, ctx: FrameCtx) -> dict:
        return {}

    def ended(self, pkey: str) -> None:
        """An episode (or a pending start) for pkey is over."""


class StateBehaviour(Behaviour):
    """A behaviour with exclusive states (posture: standing | sitting | lying). Requires p.hold_s."""

    kind = "state"

    def classify(self, p: PersonCtx, ctx: FrameCtx) -> str | None:
        return None


def _move(d: dict, old: str, new: str) -> None:
    """Transfer d[old] to d[new]; when both exist (a swap) the two values are exchanged."""
    if old == new or (old not in d and new not in d):
        return
    if old in d and new in d:
        d[old], d[new] = d[new], d[old]
    elif old in d:
        d[new] = d.pop(old)


def _merge(d: dict, old: str, new: str) -> None:
    """old merged into new: d[old] moves to d[new] unless new already has a value; d[old] is gone either way."""
    if old == new:
        return
    v = d.pop(old, None)
    if v is not None and new not in d:
        d[new] = v


def clean_score(s) -> float | None:
    """A plugin's score as a float in 0..1, or None (None, NaN, or not a number)."""
    if s is None:
        return None
    try:
        f = float(s)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return min(1.0, max(0.0, f))


# ---------------------------------------------------------------------------------------------- episodes
@dataclass
class Episode:
    key: str                      # pkey
    start_ts: float               # first qualifying sample (score >= on_thr)
    last_on: float                # last sample >= on_thr
    last_ok: float                # last sample >= off_thr (the episode end, for the duration)
    last_ts: float                # last update of any kind
    peak: float
    active: bool = False
    low: bool = False             # the latest sample was a real score below off_thr (end reason "off", else "gap")
    info: dict = field(default_factory=dict)      # behaviour details (latest while the score held)
    who: dict = field(default_factory=dict)       # subject fields snapshot (subject, identity, name, unnamed)
    place: tuple = (None, None, None)             # (id, name, kind) fixed at the start

    @property
    def duration(self) -> float:
        return max(0.0, self.last_ok - self.start_ts)


class EpisodeTracker:
    """Source-time on/off hysteresis, one Episode per key.

    - A candidate opens at the first sample >= on_thr and STARTS once the score has been >= on_thr for min_s.
      Gaps (None, a missing person, a score below on_thr) of up to gap_s since the last such sample do not reset
      it; a longer one drops the candidate.
    - A running episode ENDS when no sample has been >= off_thr for more than gap_s (reason "off" when the person
      was scored low, "gap" when the score was unknown / the person unseen). Leaves, cuts and shutdown force it.
    - duration = last sample >= off_thr - first qualifying sample; peak = the maximum score.

    update() returns a list of transitions (kind, episode, reason): kind "started" | "ended" | "dropped"
    (a candidate that never started)."""

    def __init__(self, on_thr: float, off_thr: float, min_s: float, gap_s: float):
        self.on_thr = float(on_thr)
        self.off_thr = min(float(off_thr), self.on_thr)
        self.min_s = max(0.0, float(min_s))
        self.gap_s = max(0.0, float(gap_s))
        self.eps: dict[str, Episode] = {}

    def get(self, key: str) -> Episode | None:
        return self.eps.get(key)

    def keys(self) -> list[str]:
        return list(self.eps)

    def active_keys(self) -> list[str]:
        return [k for k, e in self.eps.items() if e.active]

    def is_active(self, key: str) -> bool:
        e = self.eps.get(key)
        return e is not None and e.active

    def update(self, key: str, ts: float, score: float | None) -> list[tuple[str, Episode, str]]:
        """One sample for key (score None = unknown / unseen). Returns the transitions it caused, in order (at
        most an end of the old episode followed by the start of a new one)."""
        ts = float(ts)
        on = score is not None and score >= self.on_thr
        okv = score is not None and score >= self.off_thr
        out: list[tuple[str, Episode, str]] = []
        ep = self.eps.get(key)
        if ep is not None:
            # too long since the last good sample (also after a silence with no samples at all): close it
            ref = ep.last_ok if ep.active else ep.last_on
            if ts - ref > self.gap_s:
                del self.eps[key]
                if ep.active:
                    low = ep.low or (score is not None and not okv)
                    out.append(("ended", ep, "off" if low else "gap"))
                else:
                    out.append(("dropped", ep, ""))
                ep = None
        if ep is None:
            if on:
                ep = Episode(key, ts, ts, ts, ts, float(score))
                self.eps[key] = ep
                if self.min_s <= 0.0:
                    ep.active = True
                    out.append(("started", ep, ""))
            return out
        ep.last_ts = ts
        if score is not None:
            ep.peak = max(ep.peak, float(score))
        if not ep.active:
            if on:
                ep.last_on = ep.last_ok = ts
                if ts - ep.start_ts >= self.min_s:
                    ep.active = True
                    out.append(("started", ep, ""))
            return out
        if okv:
            ep.last_ok = ts
            ep.low = False
            if on:
                ep.last_on = ts
        elif score is not None:
            ep.low = True
        return out

    def end(self, key: str):
        """Force-close key's episode (left / cut / shutdown). Returns the Episode (active or a candidate) or None."""
        return self.eps.pop(key, None)

    def rename(self, old: str, new: str) -> None:
        """old is now new; both present = a swap (the two episodes are exchanged). For a merge use merge()."""
        _move(self.eps, old, new)
        for k in (old, new):
            e = self.eps.get(k)
            if e is not None:
                e.key = k

    def merge(self, old: str, new: str) -> Episode | None:
        """old was the same person as new: one episode survives under new. A running episode wins over a
        candidate; two running ones keep new's; two candidates keep the earlier. The survivor keeps its own start
        (a running one's start was already announced) and takes the higher peak and the later samples. Returns the
        other episode (key still old) or None: the caller ends it (reason "merged") when it was running, so every
        started event gets its own ended."""
        if old == new:
            return None
        a = self.eps.pop(old, None)
        if a is None:
            return None
        b = self.eps.get(new)
        if b is None:
            a.key = new
            self.eps[new] = a
            return None
        if a.active and not b.active:
            keep, gone = a, b
        elif b.active or a.start_ts >= b.start_ts:
            keep, gone = b, a
        else:
            keep, gone = a, b
        if keep is not b:
            keep.who = b.who or keep.who               # the subject is new's from now on
        keep.peak = max(keep.peak, gone.peak)
        keep.last_on = max(keep.last_on, gone.last_on)
        keep.last_ok = max(keep.last_ok, gone.last_ok)
        keep.last_ts = max(keep.last_ts, gone.last_ts)
        keep.key = new
        gone.key = old
        self.eps[new] = keep
        return gone

    def clear(self) -> list[Episode]:
        eps = list(self.eps.values())
        self.eps.clear()
        return eps


# ---------------------------------------------------------------------------------------------- states
@dataclass
class _State:
    state: str
    cand: str | None = None
    since: float = 0.0


class StateTracker:
    """A new class must hold for hold_s (source time) before it replaces the current one; the first class only
    seeds the state. None (cannot tell) changes nothing. update() returns (from, to) on a change, else None."""

    def __init__(self, hold_s: float):
        self.hold_s = max(0.0, float(hold_s))
        self.st: dict[str, _State] = {}

    def current(self, key: str) -> str | None:
        s = self.st.get(key)
        return s.state if s is not None else None

    def update(self, key: str, ts: float, cls: str | None):
        if cls is None:
            return None
        s = self.st.get(key)
        if s is None:
            self.st[key] = _State(cls)
            return None
        if cls == s.state:
            s.cand = None
            return None
        if cls != s.cand:
            s.cand, s.since = cls, float(ts)
        if float(ts) - s.since >= self.hold_s:
            prev, s.state, s.cand = s.state, cls, None
            return prev, cls
        return None

    def forget(self, key: str) -> None:
        self.st.pop(key, None)

    def rename(self, old: str, new: str) -> None:
        _move(self.st, old, new)

    def merge(self, old: str, new: str) -> None:
        """old merged into new: new's state stays (old's carries over when new has none); old's is dropped."""
        _merge(self.st, old, new)

    def clear(self) -> None:
        self.st.clear()

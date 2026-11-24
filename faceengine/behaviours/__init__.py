"""Behaviours: per-person episode / state plugins run by one analyser (docs/EXTENSIONS_SPEC.md §9.6, order 30).

    from faceengine.behaviours import EpisodeBehaviour, behaviour

    @behaviour("fridge_raid")
    class FridgeRaid(EpisodeBehaviour):
        defaults = dict(min_s=20.0, gap_s=5.0, after_hour=23)
        def score(self, p, ctx):
            return 1.0 if "fridge" in p.zone_kinds and ctx.hour >= self.p.after_hour else 0.0

BehaviourRunner (ANALYSERS "behaviours"):
    - loads the user drop-ins (cfg.plugin_dir), then selects BEHAVIOURS.select(cfg.behaviours) ("all", "all,-x")
    - resolves each plugin's params (built-ins: Config fields; drop-ins: defaults + cfg.plugin_opts) and checks
      its `needs` against the vocabulary; a plugin that cannot be set up is reported, never fatal
    - calls each plugin through its own ErrorBudget: plugin_max_errors consecutive errors disable it and emit
      plugin_disabled; the other plugins keep running
    - keeps a per-plugin cost EMA: above plugin_budget_ms the plugin runs every k-th step (k doubles up to 8 and
      halves back once the cost is below half the budget)
    - evaluates people in ctx.present only, each person behind its own try (one person a plugin cannot handle
      does not stop the others; a step counts against the budget only when no person could be evaluated)
    - turns scores into behaviour_started / behaviour_ended and classes into state_changed; forces ends on leave
      (reason "left"), cut ("cut", through the previous step's emitter so the end keeps the old scene / ts),
      a merge of two pkeys ("merged"), needs leaving the vocabulary ("inactive"), shutdown ("shutdown")
    - renames: a pair listed both ways in one step is a swap (exchanged); a one-way pair is a move, or a merge
      when both keys have state (one episode / state survives under the new key)
    - ctx.active: while the plugins run it holds a private copy of the PREVIOUS step's map (pkey -> active episode
      names, for cross-plugin conditions); after the runner it holds the current one as a NEW dict of frozensets
      (annotate / GUI tags). A published map is never changed afterwards, so other threads may read it.
    - plugin error text is masked (redact.mask_text) before it reaches an event, the GUI rows or the log

Built-ins: phone_use, posture, lying_down, asleep, holding_object.
"""
from __future__ import annotations

import importlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..events.context import Analyser
from ..plugins import ANALYSERS, BEHAVIOURS, ErrorBudget, load_user_plugins, resolve_params
from ..redact import mask_text
from . import kp
from .base import (Behaviour, Episode, EpisodeBehaviour, EpisodeTracker, StateBehaviour, StateTracker,  # noqa: F401
                   behaviour, clean_score)

log = logging.getLogger("faceengine.behaviours")

BUILTIN_MODULES = ("phone_use", "posture", "asleep", "holding")
for _m in BUILTIN_MODULES:                  # one broken built-in must not take the others down
    try:
        importlib.import_module(f"{__name__}.{_m}")
    except Exception:
        log.exception("built-in behaviour module %s failed to import", _m)
del _m

MAX_DECIMATION = 8
COST_ALPHA = 0.2
PERSON_ERROR_LOG_S = 60.0                   # per-person plugin failures (others fine): at most one log per minute

__all__ = ["Behaviour", "EpisodeBehaviour", "StateBehaviour", "EpisodeTracker", "StateTracker", "Episode",
           "BehaviourRunner", "behaviour", "BEHAVIOURS", "kp"]


@dataclass(eq=False)
class _Slot:
    """One selected plugin inside the runner."""
    name: str
    cls: Any
    inst: Any = None
    kind: str = "custom"                  # episode | state | custom
    budget: ErrorBudget | None = None
    tracker: EpisodeTracker | None = None
    states: StateTracker | None = None
    state: str = "ok"                     # ok | inactive (needs missing) | error (could not be set up)
    reason: str = ""
    ms: float | None = None               # cost EMA per evaluated step
    k: int = 1                            # decimation: evaluated every k-th step
    n: int = 0
    skipped: int = 0
    announced: bool = False
    needs: tuple = field(default_factory=tuple)
    person_errors: int = 0                # per-person failures in steps where someone else was evaluated
    last_person_log: float = -1e18

    @property
    def runnable(self) -> bool:
        return self.state == "ok" and self.inst is not None and not (self.budget and self.budget.disabled)

    def status(self) -> str:
        if self.state == "error" or (self.budget is not None and self.budget.disabled):
            return "disabled"
        if self.state == "inactive":
            return "inactive"
        return "decimated" if self.k > 1 else "ok"


def _who(p) -> dict:
    return dict(subject=p.pkey, identity=p.identity, name=p.name, unnamed=bool(p.unnamed))


def _err_text(e) -> str:
    """An exception (or a message) as it may be shown: credentials masked, then cut to 300 chars."""
    s = f"{type(e).__name__}: {e}" if isinstance(e, BaseException) else str(e)
    return mask_text(s)[:300]


def _publish(m: dict) -> dict[str, frozenset[str]]:
    """A fresh pkey -> frozenset map (never changed after it is handed out)."""
    return {k: frozenset(v) for k, v in m.items() if v}


@ANALYSERS.register("behaviours")
class BehaviourRunner(Analyser):
    order = 30

    def __init__(self, cfg, services: Any = None, classes: list | None = None,
                 clock: Callable[[], float] | None = None):
        """classes: explicit plugin classes (tests); None = load drop-ins + select by cfg.behaviours.
        clock: the cost timer (perf_counter; tests inject a fake)."""
        super().__init__(cfg, services)
        self.clock = clock or time.perf_counter
        self.budget_ms = float(getattr(cfg, "plugin_budget_ms", 3.0) or 0.0)
        self.max_errors = int(getattr(cfg, "plugin_max_errors", 20) or 20)
        self.load_errors: list[str] = []
        if classes is None:
            self.load_errors = [mask_text(e) for e in load_user_plugins(getattr(cfg, "plugin_dir", "") or "")]
            for e in self.load_errors:
                log.warning("behaviour plugin file skipped: %s", e)
            classes = BEHAVIOURS.select(getattr(cfg, "behaviours", "all"))
        self.active: dict[str, frozenset[str]] = {}     # replaced, never changed in place (it is published)
        self.steps = 0
        self._emit: Callable[..., None] | None = None
        self._last_ts: float | None = None
        self._announced_load = False
        self._vocab_ver = self._vocab_version()
        vocab = self.vocab_names()
        self.slots: list[_Slot] = [self._make_slot(c, vocab) for c in classes]
        names = [f"{s.name}({s.status()})" for s in self.slots]
        log.info("behaviours: %s", ", ".join(names) or "none")

    # ------------------------------------------------------------------ setup
    def _vocab_source(self):
        s = self.services
        if s is None:
            return None
        v = getattr(s, "vocab", None)
        if v is None:
            v = getattr(getattr(s, "scene", None), "vocab", None)
        return v

    def _vocab_version(self):
        v = self._vocab_source()
        return getattr(v, "version", None) if v is not None else None

    def vocab_names(self) -> set[str]:
        """Classes the detector can report: the active VocabStore set when the services carry one, else the
        built-in catalog; plus the always-active required classes (§19.2)."""
        from ..scene.types import required_names, scene_vocab_list
        names: set[str] = set()
        try:
            names |= set(required_names(self.cfg))
        except Exception:
            log.exception("required vocabulary names unavailable")
        v = self._vocab_source()
        got = False
        if v is not None:
            try:
                names |= set(v.active()[0])
                got = True
            except Exception:
                log.exception("vocabulary source failed; using the built-in catalog")
        if not got:
            try:
                names |= set(scene_vocab_list(self.cfg))
            except Exception:
                log.exception("scene vocabulary unavailable")
        return names

    def _make_slot(self, cls, vocab: set[str]) -> _Slot:
        name = getattr(cls, "name", "") or getattr(cls, "__name__", "?")
        slot = _Slot(name=name, cls=cls, needs=tuple(getattr(cls, "needs", ()) or ()))
        try:
            if not (isinstance(cls, type) and issubclass(cls, Behaviour)):
                raise TypeError(f"{name} is not a Behaviour subclass")
            p = resolve_params(cls, self.cfg)
            if issubclass(cls, EpisodeBehaviour):
                slot.kind = "episode"
                for req in ("min_s", "gap_s"):
                    if not hasattr(p, req):
                        raise AttributeError(f"{name}: an EpisodeBehaviour needs parameter '{req}'")
            elif issubclass(cls, StateBehaviour):
                slot.kind = "state"
                if not hasattr(p, "hold_s"):
                    raise AttributeError(f"{name}: a StateBehaviour needs parameter 'hold_s'")
            inst = cls(self.cfg, p)
            if slot.kind == "episode":
                slot.tracker = EpisodeTracker(inst.on_thr, inst.off_thr, p.min_s, p.gap_s)
            elif slot.kind == "state":
                slot.states = StateTracker(p.hold_s)
            slot.inst = inst
        except Exception as e:
            slot.state, slot.reason = "error", _err_text(e)
            log.error("behaviour %s disabled: %s", name, slot.reason)
            return slot
        slot.budget = ErrorBudget(name, self.max_errors, on_disable=self._disabler(slot))
        self._check_needs(slot, vocab)
        return slot

    def _check_needs(self, slot: _Slot, vocab: set[str]) -> None:
        if slot.state == "error":
            return
        missing = [n for n in slot.needs if n not in vocab]
        if missing:
            was = slot.state
            if was != "inactive":
                log.info("behaviour %s inactive: needs %s (not in the object vocabulary)", slot.name,
                         ", ".join(missing))
            slot.state, slot.reason = "inactive", "needs " + ", ".join(missing)
            if was == "ok":                                             # end what it was tracking, now
                self._close_slot(slot, "inactive", self._emit)
                self._drop_active(slot.name)
        elif slot.state == "inactive":
            log.info("behaviour %s active again (vocabulary now has %s)", slot.name, ", ".join(slot.needs))
            slot.state, slot.reason = "ok", ""

    def _disabler(self, slot: _Slot):
        def on_disable(name, exc):
            self._on_disabled(slot, exc)
        return on_disable

    # ------------------------------------------------------------------ reporting
    def status(self) -> dict[str, str]:
        """{name: ok | decimated | disabled | inactive} (health snapshot)."""
        return {s.name: s.status() for s in self.slots}

    def plugins(self) -> list[dict]:
        """Every registered behaviour (selected or not) for the GUI: name, enabled, state, kind, reason, ms, k."""
        by = {s.name: s for s in self.slots}
        out = []
        for name, cls in BEHAVIOURS.items():
            s = by.get(name)
            kind = getattr(cls, "kind", "custom")
            mod = getattr(cls, "__module__", "") or ""
            row = dict(name=name, enabled=s is not None, state=s.status() if s else "off", kind=kind,
                       builtin=mod.startswith("faceengine."), reason="", ms=None, k=1)
            if s is not None:
                reason = s.reason or (s.budget.last_error if s.budget and s.budget.disabled else "")
                row.update(reason=_err_text(reason) if reason else "",
                           ms=None if s.ms is None else round(s.ms, 3), k=s.k)
            out.append(row)
        return out

    # ------------------------------------------------------------------ emission
    def _send(self, emit, type: str, **fields) -> None:
        if emit is None:
            return
        try:
            emit(type, **fields)
        except Exception:
            log.exception("emit %s failed", type)

    def _announce(self, emit) -> None:
        if not self._announced_load:
            self._announced_load = True
            for e in self.load_errors:
                fname = e.partition(":")[0]
                self._send(emit, "plugin_disabled", what=fname, level="warn",
                           data={"error": _err_text(e), "kind": "behaviour", "stage": "load"})
        for s in self.slots:
            if s.state == "error" and not s.announced:
                s.announced = True
                self._send(emit, "plugin_disabled", what=s.name, level="warn",
                           data={"error": _err_text(s.reason), "kind": "behaviour", "stage": "setup"})

    def _hook_ended(self, slot: _Slot, key: str) -> None:
        try:
            slot.inst.ended(key)
        except Exception:
            log.exception("behaviour %s: ended() failed", slot.name)

    def _episode_event(self, slot: _Slot, kind: str, ep: Episode, reason: str, emit, ctx=None, p=None) -> None:
        if kind == "started":
            zid = ep.info.get("place") if isinstance(ep.info.get("place"), str) else None
            if zid is None and p is not None:
                zid = kp.first_zone(p, ctx)
            ep.place = kp.zone_info(ctx, zid) if ctx is not None else (zid, None, None)
            pid, pname, pkind = ep.place
            self._send(emit, "behaviour_started", what=slot.name, place=pid, place_name=pname, place_kind=pkind,
                       conf=round(ep.peak, 3), data=dict(ep.info), **ep.who)
            return
        if kind == "ended":
            pid, pname, pkind = ep.place
            data = dict(ep.info)
            data.update(peak=round(ep.peak, 3), reason=reason)
            self._send(emit, "behaviour_ended", what=slot.name, duration=round(ep.duration, 3), place=pid,
                       place_name=pname, place_kind=pkind, conf=round(ep.peak, 3), data=data, **ep.who)
        self._hook_ended(slot, ep.key)

    def _close_slot(self, slot: _Slot, reason: str, emit) -> None:
        if slot.tracker is not None:
            for ep in slot.tracker.clear():
                if ep.active:
                    self._episode_event(slot, "ended", ep, reason, emit)
                else:
                    self._hook_ended(slot, ep.key)
        if slot.states is not None:
            slot.states.clear()
        if slot.inst is not None:
            try:
                slot.inst.reset()
            except Exception:
                log.exception("behaviour %s: reset() failed", slot.name)

    def _on_disabled(self, slot: _Slot, exc) -> None:
        err = _err_text(exc) if exc is not None else "disabled"
        self._send(self._emit, "plugin_disabled", what=slot.name, level="warn",
                   data={"error": err, "kind": "behaviour", "errors": slot.budget.errors if slot.budget else 0})
        self._close_slot(slot, "disabled", self._emit)

    def _drop_active(self, name: str) -> None:
        self.active = _publish({k: v - {name} for k, v in self.active.items()})

    def _end_all(self, reason: str, emit) -> None:
        """Force-end everything through `emit` (the emitter of the step the episodes belong to)."""
        for slot in self.slots:
            self._close_slot(slot, reason, emit)
        self.active = {}

    # ------------------------------------------------------------------ Analyser API
    def process(self, ctx) -> None:
        self.steps += 1
        ts = float(ctx.ts)
        if self._last_ts is not None and ts < self._last_ts - 0.5:     # the source clock went back: a seek
            self._end_all("cut", self._emit or ctx.emit)                # ended on the old step's scene / ts
        self._last_ts = ts
        self._emit = ctx.emit
        self._announce(ctx.emit)

        self._renames(ctx.renames, ctx.emit)
        for pkey, _last in ctx.left:
            self._left(pkey, ctx)
        ctx.active = {k: set(v) for k, v in self.active.items()}        # previous step's map, a private copy

        visible = self._visible(ctx)
        for slot in self.slots:
            if not slot.runnable:
                continue
            slot.n += 1
            if slot.k > 1 and slot.n % slot.k:
                slot.skipped += 1
                continue
            t0 = self.clock()
            slot.budget.call(self._run, slot, ctx, visible)
            self._cost(slot, (self.clock() - t0) * 1000.0)

        cur: dict[str, set[str]] = {}
        for slot in self.slots:
            if slot.tracker is not None and slot.runnable:
                for key in slot.tracker.active_keys():
                    cur.setdefault(key, set()).add(slot.name)
        self.active = _publish(cur)
        ctx.active = self.active                                        # a new dict: the old one stays as it was

    def on_cut(self, kind: str, ctx) -> None:
        # the feed passes the NEW source's first ctx; the episodes belong to the previous step's scene / clock
        self._end_all("cut", self._emit or (ctx.emit if ctx is not None else None))
        self._last_ts = None

    def tick(self, wall: float, live: bool) -> None:
        ver = self._vocab_version()
        if ver != self._vocab_ver:
            self._vocab_ver = ver
            vocab = self.vocab_names()
            for s in self.slots:
                if s.needs:
                    self._check_needs(s, vocab)

    def close(self, reason: str, ctx) -> None:
        self._end_all(reason or "shutdown", ctx.emit if ctx is not None else self._emit)

    # ------------------------------------------------------------------ internals
    def _renames(self, renames, emit) -> None:
        """Presence reports a swap as (a, b) and (b, a) in the same step and a move / merge (feed.post_alias)
        as a single (old, new). A swap exchanges the two keys' state; a single pair moves old's state to new, or,
        when new has state too, merges it (one survivor under new; old's running episode ends as "merged")."""
        pairs = [(str(o), str(n)) for o, n in (renames or ()) if o != n]
        if not pairs:
            return
        both = set(pairs)
        done: set[tuple[str, str]] = set()
        active = dict(self.active)
        for old, new in pairs:
            if (old, new) in done:
                continue
            swap = (new, old) in both
            done.add((old, new))
            if swap:
                done.add((new, old))                                     # listed both ways: apply once
            for slot in self.slots:
                if swap:
                    self._swap_slot(slot, old, new)
                else:
                    self._merge_slot(slot, old, new, emit)
            a, b = active.pop(old, None), active.pop(new, None)
            if swap:
                if a:
                    active[new] = a
                if b:
                    active[old] = b
            elif a or b:
                active[new] = frozenset((a or frozenset()) | (b or frozenset()))
        self.active = active

    def _swap_slot(self, slot: _Slot, old: str, new: str) -> None:
        if slot.tracker is not None:
            slot.tracker.rename(old, new)
        if slot.states is not None:
            slot.states.rename(old, new)
        if slot.inst is not None:
            try:
                slot.inst.rename(old, new)
            except Exception:
                log.exception("behaviour %s: rename() failed", slot.name)

    def _merge_slot(self, slot: _Slot, old: str, new: str, emit) -> None:
        if slot.tracker is not None:
            gone = slot.tracker.merge(old, new)
            if gone is not None and gone.active:
                self._episode_event(slot, "ended", gone, "merged", emit)
        if slot.states is not None:
            slot.states.merge(old, new)
        if slot.inst is not None:
            try:
                slot.inst.merge(old, new)
            except Exception:
                log.exception("behaviour %s: merge() failed", slot.name)

    def _left(self, pkey: str, ctx) -> None:
        for slot in self.slots:
            if slot.tracker is not None:
                ep = slot.tracker.end(pkey)
                if ep is not None:
                    if ep.active:
                        self._episode_event(slot, "ended", ep, "left", ctx.emit, ctx)
                    else:
                        self._hook_ended(slot, pkey)
            if slot.states is not None:
                slot.states.forget(pkey)
            if slot.inst is not None:
                try:
                    slot.inst.forget(pkey)
                except Exception:
                    log.exception("behaviour %s: forget() failed", slot.name)
        if pkey in self.active:
            self.active = {k: v for k, v in self.active.items() if k != pkey}

    @staticmethod
    def _visible(ctx) -> dict:
        """pkey -> PersonCtx for present people seen this frame (a body with a pose preferred over a face)."""
        out: dict = {}
        present = ctx.present
        for p in ctx.people:
            if p.pkey not in present:
                continue
            cur = out.get(p.pkey)
            if cur is None or (cur.pose is None and p.pose is not None):
                out[p.pkey] = p
        return out

    def _run(self, slot: _Slot, ctx, visible: dict) -> None:
        """One evaluated step. Each person is scored behind their own try: a failure counts as "cannot tell"
        (None) for that person and the others (and the gap pass) still run. The step raises (one budget error)
        only when every person it tried failed, so one person a plugin cannot handle (a face-only view with no
        pose, say) never disables it for everybody."""
        inst = slot.inst
        emit = ctx.emit
        ts = float(ctx.ts)
        ok, failed, first = 0, 0, None
        if slot.kind == "episode":
            tr = slot.tracker
            for pkey, p in visible.items():
                err = None
                try:
                    s = clean_score(inst.score(p, ctx))
                except Exception as e:
                    s, err = None, e
                trans = tr.update(pkey, ts, s)
                cur = tr.get(pkey)
                if cur is not None:
                    cur.who = _who(p)
                    if s is not None and s >= tr.off_thr:
                        try:
                            d = inst.details(p, ctx)
                            if d:
                                cur.info = dict(d)
                        except Exception as e:
                            err = e
                if err is None:
                    ok += 1
                else:
                    failed, first = failed + 1, first or err
                for kind, ep, reason in trans:
                    if not ep.who:
                        ep.who = _who(p)
                    self._episode_event(slot, kind, ep, reason, emit, ctx, p)
            for key in tr.keys():
                if key not in visible:                                  # present but unseen (or gone): a gap
                    for kind, ep, reason in tr.update(key, ts, None):
                        self._episode_event(slot, kind, ep, reason, emit, ctx)
        elif slot.kind == "state":
            st = slot.states
            for pkey, p in visible.items():
                try:
                    c = inst.classify(p, ctx)
                    ok += 1
                except Exception as e:
                    c, failed, first = None, failed + 1, first or e
                ch = st.update(pkey, ts, None if c is None else str(c))
                if ch is not None:
                    pid, pname, pkind = kp.zone_info(ctx, kp.first_zone(p, ctx))
                    self._send(emit, "state_changed", what=slot.name, place=pid, place_name=pname,
                               place_kind=pkind, data={"from": ch[0], "to": ch[1]}, **_who(p))
        else:
            inst.step(ctx, visible)
        if failed:
            if not ok:
                raise first                                             # nobody could be evaluated: one error
            slot.person_errors += failed
            now = time.monotonic()
            if now - slot.last_person_log >= PERSON_ERROR_LOG_S:
                slot.last_person_log = now
                log.warning("behaviour %s failed for %d of %d people this step (%d so far; the others are "
                            "evaluated): %s", slot.name, failed, failed + ok, slot.person_errors, _err_text(first))

    def _cost(self, slot: _Slot, ms: float) -> None:
        slot.ms = ms if slot.ms is None else (1.0 - COST_ALPHA) * slot.ms + COST_ALPHA * ms
        if self.budget_ms <= 0.0:
            return
        if slot.ms > self.budget_ms:
            if slot.k < MAX_DECIMATION:
                slot.k = min(MAX_DECIMATION, slot.k * 2)
                log.info("behaviour %s costs %.2f ms (budget %.2f): now every %d steps", slot.name, slot.ms,
                         self.budget_ms, slot.k)
        elif slot.ms < 0.5 * self.budget_ms and slot.k > 1:
            slot.k = max(1, slot.k // 2)

"""Notifications: the interface every notifier implements and the "notify" thread that delivers them
(docs/EXTENSIONS_SPEC.md §8). Prepared, not implemented: only local notifiers exist (log, dry_run); network ones
(ntfy, discord, telegram, tts) are a future one-file plugin each:

    @NOTIFIERS.register("ntfy")
    class NtfyNotifier(Notifier):
        def send(self, msg):                     # may block; use own timeouts; raise on failure
            token = self.option("token")         # "${NTFY_TOKEN}" in rules.yaml is expanded here, never logged
            ...

    NOTIFIERS["log"]      LogNotifier          log.info("NOTIFY[rule] text")
    NOTIFIERS["dry_run"]  DryRunNotifier       log.info("[dry-run] would send via <target>: text"), keeps last 100
    PlaceholderNotifier                        an unknown / broken type: logs once, sends nothing
    NotifyDispatcher                           thread "notify": submit(target, msg) is O(1) from the bus thread

`target` is a notifier INSTANCE name from rules.yaml `notifiers:` (configure()), or a registered notifier TYPE
name used directly ("log", "toast"). With `dry_run` on (cfg.notify_dry_run, the default) every message goes to the
dry-run notifier instead, labelled with its target; a notifier class may opt out with `bypass_dry_run = True`
(only for purely local ones, such as a GUI toast). A global `notify_max_per_min` limit applies at submit (excess
counted in `rate_limited`). A send that raises emits `notification_failed` on the bus.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Callable

from ..plugins import NOTIFIERS
from ..redact import expand_source, mask_text
from .bus import RateLimitedLog
from .model import Event

log = logging.getLogger("faceengine.events.notify")

DRY_RUN_KEEP = 100


@dataclass
class Message:
    rule: str
    title: str
    text: str
    event: Event
    priority: str = "default"                                   # default | urgent (urgent bypasses quiet hours)
    snapshot: Callable[[], bytes | None] | None = None          # lazy JPEG of the newest frame (annotate)
    target: str = ""                                            # filled by the dispatcher (instance name)


# ---------------------------------------------------------------------------------------------- notifiers
class Notifier:
    """Base class. Registered with `@NOTIFIERS.register("<type>")`, built as `cls(cfg, instance, options)`.

    `options` are the rules.yaml `notifiers.<instance>` mapping minus `type`. Secrets must be written as `${ENV}`;
    read them with `self.option(key)`, which expands them (environment, then cfg.secrets_env). Never log options.
    `send` runs on the notify thread, may block (with its own timeouts) and raises on failure."""

    name: str = ""
    bypass_dry_run: bool = False        # True only for purely local notifiers (delivered even in dry-run mode)

    def __init__(self, cfg, instance: str, options: dict | None = None):
        self.cfg = cfg
        self.instance = instance
        self.options = dict(options or {})

    def option(self, key: str, default: Any = None) -> Any:
        v = self.options.get(key, default)
        if isinstance(v, str) and "${" in v:
            return expand_source(v, getattr(self.cfg, "secrets_env", None))
        return v

    def secret_values(self) -> list[str]:
        """The expanded values behind every `${ENV}` in the options (for scrubbing error text)."""
        return secret_values_of(self.options, getattr(self.cfg, "secrets_env", None))

    def send(self, msg: Message) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.instance!r}>"


_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def secret_values_of(options: dict | None, env_file=None) -> list[str]:
    """Every value an option's `${NAME}` placeholder expands to (each placeholder on its own, and the whole
    expanded option), longest first; nested lists / dicts are searched too. Unresolved placeholders are skipped."""
    found: set[str] = set()

    def walk(v) -> None:
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, str) and "${" in v:
            for m in _PLACEHOLDER.finditer(v):
                val = expand_source(m.group(0), env_file)
                if val and val != m.group(0):
                    found.add(val)
            full = expand_source(v, env_file)
            if full and full != v:
                found.add(full)

    try:
        walk(dict(options or {}))
    except Exception:
        log.exception("could not resolve notifier secrets for scrubbing")
    return sorted(found, key=len, reverse=True)


def scrub(text: str, secrets: list[str] | None = None) -> str:
    """Error text safe to log / emit: each known secret value -> '***', then redact.mask_text (URL userinfo,
    query-string secrets)."""
    s = str(text)
    for v in secrets or ():
        if v:
            s = s.replace(v, "***")
    return mask_text(s)


@NOTIFIERS.register("log")
class LogNotifier(Notifier):
    def send(self, msg: Message) -> None:
        log.info("NOTIFY[%s] %s", msg.rule, msg.text)


@NOTIFIERS.register("dry_run")
class DryRunNotifier(Notifier):
    """Logs what would have been sent and keeps the last DRY_RUN_KEEP messages in `sent` (tests, the GUI)."""

    def __init__(self, cfg, instance: str = "dry_run", options: dict | None = None):
        super().__init__(cfg, instance, options)
        self.sent: deque[Message] = deque(maxlen=DRY_RUN_KEEP)

    def send(self, msg: Message) -> None:
        log.info("[dry-run] would send via %s: %s", msg.target or self.instance, msg.text)
        self.sent.append(msg)


class PlaceholderNotifier(Notifier):
    """Stands in for a notifier type that is not implemented (or failed to construct). The first send logs a
    warning; every send is dropped and counted in `skipped`. It does not raise, so it does not produce a stream of
    notification_failed events."""

    def __init__(self, cfg, instance: str, options: dict | None = None, type_name: str = "?", reason: str = ""):
        super().__init__(cfg, instance, options)
        self.type_name = type_name
        self.reason = reason or f"notifier type '{type_name}' not implemented"
        self.skipped = 0

    def send(self, msg: Message) -> None:
        self.skipped += 1
        if self.skipped == 1:
            log.warning("%s (notifier '%s'; messages to it are dropped)", self.reason, self.instance)


# ---------------------------------------------------------------------------------------------- dispatcher
class NotifyDispatcher(threading.Thread):
    """Thread "notify". `submit` (any thread, O(1), never raises) applies the global per-minute limit and queues
    into a drop-oldest deque(notify_queue); the thread resolves the target and calls `send`, each in its own
    try/except. Counters: submitted, sent, failed, dropped, rate_limited, unknown.

    `emit` is bus.emit (for notification_failed); None in tests is allowed."""

    def __init__(self, cfg, emit: Callable[..., None] | None = None, clock: Callable[[], float] = time.monotonic,
                 notifiers: dict[str, Notifier] | None = None):
        super().__init__(name="notify", daemon=True)
        self.cfg = cfg
        self.emit = emit
        self.clock = clock
        self.dry_run = bool(getattr(cfg, "notify_dry_run", True))
        self.max_per_min = int(getattr(cfg, "notify_max_per_min", 10))
        self.maxlen = max(1, int(getattr(cfg, "notify_queue", 64)))
        self.dry = DryRunNotifier(cfg, "dry_run")
        self.submitted = self.sent = self.failed = self.dropped = self.rate_limited = self.unknown = 0
        self._q: deque[tuple[str, Message]] = deque()
        self._qlock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._closed = False
        self._window: deque[float] = deque()
        self._lock = threading.Lock()           # instances
        self._instances: dict[str, Notifier] = {}
        self._auto: dict[str, Notifier] = {}    # type names used directly as targets
        self._warned: set[str] = set()
        self._errlog = RateLimitedLog(log)
        self._step_lock = threading.Lock()
        self._drain_s = 1.0
        if notifiers:
            self._instances.update(notifiers)

    # ------------------------------------------------------------------ configuration
    def configure(self, specs: dict | None) -> list[str]:
        """Build notifier instances from rules.yaml `notifiers:` ({instance: {type, ...options}}; `type` defaults
        to the instance name). Unknown types become PlaceholderNotifier, a constructor error too (with the error).
        Replaces the previous instances (closing them). Returns error / warning strings; never raises."""
        errors: list[str] = []
        built: dict[str, Notifier] = {}
        for inst, spec in dict(specs or {}).items():
            inst = str(inst)
            if spec is None:
                spec = {}
            if not isinstance(spec, dict):
                errors.append(f"notifier '{inst}': expected a mapping with a 'type'")
                continue
            opts = {k: v for k, v in spec.items() if k != "type"}
            tname = str(spec.get("type") or inst)
            built[inst] = self._build(tname, inst, opts, errors)
        with self._lock:
            old, self._instances = self._instances, built
        for n in old.values():
            if n not in built.values():
                self._close(n)
        return errors

    def _build(self, tname: str, inst: str, opts: dict, errors: list[str]) -> Notifier:
        if tname not in NOTIFIERS:
            errors.append(f"notifier '{inst}': type '{tname}' not implemented")
            return PlaceholderNotifier(self.cfg, inst, opts, type_name=tname)
        try:
            return NOTIFIERS.get(tname)(self.cfg, inst, opts)
        except Exception as e:
            err = scrub(f"{type(e).__name__}: {e}", secret_values_of(opts, getattr(self.cfg, "secrets_env", None)))
            reason = f"notifier '{inst}' ({tname}) could not be set up: {err}"
            errors.append(reason)
            log.warning("%s", reason)
            return PlaceholderNotifier(self.cfg, inst, opts, type_name=tname, reason=reason)

    def has_target(self, target: str) -> bool:
        """True when `target` names a configured instance or a registered notifier type."""
        with self._lock:
            if target in self._instances:
                return True
        return target in NOTIFIERS

    def targets(self) -> list[str]:
        with self._lock:
            return list(self._instances)

    def resolve(self, target: str) -> Notifier | None:
        """The notifier for a target name: a configured instance, else a lazily built instance of the registered
        type of that name, else None."""
        with self._lock:
            n = self._instances.get(target) or self._auto.get(target)
            if n is not None:
                return n
            if target not in NOTIFIERS:
                return None
            errs: list[str] = []
            n = self._build(target, target, {}, errs)
            self._auto[target] = n
            return n

    def set_dry_run(self, on: bool) -> None:
        self.dry_run = bool(on)
        log.info("notifications: dry-run %s", "on" if self.dry_run else "off")

    # ------------------------------------------------------------------ producer
    def _allow(self) -> bool:
        if self.max_per_min <= 0:
            return True
        now = self.clock()
        w = self._window
        while w and now - w[0] >= 60.0:
            w.popleft()
        if len(w) >= self.max_per_min:
            return False
        w.append(now)
        return True

    def submit(self, target: str, msg: Message) -> bool:
        """Queue `msg` for `target`. False when it was rate-limited or the dispatcher is closed."""
        try:
            with self._qlock:
                if self._closed:
                    self.dropped += 1
                    return False
                if not self._allow():
                    self.rate_limited += 1
                    limited = True
                else:
                    limited = False
                    self.submitted += 1
                    if len(self._q) >= self.maxlen:
                        self._q.popleft()
                        self.dropped += 1
                    self._q.append((str(target), replace(msg, target=str(target))))
            if limited:
                self._errlog.warning("rate", "notification rate limit (%d/min) reached; %d dropped so far",
                                     self.max_per_min, self.rate_limited)
                return False
            self._wake.set()
            return True
        except Exception:
            self._errlog.exception("submit", "notification submit failed")
            return False

    @property
    def qsize(self) -> int:
        return len(self._q)

    # ------------------------------------------------------------------ delivery (synchronous core)
    def deliver(self, target: str, msg: Message) -> bool:
        """Send one message now (on the calling thread). True on success."""
        n = self.resolve(target)
        if n is None and target not in self._warned:
            self._warned.add(target)
            log.warning("unknown notifier '%s' (not in rules.yaml notifiers: and not a notifier type)", target)
        if self.dry_run and not (n is not None and getattr(n, "bypass_dry_run", False)):
            n = self.dry
        if n is None:
            self.unknown += 1
            self._failed_event(target, msg, "unknown notifier")
            return False
        try:
            n.send(msg)
        except Exception as e:
            self.failed += 1
            try:
                secrets = n.secret_values()
            except Exception:
                secrets = []
            err = scrub(f"{type(e).__name__}: {e}", secrets)[:200]
            # no traceback: it would repeat the unscrubbed exception text (a token in a URL path, a header)
            self._errlog.warning(f"send:{target}", "notification via %s failed (rule %s): %s", target, msg.rule, err)
            self._failed_event(target, msg, err)
            return False
        self.sent += 1
        return True

    def _failed_event(self, target: str, msg: Message, error: str) -> None:
        if self.emit is None:
            return
        try:
            self.emit("notification_failed", level="warn", data={"rule": msg.rule, "target": target, "error": error})
        except Exception:
            self._errlog.exception("emit", "could not emit notification_failed")

    def step(self) -> bool:
        """Deliver the oldest queued message. False when the queue was empty."""
        with self._step_lock:
            with self._qlock:
                if not self._q:
                    self._wake.clear()
                    return False
                target, msg = self._q.popleft()
            self.deliver(target, msg)
            return True

    def pump(self) -> int:
        n = 0
        while self.step():
            n += 1
        return n

    # ------------------------------------------------------------------ thread
    def run(self) -> None:                      # noqa: D401 (threading.Thread API)
        while not self._stopping.is_set():
            try:
                self._wake.wait(0.5)
                if self._stopping.is_set():
                    break
                while not self._stopping.is_set() and self.step():
                    pass
            except Exception:
                self._errlog.exception("loop", "notify loop error")
                time.sleep(0.05)
        self._shutdown()

    def _shutdown(self) -> None:
        if self._closed:
            return
        deadline = time.monotonic() + max(0.0, self._drain_s)
        try:
            while time.monotonic() < deadline and self.step():
                pass
        except Exception:
            self._errlog.exception("drain", "notify drain error")
        with self._qlock:
            self._closed = True
            left = len(self._q)
            self._q.clear()
        if left:
            self.dropped += left
            log.warning("notify stopped with %d undelivered notifications", left)
        with self._lock:
            all_n = list(self._instances.values()) + list(self._auto.values())
        for n in all_n + [self.dry]:
            self._close(n)

    @staticmethod
    def _close(n: Notifier) -> None:
        try:
            n.close()
        except Exception:
            log.exception("closing notifier %r failed", n)

    def stop(self, drain_s: float = 1.0) -> None:
        """Deliver what is queued (at most `drain_s`), close the notifiers; join. Safe without start()."""
        self._drain_s = drain_s
        self._stopping.set()
        self._wake.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(max(0.0, drain_s) + 2.0)
            if self.is_alive():
                log.warning("notify thread did not stop in time (a notifier is blocking)")
        elif not self.is_alive():
            self._shutdown()

    def stats(self) -> dict:
        return {"queued": len(self._q), "submitted": self.submitted, "sent": self.sent, "failed": self.failed,
                "dropped": self.dropped, "rate_limited": self.rate_limited, "unknown": self.unknown,
                "dry_run": self.dry_run}

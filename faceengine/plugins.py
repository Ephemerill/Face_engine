"""Plugin primitives: named registries, per-plugin error budgets, drop-in loading and parameter resolution.

    SINKS, NOTIFIERS, ANALYSERS, BEHAVIOURS, METRICS     the registries (filled by @X.register("name"))
    Registry.select("all,-fridge_raid")                  config-style selection, never raises
    resolve_params(cls, cfg)                             built-in params -> Config fields; drop-ins: defaults + opts
    load_user_plugins(folder)                            imports <folder>/*.py, one bad file never stops the rest
    ErrorBudget(name, max_errors).call(fn, ...)          a plugin that keeps raising is disabled, not the thread

Stdlib only (plus config.py), so it can be imported anywhere without pulling in cv2 or the engine.
"""
from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Generic, TypeVar

from .redact import mask_text

log = logging.getLogger("faceengine.plugins")

T = TypeVar("T")


class Registry(Generic[T]):
    """Name -> plugin class (or, for METRICS, a declarative instance). Registration order is kept."""

    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, T] = {}
        self._warned: set[str] = set()

    def register(self, name: str) -> Callable[[T], T]:
        """Decorator: `@BEHAVIOURS.register("phone_use") class PhoneUse(...)`. Sets `.name` (when the object allows
        it). A duplicate name raises ValueError; registering the very same object again is a no-op."""
        if not name or not isinstance(name, str):
            raise ValueError(f"{self.kind}: a plugin name must be a non-empty string")

        def deco(obj: T) -> T:
            cur = self._items.get(name)
            if cur is not None and cur is not obj:
                raise ValueError(f"duplicate {self.kind} name '{name}' ({_describe(cur)} and {_describe(obj)})")
            if getattr(obj, "name", None) != name:
                try:
                    setattr(obj, "name", name)
                except (AttributeError, TypeError):      # a frozen dataclass instance keeps its own name
                    pass
            self._items[name] = obj
            return obj

        return deco

    def unregister(self, name: str) -> None:
        self._items.pop(name, None)

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} '{name}' (known: {', '.join(self._items) or 'none'})") from None

    def names(self) -> list[str]:
        return list(self._items)

    def items(self) -> list[tuple[str, T]]:
        return list(self._items.items())

    def __contains__(self, name) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def select(self, spec: str) -> list[T]:
        """ "a,b" | "all" | "all,-x,-y" (also "a,b,-b"; "" or "none" = nothing). Terms apply left to right; the
        result keeps registration order for "all" and the spec order otherwise. Unknown names are warned about
        once and skipped; this never raises."""
        chosen: list[str] = []
        for term in str(spec or "").split(","):
            term = term.strip()
            if not term or term.lower() == "none":
                continue
            if term.lower() == "all":
                chosen += [n for n in self._items if n not in chosen]
                continue
            neg = term.startswith("-")
            name = term[1:].strip() if neg else term
            if name not in self._items:
                if name not in self._warned:
                    self._warned.add(name)
                    log.warning("unknown %s '%s' in '%s' (known: %s)", self.kind, name, spec,
                                ", ".join(self._items) or "none")
                continue
            if neg:
                chosen = [n for n in chosen if n != name]
            elif name not in chosen:
                chosen.append(name)
        return [self._items[n] for n in chosen]


def _describe(obj) -> str:
    mod = getattr(obj, "__module__", "?")
    qn = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{mod}.{qn}"


SINKS: Registry = Registry("sink")
NOTIFIERS: Registry = Registry("notifier")
ANALYSERS: Registry = Registry("analyser")
BEHAVIOURS: Registry = Registry("behaviour")
METRICS: Registry = Registry("metric")


# ---------------------------------------------------------------------------------------------- parameters
def coerce(value, like):
    """`value` converted to the type of `like` with the same rules as Config.set (bool, int, float, else str)."""
    if isinstance(like, bool):
        return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(like, int):
        return int(value)
    if isinstance(like, float):
        return float(value)
    return value if like is None else str(value)


def parse_opts(spec: str) -> dict[str, dict[str, str]]:
    """ "fridge_raid.min_s=30;fridge_raid.after_hour=23" -> {"fridge_raid": {"min_s": "30", "after_hour": "23"}}.
    Malformed entries are warned about and skipped."""
    out: dict[str, dict[str, str]] = {}
    for part in str(spec or "").replace("\n", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        key, eq, val = part.partition("=")
        plugin, dot, local = key.strip().partition(".")
        if not eq or not dot or not plugin.strip() or not local.strip():
            log.warning("plugin_opts: ignoring '%s' (expected plugin.key=value)", part)
            continue
        out.setdefault(plugin.strip(), {})[local.strip()] = val.strip()
    return out


def resolve_params(cls, cfg) -> SimpleNamespace:
    """The parameter namespace a plugin is constructed with.

    Built-ins declare `params = {local: config_field}` and read `getattr(cfg, field)`; a field that does not exist
    raises AttributeError (the caller disables the plugin and logs it). Drop-ins declare `defaults = {local: value}`,
    overridden by `cfg.plugin_opts` entries for `cls.name`, each coerced to its default's type (a value that does
    not convert keeps the default, with a warning). Unknown option keys are warned about and ignored."""
    name = getattr(cls, "name", "") or getattr(cls, "__name__", "?")
    ns: dict[str, Any] = {}
    for local, fld in dict(getattr(cls, "params", None) or {}).items():
        if not hasattr(cfg, fld):
            raise AttributeError(f"{name}: parameter '{local}' maps to unknown config field '{fld}'")
        ns[local] = getattr(cfg, fld)
    defaults = dict(getattr(cls, "defaults", None) or {})
    for local, val in defaults.items():
        ns.setdefault(local, val)
    opts = parse_opts(getattr(cfg, "plugin_opts", "")).get(name, {})
    for local, raw in opts.items():
        if local not in defaults:
            log.warning("plugin_opts: %s has no option '%s' (known: %s)", name, local, ", ".join(defaults) or "none")
            continue
        try:
            ns[local] = coerce(raw, defaults[local])
        except (TypeError, ValueError):
            log.warning("plugin_opts: %s.%s=%r is not a valid %s; keeping %r", name, local, raw,
                        type(defaults[local]).__name__, defaults[local])
    return SimpleNamespace(**ns)


# ---------------------------------------------------------------------------------------------- drop-ins
def load_user_plugins(folder) -> list[str]:
    """Import every `<folder>/*.py` not starting with "_" as module `fe_user.<stem>` (so its decorators register
    it). Each file is isolated: an error (any exception, SystemExit included) becomes a string in the returned list,
    whatever the file registered before failing is unregistered again, and the rest still load. A file already
    loaded from the same path is not imported again (so repeated calls do not duplicate registrations). A missing
    folder is not an error. Never raises (only KeyboardInterrupt propagates, after the rollback)."""
    errors: list[str] = []
    try:
        d = Path(folder) if folder else None
        if d is None or not d.is_dir():
            return errors
        files = sorted(p for p in d.glob("*.py") if not p.name.startswith("_"))
    except Exception as e:                      # an unreadable folder must not stop the pipeline
        return [f"{folder}: {type(e).__name__}: {e}"]
    for p in files:
        mod_name = f"fe_user.{p.stem}"
        snapshot: dict[int, set[str]] | None = None
        try:
            prev = sys.modules.get(mod_name)
            if prev is not None and Path(getattr(prev, "__file__", "") or "").resolve() == p.resolve():
                continue
            spec = importlib.util.spec_from_file_location(mod_name, p)
            if spec is None or spec.loader is None:
                errors.append(f"{p.name}: cannot be imported")
                continue
            mod = importlib.util.module_from_spec(spec)
            snapshot = {id(r): set(r.names()) for r in _ALL_REGISTRIES}
            sys.modules[mod_name] = mod          # dataclasses and pickling look the module up here
            spec.loader.exec_module(mod)
            log.info("loaded plugin file %s", p.name)
        except KeyboardInterrupt:
            _rollback(mod_name, snapshot)
            raise
        except BaseException as e:               # SystemExit from a drop-in (sys.exit, argparse) must not escape
            _rollback(mod_name, snapshot)
            msg = f"{p.name}: {type(e).__name__}: {e}"
            log.warning("plugin file skipped: %s", msg)
            errors.append(msg)
    return errors


_ALL_REGISTRIES: tuple[Registry, ...] = (SINKS, NOTIFIERS, ANALYSERS, BEHAVIOURS, METRICS)


def _rollback(mod_name: str, snapshot: dict[int, set[str]] | None) -> None:
    """Undo a half-imported drop-in: drop the names it registered before failing and forget the module, so a
    skipped file leaves nothing selectable and a later call retries it cleanly."""
    sys.modules.pop(mod_name, None)
    if snapshot is None:
        return
    for r in _ALL_REGISTRIES:
        before = snapshot.get(id(r), set())
        for n in r.names():
            if n not in before:
                r.unregister(n)


# ---------------------------------------------------------------------------------------------- error budget
class ErrorBudget:
    """Wraps every call into one plugin. An exception is logged (with traceback for the first 3, then at most once
    a minute) and the call returns None. After `max_errors` CONSECUTIVE failures the plugin is disabled: `call`
    returns None without calling, and `on_disable` runs once. A success resets the consecutive count.

    `on_disable` may take (), (name) or (name, exc)."""

    def __init__(self, name: str, max_errors: int, on_disable: Callable[..., Any] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.name = name
        self.max_errors = max(1, int(max_errors))
        self.on_disable = on_disable
        self.clock = clock
        self.errors = 0               # consecutive failures
        self.total = 0                # all failures since construction
        self.calls = 0
        self.disabled = False
        self.last_error = ""
        self._last_log = -1e18

    def call(self, fn: Callable[..., Any], *a, **kw):
        if self.disabled:
            return None
        self.calls += 1
        try:
            r = fn(*a, **kw)
        except Exception as e:
            self._failed(e)
            return None
        self.errors = 0
        return r

    def _failed(self, e: Exception) -> None:
        self.errors += 1
        self.total += 1
        # masked before it is cut, so a cut-off secret cannot slip through (last_error reaches events / the GUI);
        # the traceback below goes through the log's RedactingFormatter, which masks it the same way
        self.last_error = mask_text(f"{type(e).__name__}: {e}")[:300]
        now = self.clock()
        if self.total <= 3 or now - self._last_log >= 60.0:
            self._last_log = now
            log.error("plugin %s failed (%d in a row, %d total): %s", self.name, self.errors, self.total,
                      self.last_error, exc_info=e)
        if self.errors >= self.max_errors:
            self.disabled = True
            log.error("plugin %s disabled after %d consecutive errors (last: %s)", self.name, self.errors,
                      self.last_error)
            if self.on_disable is not None:
                try:
                    _call_flexible(self.on_disable, self.name, e)
                except Exception:
                    log.exception("on_disable callback for %s failed", self.name)

    def reset(self) -> None:
        """Re-enable (for example after the user fixed the plugin)."""
        self.errors, self.disabled = 0, False


def _call_flexible(fn: Callable[..., Any], *args):
    """Call fn with as many leading positional args as it accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args)
    ps = list(sig.parameters.values())
    if any(p.kind is p.VAR_POSITIONAL for p in ps):
        return fn(*args)
    n = sum(1 for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))
    return fn(*args[:n])

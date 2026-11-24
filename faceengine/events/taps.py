"""Identity taps: events from the identity layer without editing identity.py or clustering.py.

    untap = install_taps(engine, bus, feed)     # ... untap() restores everything

Three instance attributes are rebound (docs/EXTENSIONS_SPEC.md §4.6):

    ids._event             shadows IdentityManager._event for every `self._event(...)` in identity.py and for
                           engine.ids._event; the original still runs exactly once (log line + ids.events deque)
    clusterer.on_event     the Clusterer holds the old bound method (engine.py passes it positionally)
    ids.identity_removed   catches the Clusterer automerge (the engine lambda resolves it at call time), the GUI
                           merge / delete and identity.py's own `self.identity_removed(...)`

Emitted: identity_note (every text, level debug), person_promoted ("New person found: <name> (<k> faces)"),
identity_merged (+ feed.post_alias("id:<src>", "id:<dst>")) and identity_removed. A tap may run under
`ids.lock`: it only formats and calls bus.emit (O(1), put_nowait). A failing emit is logged at most once per
10 s and never reaches the identity code.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Callable

log = logging.getLogger("faceengine.taps")

_PROMOTED = re.compile(r"New person found: (.+) \((\d+) faces\)")
_LOG_EVERY_S = 10.0
_last_log = [-1e18]
_log_lock = threading.Lock()


def _safe(fn: Callable[..., Any], *a) -> None:
    try:
        fn(*a)
    except Exception:
        now = time.monotonic()
        with _log_lock:
            due = now - _last_log[0] >= _LOG_EVERY_S
            if due:
                _last_log[0] = now
        if due:
            log.exception("identity tap failed")


def install_taps(engine, bus, feed=None) -> Callable[[], None]:
    """Tap engine.ids / engine.clusterer / engine.gallery into `bus` (anything with emit(type, **fields)).
    `feed` (a FrameFeed, optional) receives merges as aliases. Returns untap()."""
    ids, cl, g = engine.ids, getattr(engine, "clusterer", None), getattr(engine, "gallery", None)
    orig_event = ids._event                          # bound method (the class function)
    orig_removed = ids.identity_removed
    orig_cl_event = getattr(cl, "on_event", None) if cl is not None else None   # == orig_event today

    def emit_text(msg: str) -> None:
        text = str(msg)
        bus.emit("identity_note", level="debug", data={"text": text})
        m = _PROMOTED.match(text)
        if m:
            name, k = m.group(1), int(m.group(2))
            names = getattr(g, "names", None) or {}
            ident = next((i for i, n in list(names.items()) if n == name), None)
            bus.emit("person_promoted", identity=ident, name=name, unnamed=True,
                     subject=f"id:{ident}" if ident is not None else None, data={"faces": k})

    def on_text(msg: str):
        orig_event(msg)                              # exactly once: log line + ids.events (GUI toasts, HUD)
        _safe(emit_text, msg)

    def on_cl_text(msg: str):                        # only when the Clusterer had its own callback
        orig_cl_event(msg)
        _safe(emit_text, msg)

    def emit_removed(ident, into) -> None:
        if into is not None:
            bus.emit("identity_merged", identity=into, subject=f"id:{into}", data={"src": ident, "dst": into})
            if feed is not None:
                feed.post_alias(f"id:{ident}", f"id:{into}")
        else:
            bus.emit("identity_removed", identity=ident, subject=f"id:{ident}")

    def on_removed(ident, into=None):
        r = orig_removed(ident, into=into)
        _safe(emit_removed, ident, into)
        return r

    try:                                             # an earlier tap's instance attributes are restored, not deleted
        inst = {a for a in ("_event", "identity_removed") if a in vars(ids)}
    except TypeError:
        inst = set()
    ids._event = on_text
    ids.identity_removed = on_removed
    cl_tap = None
    if cl is not None:
        cl_tap = on_text if (orig_cl_event is None or orig_cl_event == orig_event) else on_cl_text
        cl.on_event = cl_tap
    done = [False]

    def untap() -> None:
        if done[0]:
            return
        done[0] = True
        for attr, tap, orig in (("_event", on_text, orig_event), ("identity_removed", on_removed, orig_removed)):
            try:
                if getattr(ids, attr, None) is not tap:
                    continue                         # re-tapped by someone else since: leave theirs
                if attr in inst:
                    setattr(ids, attr, orig)
                else:
                    delattr(ids, attr)               # the class method shows through again
            except Exception:
                log.exception("untap %s failed", attr)
        if cl is not None:
            try:
                if getattr(cl, "on_event", None) is cl_tap:
                    cl.on_event = orig_cl_event
            except Exception:
                log.exception("untap clusterer.on_event failed")

    return untap

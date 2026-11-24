"""PresenceTracker: who is in view, keyed by the stable presence key (ANALYSERS "presence", order 10).

    person_entered_view   a pkey seen in >= presence_enter_n samples spanning >= presence_enter_s of source time
    unknown_appeared      after the enter of an anon / unnamed pkey not announced before in this run
    person_left_view      no sample for > presence_leave_s of SOURCE time (reason timeout), or a flush:
                          source_changed (cut), source_lost (live source silent for presence_stall_flush_s of
                          wall time), shutdown
    identity_changed      a view key's pkey changed A -> B and B held for identity_settle_s (frozen while the
                          view is in contact or its face is not its own): reason promoted | recognised | hidden |
                          corrected; or the same pkey's label changed: reason renamed

`View.key` is not stable (relinks, face-to-body re-attach, swaps), so the state is keyed by pkey and a per-gen
map vkey -> pkey only serves to see identity changes. While a change is settling, the view's samples (and its
PersonCtx pkey) stay with A, so A neither leaves nor does B enter; once it settles A's state moves to B and
(A, B) goes into ctx.renames, so zones and behaviours transfer theirs. A change on a pkey that was never
confirmed (recognised within the first samples) is applied at once and silently. A view key whose A is still
shown as itself by another view of the same step (identity.py moved the name to another track) is not a
change of A: that key alone follows B, which enters as a pkey of its own (a swap - the other view was mapped
to B - is still a change).

The `wall` given to tick() is the feed's jump-free clock (its last step's wall + monotonic time since), so a
system clock step neither flushes a live source nor suppresses the stall flush.

Source time is used throughout, so a paused video never produces leaves. (docs/EXTENSIONS_SPEC.md §9.3)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ..plugins import ANALYSERS
from .context import Analyser, FrameCtx, PersonCtx

log = logging.getLogger("faceengine.presence")


@dataclass
class _P:
    pkey: str
    first_ts: float
    last_ts: float
    hits: int
    confirmed: bool
    ctx: PersonCtx | None
    name: str | None                     # label snapshot (None: unknown, set silently by the next sample)
    identity: int | None
    unnamed: bool
    step: int = -1                       # the step of the last sample (two views of one pkey count once)


@dataclass
class _V:
    """One view key of the current gen: the pkey its samples are credited to, and a pending change."""
    pkey: str
    last_ts: float
    cand: str | None = None              # the pkey the view shows, while it settles
    since: float | None = None           # source ts the candidate started holding (None: frozen by contact)
    meta: dict = field(default_factory=dict)


def _is_anon(pkey: str) -> bool:
    return pkey.startswith("anon:")


@ANALYSERS.register("presence")
class PresenceTracker(Analyser):
    order = 10

    def __init__(self, cfg, services=None):
        super().__init__(cfg, services)
        self.enter_n = max(1, int(cfg.presence_enter_n))
        self.enter_s = float(cfg.presence_enter_s)
        floor = float(getattr(cfg, "subject_grace", 0.0)) + 0.5
        self.leave_s = float(cfg.presence_leave_s)
        if self.leave_s < floor:
            log.warning("presence_leave_s %.2f is below subject_grace + 0.5; using %.2f", self.leave_s, floor)
            self.leave_s = floor
        self.settle_s = float(cfg.identity_settle_s)
        self.stall_flush_s = float(cfg.presence_stall_flush_s)
        self.ps: dict[str, _P] = {}
        self.vmap: dict[int, _V] = {}
        self.announced: set[str] = set()    # unknown_appeared already emitted (this run)
        self._raw: dict[int, str] = {}       # this step: vkey -> the pkey its view shows
        self._mapped: dict[int, str] = {}    # this step: vkey -> the pkey it was mapped to before the step
        self._step = 0
        self._last_ctx: FrameCtx | None = None
        self._last_wall: float | None = None

    # ------------------------------------------------------------------ the step
    def process(self, ctx: FrameCtx) -> None:
        self._step += 1
        ts = ctx.ts
        self._last_ctx, self._last_wall = ctx, ctx.wall
        aliases = list(ctx.renames)                       # feed.post_alias merges
        ctx.renames.clear()
        for old, new in aliases:
            if self._alias(old, new):
                ctx.renames.append((old, new))
        # this step's raw pkeys and (pre-step) mapped pkeys per view key, before _resolve rewrites p.pkey
        self._raw = {p.vkey: p.pkey for p in ctx.people}
        self._mapped = {k: (self.vmap[k].pkey if k in self.vmap else r) for k, r in self._raw.items()}
        for p in ctx.people:
            self._resolve(p, ctx)
        for p in ctx.people:
            self._sample(p, ctx)
        for pkey, st in list(self.ps.items()):
            if ts - st.last_ts > self.leave_s:
                del self.ps[pkey]
                if st.confirmed:
                    self._left(st, "timeout", ctx.emit)
                    ctx.left.append((pkey, st.ctx))
        for k, v in list(self.vmap.items()):              # bound the map: view keys long gone
            if ts - v.last_ts > self.leave_s + self.settle_s:
                del self.vmap[k]
        ctx.present = {k for k, st in self.ps.items() if st.confirmed}

    def _resolve(self, p: PersonCtx, ctx: FrameCtx) -> None:
        """Map the view's pkey through its view key: credit a settling change to the old pkey, settle it."""
        raw, ts = p.pkey, ctx.ts
        v = self.vmap.get(p.vkey)
        if v is None:
            self.vmap[p.vkey] = _V(raw, ts)
            return
        v.last_ts = ts
        if raw == v.pkey:
            v.cand = v.since = None
            return
        if self._shown_elsewhere(v.pkey, raw, p.vkey):
            # A is still shown as itself by another view (the name moved to another track): this view now
            # shows somebody else. Not a change of A: only this key follows, B is a pkey of its own.
            v.pkey, v.cand, v.since = raw, None, None
            return
        cur = self.ps.get(v.pkey)
        if cur is None or not cur.confirmed:
            # never announced (or already gone): follow the label at once, carrying the early samples
            if cur is not None:
                self._move(v.pkey, raw)
            self._repoint(v.pkey, raw, live=True)
            v.pkey, v.cand, v.since = raw, None, None
            return
        frozen = p.contact or not p.face_own
        if v.cand != raw:
            v.cand, v.since = raw, (None if frozen else ts)
        elif frozen:
            v.since = None                                # frozen; restarts once the contact is over
        elif v.since is None:
            v.since = ts
        if v.since is not None and ts - v.since >= self.settle_s:
            self._change(v, raw, p, ctx)
            return
        # still settling: this sample belongs to the old pkey
        p.tags["pending_pkey"] = raw
        p.pkey, p.identity, p.name, p.unnamed = cur.pkey, cur.identity, cur.name or p.name, cur.unnamed

    def _sample(self, p: PersonCtx, ctx: FrameCtx) -> None:
        ts = ctx.ts
        st = self.ps.get(p.pkey)
        if st is None:
            st = self.ps[p.pkey] = _P(p.pkey, ts, ts, 0, False, p, p.name, p.identity, p.unnamed)
        if st.step == self._step:                         # a second view of the same pkey this step
            return
        st.step = self._step
        st.hits += 1
        st.last_ts = max(st.last_ts, ts)
        st.ctx = p
        if st.confirmed and st.name and p.name and p.name != st.name and "pending_pkey" not in p.tags:
            old = st.name
            st.name, st.identity, st.unnamed = p.name, p.identity, p.unnamed
            ctx.emit("identity_changed", subject=p.pkey, identity=p.identity, name=p.name, unnamed=p.unnamed,
                     data={"from": p.pkey, "from_name": old, "reason": "renamed"})
        elif "pending_pkey" not in p.tags:
            st.name, st.identity, st.unnamed = p.name, p.identity, p.unnamed
        if not st.confirmed and st.hits >= self.enter_n and st.last_ts - st.first_ts >= self.enter_s:
            st.confirmed = True
            ctx.entered.append(st.pkey)
            ctx.emit("person_entered_view", subject=st.pkey, identity=st.identity, name=st.name,
                     unnamed=st.unnamed, data={"view_key": p.vkey, "kind": p.kind})
            if (_is_anon(st.pkey) or st.unnamed) and st.pkey not in self.announced:
                self.announced.add(st.pkey)
                ctx.emit("unknown_appeared", subject=st.pkey, identity=st.identity, name=st.name,
                         unnamed=st.unnamed, data={"stable": bool(st.unnamed and st.identity is not None),
                                                   "detail": str(getattr(p.view, "detail", "") or "")})

    # ------------------------------------------------------------------ identity changes
    @staticmethod
    def _reason(a: str, b: str, b_unnamed: bool) -> str:
        if _is_anon(a) and not _is_anon(b):
            return "promoted" if b_unnamed else "recognised"
        if not _is_anon(a) and _is_anon(b):
            return "hidden"
        return "corrected"

    def _change(self, v: _V, b: str, p: PersonCtx, ctx: FrameCtx) -> None:
        """The view's pkey settled from v.pkey (A) to b (B): move (or, B being present, exchange) the states."""
        a = v.pkey
        st_a = self.ps.pop(a)
        a_name, a_ident, a_unnamed = st_a.name, st_a.identity, st_a.unnamed
        reason = self._reason(a, b, p.unnamed)
        st_b = self.ps.pop(b, None)
        st_a.pkey, st_a.name, st_a.identity, st_a.unnamed = b, p.name, p.identity, p.unnamed
        self.ps[b] = st_a
        v.pkey, v.cand, v.since = b, None, None
        if a in self.announced:
            self.announced.add(b)
        if st_b is None:
            ctx.renames.append((a, b))
            ctx.emit("identity_changed", subject=b, identity=p.identity, name=p.name, unnamed=p.unnamed,
                     data={"from": a, "from_name": a_name, "reason": reason})
            self._repoint(a, b, live=True)
            return
        # swap: B was present through another view; it takes A's state and A takes B's
        st_b.pkey = a
        st_b.name, st_b.identity, st_b.unnamed = a_name, a_ident, a_unnamed
        self.ps[a] = st_b
        ctx.renames.extend([(a, b), (b, a)])
        ctx.emit("identity_changed", subject=b, identity=p.identity, name=p.name, unnamed=p.unnamed,
                 data={"from": a, "from_name": a_name, "reason": reason, "swap": True})
        for k, w in self.vmap.items():                    # the partner view: already settled by the exchange
            if w is not v and w.pkey == b:
                if w.cand == a:
                    w.pkey, w.cand, w.since = a, None, None
                    for q in ctx.people:                  # resolved earlier this step: credited to B
                        if q.vkey == k and q.tags.pop("pending_pkey", None) is not None:
                            vw = q.view
                            q.pkey, q.identity = a, getattr(vw, "identity", a_ident)
                            q.name = str(getattr(vw, "label", a_name) or "")
                            q.unnamed = bool(getattr(vw, "unnamed", a_unnamed))
                    ctx.emit("identity_changed", subject=a, identity=a_ident, name=a_name, unnamed=a_unnamed,
                             data={"from": b, "from_name": p.name, "reason": self._reason(b, a, a_unnamed),
                                   "swap": True})
                else:
                    w.cand = w.since = None

    def _move(self, old: str, new: str) -> None:
        """old's state continues as new (merged into new's when both exist)."""
        st = self.ps.pop(old, None)
        if st is None:
            return
        cur = self.ps.get(new)
        if cur is None:
            st.pkey = new
            st.name = None                                # the next sample sets the new label silently
            self.ps[new] = st
        else:
            cur.first_ts = min(cur.first_ts, st.first_ts)
            cur.last_ts = max(cur.last_ts, st.last_ts)
            cur.hits += st.hits
            if st.confirmed and not cur.confirmed:
                cur.confirmed = True
        if old in self.announced:
            self.announced.add(new)

    def _shown_elsewhere(self, a: str, b: str, vkey: int) -> bool:
        """Another view of this step shows `a` itself, and is not the partner of an a <-> b exchange (a swap:
        that view was mapped to b)."""
        for k, r in self._raw.items():
            if k != vkey and r == a and self._mapped.get(k) != b:
                return True
        return False

    def _repoint(self, old: str, new: str, live: bool = False) -> None:
        """Every view key mapped to (or settling towards) `old` now means `new`. live: except the view keys
        that show `old` itself in this step (they really are `old`)."""
        for k, w in self.vmap.items():
            if live and self._raw.get(k) == old:
                continue
            if w.pkey == old:
                w.pkey = new
            if w.cand == old:
                w.cand = new
            if w.cand == w.pkey:
                w.cand = w.since = None

    def _alias(self, old: str, new: str) -> bool:
        """feed.post_alias (a merge id:7 -> id:3): merge the states, first_ts = min. False: nobody to move."""
        if old == new or (old not in self.ps and new not in self.ps):
            self._repoint(old, new)
            return False
        self._move(old, new)
        self._repoint(old, new)
        return True

    # ------------------------------------------------------------------ flushes
    def _left(self, st: _P, reason: str, emit, **fields) -> None:
        emit("person_left_view", subject=st.pkey, identity=st.identity, name=st.name, unnamed=st.unnamed,
             duration=max(0.0, st.last_ts - st.first_ts), data={"reason": reason}, **fields)

    def _flush(self, reason: str, ctx: FrameCtx | None, **fields) -> None:
        prev = self._last_ctx
        emit = prev.emit if prev is not None else (ctx.emit if ctx is not None else None)
        if emit is not None:
            for st in self.ps.values():
                if st.confirmed:
                    self._left(st, reason, emit, **fields)
        self.ps.clear()
        self.vmap.clear()

    def on_cut(self, kind: str, ctx: FrameCtx | None) -> None:
        if kind == "source":
            self._flush("source_changed", ctx)
        else:                                             # "gen": a seek / reset: view keys start over
            self.vmap.clear()

    def tick(self, wall: float, live: bool) -> None:
        if not live or not self.ps or self._last_wall is None:
            return
        if wall - self._last_wall > self.stall_flush_s:
            self._flush("source_lost", None, wall=wall)
            self._last_wall = wall

    def close(self, reason: str, ctx: FrameCtx | None) -> None:
        self._flush(reason or "shutdown", ctx)

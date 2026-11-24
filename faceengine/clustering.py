"""Background face clustering: groups unknown faces into unnamed people (Google-Photos style).

Every few seconds (low priority, numpy only, no accelerator use):
  1. tracklets   pool samples are grouped by tracklet (one continuous track of one person); frames that
                 don't resemble the rest of their own tracklet are discarded as outliers
  2. assign      tracklets that clearly match an existing person (named or unnamed) are judged sample-by-
                 sample and merged into that person's profile
  3. cluster     remaining tracklets are merged by average-linkage agglomerative clustering on fused
                 embeddings; tracklets seen at the same moment can never merge (they are different people)
  4. promote     clusters with enough good samples spanning enough time become an *unnamed person* that is
                 then recognised live and listed in the UI for naming
  5. curate      unnamed people that are clearly the same get auto-merged; borderline pairs become
                 "same person?" suggestions; old pool samples are pruned
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .config import Config
from .faces import l2n
from .gallery import Gallery, fuse
from .learning import select_initial

log = logging.getLogger("faceengine.cluster")


@dataclass
class PoolSample:
    pid: int
    ada: np.ndarray
    arc: np.ndarray | None
    q: float
    yaw: float
    pitch: float
    wall: float
    _g: Gallery = None
    _chip: np.ndarray | None = None

    @property
    def chip(self):
        if self._chip is None:
            self._chip = self._g.pool_chip(self.pid)
        return self._chip


class Clusterer(threading.Thread):
    def __init__(self, cfg: Config, gallery: Gallery, on_event=None, on_merge=None):
        super().__init__(daemon=True, name="cluster")
        self.cfg, self.g = cfg, gallery
        self.on_event = on_event or (lambda m: log.info(m))
        self.on_merge = on_merge       # (src, dst) after an automatic merge: live references must follow
        self.wake = threading.Event()
        self.running = True
        self.suggestions: list[tuple[int, int, float]] = []
        self.curator = None        # quality.Curator: vets photos before they become templates
        self.pending = (0, 0)      # (samples, tracklets) still in the pool
        self._last_pool_version = -1
        self._last_gal_version = -1
        self._vetted: dict[int, tuple[bool, float]] = {}    # pool photo -> full-check result (checked once)

    def run(self):
        while self.running:
            self.wake.wait(self.cfg.cluster_interval)
            self.wake.clear()
            if not self.running:
                break
            try:
                self.step()
            except Exception:
                log.exception("clustering step failed")

    def stop(self):
        self.running = False
        self.wake.set()

    # ------------------------------------------------------------------
    def step(self, force=False):
        g = self.g
        changed_pool = g.pool_version != self._last_pool_version
        changed_gal = g.version != self._last_gal_version
        if self.cfg.group_unknowns and (changed_pool or force):
            self._last_pool_version = g.pool_version
            self._cluster()
        if changed_gal or changed_pool or force:
            self._curate()
            self._last_gal_version = g.version
        self.pending = g.pool_count()
        g.flush_stats()

    def _cluster(self):
        cfg, g = self.cfg, self.g
        rows = g.pool_snapshot()
        if not rows:
            return
        samples = {}
        tracks: dict[str, list[int]] = defaultdict(list)
        for pid, tr, ts, wall, ada, arc, q, yaw, pitch in rows:
            a = np.frombuffer(ada, np.float32)
            b = np.frombuffer(arc, np.float32) if arc is not None else None
            samples[pid] = PoolSample(pid, a, b, float(q), float(yaw or 0), float(pitch or 0), float(wall or 0), g)
            tracks[tr].append(pid)

        def template(pids):
            w = np.array([max(samples[p].q, 0.05) ** 2 for p in pids], np.float32)[:, None]
            ada = l2n((np.stack([samples[p].ada for p in pids]) * w).sum(0))
            arcs = [samples[p].arc for p in pids]
            arc = l2n((np.stack(arcs) * w).sum(0)) if all(x is not None for x in arcs) else None
            return ada, arc

        self._vetted = {p: v for p, v in self._vetted.items() if p in samples}
        # 1. tracklet templates + outlier removal
        drop = []
        T = {}
        for tr, pids in tracks.items():
            if len(pids) >= 4:
                ada, arc = template(pids)
                f = fuse(ada, arc)
                keep = [p for p in pids if float(fuse(samples[p].ada, samples[p].arc) @ f) >= cfg.tracklet_outlier]
                drop += [p for p in pids if p not in keep]
                pids = keep
            if pids:
                T[tr] = pids
        if drop:
            g.pool_delete(drop)
            log.debug("dropped %d outlier pool samples", len(drop))

        # 2. assign tracklets to existing people (never to someone visible at the same time)
        from .learning import consider
        conflicts = g.tracklet_conflicts()
        assigned = []
        for tr, pids in list(T.items()):
            ada, arc = template(pids)
            m = g.match(ada, arc, exclude=conflicts.get(tr))
            if m and m.score >= cfg.cluster_assign and m.score - m.second >= cfg.t_margin:
                verdicts = defaultdict(int)
                for p in sorted(pids, key=lambda p: -samples[p].q):
                    if samples[p].chip is None:      # (loads the lazy chip: its pool row is deleted below,
                        continue                     #  before the curator thread gets to look at it)
                    verdicts[consider(g, cfg, m.identity, samples[p], "pool", curator=self.curator)] += 1
                assigned += pids
                del T[tr]
                log.info("tracklet %s (%d faces) -> %s %s", tr, len(pids), g.names.get(m.identity), dict(verdicts))
        if assigned:
            g.pool_delete(assigned)
        if not T:
            return

        # 3. agglomerative clustering (average linkage via weighted centroid of tracklet templates)
        names = list(T)
        tw = {tr: np.array(sorted(samples[p].wall for p in T[tr])) for tr in names}
        cannot = set()
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                A, B = tw[a], tw[b]
                if A[0] > B[-1] + 1 or B[0] > A[-1] + 1:
                    continue  # time ranges don't overlap
                j = np.searchsorted(B, A)
                near = np.minimum(np.abs(A - B[np.clip(j, 0, len(B) - 1)]), np.abs(A - B[np.clip(j - 1, 0, len(B) - 1)]))
                if (near < 0.3).sum() >= 2:   # visible simultaneously -> different people
                    cannot.add((a, b))
                    cannot.add((b, a))
        clusters = []
        for tr in names:
            ada, arc = template(T[tr])
            clusters.append(dict(members={tr}, pids=list(T[tr]), vsum=fuse(ada, arc) * len(T[tr])))
        while len(clusters) > 1:
            C = np.stack([l2n(c["vsum"]) for c in clusters])
            S = C @ C.T
            np.fill_diagonal(S, -1)
            for i, ci in enumerate(clusters):
                for j, cj in enumerate(clusters):
                    if i < j and any((a, b) in cannot for a in ci["members"] for b in cj["members"]):
                        S[i, j] = S[j, i] = -1
            i, j = np.unravel_index(int(np.argmax(S)), S.shape)
            if S[i, j] < cfg.cluster_merge:
                break
            a, b = clusters[i], clusters[j]
            a["members"] |= b["members"]
            a["pids"] += b["pids"]
            a["vsum"] = a["vsum"] + b["vsum"]
            clusters.pop(j)

        # 4. promote mature clusters to unnamed people
        promoted: dict[str, int] = {}
        for c in clusters:
            good = [samples[p] for p in c["pids"] if samples[p].q >= cfg.q_min_template * 0.85]
            if len(good) < cfg.cluster_min_samples:
                continue
            walls = [s.wall for s in good]
            if max(walls) - min(walls) < cfg.cluster_min_span:
                continue
            # Phantom guard. A group that half-matches someone already known, and was never seen next to
            # them, is far more often that person badly seen (half hidden, turned, poorly lit) than a new
            # lookalike. It must earn its own identity with much more evidence; until then it stays pooled
            # (and joins the known person as soon as a clear view of them links the two).
            ada, arc = template(c["pids"])
            barred = set().union(*(conflicts.get(tr, set()) for tr in c["members"]))
            m = g.match(ada, arc, exclude=barred or None)
            guarded = m is not None and m.score >= cfg.phantom_guard and not g.hidden.get(m.identity)
            if guarded and (len(good) < cfg.phantom_samples or max(walls) - min(walls) < cfg.phantom_span):
                continue
            chosen = select_initial(good, cfg.cluster_init_templates, cfg.template_diversity)
            if self.curator is not None:
                # full check of a diverse shortlist; the stored quality becomes the eDifFIQA utility
                shortlist = select_initial(good, cfg.cluster_init_templates * 2, cfg.template_diversity)
                vetted = []
                for x in shortlist:
                    r = self._vetted.get(x.pid)
                    if r is None:
                        ok, why, q = self.curator.check(x.chip, observe=False)
                        r = self._vetted[x.pid] = (bool(ok), float(q.fiqa))
                    if r[0]:
                        x.q = r[1]
                        vetted.append(x)
                if len(vetted) < (cfg.phantom_clean if guarded else 2):
                    continue      # not enough clean photos yet; keep pooling
                chosen = select_initial(vetted, cfg.cluster_init_templates, cfg.template_diversity)
            ident = g.add_identity(None, auto=True)
            for x in chosen:
                g.add_template(ident, x.ada, x.arc, x.q, x.chip, "cluster", cfg.max_templates, x.yaw, x.pitch)
            g.bump_stat(ident, "seen", len(c["pids"]))
            g.bump_stat(ident, "kept", len(chosen))
            g.bump_stat(ident, "redundant", len(c["pids"]) - len(chosen))
            g.pool_delete(c["pids"])
            for tr in c["members"]:
                promoted[tr] = ident
                for other in conflicts.get(tr, ()):      # carry "different person" constraints over
                    if other in g.names:
                        g.add_cooccur(ident, other)
            self.on_event(f"New person found: {g.names[ident]} ({len(c['pids'])} faces)")
        for a, b in cannot:
            if a in promoted and b in promoted and promoted[a] != promoted[b]:
                g.add_cooccur(promoted[a], promoted[b])
        if promoted:
            g.drop_tracklet_conflicts(list(promoted))

        # 5a. prune old / excess pool samples
        now = time.time()
        rows = g.pool_snapshot()
        old = [r[0] for r in rows if now - (r[3] or now) > cfg.pool_days * 86400]
        if len(rows) - len(old) > cfg.pool_cap:
            rest = sorted((r for r in rows if r[0] not in set(old)), key=lambda r: r[6])
            old += [r[0] for r in rest[: len(rows) - len(old) - cfg.pool_cap]]
        if old:
            g.pool_delete(old)

    def _curate(self):
        """Auto-merge clearly-identical unnamed people; build 'same person?' suggestions."""
        cfg, g = self.cfg, self.g
        for _ in range(20):
            C = g.centroids()
            diff = g.different_pairs()
            unnamed = [i for i in C if g.auto.get(i) and not g.hidden.get(i)]
            best = None
            sugg = []
            for a in unnamed:
                for b in C:
                    if a == b or (min(a, b), max(a, b)) in diff or g.hidden.get(b):
                        continue
                    if g.auto.get(b) and b < a:
                        continue  # each unnamed pair once
                    s = float(C[a] @ C[b])
                    if g.auto.get(b) and s >= cfg.cluster_automerge and (best is None or s > best[2]):
                        best = (a, b, s)
                    elif s >= cfg.suggest_min:
                        sugg.append((a, b, s))
            if best is None:
                break
            a, b, s = best
            src, dst = (a, b) if g.count(a) <= g.count(b) else (b, a)
            nm = g.names[src]
            g.merge(src, dst, cfg.max_templates)
            if self.on_merge is not None:
                self.on_merge(src, dst)
            self.on_event(f"Merged {nm} into {g.names[dst]} (same person, {s:.2f})")
        # named targets first ("Is this Gabriel?"), then strongest
        sugg.sort(key=lambda t: (g.auto.get(t[1], True), -t[2]))
        self.suggestions = sugg[:12]

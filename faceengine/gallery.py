"""Face gallery: SQLite persistence + in-memory matrices for fast matching.

Tables
  identities   named people and *unnamed* people (auto=1) discovered by clustering
  templates    per-identity face samples: both model embeddings, quality, head pose, aligned chip
  pool         good face samples of not-yet-identified people, grouped by tracklet, awaiting clustering
  cooccur      identity pairs seen at the same time (= certainly different people; never merged)
  not_same     identity pairs the user said are different (never suggested again)

Score(identity) = mean of its top-3 fused template similarities (fused = mean of AdaFace & ArcFace cosine).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS identities(
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, auto INTEGER DEFAULT 0,
  created REAL, last_seen REAL, seen_count INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS templates(
  id INTEGER PRIMARY KEY AUTOINCREMENT, identity_id INTEGER NOT NULL REFERENCES identities(id) ON DELETE CASCADE,
  ada BLOB NOT NULL, arc BLOB, quality REAL, created REAL, source TEXT, chip BLOB);
CREATE INDEX IF NOT EXISTS ix_t_ident ON templates(identity_id);
CREATE TABLE IF NOT EXISTS pool(
  id INTEGER PRIMARY KEY AUTOINCREMENT, tracklet TEXT NOT NULL, ts REAL, wall REAL,
  ada BLOB NOT NULL, arc BLOB, quality REAL, yaw REAL, pitch REAL, chip BLOB);
CREATE INDEX IF NOT EXISTS ix_pool_tr ON pool(tracklet);
CREATE TABLE IF NOT EXISTS cooccur(a INTEGER, b INTEGER, PRIMARY KEY(a, b));
CREATE TABLE IF NOT EXISTS not_same(a INTEGER, b INTEGER, PRIMARY KEY(a, b));
CREATE TABLE IF NOT EXISTS tracklet_conflict(tracklet TEXT, identity INTEGER, PRIMARY KEY(tracklet, identity));
"""

MIGRATIONS = [
    ("identities", "hidden", "INTEGER DEFAULT 0"),
    ("identities", "stats", "TEXT"),
    ("templates", "yaw", "REAL DEFAULT 0"),
    ("templates", "pitch", "REAL DEFAULT 0"),
]

# ---- head-pose coverage grid (3 yaw bins x 3 pitch bins) -------------------------------------
# cell index = pitch_bin*3 + yaw_bin; centre (4) is frontal/level.
CELL_CAP = np.array([3, 5, 3, 5, 8, 5, 3, 5, 3])          # templates per cell (sums to 40)
CELL_NEED = np.array([1, 2, 1, 2, 4, 2, 1, 2, 1])         # needed for a "complete" profile
CELL_W = np.array([0.5, 1.5, 0.5, 1.5, 3.0, 1.5, 0.5, 1.5, 0.5])


def pose_cell(yaw: float, pitch: float) -> int:
    yi = 0 if yaw < -0.10 else (2 if yaw > 0.10 else 1)
    pi = 0 if pitch < -0.08 else (2 if pitch > 0.08 else 1)
    return pi * 3 + yi


def fuse(ada: np.ndarray, arc: np.ndarray | None) -> np.ndarray:
    """Concatenated, re-normalised embedding: cosine(fused) == mean of per-model cosines."""
    if arc is None:
        return ada
    return np.concatenate([ada, arc], -1) / np.sqrt(2.0)


@dataclass
class Match:
    identity: int
    score: float
    second: float          # best score among *other* identities
    second_id: int | None


def _blob(v):
    return None if v is None else np.asarray(v, np.float32).tobytes()


def _vec(b):
    return None if b is None else np.frombuffer(b, np.float32)


class Gallery:
    TOPK = 3

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        for table, col, decl in MIGRATIONS:
            cols = {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        self.db.commit()
        self.lock = threading.RLock()
        self.version = 0          # bumps on any identity/template change (UI refresh)
        self.pool_version = 0     # bumps on pool change (clusterer wake-up)
        self._stats_dirty = set()
        self._load()

    # ================================================================== cache
    def _load(self):
        with self.lock:
            rows = self.db.execute("SELECT id, name, auto, hidden, stats, last_seen FROM identities").fetchall()
            self.names = {r[0]: r[1] for r in rows}
            self.auto = {r[0]: bool(r[2]) for r in rows}
            self.hidden = {r[0]: bool(r[3]) for r in rows}
            self.last_seen = {r[0]: r[5] or 0 for r in rows}
            self.stats = {r[0]: (json.loads(r[4]) if r[4] else {}) for r in rows}
            t = self.db.execute("SELECT id, identity_id, ada, arc, quality, yaw, pitch FROM templates ORDER BY id").fetchall()
            n = len(t)
            self.t_id = np.array([r[0] for r in t], np.int64)
            self.t_owner = np.array([r[1] for r in t], np.int64)
            self.t_ada = np.stack([_vec(r[2]) for r in t]) if n else np.zeros((0, 512), np.float32)
            arc = [_vec(r[3]) if r[3] is not None else np.full(512, np.nan, np.float32) for r in t]
            self.t_arc = np.stack(arc) if n else np.zeros((0, 512), np.float32)
            self.t_has_arc = ~np.isnan(self.t_arc[:, 0]) if n else np.zeros(0, bool)
            self.t_arc = np.nan_to_num(self.t_arc)
            self.t_q = np.array([r[4] or 0 for r in t], np.float32)
            self.t_yaw = np.array([r[5] or 0 for r in t], np.float32)
            self.t_pitch = np.array([r[6] or 0 for r in t], np.float32)
            self.version += 1

    def _append_cache(self, tid, ident, ada, arc, q, yaw, pitch):
        self.t_id = np.append(self.t_id, tid)
        self.t_owner = np.append(self.t_owner, ident)
        self.t_ada = np.vstack([self.t_ada, ada[None].astype(np.float32)])
        self.t_arc = np.vstack([self.t_arc, (np.zeros(512, np.float32) if arc is None else arc)[None].astype(np.float32)])
        self.t_has_arc = np.append(self.t_has_arc, arc is not None)
        self.t_q = np.append(self.t_q, np.float32(q))
        self.t_yaw = np.append(self.t_yaw, np.float32(yaw))
        self.t_pitch = np.append(self.t_pitch, np.float32(pitch))

    def _drop_cache(self, mask_keep):
        for a in ("t_id", "t_owner", "t_ada", "t_arc", "t_has_arc", "t_q", "t_yaw", "t_pitch"):
            setattr(self, a, getattr(self, a)[mask_keep])

    # ================================================================== matching
    def similarities(self, ada: np.ndarray, arc: np.ndarray | None) -> np.ndarray:
        """Fused cosine of one query vs every template (mean over the models available on both sides)."""
        s = self.t_ada @ ada
        if arc is not None and len(s):
            sa = self.t_arc @ arc
            s = np.where(self.t_has_arc, 0.5 * (s + sa), s)
        return s

    def _per_identity(self, s: np.ndarray, exclude=None) -> dict[int, float]:
        out = {}
        if not len(s):
            return out
        order = np.argsort(self.t_owner, kind="stable")
        owners = self.t_owner[order]
        ss = s[order]
        bounds = np.flatnonzero(np.diff(owners)) + 1
        for grp_o, grp_s in zip(np.split(owners, bounds), np.split(ss, bounds)):
            ident = int(grp_o[0])
            if exclude and ident in exclude:
                continue
            k = min(self.TOPK, len(grp_s))
            out[ident] = float(np.partition(grp_s, -k)[-k:].mean())
        return out

    def match(self, ada: np.ndarray, arc: np.ndarray | None, exclude: set[int] | None = None) -> Match | None:
        with self.lock:
            scores = self._per_identity(self.similarities(ada, arc), exclude)
        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best_id, best = ranked[0]
        second_id, second = (ranked[1] if len(ranked) > 1 else (None, -1.0))
        return Match(best_id, best, second, second_id)

    def score_for(self, ident: int, ada, arc) -> float:
        with self.lock:
            m = self.t_owner == ident
            if not m.any():
                return -1.0
            v = self.similarities(ada, arc)[m]
            k = min(self.TOPK, len(v))
            return float(np.partition(v, -k)[-k:].mean())

    def model_scores_for(self, ident: int, ada, arc) -> tuple[float, float]:
        """Per-model identity scores (AdaFace, ArcFace) - used for the two-judge agreement check."""
        with self.lock:
            m = self.t_owner == ident
            if not m.any():
                return -1.0, -1.0
            sa = self.t_ada[m] @ ada
            k = min(self.TOPK, len(sa))
            a = float(np.partition(sa, -k)[-k:].mean())
            if arc is None or not self.t_has_arc[m].all():
                return a, a
            sb = self.t_arc[m] @ arc
            return a, float(np.partition(sb, -k)[-k:].mean())

    def max_sim_to_identity(self, ident: int, ada, arc) -> float:
        with self.lock:
            m = self.t_owner == ident
            if not m.any():
                return -1.0
            return float(self.similarities(ada, arc)[m].max())

    def count(self, ident: int) -> int:
        with self.lock:
            return int((self.t_owner == ident).sum())

    def centroids(self) -> dict[int, np.ndarray]:
        """Normalised mean fused embedding per identity."""
        with self.lock:
            F = fuse(self.t_ada, self.t_arc) if len(self.t_id) else np.zeros((0, 1024), np.float32)
            out = {}
            for ident in np.unique(self.t_owner):
                v = F[self.t_owner == ident].mean(0)
                out[int(ident)] = v / (np.linalg.norm(v) + 1e-9)
            return out

    # ================================================================== pose coverage / profile
    def cells(self, ident: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (indices into cache arrays, cell index per template, counts per cell[9])"""
        idx = np.flatnonzero(self.t_owner == ident)
        cells = np.array([pose_cell(self.t_yaw[i], self.t_pitch[i]) for i in idx], np.int64)
        counts = np.bincount(cells, minlength=9) if len(cells) else np.zeros(9, np.int64)
        return idx, cells, counts

    def strength(self, ident: int) -> float:
        with self.lock:
            _, _, counts = self.cells(ident)
        return float((CELL_W * np.minimum(counts, CELL_NEED) / CELL_NEED).sum() / CELL_W.sum())

    def coverage(self, ident: int) -> list[int]:
        with self.lock:
            return [int(c) for c in self.cells(ident)[2]]

    # ================================================================== identities
    def add_identity(self, name: str | None = None, auto: bool = False) -> int:
        with self.lock:
            now = time.time()
            cur = self.db.execute("INSERT INTO identities(name, auto, created, last_seen) VALUES (?,?,?,?)",
                                  (name or "?", int(auto), now, now))
            ident = cur.lastrowid
            if not name:
                name = f"Person {ident}"
                self.db.execute("UPDATE identities SET name=? WHERE id=?", (name, ident))
            self.db.commit()
            self.names[ident], self.auto[ident], self.hidden[ident] = name, auto, False
            self.last_seen[ident], self.stats[ident] = now, {}
            self.version += 1
            return ident

    def add_template(self, ident: int, ada: np.ndarray, arc: np.ndarray | None, quality: float,
                     chip: np.ndarray | None, source: str = "live", max_templates: int = 40,
                     yaw: float = 0.0, pitch: float = 0.0, replace_tid: int | None = None) -> int | None:
        with self.lock:
            if ident not in self.names:
                return None
            if replace_tid is not None:
                self.delete_template(replace_tid, bump=False)
            elif self.count(ident) >= max_templates:
                # evict the most redundant template (closest to a sibling); prefer evicting low quality
                idx = np.flatnonzero(self.t_owner == ident)
                A = self.t_ada[idx]
                S = A @ A.T
                np.fill_diagonal(S, -1)
                victim = int(self.t_id[idx[int(np.argmax(S.max(1) - 0.1 * self.t_q[idx]))]])
                self.delete_template(victim, bump=False)
            jpg = cv2.imencode(".jpg", chip, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes() if chip is not None else None
            cur = self.db.execute(
                "INSERT INTO templates(identity_id, ada, arc, quality, created, source, chip, yaw, pitch) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (ident, _blob(ada), _blob(arc), float(quality), time.time(), source, jpg, float(yaw), float(pitch)))
            self.db.commit()
            self._append_cache(cur.lastrowid, ident, ada, arc, quality, yaw, pitch)
            self.version += 1
            return cur.lastrowid

    def delete_template(self, tid: int, bump=True):
        with self.lock:
            self.db.execute("DELETE FROM templates WHERE id=?", (tid,))
            self.db.commit()
            self._drop_cache(self.t_id != tid)
            if bump:
                self.version += 1

    def update_quality(self, tid: int, q: float):
        with self.lock:
            self.db.execute("UPDATE templates SET quality=? WHERE id=?", (float(q), int(tid)))
            self.db.commit()
            self.t_q[self.t_id == tid] = q

    def touch(self, ident: int):
        with self.lock:
            now = time.time()
            self.db.execute("UPDATE identities SET last_seen=?, seen_count=seen_count+1 WHERE id=?", (now, ident))
            self.db.commit()
            self.last_seen[ident] = now

    def rename(self, ident: int, name: str):
        with self.lock:
            self.db.execute("UPDATE identities SET name=?, auto=0, hidden=0 WHERE id=?", (name, ident))
            self.db.commit()
            self.names[ident], self.auto[ident], self.hidden[ident] = name, False, False
            self.version += 1

    def set_hidden(self, ident: int, hidden: bool):
        with self.lock:
            self.db.execute("UPDATE identities SET hidden=? WHERE id=?", (int(hidden), ident))
            self.db.commit()
            self.hidden[ident] = hidden
            self.version += 1

    def delete(self, ident: int):
        with self.lock:
            self.db.execute("DELETE FROM templates WHERE identity_id=?", (ident,))
            self.db.execute("DELETE FROM identities WHERE id=?", (ident,))
            self.db.execute("DELETE FROM cooccur WHERE a=? OR b=?", (ident, ident))
            self.db.execute("DELETE FROM not_same WHERE a=? OR b=?", (ident, ident))
            self.db.commit()
            self._load()

    def merge(self, src: int, dst: int, max_templates: int = 40):
        """Move all templates of `src` into `dst` (keeping the most useful ones) and delete `src`."""
        with self.lock:
            st = self.stats.get(src, {})
            self.db.execute("UPDATE templates SET identity_id=? WHERE identity_id=?", (dst, src))
            for a, b in self.db.execute("SELECT a, b FROM cooccur WHERE a=? OR b=?", (src, src)).fetchall():
                o = b if a == src else a
                if o != dst:
                    self.db.execute("INSERT OR IGNORE INTO cooccur VALUES (?,?)", (min(o, dst), max(o, dst)))
            self.db.execute("DELETE FROM cooccur WHERE a=? OR b=?", (src, src))
            self.db.execute("DELETE FROM not_same WHERE a=? OR b=?", (src, src))
            self.db.execute("DELETE FROM identities WHERE id=?", (src,))
            self.db.commit()
            self._load()
            d = self.stats.setdefault(dst, {})
            for k, v in st.items():
                d[k] = d.get(k, 0) + v
            self._stats_dirty.add(dst)
            # trim to capacity, evicting the most redundant
            while self.count(dst) > max_templates:
                idx = np.flatnonzero(self.t_owner == dst)
                A = self.t_ada[idx]
                S = A @ A.T
                np.fill_diagonal(S, -1)
                self.delete_template(int(self.t_id[idx[int(np.argmax(S.max(1) - 0.1 * self.t_q[idx]))]]), bump=False)
            self.version += 1

    def find(self, name_or_id: str) -> int | None:
        with self.lock:
            if str(name_or_id).isdigit() and int(name_or_id) in self.names:
                return int(name_or_id)
            for i, n in self.names.items():
                if n.lower() == str(name_or_id).lower():
                    return i
        return None

    # ---------------------------------------------------------------- stats (sample judgement counters)
    def bump_stat(self, ident: int, key: str, n: int = 1):
        with self.lock:
            if ident in self.stats:
                d = self.stats[ident]
                d[key] = d.get(key, 0) + n
                self._stats_dirty.add(ident)

    def flush_stats(self):
        with self.lock:
            for ident in list(self._stats_dirty):
                if ident in self.stats:
                    self.db.execute("UPDATE identities SET stats=? WHERE id=?", (json.dumps(self.stats[ident]), ident))
            if self._stats_dirty:
                self.db.commit()
                self.version += 1
            self._stats_dirty.clear()

    # ================================================================== constraints
    def add_cooccur(self, a: int, b: int):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO cooccur VALUES (?,?)", (min(a, b), max(a, b)))
            self.db.commit()

    def add_not_same(self, a: int, b: int):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO not_same VALUES (?,?)", (min(a, b), max(a, b)))
            self.db.commit()
            self.version += 1

    def add_tracklet_conflict(self, tracklet: str, ident: int):
        """An unidentified tracklet was visible at the same time as `ident` -> it is not that person."""
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO tracklet_conflict VALUES (?,?)", (tracklet, ident))
            self.db.commit()

    def tracklet_conflicts(self) -> dict[str, set[int]]:
        with self.lock:
            rows = self.db.execute("SELECT tracklet, identity FROM tracklet_conflict").fetchall()
        out: dict[str, set[int]] = {}
        for t, i in rows:
            out.setdefault(t, set()).add(i)
        return out

    def drop_tracklet_conflicts(self, tracklets):
        with self.lock:
            self.db.executemany("DELETE FROM tracklet_conflict WHERE tracklet=?", [(t,) for t in tracklets])
            self.db.commit()

    def different_pairs(self) -> set[tuple[int, int]]:
        with self.lock:
            rows = self.db.execute("SELECT a, b FROM cooccur UNION SELECT a, b FROM not_same").fetchall()
        return {(a, b) for a, b in rows}

    # ================================================================== pool
    def pool_add(self, tracklet: str, ts: float, ada, arc, q: float, yaw: float, pitch: float, chip,
                 wall: float | None = None):
        jpg = cv2.imencode(".jpg", chip, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        with self.lock:
            self.db.execute("INSERT INTO pool(tracklet, ts, wall, ada, arc, quality, yaw, pitch, chip) "
                            "VALUES (?,?,?,?,?,?,?,?,?)",
                            (tracklet, ts, wall or time.time(), _blob(ada), _blob(arc), float(q), float(yaw), float(pitch), jpg))
            self.db.commit()
            self.pool_version += 1

    def pool_snapshot(self):
        with self.lock:
            rows = self.db.execute("SELECT id, tracklet, ts, wall, ada, arc, quality, yaw, pitch FROM pool").fetchall()
        return rows

    def pool_chip(self, pid: int):
        with self.lock:
            r = self.db.execute("SELECT chip FROM pool WHERE id=?", (pid,)).fetchone()
        return None if r is None else cv2.imdecode(np.frombuffer(r[0], np.uint8), cv2.IMREAD_COLOR)

    def pool_delete(self, ids):
        ids = [int(i) for i in ids]
        if not ids:
            return
        with self.lock:
            self.db.executemany("DELETE FROM pool WHERE id=?", [(i,) for i in ids])
            self.db.commit()
            self.pool_version += 1

    def pool_max_id(self) -> int:
        with self.lock:
            r = self.db.execute("SELECT COALESCE(MAX(id), 0) FROM pool").fetchone()
        return int(r[0])

    def pool_count_since(self, after_id: int) -> int:
        """Pooled faces added after row `after_id` that are still waiting to be grouped."""
        with self.lock:
            r = self.db.execute("SELECT COUNT(*) FROM pool WHERE id > ?", (int(after_id),)).fetchone()
        return int(r[0])

    def pool_count(self) -> tuple[int, int]:
        with self.lock:
            r = self.db.execute("SELECT COUNT(*), COUNT(DISTINCT tracklet) FROM pool").fetchone()
        return int(r[0]), int(r[1])

    # ================================================================== UI / tools
    def chip_bytes(self, tid: int) -> bytes | None:
        with self.lock:
            r = self.db.execute("SELECT chip FROM templates WHERE id=?", (tid,)).fetchone()
        return None if r is None else r[0]

    def pool_chip_bytes(self, pid: int) -> bytes | None:
        with self.lock:
            r = self.db.execute("SELECT chip FROM pool WHERE id=?", (pid,)).fetchone()
        return None if r is None else r[0]

    def avatar(self, ident: int) -> int | None:
        """Best template for display: highest quality, strongly preferring frontal/level."""
        with self.lock:
            idx = np.flatnonzero(self.t_owner == ident)
            if not len(idx):
                return None
            frontal = np.array([pose_cell(self.t_yaw[i], self.t_pitch[i]) == 4 for i in idx])
            score = self.t_q[idx] + 0.5 * frontal
            return int(self.t_id[idx[int(np.argmax(score))]])

    def templates_of(self, ident: int):
        with self.lock:
            return self.db.execute("SELECT id, quality, yaw, pitch, source, created FROM templates "
                                   "WHERE identity_id=? ORDER BY quality DESC", (ident,)).fetchall()

    def people(self):
        with self.lock:
            out = []
            for ident, name in self.names.items():
                out.append(dict(id=ident, name=name, auto=self.auto[ident], hidden=self.hidden[ident],
                                n=self.count(ident), avatar=self.avatar(ident), strength=self.strength(ident),
                                last_seen=self.last_seen.get(ident, 0), stats=dict(self.stats.get(ident, {}))))
            return out

    def listing(self):
        with self.lock:
            return self.db.execute(
                "SELECT i.id, i.name, i.auto, COUNT(t.id), i.created, i.last_seen, i.seen_count FROM identities i "
                "LEFT JOIN templates t ON t.identity_id=i.id GROUP BY i.id ORDER BY i.id").fetchall()

    def chips(self, ident: int):
        with self.lock:
            rows = self.db.execute("SELECT chip FROM templates WHERE identity_id=? AND chip IS NOT NULL", (ident,)).fetchall()
        return [cv2.imdecode(np.frombuffer(r[0], np.uint8), cv2.IMREAD_COLOR) for r in rows]

    def all_templates(self):
        with self.lock:
            return self.db.execute("SELECT id, identity_id, chip, quality FROM templates WHERE chip IS NOT NULL").fetchall()

    def update_embeddings(self, tid: int, ada, arc):
        with self.lock:
            self.db.execute("UPDATE templates SET ada=?, arc=? WHERE id=?", (_blob(ada), _blob(arc), tid))
            self.db.commit()

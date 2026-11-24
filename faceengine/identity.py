"""Identity state machine: who is each tracked subject, with continuity across face loss, track breaks
and close contact (hugs, people passing in front of each other).

Evidence flow
  * every tracked person (YOLO track id) or stray face (negative key) is a Subject
  * FACES ARE TRACKED IN THEIR OWN RIGHT and are the identity anchor: two bodies merge and split in a
    hug, two faces cannot. A face track carries its identity; whichever body it is attached to borrows it.
    When a body track breaks, the surviving face track hands the identity to the new body at once.
  * faces are attached to bodies by a one-to-one optimal assignment on landmark-to-keypoint distance,
    with stickiness: an established face-body link only moves after persistent contrary evidence
  * face samples (embeddings) accumulate into a quality-weighted track template; identities are decided
    on the template, not single frames
  * once identified, the identity sticks to the body while the face is invisible; it is dropped or
    switched only on consistent contradicting face evidence
  * identity-aware routing: a face that clearly reads as another visible person is that person's face
    (mis-attachment), or the two bodies carry each other's names - then they are swapped atomically.
    Nobody passes through "Unknown" on the way.
  * contact mode: while people overlap, nothing is learned, pooled or dropped - faces are only recognised
  * a new body track born where one just vanished inherits it (tracker id changes); otherwise body
    (OSNet) features re-attach remembered people, even with no face visible
  * an identity can be held by only one visible subject at a time
  * good, diverse samples of confirmed identities go to the judge/curator (the gallery keeps learning);
    unknown faces are pooled for clustering into unnamed people
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Config
from .faces import Face, l2n
from .gallery import Gallery, fuse
from .learning import consider, select_initial
from .quality import hand_overlap

log = logging.getLogger("faceengine.identity")

# COCO keypoint sigmas (object keypoint similarity)
_OKS_K = 2 * np.array([.026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087,
                       .089, .089], np.float32)


@dataclass
class PersonDet:
    track_id: int
    box: np.ndarray
    conf: float
    kps: np.ndarray | None  # 17x3


@dataclass
class Sample:
    ada: np.ndarray
    arc: np.ndarray | None
    q: float
    ts: float
    chip: np.ndarray
    norm: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    ctx: object = None          # quality.CaptureContext at capture time
    clean: bool = True          # no capture-time veto (hand, out of frame, intrusion, motion)


@dataclass
class Memory:
    identity: int | None
    anon: int
    conf: float
    source: str | None
    body: list
    samples: list
    last_box: np.ndarray
    last_seen: float


@dataclass
class FaceTrack:
    """A face followed frame to frame. It is the identity anchor: bodies borrow identity from it."""
    id: int
    box: np.ndarray
    kps: np.ndarray
    ts: float
    born: float
    subject: int | None = None      # key of the subject this face is attached to
    ident: int | None = None        # identity carried by this face
    conf: float = 0.0
    pend_key: int | None = None     # body the face would move to (needs persistence)
    pend_n: int = 0


class Subject:
    def __init__(self, key: int, ts: float, anon: int, kind: str):
        self.key, self.kind, self.anon = key, kind, anon
        self.first_seen = self.last_seen = ts
        self.box = None
        self.first_box = None
        self.pose = None
        self.face: Face | None = None
        self.face_ts = 0.0
        self.identity: int | None = None
        self.conf = 0.0
        self.source: str | None = None
        self.samples: deque[Sample] = deque(maxlen=48)
        self.recent: deque[Sample] = deque(maxlen=6)
        self.body: list[np.ndarray] = []   # diversity-retained appearance gallery (front/back/side views)
        self.last_recog_req = 0.0
        self.recog_pending = 0
        self.last_reid_req = 0.0
        self.reid_pending = False
        self.last_score = None          # (best identity, score) of the last sample, for display
        self.assigned_ts = 0.0
        self.tracklet = ""              # pool grouping key: one continuous track of one person
        self.last_pool = 0.0
        self.last_pool_vec = None
        self.contact_ts = -1e9          # last time this subject overlapped / was confusable with another
        self.close_ts = -1e9            # last time its *face* was confusable (heads together, ambiguous link)
        self.route_n = 0                # consecutive samples that read as another visible person
        self.route_id: int | None = None
        self.had_face = False

    def add_body(self, f: np.ndarray, cap: int = 24):
        if self.body:
            sims = np.stack(self.body) @ f
            if sims.max() > 0.95:          # near-duplicate view: refresh it instead of growing
                self.body[int(sims.argmax())] = f
                return
        self.body.append(f)
        if len(self.body) > cap:           # evict the most redundant view, keep coverage of all angles
            B = np.stack(self.body)
            S = B @ B.T
            np.fill_diagonal(S, -1)
            del self.body[int(S.max(1).argmax())]

    def template(self, samples=None):
        samples = list(self.samples if samples is None else samples)
        if not samples:
            return None, None
        w = np.array([max(s.q, 0.05) ** 2 * (1.0 if s.clean else 0.2) for s in samples], np.float32)[:, None]
        ada = l2n((np.stack([s.ada for s in samples]) * w).sum(0))
        arc = None
        if all(s.arc is not None for s in samples):
            arc = l2n((np.stack([s.arc for s in samples]) * w).sum(0))
        return ada, arc


# ------------------------------------------------------------------------------------------- geometry
def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _center_in(face_box, box, margin: float = 0.05) -> bool:
    cx, cy = (face_box[0] + face_box[2]) / 2, (face_box[1] + face_box[3]) / 2
    mx, my = (box[2] - box[0]) * margin, (box[3] - box[1]) * margin
    return box[0] - mx <= cx <= box[2] + mx and box[1] - my <= cy <= box[3] + my


def oks(a: np.ndarray | None, b: np.ndarray | None, box) -> float:
    """Object keypoint similarity between two poses (0..1); 0 if too few common keypoints."""
    if a is None or b is None:
        return 0.0
    v = (a[:, 2] > 0.3) & (b[:, 2] > 0.3)
    if v.sum() < 3:
        return 0.0
    area = max(float((box[2] - box[0]) * (box[3] - box[1])), 1.0)
    d2 = ((a[v, :2] - b[v, :2]) ** 2).sum(1)
    return float(np.exp(-d2 / (2 * area * _OKS_K[v] ** 2)).mean())


def kp_agreement(p: PersonDet, f: Face) -> float | None:
    """0..1 agreement between a body's head keypoints (nose, eyes) and a face's landmarks, in units of
    the inter-ocular distance. None when the pose has no confident head keypoints (e.g. seen from behind)."""
    if p.kps is None:
        return None
    iod = float(np.linalg.norm(f.kps[1] - f.kps[0])) + 1e-6
    ds = []
    if p.kps[0, 2] > 0.4:
        ds.append(float(np.linalg.norm(p.kps[0, :2] - f.kps[2])))
    eyes = [p.kps[j, :2] for j in (1, 2) if p.kps[j, 2] > 0.4]
    if len(eyes) == 2:      # left/right naming differs between the two models: take the better pairing
        ds.append(min(np.linalg.norm(eyes[0] - f.kps[0]) + np.linalg.norm(eyes[1] - f.kps[1]),
                      np.linalg.norm(eyes[0] - f.kps[1]) + np.linalg.norm(eyes[1] - f.kps[0])) / 2)
    elif len(eyes) == 1:
        ds.append(float(min(np.linalg.norm(eyes[0] - f.kps[0]), np.linalg.norm(eyes[0] - f.kps[1]))))
    if not ds:
        return None
    return float(np.exp(-(np.mean(ds) / iod) / 0.6))


def assoc_score(p: PersonDet, f: Face) -> float:
    """How well a face fits a body (0..1): head keypoints vs landmarks when the pose has them, otherwise
    box geometry (face inside the upper part of the person box)."""
    k = kp_agreement(p, f)
    if k is not None:
        return k if (k >= 0.25 or _center_in(f.box, p.box)) else 0.0
    pb, fb = p.box, f.box
    if not _center_in(fb, pb, 0.0):
        return 0.0
    inter = max(0, min(fb[2], pb[2]) - max(fb[0], pb[0])) * max(0, min(fb[3], pb[3]) - max(fb[1], pb[1]))
    ioa = inter / max((fb[2] - fb[0]) * (fb[3] - fb[1]), 1e-6)
    rel = ((fb[1] + fb[3]) / 2 - pb[1]) / max(pb[3] - pb[1], 1e-6)
    return 0.45 * ioa * (1.0 if rel < 0.45 else 0.3)


def assign_max(score: np.ndarray, gate: float) -> dict[int, int]:
    """One-to-one assignment maximising total score; pairs below `gate` stay unassigned."""
    if score.size == 0:
        return {}
    r, c = linear_sum_assignment(-score)
    return {int(i): int(j) for i, j in zip(r, c) if score[i, j] >= gate}


def associate_faces(persons: list[PersonDet], faces: list[Face], sticky: dict[int, int] | None = None,
                    bonus: float = 0.25) -> tuple[dict[int, int], set[int], np.ndarray]:
    """face index -> person index (one-to-one, optimal), plus the set of ambiguous face indices (a second
    body fits nearly as well). `sticky` maps face index -> track id of the body it was attached to."""
    if not persons or not faces:
        return {}, set(), np.zeros((len(faces), len(persons)), np.float32)
    raw = np.array([[assoc_score(p, f) for p in persons] for f in faces], np.float32)
    S = raw.copy()
    if sticky:
        for fi, tid in sticky.items():
            for pi, p in enumerate(persons):
                if p.track_id == tid and raw[fi, pi] > 0.12:
                    S[fi, pi] += bonus
    amap = assign_max(S, 0.2)
    ambiguous = set()
    for fi, pi in amap.items():
        others = np.delete(raw[fi], pi)
        if len(others) and others.max() > 0.2 and raw[fi, pi] - others.max() < 0.15:
            ambiguous.add(fi)
    return amap, ambiguous, raw


@dataclass
class View:
    """Render-ready snapshot of one subject."""
    key: int
    kind: str
    box: np.ndarray
    pose: np.ndarray | None
    face: Face | None
    label: str
    identity: int | None
    conf: float
    source: str | None
    color_key: int
    detail: str = ""
    unnamed: bool = False
    contact: bool = False
    face_own: bool = True      # False: a face is in this body's box, but it is not established as this person's


@dataclass(eq=False)
class RecogJob:
    key: int
    face: Face
    ts: float
    gen: int = 0          # source generation (engine): results from a previous camera are discarded


@dataclass(eq=False)
class ReidJob:
    key: int
    box: np.ndarray
    ts: float
    gen: int = 0


class IdentityManager:
    def __init__(self, cfg: Config, gallery: Gallery):
        self.cfg, self.g = cfg, gallery
        self.subjects: dict[int, Subject] = {}
        self.face_tracks: dict[int, FaceTrack] = {}
        self.gen = 0                    # scene generation: bumped by reset_tracks (camera switch)
        self.memory: list[Memory] = []
        # Memory belongs to a scene: every camera / stream shows the room around this computer ("live"),
        # each video file a world of its own. People remembered in one are never re-attached (by clothing)
        # in another - that would hand a stranger in a video someone's name and face samples.
        self.scene = "live"
        self._scenes: dict[str, list[Memory]] = {}
        # Footage of a video already looked at for the unknown-people pool: scene -> media-time bucket ->
        # (face box, cut generation). Replaying or seeking back shows the same frames again; they are not new
        # evidence (pooling them again would let a two-second glimpse pass the "seen enough, for long
        # enough" guards).
        self._pooled_footage: dict[str, dict[int, list]] = {}
        self._last_ts = -1e18             # newest frame time seen (the time base memories are aged on)
        self.clock = time.perf_counter  # the source's time base (the engine sets it: stands still on pause)
        self.lock = threading.RLock()
        self._face_key = -1
        self._ft_id = 0
        self._anon = 0
        self.last_harvest: dict[int, float] = {}
        self.events: deque[tuple[float, str]] = deque(maxlen=6)
        self.session = time.strftime("%Y%m%d%H%M%S")
        self._tracklets = 0
        self._cooccur_seen: set[tuple[int, int]] = set()
        self._conflict_seen: set[tuple[str, int]] = set()
        self.on_pool = None             # callback (clusterer wake-up)
        self.curator = None             # quality.Curator (full chip check before templates are stored)
        self.guide = None               # guide.GuidedEnrollment while a guided profile setup is running
        self._wall0 = time.time() - time.perf_counter()   # frame ts (perf_counter) -> wall clock

    # ================================================================== helpers
    def _event(self, msg: str):
        log.info(msg)
        self.events.append((time.time(), msg))

    def _new_subject(self, key, ts, kind) -> Subject:
        self._anon += 1
        s = Subject(key, ts, self._anon, kind)
        self._tracklets += 1
        s.tracklet = f"{self.session}-{self._tracklets}"
        self.subjects[key] = s
        return s

    def _new_face_subject(self, f: Face, ts: float) -> Subject:
        s = self._new_subject(self._face_key, ts, "face")
        self._face_key -= 1
        s.first_box = f.box.copy()
        s.box = f.box
        return s

    def name(self, ident: int | None) -> str:
        return self.g.names.get(ident, f"#{ident}") if ident is not None else "Unknown"

    def _holder(self, ident: int, ts: float, exclude: Subject | None = None) -> Subject | None:
        for s in self.subjects.values():
            if s is not exclude and s.identity == ident and ts - s.last_seen < 0.5:
                return s
        return None

    def _held_by_others(self, s: Subject, ts: float) -> set[int]:
        out = set()
        for o in self.subjects.values():
            if o is s or o.identity is None or ts - o.last_seen > 0.5:
                continue
            if o.source == "face" and o.conf >= self.cfg.t_accept:
                out.add(o.identity)
        return out

    def _in_contact(self, s: Subject, ts: float) -> bool:
        """Bodies overlap or faces are confusable: names are frozen (nothing is dropped or re-linked lightly)."""
        return ts - s.contact_ts < self.cfg.contact_cooldown

    def _faces_close(self, s: Subject, ts: float) -> bool:
        """The face itself may be someone else's (heads together, another face in the crop, ambiguous link):
        nothing is learned or pooled from it. People merely sitting shoulder to shoulder are not affected."""
        return ts - s.close_ts < self.cfg.contact_cooldown

    def _clear_identity(self, s: Subject):
        s.identity, s.source, s.conf = None, None, 0.0
        for ft in self.face_tracks.values():
            if ft.subject == s.key:
                ft.ident, ft.conf = None, 0.0

    def _assign(self, s: Subject, ident: int, conf: float, source: str, ts: float) -> bool:
        other = self._holder(ident, ts, exclude=s)
        if other is not None:
            prio = {"face": 2, "body": 1, "memory": 1, None: 0}
            if (prio[other.source], other.conf) >= (prio[source], conf + 0.03):
                return False
            self._event(f"{self.name(ident)}: moved from track {other.key} to {s.key}")
            self._clear_identity(other)
        changed = s.identity != ident
        s.identity, s.conf, s.source = ident, conf, source
        s.assigned_ts = ts
        if changed and source == "face":
            for ft in self.face_tracks.values():       # a face on this body carrying another name is out of date
                if ft.subject == s.key and ft.ident is not None and ft.ident != ident:
                    ft.ident, ft.conf = None, 0.0
        if changed:
            self.g.touch(ident)
            # someone we remembered is back: drop their memory entry
            self.memory = [m for m in self.memory if m.identity != ident]
        return True

    def _merge_into(self, old: Subject, new: Subject):
        """`old` and `new` are the same person (track id change, or a face that got its body back):
        carry identity, evidence and appearance over to `new` and retire `old`."""
        if old is new:
            return
        if old.identity is not None and (new.identity is None or (new.source != "face" and old.source == "face")):
            new.identity, new.conf, new.source, new.assigned_ts = old.identity, old.conf, old.source, old.assigned_ts
        new.samples = deque(list(old.samples) + list(new.samples), maxlen=48)
        new.recent = deque(list(old.recent) + list(new.recent), maxlen=6)
        for f in old.body:
            new.add_body(f)
        new.anon = min(new.anon, old.anon)
        new.tracklet, new.last_pool, new.last_pool_vec = old.tracklet, old.last_pool, old.last_pool_vec
        new.first_seen = min(new.first_seen, old.first_seen)
        new.contact_ts = max(new.contact_ts, old.contact_ts)
        new.close_ts = max(new.close_ts, old.close_ts)
        new.last_score = new.last_score or old.last_score
        new.had_face = new.had_face or old.had_face
        self.subjects.pop(old.key, None)
        for ft in self.face_tracks.values():
            if ft.subject == old.key:
                ft.subject = new.key
        if self.guide is not None and self.guide.subject_key == old.key:
            self.guide.subject_key = new.key

    def _swap_identity(self, a: Subject, b: Subject, ts: float, why: str, relabel: bool = True):
        """Two subjects carry each other's identity state: exchange it in one step. `relabel` re-stamps the
        face tracks linked to them (right when the faces stayed put and the names were wrong; wrong when a
        face itself changed bodies - then the face track is the anchor and keeps what it carries)."""
        for attr in ("identity", "conf", "source", "samples", "recent", "anon", "last_score", "assigned_ts",
                     "tracklet", "last_pool", "last_pool_vec"):
            va, vb = getattr(a, attr), getattr(b, attr)
            setattr(a, attr, vb)
            setattr(b, attr, va)
        a.route_n = b.route_n = 0
        for ft in self.face_tracks.values() if relabel else ():
            if ft.subject == a.key:
                ft.ident, ft.conf = a.identity, a.conf
            elif ft.subject == b.key:
                ft.ident, ft.conf = b.identity, b.conf
        log.info("identities swapped between tracks %s and %s (%s): now %s / %s", a.key, b.key, why,
                 self.name(a.identity), self.name(b.identity))

    # ================================================================== per-frame update (detection thread)
    def update(self, ts: float, persons: list[PersonDet], faces: list[Face]):
        cfg = self.cfg
        recog_jobs, reid_jobs = [], []
        with self.lock:
            self._last_ts = max(self._last_ts, ts)
            # ---- 1. bodies
            seen, fresh = [], []
            for p in persons:
                s = self.subjects.get(p.track_id)
                if s is None:
                    s = self._new_subject(p.track_id, ts, "person")
                    s.first_box = p.box.copy()
                    fresh.append(s)
                s.box, s.pose, s.last_seen = p.box, p.kps, ts
                seen.append(s)
            # ---- 2. a new body track born where one just vanished is the same person (tracker id change)
            self._relink_bodies(fresh, {s.key for s in seen}, ts)
            for x in self.subjects.values():           # (deleted / merged by another thread meanwhile)
                if x.identity is not None and x.identity not in self.g.names:
                    self._clear_identity(x)
                    x.samples.clear()
                    x.recent.clear()
            # ---- 3. follow faces frame to frame
            self._track_faces(faces, ts)
            # ---- 4. attach faces to bodies: optimal one-to-one, sticky
            sticky = {fi: f.track.subject for fi, f in enumerate(faces)
                      if f.track.subject is not None and f.track.subject >= 0}
            amap, ambiguous, raw = associate_faces(persons, faces, sticky)
            pidx = {p.track_id: i for i, p in enumerate(persons)}
            taken = {persons[pi].track_id: fi for fi, pi in amap.items()}   # body -> the face assigned to it
            poses = [p.kps for p in persons if p.kps is not None]
            for f in faces:
                if f.ctx is not None and poses:
                    f.ctx.hand = hand_overlap(f.box, poses)
            # ---- 5. links (with hysteresis); the identity follows the face
            claimed: dict[int, Face] = {}
            named: set[int] = set()              # identities already carried by a face this frame
            for fi in sorted(range(len(faces)), key=lambda i: i not in amap):     # attached faces first
                f = faces[fi]
                ft: FaceTrack = f.track
                s = self.subjects.get(persons[amap[fi]].track_id) if fi in amap else None
                prev = self.subjects.get(ft.subject) if ft.subject is not None else None
                if s is not None and prev is not None and prev is not s:
                    if prev.kind == "face" or prev.last_seen != ts:
                        # the stray face got its body / its body track ended and the face carries on.
                        # Evidence is only merged when the two can be the same person: a body that holds
                        # someone else's verified name (their face is hidden) just hosts this face - the
                        # identity claim below moves the right state across without mixing the two people.
                        foreign = (ft.ident is not None and s.identity is not None and s.identity != ft.ident
                                   and s.source == "face")
                        if not foreign:
                            self._merge_into(prev, s)
                    else:
                        # both bodies are visible and the face now fits the other one better
                        if ft.pend_key == s.key:
                            ft.pend_n += 1
                        else:
                            ft.pend_key, ft.pend_n = s.key, 1
                        need = cfg.relink_frames_contact if (fi in ambiguous or self._in_contact(prev, ts)) \
                            else cfg.relink_frames
                        # stickiness is for close calls only: when the landmarks clearly say "the other
                        # body", the face moves at once
                        decisive = raw[fi, amap[fi]] - raw[fi, pidx[prev.key]] >= cfg.relink_decisive
                        if (not decisive and ft.pend_n < need and prev.key not in claimed
                                and taken.get(prev.key, fi) == fi and _center_in(f.box, prev.box)):
                            s = prev                             # keep the established link for now
                        else:
                            ft.pend_key, ft.pend_n = None, 0
                elif s is None:
                    if prev is not None and prev.kind == "face":
                        s = prev
                    elif (prev is not None and prev.last_seen == ts and prev.key not in claimed
                          and prev.key not in taken and _center_in(f.box, prev.box)):
                        s = prev                                 # weak frame, but the link is established
                    else:
                        s = self._new_face_subject(f, ts)        # a face with no body (close-up, lost body)
                        if prev is None:
                            prev = self._lost_body_near(f, ts)   # new face track where a body just vanished
                        if prev is not None and prev.last_seen != ts:
                            self._merge_into(prev, s)            # body track lost while the face is still here
                if s.key in claimed:                             # two faces on one body: the later one stands alone
                    s = self._new_face_subject(f, ts)
                if s.key == ft.pend_key or fi not in amap or (prev is not None and s is prev
                                                             and persons[amap[fi]].track_id == prev.key):
                    ft.pend_key, ft.pend_n = None, 0             # (the count is of consecutive frames)
                claimed[s.key] = f
                ft.subject = s.key
                f.subject = s.key
                self._motion(s, f, ts)
                s.face, s.face_ts, s.had_face = f, ts, True
                if s.kind == "face":
                    s.box, s.last_seen = f.box, ts
                    if s not in seen:
                        seen.append(s)
                self._claim(s, ft, ts, named)                    # the body carries its face's identity
            seen = [s for s in seen if s.key in self.subjects]

            # ---- 6. contact state: overlapping or confusable people
            self._mark_contact(seen, faces, ambiguous, ts)

            # ---- 7. remember what each face track carries
            for f in faces:
                s = self.subjects.get(f.track.subject)
                if s is None or s.identity is None or s.source != "face":
                    continue
                if f.track.ident == s.identity:
                    f.track.conf = s.conf
                elif f.track.ident is None and not self._in_contact(s, ts):
                    # a face on a verified body takes that name as its own - except while people overlap,
                    # when a new face in this body's box may be the other person's: then only a recognition
                    # result for this very face gives it the name (see on_face)
                    f.track.ident, f.track.conf = s.identity, s.conf

            # ---- people visible together are certainly different people (clustering constraint)
            vis = sorted({x.identity for x in seen if x.identity is not None})
            for i, a in enumerate(vis):
                for b in vis[i + 1:]:
                    if (a, b) not in self._cooccur_seen:
                        self._cooccur_seen.add((a, b))
                        self.g.add_cooccur(a, b)
            for x in seen:
                if x.identity is None:
                    for ident in vis:
                        if (x.tracklet, ident) not in self._conflict_seen:
                            self._conflict_seen.add((x.tracklet, ident))
                            self.g.add_tracklet_conflict(x.tracklet, ident)

            # ---- schedule recognition
            for s in seen:
                f = s.face if s.face_ts == ts else None
                gd = self.guide
                guided = f is not None and gd is not None and gd.active and self._guided(s)
                if guided:
                    gd.on_pose(f.yaw, f.pitch, ts)      # live head pose for the UI, every frame
                if f is None or f.chip is None or s.recog_pending or \
                        (f.recog_q if f.recog_q >= 0 else f.quality) < cfg.q_min_recog:
                    continue
                confident = s.identity is not None and s.source == "face" and s.conf >= cfg.t_accept
                interval = cfg.recog_interval_known if confident else cfg.recog_interval_unknown
                if confident and self._in_contact(s, ts):
                    interval = cfg.recog_interval_contact       # keep checking who is who while people overlap
                if guided and gd.wants(f.yaw, f.pitch):
                    interval = 0.1                      # the user is holding a pose we need: recognise it now
                if ts - s.last_recog_req >= interval:
                    s.last_recog_req = ts
                    s.recog_pending += 1
                    recog_jobs.append(RecogJob(s.key, f, ts, self.gen))

            # ---- schedule body re-id (only unoccluded, reasonably sized bodies)
            if cfg.use_reid:
                for s in seen:
                    if s.kind != "person" or s.reid_pending or ts - s.last_reid_req < cfg.reid_interval:
                        continue
                    b = s.box
                    if (b[3] - b[1]) < 96 or (b[2] - b[0]) < 32:
                        continue
                    if any(o is not s and o.kind == "person" and _iou(b, o.box) > 0.25 for o in seen):
                        continue
                    s.last_reid_req, s.reid_pending = ts, True
                    reid_jobs.append(ReidJob(s.key, b.copy(), ts, self.gen))

            self._retire(ts)
            views = [self._view(s, ts) for s in seen if not self._is_ghost(s, seen, ts)]
        return views, recog_jobs, reid_jobs

    # ------------------------------------------------------------------ step helpers
    def _relink_bodies(self, fresh: list[Subject], seen_keys: set[int], ts: float):
        """New body tracks vs bodies that vanished in the last moments: same place + same pose = same person."""
        cfg = self.cfg
        lost = [o for o in self.subjects.values()
                if o.kind == "person" and o.key not in seen_keys and o.box is not None
                and 0.0 < ts - o.last_seen <= cfg.relink_window]
        if not fresh or not lost:
            return
        S = np.zeros((len(fresh), len(lost)), np.float32)
        for i, n in enumerate(fresh):
            for j, o in enumerate(lost):
                iou, k = _iou(n.box, o.box), oks(n.pose, o.pose, o.box)
                if iou >= 0.3 or k >= 0.5:
                    S[i, j] = 0.6 * iou + 0.4 * k
        for i, j in assign_max(S, 0.25).items():
            log.debug("body track %s continues as %s (%.2f)", lost[j].key, fresh[i].key, S[i, j])
            self._merge_into(lost[j], fresh[i])

    def _track_faces(self, faces: list[Face], ts: float):
        self.face_tracks = {k: t for k, t in self.face_tracks.items() if ts - t.ts <= self.cfg.face_track_age}
        tracks = list(self.face_tracks.values())
        matched: dict[int, int] = {}
        if faces and tracks:
            S = np.zeros((len(faces), len(tracks)), np.float32)
            for i, f in enumerate(faces):
                w = float(f.box[2] - f.box[0]) + 1e-6
                iod = max(float(np.linalg.norm(f.kps[1] - f.kps[0])), 0.25 * w)   # (profile: eyes collapse)
                for j, t in enumerate(tracks):
                    r = w / (float(t.box[2] - t.box[0]) + 1e-6)
                    if not 0.6 < r < 1.67:
                        continue                       # a face does not change size by half between frames
                    iou = _iou(f.box, t.box)
                    ld = float(np.linalg.norm(f.kps - t.kps, axis=1).mean()) / iod
                    if iou > 0.3 or ld < 0.8:          # same place, same shape: not the neighbour's face
                        S[i, j] = 0.6 * iou + 0.4 * max(0.0, 1 - ld / 0.8)
            matched = assign_max(S, 0.12)
        for i, f in enumerate(faces):
            if i in matched:
                t = tracks[matched[i]]
                t.box, t.kps, t.ts = f.box, f.kps, ts
            else:
                self._ft_id += 1
                t = FaceTrack(self._ft_id, f.box, f.kps, ts, ts)
                self.face_tracks[t.id] = t
            f.track = t

    def _lost_body_near(self, f: Face, ts: float) -> Subject | None:
        """A body that vanished moments ago whose face was right where this (new) face track appeared."""
        best, bd = None, 1.5 * float(f.box[2] - f.box[0])
        for o in self.subjects.values():
            if o.kind != "person" or o.last_seen == ts or o.face is None or ts - o.face_ts > self.cfg.relink_window:
                continue
            d = float(np.hypot((f.box[0] + f.box[2] - o.face.box[0] - o.face.box[2]) / 2,
                               (f.box[1] + f.box[3] - o.face.box[1] - o.face.box[3]) / 2))
            if d < bd:
                best, bd = o, d
        return best

    def _claim(self, s: Subject, ft: FaceTrack, ts: float, named: set[int]):
        """The face track is the identity anchor. Whatever body the face is attached to this frame carries
        the face's identity; the state that body held goes to whoever held the face's identity before (the
        usual case: two bodies exchanged ids) or, when nobody did, into memory - never overwritten."""
        x = ft.ident
        if x is None:
            return
        if x not in self.g.names:                      # deleted / merged away meanwhile
            ft.ident, ft.conf = None, 0.0
            return
        if x in named:                                 # another face already carries this name this frame:
            if s.identity != x:                        # this track's label is stale; recognition will redo it
                ft.ident, ft.conf = None, 0.0
            return
        named.add(x)
        if s.identity == x:
            return
        o = next((o for o in self.subjects.values() if o is not s and o.identity == x), None)
        if o is not None:
            self._swap_identity(o, s, ts, "the name follows the face", relabel=False)
            o.body, s.body = s.body, o.body            # what a person looks like goes with their name
            s.source = "face"
            gd = self.guide
            if gd is not None and gd.subject_key in (o.key, s.key):
                gd.subject_key = s.key if gd.subject_key == o.key else o.key
            return
        if s.identity is not None and s.source == "face":
            # a verified person whose face is hidden right now: remembered, so they come back by face or body
            self.memory.append(Memory(s.identity, s.anon, s.conf, s.source, list(s.body), list(s.samples)[-24:],
                                      s.box.copy(), ts))
        if s.identity is not None:
            s.identity, s.source, s.conf = None, None, 0.0
            s.samples.clear()
            s.recent.clear()
            s.body = []                                # (those were the remembered person's clothes)
        if not self._assign(s, x, ft.conf * 0.95, "face", ts):
            ft.ident, ft.conf = None, 0.0

    def _mark_contact(self, seen: list[Subject], faces: list[Face], ambiguous: set[int], ts: float):
        bodies = [s for s in seen if s.kind == "person"]
        for i, a in enumerate(bodies):
            for b in bodies[i + 1:]:
                if _iou(a.box, b.box) > self.cfg.contact_iou:
                    a.contact_ts = b.contact_ts = ts
        for fi, f in enumerate(faces):
            s = self.subjects.get(f.subject) if f.subject is not None else None
            if s is None:
                continue
            if fi in ambiguous or (f.ctx is not None and f.ctx.intrusion > 0.0):
                s.contact_ts = s.close_ts = ts
        for i, f in enumerate(faces):                      # heads close together
            for g in faces[i + 1:]:
                wf = ((f.box[2] - f.box[0]) + (g.box[2] - g.box[0])) / 2
                d = np.hypot((f.box[0] + f.box[2] - g.box[0] - g.box[2]) / 2, (f.box[1] + f.box[3] - g.box[1] - g.box[3]) / 2)
                if d < 1.5 * wf:
                    for x in (f, g):
                        s = self.subjects.get(x.subject) if x.subject is not None else None
                        if s is not None:
                            s.contact_ts = s.close_ts = ts

    def _is_ghost(self, s: Subject, seen: list[Subject], ts: float) -> bool:
        """A brand-new, faceless, unidentified body box sitting on top of an established one is almost always
        a duplicate detection of the same person: don't draw it."""
        if s.kind != "person" or s.identity is not None or s.had_face or ts - s.first_seen > 1.5:
            return False
        return any(o is not s and o.kind == "person" and o.first_seen < s.first_seen and _iou(s.box, o.box) > 0.6
                   for o in seen)

    @staticmethod
    def _motion(s: Subject, f: Face, ts: float):
        """Eye-midpoint speed in inter-ocular distances per 1/30 s (motion blur predictor)."""
        if f.ctx is None or s.face is None or ts <= s.face_ts or ts - s.face_ts > 0.25:
            return
        iod = float(np.linalg.norm(f.kps[1] - f.kps[0])) + 1e-6
        d = float(np.linalg.norm((f.kps[0] + f.kps[1]) / 2 - (s.face.kps[0] + s.face.kps[1]) / 2))
        f.ctx.motion = d / iod / ((ts - s.face_ts) * 30.0)

    def _retire(self, ts: float):
        cfg = self.cfg
        for k, s in list(self.subjects.items()):
            grace = cfg.subject_grace if s.kind == "person" else 1.0
            if ts - s.last_seen <= grace:
                continue
            del self.subjects[k]
            if s.identity is not None or len(s.samples) >= 2 or len(s.body) >= 1:
                self.memory.append(Memory(s.identity, s.anon, s.conf, s.source, list(s.body), list(s.samples)[-24:],
                                          s.box, s.last_seen))
        self.memory = [m for m in self.memory if ts - m.last_seen < cfg.memory_seconds]

    def _view(self, s: Subject, ts: float) -> View:
        f = s.face if s.face_ts == ts else None
        if s.identity is not None and not self.g.hidden.get(s.identity):
            label = self.name(s.identity)
            ck = s.identity
        else:
            label = f"Unknown #{s.anon}"
            ck = -s.anon
        detail = ""
        if s.identity is None and s.last_score is not None and s.last_score[1] > 0.15:
            detail = f"~{self.name(s.last_score[0])} {s.last_score[1]:.2f}"
        ident = s.identity if not self.g.hidden.get(s.identity) else None
        contact = self._in_contact(s, ts)
        # While people overlap, a face that turns up in a named body's box is only shown under that name once
        # the face itself carries it (recognised, or followed from before). Until then the name stays on the
        # body: better no name on a face than someone else's.
        own = not (f is not None and contact and s.identity is not None
                   and getattr(f.track, "ident", None) != s.identity)
        return View(s.key, s.kind, s.box, s.pose, f, label, ident, s.conf, s.source, ck, detail,
                    bool(ident is not None and self.g.auto.get(ident)), contact, own)

    def on_face_dropped(self, job: RecogJob):
        with self.lock:
            if job.gen != self.gen:
                return
            s = self.subjects.get(job.key)
            if s is not None:
                s.recog_pending = max(0, s.recog_pending - 1)

    def on_body_dropped(self, job: ReidJob):
        with self.lock:
            if job.gen != self.gen:
                return
            s = self.subjects.get(job.key)
            if s is not None:
                s.reid_pending = False

    # ================================================================== recognition results (recognition thread)
    def on_face(self, job: RecogJob, ada, arc, norm: float):
        cfg = self.cfg
        with self.lock:
            if job.gen != self.gen:
                return
            f = job.face
            ft: FaceTrack | None = getattr(f, "track", None)
            # the face may have been re-attached since the job was queued: follow the face
            s = self.subjects.get(ft.subject) if ft is not None and ft.subject in self.subjects else None
            orig = self.subjects.get(job.key)
            if orig is not None:
                orig.recog_pending = max(0, orig.recog_pending - 1)
            if s is None:
                s = orig
            if s is None:
                return
            ts = job.ts
            smp = Sample(ada, arc, f.quality, ts, f.chip, norm, f.yaw, f.pitch, f.ctx,
                         f.ctx is None or f.ctx.veto(cfg) is None)
            if self.curator is not None:
                self.curator.cam.observe_q(smp.q)

            # ---- identity-aware routing: does this face clearly read as another visible person?
            if self._route(s, ft, f, smp, ts):
                return

            gd = self.guide
            if gd is not None and gd.active and self._guided(s):
                gd.offer(smp, ts)
            s.samples.append(smp)
            s.recent.append(smp)
            contact = self._in_contact(s, ts)
            close = self._faces_close(s, ts)

            excl = self._held_by_others(s, ts)
            m1 = self.g.match(ada, arc, exclude=excl)
            if m1:
                s.last_score = (m1.identity, m1.score)
            tada, tarc = s.template()
            mt = self.g.match(tada, tarc, exclude=excl)

            if s.identity is None or s.source != "face":
                cand = None
                if mt and len(s.samples) >= 2 and mt.score >= cfg.t_accept and mt.score - mt.second >= cfg.t_margin:
                    cand = (mt.identity, mt.score)
                elif m1 and m1.score >= cfg.t_strong and m1.score - m1.second >= cfg.t_margin:
                    cand = (m1.identity, m1.score)
                if cand:
                    prev, prev_src = s.identity, s.source
                    if self._assign(s, cand[0], cand[1], "face", ts):
                        if prev is None:
                            self._event(f"Recognised {self.name(cand[0])} ({cand[1]:.2f})")
                        elif prev != cand[0]:
                            self._event(f"Face corrected {self.name(prev)} -> {self.name(cand[0])}")
                        # samples before a body-inherited identity might be someone else's; keep consistent ones
                        if prev_src in ("body", "memory") and prev != cand[0]:
                            s.samples = deque([x for x in s.samples
                                               if self.g.score_for(cand[0], x.ada, x.arc) > cfg.t_keep], maxlen=48)
                elif s.identity is not None and not contact and \
                        sum(1 for x in s.recent if x.q >= cfg.q_min_recog and x.clean) >= 3:
                    # body-inherited identity: does the face contradict it? (judged on decent views only)
                    rada, rarc = s.template([x for x in s.recent if x.q >= cfg.q_min_recog and x.clean])
                    cur = self.g.score_for(s.identity, rada, rarc)
                    if cur < cfg.t_reject:
                        self._event(f"Face contradicts body re-id ({self.name(s.identity)} {cur:.2f}); dropping")
                        self._clear_identity(s)
                        s.samples = deque(s.recent, maxlen=48)
                if s.identity is None and not close:
                    self._maybe_pool(s, smp, ts, f)
            elif self.g.count(s.identity) == 0:
                # just named; its first templates are still in the curator - keep the name, keep learning
                self._maybe_learn(s, smp, m1, ts, bootstrap=True)
            else:
                # verified identity: track recent evidence, switch/drop only on consistent contradiction
                rada, rarc = s.template(s.recent)
                cur = self.g.score_for(s.identity, rada, rarc)
                s.conf = 0.7 * s.conf + 0.3 * max(cur, 0.0)
                mr = self.g.match(rada, rarc, exclude=excl)
                good_recent = sum(1 for x in s.recent if x.q >= 0.4 and x.clean)
                if (mr and mr.identity != s.identity and len(s.recent) >= 3 and mr.score >= cfg.t_accept
                        and mr.score - cur >= cfg.t_switch_margin):
                    old = s.identity
                    if self._assign(s, mr.identity, mr.score, "face", ts):
                        self._event(f"Track {s.key}: {self.name(old)} -> {self.name(mr.identity)} (id switch)")
                        s.samples = deque(s.recent, maxlen=48)
                elif good_recent >= 3 and len(s.recent) >= 4 and cur < cfg.t_reject and not contact:
                    # (never while people overlap: a degraded or mis-attached face is not evidence of absence)
                    self._event(f"Track {s.key}: no longer matches {self.name(s.identity)} ({cur:.2f})")
                    self._clear_identity(s)
                    s.samples = deque(s.recent, maxlen=48)
                    s.anon = self._next_anon()
                elif not close:
                    self._maybe_learn(s, smp, m1, ts)
            if ft is not None and ft.subject == s.key:
                if s.identity is None or s.source != "face":
                    ft.ident, ft.conf = None, 0.0
                elif ft.ident == s.identity or self.g.count(s.identity) == 0 or \
                        self.g.score_for(s.identity, ada, arc) >= cfg.t_keep:
                    ft.ident, ft.conf = s.identity, s.conf      # (this very face reads as that person)

    def _route(self, s: Subject, ft: FaceTrack | None, f: Face, smp: Sample, ts: float) -> bool:
        """If this sample confidently reads as identity Y while another visible subject `o` holds Y, then
        either the face is attached to the wrong body, or the two bodies carry each other's names.
        Returns True when the sample was consumed here."""
        cfg = self.cfg
        m = self.g.match(smp.ada, smp.arc)
        if m is None or m.score < cfg.t_accept or m.score - m.second < cfg.t_margin or m.identity == s.identity:
            s.route_n, s.route_id = 0, None
            return False
        o = self._holder(m.identity, ts, exclude=s)
        if o is None:
            s.route_n, s.route_id = 0, None
            return False
        s.route_n = s.route_n + 1 if s.route_id == m.identity else 1
        s.route_id = m.identity
        o_has_own_face = o.face is not None and o.face_ts >= ts - 0.2 and o.face is not f \
            and getattr(o.face, "track", None) is not ft
        if o_has_own_face:
            # `o` shows its own face too, and two faces cannot both be Y.
            if s.identity is not None and o.route_id == s.identity and o.route_n >= 1:
                # ... and o's face reads as s: the two simply carry each other's names
                self._swap_identity(s, o, ts, "each face reads as the other")
                s.samples.append(smp)
                s.recent.append(smp)
                return True
            if s.route_n >= 4:
                # persistent: whose claim on Y is stronger - this face, or o's own recent faces?
                rada, rarc = o.template(o.recent)
                o_cur = self.g.score_for(m.identity, rada, rarc) if rada is not None else -1.0
                if m.score > o_cur + cfg.t_switch_margin:
                    self._event(f"{self.name(m.identity)}: moved from track {o.key} to {s.key}")
                    self._clear_identity(o)
                    o.samples = deque(o.recent, maxlen=48)
                    s.samples.append(smp)
                    s.recent.append(smp)
                    s.identity, s.conf, s.source, s.assigned_ts = m.identity, m.score, "face", ts
                    s.route_n = 0
                    for t in self.face_tracks.values():
                        if t.subject == s.key:
                            t.ident, t.conf = (m.identity, m.score) if t is ft else (None, 0.0)
            return True     # either way this frame is not counted against `s`
        fits_o = o.box is not None and _center_in(f.box, o.box, 0.0)
        fits_s = s.kind == "face" or (s.box is not None and _center_in(f.box, s.box, 0.0))
        o.last_score = (m.identity, m.score)
        if fits_o and (self._in_contact(s, ts) or not fits_s) and s.kind == "person":
            # the face sits on o's body as well: it was attached to the wrong body. Hand it over.
            if ft is not None:
                ft.subject, ft.ident, ft.conf = o.key, o.identity, o.conf
                ft.pend_key, ft.pend_n = None, 0
            o.samples.append(smp)
            o.recent.append(smp)
            o.face, o.face_ts, o.had_face = f, ts, True
            if s.face is f:
                s.face = None
            f.subject = o.key
            s.route_n = 0
            log.debug("face of %s re-attached from track %s to %s", self.name(m.identity), s.key, o.key)
            return True
        if s.route_n >= cfg.swap_samples:
            # the face is on this body and keeps reading as Y: the bodies carry each other's names
            if s.kind == "face":
                # a face-only subject: it simply is Y; the faceless holder passes the name to it
                s.samples.append(smp)
                s.recent.append(smp)
                self._swap_identity(s, o, ts, "face reads as the other subject")
            else:
                self._swap_identity(s, o, ts, "face reads as the other subject")
                s.samples.append(smp)
                s.recent.append(smp)
            return True
        return True     # wait for confirmation; meanwhile the sample is not counted against `s`

    def _next_anon(self):
        self._anon += 1
        return self._anon

    def _maybe_learn(self, s: Subject, smp: Sample, m1, ts: float, bootstrap: bool = False):
        """Offer a confirmed person's sample to the judge (learning.py), rate-limited per identity."""
        cfg = self.cfg
        ident = s.identity
        if not cfg.learn_known:
            return
        if not bootstrap and (s.conf < cfg.t_harvest or m1 is None or m1.identity != ident):
            return
        if ts - self.last_harvest.get(ident, 0) < cfg.harvest_interval:
            return
        self.last_harvest[ident] = ts
        verdict = consider(self.g, cfg, ident, smp, "live", check_consistency=not bootstrap, curator=self.curator)
        log.debug("sample for %s: %s (templates %d)", self.name(ident), verdict, self.g.count(ident))

    def _footage_seen(self, face) -> bool:
        """Was this face, at this moment of the current video, already looked at by an earlier viewing (an
        earlier cut generation: before a replay / seek back)? Records it. Within one continuous playback
        (same generation) nothing is blocked, so a track that breaks and resumes pools as on the camera."""
        buckets = self._pooled_footage.setdefault(self.scene, {})
        b = int(round(face.media_pos / self.cfg.pool_interval))
        seen = any(gen != self.gen and _iou(face.box, box) > 0.3
                   for k in (b - 1, b, b + 1) for box, gen in buckets.get(k, ()))
        if not seen:
            buckets.setdefault(b, []).append((face.box.copy(), self.gen))
        return seen

    def _maybe_pool(self, s: Subject, smp: Sample, ts: float, face=None):
        """Unidentified face: keep good, novel, self-consistent samples for background clustering."""
        cfg = self.cfg
        if face is not None and face.media_pos is not None and self._footage_seen(face):
            return       # this moment of this video was looked at before (replay / seek back): not new evidence
        q_pool = self.curator.cam.q_pool() if self.curator is not None else cfg.q_pool
        if not cfg.group_unknowns or smp.q < q_pool or ts - s.last_pool < cfg.pool_interval or not smp.clean:
            return
        f = fuse(smp.ada, smp.arc)
        if len(s.samples) >= 3:
            tada, tarc = s.template()
            if float(f @ fuse(tada, tarc)) < cfg.tracklet_outlier:
                return   # doesn't look like the rest of this track (occlusion, blur, wrong association)
        if s.last_pool_vec is not None and float(f @ s.last_pool_vec) > 0.95:
            return       # near-identical to the previous pooled frame
        s.last_pool, s.last_pool_vec = ts, f
        self.g.pool_add(s.tracklet, ts, smp.ada, smp.arc, smp.q, smp.yaw, smp.pitch, smp.chip, self._wall0 + ts)
        if self.on_pool:
            self.on_pool()

    # ================================================================== body re-id results (re-id thread)
    def on_body(self, job: ReidJob, feat: np.ndarray):
        cfg = self.cfg
        with self.lock:
            if job.gen != self.gen:
                return
            s = self.subjects.get(job.key)
            if s is None:
                return
            s.reid_pending = False
            s.add_body(feat)
            if s.source == "face" or job.ts - s.first_seen > 20.0 or s.identity is not None:
                return
            self._try_reattach(s, job.ts)

    def _try_reattach(self, s: Subject, ts: float):
        """New track without face identity: is this someone we just lost or remember?"""
        cfg = self.cfg
        q = np.stack(s.body)
        cands = []
        for m in self.memory:
            if not m.body:
                continue
            if m.identity is not None and self._holder(m.identity, ts, exclude=s) is not None:
                continue
            cands.append(("mem", m, np.stack(m.body), m.last_box, m.last_seen))
        for o in self.subjects.values():
            if o is s or not o.body or ts - o.last_seen < 0.25 or o.last_seen > s.first_seen + 0.1:
                continue  # only tracks that vanished before this one appeared
            cands.append(("sub", o, np.stack(o.body), o.box, o.last_seen))
        if not cands:
            return
        scores = []
        for kind, obj, B, lbox, lseen in cands:
            sims = np.sort((q @ B.T).ravel())[::-1]
            sc = float(sims[: min(3, len(sims))].mean())
            gap = ts - lseen
            if gap < 3.0 and s.first_box is not None and lbox is not None:
                ctr_d = np.hypot(*(((s.first_box[:2] + s.first_box[2:]) - (lbox[:2] + lbox[2:])) / 2))
                if _iou(s.first_box, lbox) > 0.1 or ctr_d < (lbox[2] - lbox[0]) * 1.5:
                    sc += cfg.proximity_bonus
            scores.append(sc)
        order = np.argsort(scores)[::-1]
        best = scores[order[0]]
        second = scores[order[1]] if len(order) > 1 else 0.0
        if best < cfg.t_body or best - second < cfg.t_body_margin:
            return
        kind, obj = cands[order[0]][:2]
        if kind == "mem":
            self.memory.remove(obj)
            ident, anon, conf, samples = obj.identity, obj.anon, obj.conf, obj.samples
        else:
            del self.subjects[obj.key]
            ident, anon, conf, samples = obj.identity, obj.anon, obj.conf, list(obj.samples)
            for f in obj.body:
                s.add_body(f)
        s.anon = anon
        s.samples.extend(samples)
        if ident is not None:
            if self._assign(s, ident, min(conf, best), "body", ts):
                self._event(f"Re-identified {self.name(ident)} by appearance ({best:.2f}, track {s.key})")
        else:
            self._event(f"Re-attached Unknown #{anon} by appearance ({best:.2f}, track {s.key})")

    def reset_tracks(self):
        """The scene changed (camera switch): end every live subject, remembering who they were."""
        with self.lock:
            for s in self.subjects.values():
                if s.box is not None and (s.identity is not None or len(s.samples) >= 2 or len(s.body) >= 1):
                    # (no last box: across a cut, being at the same spot says nothing - see _try_reattach)
                    self.memory.append(Memory(s.identity, s.anon, s.conf, s.source, list(s.body),
                                              list(s.samples)[-24:], None, s.last_seen))
            self.subjects.clear()
            self.face_tracks.clear()
            self.gen += 1                  # results still in flight belong to the previous scene
            if self.guide is not None:
                self.guide.subject_key = None

    def enter_scene(self, key: str):
        """Switch identity memory to scene `key` (after reset_tracks): the previous scene's memory is kept
        for when it comes back - the people in the room are still there after watching a video."""
        with self.lock:
            if key == self.scene:
                return
            self._scenes[self.scene] = self.memory
            self.memory = self._scenes.pop(key, [])
            self.scene = key
            now = self._last_ts             # stashed scenes only age here (_retire prunes the current one)
            for k in list(self._scenes):
                self._scenes[k] = [m for m in self._scenes[k] if now - m.last_seen < self.cfg.memory_seconds]
                if not self._scenes[k]:
                    del self._scenes[k]

    def _all_memories(self):
        yield self.memory
        yield from self._scenes.values()

    def _drop_memory_of(self, ident: int):
        self.memory = [m for m in self.memory if m.identity != ident]
        for k in self._scenes:
            self._scenes[k] = [m for m in self._scenes[k] if m.identity != ident]

    # ================================================================== guided profile setup
    def _guided(self, s: Subject) -> bool:
        gd = self.guide
        if gd.subject_key is not None:
            if gd.subject_key not in self.subjects:
                gd.subject_key = None            # that track ended: follow the identity instead
            else:
                return s.key == gd.subject_key
        return s.identity == gd.ident

    def start_guide(self, ident: int, key: int | None = None):
        from .guide import GuidedEnrollment
        with self.lock:
            if ident not in self.g.names:
                return None
            if key is not None and key not in self.subjects:
                key = None
            self.guide = GuidedEnrollment(self.cfg, self.g, self.curator, ident, key)
            if key is not None:
                self.bind_guide(key)
            return self.guide

    def bind_guide(self, key: int) -> bool:
        """The user pointed at themselves: this body track is the person being set up."""
        with self.lock:
            gd, s = self.guide, self.subjects.get(key)
            if gd is None or s is None:
                return False
            if s.identity != gd.ident:
                ts = max(self.clock(), s.last_seen)
                other = self._holder(gd.ident, ts, exclude=s)
                if other is not None:
                    self._clear_identity(other)
                if not self._assign(s, gd.ident, 0.6, "face", ts):
                    return False
                s.samples.clear()
                s.recent.clear()
            gd.subject_key = key
            return True

    def identity_removed(self, ident: int, into: int | None = None):
        """The gallery identity `ident` was deleted (or merged into `into`): fix every live reference."""
        with self.lock:
            for s in self.subjects.values():
                if s.identity == ident:
                    if into is None:
                        self._clear_identity(s)
                        s.samples.clear()
                        s.recent.clear()
                    else:
                        s.identity = into
            for ft in self.face_tracks.values():
                if ft.ident == ident:
                    ft.ident, ft.conf = into, (ft.conf if into is not None else 0.0)
            if into is None:
                self._drop_memory_of(ident)
            else:
                for mem in self._all_memories():
                    for m in mem:
                        if m.identity == ident:
                            m.identity = into
            if self.guide is not None and self.guide.ident == ident:
                if into is None:
                    self.guide.stop()
                    self.guide = None
                else:
                    self.guide.ident = into

    def stop_guide(self):
        with self.lock:
            if self.guide is not None:
                self.guide.stop()
            self.guide = None

    # ================================================================== user actions
    def name_subject(self, key: int, name: str) -> str:
        with self.lock:
            s = self.subjects.get(key)
            if s is None:
                return "subject gone"
            existing = self.g.find(name)
            if s.identity is not None and existing is None:
                old = self.name(s.identity)
                self.g.rename(s.identity, name)
                return f"Renamed {old} -> {name}"
            if s.identity is not None and existing is not None and existing != s.identity:
                old = s.identity
                self.g.merge(old, existing, self.cfg.max_templates)
                self.identity_removed(old, into=existing)
                return f"Merged into {name}"
            if not s.samples:
                return "no face samples yet - look at the camera"
            clean = [x for x in s.samples if x.clean and x.q >= self.cfg.q_min_template] or \
                [x for x in s.samples if x.clean]
            if not clean:
                return "no clean face photos yet - look at the camera"
            ident = existing if existing is not None else self.g.add_identity(name)
            for x in select_initial(clean, self.cfg.enroll_templates, self.cfg.template_diversity):
                if self.curator is not None:
                    self.curator.submit(ident, x, "manual")
                else:
                    self.g.add_template(ident, x.ada, x.arc, x.q, x.chip, "manual", self.cfg.max_templates,
                                        x.yaw, x.pitch)
            self._assign(s, ident, 0.6, "face", max(self.clock(), s.last_seen))
            return f"Enrolled {name}"

    def forget_subject(self, key: int) -> str:
        with self.lock:
            s = self.subjects.get(key)
            if s is None or s.identity is None:
                return "nothing to forget"
            ident, nm = s.identity, self.name(s.identity)
            self.g.delete(ident)
            for o in self.subjects.values():
                if o.identity == ident:
                    self._clear_identity(o)
                    o.samples.clear()
            self._drop_memory_of(ident)
            return f"Deleted {nm} from the database"

    def stats(self):
        with self.lock:
            return dict(subjects=len(self.subjects), memory=len(self.memory))

"""Scene contracts shared by the detector, places, zones, behaviours and the UI (docs/EXTENSIONS_SPEC.md §9.4, §19).

    SceneObject / SceneResult   detections of one scene pass, boxes normalised to the DISPLAY frame
    Landmark / Placement        places stored in REFERENCE (unmirrored sensor) space / mapped into the current frame
    VocabSource                 what the detector should look for (implemented by scene.vocab.VocabStore)
    StaticVocab                 fixed VocabSource: from_cfg = §19.2 default active set, catalog = setup-time list
    scene_vocab_list, default_active_names, required_names, vocab_hash, place_scene_key, slugify

Coordinate convention: landmarks are stored normalised in reference, UNMIRRORED space. Display coordinates are
mirror_x(apply_H(H, p)) when the camera is mirrored, else apply_H(H, p).

numpy + stdlib (+ faceengine.redact) only: no cv2, no engine import.
"""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

import numpy as np

from ..redact import is_safe_value, is_secret_param


def _ro(a, shape_tail: tuple[int, ...] | None = None) -> np.ndarray:
    """A float32 read-only copy (optionally reshaped to (-1, *shape_tail))."""
    arr = np.array(a, dtype=np.float32)
    if shape_tail is not None:
        arr = arr.reshape((-1, *shape_tail))
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True, slots=True, eq=False)
class SceneObject:
    cls: str                              # class (vocabulary entry) name
    conf: float
    box: np.ndarray                       # (4,) normalised display xyxy (writeable=False)
    poly: np.ndarray | None = None        # normalised Nx2 (proposal passes only)

    def __post_init__(self):
        object.__setattr__(self, "box", _ro(self.box).reshape(4))
        if self.poly is not None:
            object.__setattr__(self, "poly", _ro(self.poly, (2,)))
        object.__setattr__(self, "conf", float(self.conf))

    @property
    def center(self) -> tuple[float, float]:
        b = self.box
        return float(b[0] + b[2]) * 0.5, float(b[1] + b[3]) * 0.5


@dataclass(frozen=True, eq=False)
class SceneResult:
    src_id: int                           # id(res.src) of the camera the frame came from
    idx: int
    ts: float                             # source clock of the analysed frame
    wall: float
    size: tuple[int, int]                 # (w, h) of the analysed frame
    objects: tuple[SceneObject, ...]
    ms: float                             # inference + decode time


@dataclass(eq=False)
class Landmark:
    id: str
    name: str
    kind: str                             # door | zone | couch | bed | fridge | line | desk | ...
    poly: np.ndarray | None               # REFERENCE space, normalised, UNMIRRORED (Nx2)
    line: np.ndarray | None = None        # 2x2, reference space (door threshold / tripwire)
    inside: str = "left"                  # side of the directed line p0->p1 that is "in"
    anchor: str = "feet"                  # feet | hips | center
    zone: bool = True
    crossing: bool = False
    dwell_s: float = 0.0
    source: str = "manual"                # manual | detector
    cls: str = ""                         # detector class it was proposed from
    conf: float = 0.0
    confirmed: bool = True
    needs_review: bool = False
    created: float = 0.0
    updated: float = 0.0

    _FIELDS = ("id", "name", "kind", "poly", "line", "inside", "anchor", "zone", "crossing", "dwell_s", "source",
               "cls", "conf", "confirmed", "needs_review", "created", "updated")

    def to_dict(self) -> dict:
        """JSON-safe dict in the places-file layout (§10.5)."""
        d: dict = {}
        for k in self._FIELDS:
            v = getattr(self, k)
            if isinstance(v, np.ndarray):
                v = [[round(float(x), 6) for x in row] for row in np.asarray(v, float).reshape(-1, 2)]
            d[k] = v
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Landmark":
        kw = {k: d[k] for k in cls._FIELDS if k in d}
        for k in ("poly", "line"):
            if kw.get(k) is not None:
                kw[k] = np.asarray(kw[k], np.float32).reshape(-1, 2)
        kw.setdefault("poly", None)
        return cls(**kw)


@dataclass(frozen=True, eq=False)
class Placement:
    """Landmarks mapped into the CURRENT display frame; swapped by reference, never mutated."""
    version: int
    scene: str
    H: np.ndarray                         # 3x3 reference -> current (unmirrored, normalised)
    mirror: bool
    status: str                           # ok | moved | lost | unaligned
    polys: dict[str, np.ndarray] = field(default_factory=dict)    # id -> normalised display Nx2
    lines: dict[str, np.ndarray] = field(default_factory=dict)    # id -> normalised display 2x2
    landmarks: tuple[Landmark, ...] = ()                         # confirmed only

    def kind_of(self, id: str) -> str:
        for lm in self.landmarks:
            if lm.id == id:
                return lm.kind
        return ""

    def get(self, id: str) -> Landmark | None:
        for lm in self.landmarks:
            if lm.id == id:
                return lm
        return None


# ---------------------------------------------------------------------------------------------- vocabulary
@runtime_checkable
class VocabSource(Protocol):
    """What the scene detector looks for (implemented by scene.vocab.VocabStore, §19.2).

    active()        -> (names, emb_keys): the ACTIVE classes in a deterministic order, with one opaque embedding
                       key per class (the detector's class index i is names[i])
    active_hash()   -> short hash over the names and their embeddings: it goes into the ONNX stem
    version         bumps on every change (watchers rebuild / reload on change)
    conf_for(name)  per-class confidence threshold, None = cfg.scene_conf
    """
    version: int

    def active(self) -> tuple[list[str], list[str]]: ...

    def active_hash(self) -> str: ...

    def conf_for(self, name: str) -> float | None: ...


class StaticVocab:
    """A fixed VocabSource: the fallback when scene.vocab is unavailable, and a test double. Its hash equals
    vocab_hash(names) (the pre-§19 ONNX naming).

        StaticVocab.from_cfg(cfg)   the §19.2 DEFAULT ACTIVE set (what a VocabStore with an empty vocab.json
                                    activates), so the detector runs the same classes with or without scene.vocab
        StaticVocab.catalog(cfg)    the whole built-in catalog (scene_vocab_list), for setup-time precompute"""

    def __init__(self, names, conf: dict[str, float] | None = None, version: int = 0):
        self.names = _unique(names)
        self.conf = dict(conf or {})
        self.version = version

    @classmethod
    def from_cfg(cls, cfg) -> "StaticVocab":
        return cls(default_active_names(cfg))

    @classmethod
    def catalog(cls, cfg) -> "StaticVocab":
        return cls(scene_vocab_list(cfg))

    def active(self) -> tuple[list[str], list[str]]:
        return list(self.names), list(self.names)

    def active_hash(self) -> str:
        return vocab_hash(self.names)

    def conf_for(self, name: str) -> float | None:
        return self.conf.get(name)

    def entries(self) -> list[dict]:
        return [{"id": n, "name": n, "kind": "builtin", "enabled": True, "events": False, "conf": self.conf.get(n)}
                for n in self.names]


def vocab_entry(vocab, name: str) -> dict | None:
    """The vocabulary entry dict for a class name, if the source exposes `entry_for(name)` (VocabStore: O(1)) or
    `entries()` (the VocabSource protocol requires neither). Never raises."""
    ef = getattr(vocab, "entry_for", None)
    if ef is not None:
        try:
            e = ef(name)
            return e if isinstance(e, dict) else None
        except Exception:
            return None
    fn = getattr(vocab, "entries", None)
    if fn is None:
        return None
    try:
        for e in fn():
            if isinstance(e, dict) and e.get("name") == name:
                return e
    except Exception:
        return None
    return None


def _split(v) -> list[str]:
    if isinstance(v, (list, tuple)):
        return [str(s).strip() for s in v if str(s).strip()]
    return [s.strip() for s in str(v or "").split(",") if s.strip()]


def _unique(names) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for n in _split(names):
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def scene_vocab_list(cfg) -> list[str]:
    """Ordered unique: scene_vocab + landmark_classes + holding_classes (the setup-time catalog; at runtime the
    active set comes from the VocabStore)."""
    return _unique(_split(cfg.scene_vocab) + _split(cfg.landmark_classes) + _split(cfg.holding_classes))


REQUIRED_EXTRA: tuple[str, ...] = ("cell phone",)     # phone_use needs it (§19.2 "phone for phone_use")


def required_names(cfg) -> list[str]:
    """Classes places/behaviours need, always ACTIVE (§19.2): landmark_classes + holding_classes + cell phone."""
    return _unique(_split(getattr(cfg, "landmark_classes", "")) + _split(getattr(cfg, "holding_classes", ""))
                   + list(REQUIRED_EXTRA))


def default_active_names(cfg) -> list[str]:
    """The §19.2 default ACTIVE set: unique(scene_vocab_on + required classes), order kept. Over vocab_max, the
    optional classes beyond the cap are dropped; required classes are never dropped ("always included")."""
    on = _split(getattr(cfg, "scene_vocab_on", "") or "")
    req = required_names(cfg)
    names = _unique(on + req)
    cap = int(getattr(cfg, "vocab_max", 0) or 0)
    if cap > 0 and len(names) > cap:
        req_set = set(req)
        n_opt = max(0, cap - len(req))
        opt_kept = set([n for n in names if n not in req_set][:n_opt])
        names = [n for n in names if n in req_set or n in opt_kept]
    return names


def vocab_hash(names) -> str:
    return hashlib.sha1("\n".join(names).encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------------------------- scene keys
def slugify(s: str, sep: str = "-") -> str:
    """Lowercase ASCII-ish slug: runs of anything but letters/digits become `sep`, trimmed."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^0-9a-z]+", sep, s.lower()).strip(sep)


def _public_query(query: str) -> str:
    """The query with secret parameters (redact.is_secret_param names, `${VAR}` / masked values) removed and the
    rest sorted, so NVR channels selected by query (?channel=2&subtype=0) stay apart without keying on secrets."""
    keep: list[str] = []
    for part in re.split(r"[&;]", query or ""):
        if not part:
            continue
        k, _, v = part.partition("=")
        if is_secret_param(k) or "${" in v or (v and is_safe_value(v)):
            continue
        keep.append(f"{k.lower()}={v}")
    return "&".join(sorted(keep))


def _stream_key(source: str) -> str:
    """host + path + public query of a URL, userinfo stripped. Never raises (a URL urlsplit rejects falls back to
    a regex split)."""
    try:
        u = urlsplit(source)
        host = u.netloc.rpartition("@")[2].lower()         # userinfo (and ${VAR} templates of it) stripped
        path, query = u.path, u.query
    except ValueError:                                     # "rtsp://[fe80::1/x", NFKC-invalid netlocs, ...
        rest = source.partition("://")[2]
        rest, _, query = rest.partition("?")
        query = query.partition("#")[0]
        rest = rest.partition("#")[0]
        if "@" in rest:                                    # userinfo up to the LAST '@' (as redact does)
            rest = rest.rpartition("@")[2]
        host, slash, path = rest.partition("/")
        host, path = host.lower(), slash + path
    q = _public_query(query)
    return host + path + ("?" + q if q else "")


def place_scene_key(cam) -> str:
    """Which places file a source uses (NOT camera.scene_key, which is "live" for every camera and stream):

        local camera  "cam-" + slug(cam.name)  (device name; falls back to the index)
        stream        "net-" + sha1(host + path + public query)[:10]  (userinfo and secret query params stripped,
                      the other params sorted: NVR channels selected by ?channel=N get separate files)
        file          "file-" + sha1(normcase(abspath))[:10]

    Never contains credentials; never raises. Duck-typed: needs cam.source (and cam.name when present)."""
    source = str(getattr(cam, "source", "") or "").strip().partition("|sim=")[0]
    if source.isdigit() or not source:
        return "cam-" + (slugify(getattr(cam, "name", "") or "") or source or "0")
    if "://" in source:
        return "net-" + hashlib.sha1(_stream_key(source).encode("utf-8", "replace")).hexdigest()[:10]
    try:
        path = os.path.normcase(os.path.abspath(source))
    except (ValueError, OSError):                          # e.g. an embedded NUL
        path = source
    return "file-" + hashlib.sha1(path.encode("utf-8", "replace")).hexdigest()[:10]

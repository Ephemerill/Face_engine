"""The editable object vocabulary: built-in toggles, custom words and drag-a-box visual prompts (docs/EXTENSIONS_SPEC.md
§19.1-19.2). VocabStore implements scene.types.VocabSource.

    data/vocab/vocab.json         {"version": 1, "entries": [...]}: builtin overrides (only toggled ones), text and
                                  visual entries; atomic save (.tmp -> os.replace), previous file kept as .bak
    data/vocab/<id>_<n>.jpg/.npy  visual examples: the still the box was drawn on, and its embedding (written by the
                                  `python -m faceengine.scene.embed visual` subprocess)
    models/_cache/yoloe/pe/text_<sha1(model+term)[:12]>.npy     cached text embeddings (one per model + term)

Every class is ONE embedding vector (text: the cached text embedding; visual: the L2-normalised mean of the example
embeddings), so the detector is the same exported ONNX whatever the mix. A class is ACTIVE when it is enabled (or
required by places / behaviours) AND its embedding exists: active() / active_hash() therefore always describe a
vocabulary that can be built, in a fresh process too. Missing embeddings are computed by scene.rebuild.VocabRebuilder,
which also records per-entry runtime states ("pending" / "needs setup: <cmd>" / "error: ...") for the UI.

Locks: `lock` guards the in-memory state only and is never held during IO (JSON / JPEG writes, stat, hashing);
`_io_lock` serialises writers (saves, visual adds). `version` bumps on every change that can alter what is detected.

numpy + stdlib (+ scene.types); cv2 is imported lazily (visual stills and thumbnails only).
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import secrets
import shutil
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np

from ..config import MODELS
from .types import REQUIRED_EXTRA, _split, _unique, required_names, scene_vocab_list

log = logging.getLogger("faceengine.vocab")

FORMAT = 1
NAME_MAX = 40
KINDS = ("builtin", "text", "visual")
STILL_MAX_W = 1920                   # visual stills wider than this are downscaled (boxes are normalised)
CLIP_INSTALL_CMD = r"uv pip install --python .venv\Scripts\python.exe git+https://github.com/ultralytics/CLIP.git"
NEEDS_SETUP = "needs setup: " + CLIP_INSTALL_CMD
PE_DIR = MODELS / "_cache" / "yoloe" / "pe"


# ---------------------------------------------------------------------------------------------- helpers (pure)
def text_emb_name(model: str, term: str) -> str:
    """File name of a cached text embedding: text_<sha1(model + term)[:12]>.npy (shared with setup_models)."""
    return "text_" + hashlib.sha1((str(model) + str(term)).encode("utf-8")).hexdigest()[:12] + ".npy"


def l2n(v) -> np.ndarray:
    """(D,) float32 unit vector (a zero / non-finite vector raises ValueError)."""
    a = np.asarray(v, np.float32).reshape(-1)
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n <= 1e-12:
        raise ValueError("embedding has no direction")
    return (a / n).astype(np.float32)


def mean_embedding(vectors) -> np.ndarray:
    """One class embedding from several examples: the L2-normalised mean (§19.1)."""
    vs = [np.asarray(v, np.float32).reshape(-1) for v in vectors]
    if not vs:
        raise ValueError("no example embeddings")
    if len({v.shape for v in vs}) != 1:
        raise ValueError("example embeddings differ in size")
    return l2n(np.mean(np.stack(vs), axis=0))


def load_vector(path) -> np.ndarray:
    """A stored embedding (any of (D,), (1,D), (1,1,D)) as (D,) float32.

    OSError = the file can't be read right now (missing, locked, permission): the file itself may be fine.
    ValueError = the bytes are not a usable embedding (not .npy, empty, non-finite)."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        a = np.asarray(np.load(io.BytesIO(data), allow_pickle=False), np.float32).reshape(-1)
    except Exception as e:                       # noqa: BLE001 - every parse failure is "bad content"
        raise ValueError(f"not an embedding file ({type(e).__name__}: {e})") from None
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("empty or non-finite embedding")
    return a


def save_vector(path, v) -> None:
    """Atomic .npy write of a (D,) float32 vector."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.asarray(v, np.float32).reshape(-1), allow_pickle=False)
    os.replace(tmp, path)


def clean_name(name) -> str:
    """User-facing name: NFC, whitespace collapsed, 1-40 characters, no commas / control characters.
    Raises ValueError with a user-facing message."""
    s = unicodedata.normalize("NFC", str(name if name is not None else ""))
    s = " ".join(s.split())
    if not s:
        raise ValueError("Type a name first")
    if len(s) > NAME_MAX:
        raise ValueError(f"Names can be at most {NAME_MAX} characters")
    if "," in s:
        raise ValueError("Names can't contain commas")
    if any(unicodedata.category(c).startswith("C") for c in s):
        raise ValueError("Names can't contain control characters")
    return s


def _copy_example(x: dict) -> dict:
    return {k: (list(v) if isinstance(v, list) else v) for k, v in x.items()}


def _copy_entry(d: dict) -> dict:
    """A caller-owned copy of an entries() row (the cached rows are shared and must stay unchanged)."""
    out = dict(d)
    if "example_list" in d:
        out["example_list"] = [_copy_example(x) for x in d["example_list"]]
    return out


def _key(name: str) -> str:
    return clean_name(name).casefold()


def _conf(v) -> float | None:
    if v is None or v == "":
        return None
    c = float(v)
    if not math.isfinite(c) or not 0.01 <= c <= 0.99:
        raise ValueError("Confidence must be between 0.01 and 0.99")
    return round(c, 4)


def check_box(box_norm, wh: tuple[int, int], min_px: int) -> list[float]:
    """Validate a normalised xyxy box on a w x h still: inside it (1e-3 slack, then clipped) and at least `min_px`
    on both sides. Returns the clipped box; raises ValueError with a user-facing message."""
    try:
        b = [float(x) for x in box_norm]
    except (TypeError, ValueError):
        raise ValueError("The box must be four numbers") from None
    if len(b) != 4 or not all(math.isfinite(x) for x in b):
        raise ValueError("The box must be four numbers")
    x1, y1, x2, y2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
    eps = 1e-3
    if x1 < -eps or y1 < -eps or x2 > 1 + eps or y2 > 1 + eps:
        raise ValueError("The box must be inside the picture")
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
    w, h = wh
    if (x2 - x1) * w < min_px or (y2 - y1) * h < min_px:
        raise ValueError(f"Draw a bigger box (at least {min_px} px)")
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


def _required_reasons(cfg) -> dict[str, str]:
    """name -> "used by Doors / Phone use" for every class places / behaviours need (§19.2)."""
    why: dict[str, list[str]] = {}
    for n in _split(getattr(cfg, "landmark_classes", "")):
        why.setdefault(n, []).append("Doors" if n == "door" else "Places")
    for n in _split(getattr(cfg, "holding_classes", "")):
        why.setdefault(n, []).append("Holding")
    for n in REQUIRED_EXTRA:
        why.setdefault(n, []).append("Phone use")
    return {n: "used by " + " / ".join(_unique(v)) for n, v in why.items()}


# ---------------------------------------------------------------------------------------------- the store
class VocabStore:
    """The vocabulary file + its runtime view (VocabSource). See the module docstring.

        entries()                      every entry as a dict (built-in catalog first, then custom in creation order;
                                       cached per revision, see entries_rev())
        entry_for(name) / get(id)      one entry dict, O(1) (per-detection lookups use entry_for)
        set_enabled / set_events / set_conf / add_text / add_visual / rename / remove
        active() -> (names, emb_keys)  ACTIVE classes, deterministic order; active_entries() adds the files
        active_hash()                  sha1 over names + each embedding file's content hash (the ONNX stem)
        conf_for(name)                 per-class confidence (None = cfg.scene_conf)
        set_state(id, s) / retry()     runtime states written by the rebuilder; retry clears them and bumps
                                       `retries` (the rebuilder then builds again, failed exports included)

    Mutators raise ValueError (user-facing message) or KeyError (unknown id)."""

    def __init__(self, cfg, path=None, pe_dir=None):
        self.cfg = cfg
        self.path = Path(path or cfg.vocab_path)
        self.dir = self.path.parent
        self.pe_dir = Path(pe_dir) if pe_dir is not None else PE_DIR
        self.model = str(cfg.scene_model)
        self.lock = threading.RLock()
        self._io_lock = threading.Lock()
        self.version = 0
        self.retries = 0                         # bumped by retry(): the rebuilder then forces a build
        self._rev = 0                            # bumps on anything entries() shows (its cache key)
        self._view: tuple | None = None          # (rev, rows, by_id, by_name, by_casefold): the entries() cache
        self._catalog: list[str] = _unique(scene_vocab_list(cfg) + required_names(cfg))
        self._required: set[str] = set(required_names(cfg))
        self._reasons = _required_reasons(cfg)
        self._on_default: set[str] = set(_split(getattr(cfg, "scene_vocab_on", "") or ""))
        self._over: dict[str, dict] = {}         # builtin id -> {"enabled", "events", "conf"} (toggled ones only)
        self._orphans: list[dict] = []           # builtin overrides for names no longer in the catalog (kept)
        self._custom: list[dict] = []            # text + visual entries, creation order
        self._state: dict[str, str] = {}         # runtime only: id -> "pending" | "needs setup: ..." | "error: ..."
        self._have: dict[str, bool] = {}         # embedding path -> exists (refreshed by active())
        self._fhash: dict[str, tuple] = {}       # path -> ((size, mtime_ns), sha1[:16])
        self._seq = 0                            # snapshot sequence (saves write only the newest)
        self._written = 0
        self._corrupt = False                    # the main file was unreadable: never overwrite it in place
        self._load()
        self.active_entries()                    # prime the embedding-existence cache entries() reads

    # ------------------------------------------------------------------ load / save
    def _read(self, p: Path) -> dict:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or not isinstance(d.get("entries", []), list):
            raise ValueError("not a vocabulary file")
        return d

    def _load(self) -> None:
        data = None
        if self.path.exists():
            try:
                data = self._read(self.path)
            except Exception as e:                 # noqa: BLE001 - any corruption falls back to .bak
                self._corrupt = True
                log.warning("vocabulary file unreadable (%s); trying the backup", e)
        bak = self._bak()
        if data is None and bak.exists():
            try:
                data = self._read(bak)
                log.warning("vocabulary loaded from %s", bak.name)
            except Exception as e:                 # noqa: BLE001
                log.warning("vocabulary backup unreadable too (%s): using defaults", e)
        if data is None:
            return
        seen: set[str] = set()
        for raw in data.get("entries", []):
            try:
                self._load_entry(raw, seen)
            except Exception as e:                 # noqa: BLE001 - one bad entry never drops the others
                log.warning("vocabulary entry skipped (%s): %.120r", e, raw)

    def _load_entry(self, raw: dict, seen: set[str]) -> None:
        kind = raw.get("kind")
        if kind == "builtin":
            name = str(raw.get("id") or raw.get("name"))
            ov = {"enabled": bool(raw.get("enabled", name in self._on_default)), "events": bool(raw.get("events")),
                  "conf": _conf(raw.get("conf"))}
            if name in self._catalog:
                self._over[name] = ov
            else:
                self._orphans.append({"id": name, "name": name, "kind": "builtin", **ov})
            return
        if kind not in ("text", "visual"):
            raise ValueError(f"unknown kind {kind!r}")
        name = clean_name(raw.get("name"))
        k = name.casefold()
        if k in seen or k in {c.casefold() for c in self._catalog}:
            raise ValueError(f"duplicate name {name!r}")
        eid = str(raw.get("id") or "")
        if not eid or eid in self._catalog or any(c["id"] == eid for c in self._custom):
            raise ValueError("missing or duplicate id")
        e = {"id": eid, "name": name, "kind": kind, "enabled": bool(raw.get("enabled", True)),
             "events": bool(raw.get("events", True)), "conf": _conf(raw.get("conf")),
             "created": float(raw.get("created") or 0.0)}
        if kind == "text":
            e["prompt"] = clean_name(raw.get("prompt") or name)
        else:
            exs = []
            for x in raw.get("examples") or []:
                if not x.get("still") or not x.get("emb"):
                    continue
                ex = {"still": Path(str(x["still"])).name, "box": [float(v) for v in x["box"]][:4],
                      "emb": Path(str(x["emb"])).name, "created": float(x.get("created") or 0.0)}
                if x.get("wh"):
                    ex["wh"] = [int(x["wh"][0]), int(x["wh"][1])]
                if x.get("model"):
                    ex["model"] = str(x["model"])
                exs.append(ex)
            if not exs:
                raise ValueError("visual entry without examples")
            e["examples"] = exs
            e["next"] = max(int(raw.get("next") or 0), len(exs))
        seen.add(k)
        self._custom.append(e)

    def _bak(self) -> Path:
        return self.path.with_name(self.path.name + ".bak")

    def _snapshot_locked(self) -> tuple[int, dict]:
        entries: list[dict] = []
        for name in self._catalog:
            ov = self._over.get(name)
            if ov is not None:
                entries.append({"id": name, "name": name, "kind": "builtin", **ov})
        entries.extend(dict(o) for o in self._orphans)
        for c in self._custom:
            d = {k: v for k, v in c.items() if k != "examples"}
            if "examples" in c:
                d["examples"] = [dict(x) for x in c["examples"]]
            entries.append(d)
        self._seq += 1
        return self._seq, {"version": FORMAT, "entries": entries}

    def _changed_locked(self) -> tuple[int, dict]:
        self.version += 1
        self._rev += 1
        return self._snapshot_locked()

    def _save(self, snap: tuple[int, dict]) -> None:
        """Atomic write of a snapshot (outside `lock`); an older snapshot than the last written one is dropped."""
        seq, data = snap
        with self._io_lock:
            if seq <= self._written:
                return
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_name(self.path.name + ".tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=1)
                    f.flush()
                    os.fsync(f.fileno())
                if self.path.exists():
                    if self._corrupt:              # keep the good .bak; move the unreadable file aside
                        os.replace(self.path, self.path.with_name(self.path.name + f".corrupt-{int(time.time())}"))
                        self._corrupt = False
                    else:
                        shutil.copy2(self.path, self._bak())
                os.replace(tmp, self.path)
                self._written = seq
            except Exception:
                log.exception("could not save the vocabulary to %s", self.path)

    # ------------------------------------------------------------------ lookups
    def _find_locked(self, eid: str) -> dict | None:
        for c in self._custom:
            if c["id"] == eid:
                return c
        return None

    def _by_key_locked(self, k: str) -> tuple[str, dict | None] | None:
        """(id, custom-or-None) of the entry whose name casefolds to k."""
        for n in self._catalog:
            if n.casefold() == k:
                return n, None
        for c in self._custom:
            if c["name"].casefold() == k:
                return c["id"], c
        return None

    def _builtin_on_locked(self, name: str) -> bool:
        ov = self._over.get(name)
        return bool(ov["enabled"]) if ov is not None else name in self._on_default

    def _wanted_locked(self) -> list[tuple[dict, bool]]:
        """(entry view, required) for every entry the user wants detected, in the deterministic active order:
        the built-in catalog order, then custom entries in creation order."""
        out: list[tuple[dict, bool]] = []
        for n in self._catalog:
            req = n in self._required
            if req or self._builtin_on_locked(n):
                ov = self._over.get(n) or {}
                out.append(({"id": n, "name": n, "kind": "builtin", "prompt": n, "conf": ov.get("conf"),
                             "events": bool(ov.get("events", False))}, req))
        for c in self._custom:
            if c["enabled"]:
                out.append((c, False))
        return out

    def _files_of(self, e: dict) -> list[Path]:
        if e["kind"] == "visual":
            return [self.dir / x["emb"] for x in e.get("examples", [])]
        return [self.pe_dir / text_emb_name(self.model, e.get("prompt") or e["name"])]

    def _emb_key(self, e: dict) -> str:
        if e["kind"] == "visual":
            return "visual:" + e["id"]
        return Path(text_emb_name(self.model, e.get("prompt") or e["name"])).stem

    def _capped(self, rows: list[tuple[dict, bool]]) -> list[dict]:
        cap = int(getattr(self.cfg, "vocab_max", 0) or 0)
        if cap <= 0 or len(rows) <= cap:
            return [e for e, _ in rows]
        n_opt = max(0, cap - sum(1 for _, r in rows if r))
        out, opt = [], 0
        for e, req in rows:
            if req:
                out.append(e)
            elif opt < n_opt:
                out.append(e)
                opt += 1
        return out

    def _have_any(self, e: dict) -> bool:
        """Has an embedding (cached existence; active() refreshes the cache)."""
        return any(self._have.get(str(p), False) for p in self._files_of(e))

    def _check_cap_locked(self, adding: int = 1) -> None:
        cap = int(getattr(self.cfg, "vocab_max", 0) or 0)
        if cap > 0 and len(self._wanted_locked()) + adding > cap:
            raise ValueError(f"At most {cap} things can be looked for at once: turn something off first")

    # ------------------------------------------------------------------ VocabSource
    def active_entries(self) -> list[dict]:
        """The ACTIVE entries (enabled or required, embedding present, capped at vocab_max) in the deterministic
        order, each a copy with `files` (existing embedding paths) and `emb_key`."""
        with self.lock:
            rows = [(dict(e, examples=[dict(x) for x in e.get("examples", [])]), r)
                    for e, r in self._wanted_locked()]
        have: dict[str, bool] = {}
        kept: list[tuple[dict, bool]] = []
        for e, req in rows:                        # stat outside the lock
            files = self._files_of(e)
            ok = []
            for p in files:
                have[str(p)] = p.is_file()
                if have[str(p)]:
                    ok.append(p)
            if ok:
                e["files"] = ok
                e["emb_key"] = self._emb_key(e)
                kept.append((e, req))
        with self.lock:
            if any(self._have.get(k) != v for k, v in have.items()):
                self._rev += 1                     # "active" / "pending" in entries() change
                self._have.update(have)
        return self._capped(kept)

    def active(self) -> tuple[list[str], list[str]]:
        ents = self.active_entries()
        return [e["name"] for e in ents], [e["emb_key"] for e in ents]

    def active_hash(self, entries: list[dict] | None = None) -> str:
        """sha1 over the active names and each embedding file's content hash (8 hex, like types.vocab_hash).
        The same set gives the same hash; enabling a class or adding an example changes it."""
        ents = self.active_entries() if entries is None else entries
        h = hashlib.sha1()
        for e in ents:
            h.update(e["name"].encode("utf-8") + b"\0")
            for p in e.get("files", ()):
                h.update(self._content_hash(Path(p)).encode("ascii") + b"\0")
            h.update(b"\n")
        return h.hexdigest()[:8]

    def _content_hash(self, p: Path) -> str:
        try:
            st = p.stat()
        except OSError:
            return "missing:" + p.name
        sig = (st.st_size, st.st_mtime_ns)
        cached = self._fhash.get(str(p))
        if cached is not None and cached[0] == sig:
            return cached[1]
        try:
            digest = hashlib.sha1(p.read_bytes()).hexdigest()[:16]
        except OSError:
            return "missing:" + p.name
        self._fhash[str(p)] = (sig, digest)
        return digest

    def conf_for(self, name: str) -> float | None:
        with self.lock:
            if name in self._catalog:
                return (self._over.get(name) or {}).get("conf")
            k = name.casefold()
            for c in self._custom:
                if c["name"].casefold() == k:
                    return c.get("conf")
        return None

    # ------------------------------------------------------------------ views
    def entries(self) -> list[dict]:
        """Every entry as a JSON-safe dict for the UI / HTTP:
        id, name, kind, prompt, enabled (effective: required ones are on), user_enabled, required, reason, events,
        conf, active (would be detected now), state ("" | pending | needs setup: <cmd> | error: ...), and for
        visual entries `examples` (count) + `example_list`.

        Cached until something it shows changes (edits, states, embedding existence as active() last saw it), so
        calling it per frame costs a list of shallow copies."""
        with self.lock:
            rows = self._view_locked()[1]
        return [_copy_entry(d) for d in rows]

    def entry_for(self, name: str) -> dict | None:
        """The entry dict of a class name (exact, else case-insensitive) or None: O(1), for per-detection lookups."""
        with self.lock:
            _, _, _, by_name, by_cf = self._view_locked()
            d = by_name.get(name)
            if d is None:
                d = by_cf.get(str(name).casefold())
        return _copy_entry(d) if d is not None else None

    def entries_rev(self) -> int:
        """Changes whenever entries() would return something different (lets callers cache per revision)."""
        with self.lock:
            return self._rev

    def _view_locked(self) -> tuple:
        v = self._view
        if v is None or v[0] != self._rev:
            rows = self._entries_locked()
            by_id = {d["id"]: d for d in rows}
            by_name: dict[str, dict] = {}
            by_cf: dict[str, dict] = {}
            for d in rows:
                by_name.setdefault(d["name"], d)
                by_cf.setdefault(d["name"].casefold(), d)
            v = self._view = (self._rev, rows, by_id, by_name, by_cf)
        return v

    def _entries_locked(self) -> list[dict]:
        """The rows entries() shows (built under `lock`; cached by _view_locked, never mutated afterwards)."""
        rows = self._wanted_locked()
        wanted = {e["id"]: e for e, _ in rows}
        act_ids = {e["id"] for e in self._capped([(e, r) for e, r in rows if self._have_any(e)])}
        out: list[dict] = []
        for n in self._catalog:
            ov = self._over.get(n) or {}
            req = n in self._required
            user_on = self._builtin_on_locked(n)
            out.append({"id": n, "name": n, "kind": "builtin", "prompt": n, "enabled": req or user_on,
                        "user_enabled": user_on, "required": req, "reason": self._reasons.get(n, "") if req else "",
                        "events": bool(ov.get("events", False)), "conf": ov.get("conf"),
                        "active": n in act_ids, "state": self._state_view_locked(n, wanted.get(n))})
        for c in self._custom:
            d = {"id": c["id"], "name": c["name"], "kind": c["kind"], "prompt": c.get("prompt", c["name"]),
                 "enabled": c["enabled"], "user_enabled": c["enabled"], "required": False, "reason": "",
                 "events": c["events"], "conf": c.get("conf"), "active": c["id"] in act_ids,
                 "state": self._state_view_locked(c["id"], wanted.get(c["id"])),
                 "created": c.get("created", 0.0)}
            if c["kind"] == "visual":
                d["examples"] = len(c["examples"])
                d["example_list"] = [_copy_example(x) for x in c["examples"]]
            out.append(d)
        return out

    def _state_view_locked(self, eid: str, wanted: dict | None) -> str:
        s = self._state.get(eid, "")
        if s:
            return s
        if wanted is not None and not self._have_any(wanted):
            return "pending"
        return ""

    def get(self, eid: str) -> dict | None:
        with self.lock:
            d = self._view_locked()[2].get(eid)
        return _copy_entry(d) if d is not None else None

    def visual_names(self) -> list[str]:
        """Names of the visual entries (the drag-a-box popup's autocomplete)."""
        with self.lock:
            return [c["name"] for c in self._custom if c["kind"] == "visual"]

    def still_path(self, eid: str, idx: int = 0) -> Path | None:
        with self.lock:
            c = self._find_locked(eid)
            if c is None or c["kind"] != "visual" or not 0 <= idx < len(c["examples"]):
                return None
            return self.dir / c["examples"][idx]["still"]

    def thumbnail(self, eid: str, idx: int = 0, side: int = 88):
        """BGR crop of a visual example (its box, 15 % context, square-padded, `side` px) or None."""
        with self.lock:
            c = self._find_locked(eid)
            if c is None or c["kind"] != "visual" or not 0 <= idx < len(c["examples"]):
                return None
            ex = dict(c["examples"][idx])
        try:
            import cv2
            img = cv2.imdecode(np.fromfile(str(self.dir / ex["still"]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            h, w = img.shape[:2]
            x1, y1, x2, y2 = ex["box"]
            cx, cy = (x1 + x2) * 0.5 * w, (y1 + y2) * 0.5 * h
            r = max((x2 - x1) * w, (y2 - y1) * h) * 0.575
            a, b = int(max(0, cx - r)), int(max(0, cy - r))
            crop = img[b:int(min(h, cy + r)), a:int(min(w, cx + r))]
            if crop.size == 0:
                return None
            ch, cw = crop.shape[:2]
            s = max(ch, cw)
            sq = np.zeros((s, s, 3), np.uint8)
            sq[(s - ch) // 2:(s - ch) // 2 + ch, (s - cw) // 2:(s - cw) // 2 + cw] = crop
            return cv2.resize(sq, (side, side), interpolation=cv2.INTER_AREA)
        except Exception:
            log.exception("thumbnail for %s failed", eid)
            return None

    # ------------------------------------------------------------------ mutators
    def set_enabled(self, eid: str, on: bool) -> None:
        on = bool(on)
        with self.lock:
            if eid in self._catalog:
                if not on and eid in self._required:
                    raise ValueError(f"'{eid}' is {self._reasons.get(eid, 'required')}: it stays on")
                if self._builtin_on_locked(eid) == on:
                    return
                if on:
                    self._check_cap_locked()
                ov = self._over.setdefault(eid, {"enabled": on, "events": False, "conf": None})
                ov["enabled"] = on
            else:
                c = self._find_locked(eid)
                if c is None:
                    raise KeyError(eid)
                if c["enabled"] == on:
                    return
                if on:
                    self._check_cap_locked()
                c["enabled"] = on
            snap = self._changed_locked()
        self._save(snap)

    def set_events(self, eid: str, on: bool) -> None:
        on = bool(on)
        with self.lock:
            if eid in self._catalog:
                ov = self._over.setdefault(eid, {"enabled": self._builtin_on_locked(eid), "events": False,
                                                 "conf": None})
                if ov["events"] == on:
                    return
                ov["events"] = on
            else:
                c = self._find_locked(eid)
                if c is None:
                    raise KeyError(eid)
                if c["events"] == on:
                    return
                c["events"] = on
            snap = self._changed_locked()
        self._save(snap)

    def set_conf(self, eid: str, conf: float | None) -> None:
        conf = _conf(conf)
        with self.lock:
            if eid in self._catalog:
                ov = self._over.setdefault(eid, {"enabled": self._builtin_on_locked(eid), "events": False,
                                                 "conf": None})
                if ov["conf"] == conf:
                    return
                ov["conf"] = conf
            else:
                c = self._find_locked(eid)
                if c is None:
                    raise KeyError(eid)
                if c.get("conf") == conf:
                    return
                c["conf"] = conf
            snap = self._changed_locked()
        self._save(snap)

    def _new_id_locked(self, prefix: str) -> str:
        while True:
            eid = prefix + secrets.token_hex(3)
            if eid not in self._catalog and self._find_locked(eid) is None:
                return eid

    def add_text(self, name: str) -> str:
        """A custom word to look for. A name that already exists (any kind, case-insensitive) is enabled and its id
        returned instead of adding a duplicate."""
        name = clean_name(name)
        with self.lock:
            hit = self._by_key_locked(name.casefold())
            if hit is not None:
                eid = hit[0]
            else:
                self._check_cap_locked()
                eid = self._new_id_locked("t_")
                self._custom.append({"id": eid, "name": name, "kind": "text", "prompt": name, "enabled": True,
                                     "events": True, "conf": None, "created": round(time.time(), 3)})
                self._state.pop(eid, None)
                snap = self._changed_locked()
        if hit is not None:
            self.set_enabled(eid, True)
            return eid
        self._save(snap)
        return eid

    def add_visual(self, name: str, still_bgr, box_norm) -> str:
        """Track the object in `box_norm` (normalised xyxy on `still_bgr`, a BGR display frame) as `name`. A visual
        entry with the same name gets a new example; a built-in / custom word of that name is refused. The still
        is stored as data/vocab/<id>_<n>.jpg; its embedding is computed later by the rebuilder. Returns the id."""
        name = clean_name(name)
        img = np.asarray(still_bgr)
        if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] < 2 or img.shape[1] < 2:
            raise ValueError("No picture to draw on: capture the view first")
        h, w = img.shape[:2]
        box = check_box(box_norm, (w, h), int(getattr(self.cfg, "vp_min_box_px", 16)))
        with self._io_lock:                            # serialises adds (IO) without blocking readers
            with self.lock:
                hit = self._by_key_locked(name.casefold())
                if hit is not None and (hit[1] is None or hit[1]["kind"] != "visual"):
                    raise ValueError(f"'{name}' is already a word on the list: pick another name")
                if hit is None:
                    self._check_cap_locked()
                    eid, n = self._new_id_locked("v_"), 0
                else:
                    if not hit[1]["enabled"]:
                        self._check_cap_locked()
                    eid, n = hit[0], int(hit[1].get("next", len(hit[1]["examples"])))
            still = f"{eid}_{n}.jpg"
            self._write_still(self.dir / still, img)
            ex = {"still": still, "box": box, "emb": f"{eid}_{n}.npy", "created": round(time.time(), 3),
                  "wh": [w, h], "model": self.model}
            with self.lock:
                c = self._find_locked(eid)
                if c is None:
                    c = {"id": eid, "name": name, "kind": "visual", "enabled": True, "events": True, "conf": None,
                         "created": ex["created"], "examples": [], "next": 0}
                    self._custom.append(c)
                c["examples"].append(ex)
                c["next"] = n + 1
                c["enabled"] = True
                self._state.pop(eid, None)
                snap = self._changed_locked()
        self._save(snap)
        return eid

    def _write_still(self, path: Path, img: np.ndarray) -> None:
        import cv2
        h, w = img.shape[:2]
        if w > STILL_MAX_W:
            img = cv2.resize(img, (STILL_MAX_W, max(1, round(h * STILL_MAX_W / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise ValueError("Could not save the picture")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, path)

    def rename(self, eid: str, name: str) -> None:
        """Rename a custom entry (a word's prompt follows its name, so it is re-embedded). Built-ins can't be
        renamed: places and behaviours look them up by name."""
        name = clean_name(name)
        with self.lock:
            if eid in self._catalog:
                raise ValueError("Common things can't be renamed: add a custom word instead")
            c = self._find_locked(eid)
            if c is None:
                raise KeyError(eid)
            if c["name"] == name:
                return
            hit = self._by_key_locked(name.casefold())
            if hit is not None and hit[0] != eid:
                raise ValueError(f"'{name}' is already on the list")
            c["name"] = name
            if c["kind"] == "text":
                c["prompt"] = name
                self._state.pop(eid, None)
            snap = self._changed_locked()
        self._save(snap)

    def remove(self, eid: str) -> None:
        """Delete a custom entry (and a visual entry's stills and embeddings). Built-ins are turned off instead."""
        with self.lock:
            if eid in self._catalog:
                raise ValueError("Common things can't be removed: turn them off instead")
            c = self._find_locked(eid)
            if c is None:
                raise KeyError(eid)
            self._custom.remove(c)
            self._state.pop(eid, None)
            files = [self.dir / x[k] for x in c.get("examples", []) for k in ("still", "emb")]
            snap = self._changed_locked()
        self._save(snap)
        for p in files:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                log.warning("could not delete %s", p.name)

    def remove_example(self, eid: str, idx: int) -> None:
        """Drop one example of a visual entry (the last one removes the entry)."""
        with self.lock:
            c = self._find_locked(eid)
            if c is None or c["kind"] != "visual":
                raise KeyError(eid)
            if not 0 <= idx < len(c["examples"]):
                raise KeyError(f"{eid}[{idx}]")
            if len(c["examples"]) == 1:
                last = True
            else:
                last = False
                ex = c["examples"].pop(idx)
                files = [self.dir / ex["still"], self.dir / ex["emb"]]
                snap = self._changed_locked()
        if last:
            self.remove(eid)
            return
        self._save(snap)
        for p in files:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                log.warning("could not delete %s", p.name)

    # ------------------------------------------------------------------ rebuilder hooks
    def set_state(self, eid: str, state: str) -> None:
        """Runtime state shown in the UI (not saved, no version bump): "" | "needs setup: <cmd>" | "error: ..."."""
        with self.lock:
            state = str(state or "")
            if self._state.get(eid, "") == state:
                return
            if state:
                self._state[eid] = state
            else:
                self._state.pop(eid, None)
            self._rev += 1

    def state_of(self, eid: str) -> str:
        with self.lock:
            return self._state.get(eid, "")

    def retry(self) -> None:
        """Forget failed / needs-setup states and bump `retries`, so the rebuilder builds again right away:
        those embeddings, and an export that failed before for the same vocabulary."""
        with self.lock:
            had = bool(self._state)
            self._state.clear()
            self.retries += 1
            self._rev += 1
            if had:
                self.version += 1

    def wanted_entries(self) -> list[dict]:
        """Copies of every entry the user wants detected (enabled or required), with `files` = ALL its embedding
        paths whether they exist or not: what the rebuilder must make sure is embedded."""
        with self.lock:
            rows = [dict(e, examples=[dict(x) for x in e.get("examples", [])]) for e, _ in self._wanted_locked()]
        for e in rows:
            e["files"] = self._files_of(e)
        return rows

    def note_embedded(self, eid: str, emb: str, model: str) -> None:
        """Record which model a visual example's embedding was computed with (saved, no version bump)."""
        with self.lock:
            c = self._find_locked(eid)
            if c is None:
                return
            for x in c.get("examples", []):
                if x["emb"] == emb:
                    x["model"] = model
            self._rev += 1
            snap = self._snapshot_locked()
        self._save(snap)

"""VocabRebuilder (thread "vocab"): turns vocabulary edits into a new scene detector (docs/EXTENSIONS_SPEC.md §19.3).

    watch VocabStore.version -> debounce vocab_rebuild_debounce_s -> embed what is missing (subprocesses) ->
    write models/_cache/yoloe/<model>_v<active_hash>.npz -> export subprocess (below-normal priority) ->
    reload() the SceneWorker  |  on failure: emit scene_vocab_failed, keep the old detector

- One build at a time; newest request wins: edits arriving mid-build collapse into exactly one follow-up build.
- A vocabulary whose ONNX already exists (any input size, same stem) is not exported again: only reloaded.
- Text embeddings need `clip`. Without it the affected words get the state "needs setup: <command>" and are left
  out (they have no embedding, so VocabStore.active() skips them); visual prompts still build.
- Failed embeddings of custom entries are not retried on every edit: their entry keeps an "error: ..." state until
  VocabStore.retry(), an edit of that entry, or (for "needs setup") the clip install changing (looked at every
  SETUP_RECHECK_S). Built-in (and required) classes are never left out because of an old error: they are
  embedded again on every build that misses them.
- An embedding file with bad content is deleted and learned again once in the same build; a file that can't be
  READ right now (locked, permission) is left alone and the build is retried later with a backoff.
- A worker reload that fails (the Future resolves False and the worker did not end up on this vocabulary) turns
  the state to "failed" and forgets ready_hash, so the next build for that vocabulary reloads again.
- VocabStore.retry() (the `retries` counter) forces a build, including one whose export failed before.
- After a build, exports of old vocabularies beyond the newest vocab_cache_keep (default KEEP_BUILDS) are deleted
  (never the current, the default / catalog, or the running detector's).
- stop() kills a running embed / export subprocess (its whole process tree); on Windows every child also sits in a
  kill-on-close job object, so it dies with the app even after a hard exit.

The embedder and exporter are injectable (tests use fakes): see SubprocessEmbedder / SubprocessExporter for the
interface. `step(now)` is the synchronous core; the thread only wraps it.

stdlib + numpy (+ scene.vocab); no cv2, torch or Ultralytics in this process.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import MODELS, ROOT
from .decode import input_size                # the detector's input-size rule (numpy only)
from .types import StaticVocab
from .vocab import CLIP_INSTALL_CMD, NEEDS_SETUP, load_vector, mean_embedding

log = logging.getLogger("faceengine.vocab")

CACHE = MODELS / "_cache"
TAIL = 1200                                   # characters of stderr kept for scene_vocab_failed
SETUP_RECHECK_S = 30.0                        # while words "need setup": how often to look at the clip install
RETRY_MIN_S = 5.0                             # backoff for a build that could not read its files / crashed
RETRY_MAX_S = 300.0
KEEP_BUILDS = 4                               # old vocabulary exports kept for instant toggles back
BUSY_STATES = ("waiting", "embedding", "exporting")
TRT_FAILED = "GPU engine build failed (using iGPU/CPU)"
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
CREATE_NO_WINDOW = 0x08000000


@dataclass
class Outcome:
    code: int                                 # subprocess exit code (0 ok, 1 error, 2 bad input, 3 clip missing)
    tail: str = ""                            # last TAIL characters of stderr (or stdout)
    s: float = 0.0


class _Busy(Exception):
    """An embedding file exists but can't be read right now (locked / permission): try the build again later."""


def onnx_stem(model: str, h: str) -> str:
    """The exported file stem for a vocabulary hash: <model>_v<hash> (the export appends _<w>x<h>, §10.2)."""
    return f"{model}_v{h}"


def _tail(text: str | bytes | None) -> str:
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    text = (text or "").strip()
    return text[-TAIL:]


# ---------------------------------------------------------------------------------------------- Windows job object
_job_handle = None
_job_lock = threading.Lock()


def _kill_on_close_job():
    """A process-wide Windows job object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (None elsewhere / on error). Its
    only handle lives in this process, so the OS kills every assigned child when the app exits, however it exits."""
    global _job_handle
    if os.name != "nt":
        return None
    with _job_lock:
        if _job_handle is not None:
            return _job_handle or None
        try:
            import ctypes
            from ctypes import wintypes

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount",
                    "WriteTransferCount", "OtherTransferCount")]

            class BASIC(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class EXTENDED(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            job = k32.CreateJobObjectW(None, None)
            if not job:
                raise OSError(ctypes.get_last_error(), "CreateJobObject failed")
            info = EXTENDED()
            info.BasicLimitInformation.LimitFlags = 0x00002000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
            _job_handle = job
        except Exception as e:                                          # noqa: BLE001 - best effort only
            log.debug("no kill-on-close job object (%s): children are killed by stop() only", e)
            _job_handle = 0
        return _job_handle or None


def _assign_job(pid: int) -> None:
    job = _kill_on_close_job()
    if job is None:
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenProcess(0x0100 | 0x0001, False, int(pid))           # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        if not h:
            return
        try:
            if not k32.AssignProcessToJobObject(job, h):
                log.debug("could not put pid %d in the job object (error %d)", pid, ctypes.get_last_error())
        finally:
            k32.CloseHandle(h)
    except Exception as e:                                              # noqa: BLE001
        log.debug("job assignment failed: %s", e)


def _kill_tree(p: subprocess.Popen) -> None:
    """Kill a child and its children (taskkill /T on Windows)."""
    if p.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=15,
                           stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW)
        except Exception as e:                                          # noqa: BLE001
            log.debug("taskkill failed: %s", e)
    try:
        if p.poll() is None:
            p.kill()
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------- subprocess side
class SubprocessRunner:
    """Runs `python -m <module> ...` from the repo root at below-normal priority, with no console window.
    close() kills the running child (and its process tree) and refuses later runs."""

    def __init__(self, python: str | None = None, timeout_s: float = 1800.0, poll_s: float = 0.5):
        self.python = python or sys.executable
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._closed = False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            p = self._proc
        if p is not None:
            _kill_tree(p)

    def __call__(self, module: str, args: list[str], timeout_s: float | None = None) -> Outcome:
        cmd = [self.python, "-m", module, *args]
        kw: dict = {}
        if os.name == "nt":
            kw["creationflags"] = BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW
        limit = float(timeout_s or self.timeout_s)
        t0 = time.perf_counter()
        with self._lock:
            if self._closed:
                return Outcome(1, "stopped", 0.0)
            try:
                p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     stdin=subprocess.DEVNULL, **kw)
            except OSError as e:
                return Outcome(1, f"could not start {module}: {e}", time.perf_counter() - t0)
            self._proc = p
        _assign_job(p.pid)
        why = ""
        try:
            while True:
                try:
                    out, err = p.communicate(timeout=self.poll_s)
                    break
                except subprocess.TimeoutExpired:
                    if self._closed:
                        why = "stopped"
                    elif time.perf_counter() - t0 >= limit:
                        why = f"timed out after {limit:.0f} s"
                    else:
                        continue
                    _kill_tree(p)
                    try:
                        out, err = p.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        out, err = b"", b""
                    break
        finally:
            with self._lock:
                self._proc = None
        dt = time.perf_counter() - t0
        if why:
            return Outcome(1, why + "\n" + _tail(err), dt)
        err = _tail(err)
        if p.returncode:                      # scene.export prints its "[error] ..." lines on stdout
            out = _tail(out)
            err = _tail(err + "\n" + out[-TAIL // 2:]) if err and out else (err or out)
        return Outcome(p.returncode, err, dt)


def clip_available() -> bool:
    importlib.invalidate_caches()             # a package installed while the app runs must be seen
    return importlib.util.find_spec("clip") is not None


def clip_signature():
    """None when `clip` can't be found, else a value that changes when clip (or anything in its site-packages) is
    (re)installed: (origin, origin mtime, site-packages mtime). find_spec does not import, so a found-but-broken
    clip is told apart by the embed subprocess's exit 3; the rebuilder then waits for this value to change."""
    importlib.invalidate_caches()
    try:
        spec = importlib.util.find_spec("clip")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    origin = spec.origin or (list(spec.submodule_search_locations or [""])[0])
    sig: list = [str(origin)]
    for p in (Path(origin), Path(origin).parent.parent):
        try:
            sig.append(p.stat().st_mtime_ns)
        except OSError:
            sig.append(0)
    return tuple(sig)


class SubprocessEmbedder:
    """`python -m faceengine.scene.embed` (§19.3). Interface the rebuilder uses (fakes implement the same):

        text_available() -> bool                                  can text be embedded at all (clip findable)
        text(model, terms, out_dir) -> Outcome                    writes out_dir/text_<...>.npy per term
        visual(model, image, box_norm, out) -> Outcome            writes out (.npy)
        text_signature() (optional)                               changes when the clip install changes
        close() (optional)                                        kill the running subprocess (stop)"""

    def __init__(self, cfg, run: SubprocessRunner | None = None):
        self.cfg = cfg
        self.run = run or SubprocessRunner(timeout_s=900.0)

    def text_available(self) -> bool:
        return clip_available()

    def text_signature(self):
        return clip_signature()

    def close(self) -> None:
        getattr(self.run, "close", lambda: None)()

    def _common(self, model: str) -> list[str]:
        return ["--model", model, "--device", str(getattr(self.cfg, "vocab_embed_device", "cpu") or "cpu")]

    def text(self, model: str, terms: list[str], out_dir: Path) -> Outcome:
        if not self.text_available():
            return Outcome(3, "the text model needs the clip package; install it with:\n  " + CLIP_INSTALL_CMD)
        fd, tmp = tempfile.mkstemp(prefix="vocab_terms_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(list(terms), f, ensure_ascii=False)
            return self.run("faceengine.scene.embed",
                            ["text", *self._common(model), "--terms-file", tmp, "--out", str(out_dir)])
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def visual(self, model: str, image: Path, box_norm, out: Path) -> Outcome:
        box = ",".join(f"{float(v):.6f}" for v in box_norm)
        return self.run("faceengine.scene.embed",
                        ["visual", *self._common(model), "--image", str(image), "--box-norm", box, "--out", str(out)])


class SubprocessExporter:
    """`python -m faceengine.scene.export --embeddings NPZ --stem STEM --size WxH [--build-trt]` (§19.3):

        export(model, npz, stem, size, build_trt) -> Outcome      close() (optional): kill a running export"""

    def __init__(self, cfg, run: SubprocessRunner | None = None):
        self.cfg = cfg
        self.run = run or SubprocessRunner(timeout_s=1800.0)

    def close(self) -> None:
        getattr(self.run, "close", lambda: None)()

    def export(self, model: str, npz: Path, stem: str, size: tuple[int, int], build_trt: bool = False) -> Outcome:
        args = ["--model", model, "--embeddings", str(npz), "--stem", stem, "--size", f"{size[0]}x{size[1]}"]
        if build_trt:
            args.append("--build-trt")
        return self.run("faceengine.scene.export", args)


def write_npz(path: Path, names: list[str], vectors: list[np.ndarray], model: str) -> Path:
    """The prompt-embedding NPZ in Ultralytics' save_prompt_embeddings layout {embeddings (1,N,D) float32,
    names (N,) str, model str} (so YOLOE.load_prompt_embeddings and set_classes(names, emb) both accept it).
    Atomic."""
    emb = np.stack([np.asarray(v, np.float32).reshape(-1) for v in vectors])[None].astype(np.float32)
    ident = model[:-4] if model.endswith("-seg") else model
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, embeddings=emb, names=np.asarray(list(names), dtype=np.str_),
                            model=np.asarray(ident, dtype=np.str_))
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------------------------- the rebuilder
class VocabRebuilder(threading.Thread):
    """See the module docstring.

        VocabRebuilder(cfg, store, emit=None, reload=None, embedder=None, exporter=None, size=None,
                       frame_size=None, clock=time.monotonic, cache_dir=CACHE)
            emit    Emitter (bus) or callable(type, **fields): scene_vocab_failed
            reload  callable() or an object with .reload() (the SceneWorker): called after a successful build. A
                    returned Future[bool] is watched; an object's optional set_progress(text) gets the progress
                    text while embedding / exporting (cleared otherwise)
            size    (w, h) detector input, or a callable returning one; else from frame_size (the frame (w, h) or
                    a callable) or cfg.cam_width / cam_height
        state       idle | waiting | embedding | exporting | ready | failed
        status()    dict for the UI / HTTP (state, text, since, hash, names, needs_setup, warning, builds, ...)
        request()   rebuild now (no debounce); optimize() = rebuild with --build-trt (TensorRT, takes minutes)
        step(now)   synchronous core: returns True when it ran a build"""

    def __init__(self, cfg, store, emit=None, reload=None, embedder=None, exporter=None, size=None,
                 frame_size=None, clock=time.monotonic, cache_dir: Path | None = None, poll_s: float = 0.25):
        super().__init__(name="vocab", daemon=True)
        self.cfg = cfg
        self.store = store
        self.emit = emit
        self.reload = reload
        self.embedder = embedder if embedder is not None else SubprocessEmbedder(cfg)
        self.exporter = exporter if exporter is not None else SubprocessExporter(cfg)
        self.size = size
        self.frame_size = frame_size
        self.clock = clock
        self.cache_dir = Path(cache_dir) if cache_dir is not None else CACHE
        self.poll_s = poll_s
        self.lock = threading.Lock()
        self.state = "idle"
        self.text = ""
        self.since = 0.0                          # clock() when the current state began
        self.ready_hash: str | None = None        # the vocabulary the detector has (or will lazily load)
        self.ready_names: list[str] = []
        self.failed_hash: str | None = None
        self.last_error = ""
        self.warning = ""                         # e.g. the TensorRT step of optimize() failed (detection unaffected)
        self.last_build_s = 0.0
        self.builds = 0                           # build attempts that reached the export decision
        self.exports = 0
        self.failures = 0
        self.pruned = 0                           # old export files deleted
        self.needs_setup = ""
        self._setup_checked = 0.0                 # clock() of the last clip check while needs_setup
        self._setup_sig = None                    # clip signature when "needs setup" was last decided
        self._setup_notified = False              # scene_vocab_failed for "needs setup" sent in this streak
        self._seen: int | None = None             # store.version last observed
        self._seen_retries: int | None = None     # store.retries last observed
        self._dirty_at: float | None = None       # clock() of the newest unseen change (None = clean)
        self._force = False
        self._force_trt = False
        self._initial = True
        self._retry_at: float | None = None       # clock() of a scheduled retry (busy files / internal error)
        self._retry_n = 0                         # consecutive retried builds (backoff)
        self._pending: tuple[str, object] | None = None   # (hash, Future) of a worker reload being confirmed
        self._progress_sent: str | None = None
        self._halt = threading.Event()            # not `_stop`: that is a threading.Thread method
        self._wake = threading.Event()

    # ------------------------------------------------------------------ control
    def request(self, trt: bool = False) -> None:
        with self.lock:
            self._force = True
            self._force_trt = self._force_trt or bool(trt)
        self._wake.set()

    def optimize(self) -> None:
        """Build a TensorRT engine for the current vocabulary (minutes; briefly uses VRAM)."""
        self.request(trt=True)

    def stop(self) -> None:
        """Stop the thread and kill a running embed / export subprocess."""
        self._halt.set()
        self._wake.set()
        for obj in (self.embedder, self.exporter):
            fn = getattr(obj, "close", None)
            if fn is not None:
                try:
                    fn()
                except Exception:
                    log.exception("could not stop a vocabulary subprocess")

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                self.step()
            except Exception:
                log.exception("vocabulary rebuild step failed")
                self._set("failed", "internal error (see log)")
            self._wake.wait(self.poll_s)
            self._wake.clear()

    def status(self) -> dict:
        with self.lock:
            return {"state": self.state, "text": self.text, "since": self.since,
                    "elapsed_s": max(0.0, self.clock() - self.since) if self.since else 0.0,
                    "hash": self.ready_hash, "names": list(self.ready_names), "needs_setup": self.needs_setup,
                    "warning": self.warning, "builds": self.builds, "exports": self.exports,
                    "failures": self.failures, "last_error": self.last_error,
                    "last_build_s": round(self.last_build_s, 2)}

    def _set(self, state: str, text: str = "") -> None:
        with self.lock:
            if state != self.state:
                self.since = self.clock()
            self.state, self.text = state, text
        self._progress(state, text)

    def _progress(self, state: str, text: str) -> None:
        """Forward the progress text to the worker (SceneWorker.set_progress) while busy; clear it otherwise."""
        fn = getattr(self._worker(), "set_progress", None)
        if fn is None:
            return
        p = text if state in BUSY_STATES else ""
        if p == self._progress_sent:
            return
        self._progress_sent = p
        try:
            fn(p)
        except Exception:
            log.debug("set_progress failed", exc_info=True)

    # ------------------------------------------------------------------ core
    def step(self, now: float | None = None) -> bool:
        now = self.clock() if now is None else now
        self._check_reload()
        v = int(getattr(self.store, "version", 0))
        r = int(getattr(self.store, "retries", 0) or 0)
        if self._seen_retries is None:
            self._seen_retries = r
        elif r != self._seen_retries:             # VocabStore.retry(): try everything again, failed exports too
            self._seen_retries = r
            self._setup_notified = False
            with self.lock:
                self._force = True
        if self.needs_setup and now - self._setup_checked >= SETUP_RECHECK_S:
            self._setup_checked = now
            sig = self._text_sig()
            if sig is not None and sig != self._setup_sig:
                self._setup_sig = sig             # clip (re)installed meanwhile: learn the waiting words once
                log.info("the text model install changed: learning the custom words")
                with self.lock:
                    self._force = True
        if self._retry_at is not None and now >= self._retry_at:
            self._retry_at = None
            with self.lock:
                self._force = True
        waiting = False
        with self.lock:
            if v != self._seen:
                self._seen = v
                self._dirty_at = -math.inf if self._initial else now
            forced, trt = self._force, self._force_trt
            debounce = float(getattr(self.cfg, "vocab_rebuild_debounce_s", 3.0))
            due = forced or (self._dirty_at is not None and now - self._dirty_at >= debounce)
            if not due:
                if self._dirty_at is not None and self.state != "waiting":
                    self.state, self.text, self.since = "waiting", "Updating…", now
                    waiting = True
            else:
                self._dirty_at = None
                self._force = self._force_trt = False
                initial, self._initial = self._initial, False
        if not due:
            if waiting:
                self._progress("waiting", "Updating…")
            return False
        try:
            self._build(trt=trt, forced=forced, initial=initial)
        except Exception as e:
            log.exception("vocabulary build failed")
            self._set("failed", "internal error (see log)")
            delay = self._schedule_retry()
            if self._retry_n == 1:
                self._emit_failed(f"internal error: {e} (retrying in {delay:.0f} s)", traceback.format_exc(), 1)
        return True

    def _schedule_retry(self) -> float:
        self._retry_n += 1
        delay = min(RETRY_MAX_S, RETRY_MIN_S * 2 ** (self._retry_n - 1))
        self._retry_at = self.clock() + delay
        return delay

    def _frame_wh(self) -> tuple[int, int]:
        try:
            fs = self.frame_size() if callable(self.frame_size) else self.frame_size
            if fs and int(fs[0]) > 0 and int(fs[1]) > 0:
                return int(fs[0]), int(fs[1])
        except Exception:                         # noqa: BLE001 - the camera may not be open yet
            log.debug("frame size unavailable", exc_info=True)
        return int(getattr(self.cfg, "cam_width", 1920) or 1920), int(getattr(self.cfg, "cam_height", 1080) or 1080)

    def _input_size(self) -> tuple[int, int]:
        try:
            s = self.size() if callable(self.size) else self.size
            if s and int(s[0]) > 0 and int(s[1]) > 0:
                return int(s[0]), int(s[1])
        except Exception:                         # noqa: BLE001
            log.debug("detector input size unavailable", exc_info=True)
        w, h = self._frame_wh()
        return input_size(w, h, int(getattr(self.cfg, "scene_imgsz", 640)))

    def onnx_exists(self, stem: str) -> bool:
        d = self.cache_dir / "onnx"
        try:
            return any(p.with_suffix(".json").is_file() for p in d.glob(f"{stem}_*x*.onnx"))
        except OSError:
            return False

    def _emit_failed(self, reason: str, tail: str = "", code: int = 1) -> None:
        self.failures += 1
        self.last_error = reason
        fn = getattr(self.emit, "emit", self.emit)
        if fn is None:
            return
        try:
            fn("scene_vocab_failed", level="warn", data={"reason": reason, "tail": tail[-TAIL:], "code": int(code)})
        except Exception:
            log.exception("could not emit scene_vocab_failed")

    def _worker(self):
        """The scene worker object behind `reload` (also when a bound method like worker.reload was passed)."""
        r = self.reload
        return getattr(r, "__self__", r) if not hasattr(r, "reload") else r

    def _reload(self):
        fn = getattr(self.reload, "reload", self.reload)
        if fn is None:
            log.info("vocabulary ready (no scene worker attached)")
            return None
        return fn()

    def _check_reload(self) -> None:
        """Confirm the last worker reload. Future(False) is not a failure by itself: the worker answers False at
        once to a reload queued behind a running one, and when detection is off. It is one when the worker is not
        rebuilding any more, is on, and does not run this vocabulary."""
        p = self._pending
        if p is None:
            return
        h, fut = p
        if not fut.done():
            return
        try:
            ok = bool(fut.result(timeout=0))
        except Exception as e:                    # noqa: BLE001
            ok, err = False, str(e)
        else:
            err = ""
        w = self._worker()
        if ok:
            self._pending = None
            return
        if getattr(w, "state", None) == "rebuilding":
            return                                # a queued reload is still running: look again later
        self._pending = None
        det = getattr(w, "detector", None)
        if det is not None and getattr(det, "vocab_hash", None) == h and not getattr(det, "stale", False):
            return                                # the queued reload loaded it
        if getattr(w, "enabled", True) is False or getattr(w, "state", None) == "off":
            return                                # detection is off: it loads the current list when turned on
        why = err or str(getattr(w, "reason", "") or "")
        reason = "the new object list could not be loaded" + (f": {why}" if why else "")
        log.warning("scene detector reload for vocabulary %s failed: %s", h, why or "(see the scene log)")
        with self.lock:
            if self.ready_hash == h:
                self.ready_hash = None            # the next build for this vocabulary reloads again
        self.failures += 1                        # the worker emitted scene_vocab_failed itself
        self.last_error = reason
        self._set("failed", reason)

    def _build(self, trt: bool, forced: bool, initial: bool) -> bool:
        t0 = self.clock()
        model = str(self.cfg.scene_model)
        redo: set[str] | None = None
        for attempt in (0, 1):
            try:
                self._embed_missing(model, only=redo)
            except Exception:
                log.exception("embedding step failed")
            if self._halt.is_set():
                return False
            try:
                ents, names, vecs, bad = self._assemble()
            except _Busy as e:
                delay = self._schedule_retry()
                log.warning("an embedding file can't be read right now (%s): trying again in %.0f s", e, delay)
                self._set("waiting", f"A file is busy: trying again in {delay:.0f} s")
                if self._retry_n == 3:
                    self._emit_failed(f"an embedding file can't be read: {e}", "", 1)
                return False
            except Exception as e:
                log.exception("could not assemble the embeddings")
                self._set("failed", "could not assemble the embeddings")
                self._emit_failed(f"could not assemble the embeddings: {e}", traceback.format_exc(), 1)
                return False
            if not bad:
                break
            if attempt == 0:                      # their bad files were deleted: learn them again right away
                for eid in bad:
                    self.store.set_state(eid, "")
                redo = set(bad)
                continue
            for eid, msg in bad.items():          # learned again and still unusable
                self.store.set_state(eid, msg)
        if not names:
            self._set("idle", "Nothing to look for")
            return False
        h = self.store.active_hash(ents)
        stem = onnx_stem(model, h)
        self.builds += 1
        if not trt and self.onnx_exists(stem):
            self._ready(h, names, t0, reload=h != self.ready_hash and not initial)
            return True
        if not trt and not forced and h == self.failed_hash:
            self._set("failed", self.last_error)     # same vocabulary failed already: wait for an edit / retry
            return False
        if self._halt.is_set():
            return False
        try:
            npz = self.cache_dir / "yoloe" / f"{stem}.npz"
            write_npz(npz, names, vecs, model)
            size = self._input_size()
            self._set("exporting", f"Building detector for {len(names)} things" + (" (GPU engine)" if trt else ""))
            res = self.exporter.export(model, npz, stem, size, build_trt=trt)
        except Exception as e:
            log.exception("vocabulary export could not run")
            reason = f"could not build the detector: {str(e).splitlines()[0][:200] if str(e) else type(e).__name__}"
            self.failed_hash = h
            self._set("failed", reason)
            self._emit_failed(reason, traceback.format_exc(), 1)
            return False
        self.exports += 1
        if self._halt.is_set():
            return False
        if res.code != 0 and trt and self.onnx_exists(stem):
            # only the TensorRT step failed (scene.export exits 1 after writing a valid ONNX + sidecar)
            log.warning("TensorRT engine build failed; the detector runs on OpenVINO / CPU: %s", res.tail[-300:])
            self._ready(h, names, t0, reload=h != self.ready_hash, warning=TRT_FAILED)
            return True
        if res.code != 0:
            reason = {3: "the export needs setup: " + CLIP_INSTALL_CMD, 4: "the exported model has a bad layout"}.get(
                res.code, f"export failed (exit {res.code})")
            log.warning("vocabulary export failed (%s): %s", reason, res.tail[-300:])
            self.failed_hash = h
            self._set("failed", reason)
            self._emit_failed(reason, res.tail, res.code)
            return False
        self.failed_hash = None
        self._ready(h, names, t0, reload=True)
        return True

    def _ready(self, h: str, names: list[str], t0: float, reload: bool, warning: str = "") -> None:
        with self.lock:
            self.ready_hash, self.ready_names = h, list(names)
            self.last_build_s = self.clock() - t0
            self.warning = warning
        if warning:
            self.last_error = warning
        self._retry_n = 0
        self._set("ready", f"{len(names)} things" + (f" · {warning}" if warning else ""))
        if reload:
            try:
                fut = self._reload()
            except Exception as e:
                log.exception("scene detector reload failed")
                self._set("failed", "reload failed")
                self._emit_failed(f"reload failed: {e}")
                with self.lock:
                    self.ready_hash = None
            else:
                if hasattr(fut, "done") and hasattr(fut, "result"):
                    self._pending = (h, fut)
                    try:
                        fut.add_done_callback(lambda _f: self._wake.set())
                    except Exception:             # noqa: BLE001
                        pass
                    self._check_reload()          # already resolved (a fake, or a refused reload)
        try:
            self._touch(h)
            self._prune(str(self.cfg.scene_model))
        except Exception:                         # noqa: BLE001 - housekeeping never fails a build
            log.exception("could not prune old vocabulary exports")

    # ------------------------------------------------------------------ export cache housekeeping
    def _touch(self, h: str) -> None:
        """Mark a vocabulary's export as just used (its sidecar's mtime orders _prune)."""
        d = self.cache_dir / "onnx"
        stem = onnx_stem(str(self.cfg.scene_model), h)
        for p in d.glob(f"{stem}_*x*.json"):
            try:
                os.utime(p)
            except OSError:
                pass

    def _protected(self) -> set[str]:
        keep = {self.ready_hash}
        p = self._pending
        if p is not None:
            keep.add(p[0])
        for vs in (StaticVocab.from_cfg(self.cfg), StaticVocab.catalog(self.cfg)):
            try:
                keep.add(vs.active_hash())
            except Exception:                     # noqa: BLE001
                pass
        det = getattr(self._worker(), "detector", None)
        for k in ("vocab_hash", "wanted_hash"):
            keep.add(getattr(det, k, None))
        return {str(k) for k in keep if k}

    def _prune(self, model: str) -> None:
        """Delete the exports (ONNX + sidecar, NPZ, TensorRT engines) of old vocabularies: all but the newest
        vocab_cache_keep (by last use) and the protected ones (current, default / catalog, running detector)."""
        keep_n = int(getattr(self.cfg, "vocab_cache_keep", KEEP_BUILDS) or KEEP_BUILDS)
        pre = re.escape(model) + r"_v([0-9a-f]{8})"
        pats = [(self.cache_dir / "onnx", re.compile(pre + r"_\d+x\d+.*\.(onnx|json)$")),
                (self.cache_dir / "trt", re.compile(pre + r"_.*\.engine$")),
                (self.cache_dir / "yoloe", re.compile(pre + r"\.npz$"))]
        files: dict[str, list[Path]] = {}
        used: dict[str, float] = {}
        for d, pat in pats:
            try:
                it = list(d.iterdir())
            except OSError:
                continue
            for p in it:
                m = pat.match(p.name)
                if m is None or not p.is_file():
                    continue
                files.setdefault(m.group(1), []).append(p)
                if p.suffix == ".json":
                    try:
                        used[m.group(1)] = max(used.get(m.group(1), 0.0), p.stat().st_mtime)
                    except OSError:
                        pass
        protected = self._protected()
        rest = sorted((h for h in files if h not in protected), key=lambda h: used.get(h, 0.0), reverse=True)
        for h in rest[keep_n:]:
            n = 0
            for p in files[h]:
                try:
                    p.unlink()
                    n += 1
                except OSError as e:              # in use (e.g. another process): next time
                    log.debug("could not delete %s: %s", p.name, e)
            self.pruned += n
            log.info("removed the old detector export for vocabulary %s (%d files)", h, n)

    # ------------------------------------------------------------------ embeddings
    def _text_available(self) -> bool:
        try:
            return bool(self.embedder.text_available())
        except Exception:
            log.exception("text model availability check failed")
            return False

    def _text_sig(self):
        fn = getattr(self.embedder, "text_signature", None)
        if fn is not None:
            try:
                return fn()
            except Exception:                     # noqa: BLE001
                log.debug("clip signature failed", exc_info=True)
                return None
        return True if self._text_available() else None

    def _embed_missing(self, model: str, only: set[str] | None = None) -> None:
        """Compute the missing embeddings of the wanted entries (`only`: just these ids, keeping the rest of the
        needs-setup bookkeeping of the previous call)."""
        wanted = self.store.wanted_entries()
        if only is not None:
            wanted = [e for e in wanted if e["id"] in only]
        pe_dir = Path(self.store.pe_dir)
        text_ok = self._text_available()
        if only is None:
            self.needs_setup = ""
        self._setup_checked = self.clock()
        todo: dict[str, list[dict]] = {}             # prompt -> entries
        for e in wanted:
            if e["kind"] == "visual":
                continue
            st = self.store.state_of(e["id"])
            if Path(e["files"][0]).is_file():
                if st:
                    self.store.set_state(e["id"], "")
                continue
            if not text_ok:
                self.store.set_state(e["id"], NEEDS_SETUP)
                self.needs_setup = CLIP_INSTALL_CMD
                continue
            if st.startswith("error") and e["kind"] != "builtin":
                continue                            # failed before: wait for retry() / an edit (built-ins: retry)
            todo.setdefault(e.get("prompt") or e["name"], []).append(e)
        if not text_ok and self.needs_setup:
            self._setup_sig = self._text_sig()
        if todo and not self._halt.is_set():
            self._set("embedding", f"Learning {len(todo)} word" + ("s" if len(todo) != 1 else ""))
            res = self.embedder.text(model, list(todo), pe_dir)
            bad = []
            for prompt, es in todo.items():
                for e in es:
                    if Path(e["files"][0]).is_file():
                        self.store.set_state(e["id"], "")
                    elif res.code == 3:
                        self.store.set_state(e["id"], NEEDS_SETUP)
                        self.needs_setup = CLIP_INSTALL_CMD
                    else:
                        self.store.set_state(e["id"], f"error: could not learn this word (exit {res.code})")
                        bad.append(prompt)
            if res.code == 3:
                # clip was found but the subprocess could not use it: don't force again until the install changes
                self._setup_sig = self._text_sig()
                if not self._setup_notified:
                    self._setup_notified = True
                    self._emit_failed("custom words need setup: " + CLIP_INSTALL_CMD, res.tail, 3)
            elif bad:
                self._emit_failed("could not learn: " + ", ".join(_unique_str(bad)), res.tail, res.code)
        for e in wanted:
            if e["kind"] != "visual" or self._halt.is_set():
                continue
            st = self.store.state_of(e["id"])
            if st.startswith("error"):
                continue
            exs = e.get("examples", [])
            need = [x for x in exs if not (self.store.dir / x["emb"]).is_file() or x.get("model", model) != model]
            if not need:
                if st:
                    self.store.set_state(e["id"], "")
                continue
            self._set("embedding", f"Learning '{e['name']}'")
            last = None
            for x in need:
                if self._halt.is_set():
                    return
                still = self.store.dir / x["still"]
                if not still.is_file():
                    last = Outcome(2, f"the picture {x['still']} is missing")
                    continue
                res = self.embedder.visual(model, still, x["box"], self.store.dir / x["emb"])
                if res.code == 0 and (self.store.dir / x["emb"]).is_file():
                    self.store.note_embedded(e["id"], x["emb"], model)
                else:
                    last = res
                    log.warning("visual embedding of %s/%s failed (exit %s): %s", e["id"], x["emb"], res.code,
                                res.tail[-300:])
            have = [x for x in exs if (self.store.dir / x["emb"]).is_file()]
            if not have and last is not None:
                self.store.set_state(e["id"], f"error: could not learn this object (exit {last.code})")
                self._emit_failed(f"could not learn '{e['name']}'", last.tail, last.code)
            else:
                self.store.set_state(e["id"], "")
        if not self.needs_setup and only is None:
            self._setup_notified = False

    def _assemble(self) -> tuple[list[dict], list[str], list[np.ndarray], dict[str, str]]:
        """The active entries with one vector each, plus {id: error state} of entries whose bad embedding files
        were deleted (so the store, and therefore active_hash() as the detector computes it, leaves them out
        until they are learned again). Raises _Busy when a file can't be read right now."""
        bad_all: dict[str, str] = {}
        for _ in range(4):
            ents = self.store.active_entries()
            names, vecs, bad, changed = self._vectors(ents)
            bad_all.update(bad)
            if not bad and not changed:
                return ents, names, vecs, bad_all
        raise RuntimeError("embedding files keep changing")

    def _vectors(self, ents: list[dict]) -> tuple[list[str], list[np.ndarray], dict[str, str], bool]:
        """One unit vector per active entry (visual: mean of its examples). Files whose CONTENT is unusable (not
        an embedding, no direction, or a size other than the majority's: another model) are deleted and reported;
        a file that vanished meanwhile only asks for a re-read; one that can't be read raises _Busy."""
        rows: list[tuple[dict, list[tuple[Path, np.ndarray]]]] = []
        bad: dict[str, str] = {}
        changed = False

        def drop(p: Path, eid: str, msg: str) -> None:
            if not _unlink(p):
                raise _Busy(f"{p.name} can't be deleted")
            bad[eid] = msg

        for e in ents:
            vs = []
            for p in e["files"]:
                p = Path(p)
                try:
                    vs.append((p, load_vector(p)))
                except FileNotFoundError:
                    changed = True
                except OSError as ex:
                    raise _Busy(f"{p.name}: {ex.strerror or ex}") from ex
                except Exception as ex:           # noqa: BLE001 - bad content
                    log.warning("embedding %s of %s unusable (%s): deleted", p.name, e["id"], ex)
                    drop(p, e["id"], "error: its embedding was unreadable")
            if vs:
                rows.append((e, vs))
        dims = [v.shape[0] for _, vs in rows for _, v in vs]
        if not dims:
            return [], [], bad, changed
        dim = max(set(dims), key=dims.count)
        out_n, out_v = [], []
        for e, vs in rows:
            wrong = [(p, v) for p, v in vs if v.shape[0] != dim]
            for p, v in wrong:
                log.warning("embedding %s of %s has size %d, not %d: deleted", p.name, e["id"], v.shape[0], dim)
                drop(p, e["id"], "error: embedding from another model")
            good = [v for p, v in vs if v.shape[0] == dim]
            if not good or wrong or e["id"] in bad:
                continue
            try:
                out_v.append(mean_embedding(good))
                out_n.append(e["name"])
            except ValueError as ex:
                log.warning("embedding of %s unusable (%s): deleted", e["id"], ex)
                for p, _ in vs:
                    drop(p, e["id"], "error: its embedding was unreadable")
        return out_n, out_v, bad, changed


def _unlink(p) -> bool:
    try:
        Path(p).unlink(missing_ok=True)
        return True
    except OSError:
        log.warning("could not delete %s", Path(p).name)
        return False


def _unique_str(xs) -> list[str]:
    seen: set[str] = set()
    return [x for x in xs if not (x in seen or seen.add(x))]

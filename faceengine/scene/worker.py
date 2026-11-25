"""SceneWorker (thread "scene"): open-vocabulary detection + view alignment off the hot path (docs/EXTENSIONS_SPEC.md
§10.4, §19.3).

Every 0.1 s it reads the newest `engine.result` (stale sources and preview publishes are skipped) and runs the
synchronous core `step(res, now)`:

- Detection at `hz_eff`: the base rate is scene_hz with people in view and scene_idle_hz otherwise, capped by a
  governor that measures what the scene pass costs the pipeline: engine.timer.v["frame"] is sampled just before an
  inference and 350 ms after it; the EMA of the rise (`budget_delta_ms`) above scene_budget_ms halves the
  governor's cap (floor scene_min_hz; halving the cap, not min(base, cap), so an idle-time sample does not floor the
  people-in-view rate), and 60 s below half the budget raises it by 10 % (up to scene_hz).
- The detector loads lazily (first step >= 5 s after start, so pipeline startup is never delayed). A failure sets
  `state` (missing | error) and emits scene_detector_state once; it is retried every 5 minutes. So is a detector
  whose detect() fails DETECT_FAILS_MAX times in a row (it is dropped, state error). `reload()` builds a new
  detector off-thread (state "rebuilding") and swaps it in atomically: `latest` never goes missing. A reload whose
  detector fell back to the default list (the new list has no export yet) keeps the running detector. A load
  that finishes after set_enabled(False) is dropped, never installed.
- The aligner (scene.align.ViewAligner, imported lazily and guarded; `aligner_factory` is injectable) runs on
  every new frame and gates itself; it keeps working with the detector off. A lost view forces a detection pass
  so the aligner can re-find stored landmarks among fresh detections.
- object_appeared / object_gone for classes in scene_event_classes and vocabulary entries with events on,
  debounced over 3 consecutive passes, with the nearest person (object_near_person body heights) when there is one.
  The debounce state survives a reload; a present class that leaves the watch set, the source changing or
  detection turning off emits object_gone (with duration).
- request_proposals() -> Future: the next pass runs with masks and resolves it with unconfirmed Landmarks
  (scene.landmarks.propose_from_detections, reference space).

`latest` (SceneResult) and `placement` (Placement) are swapped by reference; readers never take a lock.
The vocabulary is read only through the VocabSource protocol (scene.types).
"""
from __future__ import annotations

import concurrent.futures
import logging
import math
import threading
import time

import numpy as np

from ..events.model import pkey_of
from .detector import SceneDetector, SceneUnavailable
from .types import SceneResult, StaticVocab, VocabSource, place_scene_key, vocab_entry

log = logging.getLogger("faceengine.scene")

LOAD_DELAY_S = 5.0                 # first detector load at least this long after start
RETRY_S = 300.0                    # retry a failed load after this long
GOV_SAMPLE_S = 0.35                # governor: sample the pipeline frame time this long after an inference
GOV_CALM_S = 60.0                  # below half the budget this long -> +10 %
DEBOUNCE_N = 3                     # consecutive passes for object_appeared / object_gone
DETECT_FAILS_MAX = 3               # consecutive detect() failures before the detector is dropped (and retried)
POLL_S = 0.1
KP_CONF = 0.35


def _first_line(e: BaseException) -> str:
    s = str(e).strip()
    return s.splitlines()[0][:200] if s else type(e).__name__


def _emitter(emit):
    if emit is None:
        return lambda *a, **k: None
    return getattr(emit, "emit", emit)


class SceneWorker(threading.Thread):
    """See the module docstring.

        SceneWorker(cfg, engine, emit, store=None, aligner_factory=None, detector_factory=SceneDetector,
                    vocab=None, proposer=None, clock=time.perf_counter, load_delay_s=LOAD_DELAY_S)

    detector_factory(cfg, frame_w, frame_h, vocab) -> object with .detect(frame, masks) / .names / .device
    aligner_factory(cfg, store) -> object with .step(frame, mirror, person_boxes_px, now, objects=None)
    proposer(objects, masks, store, placement) -> list[Landmark]  (default: landmarks.propose_from_detections)
    """

    def __init__(self, cfg, engine, emit=None, store=None, aligner_factory=None, detector_factory=SceneDetector,
                 vocab: VocabSource | None = None, proposer=None, clock=time.perf_counter,
                 load_delay_s: float = LOAD_DELAY_S):
        super().__init__(name="scene", daemon=True)
        self.cfg = cfg
        self.engine = engine
        self.emit = _emitter(emit)
        self.store = store
        self.vocab: VocabSource = vocab if vocab is not None else StaticVocab.from_cfg(cfg)
        self.detector_factory = detector_factory
        self.proposer = proposer
        self.clock = clock
        self.load_delay_s = float(load_delay_s)
        # published state (atomic swaps)
        self.latest: SceneResult | None = None
        self.placement = None
        self.state = "starting" if cfg.scene_enable else "off"
        self.reason = ""
        self.progress = ""
        self.ms = 0.0
        self.budget_delta_ms = 0.0
        self.passes = 0
        self.errors = 0
        self.detector = None
        self.aligner = None
        self.enabled = bool(cfg.scene_enable)
        # internals
        self._t0: float | None = None
        self._retry_at = 0.0
        self._emitted_state: tuple[str, str] | None = None
        self._load_lock = threading.Lock()
        self._loading = False                     # a lazy load is building a detector (outside the lock)
        self._detect_fails = 0                    # consecutive detect() failures
        self._reloading = False
        self._reload_again = False
        self._last_detect = -math.inf
        self._last_res = None
        self._last_align_res = None
        self._gov_cap = float(cfg.scene_hz)
        self._gov_pending: tuple[float, float] | None = None       # (due, frame ms before)
        self._gov_calm_since: float | None = None
        self._has_people = False
        self._src_id: int | None = None
        self._scene = ""
        self._frame_wh: tuple[int, int] | None = None
        self._pl_key = None
        self._proposals: list[concurrent.futures.Future] = []
        self._prop_lock = threading.Lock()
        self._force_detect = False
        self._obj: dict[str, dict] = {}           # class -> debounce state
        self._watch_cache: tuple | None = None    # (key, class -> entry) for _event_classes
        self._halt = threading.Event()             # (Thread has its own _stop)
        self._aligner_factory = aligner_factory
        if store is not None:
            try:
                if aligner_factory is None:
                    from .align import ViewAligner
                    self._aligner_factory = ViewAligner
                self.aligner = self._aligner_factory(cfg, store)
            except Exception:
                log.exception("view aligner unavailable; places will not follow camera moves")
                self.aligner = None

    # ------------------------------------------------------------------ rates
    @property
    def target_hz(self) -> float:
        """The rate the user asked for (Objects page slider), clamped to something sane."""
        return max(0.05, min(10.0, float(self.cfg.scene_hz)))

    @property
    def base_hz(self) -> float:
        # an empty room never runs faster than the people-in-view rate the user chose
        return self.target_hz if self._has_people else min(float(self.cfg.scene_idle_hz), self.target_hz)

    @property
    def governed(self) -> bool:
        return bool(getattr(self.cfg, "scene_governor", True))

    @property
    def hz_eff(self) -> float:
        if not self.governed:
            return max(1e-3, self.base_hz)
        return max(1e-3, min(self.base_hz, self._gov_cap))

    def set_rate(self) -> None:
        """The rate setting (or the smoothing switch) changed: start again from the new rate. With smoothing on, the
        governor may slow it down again if the video stutters."""
        self._gov_cap = self.target_hz
        self._gov_calm_since = None
        self._last_detect = -math.inf                         # apply at once instead of after the old interval
        log.info("object detection rate %.2f Hz (keep video smooth: %s)", self.target_hz,
                 "on" if self.governed else "off")

    # ------------------------------------------------------------------ control
    def set_enabled(self, on: bool) -> None:
        """Detector on/off (the aligner keeps running). Off releases the detector (and its VRAM); a load or reload
        still building drops its detector instead of installing it. Present objects get object_gone on the scene
        thread's next step."""
        on = bool(on)
        with self._load_lock:
            if on == self.enabled:
                return
            self.enabled = on
            if on:
                self._retry_at = 0.0
                self._detect_fails = 0
                self._set_state("starting", "")
            else:
                self.detector = None
                self.latest = None
                self._pop_device()
                self._set_state("off", "object detection is off")
        if not on:
            self._fail_proposals(SceneUnavailable("off", "object detection is off"))

    def request_proposals(self) -> concurrent.futures.Future:
        """A one-shot masked pass on the next step; resolves to a list of unconfirmed Landmarks (reference space)."""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        if not self.enabled or self.state in ("missing", "error", "off"):
            fut.set_exception(SceneUnavailable(self.state if self.state != "starting" else "off",
                                               self.reason or "object detection is off"))
            return fut
        with self._prop_lock:
            self._proposals.append(fut)
        return fut

    def set_progress(self, text: str | None) -> None:
        """Progress text of a vocabulary rebuild (for a VocabRebuilder; optional). Kept until the caller clears it
        with ""/None, whatever the worker state (it is "ok" while the rebuilder embeds and exports)."""
        self.progress = text or ""

    def reload(self) -> concurrent.futures.Future:
        """Build a new detector for the current vocabulary off-thread and swap it in atomically (the old one keeps
        running until then). Emits scene_vocab_changed {names, device, build_s}, or scene_vocab_failed and keeps
        the old detector. A call during a reload queues exactly one more. Returns a Future[bool]."""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._load_lock:
            if self._reloading:
                self._reload_again = True
                fut.set_result(False)
                return fut
            self._reloading = True
        self._prev_state = (self.state, self.reason)
        self._set_state("rebuilding", "loading the new object list", emit=False)
        t = threading.Thread(target=self._reload_job, args=(fut,), name="scene-reload", daemon=True)
        t.start()
        return fut

    def _reload_job(self, fut: concurrent.futures.Future) -> None:
        ok = False
        try:
            while True:
                ok = self._reload_once()
                with self._load_lock:
                    if not self._reload_again:
                        self._reloading = False
                        break
                    self._reload_again = False
        except Exception:
            log.exception("scene detector reload crashed")
            with self._load_lock:
                self._reloading = False
        finally:
            if not fut.done():
                fut.set_result(ok)

    def _reload_once(self) -> bool:
        t0 = time.perf_counter()
        w, h = self._frame_size()
        if not self.enabled:
            self._set_state("off", "object detection is off", emit=False)
            return False
        try:
            det = self.detector_factory(self.cfg, w, h, self.vocab)
        except Exception as e:
            reason = e.reason if isinstance(e, SceneUnavailable) else _first_line(e)[:200]
            log.warning("scene detector reload failed: %s", reason)
            self.emit("scene_vocab_failed", level="warn", data={"reason": reason, "tail": "", "code": 1})
            if self.detector is not None:
                self._set_state("ok", "", emit=False)
            elif isinstance(e, SceneUnavailable):
                self._set_state(e.state, e.reason)
            else:
                self._set_state("error", reason)
            return False
        build_s = time.perf_counter() - t0
        with self._load_lock:
            if not self.enabled:                                # turned off while building: drop it
                self._set_state("off", "object detection is off", emit=False)
                return False
            cur = self.detector
            if cur is not None and getattr(det, "stale", False) and (
                    not getattr(cur, "stale", False)
                    or getattr(cur, "vocab_hash", None) == getattr(det, "vocab_hash", None)):
                # the new list has no export yet: the detector fell back to the default list. Keep the one that
                # runs (the rebuilder reloads again once the export exists).
                log.info("scene detector reload skipped: no export yet for vocabulary %s; keeping %s",
                         getattr(det, "wanted_hash", "?"), getattr(cur, "stem", "the current detector"))
                self._set_state("ok", "", emit=False)
                return False
            self.detector = det                                 # atomic swap; object debounce state is kept
            self._detect_fails = 0
            self._set_device(det)
            self._set_state("ok", "")
        names = list(getattr(det, "names", []))
        device = str(getattr(det, "device", "?"))
        log.info("scene detector reloaded: %d classes on %s in %.1f s", len(names), device, build_s)
        self.emit("scene_vocab_changed", data={"names": names, "device": device, "build_s": round(build_s, 2)})
        return True

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        self._t0 = self.clock()
        while not self._halt.is_set():
            try:
                self.step(getattr(self.engine, "result", None), self.clock())
            except Exception:
                self.errors += 1
                log.exception("scene step failed")
            self._halt.wait(POLL_S)
        self._fail_proposals(SceneUnavailable("off", "scene worker stopped"))

    # ------------------------------------------------------------------ core
    def step(self, res, now: float) -> None:
        """Synchronous core: governor sample, lazy load, detection (if due), alignment, placement refresh."""
        if self._t0 is None:
            self._t0 = now
        self._governor_sample(now)
        if res is None:
            return
        cam = getattr(self.engine, "camera", None)
        src = getattr(res, "src", None)
        if cam is not None and src is not cam:
            return                                             # a previous source's result
        if not getattr(res, "analysed", True):
            return                                             # preview / warm-up publish
        frame = getattr(res, "frame", None)
        if frame is None:
            return
        H, W = frame.shape[:2]
        self._frame_wh = (W, H)
        if id(src) != self._src_id:
            self._new_source(src, W, H)
        self._has_people = bool(res.views)
        self._refresh_placement(src)
        fresh = None
        if not self.enabled and self._obj:
            self._close_objects()                              # detection turned off: close present objects
        if self.enabled and self.detector is None and not self._reloading and not self._loading:
            self._maybe_load(W, H, now)
        new_frame = res is not self._last_res
        with self._prop_lock:
            want_masks = bool(self._proposals)
        if self.enabled and self.detector is not None and new_frame:
            due = now - self._last_detect >= 1.0 / self.hz_eff
            if due or want_masks or self._force_detect:
                fresh = self._detect(res, now, want_masks)
        if self.aligner is not None and res is not self._last_align_res:
            self._last_align_res = res
            self._align(res, now, fresh)
            self._refresh_placement(src)

    def _new_source(self, src, W: int, H: int) -> None:
        self._close_objects()                                  # object_gone for the previous source's objects
        self._src_id = id(src)
        self.latest = None
        self._obj = {}
        self._last_res = self._last_align_res = None
        try:
            self._scene = place_scene_key(src) if src is not None else ""
        except Exception:
            self._scene = ""
        store = self.store
        if store is not None and self._scene and getattr(store, "scene", None) != self._scene:
            try:
                store.open_scene(self._scene, (W, H))
            except Exception:
                log.exception("could not open places for the new source")
        self._pl_key = None

    def _refresh_placement(self, src) -> None:
        store = self.store
        if store is None:
            return
        mirror = bool(getattr(src, "mirror", False))
        key = (getattr(store, "version", None), mirror)
        if key == self._pl_key:
            return
        try:
            self.placement = store.placement(mirror)
            self._pl_key = key
        except Exception:
            log.exception("placement refresh failed")

    # ------------------------------------------------------------------ detector lifecycle
    def _frame_size(self) -> tuple[int, int]:
        if self._frame_wh:
            return self._frame_wh
        cam = getattr(self.engine, "camera", None)
        w, h = getattr(cam, "width", 0), getattr(cam, "height", 0)
        if w and h:
            return int(w), int(h)
        return int(self.cfg.cam_width), int(self.cfg.cam_height)

    def _maybe_load(self, W: int, H: int, now: float) -> None:
        t0 = now if self._t0 is None else self._t0
        if now - t0 < self.load_delay_s or now < self._retry_at:
            return
        with self._load_lock:
            if self._reloading or self._loading or self.detector is not None or not self.enabled:
                return
            self._loading = True                        # built outside the lock: reload() / set_enabled never wait
        try:
            try:
                det = self.detector_factory(self.cfg, W, H, self.vocab)
            except SceneUnavailable as e:
                with self._load_lock:
                    self._retry_at = now + RETRY_S
                    if self.enabled:
                        self._set_state(e.state, e.reason)
                self._fail_proposals(e)
                return
            except Exception as e:
                log.exception("scene detector failed to load")
                err = SceneUnavailable("error", str(e).splitlines()[0][:200] if str(e) else type(e).__name__)
                with self._load_lock:
                    self._retry_at = now + RETRY_S
                    if self.enabled:
                        self._set_state("error", err.reason)
                self._fail_proposals(err)
                return
            with self._load_lock:
                if not self.enabled or self.detector is not None:
                    return                              # turned off, or a reload installed one meanwhile
                self.detector = det
                self._detect_fails = 0
                self._set_device(det)
                self._set_state("ok", "")
        finally:
            self._loading = False

    def _set_device(self, det) -> None:
        try:
            self.engine.devices["scene"] = str(getattr(det, "device", "?"))
        except Exception:
            pass

    def _pop_device(self) -> None:
        try:
            self.engine.devices.pop("scene", None)
        except Exception:
            pass

    def _set_state(self, state: str, reason: str, emit: bool = True) -> None:
        # progress is owned by set_progress (the VocabRebuilder sets it while embedding / exporting, when this
        # worker is still "ok", and clears it when done): a state change never wipes it
        self.state, self.reason = state, reason
        if emit and (state, reason) != self._emitted_state:
            self._emitted_state = (state, reason)
            level = "warn" if state in ("missing", "error") else "info"
            if level == "warn":
                log.warning("scene detector %s: %s", state, reason)
            else:
                log.info("scene detector %s%s", state, f": {reason}" if reason else "")
            self.emit("scene_detector_state", level=level, data={"state": state, "reason": reason})

    def _fail_proposals(self, err: Exception) -> None:
        with self._prop_lock:
            futs, self._proposals = self._proposals, []
        for f in futs:
            if not f.done():
                f.set_exception(err)

    # ------------------------------------------------------------------ detection
    def _detect(self, res, now: float, masks: bool):
        det = self.detector
        if det is None:
            return None
        self._last_res = res
        self._last_detect = now
        self._force_detect = False
        with self._prop_lock:
            futs = self._proposals if masks else []
            if masks:
                self._proposals = []
        timer = getattr(getattr(self.engine, "timer", None), "v", None)
        before = timer.get("frame") if isinstance(timer, dict) else None
        t = time.perf_counter()
        try:
            objs, mask_list = det.detect(res.frame, masks=masks)
        except Exception as e:
            self.errors += 1
            self._detect_fails += 1
            if self._detect_fails == 1:
                log.exception("scene detection failed")
            else:                                              # one traceback per failure streak
                log.warning("scene detection failed again (%d in a row): %s", self._detect_fails, _first_line(e))
            for f in futs:
                if not f.done():
                    f.set_exception(e)
            if self._detect_fails >= DETECT_FAILS_MAX:
                self._drop_failing(det, e, now)
            return None
        self._detect_fails = 0
        ms = (time.perf_counter() - t) * 1000.0
        if before is not None and self._gov_pending is None:
            self._gov_pending = (now + GOV_SAMPLE_S, float(before))
        self.ms = ms if self.passes == 0 else 0.8 * self.ms + 0.2 * ms
        self.passes += 1
        H, W = res.frame.shape[:2]
        self.latest = SceneResult(id(res.src), int(res.idx), float(res.ts), time.time(), (W, H), tuple(objs), ms)
        try:
            self._object_events(res, objs)
        except Exception:
            log.exception("object events failed")
        if futs:
            self._resolve_proposals(futs, objs, mask_list)
        return objs

    def _drop_failing(self, det, e: Exception, now: float) -> None:
        """Take a detector whose detect() keeps failing out of service; the lazy load retries after RETRY_S."""
        reason = f"detection keeps failing on {getattr(det, 'device', '?')}: {_first_line(e)}"
        with self._load_lock:
            if self.detector is not det:                       # a reload / disable already replaced it
                return
            self.detector = None
            self.latest = None
            self._detect_fails = 0
            self._retry_at = now + RETRY_S
            self._pop_device()
            self._set_state("error", reason)
        self._fail_proposals(SceneUnavailable("error", reason))

    def _resolve_proposals(self, futs, objs, mask_list) -> None:
        try:
            props = self._propose(objs, mask_list)
        except Exception as e:
            log.exception("landmark proposals failed")
            for f in futs:
                if not f.done():
                    f.set_exception(e)
            return
        for lm in props:
            self.emit("landmark_proposed", scene=self._scene, place=lm.id, place_name=lm.name, place_kind=lm.kind,
                      what=lm.cls or None, conf=float(lm.conf))
        for f in futs:
            if not f.done():
                f.set_result(list(props))

    def _propose(self, objs, mask_list) -> list:
        if self.proposer is not None:
            return list(self.proposer(objs, mask_list, self.store, self.placement))
        from .landmarks import propose_from_detections
        return propose_from_detections(objs, existing=self.store if self.store is not None else None,
                                       classes=self.cfg.landmark_classes, placement=self.placement,
                                       masks=mask_list)

    # ------------------------------------------------------------------ governor
    def _governor_sample(self, now: float) -> None:
        pend = self._gov_pending
        if pend is None or now < pend[0]:
            return
        self._gov_pending = None
        timer = getattr(getattr(self.engine, "timer", None), "v", None)
        after = timer.get("frame") if isinstance(timer, dict) else None
        if after is None:
            return
        self.budget_delta_ms = 0.8 * self.budget_delta_ms + 0.2 * (float(after) - pend[1])
        if not self.governed:                                  # measured (shown in health), but not acted on
            return
        budget = float(self.cfg.scene_budget_ms)
        top = self.target_hz
        floor = min(float(self.cfg.scene_min_hz), top)
        if self.budget_delta_ms > budget:
            # halve the governor's own cap (not min(base, cap)): an over-budget sample while the room is idle
            # must not floor the people-in-view rate in one step
            new = max(floor, min(self._gov_cap, top) / 2.0)
            if new < self._gov_cap:
                log.info("scene detector throttled to %.2f Hz (pipeline +%.1f ms)", new, self.budget_delta_ms)
            self._gov_cap = new
            self._gov_calm_since = None
        elif self.budget_delta_ms < budget / 2.0:
            if self._gov_calm_since is None:
                self._gov_calm_since = now
            elif now - self._gov_calm_since >= GOV_CALM_S and self._gov_cap < top:
                self._gov_cap = min(top, self._gov_cap * 1.1)
                self._gov_calm_since = now
        else:
            self._gov_calm_since = None

    # ------------------------------------------------------------------ alignment
    def _align(self, res, now: float, fresh) -> None:
        src = res.src
        mirror = bool(getattr(src, "mirror", False))
        boxes = [np.asarray(v.box, np.float32) for v in res.views if getattr(v, "box", None) is not None]
        try:
            events = self.aligner.step(res.frame, mirror, boxes, now, objects=fresh)
        except Exception:
            log.exception("alignment step failed")
            return
        for typ, fields in events or ():
            try:
                self.emit(typ, ts=float(res.ts), scene=self._scene, **dict(fields or {}))
            except Exception:
                log.exception("could not emit %s", typ)
        if getattr(self.aligner, "needs_redetect", False) and self.detector is not None:
            self._force_detect = True                          # the aligner re-finds landmarks in fresh detections

    # ------------------------------------------------------------------ object events
    def _event_classes(self, names) -> dict[str, dict]:
        """class name -> vocabulary entry (or a minimal one) for classes that emit object events. Cached per
        vocabulary revision (VocabStore.entries_rev(), else its version), class list and scene_event_classes."""
        vocab = self.vocab
        rev_fn = getattr(vocab, "entries_rev", None)
        try:
            rev = rev_fn() if rev_fn is not None else getattr(vocab, "version", None)
        except Exception:
            rev = None
        key = (id(vocab), rev, tuple(names), str(getattr(self.cfg, "scene_event_classes", "")))
        cached = self._watch_cache
        if rev is not None and cached is not None and cached[0] == key:
            return cached[1]
        listed = set(self.cfg.list("scene_event_classes")) if hasattr(self.cfg, "list") else set()
        out: dict[str, dict] = {}
        for n in names:
            e = vocab_entry(vocab, n)
            if n in listed or (e is not None and e.get("events")):
                out[n] = e or {"id": n, "name": n, "kind": "builtin"}
        self._watch_cache = (key, out)
        return out

    def _object_events(self, res, objs) -> None:
        names = list(getattr(self.detector, "names", []) or [])
        watch = self._event_classes(names)
        best: dict[str, object] = {}
        for o in objs:
            if o.cls in watch and (o.cls not in best or o.conf > best[o.cls].conf):
                best[o.cls] = o
        H, W = res.frame.shape[:2]
        for c in list(self._obj):
            if c not in watch:                                 # left the watch set (vocabulary change / events off)
                st = self._obj.pop(c)
                if st["present"]:
                    dur = float(res.ts) - st["since"] if st["since"] is not None else None
                    self._emit_object("object_gone", res, st["entry"], st["obj"], W, H, dur)
        for c, entry in watch.items():
            st = self._obj.setdefault(c, {"seen": 0, "miss": 0, "present": False, "obj": None, "since": None,
                                          "last": None, "entry": entry})
            st["entry"] = entry
            o = best.get(c)
            if o is not None:
                st["seen"] += 1
                st["miss"] = 0
                st["obj"] = o
                st["last"] = float(res.ts)
                if not st["present"] and st["seen"] >= DEBOUNCE_N:
                    st["present"], st["since"] = True, float(res.ts)
                    self._emit_object("object_appeared", res, entry, o, W, H, None)
            else:
                st["miss"] += 1
                st["seen"] = 0
                if st["present"] and st["miss"] >= DEBOUNCE_N:
                    st["present"] = False
                    dur = float(res.ts) - st["since"] if st["since"] is not None else None
                    self._emit_object("object_gone", res, entry, st["obj"], W, H, dur)

    def _close_objects(self) -> None:
        """object_gone for every present object (source change, detection off), timed at its last sighting; the
        debounce state is cleared. Scene thread only."""
        objs, self._obj = self._obj, {}
        for c, st in objs.items():
            if not st["present"]:
                continue
            entry = st.get("entry") or {"id": c, "name": c, "kind": "builtin"}
            name = str(entry.get("name") or c)
            ts = st["last"] if st.get("last") is not None else st["since"]
            data = {"entry_id": str(entry.get("id") or name), "name": name, "kind": str(entry.get("kind") or "builtin")}
            fields: dict = {"what": st["obj"].cls if st["obj"] is not None else name, "scene": self._scene}
            if ts is not None:
                fields["ts"] = float(ts)
                if st["since"] is not None:
                    fields["duration"] = max(0.0, float(ts) - float(st["since"]))
            try:
                self.emit("object_gone", data=data, **fields)
            except Exception:
                log.exception("could not emit object_gone")

    def _emit_object(self, typ: str, res, entry: dict, o, W: int, H: int, duration) -> None:
        name = str(entry.get("name") or (o.cls if o is not None else ""))
        data = {"entry_id": str(entry.get("id") or name), "name": name, "kind": str(entry.get("kind") or "builtin")}
        fields: dict = {"what": o.cls if o is not None else name, "ts": float(res.ts), "scene": self._scene}
        if o is not None:
            fields["conf"] = round(float(o.conf), 3)
            v = near_person(o, res.views, W, H, float(self.cfg.object_near_person))
            if v is not None:
                data["near_person"] = pkey_of(v)
                data["near_name"] = getattr(v, "label", None)
                fields.update(subject=pkey_of(v), identity=getattr(v, "identity", None),
                              name=getattr(v, "label", None), unnamed=bool(getattr(v, "unnamed", False)))
        if duration is not None:
            fields["duration"] = max(0.0, float(duration))
        self.emit(typ, data=data, **fields)

    def latest_pair(self):
        """(latest SceneResult, the engine result it analysed) when they still belong together, else None: lets a
        still be frozen on exactly the frame its detections came from (Objects page click-to-track)."""
        lat, res = self.latest, self._last_res
        if lat is None or res is None or getattr(res, "frame", None) is None:
            return None
        try:
            if int(res.idx) != int(lat.idx) or id(res.src) != lat.src_id:
                return None
        except Exception:
            return None
        return lat, res

    # ------------------------------------------------------------------ health
    def health(self) -> dict:
        det = self.detector
        return {"state": self.state, "reason": self.reason, "progress": self.progress,
                "device": str(getattr(det, "device", "")) if det is not None else "",
                "classes": len(getattr(det, "names", []) or []) if det is not None else 0,
                "stale_vocab": bool(getattr(det, "stale", False)), "hz_eff": round(self.hz_eff, 3),
                "hz_target": round(self.base_hz, 3), "governed": self.governed,
                "ms": round(self.ms, 2), "budget_delta_ms": round(self.budget_delta_ms, 2), "passes": self.passes,
                "errors": self.errors, "aligner": getattr(self.aligner, "state", None)}


def _anchor_points(v, W: int, H: int) -> tuple[list[np.ndarray], float]:
    """Hands + torso points (px) of a view, and its body height (px)."""
    box = np.asarray(v.box, np.float32).reshape(4)
    bh = float(box[3] - box[1])
    if getattr(v, "kind", "person") == "face":
        bh *= 3.0                                      # a face box is about a third of a body height
    pts: list[np.ndarray] = []
    kp = getattr(v, "pose", None)
    if isinstance(kp, np.ndarray) and kp.ndim == 2 and kp.shape[0] >= 13:
        for i in (9, 10):
            if kp[i, 2] > KP_CONF:
                pts.append(kp[i, :2].astype(np.float32))
        torso = [kp[i, :2] for i in (5, 6, 11, 12) if kp[i, 2] > KP_CONF]
        if torso:
            pts.append(np.mean(torso, axis=0).astype(np.float32))
    if not pts:
        pts.append(np.float32([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]))
    return pts, max(bh, 1.0)


def near_person(obj, views, W: int, H: int, max_heights: float):
    """The view whose hands / torso are nearest to the object's box centre, if within `max_heights` body
    heights; else None."""
    cx, cy = obj.center
    c = np.float32([cx * W, cy * H])
    best, best_d = None, float(max_heights)
    for v in views or ():
        if getattr(v, "box", None) is None:
            continue
        try:
            pts, bh = _anchor_points(v, W, H)
        except Exception:
            continue
        d = min(float(np.linalg.norm(p - c)) for p in pts) / bh
        if d <= best_d:
            best, best_d = v, d
    return best

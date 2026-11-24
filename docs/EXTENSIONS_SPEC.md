# Face Engine extensions: implementation spec (v1)

Repo: `C:\Users\User\Documents\Projects\Face_engine`.

This spec starts from **Proposal 0**, which had the highest mean judge score (7.5) and the fewest edits to existing files. It adds the grafts the judges agreed on:

- From P2: `next_result`, time-based reconnect, a subprocess-isolated YOLOE export, `EpisodeBehaviour`/`StateBehaviour`, `FrameCtx.renames`, and a heartbeat supervisor.
- From P1: a registry primitive, `behaviours=all`, mapping plugin params to Config fields, `EventType.ends` with `for:` rules, declarative metrics, and per-device landmark keys.
- From P0: the thumbnail-gated aligner, mask decoding only on proposal, editing on a frozen still, exit-code policy, and `${VAR}` credentials.

Every claim about existing code was re-checked against the files on 2026-11-24. The "Verified facts" section (§1) lists what the design relies on, with line numbers.

Hard constraints:

- Identity and recognition behaviour does not change.
- New code consumes `FrameResult`.
- Every stage drops stale work.
- One bad item never kills a thread.
- All tunables live in `config.py` and can be set with `--set`.
- Existing tests stay green.
- No RTSP credentials are stored or logged.
- The code matches the existing style:
  - `from __future__ import annotations`
  - a module docstring
  - `log = logging.getLogger("faceengine.<mod>")`
  - dataclasses
  - named daemon threads
  - try/except with `log.exception` around each item of work
  - lines of at most 120 columns.

---

## 1. Verified facts the design depends on

| Fact | Where |
|---|---|
| `FrameResult(frame, idx, ts, views, timings={}, src=None)`; no preview flag | engine.py:86-93 |
| Preview/warm-up publish has `views=[]`, and the same frame/idx is then republished analysed | engine.py:317-326, :371 |
| `latest(after_idx)` waits on `idx > after_idx` and returns `self.result` even on timeout; idx restarts at 0 per Camera | engine.py:252-256, camera.py:148 |
| The switch branch (`_cut`, `enter_scene`, `curator.new_camera`) and `cam.read` are unguarded, so an exception kills `detect` while `running` stays True | engine.py:295-300 |
| `_open_source` builds `Camera(source, w, h, fps, mirror, hold_at_end=, warmup=True)` | engine.py:176-186 |
| `switch_source` logs the raw source (:206, :212, :219) and returns `str(e)` (:213) | engine.py:193-220 |
| `stop()` does not notify `result_cond` | engine.py:222-229 |
| `Clusterer(cfg, gallery, on_event=None, on_merge=None)` stores `self.on_event` / `self.on_merge` as instance attributes | clustering.py:53-57 |
| Engine passes the bound `self.ids._event` positionally; `on_merge` is a lambda that resolves `self.ids.identity_removed` at call time | engine.py:109-110 |
| `IdentityManager._event(msg)` does `log.info` and appends to `events` deque(maxlen=6); it is called as `self._event(...)` inside identity.py, so an instance attribute shadows it | identity.py:304, :315-317 |
| `identity_removed(ident, into=None)` is called by the engine lambda, by bridge.py:781 (merge) and :818 (delete), and internally at identity.py:1195 via `self.` | identity.py:1147 |
| `View` field order: key, kind, box, pose, face, label, identity, conf, source, color_key, detail, unnamed, contact, face_own | identity.py:245-261 |
| `ids.gen` is bumped by `reset_tracks` (every cut: seek or switch) | identity.py:285, :1069 |
| `ids._wall0`, `ids.session` (`%Y%m%d%H%M%S`) | identity.py:305, :312 |
| `scene_key()` returns `"live"` for every camera and stream | camera.py:77-82 |
| `Camera.name = basename if file else source` (leaks the URL); `self.mirror = mirror and is_local(source)`; bridge setSetting updates `camera.mirror` live | camera.py:144-145, bridge.py:886-887 |
| RuntimeError messages carry the URL (:174, :216); logs at :180, :354, :359 | camera.py |
| Stream open: env `OPENCV_FFMPEG_CAPTURE_OPTIONS` setdefault, `VideoCapture(src, CAP_FFMPEG)`, BUFFERSIZE 1, no timeouts | camera.py:205-210 |
| `_run_live` reconnects after `fails > 100` with a fixed `sleep(1.0)`; `fps` is only updated on frames | camera.py:338-370 |
| `Camera.stop()` sets `_wake` (so `_wake.wait(t)` is interruptible) | camera.py:434-438 |
| `Config.set` coerces bool/int/float/str by the current value's type; unknown key raises KeyError | config.py:153-166 |
| `load_settings` ignores unknown keys; `load_yaml` raises | config.py:171-192 |
| run.py configures logging AFTER `--set` parsing; `startup failed` gives `sys.exit(1)` | run.py:29-62 |
| gui/app.py `_setup_logging` duplicates run.py | gui/app.py:19-28 |
| gui/app.py logs the source at :45; image provider at :82; context property at :83; screenshot `seq=[0,1,2,3,0]` at :100 | gui/app.py |
| Bridge masking sites: toast `err[:80]` :316, `save_setting("source")` :324, toast `camera.name` :326, `settings.source` :568, `cameraName` :695 | gui/bridge.py |
| `Bridge._tick` reads `engine.result` directly; `_slow_tick` runs every 400 ms; `boot()` builds Engine on a thread; `shutdown()` stops the timers and the engine | bridge.py:208-237, :602, :679 |
| The Sidebar Repeater model has 3 entries; Settings is hard-coded to `3`; Main.qml PageHost index 3 = Settings | Sidebar.qml:44-48, :72-73; Main.qml:119-123 |
| LivePage `overlay` Item = `vo.contentRect`; `setVideoSink` is called only in `VideoOutput.Component.onCompleted` | LivePage.qml:91-116 |
| `_TRTRunner` engine cache tag = `f"{stem}_{shape}_{fp16}_trt{ver}"`, file `CACHE/trt/<tag>.engine`; builds under `_trt_build_lock` with a 1 GiB workspace | backends.py:197, :213-222, :263 |
| `_TRTRunner.run` / `run_image` copy every output to the CPU (`.float().cpu()`) | backends.py:283, :299 |
| Default CUDA stream priority (0) is the lowest: no "lower-priority" scene stream is possible | backends.py:226 |
| `Model(path, devices, shape, fp16=True, name=None, batch_outputs=True, cpu_threads=0)`; `.image(img, mean, scale)` under a per-Model lock | backends.py:311-354 |
| `persons.input_size(w, h, long_side)`, `export_onnx` pattern, `_export_lock`, letterbox maths in `detect()` | persons.py:27-148 |
| ultralytics 8.4.216: `YOLOE.set_classes(classes, embeddings=None)` calls `get_text_pe` only without embeddings; `save_prompt_embeddings(npz)` / `load_prompt_embeddings(npz)` with keys {embeddings, names, model} | .venv/.../models/yolo/model.py:353-438 |
| `setup_models.main()` has `--yolo`, `--imgsz`, `--skip-yolo`; getters print `[ok]` | setup_models.py:175-225 |
| ui.py imports `.engine` at module top, so new modules must NOT import `faceengine.ui` | ui.py:13 |
| Tests are plain scripts with a `__main__` runner; pytest is not installed | tests/*.py |

---

## 2. Architecture overview

```
camera ─► detect ─► Engine.result (slot) ──┬─► Bridge._tick (Qt, unchanged)
                     (unchanged)           ├─► feed   (10 Hz)  Presence → Zones → Behaviours ─► bus
                                           ├─► scene  (1 / 0.2 Hz) YOLOE + ViewAligner ─► SceneResult, Placement (atomic swaps)
                                           ├─► mjpeg  (5 fps, only while clients are connected)
                                           └─► health (1 Hz: camera/pipeline probes, heartbeat file)
ids._event / clusterer.on_event / ids.identity_removed ──(instance taps, O(1) emit)──► bus
bus ("events" thread) ─► sinks (jsonl, stdout, ring, sqlite store) ─► processors (RuleEngine) ─► subscriptions (SSE, GUI)
RuleEngine ─► NotifyDispatcher ("notify" thread) ─► notifiers (log, dry_run; future ntfy/discord/telegram/tts)
```

Principles:

1. **Nothing new runs on detect, recog or reid.** The detect thread gets no hook at all, so its added cost is zero.
2. **Every component has a synchronous core** (`process(ctx)`, `step(res)`, `handle(ev, now)`), and its thread only wraps that core. Tests call the cores directly without threads.
3. **Every edge between threads is a newest-only slot or a bounded drop-oldest queue with a drop counter.** All counters are reported in health.
4. **New modules never import `faceengine.engine` or `faceengine.ui`.** They duck-type `FrameResult` (`.frame .idx .ts .views .src .analysed`). Only `service/runtime.py` touches the Engine object, which it receives as a parameter.
5. **Shared state is published as frozen snapshots swapped by reference** (`SceneResult`, `Placement`, health snapshot). Readers never take a writer's lock.
6. **No new dependencies.** The stack is stdlib `http.server`, `sqlite3` and `json`, plus the already-installed pyyaml, cv2, numpy and onnx. Ultralytics is used only in the export subprocess.

---

## 3. Module layout

New files are marked **N**; edited files are marked **E**.

```
faceengine/
  config.py            E  new banner sections (§12), Config.list()
  engine.py            E  5 additive hooks (§4.1)
  camera.py            E  health counters, timeouts, time-based reconnect, masking (§4.2)
  redact.py            N  mask_url, mask_text, has_credentials, unmask, expand_source
  logsetup.py          N  setup_logging(cfg, log_file, level=None) shared by run.py and gui/app.py
  plugins.py           N  Registry[T], ErrorBudget, load_user_plugins, parse_opts
  events/
    __init__.py        N  (empty docstring module)
    model.py           N  Event, EventType, EVENT_TYPES, event_type(), Emitter protocol, pkey_of(view)
    context.py         N  PersonCtx, FrameCtx, Analyser base
    bus.py             N  EventBus, Subscription
    sinks.py           N  Sink base, JsonlSink, StdoutSink, RingSink (registered in SINKS)
    notify.py          N  Message, Notifier base, LogNotifier, DryRunNotifier, PlaceholderNotifier, NotifyDispatcher
    feed.py            N  FrameFeed (thread "feed"), build_people()
    presence.py        N  PresenceTracker (ANALYSERS "presence", order 10)
    taps.py            N  install_taps(engine, bus, feed) -> Untap
    rules.py           N  RuleEngine, Rule, SafeFormatter, parse_duration, TimeWindow
    stats.py           N  EventStore (SQLite sink, data/events.db), Metric + METRICS, leaderboard, daily summary, CLI
  scene/
    __init__.py        N
    types.py           N  SceneObject, SceneResult, Landmark, Placement, scene_vocab_list(cfg), place_scene_key(cam)
    decode.py          N  decode_e2e_seg(...) and letterbox maths, pure numpy
    detector.py        N  SceneDetector (backends.Model), sidecar validation, device policy
    export.py          N  `python -m faceengine.scene.export` (subprocess: YOLOE → ONNX + sidecar [+ TRT build])
    worker.py          N  SceneWorker (thread "scene"): detector + aligner + governor + proposal requests
    landmarks.py       N  PlacesStore (data/places/<slug>.json + .ref.jpg), propose_from_detections
    align.py           N  ViewAligner (thumbnail gate → ORB + RANSAC homography → redetect fallback)
    zones.py           N  ZoneTracker (ANALYSERS "zones", order 20)
  behaviours/
    __init__.py        N  behaviour() decorator, re-exports, BehaviourRunner (ANALYSERS "behaviours", order 30)
    base.py            N  Behaviour, EpisodeBehaviour, StateBehaviour, Episode/State trackers
    kp.py              N  keypoint helpers (both wrists, torso angle, knee angle, head-down cue)
    phone_use.py  posture.py  asleep.py  holding.py   N  built-ins
  service/
    __init__.py        N
    runtime.py         N  Services, attach_services(engine, cfg, mode), run_service(cfg, args)
    health.py          N  HealthMonitor (thread "health"), heartbeat writer
    http.py            N  WebServer (ThreadingHTTPServer), SSE, MjpegEncoder (thread "mjpeg")
    annotate.py        N  draw_small(res, placement, scene, width) -> new BGR image
    supervisor.py      N  supervise(argv) -> int; next_delay(); stdlib only
    web/index.html     N  single static page (inline CSS/JS)
  gui/
    services_bridge.py N  ServicesBridge(QObject) context "svc", PlacesImages provider
    bridge.py          E  boot/shutdown hooks, masking, settings keys, setSetting forward
    app.py             E  setup_logging, mask, context property/provider, screenshot seq
    qml/  EventsPage.qml EventRow.qml LeaderboardCard.qml PlacesPage.qml PolygonEditor.qml ZoneOverlay.qml   N
          Main.qml Sidebar.qml LivePage.qml Icons.qml SettingsPage.qml                                 E
plugins/  README.md, example_fridge_raid.py   N  (user drop-in behaviours; loaded at runtime)
data/rules.example.yaml                        N
run.py                                         E  flags, logging first, exit codes, run_service, supervise
setup_models.py                                E  get_yoloe(), --skip-yoloe, --yoloe MODEL
tools/replay_events.py, tools/bench_events.py  N
tests/fakes.py + new test_*.py                 N  (§14)
```

**Unchanged files:** identity.py, clustering.py, gallery.py, faces.py, persons.py, quality.py, backends.py and ui.py, plus the existing tests.

---

## 4. Exact edits to existing core files

### 4.1 faceengine/engine.py (WP1)

1. **FrameResult** gets a new last field: `analysed: bool = True  # False: a preview / warm-up publish (views=[] means "not analysed", not "nobody")`.
   (Amended, integration:) and after it `gen: int | None = None`: the `ids.gen` that produced the views, stamped at both publishes below (after any `_cut()` for that frame). FrameFeed uses it for exact seek cuts (§9.2).
2. **Line 324**: `self._publish_result(FrameResult(frame, idx, ts, [], dict(self.timer.v), cam, analysed=False, gen=self.ids.gen))`; the analysed publish in `_process` passes `gen=self.ids.gen` too.
3. **New method** after `latest()`:
   ```python
   def next_result(self, prev, timeout=0.5) -> FrameResult | None:
       """The newest result if it is not `prev` (object identity: immune to idx restarting at 0 on a new
       source, and to a preview and its analysed version sharing an idx). None on timeout / stop."""
       with self.result_cond:
           self.result_cond.wait_for(lambda: self.result is not prev or not self.running, timeout)
           r = self.result
           return r if r is not prev else None
   ```
4. **`stop()`**: after `self.running = False` add `with self.result_cond: self.result_cond.notify_all()`.
5. **`_detect_loop` guard.** Replace lines 295-300 with:
   ```python
   if cam is not self.camera:          # source was switched: start from scratch, between frames
       last, cam, seg = -1, self.camera, 0
       try:
           self._cut()
           self.ids.enter_scene(scene_key(cam.source))
           self.curator.new_camera()
       except Exception:               # must never kill the detect thread (running would stay True)
           log.exception("source switch reset failed")
   try:
       got = cam.read(last, timeout=1.0, with_meta=True)
   except Exception:
       log.exception("camera read failed")
       time.sleep(0.1)
       continue
   ```
6. **`_open_source`** passes `open_timeout_ms=self.cfg.cam_open_timeout_ms, read_timeout_ms=self.cfg.cam_read_timeout_ms, reconnect_after_s=self.cfg.cam_reconnect_after_s, reconnect_max_s=self.cfg.cam_reconnect_max_s` to Camera.
7. **Masking in `switch_source`**:
   - :206 `log.warning("could not open %s: %s", mask_url(source), mask_text(str(e)))`
   - :212 `log.exception("could not reopen %s", mask_url(cfg.source))`
   - :213 `return mask_text(str(e))`
   - :219 `mask_url(source)`
   - import `from .redact import mask_text, mask_url`.

### 4.2 faceengine/camera.py (WP1)

- **`__init__` signature.** Append `open_timeout_ms: int = 0, read_timeout_ms: int = 0, reconnect_after_s: float = 2.0, reconnect_max_s: float = 30.0`. The defaults keep the current behaviour for `test_video.py` and other direct callers; `0` means no timeout parameter is passed.
- **New attributes:**
  - `reconnects = 0` (successful reopens)
  - `reconnect_failures = 0`
  - `stalls = 0`
  - `stalled = False`
  - `stall_since: float | None` (wall)
  - `last_frame_wall = time.time()`
  - `last_frame_mono = time.perf_counter()`
  - `last_error = ""` (masked)
  - `frames_total = 0`
- **`self.name`** (:145) becomes `os.path.basename(source) if self.is_file else mask_url(source)`. The local-camera branch in `_open` still overwrites it with the device name.
- **Masked messages:**
  - :174 `RuntimeError(f"no frames from source {mask_url(source)}")`
  - :216 `RuntimeError(f"could not open source {mask_url(self.source)}")`
  - :180 log `mask_url(source)`.
- **`_open` stream branch** (:205-210):
  ```python
  url = expand_source(self.source)          # ${VAR} placeholders (§5); the template stays in self.source
  os.environ.setdefault(...)                # unchanged
  cap = None
  if self._timeouts[0] or self._timeouts[1]:
      try:
          cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._timeouts[0],
                                                       cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._timeouts[1]])
      except (TypeError, cv2.error):        # an OpenCV build without the params constructor
          cap = None
  if cap is None:
      cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
  cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
  ```
  `self._timeouts` must be assigned before `self.cap = self._open()` (:146).
- **New pure class `ReconnectPolicy(after_s, max_s)`** at module level, unit-testable:
  ```python
  class ReconnectPolicy:
      def __init__(self, after_s, max_s): self.after_s, self.max_s, self.backoff, self.next_try = after_s, max_s, 1.0, 0.0
      def on_frame(self, now): self.backoff = 1.0; self.next_try = 0.0
      def should_reconnect(self, now, last_ok) -> bool: return now - last_ok >= self.after_s and now >= self.next_try
      def on_result(self, ok: bool, now) -> float:   # returns seconds to wait before the next read attempt
          if ok: self.next_try = now + self.after_s; self.backoff = 1.0; return 0.0
          w = self.backoff; self.backoff = min(self.backoff * 2, self.max_s); self.next_try = now + w; return w
  ```
- **`_run_live` failure branch** (replaces :350-362). The stall is detected by time since the last frame, so a 5 s read timeout no longer turns into a reconnect after 100 × 5 s.
  ```python
  if not ok or fr is None:
      now = time.perf_counter()
      if now - last_ok > 1.0:
          self.fps = 0.0                                   # health must not show a stale fps during a stall
      if pol.should_reconnect(now, last_ok):
          if not self.stalled:
              self.stalled, self.stall_since = True, time.time() - (now - last_ok)
              self.stalls += 1
              log.warning("source %s stalled; reconnecting", self.name)
          try:
              self.cap.release()
              self.cap = self._open()
              self.reconnects += 1
              self.last_error = ""
              pol.on_result(True, now)
          except Exception as e:
              self.reconnect_failures += 1
              self.last_error = mask_text(str(e))[:200]
              log.warning("reconnect failed: %s", self.last_error)
              self._wake.wait(pol.on_result(False, now)); self._wake.clear()   # stop() interrupts the backoff
      else:
          time.sleep(0.02)
      continue
  ```
  On a frame: `last_ok = now; pol.on_frame(now); self.stalled = False; self.stall_since = None; self.last_frame_wall = time.time(); self.last_frame_mono = now; self.frames_total += 1`.
  `last_ok` is initialised to `time.perf_counter()` at loop start. `_run_file` also sets `last_frame_wall`, `last_frame_mono` and `frames_total` in `_publish`.
- **New method `health() -> dict`**, lock-free scalar reads:
  ```
  {name, kind: "file"|"local"|"stream", fps, width, height, stalled, stall_s, reconnects, reconnect_failures,
   stalls, last_error, frames_total, frame_age_s, paused, warming, eof, mirror}
  ```

### 4.3 run.py (WP1 part 1, WP8 part 2)

**WP1 (logging first, exit 2 on configuration errors):**

```python
from faceengine.logsetup import setup_logging
cfg = Config()
setup_logging(cfg)                                 # provisional (cfg.log_level default) so config errors are logged
try:
    cfg.load_settings(); ...; for kv in a.set: cfg.set(k.strip(), v.strip())
except (KeyError, ValueError, OSError) as e:
    logging.getLogger("faceengine").error("bad configuration: %s", mask_text(str(e)))
    sys.exit(2)
setup_logging(cfg)                                 # re-level (idempotent: replaces its own handlers)
logging.getLogger("faceengine").info("---- starting (source=%s) ----", mask_url(cfg.source))
```

**WP8** adds the flags and the service branch (§10).

### 4.4 gui/app.py

- **WP1:** `_setup_logging` is replaced by `setup_logging(cfg)` from logsetup (delete the function). :45 uses `mask_url(cfg.source)`. Wrap the `cfg.set` loop in try/except KeyError (log and ignore the key).
- **WP9:** after :83 add `svc = ServicesBridge(bridge); engine.rootContext().setContextProperty("svc", svc); engine.addImageProvider("places", PlacesImages(svc))`. :100 becomes `seq = [0, 1, 2, 3, 4, 99, 0]`.

### 4.5 faceengine/gui/bridge.py (WP9)

- **`__init__`:** `self.services = None`.
- **`boot()`** after `eng.start()` and before `self.engine, self.gallery = ...`:
  ```python
  try:
      from ..service.runtime import attach_services
      self.services = attach_services(eng, self.cfg, mode="gui")
  except Exception:
      log.exception("event services failed to start; the app works without them")
  ```
- **`shutdown()`:** before `self.engine.stop()`: `if self.services: self.services.stop()`.
- **`setCamera(source)`:** after `strip()`, handle a resubmitted masked prefill:
  ```python
  if "***" in source:
      real = unmask(source, (self.cfg.source, self._live_source))
      if real is None:
          self.toast.emit("Type the stream password again (or use ${CAM_PASS} in the URL)", "info"); return
      source = real
  ```
- **:316** uses `mask_text(err)[:80]`.
- **:324:** `if not has_credentials(source): self.cfg.save_setting("source", source) else: self.toast.emit("Stream password not saved: use ${CAM_USER}/${CAM_PASS} placeholders to keep it", "info")`.
- **:568:** `source=mask_url(c.source)`. Add keys `show_zones, http_enable, scene_enable, events_enable, notify_dry_run`.
- **`setSetting`**, before `self.settingsChanged.emit()`: `if self.services: self.services.on_setting(key, value)`.
- **:326 and :695:** no change needed (Camera.name is already masked).

### 4.6 Taps: no identity.py or clustering.py edit (events/taps.py, WP3)

```python
def install_taps(engine, bus, feed) -> Callable[[], None]:
    ids, cl, g = engine.ids, engine.clusterer, engine.gallery
    orig_event = ids._event                          # bound method (class function)
    orig_removed = ids.identity_removed
    orig_cl_event = cl.on_event                      # == orig_event today (engine.py:109)
    def on_text(msg: str):
        orig_event(msg)                              # exactly once: log line + ids.events deque (GUI toasts, HUD)
        _safe(emit_text, msg)
    def on_removed(ident, into=None):
        r = orig_removed(ident, into=into)
        _safe(emit_removed, ident, into)
        return r
    ids._event = on_text; cl.on_event = on_text; ids.identity_removed = on_removed
    return untap
```

The contract in full:

- `def on_text(msg)` calls `orig_event(msg)` (keeps the log line and the deque), then `_safe(emit_text, msg)`.
- `ids._event = on_text` (an instance attribute, so it shadows the class method for every `self._event(...)` in identity.py and for `engine.ids._event` at engine.py:248). `cl.on_event = on_text` (the Clusterer held the old bound method).
- `emit_text(msg)`:
  - Always: `bus.emit("identity_note", level="debug", data={"text": msg})`.
  - If `re.match(r"New person found: (.+) \((\d+) faces\)", msg)`: `ident = next((i for i, n in list(g.names.items()) if n == name), None)`, then `bus.emit("person_promoted", identity=ident, name=name, subject=f"id:{ident}", data={"faces": k})`.
- `def on_removed(ident, into=None)` calls `orig_removed(ident, into=into)` first, then `_safe`:
  - `into` set: `bus.emit("identity_merged", identity=into, data={"src": ident, "dst": into})` and `feed.post_alias(f"id:{ident}", f"id:{into}")`.
  - Otherwise: `bus.emit("identity_removed", identity=ident)`.
- `ids.identity_removed = on_removed`. This one tap catches the Clusterer automerge (the lambda resolves the attribute at call time), the GUI merge (bridge.py:781), the GUI delete (:818) and identity.py:1195.
- `_safe(fn, *a)` is try/except with `log.exception` rate-limited to once per 10 s. `emit` is O(1) (`put_nowait`), so a tap running under `ids.lock` costs microseconds.
- The returned `untap()` does `del ids._event`, `del ids.identity_removed` and `cl.on_event = orig_cl_event`, each guarded.

---

## 5. Credentials (faceengine/redact.py, faceengine/logsetup.py)

```python
# AMENDED (the code in faceengine/redact.py is authoritative):
_URL_CRED = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)([^\s?#]*@)")       # userinfo up to the LAST @ before ?/#/space
_QS_NAME  = r"\w*(?:user(?:name)?|pass\w*|pwd|token|auth\w*|key|secret|cred\w*|sig(?:nature)?)"   # name STEMS
_QS_CRED  = re.compile(rf"(?i)([?&;]{_QS_NAME}=)([^&\s#]+)")   # authbasic=, passphrase=, api_key=, client_secret=
# + a whitespace fallback for "user:pa ss@" (not a ":<port>/"), and mask_text also hides telegram /bot<id>:<token>,
#   /webhooks/<id>/<token> and Authorization / Bearer credentials. is_secret_param(name) / is_safe_value(v) are
#   shared with scene.types.place_scene_key.
def mask_url(s: str) -> str     # "rtsp://***@host:554/x?pwd=***"; idempotent; non-URLs unchanged; None -> ""
def mask_text(s: str) -> str    # the same substitutions anywhere in free text (exception messages, log lines)
def has_credentials(s) -> bool  # literal userinfo or secret query value; "${VAR}" placeholders do NOT count
def unmask(masked: str, candidates) -> str | None   # the candidate whose mask_url() == masked
def expand_source(s: str, env_file: str | None = None) -> str
    # ${NAME} -> os.environ[NAME], else data/secrets.env (KEY=VALUE lines, '#' comments; read on each call, never
    # logged); an unknown name is left as-is (the open then fails with a masked message)
class RedactingFormatter(logging.Formatter):
    def format(self, record): return mask_text(super().format(record))   # covers msg, args AND tracebacks
```

- The userinfo regex must handle `rtsp://u:p@ss@host/x`, giving `rtsp://***@host/x`. (Amended:) it runs greedily to the LAST `@` before the first `?`, `#` or whitespace, so a password containing `/` (`rtsp://u:pa/ss@host/x`) is masked whole too; a rare path containing `@` is over-masked, which is harmless.
- **`logsetup.setup_logging(cfg, log_file=ROOT/"data"/"faceengine.log")`:**
  - Removes handlers it added before (tagged with `_fe = True`).
  - Adds a `RotatingFileHandler(2_000_000, backupCount=2, utf-8)`, plus a `StreamHandler()` when `sys.stderr is not None`.
  - Gives each handler `RedactingFormatter("%(asctime)s %(levelname).1s %(name)s: %(message)s", "%H:%M:%S")`.
  - Sets the root level from `cfg.log_level` and sets `ultralytics`, `modelopt` and `onnxscript` to ERROR.
  - Uses manual handler management, not `basicConfig`, so it can be called twice.
- **Storage policy:**
  - A URL with literal credentials is never persisted (bridge guard), never logged (formatter plus explicit masks) and never shown (Camera.name, settings.source).
  - To keep credentials across runs, write the source as `rtsp://${CAM_USER}:${CAM_PASS}@192.168.1.20/stream1` and put the values in environment variables or `data/secrets.env` (config `secrets_env`).
  - The HTTP API, events, JSONL and the landmark files only ever contain masked names or hashes.

---

## 6. Event model (events/model.py)

```python
@dataclass(slots=True)
class Event:
    type: str                       # a registered EventType name
    wall: float = 0.0               # epoch s (capture-time estimate); the bus fills time.time() if 0
    ts: float | None = None         # SOURCE clock (FrameResult.ts): durations are measured in it
    seq: int = 0                    # bus-assigned, monotonic per run
    run: str = ""                   # bus-assigned run id "%Y%m%d-%H%M%S-<pid>"
    scene: str = ""                 # place scene slug (§9.1), never a URL
    subject: str | None = None      # stable presence key: "id:<identity>" | "anon:<n>"
    identity: int | None = None
    name: str | None = None         # label snapshot: "Alice" | "Person 12" | "Unknown #7"
    unnamed: bool = False
    place: str | None = None        # landmark id
    place_name: str | None = None
    place_kind: str | None = None   # door | zone | couch | fridge | bed | line | ...
    what: str | None = None         # behaviour name / object class
    direction: str | None = None    # "in" | "out"
    duration: float | None = None   # seconds of source time
    conf: float | None = None
    level: str = "info"             # debug | info | notice | warn
    data: dict = field(default_factory=dict)   # JSON-safe scalars/lists only
    def to_dict(self) -> dict       # None/False/empty fields omitted; numpy scalars converted
    def to_json(self) -> str        # json.dumps(to_dict(), ensure_ascii=False, separators=(",", ":"))
    @staticmethod
    def from_dict(d) -> "Event"

@dataclass(frozen=True)
class EventType:
    name: str; category: str        # presence | identity | place | behaviour | scene | health | service | rules
    title: str                      # feed / stdout template, SafeFormatter fields of Event (+ "who" = name or "Someone")
    ends: str | None = None         # pair partner (rules `for:`, stats intervals)
    internal: bool = False          # rules never match it unless the rule names it explicitly
EVENT_TYPES: dict[str, EventType] = {}
def event_type(name, category, title, ends=None, internal=False) -> EventType   # idempotent register

class Emitter(Protocol):
    def emit(self, type: str, **fields) -> None: ...

def pkey_of(view) -> str:
    return f"id:{view.identity}" if view.identity is not None else f"anon:{-int(view.color_key)}"
```

Hidden identities have `identity=None`, so they become `anon:N`, which matches what the UI shows.

### Built-in event types (registered in model.py)

| type | category | ends | emitter | key fields |
|---|---|---|---|---|
| person_entered_view | presence | person_left_view | presence | subject,name,identity,unnamed; data.view_key,kind |
| person_left_view | presence | | presence | duration; data.reason timeout\|source_changed\|source_lost\|shutdown |
| identity_changed | presence | | presence | subject (new); data.from, from_name, reason recognised\|promoted\|corrected\|renamed\|hidden, swap |
| unknown_appeared | presence | | presence | data.stable (unnamed gallery id), detail |
| person_promoted / identity_merged / identity_removed / identity_note | identity | | taps | data.src,dst / text |
| zone_entered | place | zone_left | zones | place*, |
| zone_left / zone_dwell | place | | zones | duration |
| door_crossed | place | | zones | direction; data.method line\|appear\|vanish |
| line_crossed | place | | zones | direction |
| landmark_proposed / landmarks_realigned / landmark_lost / view_lost | place | | scene worker | data.shift, inliers, method |
| behaviour_started | behaviour | behaviour_ended | behaviours | what, place (first current zone) |
| behaviour_ended | behaviour | | behaviours | what, duration; data.peak, reason off\|gap\|left\|cut\|shutdown |
| state_changed | behaviour | | behaviours | what (e.g. "posture"); data.from, to |
| object_appeared / object_gone | scene | | scene worker (only `scene_event_classes`) | what |
| scene_detector_state | scene | | scene worker | data.state off\|missing\|building\|ready\|error, reason |
| source_changed / source_stalled / source_reconnected / source_recovered | health | | health | data (masked name), duration (downtime) |
| pipeline_stalled / pipeline_recovered / plugin_disabled | health | | health / runner | data |
| service_started / service_stopping | service | | runtime | data.mode, version |
| rule_fired / rule_suppressed / notification_failed | rules | | rules (internal=True) | data.rule |
| daily_summary | rules | | stats | data.boards, text |

Example JSONL line:

```json
{"type":"behaviour_ended","wall":1795545600.12,"ts":8123.4,"seq":4412,"run":"20261124-093011-4412","scene":"cam-integrated-webcam","subject":"id:3","identity":3,"name":"Alice","place":"couch","place_name":"Couch","place_kind":"couch","what":"phone_use","duration":742.5,"data":{"peak":0.93,"reason":"off","object":"cell phone"}}
```

---

## 7. Plugin registry (faceengine/plugins.py)

```python
class Registry(Generic[T]):
    def __init__(self, kind: str)
    def register(self, name: str) -> Callable[[type[T]], type[T]]   # sets cls.name; a duplicate name -> ValueError
    def get(self, name) -> type[T]                                    # KeyError listing the known names
    def names(self) -> list[str]
    def select(self, spec: str) -> list[type[T]]
        # "a,b" | "all" | "all,-x,-y"; unknown names -> log.warning once and skip (never raises)
SINKS, NOTIFIERS, ANALYSERS, BEHAVIOURS, METRICS = (Registry(k) for k in ("sink", "notifier", "analyser", "behaviour", "metric"))

def parse_opts(spec: str) -> dict[str, dict[str, str]]    # "fridge_raid.min_s=30;fridge_raid.after_hour=23"
def resolve_params(cls, cfg) -> SimpleNamespace
    # built-ins: cls.params {local: cfg_field} -> getattr(cfg, field) (AttributeError -> plugin disabled, logged)
    # drop-ins: cls.defaults {local: default}, overridden by parse_opts(cfg.plugin_opts)[cls.name], coerced to the
    #   default's type with the same bool/int/float/str rules as Config.set
def load_user_plugins(folder: str) -> list[str]
    # every <folder>/*.py (not starting with "_") via importlib.util.spec_from_file_location(f"fe_user.{stem}"),
    # each in try/except; returns error strings; never raises
class ErrorBudget:
    def __init__(self, name, max_errors, on_disable=None)
    def call(self, fn, *a, **kw)       # log.exception for the first 3 errors then 1/min; disables after max_errors
                                      # CONSECUTIVE failures; returns None while disabled; .disabled, .errors
```

The tunables rule: every built-in behaviour declares `params`. `tests/test_behaviours.py::test_every_builtin_param_maps_to_a_config_field` asserts that `hasattr(Config(), field)` holds for every entry.

---

## 8. Bus, sinks, notifiers (events/bus.py, sinks.py, notify.py)

```python
class EventBus(threading.Thread):                    # name="events", daemon
    def __init__(self, cfg, run: str, scene_fn=lambda: "")
    def emit(self, type: str, **fields) -> None      # any thread, O(1): Event(type, **fields) -> put_nowait;
                                                     # Full -> drop the oldest, self.dropped += 1
    def publish(self, ev: Event) -> None
    def add_sink(self, sink)                         # sink.write(batch: list[Event]); flush(); close()
    def add_processor(self, p)                       # p.on_events(batch, now); p.tick(now) (>= 1 Hz)
    def subscribe(self, maxlen=256, types: set[str] | None = None) -> Subscription
    def unsubscribe(self, sub)
    def run(self)        # get(timeout 0.25) + drain <= 200 -> fill seq/run/wall/scene -> each sink (try/except,
                         # rate-limited log) -> each processor -> each subscription; every >= 1 s: tick + flush
    def stop(self, drain_s=1.0)                     # drains, flushes, closes sinks; join(2)
    seq: int; dropped: int; counts: Counter
class Subscription:
    def get(self, timeout) -> list[Event]            # waits on threading.Event; returns and clears the deque
    dropped: int                                     # deque(maxlen) overflow counter
```

- **Single-thread delivery.** Sinks and processors run on the bus thread and must not block for more than a few ms. Network work belongs to notifiers, which have their own thread.
- **`JsonlSink`** (`SINKS["jsonl"]`):
  - Writes `<events_dir>/events-YYYY-MM-DD.jsonl` (local date).
  - Rolls to `-N` suffixes at `events_max_mb`.
  - Prunes files older than `events_keep_days` at open and at the date change.
  - On open, if the last byte is not `\n` (a torn line from a crash), it writes `\n` first.
  - Writes one line per event with buffered IO and flushes once per batch.
  - Takes an injectable `today_fn` for tests.
- **`StdoutSink`** (`"stdout"`): writes `HH:MM:SS type  <title>` using the EventType title.
- **`RingSink`** (always installed): `deque(maxlen=events_ring)` with `since(seq, limit) -> list[Event]` and `last(n)`.
- **`EventStore`** (stats.py, `"store"`): see §11.

### Notifications (prepared, not implemented)

```python
@dataclass
class Message: rule: str; title: str; text: str; event: Event; priority: str = "default"
               snapshot: Callable[[], bytes | None] | None = None     # lazy JPEG of the newest frame (annotate)
class Notifier:                                     # NOTIFIERS.register("<type>")
    name: str
    def __init__(self, cfg, instance: str, options: dict)   # options from rules.yaml `notifiers:`; secrets via
                                                            # "${ENV}" values expanded with redact.expand_source
    def send(self, msg: Message) -> None                    # may block; own timeouts; raise on failure
@NOTIFIERS.register("log")     class LogNotifier      # log.info("NOTIFY[%s] %s", msg.rule, msg.text)
@NOTIFIERS.register("dry_run") class DryRunNotifier   # log.info("[dry-run] would send via %s: %s"), keeps last 100
class PlaceholderNotifier                              # unknown type: logs once "notifier type 'ntfy' not implemented"
class NotifyDispatcher(threading.Thread):              # name="notify": Queue(notify_queue) drop-oldest;
    def submit(self, target: str, msg: Message)        # notify_max_per_min global rate limit (excess counted);
                                                       # per-send try/except -> bus.emit("notification_failed")
```

- With `notify_dry_run=True` (the default), every action is routed to `dry_run` with the target name.
- In GUI mode, `ServicesBridge` registers a `toast` notifier type. It appends to a deque that the Qt timer drains, so no Qt call is made from the notify thread.
- **A future notifier is one file**, for example `faceengine/events/notifiers_ntfy.py` with `@NOTIFIERS.register("ntfy")` using the installed httpx, imported by `load_builtins`. Nothing else changes.

---

## 9. Per-frame analysis (events/context.py, feed.py, presence.py, scene/zones.py, behaviours/)

### 9.1 Contexts (events/context.py, WP0)

```python
@dataclass(slots=True)
class PersonCtx:
    pkey: str; vkey: int; view: object; kind: str            # view is READ-ONLY (live references)
    identity: int | None; name: str; unnamed: bool; contact: bool; face_own: bool
    box_n: np.ndarray                     # (4,) normalised display xyxy
    pose: np.ndarray | None               # 17x3 px (read-only); None for kind == "face"
    face: object | None                   # Face seen this frame (yaw, pitch, box)
    feet: tuple[float, float] | None      # normalised: mean ankles conf>0.4, else box bottom-centre; None for "face"
    hips: tuple[float, float] | None      # mean kps 11/12 conf>0.4, else box (cx, y1+0.6h)
    center: tuple[float, float]
    shoulder_w: float | None              # normalised |k5-k6|x when both conf>0.4
    zones: set[str] = field(default_factory=set)        # place ids (filled by zones)
    zone_kinds: set[str] = field(default_factory=set)
    tags: dict = field(default_factory=dict)            # shared per-frame cache between plugins

@dataclass(slots=True)
class FrameCtx:
    res: object; ts: float; wall: float; W: int; H: int; live: bool; scene: str; hour: int
    people: list[PersonCtx]               # every view this frame
    present: set[str]                     # confirmed pkeys (after presence)
    entered: list[str]                    # pkeys confirmed THIS step
    left: list[tuple[str, PersonCtx | None]]   # pkeys that left THIS step (+ last ctx)
    renames: list[tuple[str, str]]        # (old_pkey, new_pkey) THIS step: transfer per-person state
    objects: tuple                        # SceneObjects (fresh: same src, age <= scene_hold_s), normalised display
    objects_age: float | None
    placement: object | None              # scene.types.Placement for the current frame (None: no places / lost)
    active: dict[str, set[str]]           # pkey -> active episode names (previous step), for cross-plugin rules
    emit: Callable[..., None]             # bus.emit with scene/ts/wall pre-filled
    def person(self, pkey) -> PersonCtx | None
    def is_active(self, pkey, name) -> bool

class Analyser:                            # ANALYSERS.register("presence"); order sorts the pipeline
    name: str = ""; order: int = 50
    def __init__(self, cfg, services)     # services may be None in tests
    def process(self, ctx: FrameCtx) -> None
    def on_cut(self, kind: str, ctx: FrameCtx | None) -> None   # "source" | "gen"
    def tick(self, wall: float, live: bool) -> None              # 1 Hz, also without frames
    def close(self, reason: str, ctx: FrameCtx | None) -> None   # shutdown: flush ends/lefts
```

### 9.2 FrameFeed (events/feed.py, thread "feed")

```python
class FrameFeed(threading.Thread):
    def __init__(self, cfg, engine, emit, analysers: list[Analyser], scene=None)
    def post_alias(self, old: str, new: str) -> None    # thread-safe (SimpleQueue), applied at the next step
    def process(self, res, now_wall=None) -> FrameCtx | None   # synchronous; tests call this
    feed_ms: float                                      # EMA, exported in health
```

**Loop.** `period = 1/cfg.events_hz` (0 means every frame).

```
while running:
    res = engine.next_result(prev, timeout=0.25)        # getattr fallback: poll engine.result is not prev
                                                        # (returns early -> wait out the rest on the stop event)
    tick analysers at 1 Hz regardless                   # AMENDED: gated on time.monotonic(); the tick gets a
                                                        # jump-free wall = last step's wall + monotonic since
    if res is None: continue
    if res.src is not engine.camera: prev = res; continue      # stale result of the previous source
    if time.perf_counter() < next_t: sleep(next_t - now); res2 = engine.result; use res2 if valid (newest)
    process(res); prev = res; next_t = now + period
```

**`process(res)`:**

(AMENDED: steps 1 and 2 run in this order, so a new source is cut on its FIRST result, even a preview; §9.3's `source_changed` reason depends on it.)

1. **Source cut.** A new source (`res.src is not self._src`) calls `on_cut("source")` for every analyser, which flushes lefts with reason `source_changed`, then emits `source_changed {name: res.src.name, is_file}`. This happens even when the result is a preview.
2. **Skip non-analysed results.** Skip when `getattr(res, "analysed", True) is False`. Fallback when the attribute is missing: `not res.views and (res.src.paused or res.src.warming)`.
3. **Gen cut.** Otherwise, a change of generation (a seek, or a reset on the same source) calls `on_cut("gen")`, which clears only the vkey maps.
   - The generation is `res.gen` (FrameResult.gen, stamped by the engine with `ids.gen` after any cut for that frame). When a result has no `gen`, `engine.ids.gen` is the fallback, and the result that first shows the change is held once (it may be the old gen's last result).
   - Seeks are NOT detected from ts gaps, because a live stall also makes ts jump.
4. **Wall time.** For a live source: `time.time() - max(0, engine.clock() - res.ts)`. For a file: `time.time()`, with `media_pos` placed in `data` where relevant.
5. **Build `people`** once with `build_people(res.views, W, H)`. This is pure and tested.
6. **Attach scene data.** `objects` and `placement` come from `scene.latest` / `scene.placement`, used only when `src_id == id(res.src)` and the age is at most `scene_hold_s`. Object boxes are already normalised to display space.
7. **Aliases.** Drain `post_alias` into `ctx.renames`; presence applies them.
8. **Run analysers in order.** Each one runs under its own `ErrorBudget`.

The target cost is under 1 ms per step with 6 people, 10 places and 5 behaviours (`tools/bench_events.py`).

### 9.3 PresenceTracker (events/presence.py, order 10)

The state is keyed by `pkey`. `View.key` is not stable: it changes on relinks, face-to-body re-attach and swaps.

```python
@dataclass
class _P: pkey: str; first_ts: float; last_ts: float; hits: int; confirmed: bool; ctx: PersonCtx
          name: str; identity: int | None; unnamed: bool
```

- **Enter.** A pkey seen in at least `presence_enter_n` (2) samples spanning at least `presence_enter_s` (0.4 s) of ts becomes confirmed and emits `person_entered_view`. If it is anon or unnamed and not yet announced this run, `unknown_appeared {stable: unnamed}` follows. Unconfirmed pkeys expire silently after `presence_leave_s`.
- **Leave.** When `ctx.ts - last_ts > presence_leave_s`, it emits `person_left_view(duration=last_ts-first_ts, reason="timeout")`. `presence_leave_s` defaults to 3.0 and is clamped at init to at least `cfg.subject_grace + 0.5`, with a warning.
  - This uses the source clock, so a paused file never produces leaves.
  - `tick(wall, live)`: on a live source with no new result for `presence_stall_flush_s` (30 s) of wall time, everyone is flushed with reason `source_lost`.
- **Relink** (new vkey, same pkey): no event.
- **identity_changed.** Map `vkey → (pkey, since_ts)` for the current gen.
  - When a vkey's pkey changes from A to B, B must hold for `identity_settle_s` (1.5 s). While `view.contact` is set or `face_own` is False, the hold timer is frozen; it restarts after contact.
  - Once it settles, emit `identity_changed {from: A, from_name, reason}` with these reasons:
    - `promoted`: A is anon and B is unnamed.
    - `recognised`: A is anon and B is named.
    - `hidden`: A is an id and B is anon.
    - `corrected`: otherwise.
  - A's state (first_ts, hits, confirmed) is transferred to B, and `(A, B)` is appended to `ctx.renames` so zones and behaviours transfer theirs. No left/entered pair is emitted.
  - If B was already present (a swap), the two states are exchanged and `data.swap=True` is set.
- **Rename** (same pkey, different label, for example a user renames Person 12 to Bob): `identity_changed(reason="renamed")`, with no state change.
- **Aliases** from `post_alias`, for example `id:7 → id:3` (a merge): the states are merged with `first_ts=min` and a rename is recorded. If neither is present, nothing happens.
- **Cuts.** `on_cut("source")` emits left for all with reason `source_changed` and clears. `on_cut("gen")` clears the vkey map only.
- **`close("shutdown")`** emits left for all.
- **Outputs.** It fills `ctx.present`, `ctx.entered` and `ctx.left`, and these drive the door logic.

### 9.4 Scene types (scene/types.py, WP0)

```python
@dataclass(frozen=True, slots=True)
class SceneObject: cls: str; conf: float; box: np.ndarray          # normalised display xyxy (writeable=False)
                   poly: np.ndarray | None = None                  # normalised Nx2 (proposal passes only)
@dataclass(frozen=True)
class SceneResult: src_id: int; idx: int; ts: float; wall: float; size: tuple[int, int]
                   objects: tuple[SceneObject, ...]; ms: float
@dataclass
class Landmark: id: str; name: str; kind: str                      # door | zone | couch | bed | fridge | line | desk | ...
                poly: np.ndarray | None                            # REFERENCE space, normalised, UNMIRRORED
                line: np.ndarray | None = None                     # 2x2, reference space (door threshold / tripwire)
                inside: str = "left"                               # side of the directed line p0->p1 that is "in"
                anchor: str = "feet"                               # feet | hips | center
                zone: bool = True; crossing: bool = False; dwell_s: float = 0.0
                source: str = "manual"; cls: str = ""; conf: float = 0.0
                confirmed: bool = True; needs_review: bool = False; created: float = 0.0; updated: float = 0.0
@dataclass(frozen=True)
class Placement:                                                   # landmarks mapped into the CURRENT display frame
    version: int; scene: str; H: np.ndarray; mirror: bool; status: str   # ok | moved | lost | unaligned
    polys: dict[str, np.ndarray]; lines: dict[str, np.ndarray]     # normalised display coords
    landmarks: tuple[Landmark, ...]                                # confirmed only
    def kind_of(self, id) -> str
def scene_vocab_list(cfg) -> list[str]     # ordered unique: scene_vocab + landmark_classes + holding_classes
def vocab_hash(names) -> str               # sha1("\n".join(names))[:8]
def place_scene_key(cam) -> str
    # local camera: "cam-" + slug(cam.name) (device name, falls back to the index). Known limit, kept on purpose
    #              (changing it would orphan existing places files): two identical USB cameras share one key.
    # stream:      "net-" + sha1(host + path + sorted non-secret query)[:10]   (AMENDED: userinfo, secret params
    #              (redact.is_secret_param) and ${VAR} / *** values dropped, so ?channel=N NVR channels get
    #              separate places files; never raises)
    # file:        "file-" + sha1(normcase(abspath))[:10]
    # (NOT camera.scene_key, which is "live" for every camera and stream)
```

**Coordinate convention.** Landmarks are stored normalised in REFERENCE, UNMIRRORED (sensor) space.

- Display coordinates are `mirror_x(apply_H(H, p))` if `cam.mirror`, otherwise `apply_H(H, p)`.
- Toggling mirror live (bridge.setSetting) only changes `Placement.mirror`. The feed rebuilds the Placement when `res.src.mirror` differs from `placement.mirror`.
- Alignment works on unmirrored frames: the worker does `cv2.flip(frame, 1)` before ORB when `cam.mirror` is set.

### 9.5 ZoneTracker (scene/zones.py, order 20)

- **Inputs.** `ctx.placement` (if None or `status == "lost"`: zone ENTER and door/line events are suppressed, and running stays are marked uncertain), plus `ctx.people`, `ctx.entered`, `ctx.left` and `ctx.renames`.
- **Membership.** Vectorised point-in-polygon over people × polygons on the anchor point given by `Landmark.anchor`.
  - Bounding boxes are precomputed per `Placement.version`.
  - Hysteresis: inside when the signed distance (`cv2.pointPolygonTest`, measureDist, normalised) is at least `+zone_margin`, outside when it is at most `-zone_margin`, otherwise the previous state is kept.
  - Face-only subjects use `center` and only count for `anchor: center` zones.
- **Zone events, per (pkey, zone):**
  - `zone_entered` after `zone_enter_s` inside.
  - `zone_left(duration)` after `zone_leave_s` outside, or immediately when the person leaves the view.
  - `zone_dwell(duration)` once per stay when the dwell reaches `dwell_s or zone_dwell_s` (0 means off), and again every `dwell_repeat_s` if that is above 0.
  - It also fills `p.zones` and `p.zone_kinds`.
- **Door, line method** (`crossing=True` with a `line`):
  - Track the signed distance of the anchor to the line per (pkey, door).
  - A crossing is `door_confirm_n` (2) consecutive samples beyond `door_margin` on side A, followed by the same on side B, where the motion segment intersects the line segment extended by 10 %.
  - Direction: `in` if B is the `inside` side.
  - Repeats are suppressed for `door_cooldown_s`.
  - It emits `door_crossed {direction, method:"line"}`. A `kind=="line"` landmark emits `line_crossed` instead.
- **Door, appear/vanish method** (doors at the edge of the view):
  - A pkey in `ctx.entered` whose anchor is inside, or within `door_margin` of, a door poly at confirmation emits `door_crossed(direction="in", method="appear")`.
  - A pkey in `ctx.left` whose last anchor was in or near a door poly within `door_edge_s` of its last sample emits `direction="out", method="vanish"`.
  - Only one method fires per (pkey, door, visit).
- **`on_cut`** and lost alignment: close every open stay (zone_left with `data.reason="cut"`) and clear the sign histories.

### 9.6 Behaviours (behaviours/, order 30)

```python
def behaviour(name: str): return BEHAVIOURS.register(name)

class Behaviour:
    name: str = ""
    needs: tuple[str, ...] = ()           # scene classes; any missing from scene_vocab_list(cfg) -> plugin inactive
    params: dict[str, str] = {}           # built-ins: local name -> Config field
    defaults: dict = {}                   # user drop-ins (overridden via cfg.plugin_opts)
    def __init__(self, cfg, p: SimpleNamespace): self.cfg, self.p = cfg, p

class EpisodeBehaviour(Behaviour):        # emits behaviour_started / behaviour_ended (what=name)
    on_thr: float = 0.6; off_thr: float = 0.35       # requires p.min_s, p.gap_s
    def score(self, p: PersonCtx, ctx: FrameCtx) -> float | None   # 0..1; None = cannot tell (counts as gap)
    def details(self, p, ctx) -> dict: return {}

class StateBehaviour(Behaviour):          # emits state_changed (what=name, data.from/to)
    def classify(self, p: PersonCtx, ctx: FrameCtx) -> str | None # requires p.hold_s
```

- **Episode tracker** (base.py), per (behaviour, pkey), on source time:
  - It starts once the score has been ≥ `on_thr` for `min_s`. Gaps (None, a missing person, or a score below `on_thr`) of up to `gap_s` do not reset it.
  - It ends when the score stays below `off_thr` for more than `gap_s`, or gaps exceed `gap_s`. A leave from view (`ctx.left`), a cut or shutdown force an end.
  - The duration runs from the first qualifying sample to the last one at or above `off_thr`. `peak` is the maximum score.
  - The tracker is also keyed by pkey, so a rename transfers it.
- **State tracker:** a new class must hold for `hold_s` before `state_changed` is emitted. The first class only seeds the state, with no event.
- **BehaviourRunner (Analyser):**
  - Selects `BEHAVIOURS.select(cfg.behaviours)` after `load_user_plugins(cfg.plugin_dir)`.
  - Calls `resolve_params` and checks `needs` against the vocabulary.
  - Calls each plugin through its `ErrorBudget` (disable after `plugin_max_errors` consecutive errors, which emits `plugin_disabled`).
  - Keeps a per-plugin cost EMA: above `plugin_budget_ms`, the plugin runs every k-th step (k doubles up to 8, decays back), and `/api/health` shows it.
  - Evaluates people in `ctx.present` only.
  - Fills `ctx.active` for the next step and sets `behaviour_started.place` to the first entry of `p.zones`.
- **Built-ins.** Keypoints: wrists 9/10, both checked, ignoring left/right naming (identity.py:190 notes the mismatch). Confidence threshold 0.35.
  - **`phone_use`** (Episode)
    - `needs=("cell phone",)`; params min_s←phone_min_s (5), gap_s←phone_gap_s (3), pitch←phone_pitch (0.08), pitch_sign←phone_pitch_sign (1), hand_r←phone_hand_r (0.6).
    - **near** is 1.0 when a fresh phone's centre is within `hand_r × shoulder_w` of either wrist. It is 0.7 when the phone lies inside the upper 60 % of the person box and no wrist is visible. Otherwise it falls off linearly to 0 at twice that radius.
    - **head_down** is 1.0 if a face is present and `pitch_sign × face.pitch > pitch`. Without a face it is 1.0 if the nose sits below the ear midpoint by more than 0.12 × the shoulder width. Otherwise it is 0.
    - **Score:**
      - `0.65·near + 0.35·head_down` when objects are fresh.
      - When `objects_age` is None (the scene is off or stale): `0.45 if wrists are together (< 0.5×shoulder_w apart), in front of the torso, below the nose, and head_down, else None`. This is the fallback for an occluded phone.
    - `details`: `{"object": "cell phone"}`.
    - The pitch sign is unverified. Check it with `tools/replay_events.py` and flip it with `--set phone_pitch_sign=-1` if needed.
  - **`posture`** (State: standing | sitting | lying; hold_s←posture_hold_s 2)
    - **lying**: the shoulder-mid to hip-mid vector is more than `lying_angle` (60°) from vertical, or box w/h > 1.3 with the hips visible.
    - **sitting**: the hip-knee-ankle angle is below `sitting_knee_deg` (130°), or the vertical hip-to-knee gap is below 0.35 × torso length.
    - **standing** otherwise.
    - None when the hips are not visible.
  - **`lying_down`** (Episode; min_s←lying_min_s 8, gap_s←lying_gap_s 3): score 1 if posture is lying, else 0. Results are shared through `p.tags["posture"]` so the geometry is computed once.
  - **`asleep`** (Episode; min_s←asleep_min_s 300, gap_s←asleep_gap_s 30, motion←asleep_motion 0.01)
    - Requires lying AND (`zone_kinds` ∩ {couch, bed}, or overlap with a fresh couch/bed object) AND a keypoint-motion EMA below `motion` (mean normalised displacement of keypoints with conf > 0.35).
    - `details`: `{"place": first zone}`.
  - **`holding_object`** (Episode; needs nothing, but uses `holding_classes`; min_s←holding_min_s 2, gap_s←holding_gap_s 2)
    - Score 1 if any fresh object of `holding_classes` contains a wrist, or lies within 0.3 × shoulder_w of one.
    - `details`: `{"object": the most frequent class during the episode}`.
- **A user prank** (`plugins/example_fridge_raid.py`) is active with no configuration edit, because `behaviours="all"`:
  ```python
  from faceengine.behaviours import EpisodeBehaviour, behaviour

  @behaviour("fridge_raid")
  class FridgeRaid(EpisodeBehaviour):
      defaults = dict(min_s=20.0, gap_s=5.0, after_hour=23)
      def score(self, p, ctx):
          return 1.0 if "fridge" in p.zone_kinds and ctx.hour >= self.p.after_hour else 0.0
  ```
  It is tuned with `--set "plugin_opts=fridge_raid.min_s=30"` and disabled with `--set "behaviours=all,-fridge_raid"`.

---

## 10. Scene detector, landmarks, alignment (scene/)

### 10.1 Model choice

**`yoloe-26s-seg`** with the vocabulary baked in at export, run as a TensorRT FP16 engine at the source's `input_size(W, H, scene_imgsz)`. For a 1920x1080 source that is 640x384.

- It goes through `backends.Model` with `dev_scene = "trt:0,ov:GPU.0,ov:CPU"`. The fallback is the Intel iGPU, which already hosts OSNet and costs no VRAM.
- **Why this model:**
  - `YOLOE` is in ultralytics 8.4.216.
  - YOLOE-26 is end2end (NMS-free top-300 rows), like the yolo26-pose already decoded in persons.py.
  - The export fuses the text prompt embeddings into the head, so the runtime needs no CLIP, no MobileCLIP and no torch predictor.
  - Seg masks give door outlines.
  - The original YOLOWorld cannot be exported, and worldv2 needs OpenAI CLIP ViT-B/32 (larger).
  - The "s" engine is roughly 30-60 MB plus activations, against about 3.3 GB free.
  - `scene_model=yoloe-26n-seg` is the fallback when VRAM or time is tight.
- **Proto copy.** `_TRTRunner` copies every output to the CPU, including the proto `(1,32,96,160)` float32, about 2 MB per run. At ≤1 Hz that is negligible, so backends.py is NOT changed. The decoder only computes masks on proposal passes.

### 10.2 Export (scene/export.py, run as a subprocess)

```
python -m faceengine.scene.export --model yoloe-26s-seg --vocab "door,cell phone,..." --size 640x384
                                  [--build-trt] [--allow-install]
```

1. `os.chdir(MODELS/"_cache"/"yoloe")` (mkdir), so Ultralytics downloads (the `.pt`, and `weights/mobileclip2_b.ts`) land there. Set `os.environ["YOLO_AUTOINSTALL"] = "true" if --allow-install else "false"`.
2. `pt = MODELS/f"{model}.pt"`. If it is missing, `YOLOE(f"{model}.pt")` downloads it into the cwd, and it is moved to MODELS, as `get_yolo` does.
3. `names = vocab`, `vh = vocab_hash(names)`, and `npz = cwd/f"{model}_v{vh}.npz"`.
   - If npz exists: `m = YOLOE(str(pt)); m.load_prompt_embeddings(npz)` (no text model).
   - Otherwise check `import clip`. If that raises ImportError and `--allow-install` is not set: print `uv pip install --python .venv\Scripts\python.exe git+https://github.com/ultralytics/CLIP.git` and exit 3.
   - Then `m.set_classes(names)` (computes the text embeddings) and `m.save_prompt_embeddings(npz)`.
4. `made = m.export(format="onnx", imgsz=[h, w], nms=False, simplify=True, device="cpu")`, then move it to `CACHE/onnx/f"{model}_v{vh}_{w}x{h}.onnx"`. The vocabulary hash MUST be in the stem, because the TRT cache tag is stem plus shape only.
5. Inspect the result with `onnx.load(load_external_data=False)` and write a sidecar `<same>.json`:
   ```json
   {"model":"yoloe-26s-seg","names":["door","cell phone"],"vocab_hash":"3f9a1c2e","input":[1,3,384,640],
    "outputs":[{"name":"output0","shape":[1,300,38],"dtype":"float32"},{"name":"output1","shape":[1,32,96,160],"dtype":"float32"}],
    "ultralytics":"8.4.216","created":1795545600.0}
   ```
   Exit 4 if the layout is not `(1,300,6+32)` plus, optionally, `(1,32,h/4,w/4)` float.
6. With `--build-trt`: `Model(onnx, "trt:0", (1,3,h,w), batch_outputs=False, name=stem)`, then `.image(zeros canvas, 0.0, 1/255)`, and print the output shapes. This builds `CACHE/trt/<tag>.engine` while the pipeline is not running.

Exit codes: 0 ok, 1 error, 3 clip missing, 4 bad layout.

**setup_models.py:**

- `get_yoloe(model, vocab, size)` runs `subprocess.run([sys.executable, "-m", "faceengine.scene.export", ..., "--build-trt"], cwd=ROOT)` and prints `[ok]` or `[warn] scene detector not built (...)`. A failure is not fatal.
- `main()` gains `--skip-yoloe` and `--yoloe` (default `Config().scene_model`). The vocabulary is `scene_vocab_list(Config())`; the size is `input_size(cfg.cam_width, cfg.cam_height, cfg.scene_imgsz)`.
- The docstring notes that Ultralytics `.pt` loading unpickles, and that this happens only in setup and export.

### 10.3 SceneDetector (scene/detector.py)

```python
class SceneDetector:
    def __init__(self, cfg, frame_w, frame_h)   # raises SceneUnavailable(state, reason)
    names: list[str]; device: str; shape: tuple
    def detect(self, frame_bgr, masks=False) -> tuple[list[SceneObject], list[np.ndarray] | None]
```

- **Selecting a file.** Find `CACHE/onnx/{model}_v{vocab_hash(scene_vocab_list(cfg))}_{w}x{h}.onnx` with its sidecar.
  - If the exact shape is missing, use any shape with the same vocab hash (letterboxed).
  - If none exists, raise `SceneUnavailable("missing", "run: python setup_models.py (or python -m faceengine.scene.export ...)")`. The message includes the exact command.
- **Device policy.** If the TRT engine file (`CACHE/trt/f"{stem}_1x3x{h}x{w}_fp16_trt{trt.__version__}.engine"`) does not exist and `scene_build_live` is False, the `trt:*` entries are removed from `dev_scene`, so no live 1 GiB-workspace build happens on the 4 GB card. OpenVINO on the iGPU compiles quickly.
- **Loading.** `Model(onnx, devs, (1,3,h,w), batch_outputs=False, name="scene")`. Validate the output count, shapes and dtypes against the sidecar; a mismatch raises `SceneUnavailable("error", ...)`.
- **Preprocessing.** Letterbox into an owned, reused canvas. `res.frame` is never written. Then `m.image(canvas, 0.0, 1/255.0)`.
- **`decode_e2e_seg(det, proto, conf, names, geom, masks)`** (decode.py, pure):
  - rows = `det.reshape(-1, 38)`; keep `score >= scene_conf`; `cls = int(round(row[5]))`.
  - Un-letterbox and normalise the boxes.
  - When `masks=True`: `sigmoid(coeffs @ proto.reshape(32, -1))` reshaped to `(h/4, w/4)`, cropped to the box, upsampled and thresholded at 0.5. The largest contour becomes a normalised poly.

### 10.4 SceneWorker (scene/worker.py, thread "scene")

```python
class SceneWorker(threading.Thread):
    def __init__(self, cfg, engine, emit, store: PlacesStore, aligner_factory=None, detector_factory=SceneDetector)
    latest: SceneResult | None          # atomic swap
    placement: Placement | None         # atomic swap (also refreshed on mirror / store version change)
    state: str; reason: str; hz_eff: float; ms: float; budget_delta_ms: float
    def request_proposals(self) -> concurrent.futures.Future   # one-shot masked pass -> list[Landmark] proposals
    def set_enabled(self, on: bool)
    def step(self, res, now) -> None    # synchronous: detect (if due) + align (if due) + placement refresh
```

**Loop.** Every 0.1 s, read `engine.result`. Skip it if it is None, stale (`src is not engine.camera`) or not analysed.

- **Detection** is due at `hz_eff`, where the base rate is `scene_hz` (1.0) when the result has views and `scene_idle_hz` (0.2) otherwise. Proposal requests run on the next step with `masks=True`.
- **Detector loading** is lazy, on the first step at least 5 s after start, so it never delays pipeline startup.
  - On failure, `state` becomes missing or error, and `scene_detector_state` is emitted once. It is retried every 5 minutes.
  - The aligner keeps working with the detector off.
- **`engine.devices["scene"] = detector.device`** (a dict assignment, not an engine edit).
- **Governor.** This makes "no pipeline regression" measured, and it is not confounded by the number of people in view.
  - Sample `b = engine.timer.v["frame"]` just before each inference and `a` 350 ms after it. `delta_ema = 0.8·delta_ema + 0.2·(a-b)`.
  - If `delta_ema > scene_budget_ms` (2.0): `hz_eff = max(scene_min_hz, hz_eff/2)`.
  - If it stays below `budget/2` for 60 s: `hz_eff = min(base, hz_eff×1.1)`.
  - `budget_delta_ms` is exported in health.
- **Events.** `object_appeared` / `object_gone` for classes in `scene_event_classes` (default empty), with presence debounced over 3 consecutive detections.
- **Proposals.** `propose_from_detections(objs, store.scene)` for `landmark_classes`:
  - The poly is the mask contour through `approxPolyDP(0.02×perimeter)`. If that does not give 4 points, use `minAreaRect`. Without a mask, use the box quad.
  - Drop proposals with IoU > 0.3 against an existing landmark.
  - Doors get `line` = the bottom edge and `crossing=True`. Couch and bed get `anchor="hips"`.
  - All proposals are `confirmed=False`. They are converted to reference space through the current placement inverse, and returned through the Future.

### 10.5 PlacesStore (scene/landmarks.py)

Files: `data/places/<slug>.json` and `<slug>.ref.jpg` (config `places_dir`). Writes are atomic: write `.tmp`, keep the previous version as `.bak`, then `os.replace`.

```json
{"version": 1, "scene": "cam-integrated-webcam", "frame": [1920, 1080],
 "reference": {"image": "cam-integrated-webcam.ref.jpg", "captured": 1795545600.0, "wh": [1280, 720]},
 "alignment": {"H": [[1,0,0],[0,1,0],[0,0,1]], "status": "ok", "inliers": 212, "updated": 1795545900.0},
 "landmarks": [
  {"id": "kitchen_door", "name": "Kitchen door", "kind": "door", "poly": [[0.61,0.22],[0.71,0.21],[0.72,0.80],[0.60,0.81]],
   "line": [[0.60,0.81],[0.72,0.80]], "inside": "right", "anchor": "feet", "zone": false, "crossing": true,
   "source": "detector", "cls": "door", "conf": 0.71, "confirmed": true, "created": 1795545600.0, "updated": 1795545600.0},
  {"id": "couch", "name": "Couch", "kind": "couch", "poly": [[0.05,0.55],[0.45,0.52],[0.47,0.95],[0.03,0.97]],
   "anchor": "hips", "zone": true, "dwell_s": 600, "source": "manual", "confirmed": true},
  {"id": "hall_line", "name": "Hall", "kind": "line", "poly": null, "line": [[0.30,0.90],[0.40,0.60]],
   "inside": "left", "anchor": "feet", "zone": false, "crossing": true, "source": "manual", "confirmed": true}]}
```

```python
class PlacesStore:
    def __init__(self, cfg); lock: RLock; version: int          # bumps on any change
    def open_scene(self, slug, frame_wh) -> None                # load (fall back to .bak; never overwrite an unreadable file)
    def landmarks(self) -> list[Landmark]; def H(self) -> np.ndarray; def status(self) -> str
    def upsert(self, lm: Landmark); def remove(self, id); def rename(self, id, name); def set_kind(self, id, kind)
    def set_points(self, id, pts_display, placement)           # inverse of placement (unmirror, H^-1) -> reference
    def set_line(self, id, pts_display, placement); def flip_inside(self, id)
    def confirm(self, proposal: Landmark, name, kind)           # unique id from the name slug
    def set_reference(self, frame_bgr_display, mirror, person_boxes)  # stores UNMIRRORED JPEG q90 at <=1280 px wide,
                                                               # bakes H into existing polys, then H = I
    def set_alignment(self, H, status, inliers)
    def placement(self, mirror: bool) -> Placement             # cached per (version, mirror)
```

- **Validation:**
  - Polygons need 3-32 points within [-0.1, 1.1] with no self-intersection.
  - A line has 2 points.
  - Names are unique and at most 40 characters.
  - On failure a `ValueError` carries a user-facing message.
- **Saves** are debounced by 0.5 s through a small timer thread.
- **The first confirmed landmark** sets the reference automatically if none exists yet.

### 10.6 ViewAligner (scene/align.py)

```python
class ViewAligner:
    def __init__(self, cfg, store); state: str; last: dict           # inliers, shift, method, checked
    def step(self, frame_bgr_display, mirror, person_boxes_px, now) -> list[tuple[str, dict]]   # events to emit
    def estimate(self, ref_gray, cur_gray, mask) -> AlignResult | None                        # pure
```

- **Cheap gate**, every `align_check_s` (2 s):
  - Make a 160x90 grey thumbnail of the unmirrored frame, with person boxes masked out (dilated by 10 %).
  - Compute the mean absolute difference against the reference thumbnail, also masked.
  - The full match runs only if the difference is above `align_diff` (12), or every `align_full_s` (60 s), or on request.
- **Full match.**
  - Grey image at `align_width` (640), CLAHE, then `ORB_create(align_features=1500)`, with people masked.
  - Reference keypoints and descriptors are computed once per reference version.
  - Matching: BFMatcher Hamming, knn k=2, Lowe ratio 0.75.
  - Homography: `findHomography(RANSAC, 3 px)`, solved in normalised coordinates.
- **Acceptance.** All of these must hold:
  - inliers ≥ `align_min_inliers` (40) and inlier ratio ≥ 0.25;
  - `det(H[:2,:2])` is between 0.7 and 1.4;
  - every reference corner moves less than 0.25.
  - shift = the median corner displacement.
- **Applying a shift.** When shift is at least `align_shift` (0.01) for `align_confirm` (2) consecutive accepted estimates that agree within 0.005:
  - `store.set_alignment(H, "ok")` and emit `landmarks_realigned {shift, inliers, method:"orb"}`.
  - A lighting change gives H ≈ I, so it produces no event.
- **Fallback.** After `align_fail_n` (3) consecutive failures, set the status to `lost` and emit `view_lost`; the zones are suspended. The worker then forces a detection pass. If `align_auto_redetect` is on:
  - Match the stored door and furniture landmarks to fresh detections by class, nearest centre and IoU after the last H.
  - With at least 2 unique matches, compute H from their corner correspondences (`findHomography` on the quad corners) and emit `landmarks_realigned(method="redetect")`.
  - With exactly 1 door match at IoU > 0.5, use a translation plus scale fit.
  - Otherwise mark every landmark `needs_review=True` and emit `landmark_lost`.
- **The GUI "Set as reference" action** resets everything.

---

## 11. Rules and stats (events/rules.py, events/stats.py)

### 11.1 data/rules.yaml (`rules_path`; data/rules.example.yaml is shipped)

```yaml
version: 1
defaults:
  cooldown: 10m              # per (rule, subject)
  quiet_hours: "23:30-07:30" # local time, may wrap midnight; "off" disables
  notify: [log]
notifiers:                   # instance name -> {type, ...options}; secrets only as ${ENV}
  log: {type: log}
  phone: {type: ntfy, server: "https://ntfy.sh", topic: house-pranks, token: "${NTFY_TOKEN}"}   # placeholder until implemented
rules:
  - name: doomscroll
    when: {type: behaviour_started, what: phone_use, place_kind: couch, person: "*"}
    for: 10m                 # still ongoing after 10 min (cancelled by the paired behaviour_ended)
    cooldown: 30m
    actions:
      - notify: [log, phone]
        message: "{name} has been doom-scrolling on the {place_name} for {elapsed_min:.0f} min ({today_phone_minutes:.0f} today)"
  - name: fridge_raid
    when: {type: zone_entered, place_kind: fridge, between: "00:00-05:00"}
    quiet_hours: "off"
    actions: [{notify: [log], message: "Midnight snack #{today_fridge_visits} for {name} at {time}", snapshot: true}]
  - name: homecoming
    when: {type: door_crossed, place: front_door, direction: in, person: ["Alice", "id:7"]}
    actions: [{notify: [log], message: "{name} came home"}]
  - name: couch_potato
    when: {type: zone_dwell, place_kind: couch, min_duration: 2h}
    actions: [{notify: [log], message: "{name} has been on the couch for {duration_h:.1f} h"}]
  - name: nightly
    when: {type: daily_summary}
    actions: [{notify: [log], message: "{summary_text}"}]
```

**Conditions:**

- `type`: a string or a list.
- `person`: a name, `id:N`, `anon`, `unknown` (anon or unnamed), `known`, `*`, or `!Name` to exclude. A list means any of them.
- `place`, `place_kind`, `what`, `direction`.
- `min_duration` / `max_duration`, with durations like `90s`, `10m` or `2h`.
- `between`: `HH:MM-HH:MM`, which may wrap midnight.
- `weekdays`: for example `[mon, tue]`.
- `data`: `{key: value}`, matched by equality.

### 11.2 RuleEngine (a bus processor; runs on the bus thread)

```python
class RuleEngine:
    def __init__(self, cfg, emit, dispatcher, store=None, clock=time.time, local=time.localtime)
    def load(self, path) -> list[str]        # validates; returns errors; a bad rule is skipped, the rest load; a YAML parse
                                             # error keeps the previous rules and emits rule_suppressed{reason:"invalid"}
    def handle(self, ev: Event, now: float) -> list[tuple[str, Message]]   # pure-ish; tests call it
    def on_events(self, batch, now); def tick(self, now)   # tick: reload if mtime changed (checked every 5 s) + `for:` timers
```

- **Matching.** Events of `internal` types, or with `type` starting `rule_`, are skipped unless the rule names them.
- **`for:`.** On a match, a pending timer starts, keyed `(rule, subject, what, place)`. It is cancelled by `EVENT_TYPES[type].ends` with the same key, by `person_left_view` of that subject, or by a cut. It fires at start + for_s with `elapsed_min`.
- **Cooldown:** `dict[(rule, subject)] → last fire wall`.
- **Quiet hours** are checked at fire time. They suppress the notification and emit `rule_suppressed`. A `priority: urgent` action bypasses them.
- **Templates.** `SafeFormatter(string.Formatter)` refuses field names containing `.` or `[` (renders `?`), renders unknown keys as `?`, and allows format specs.
  - Fields: every non-None Event field, plus `who`, `duration_min`, `duration_h`, `elapsed_min`, `time` (HH:MM local), `date`, `summary_text` and `today_<metric>`.
  - `today_<metric>` is queried from `store.value(metric, subject, today)` only when referenced, with a 5 s cache.
- **Firing.** Emits `rule_fired {rule, targets}` and calls `dispatcher.submit(target, Message(...))` for each target. Targets are notifier instance names; an unknown name is warned about once at load.

### 11.3 EventStore and stats (events/stats.py)

The store is a separate DB, `events_db` = data/events.db, with its own connection (`check_same_thread=False`), its own lock, and WAL. It never touches faces.db.

```sql
CREATE TABLE IF NOT EXISTS events(run TEXT, seq INTEGER, wall REAL, ts REAL, type TEXT, subject TEXT, identity INTEGER,
  name TEXT, place TEXT, place_kind TEXT, what TEXT, direction TEXT, duration REAL, data TEXT, PRIMARY KEY(run, seq));
CREATE INDEX IF NOT EXISTS ix_ev_type_wall ON events(type, wall);
CREATE INDEX IF NOT EXISTS ix_ev_subject ON events(subject, wall);
CREATE TABLE IF NOT EXISTS aliases(src TEXT, dst TEXT, run TEXT, wall REAL, PRIMARY KEY(src, run));
```

- **No foreign keys:** identities are merged and deleted. A name snapshot is stored per row.
- **Writing** is one `executemany` per bus batch. `identity_note` and other debug-level events are not stored.
- **Aliases.**
  - `identity_changed` with reason promoted or recognised inserts `(anon:N → id:M, run)`.
  - `identity_merged` inserts `(id:src → id:dst, run='*')`.
  - `resolve(subject, run)` follows the chain, with at most 8 hops.
- **Dangling intervals.** At `service_started`, `close_dangling(prev_run)` inserts a synthetic `behaviour_ended` / `zone_left` (`data.reason="crash"`) for each started row of earlier runs that has no end. Its duration is the last wall of that run minus the start, capped at `stats_dangling_cap_s`.
- **Metrics** are declarative: `METRICS.register(name)(Metric(...))`, one line each.
  ```python
  @dataclass(frozen=True)
  class Metric: name: str; kind: str; type: str; what: str | None = None; place_kind: str | None = None
                place: str | None = None; data: dict | None = None; unit: str = "min"; scale: float = 1/60
  phone_minutes  = Metric("phone_minutes", "sum_duration", "behaviour_ended", what="phone_use")
  couch_hours    = Metric("couch_hours", "sum_duration", "zone_left", place_kind="couch", unit="h", scale=1/3600)
  sleep_hours    = Metric("sleep_hours", "sum_duration", "behaviour_ended", what="asleep", unit="h", scale=1/3600)
  fridge_visits  = Metric("fridge_visits", "count", "zone_entered", place_kind="fridge", unit="", scale=1)
  homecomings    = Metric("homecomings", "count", "door_crossed", data={"direction": "in"}, unit="", scale=1)
  seen_minutes   = Metric("seen_minutes", "sum_duration", "person_left_view")
  ```
- **API:**
  - `value(metric, subject, day)`
  - `leaderboard(metric, day=None, days=1) -> list[(subject, name, value)]` (grouped by resolved subject; the name comes from `gallery.names` when given, else the newest snapshot; leftover anon rows are bucketed as "Unknown")
  - `daily_summary(day) -> {"boards": {...}, "text": "..."}`
- **Daily summary.** `tick(now)` emits `daily_summary` once per local date at `summary_time` (21:30). The last date is stored in the DB table `meta(k, v)`.
- **CLI:** `python -m faceengine.events.stats [--day YYYY-MM-DD] [--metric phone_minutes] [--days 7] [--rebuild-from-jsonl]`.

---

## 12. Config keys (faceengine/config.py; scalars only, lists as comma strings)

Add `def list(self, key) -> list[str]` (split on commas, strip, drop empty entries). `set()` is unchanged. Each section below gets a banner comment.

```python
# ---------------- events ----------------
events_enable: bool = True             # event layer (feed, bus, sinks, rules)
events_hz: float = 10.0                # analysis rate cap (newest frame only); 0 = every frame
events_dir: str = str(ROOT / "data" / "events")
events_jsonl: bool = True
events_max_mb: int = 50
events_keep_days: int = 90
events_stdout: bool = False            # one line per event on stdout (service mode)
events_db: str = str(ROOT / "data" / "events.db")
events_queue: int = 2048               # bus queue; drop-oldest when full
events_ring: int = 1000                # replay buffer for SSE / GUI
analysers: str = "all"                 # presence,zones,behaviours (registry spec, "all,-x")
plugin_dir: str = str(ROOT / "plugins")
plugin_opts: str = ""                  # "plugin.key=value;..." for drop-in plugins
plugin_max_errors: int = 20            # consecutive errors before a plugin is disabled
plugin_budget_ms: float = 3.0          # per-plugin EMA cost before it is decimated
# ---------------- presence ----------------
presence_enter_n: int = 2
presence_enter_s: float = 0.4
presence_leave_s: float = 3.0          # clamped to >= subject_grace + 0.5
identity_settle_s: float = 1.5
presence_stall_flush_s: float = 30.0
# ---------------- source health / secrets ----------------
cam_open_timeout_ms: int = 8000        # stream open timeout (CAP_PROP_OPEN_TIMEOUT_MSEC); 0 = OpenCV default
cam_read_timeout_ms: int = 5000        # stream read timeout: a hung read becomes a failure
cam_reconnect_after_s: float = 2.0     # no frames for this long -> reconnect
cam_reconnect_max_s: float = 30.0      # reconnect backoff cap
secrets_env: str = str(ROOT / "data" / "secrets.env")   # KEY=VALUE for ${KEY} in sources
health_result_age_s: float = 10.0      # live source: no new result for this long = pipeline stalled
health_fps_low: float = 3.0            # below this pipeline fps = degraded
# ---------------- service / web ----------------
http_enable: bool = False
http_host: str = "127.0.0.1"           # non-loopback requires http_token (or env FACEENGINE_HTTP_TOKEN)
http_port: int = 8765
http_token: str = ""
http_max_streams: int = 3
web_fps: float = 5.0
web_width: int = 960
web_jpeg_q: int = 75
watchdog_s: float = 60.0               # service mode: unhealthy this long -> exit 3; 0 = off
cam_stall_fatal_s: float = 600.0       # a stall this long also counts as fatal (full restart)
service_retry_max_s: float = 60.0      # backoff cap for in-process engine.start() retries
shutdown_grace_s: float = 15.0         # then os._exit
heartbeat_path: str = str(ROOT / "data" / "run" / "heartbeat.json")
supervise_boot_s: float = 300.0        # first heartbeat may take this long (TRT builds)
supervise_hang_s: float = 60.0         # heartbeat older than this -> kill + restart
supervise_backoff_max_s: float = 120.0
supervise_healthy_s: float = 600.0     # uptime that resets the backoff
# ---------------- scene objects (open vocabulary) ----------------
scene_enable: bool = True
scene_model: str = "yoloe-26s-seg"
scene_vocab: str = "door,cell phone,cup,bottle,couch,bed,chair,laptop,remote,tv,book,bowl,refrigerator,dining table"
scene_conf: float = 0.25
scene_hz: float = 1.0                  # with people in view
scene_idle_hz: float = 0.2             # empty room
scene_min_hz: float = 0.2              # governor floor
scene_imgsz: int = 640                 # long side of the detector input
dev_scene: str = "trt:0,ov:GPU.0,ov:CPU"
scene_build_live: bool = False         # allow a TensorRT build while running (4 GB GPU: off)
scene_budget_ms: float = 2.0           # allowed rise of pipeline frame ms before throttling
scene_hold_s: float = 2.5              # max age of detections used by analysers
scene_event_classes: str = ""          # object_appeared / object_gone for these classes
# ---------------- places (landmarks / zones / doors) ----------------
places_dir: str = str(ROOT / "data" / "places")
landmark_classes: str = "door,refrigerator,couch,bed,tv"
align_check_s: float = 2.0
align_full_s: float = 60.0
align_diff: float = 12.0
align_width: int = 640
align_features: int = 1500
align_min_inliers: int = 40
align_shift: float = 0.01
align_confirm: int = 2
align_fail_n: int = 3
align_auto_redetect: bool = True
zone_enter_s: float = 0.7
zone_leave_s: float = 2.0
zone_margin: float = 0.01
zone_dwell_s: float = 0.0              # default dwell for zones without dwell_s; 0 = off
dwell_repeat_s: float = 0.0
door_margin: float = 0.03
door_confirm_n: int = 2
door_cooldown_s: float = 3.0
door_edge_s: float = 1.5
show_zones: bool = True                # GUI: draw places on Live
# ---------------- behaviours ----------------
behaviours: str = "all"
phone_min_s: float = 5.0
phone_gap_s: float = 3.0
phone_pitch: float = 0.08
phone_pitch_sign: int = 1              # verify on footage; -1 flips the Face.pitch sign
phone_hand_r: float = 0.6              # x shoulder width
posture_hold_s: float = 2.0
lying_angle: float = 60.0
lying_min_s: float = 8.0
lying_gap_s: float = 3.0
sitting_knee_deg: float = 130.0
asleep_min_s: float = 300.0
asleep_gap_s: float = 30.0
asleep_motion: float = 0.01
holding_classes: str = "cup,bottle,remote,book,laptop"
holding_min_s: float = 2.0
holding_gap_s: float = 2.0
# ---------------- rules / notifications / stats ----------------
rules_enable: bool = True
rules_path: str = str(ROOT / "data" / "rules.yaml")
notify_dry_run: bool = True            # every notification goes to the dry-run log notifier
notify_queue: int = 64
notify_max_per_min: int = 10
summary_time: str = "21:30"
stats_dangling_cap_s: float = 3600.0
```

The rules file carries its own `quiet_hours` defaults (§11.1). There is no Config key for quiet hours.

---

## 13. Service mode, health, HTTP, supervisor (service/)

### 13.1 Services (service/runtime.py)

```python
def load_builtins() -> None     # import sinks, notify, presence, zones, behaviours, stats (each guarded)
class Services:
    bus; store; ring; rules; notify; places; scene; feed; health; http; untap; mode
    def stop(self) -> None      # order: feed.close (flush lefts/ends) -> feed, scene, http, health, notify,
                                # emit service_stopping, bus.stop (drain + flush + close sinks), store.close, untap
                                # (amended: feed.close() stops the feed thread BEFORE it flushes, so
                                # "feed.close -> feed" is safe and a later feed.stop() is a no-op; the
                                # VocabRebuilder is stopped with the scene worker: stop() kills a running
                                # embed / export child, then join())
    def on_setting(self, key, value)   # live: scene_enable -> scene.set_enabled; http_enable -> start/stop http;
                                       # notify_dry_run -> dispatcher flag; others need a restart (documented in the GUI)
def attach_services(engine, cfg, mode: str) -> Services   # mode: "headless" | "gui" | "display"
```

`attach_services` builds each component in its own try/except with a log line, so a missing piece leaves it None:

1. `run = f"{time:%Y%m%d-%H%M%S}-{os.getpid()}"`
2. bus
3. sinks: jsonl if `events_jsonl`; stdout if `events_stdout` and mode is headless; ring always; store
4. NotifyDispatcher, then RuleEngine as a processor and EventStore's tick as a processor
5. PlacesStore, with `open_scene(place_scene_key(engine.camera))`
6. SceneWorker (if `scene_enable`)
7. FrameFeed with the analysers from `ANALYSERS.select(cfg.analysers)`
8. `install_taps`
9. HealthMonitor
10. WebServer if `http_enable`
11. emit `service_started`

The bus's `scene_fn` returns the current place slug. The feed re-opens the PlacesStore scene on `source_changed`.

### 13.2 HealthMonitor (service/health.py, thread "health", 1 Hz)

`snapshot() -> dict` is cheap and immutable, read from HTTP and GUI:

```
{ok, state: ok|degraded|failed, reasons:[...], run, uptime_s, mode,
 camera: Camera.health(),                       # masked name
 pipeline: {fps: engine.fps_det, frame_ms, result_age_s, latency_ms: (engine.clock()-res.ts)*1000, detect_alive},
 timings: engine.timer.v, queues: {recog, reid, events, events_dropped, notify_dropped},
 scene: {state, reason, device, hz_eff, ms, budget_delta_ms}, feed_ms, plugins: {name: ok|disabled|decimated},
 vram_mb: {used, total} | None}                 # pynvml, cached 5 s, optional
```

- `result_age_s` is the monotonic time since `engine.result` was last seen to change identity (tracked by the monitor). `detect_alive` comes from the thread named "detect" in `engine.threads`.
- **States:**
  - **failed:** `not detect_alive`; or on a live source with the camera not stalled, `result_age_s > health_result_age_s`; or `camera.stall_s > cam_stall_fatal_s`.
  - **degraded:** the camera is stalled, the pipeline fps is below `health_fps_low` on a live source, the scene detector is in error, or a plugin is disabled.
  - Paused files and files at EOF are ok.
- **Edge-triggered events:**
  - `source_stalled` (the stalled flag rises)
  - `source_reconnected` (the reconnects count increments)
  - `source_recovered {duration: downtime}`
  - `pipeline_stalled` / `pipeline_recovered`
- **Heartbeat** (headless mode): every 2 s, atomically write `{pid, wall, mono, state}` to `heartbeat_path`.
- **`fatal_for() -> float`:** the number of seconds the state has been continuously failed.

### 13.3 run.py (WP8)

New flags:

- `--serve`: implies `--no-display` and `http_enable`.
- `--http PORT`: sets `http_enable` and `http_port`.
- `--events-stdout`
- `--no-scene`
- `--rules PATH`
- `--supervise`

`--supervise` is handled FIRST, before any heavy import: `from faceengine.service.supervisor import supervise; sys.exit(supervise(sys.argv[1:]))`.

- **`--no-display`:** `sys.exit(run_service(cfg, a))`.
- **Display mode** (OpenCV) keeps `App(engine).run()`. After `engine.start()`, `services = attach_services(engine, cfg, "display")` runs if `events_enable`. In `finally`, `services.stop()` runs before `engine.stop()`.

**`run_service(cfg, args) -> int`:**

1. Install signal handlers (SIGINT, and SIGBREAK on Windows or SIGTERM elsewhere) that set `stop_evt`.
2. `engine = Engine(cfg)`. If it raises, `log.exception` and return 1.
3. `engine.start()` in a retry loop with backoff 2, 4, ... up to `service_retry_max_s`, logging masked messages. Return 0 if `stop_evt` is set. This handles "no first frame from the stream" without reloading models.
4. `services = attach_services(engine, cfg, "headless")`.
5. Loop `stop_evt.wait(0.5)`:
   - Log the existing 2 s pipeline line (copied from `run_headless`).
   - At the `duration` deadline, or when `engine.running` turns False (EOF), set code 0.
   - When `health.fatal_for() > watchdog_s` (if `watchdog_s > 0`), set code 3 and log the reasons.
6. **Stop.** Arm a daemon `threading.Timer(shutdown_grace_s, os._exit, (code,))`. Then `services.stop()` and `engine.stop()`, and return the code.

**Exit codes:**

| code | meaning | supervisor |
|---|---|---|
| 0 | intentional end: signal, duration, EOF | stops |
| 1 | startup failure (model load) | restarts with backoff |
| 2 | usage or config error (argparse, `--set` KeyError) | stops |
| 3 | watchdog | restarts after 2 s |
| other / crash | | restarts with backoff |

### 13.4 Supervisor (service/supervisor.py; stdlib + config.py only)

- `next_delay(code, uptime, k, cfg) -> float | None` is pure. None means stop. Backoff is 2·2^k up to `supervise_backoff_max_s`; k resets once uptime ≥ `supervise_healthy_s`.
- **Child process:** `[sys.executable, str(ROOT/"run.py"), *argv_without("--supervise"), "--no-display"]` with `creationflags=CREATE_NEW_PROCESS_GROUP` on Windows.
- **Hang detection:** every 5 s, if the child is alive and the heartbeat mtime is older than `supervise_hang_s`, measured after the `supervise_boot_s` grace from spawn, it sends `CTRL_BREAK_EVENT` (os.kill), waits `shutdown_grace_s`, then calls `proc.kill()`.
- **Ctrl+C / SIGTERM** on the supervisor forwards a break, waits, kills, and returns 0.
- **Logging** goes to `data/supervisor.log`, a separate RotatingFileHandler with `RedactingFormatter`. Two processes rotating one file fails on Windows. The child argv is logged masked.

### 13.5 HTTP (service/http.py)

The server is stdlib `ThreadingHTTPServer` with `daemon_threads=True`, on a thread "http" that binds `http_host:http_port` (port 0 is allowed for tests).

- It refuses to start on a non-loopback host when the token is empty. The token comes from `http_token` or env `FACEENGINE_HTTP_TOKEN` and is compared with `hmac.compare_digest`, against `Authorization: Bearer` or `?token=` (img and EventSource cannot send headers).
- There are no mutating endpoints.
- Each request runs in try/except. Socket timeout is 10 s.

| route | response |
|---|---|
| `GET /` | `web/index.html`: `<img src="stream.mjpg">`, an EventSource feed list, a health pill (polled every 2 s), today's boards |
| `GET /healthz` | 200 `{ok, state, reasons}`, or 503 when the state is failed |
| `GET /api/health` | full snapshot |
| `GET /events` | SSE: `id: <seq>`, `event: <type>`, `data: <json>`; `Last-Event-ID` replays from RingSink (a seq larger than the current max means a new run, so the whole ring is replayed); a per-client Subscription(256), whose overflow sends `: dropped N`; keepalive comment every 15 s |
| `GET /api/events?since=&limit=` | ring, capped at 500 |
| `GET /api/stats?day=&metric=&days=` | EventStore |
| `GET /api/places` | current Placement (normalised) and the landmark list |
| `GET /snapshot.jpg` | newest annotated frame |
| `GET /stream.mjpg` | `multipart/x-mixed-replace; boundary=frame`; at most `http_max_streams` clients (others get 503) |

**MjpegEncoder** (thread "mjpeg") runs only while it has at least one client.

- At `web_fps` it takes `engine.result` and skips it if it is the same object.
- `annotate.draw_small(res, placement, scene_latest, web_width)` resizes FIRST (the resize produces the copy). It then draws boxes, labels (with its own small palette, never importing ui.py), places and door chevrons, and behaviour tags from the feed's `active` map.
- A single `cv2.imencode(".jpg", q=web_jpeg_q)` per frame is shared by every client through a Condition.

---

## 14. Qt GUI (QML/Qt Quick, fits a 1280x752 logical work area)

**Size budget.** At normal size the window frame is 1171x675 and the content is 940 px wide. With a 290 px side panel, the stage is about 598x336 logical, which is about 897x504 physical at 150 %.

### 14.1 ServicesBridge (gui/services_bridge.py, context property "svc")

```python
class ServicesBridge(QObject):          # owns a 400 ms QTimer; reads bridge.services lazily (None until booted)
    def __init__(self, bridge)
    # models (KeyedModel from bridge.py)
    events    = Property(QObject, constant=True)  # roles: type,title,detail,time,icon,level,category,name,ident,place
    places    = Property(QObject, constant=True)  # roles: name,kind,poly,line,inside,confirmed,needsReview,color,zone,crossing
    proposals = Property(QObject, constant=True)  # roles: cls,kind,poly,conf,name
    state     = Property("QVariantMap", notify=stateChanged)   # {ready, scene:{state,reason,device,hz}, align:{status,
                                                               #  inliers,shiftedAgo}, stillVersion, refVersion, editing,
                                                               #  webUrl, proposing}
    board     = Property("QVariantMap", notify=boardChanged)   # {phone_minutes:[{name,value,ident}], couch_hours, fridge_visits}
    health    = Property("QVariantMap", notify=stateChanged)
    plugins   = Property("QVariantList", notify=stateChanged)  # [{name, enabled, state, kind}]
    @Slot() captureStill()                          # copy engine.result.frame + Placement -> image://places/still?v=N
    @Slot() proposePlaces()                         # scene.request_proposals(); Future polled in the timer
    @Slot(str, str, str) confirmProposal(key, name, kind)
    @Slot(str) dismissProposal(key)
    @Slot(str) addPlace(kind)                       # default centred quad (door: + bottom-edge line)
    @Slot(str, "QVariantList") setPoints(id, pts)   # display-normalised [[x,y],...] on the still -> store.set_points
    @Slot(str, "QVariantList") setLine(id, pts)
    @Slot(str) flipDoor(id); @Slot(str, str) renamePlace(id, name); @Slot(str, str) setPlaceKind(id, kind)
    @Slot(str) deletePlace(id); @Slot() setReference(); @Slot() realignNow()
    @Slot(str, bool) setPluginEnabled(name, on)     # cfg.save_setting("behaviours", "all,-x,..."); applied on restart
    @Slot(result=str) webUrl()
class PlacesImages(QQuickImageProvider)             # "still" (the frozen frame) and "ref" (reference), JPEG <= 1280 px
```

- **Timer (400 ms).** It drains a `bus.subscribe(maxlen=300)` into `events`: KeyedModel append-only with key = seq, capped at 200 rows. Events at `level >= notice`, plus `rule_fired`, also go to `bridge.toast`, rate-limited to one per 3 s.
- It re-syncs `places` when `Placement.version` or mirror changes. `places` holds live display-normalised polygons, so ZoneOverlay is correct after realignment.
- It drains the toast-notifier deque, polls the proposal Future, and updates `state` and `health`.
- **Board** refreshes every 30 s on a worker thread (`threading.Thread`, SQLite off the Qt thread); the result is applied in the timer.
- **Toast notifier.** At construction, it registers `NOTIFIERS.register("toast")` lazily, only if the name is not yet registered.

### 14.2 QML

- **Main.qml:**
  - `PageHost { index: 3; EventsPage {...} }`
  - `PageHost { index: 4; PlacesPage {...} }`
  - The Settings PageHost index becomes 99.
- **Sidebar.qml:**
  - Append `{ t: "Events", i: "bell", badge: 0 }` and `{ t: "Places", i: "door", badge: svc.proposals.count }` to the Repeater model.
  - :72-73 become `sb.current === 99` / `sb.select(99)`.
  - The `highlight: index === 2 && ...` line is unchanged.
- **Icons.qml:** add SVG paths `bell`, `door`, `zone` and `line` (24x24 stroke grid, same style as the existing paths).
- **LivePage.qml:** one child inside `Item overlay`, BEFORE the PersonBox Repeater (so boxes stay on top):
  `ZoneOverlay { anchors.fill: parent; model: svc.places; visible: backend.settings.show_zones }`
- **ZoneOverlay.qml** is read-only, with no MouseArea. For each place it draws:
  - a `Shape`/`ShapePath` + `PathPolyline` with points `poly[i][0]*width, poly[i][1]*height`;
  - fill alpha 0.10 (zones `Theme.accent`, doors `Theme.orange`, couch/bed `Theme.purple`), with a dashed stroke when `needsReview`;
  - a 2 px door/line stroke with a chevron toward the `inside` side;
  - a name pill at the polygon centroid (11 px).
- **PlacesPage.qml:**
  - **Layout:** a PageHeader "Places" (actions: "Capture view", "Detect doors & furniture" with a Spinner while proposing, "Set as reference"). Below it, a RowLayout: the stage (fillWidth), then a 290 px side panel. Margins and spacing match LivePage (18/16).
  - **Stage:** a letterboxed `Image { source: "image://places/still?v=" + svc.state.stillVersion; fillMode: PreserveAspectFit }`.
    - On it, a `PolygonEditor` per place and per proposal (dashed), positioned over `paintedWidth/Height`.
    - Editing on a frozen still avoids a second VideoSink. LivePage calls `setVideoSink` only in `onCompleted`, so handing the sink over would blank Live.
    - With no still, an EmptyState says "Capture the view to start", and the page auto-captures on first show.
  - **Side panel** (Flickable, fits 597 px of height):
    - an alignment pill: "Aligned · 212 matches" / "View moved · re-aligned 2 min ago" / "Lost · review places";
    - **Proposals** cards (64 px): class and confidence, a MacField name, a Segmented Door|Zone|Couch|Fridge, and Confirm / Discard;
    - **Places** list rows (44 px): kind icon, name (double-click renames), a needs-review dot and a delete button;
    - buttons: "New zone", "New door line".
- **PolygonEditor.qml:**
  - Vertex handles: 12 px visual, with 24 px MouseArea hit targets.
  - An edge-midpoint "+" inserts a vertex; right-click on a vertex deletes it (minimum 3).
  - Door line endpoints, plus a "flip inside" chevron button.
  - Dragging edits a local JS copy. `svc.setPoints` / `svc.setLine` is called on release only, never per move.
  - z: 7.
- **EventsPage.qml:**
  - A PageHeader "Events" with a Segmented filter: All | People | Places | Activity | System, mapped from `category`.
  - **Left:** a ListView of `EventRow` with `verticalLayoutDirection: ListView.BottomToTop` (newest first, append-only model) and a minimum width of 560.
  - **Right column (290 px):** `LeaderboardCard` "Today" (top 3 for phone minutes, couch hours and fridge visits, with `image://faces/p/<id>` avatars), then a health card (camera fps, reconnects, stalls, scene state and device, events dropped).
  - Below 900 px of content width, the right column folds under the list.
  - **EventRow** (48 px): a 26 px icon tile coloured by category, a 13 px title, a 12 px secondary detail line, and a 11 px tertiary relative time.
- **SettingsPage.qml:** a new `SettingsGroup { title: "Events & service" }` with these rows:
  - Event log (`events_enable`; detail "Takes effect after restart")
  - Scene detector (`scene_enable`; detail = `svc.state.scene.state · device`)
  - Show places on Live (`show_zones`)
  - Web viewer (`http_enable`; detail = `svc.webUrl()`)
  - Notifications dry-run (`notify_dry_run`)
  - "Open events folder" (MacButton, `Qt.openUrlExternally`)

  Plus a group "Activities": a Repeater over `svc.plugins`, with a MacSwitch per plugin calling `svc.setPluginEnabled`.

**Verification:** run `FACEENGINE_SHOTS="<dir>;20"` with the window sized to 1203x707 (1280x752 × 0.94) at 150 % scaling. Every page must show no clipped text and no horizontal scroll.

---

## 15. Threading summary

| thread | input | stale policy | notes |
|---|---|---|---|
| camera, detect, facedet, recog, reid, cluster, curator, audit, boot, switch-camera | unchanged | unchanged | plus the detect-loop guard |
| feed | `engine.next_result(prev)` at ≤ `events_hz` | newest only; identity dedupe; skips stale src and preview frames | presence → zones → behaviours |
| scene | `engine.result` | newest only; self-rate-limited + governor | owns its own Model and canvas; aligner (ORB) |
| events | bus queue | drop-oldest + counter | sinks, rules, subscriptions |
| notify | queue(notify_queue) | drop-oldest + rate limit | may block (future network notifiers) |
| health | probes at 1 Hz | none | snapshot + heartbeat |
| http (+ request threads), mjpeg | snapshots, ring, `engine.result` | per-client deque; shared JPEG | mjpeg only while clients are connected |
| Qt | `svc` 400 ms timer | Subscription deque(300) | SQLite on a worker thread |

**Locks:**

- The new code never takes `IdentityManager.lock` or `Gallery.lock`. It only reads `gallery.names` without a lock, which is the existing pattern.
- The taps run inside `ids.lock` and only do `put_nowait`.
- `PlacesStore.lock` is taken by GUI writes and scene/feed reads of `placement()`, and is never held during IO.
- `EventStore.lock` is held around each SQL call.
- `Model.lock` is per instance, and the scene Model is never shared.

---

## 16. Test plan

All tests are plain scripts with the `__main__` runner variant `if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__"`. They are CPU-only, pytest-compatible, and each thread is stopped in `finally` with `join(2)`.

**`tests/fakes.py`** (WP0) contains no `test_*` names:

- `mk_view(key, ident=None, anon=None, x=200, kind="person", pose="standing"|"sitting"|"lying"|ndarray|None, face=None, pitch=0.0, contact=False, unnamed=False, label=None)` builds `identity.View` positionally, with `color_key = ident if ident is not None else -anon`. The label defaults to `"Alice"` or `f"Unknown #{anon}"`.
- `pose(kind, x, y, scale)` returns a 17x3 array.
- `mk_res(ts, views, idx=0, src=None, analysed=True, wh=(1920,1080))` returns a SimpleNamespace FrameResult.
- `FakeCam(is_file=False, paused=False, warming=False, mirror=False, name="Camera 0", source="0")` with `.health()`.
- `FakeEngine(cam)` with `.result`, `.result_cond`, `.running`, `.camera`, `.clock()`, `.timer.v`, `.fps_det`, `.devices`, `.threads`, `.ids` (SimpleNamespace with `gen`, `_event`, `identity_removed`, `events` deque), `.clusterer`, `.gallery` (with a `names` dict), plus `publish(res)` and `next_result()`.
- `Collect` (an Emitter recording `Event`s), `ManualClock`, and `textured(seed, wh)` (random-noise BGR image).

| file (WP) | tests |
|---|---|
| test_contracts.py (WP0) | Config has every §12 key, and `set()` coerces each one; `Config.list`; Registry select `all,-x` / unknown-warns / duplicate raises; `parse_opts`; `resolve_params` coercion; ErrorBudget disables after N consecutive errors and recovers its count on success; mask_url cases (`rtsp://u:p@ss@h:554/x`, user only, `?pwd=`/`&token=`, non-URL, idempotent, `${VAR}` placeholder kept); has_credentials; unmask; expand_source (env + secrets.env temp file); RedactingFormatter masks args and the traceback of `RuntimeError("could not open source rtsp://u:p@h/x")`; Event to_dict/from_dict round-trip, numpy scalars, None fields omitted; pkey_of for named/unnamed/anon/hidden; every built-in EventType's `ends` exists |
| test_camera_health.py (WP1) | ReconnectPolicy table (after_s gate, backoff 1, 2, 4 … max, reset on frame); a `FlakyCamera(Camera)` subclass overriding `_open` to return scripted fake caps for source `"rtsp://u:p@h/x"`: `name` is masked, a stall gives `stalled`/`stalls == 1` and `reconnects` increments, `fps` decays to 0, `stop()` interrupts a 30 s backoff within 0.5 s, and `last_error` is masked; Engine hooks with `Engine.__new__` plus a manual result/cond: `next_result` returns a new object with the same idx, returns None on timeout and wakes on `stop()`; FrameResult default `analysed=True` and positional construction still works |
| test_bus.py (WP2) | seq/run assignment and batching; full queue drops the oldest and counts; a raising sink does not affect the others; Subscription maxlen overflow counter; JsonlSink round-trip, torn-line repair, day rotation via `today_fn`, size roll, keep_days prune, non-ASCII names; StdoutSink title rendering; DryRun receives a routed Message; unknown notifier type becomes a placeholder; dispatcher rate limit |
| test_presence.py (WP3) | a 1-sample ghost produces no event; enter after n samples within enter_s; leave after leave_s on ts with the correct duration; frozen ts (pause) never leaves; `analysed=False` and empty preview ignored; vkey relink 5→9 with the same identity produces no events; anon:7 → unnamed id:12 on the same vkey gives exactly one identity_changed(promoted) and no left/entered, with `ctx.renames == [("anon:7","id:12")]`; contact freezes the change; swap gives `swap=True`; source change flushes lefts(source_changed); gen bump clears the vkey map only; idle on a live source flushes after stall_flush; post_alias merge; hidden id becomes anon gives reason hidden; leave_s clamp; FrameFeed.process with a FakeEngine: stale src skipped, idx restart after a switch still processed; taps with FakeEngine: on_text calls the original once and emits identity_note + person_promoted, on_removed emits merged/removed, untap restores; Sim-driven integration (`from test_identity import make, Sim, ...`): an enrolled Alice walking in and then absent for 4 s gives exactly entered → left |
| test_scene.py (WP4) | decode_e2e_seg on synthetic (1,300,38) + (1,32,96,160) arrays: conf filter, class mapping, letterbox inverse within 1 px, mask → 4-point poly; bad layout raises SceneUnavailable; device policy drops `trt:` when the engine file is missing and build_live is False (temp CACHE monkeypatch); SceneWorker.step with an injected fake detector: rate (people vs idle), stale src skipped, governor halves hz when a fake timer delta exceeds the budget and recovers; proposals via Future |
| test_places.py (WP5) | PlacesStore atomic save round-trip, .bak fallback on corrupt JSON, validation errors; mirror: display ↔ reference conversion, and a live mirror toggle changes only Placement; set_points inverse through a non-identity H; propose_from_detections (synthetic quad mask gives 4 points, box fallback, overlap drop); ZoneTracker zone hysteresis at the margin, enter/leave/dwell once; line crossing in/out, jitter inside the margin gives nothing, cooldown; door appear (entered inside the door gives in) and vanish (left from the door gives out); suppressed while status is lost; renames carry zone state |
| test_align.py (WP5) | textured image warped by a known similarity (3 % shift, 2° rotation): recovered corners within 0.005 and `landmarks_realigned` after align_confirm; +30 brightness gives no event (gate or H≈I); a person-box occluder still recovers; a featureless or different image fails fail_n times, then view_lost, then redetect with 2 fake door matches gives realigned(method=redetect), and 0 matches gives landmark_lost and needs_review |
| test_behaviours.py (WP6) | every built-in `params` field exists in Config; EpisodeTracker: start after min_s, a 1.5 s dropout keeps one episode, beyond gap_s gives two, None counts as gap, forced end on left/cut, duration and peak; phone_use with a fake phone near either wrist + pitch 0.15 is on; level head stays below on_thr; stale scene gives None or the fallback; phone_pitch_sign=-1 flips; posture on synthetic standing/sitting/lying poses; asleep needs lying + couch zone + still; holding_object object tag; a plugin raising every call is disabled after N while others keep emitting; budget decimation with a fake timer; load_user_plugins on a temp dir (good file registered, syntax-error file skipped); `behaviours="all,-sitting"` selection; plugin_opts override |
| test_rules.py (WP7) | YAML validation (bad rule skipped, others load; parse error keeps the old rules); match type/person (`!Alice`, `unknown`, `id:N`)/place_kind/what/direction/data/min_duration; `between` wraps midnight; weekdays; cooldown per (rule, subject) with an injected clock; quiet hours suppress and emit rule_suppressed, urgent bypasses; `for: 10m` fires, is cancelled by the paired end, and is cancelled by person_left_view; SafeFormatter refuses `{data.__class__}` and `{x[0]}`, unknown keys render `?`, format specs work; internal/rule_* events not matched; hot reload on mtime |
| test_stats.py (WP7) | store from a batch; phone_minutes / couch_hours / fridge_visits; promoted alias credits earlier anon minutes to id:12; global merge alias sums two ids; leaderboard order and gallery-name display; close_dangling caps at stats_dangling_cap_s; daily_summary emitted once per date at summary_time; rebuild-from-JSONL equals the live store |
| test_service.py (WP8) | supervisor `next_delay` table (0/2 stop, 1 backoff, 3 → 2 s, healthy reset); a supervise() smoke test with tiny timeouts against a child `python -c` script that exits 1 then 0, and one that never writes a heartbeat (killed after hang_s) — about 6 s total; HealthMonitor with FakeEngine: stalled/result-age/detect-dead transitions emit events only on change; heartbeat file written atomically; attach_services with FakeEngine and `scene_enable=False` starts and stops within 2 s |
| test_http.py (WP8) | WebServer on port 0 with a stub Services: `/healthz` 200 → 503; SSE receives an emitted event with its id and replays with Last-Event-ID; `/snapshot.jpg` decodes; the first MJPEG boundary arrives; non-loopback host without a token refuses to start; a wrong token gets 401; a slow client does not block `bus.emit` (timed) |

- **Regression:** run `tests/test_identity.py`, `test_contact.py`, `test_phantom.py` and `test_video.py` after every WP that edits engine.py, camera.py or config.py (WP0, WP1), and again at the end.
- **Manual and performance acceptance** (end of WP10):
  - `tools/bench_events.py` (synthetic 6 people, 10 places, 5 behaviours): feed p95 under 1.5 ms.
  - A live 10-minute run with services on (scene 1 Hz, http off) against services off: pipeline `frame` EMA within +3 %, the governor `budget_delta_ms` under 2, no growth in recog/reid drops, and a VRAM delta under 150 MB on `/api/health`.
  - MJPEG with one client uses under 3 % of a core.
  - Pull the RTSP camera: `source_stalled`, then reconnect attempts with backoff, then `source_recovered`, with no credentials in `data/faceengine.log`.

---

## 17. Work packages

**Ownership rule.** No two packages in the same wave edit the same file. Later waves may edit files from earlier waves only where they are listed. Every package runs the four existing tests plus its own tests before handing over.

### Wave 0

**WP0: Contracts.** Depends on nothing.

- **Owns:**
  - faceengine/config.py (all §12 keys + `Config.list`)
  - faceengine/plugins.py
  - faceengine/redact.py
  - faceengine/events/__init__.py
  - faceengine/events/model.py
  - faceengine/events/context.py
  - faceengine/scene/__init__.py
  - faceengine/scene/types.py
  - tests/fakes.py
  - tests/test_contracts.py
- **Acceptance:**
  - test_contracts passes.
  - The four existing tests pass.
  - `Config().set("scene_hz","2")` works.
  - `python -c "import faceengine.events.model, faceengine.scene.types, faceengine.plugins"` imports no cv2-heavy or engine modules (assert `"faceengine.engine" not in sys.modules`).

### Wave 1 (parallel; all depend only on WP0)

- **WP1: Pipeline hooks, source health, logging**
  - **Owns:** faceengine/engine.py (§4.1), faceengine/camera.py (§4.2), faceengine/logsetup.py, run.py (logging-first and exit-2 block only, §4.3), faceengine/gui/app.py (logging + masked log line only, §4.4 WP1 part), tests/test_camera_health.py.
  - **Acceptance:**
    - test_camera_health passes, and so do the four existing tests, test_video included.
    - `python run.py --set nosuchkey=1` exits 2 and writes the error to data/faceengine.log.
    - Grep: no unmasked `self.source` / `source` remains in a log or exception string in camera.py and engine.py.
- **WP2: Event bus, sinks, notifiers**
  - **Owns:** faceengine/events/bus.py, faceengine/events/sinks.py, faceengine/events/notify.py, tests/test_bus.py.
  - **Acceptance:** test_bus passes, and a bus with 3 sinks handles 10k events in under 1 s.
- **WP3: Feed, presence, taps**
  - **Owns:** faceengine/events/feed.py, faceengine/events/presence.py, faceengine/events/taps.py, tests/test_presence.py.
  - **Acceptance:** test_presence passes, including the Sim integration. The feed works against a FakeEngine without `next_result` (getattr fallback).
- **WP4: Scene detector**
  - **Owns:** faceengine/scene/decode.py, faceengine/scene/detector.py, faceengine/scene/export.py, faceengine/scene/worker.py, setup_models.py, tests/test_scene.py.
  - The worker imports `scene.align.ViewAligner` lazily, guarded; `aligner_factory` is injectable.
  - **Acceptance:**
    - test_scene passes.
    - Manual: `python -m faceengine.scene.export --model yoloe-26s-seg --vocab "$(default)" --size 640x384 --build-trt` produces the ONNX, the sidecar and the TRT engine, or exits 3 with the uv command.
    - `python setup_models.py --skip-yolo` reports `[ok]` or `[warn]` for yoloe without aborting.
- **WP5: Places**
  - **Owns:** faceengine/scene/landmarks.py, faceengine/scene/align.py, faceengine/scene/zones.py, tests/test_places.py, tests/test_align.py.
  - **Acceptance:** both tests pass; the aligner full match takes under 40 ms on 1920x1080 (printed by the test).
- **WP6: Behaviours**
  - **Owns:** faceengine/behaviours/__init__.py, base.py, kp.py, phone_use.py, posture.py, asleep.py, holding.py, plugins/README.md, plugins/example_fridge_raid.py, tests/test_behaviours.py.
  - **Acceptance:** test_behaviours passes, and the example plugin loads and emits in the test.
- **WP7: Rules and stats**
  - **Owns:** faceengine/events/rules.py, faceengine/events/stats.py, data/rules.example.yaml, tests/test_rules.py, tests/test_stats.py.
  - **Acceptance:** both tests pass, and `python -m faceengine.events.stats --day 2026-11-24` runs against an empty DB.

### Wave 2 (depends on Wave 1)

- **WP8: Service runtime, health, HTTP, supervisor**
  - **Owns:** faceengine/service/__init__.py, runtime.py, health.py, http.py, annotate.py, supervisor.py, faceengine/service/web/index.html, run.py (flags, `run_service` branch, `--supervise`, display-mode attach; §13.3), tests/test_service.py, tests/test_http.py.
  - **Acceptance:**
    - Both tests pass.
    - Manual: `python run.py --serve --duration 60` gives JSONL events, a working http://127.0.0.1:8765 viewer, `/healthz` 200 and exit 0.
    - `python run.py --supervise --serve` restarts the child after `taskkill /F` within the backoff.
    - Ctrl+C exits in under `shutdown_grace_s`.
- **WP10: Tools**
  - **Owns:** tools/replay_events.py (wraps `tools/eval_video.Runner` step output into FrameResult-like objects and feeds `FrameFeed.process` synchronously, writing JSONL + a timeline), tools/bench_events.py.
  - **Acceptance:** bench prints feed p50/p95, and replay on a short clip prints the event timeline.

### Wave 3 (depends on WP8)

- **WP9: Qt GUI**
  - **Owns:** faceengine/gui/services_bridge.py, faceengine/gui/bridge.py (§4.5), faceengine/gui/app.py (§4.4 WP9 part), faceengine/gui/qml/EventsPage.qml, EventRow.qml, LeaderboardCard.qml, PlacesPage.qml, PolygonEditor.qml, ZoneOverlay.qml, Main.qml, Sidebar.qml, LivePage.qml (one child), Icons.qml, SettingsPage.qml.
  - **Acceptance:**
    - The app boots with services. If services fail, the app still runs (simulate a raise).
    - No QML warnings in data/faceengine.log.
    - FACEENGINE_SHOTS screenshots for pages 0, 1, 2, 3, 4 and 99 at 1203x707 / 150 % show no clipping.
    - Settings shows the stream URL masked. Resubmitting the masked field reconnects. A URL with a literal password is not written to data/settings.json.
    - Editing a polygon on Places updates the Live overlay within 0.5 s.
    - Navigation (Settings = 99) works from the sidebar.

**Critical path:** WP0, then WP1/WP2/WP3, then WP8, then WP9. WP4-WP7 and WP10 plug in through registries and guarded imports, so a late package only means its feature is absent.

---

## 18. Residual risks to check during the build

- **`Face.pitch` sign and scale** are unverified. Use `phone_pitch_sign` and the replay tool; the body-keypoint head-down cue is the fallback.
- **`cv2.VideoCapture` params-vector timeouts in opencv 5.1 FFmpeg.** Verify with a dead RTSP host. If unsupported, the code already falls back to the plain constructor. In that case the documented option is `OPENCV_FFMPEG_CAPTURE_OPTIONS=...|timeout;5000000`, set by the user's environment, because the existing setdefault keeps a user value.
- **YOLOE-26 seg end2end export layout and dtypes** must match the sidecar check (exit 4 otherwise). `_TRTRunner` maps only FLOAT/HALF.
- **The first export needs network access and the `clip` package.** It runs once, in a subprocess at setup, never in the live app.
- **The governor's 350 ms post-sample** assumes the `frame` EMA reacts within about 10 frames. If it is too noisy, lengthen the window to 600 ms. The acceptance check is the live A/B.
- **Taps rebind instance attributes on `IdentityManager`.** If identity.py later starts calling `IdentityManager._event(self, ...)` through the class, the tap misses it; tests catch that.

---

## 19. AMENDMENT (user request, overrides earlier sections where they conflict): editable vocabulary, custom text terms, drag-a-box visual prompts

User's words: "you should have toggles for common things like doors and phones etc but you should have a custom input where the user can enter different things to track. it would also be cool if you could drag a box over / highlight an object and it adds it to tracking. I know this would be heavier so it can be less often and run slower."

### 19.1 Model: everything becomes an embedding
YOLOE classes are just prompt embeddings (`YOLOE.set_classes(names, embeddings)`, model.py:353). Text terms and visual examples both reduce to one embedding vector per class, so the runtime detector is unchanged: the ACTIVE vocabulary (names + stacked embeddings) is baked into the exported ONNX exactly as in §10.2. No extra per-frame cost for visual classes; the "heavier" part is only (re)building, which happens in a subprocess in the background.
- Text embedding: `YOLOE.get_text_pe([term])` (needs the `clip` package + mobileclip; currently NOT installed: `import clip` fails). Cached per term at `models/_cache/yoloe/pe/text_<sha1(model+term)[:12]>.npy`, so adding one term encodes only that term.
- Visual embedding: `YOLOE.get_visual_pe(img, visual)` / `YOLOEVPDetectPredictor.get_vpe` (ultralytics 8.4.216: model.py:291, yoloe/predict.py:123, nn/tasks.py:1334). Verify the exact call by reading those files; does not need clip. One entry may hold several examples (boxes on different stills); its embedding is the L2-normalised mean of the example embeddings.
- `setup_models.py` installs clip (`--allow-install` path, the uv command from §10.2) and precomputes text embeddings for the whole built-in catalog, so toggling a built-in never needs the text model at runtime. If clip is unavailable at runtime, custom text terms show state "needs setup: <command>" and visual prompts still work.

### 19.2 VocabStore (faceengine/scene/vocab.py) + data/vocab/vocab.json
```json
{"version":1,"entries":[
 {"id":"door","name":"door","kind":"builtin","enabled":true,"events":false,"conf":null},
 {"id":"t_3f9a1c","name":"pizza box","kind":"text","prompt":"pizza box","enabled":true,"events":true,"conf":0.3},
 {"id":"v_81bd02","name":"Sam's mug","kind":"visual","enabled":true,"events":true,"conf":0.35,
  "examples":[{"still":"v_81bd02_0.jpg","box":[0.41,0.52,0.47,0.61],"emb":"v_81bd02_0.npy","created":1795545600.0}]}]}
```
- Built-in catalog = `cfg.scene_vocab` (a longer list now: door, cell phone, cup, bottle, wine glass, couch, bed, chair, laptop, keyboard, mouse, remote, tv, book, bowl, refrigerator, microwave, dining table, backpack, handbag, umbrella, pizza, banana, potted plant, clock, cat, dog, game controller, headphones, guitar). Default enabled = `cfg.scene_vocab_on` (door, cell phone, cup, bottle, couch, bed, laptop, remote, tv, refrigerator). Entries absent from vocab.json fall back to these defaults.
- Classes required by places/behaviours (`landmark_classes`, `holding_classes`, phone for phone_use) are always included in the ACTIVE set even if the toggle is off (UI shows them as "used by Doors / Phone use", switch disabled with a reason) — behaviours keep working.
- API: `entries()`, `set_enabled(id, on)`, `set_events(id, on)`, `set_conf(id, conf|None)`, `add_text(name)` (dedupe case-insensitively against builtins/custom), `add_visual(name, still_bgr, box_norm) -> id` (new entry, or a new example on an existing visual entry with the same name), `rename`, `remove`, `active() -> (names, emb_keys)` deterministic order, `active_hash()` (sha1 over names + each embedding file's content hash) — this hash replaces `vocab_hash(scene_vocab_list(cfg))` in the ONNX stem (§10.2/10.3). Atomic JSON save + .bak like PlacesStore; `version` counter; thread-safe lock never held during IO. Per-entry conf overrides `scene_conf` in decode (decode gets a per-class conf array).
- Validation: names 1-40 chars, max `vocab_max` (64) active classes, visual box at least `vp_min_box_px` (16) px on the still and inside it.

### 19.3 Embedding + rebuild pipeline (faceengine/scene/embed.py, faceengine/scene/rebuild.py)
- `python -m faceengine.scene.embed text --model M --terms "a,b" --out DIR` and `... visual --model M --image still.jpg --box x1,y1,x2,y2 (pixels) --out file.npy`: subprocess CLIs (torch on CPU by default, `--device cuda` optional via `vocab_embed_device`, default "cpu" to protect the 4 GB card). Exit codes like §10.2 (3 = clip missing).
- export.py gains `--embeddings NPZ` (names + embeddings arrays; uses `set_classes(names, emb)` so no text model) and `--stem` so the stem carries `active_hash()`.
- `VocabRebuilder` (thread "vocab", in rebuild.py): watches `VocabStore.version`; debounces `vocab_rebuild_debounce_s` (3 s); computes missing embeddings (subprocess), writes the NPZ, runs the export subprocess at below-normal process priority (Windows `BELOW_NORMAL_PRIORITY_CLASS`), one build at a time, newest request wins (a request arriving mid-build queues exactly one follow-up). On success it signals `SceneWorker.reload()`; on failure it emits `scene_vocab_failed` with the stderr tail, keeps the old detector.
- Device for a freshly built vocabulary: OpenVINO iGPU (`ov:GPU.0`, compiles in seconds) unless a TRT engine for that stem exists; TRT is built only by `setup_models.py` or an explicit "Optimize for GPU" button that runs the export with `--build-trt` (warns it takes minutes and briefly uses VRAM). So: toggling = seconds-to-a-minute rebuild, runs at the governed scene rate (the user explicitly accepted slower).
- SceneWorker (§10.4) gains `reload()`: builds the new SceneDetector off-thread, swaps atomically, emits `scene_vocab_changed {names, device, build_s}`; the old one keeps running until the swap. `state` adds "rebuilding" (with progress text) for the UI.
- Visual-prompt classes may run at a separate slower cadence if the governor needs it: not required — they are part of the same pass.
- `object_appeared` / `object_gone` events fire for entries with `events: true` (union with `scene_event_classes`), payload includes `entry_id`, `name`, `kind`, nearest person (`near_person` key/label if the object box centre is within 0.6 body-heights of a view's hands/torso) — so a rule like "Sam's mug appeared near Alex" is possible.

### 19.4 GUI: Objects page (WP9) — fits 1280x752
- Sidebar entry `{ t: "Objects", i: "cube" }`, PageHost index 5. Icons.qml adds `cube`.
- Layout like PlacesPage: stage (fillWidth) + 290 px side panel.
  - Stage: frozen still (`image://places/still` reuse, "Capture view" button) with live scene detections drawn over it (boxes + label + conf, from `svc.sceneObjects`). **Drag a rectangle** on the stage → a small inline popup (MacField name with autocomplete of existing visual entries, "Track" / "Cancel"). "Track" calls `svc.addVisualPrompt(name, x1,y1,x2,y2 normalised)`. Minimum drag 16 px; Esc cancels. Clicking an existing detection box offers "Track more like this" (pre-fills the box).
  - Side panel (Flickable): status pill ("12 things · iGPU · 1.0 Hz" / "Updating… 20 s" spinner / "Needs setup" with copyable command); **Common things**: switch rows for the built-in catalog (enabled ones first; required ones disabled with reason); **Custom words**: MacField "Add something to look for…" + Add button, list rows (name, events bell toggle, delete); **Your objects** (visual): 44 px rows with crop thumbnail (`image://vocab/<id>`), name, example count ("3 examples"), events toggle, delete.
- LivePage: optional `ObjectOverlay` (read-only, thin boxes + name pill, `show_objects` setting, default on) BEFORE PersonBox Repeater; plus a "Track object…" VideoBar/header action that navigates to Objects and captures a still.
- ServicesBridge additions: `vocab` model (list of entry dicts), `sceneObjects` (latest detections normalised), `vocabState`, slots `setVocabEnabled(id,on)`, `setVocabEvents(id,on)`, `addVocabText(name)`, `addVisualPrompt(name,x1,y1,x2,y2)`, `removeVocab(id)`, `optimizeScene()`; image provider `vocab` for crops. Slots never block the UI thread (work on a worker; results via the 400 ms timer).
- Settings "Events & service" group gains "Show objects on Live" (`show_objects`).
- HTTP (WP8): `GET /api/vocab` (read-only list + state) and objects drawn in the annotated MJPEG when `show_objects`.

### 19.5 Config additions (WP0)
`vocab_path = data/vocab/vocab.json`, `scene_vocab_on`, `vocab_max = 64`, `vocab_cache_keep = 4` (amended: old vocabulary exports kept on disk), `vocab_rebuild_debounce_s = 3.0`, `vocab_embed_device = "cpu"`, `vp_min_box_px = 16`, `show_objects = True`, `object_near_person = 0.6`. `scene_vocab` default becomes the longer catalog above. `scene_vocab_list(cfg)` in types.py is kept for setup-time catalog precompute; the runtime active set comes from VocabStore.

### 19.6 Tests (CPU, synthetic) — tests/test_vocab.py
VocabStore round-trip/.bak/validation/dedupe/required-classes forced on; active order + hash stability (same set → same hash; enabling a class or adding an example changes it); mean-embedding normalisation; VocabRebuilder with an injected fake embedder/exporter: debounce collapses 5 rapid toggles into one build, mid-build request yields exactly one follow-up, failure keeps old detector + emits scene_vocab_failed; SceneWorker.reload hot-swap with fake detector factory (no gap in `latest`); per-class conf in decode; object events with near_person. A manual acceptance: real embed of one text term and one visual box on a test image, export, detect the same object on a shifted copy of the image.

### 19.7 Work package changes
- WP0 adds the §19.5 config keys and the vocab event types (`scene_vocab_changed`, `scene_vocab_failed`, object_appeared/gone payload fields).
- **New WP11 (Wave 1): Vocabulary.** Owns faceengine/scene/vocab.py, faceengine/scene/embed.py, faceengine/scene/rebuild.py, tests/test_vocab.py.
- WP4 additionally: export.py `--embeddings/--stem`, detector loads by `VocabStore.active_hash()` + per-class conf, worker `reload()`/"rebuilding" state/object events with near_person, setup_models clip install + catalog precompute. WP4 imports vocab.py (WP11) by interface only — WP0 defines a `VocabSource` Protocol in scene/types.py (`active()`, `active_hash()`, `version`, `conf_for(name)`) so WP4 and WP11 build in parallel.
- WP8: `/api/vocab`, objects in annotated MJPEG; Services wires VocabStore + VocabRebuilder.
- WP9: ObjectsPage.qml, ObjectOverlay.qml, Track-object action, bridge additions above.

# Face Engine

Real-time person + face detection, tracking and recognition with identity continuity. Built and tuned on
a Core Ultra 7 165H laptop (Intel AI Boost NPU, Intel iGPU, RTX A500 4 GB), but it sizes itself to
whatever camera is attached: laptop webcam, USB camera, or a network stream.

**Quick start (Windows):** `git clone https://github.com/Ephemerill/Face_engine.git`, then double-click
`FaceEngine.exe`. On the first start it offers a one-time setup (`setup.bat`, 10-30 min, several GB)
that installs Python and every package into the folder and downloads the models. Nothing has to be
preinstalled. It picks the build for the hardware: with an NVIDIA GPU (RTX 50 series included),
CUDA 12.8 + TensorRT; without one, OpenVINO on the Intel NPU / iGPU / CPU. Intel NPU/iGPU offload is
used on either build when present.

If Windows says it "cannot access the specified device, path, or file" when you open the exe, the PC's
policy (common on managed university / company machines) blocks unsigned programs: double-click
`start.bat` instead, which does the same thing.

**Double-click `FaceEngine.exe`** to open the app. It's a small native launcher that runs this folder's
`.venv` on `app.py`, so keep it in the project folder (a desktop shortcut to it is fine). Only one
instance can run, and if the engine exits with an error the launcher shows the end of the log
(`data/faceengine.log`). Rebuild it with `launcher/build.bat`.

```
python app.py                      # desktop app (Qt Quick, macOS-style)
python run.py                      # classic OpenCV window / --no-display for headless
python manage.py list              # gallery management from the command line
```

## The app

* **Live**: video with animated boxes; each name sits on the person's face, and labels move apart when
  people are close. The *In view* panel shows who's present and each stage's latency and accelerator.
  Click an unknown person to name them, a known person to open their profile.
* **Video** (*Import video…* on the Live page or in Settings, or drop a file on the window): plays a
  recording as if it were the camera, in real time, with the same boxes and names. Everything works as
  live: people it knows are recognised (and their profiles keep improving), faces of people it doesn't
  know are grouped into *Unknown people*, and you can click someone in the video to name them (the video
  holds while you type). Play / pause (Space), skip 5 s (Left / Right) and a scrubber; playback holds while
  you drag, and the frames shown while scrubbing are not analysed. A frame size the detectors haven't
  seen before (a vertical phone video, say) is set up first - once per size, a few minutes - and the video
  starts on its first frame when that's done. At the end it says who it recognised and how many new
  people it added. *Back to camera* returns to the live source; a video is never made the startup source.
* **People**: everyone you've named, with a ring showing how complete their recognition profile is.
* **Unknown**: works like Google Photos. Faces of people the engine doesn't know are grouped
  automatically. Add a name (or pick an existing person to merge into), answer *Same person?*
  suggestions, or hide a group.
* **Profile sheet**: head-pose coverage, what the photo judge kept and threw out (and why), every stored
  photo, rename / merge / delete, and **Complete profile**.
* **Complete profile** (guided setup, like enrolling Face ID): the app asks you to look straight, left,
  right, up, down and the corners, shows where your head is pointing, and captures each angle only when
  the photo passes the full quality check and matches the profile. If several people are in view, click
  yourself. It ends by itself when every angle is covered.
* **Settings**: camera picker (local cameras or an `rtsp://` / `http://` stream URL), long-range mode,
  strictness, learning and grouping switches, photo-quality audit, mirror, overlays, hardware placement.

The UI renders on the Intel iGPU, so the RTX and NPU stay dedicated to inference. It is vector-drawn
(sharp at any size or DPI) and follows the system light/dark mode.

## Any camera

Nothing is tied to the laptop webcam:

* The capture mode is negotiated (1920x1080 is requested; a camera that can't do it gives its nearest
  mode). *Long-range mode* in Settings requests 2560x1440 instead: faces are a third bigger at distance,
  for roughly two thirds of the frame rate on this laptop.
* Detector input shapes follow the camera's resolution and aspect ratio (16:9, 4:3, ...); a TensorRT
  engine per shape is built on first use and cached.
* Photo-quality gates are **relative to the camera**: each camera gets a profile of what a good frame
  from it looks like, so a soft 720p webcam can still build profiles (from its best frames) while a sharp
  camera is held to a higher standard. Hard floors stop junk on any camera.
* Recognition thresholds do not need retuning per camera (measured below: with good stored photos, the
  impostor ceiling does not rise as the live image gets smaller, noisier or softer).
* Sources: a camera index, a video file, or a network stream (low-latency RTSP options, auto-reconnect).
  A video file's clock stands still while it is paused, so to the engine a pause is time that didn't
  happen (nobody "leaves"); a seek is a cut. Identity memory (who just left, recognised by clothing) is kept
  per scene: the room around the camera is one, each video another, so nobody in a video can inherit a
  name - or face photos - from someone seen on the camera.
  `--source "0|sim=640x360,noise=6,blur=1.2,jpeg=40"` emulates a poor camera for testing.

The engine (`faceengine/engine.py`) has no UI dependencies: it takes frames from a source and publishes
results (boxes, names, confidence) per frame. The planned next step - a remote stream in, results out to
a web page for a phone - is another front end on that same interface.

## Measured accuracy

All numbers were produced on this machine by the scripts in `tools/`.

**Face detection** (`tools/eval_widerface.py`, official WIDER FACE protocol, easy / medium / hard AP):

| Detector, input | easy | medium | hard |
|---|---|---|---|
| SCRFD-10G, 640 (the old setup) | 95.1 | 93.7 | 82.3 |
| SCRFD-10G, 960 | 94.1 | 93.5 | 88.4 |
| SCRFD-34G, 960 | 94.9 | 94.4 | 89.9 |

A larger input finds small faces and loses big ones, so no single size is right. The engine therefore
looks more than once (see *Detection*), which keeps each face at the size the detector handles best.

**Distance** (`tools/eval_distance.py`: real footage shrunk so faces are as small as at that distance on
a 1080p camera, plus sensor noise; 258 faces). In long-range mode (1440p) each row is reached about a
third farther away.

| Face width (1080p) | Distance | Found before (single 640 pass) | Found now |
|---|---|---|---|
| as filmed (90-600 px) | close | 99.6% | 99.2% |
| 54 px | ~12 ft | 87.2% | 94.9% |
| 43 px | ~15 ft | 80.5% | 92.6% |
| 32 px | ~20 ft | 56.4% | 91.4% |
| 26 px | ~25 ft | 40.1% | 88.3% |

The faces still missed at distance are mostly side-on profiles; those people keep their name through
tracking (below).

**Recognition** (`tools/eval_lfw.py`, full pipeline on LFW, 6000 pairs, 10-fold): AdaFace 99.68%,
ArcFace 99.70%, fused 99.70%. The highest impostor score is 0.264; the accept threshold is 0.36.

**Recognition of small / poor faces** (`tools/eval_lowres.py`: LFW with the live image shrunk, noised
and JPEG-compressed, the stored photo clean - the real situation):

| Live face width | Correctly accepted at 0.36 | Falsely accepted | Highest impostor score |
|---|---|---|---|
| 49 px | 99.0% | 0.00% | 0.27 |
| 32 px | 95.7% | 0.00% | 0.26 |
| 24 px | 76.5% | 0.00% | 0.28 |
| 19 px | 40.2% | 0.00% | 0.18 |

So a small face is *safe* to recognise - it just matches less often, and the track's accumulated
evidence makes up for single misses. This is why recognition is attempted on every face of 20 px or
more with a usable pose, while **learning** from a face needs a far better photo. (Both sides degraded
is different: two 14 px faces can look alike, 1.5% false accepts - which is why tiny faces are never
stored or grouped.)

**Close contact** (`tools/eval_video.py`, stock hug footage, people enrolled first): on the two-person
clips, no name switches, no names dropped, no phantom people. `tests/test_contact.py` holds the
scenarios that used to fail (body tracks breaking or exchanging ids in a hug, a face attributed to the
other body, a squashed face reading as nobody).

## Detection

| Look | Model | Purpose |
|---|---|---|
| Bodies + 17 keypoints | **YOLO26l-pose** (Settings -> Body detector: m / l / x), end-to-end (NMS-free) head, camera-shaped input (640x384 for 16:9), BoT-SORT | people, head position |
| Whole frame, 960 long side | SCRFD-10G | every face, including people the body detector missed |
| Whole frame, 384 long side | SCRFD-10G | very close faces (too big for the detector at full size) |
| Each tracked head, magnified to 256x256 | SCRFD-34G | far faces at the detector's best scale, accurate landmarks |

The magnified look is skipped for a head the whole-frame pass already found at a good size, and at most
three heads are magnified per frame (in a crowd they take turns), so the frame time stays flat. YOLO26 is
exported with `nms=False`: that is what selects its NMS-free head in this Ultralytics version - the
default export silently uses classical NMS, which merges two overlapping people into one box. It runs on
a direct TensorRT path (`faceengine/persons.py`) rather than through the Ultralytics predictor: same
detections (boxes agree at 0.99 IoU), 12 ms instead of 19 ms per frame; the Ultralytics runtime remains
as the fallback.

Why not YOLO26 for faces: there is no official YOLO26 face model, the community ones score below
SCRFD-34G on WIDER FACE hard, and recognition accuracy depends on precise 5-point landmarks, which SCRFD
produces natively.

## Models and placement

| Stage | Model | Device | Latency |
|---|---|---|---|
| Person detection + keypoints + tracking | YOLO26l-pose at 640x384, BoT-SORT | RTX, TensorRT FP16 (+ CPU) | ~14 ms (m: 11, x: 23) |
| Face detection, whole frame | SCRFD-10G at 960x544 + 384x224 | RTX, TensorRT FP16 | ~14 ms for both, parallel to YOLO |
| Face detection, per head | SCRFD-34G at 256x256 | RTX, TensorRT FP16 | ~7 ms per head |
| Face recognition #1 | AdaFace IR-101, WebFace12M (+ flip) | RTX, TensorRT FP16 | ~5 ms / face |
| Face recognition #2 (fused) | ArcFace R100, Glint360K | **NPU** (OpenVINO) | ~34 ms / face, in parallel |
| Body re-identification | OSNet-AIN x1.0 | **Intel iGPU** (OpenVINO) | ~22 ms |
| Photo quality | eDifFIQA(L) + OFIQ occlusion segmentation | **NPU** | per template candidate |
| Photo quality | BiSeNet face parser + crowd check | CPU, 2 threads | only for photos that got that far |

End to end the pipeline runs at the camera's 30 fps at 1080p (about 25-30 ms per frame with one or two
people in view, measured while another GPU application was open). The iGPU and the NPU were both tried
for face detection and are far too slow for it (150 ms and 630 ms per frame), so the iGPU gets the
light, low-rate re-id job and the UI, and the NPU the second recogniser and the photo-quality models. FP16 TensorRT engines match FP32 within cosine 0.9998.

## Identity continuity and close contact

* Faces are followed frame to frame as **face tracks**; a face track is the identity anchor. Whatever
  body box a face is attached to carries that face's name - so when the body tracker fragments or
  exchanges ids (which it does when people hug), names stay with the right faces.
* Faces are matched to bodies one-to-one (optimal assignment on how well the pose's head keypoints fit
  the face landmarks), with hysteresis: a face changes body only on clear or sustained evidence.
* A name **sticks to the body** while the face is hidden (turned away, occluded, too far) and is dropped
  only on consistent contradicting face evidence.
* While people overlap, names are frozen: nothing is dropped, and when a recognised face turns up on the
  "wrong" body the names are moved or exchanged in one step instead of both being thrown away.
* Nothing is **learned** from a face that could be someone else's (heads together, another face in the
  crop, ambiguous attachment). People merely sitting shoulder to shoulder are learned normally.
* When a track ends, the person goes to **memory** (15 min) with body features; a new track that matches
  inherits the identity even with no face visible, and face evidence later confirms or overrides it.
* An identity is held by one visible subject at a time.

## Learning and photo quality

Every candidate photo is judged before it can become part of a profile
(`faceengine/quality.py`, `learning.py`), cheapest checks first:

* at capture: face partly outside the frame, a hand over it (from wrist/elbow keypoints), another face
  in the crop, motion;
* on the aligned photo: streaks/blur/exposure, occlusion (segmentation), recognition utility
  (eDifFIQA), closed eyes and a second face (parser / crowd check);
* against the person: both recognisers must independently match, and thresholds adapt to that person's
  normal appearance (beard, glasses, narrow eyes) and to the camera.

Kept photos fill 9 head-pose cells (frontal 8, sides 5, corners 3). A full cell only accepts a clearly
better photo, so gathering stops once a profile is complete. `Settings -> Check stored photos` re-judges
everything already stored with the current checks.

**Grouping unknown faces** (`faceengine/clustering.py`): good photos of unidentified people are pooled
per continuous track, tracks that clearly match an existing person join them, the rest are clustered;
a group with enough clean photos becomes an *unnamed person*. Two people seen at the same moment can
never be merged. A group that half-matches someone already known (and was never seen beside them) is
usually that person badly seen, so it must gather much more evidence before it becomes a person of its
own - that prevents phantom duplicates.

## Threads

camera -> detect (YOLO, in parallel with the whole-frame face passes; then head crops, alignment,
association, identity update) -> recognition worker (AdaFace on RTX, ArcFace on NPU) and re-id worker
(iGPU) -> UI on the main thread. A curator thread vets template candidates and a clusterer thread groups
unknown faces. Every stage drops stale work instead of queueing it, one bad frame or result never stops
a thread, and results from a previous camera are discarded when the source changes.

## Events, places, objects and behaviours

On top of the recognition pipeline sits an event layer (design: `docs/EXTENSIONS_SPEC.md`). It reads each
published result at up to `events_hz` (10 Hz) on its own thread and never slows the camera loop: with it on, the
pipeline frame time measured the same as with it off (21.0 vs 21.1 ms at 30 fps on this laptop).

**Events and sinks.** Each event has a run id, a sequence number, the source and wall time, a subject (`id:3` or
`anon:7`) and typed fields. Examples are `person_entered_view` / `person_left_view`, `unknown_appeared`,
`identity_changed`, `zone_entered` / `zone_left` / `zone_dwell`, `door_crossed`, `object_appeared` /
`object_gone`, `behaviour_started` / `behaviour_ended`, `state_changed`, `rule_fired` and `daily_summary`.
They go to these sinks:
* `jsonl`: daily files in `data/events/events-YYYY-MM-DD.jsonl`, rotated at `events_max_mb` and kept for
  `events_keep_days`.
* `store`: SQLite in `data/events.db`, used for stats.
* `ring`: the last 1000 events, used for the GUI and SSE.
* `stdout`: with `--events-stdout`.

Turn the whole layer off with `--set events_enable=false`.

**Service mode and the web viewer.**
```
python run.py --serve                 # headless + web viewer on http://127.0.0.1:8765
python run.py --serve --duration 60   # stop after a minute (exit 0)
python run.py --supervise --serve     # restarted on crashes and hangs (heartbeat file)
```
The viewer is read-only. It shows the live annotated MJPEG, the event feed, a health pill, today's leaderboards
and the detected objects. Its endpoints:
* `/healthz` returns 200, or 503 when failed.
* `/api/health`, `/api/events`, `/api/stats`, `/api/places` and `/api/vocab`.
* `/events` is a Server-Sent Events stream that supports `Last-Event-ID`.
* `/snapshot.jpg` and `/stream.mjpg`.

The viewer binds to loopback only. For a non-loopback `http_host` you must set `http_token` (or
`FACEENGINE_HTTP_TOKEN`), and every request must then carry it. If health stays failed for `watchdog_s`, the
process exits with code 3, so a supervisor restarts it.

**Camera credentials.** Write a stream source as `rtsp://${CAM_USER}:${CAM_PASS}@192.168.1.20/stream1` and put
the values in environment variables or `data/secrets.env`. A URL with literal credentials is never saved, and
logs, events and the UI only show `rtsp://***@...`.

**Places (doors and zones).** You set them on the app's *Places* page:
* Draw a zone, such as couch, bed, desk or fridge.
* Draw a door line with an inside side.
* Accept a suggestion: the object detector proposes doors, fridges, couches and beds.

Places are stored per camera in `data/places/`, in the reference view's coordinates. When the camera is
bumped, they are re-aligned by feature matching. Zones emit enter, leave and dwell events. A door emits
`door_crossed` with a direction of `in` or `out`, and also fires when a person appears in it or vanishes
into it.

**Objects.** An open-vocabulary detector (YOLOE-26) runs at 1 Hz with people in view (0.2 Hz when the room is
empty). A governor slows it down if the pipeline feels it. You control it on the *Objects* page:
* **Object detection** on/off (`scene_enable`), and **How often**: a slider from every 5 s to 5× a second
  (`scene_hz`; the empty-room rate never exceeds it). Changes apply at once.
* **Keep video smooth** (`scene_governor`, on by default): the governor slows detection when it raises the
  pipeline frame time by more than `scene_budget_ms` (2 ms), and the card says when it has. Off forces the
  chosen rate even if the video stutters.
* **Common things**: switches for the built-in catalog (door, cell phone, cup, laptop, tv, ...). Classes
  that places or behaviours need stay on, with the reason shown.
* **Custom words**: type anything to look for ("pizza box"). This needs the `clip` package, which
  `setup_models.py` installs.
* **Drag a box**: the picture is live; press and drag over an object (that frame freezes for the drag) and
  name it ("Sam's mug"). The object becomes its own class. Add more boxes under the same name to strengthen it.

Each change rebuilds the detector in the background, which takes seconds to a minute. The old detector keeps
running until the new one swaps in. Rebuilding embeds the new entries and exports a new ONNX. Turn on the
bell on an entry for `object_appeared` / `object_gone` events, which name the nearest person. *Optimize for
GPU* builds a TensorRT engine for the current list (minutes).

**Behaviours.** These are built in:
* `phone_use`
* `posture` (sitting, standing, lying)
* `lying_down`
* `asleep`
* `holding_object`

Select them with `--set behaviours=all,-asleep`. Their tunables are `phone_min_s`, `posture_hold_s` and so on,
in `config.py`.

**Rules.** Copy `docs/rules.example.yaml` to `data/rules.yaml`. A rule has three parts:
* `when`: an event type, plus optional person, place, object, duration, time-of-day and weekday conditions.
* Options: `for` (still ongoing after N minutes), `cooldown` and `quiet_hours`.
* `actions`: notifications with templated messages, such as `{name}`, `{duration_min}` or
  `{today_phone_minutes}`.

The file is reloaded while the engine runs. `notify_dry_run` is on by default, so every notification is only
logged. Notifier secrets go in `${ENV}` placeholders.

**Stats.** Daily metrics and leaderboards are computed from `data/events.db`. The metrics are
`phone_minutes`, `couch_hours`, `sleep_hours`, `fridge_visits`, `homecomings` and `seen_minutes`. They appear
on the Events page and in the web viewer, and on the command line:
```
python -m faceengine.events.stats --day 2026-11-24
python -m faceengine.events.stats --metric phone_minutes --days 7
python tools/replay_events.py clip.mp4      # run a recording through the event layer offline
```

**Adding a prank plugin.** Drop a `.py` file in `plugins/`. It loads at start-up, and it is active at once
because `behaviours` defaults to `all`:
```python
from faceengine.behaviours import EpisodeBehaviour, behaviour

@behaviour("fridge_raid")
class FridgeRaid(EpisodeBehaviour):
    defaults = dict(min_s=20.0, gap_s=5.0, after_hour=23)

    def score(self, p, ctx):                  # 0..1 per person per step; None = can't tell
        return 1.0 if "fridge" in p.zone_kinds and ctx.hour >= self.p.after_hour else 0.0
```
A plugin like this emits `behaviour_started` / `behaviour_ended` with `what: fridge_raid`, and a rule can turn
that into a message:
```yaml
- name: fridge_raid_alert
  when: {type: behaviour_started, what: fridge_raid}
  actions: [{notify: [log], message: "{name} is raiding the fridge at {time}"}]
```
Tune it without editing the file with `--set "plugin_opts=fridge_raid.min_s=30"`. A plugin that keeps
raising is disabled on its own, and the others keep running. See `plugins/README.md` for the state and custom
kinds, the per-person context and object needs, and `plugins/example_fridge_raid.py` for the full example.

## Configuration

Every tunable is in `faceengine/config.py`. Override with `--set key=value` or `--config file.yaml`,
e.g. `--set yolo_model=yolo26l-pose` (run `python setup_models.py --yolo yolo26l-pose` first),
`--set face_det_size=1280`, `--set use_arcface=false` to free the NPU, `--set tracker_gmc=sparseOptFlow`
for a moving camera, `--set mirror=false`.

## Tests and tools

```
python tests/test_identity.py     # grouping, re-id, id switches, strangers, judge saturation
python tests/test_contact.py      # hugs: track breaks, id exchanges, wrong-body faces, phantoms
python tests/test_phantom.py      # weak matches to known people must not become new people
python tests/test_video.py        # video playback (pause/seek/end/clock), per-scene identity memory
```
The event layer has its own tests:
* events and contracts: `test_contracts.py`, `test_bus.py`, `test_presence.py`, `test_rules.py` and
  `test_stats.py`;
* places and objects: `test_places.py`, `test_align.py`, `test_scene.py` and `test_vocab.py`;
* behaviours: `test_behaviours.py`;
* service mode and the GUI bridge: `test_service.py`, `test_http.py`, `test_camera_health.py`,
  `test_gui_services.py` and `test_tools_events.py`.

(CPU only, synthetic embeddings.) Accuracy tools: `eval_widerface.py`, `eval_distance.py`, `eval_lfw.py`,
`eval_lowres.py`, `eval_video.py`, `eval_quality.py`.

## Setup from scratch

`setup.bat` (or `FaceEngine.exe` on first start) does all of this. By hand:
```
uv venv .venv --python 3.12
rem NVIDIA GPU:
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements-nvidia.txt
rem no NVIDIA GPU (OpenVINO on Intel NPU / iGPU / CPU):
uv pip install --python .venv\Scripts\python.exe torch torchvision
uv pip install --python .venv\Scripts\python.exe -r requirements-cpu.txt

.venv\Scripts\python setup_models.py
```
`setup_models.py` downloads the models (pinned by hash where they were vetted) and exports them.
TensorRT engines are built on first use and cached in `models/_cache` (a few minutes, once).
Data: `data/faces.db` (SQLite: identities, templates with embeddings + aligned face photos).

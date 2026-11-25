"""All tunables in one place. Override any field from the CLI (`--set key=value`) or a YAML file."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


@dataclass
class Config:
    # ---------------- input ----------------
    source: str = "0"                 # camera index, video file, or RTSP/HTTP URL
    cam_width: int = 1920              # requested mode; a camera that can't do it falls back to its nearest
    cam_height: int = 1080
    long_range: bool = False           # request 2560x1440 instead: faces ~1/3 bigger at distance, ~1/3 fewer fps
    cam_fps: int = 30
    mirror: bool = True               # flip webcam horizontally (selfie view); ignored for files/streams

    # ---------------- devices (comma list = fallback order) ----------------
    dev_person: str = "trt:0,ort:cuda"         # direct YOLO path; anything else uses the Ultralytics runtime
    dev_face_det: str = "trt:0,ort:cuda,ov:CPU"
    dev_adaface: str = "trt:0,ort:cuda,ov:NPU,ov:CPU"
    dev_arcface: str = "ov:NPU,trt:0,ort:cuda,ov:CPU"
    dev_reid: str = "ov:GPU.0,ov:NPU,trt:0,ov:CPU"

    # ---------------- person detection / tracking (YOLO26-pose) ----------------
    yolo_model: str = "yolo26l-pose"   # Settings -> Body detector: yolo26m (Fast) | yolo26l (Accurate) | yolo26x (Max)
    yolo_imgsz: int = 640              # long side; the short side follows the camera's aspect
    yolo_native: bool = True           # direct TensorRT path (persons.py); False = Ultralytics predictor
    person_conf: float = 0.30
    tracker_buffer: int = 75           # frames a lost track is kept alive by the tracker
    tracker_gmc: str = "none"          # camera-motion compensation: none | sparseOptFlow (moving cam)

    # ---------------- face detection (SCRFD) ----------------
    face_det_model: str = "scrfd_10g"   # pass 1 (whole frame): models/<name>.onnx
    face_crop_model: str = "scrfd_34g"  # pass 2 (magnified heads)
    face_det_size: int = 960           # detector input long side; the short side follows the camera's aspect
    face_det_coarse: int = 384         # second, low-res whole-frame look for very close (huge) faces; 0 = off
    face_conf: float = 0.50
    face_crop_size: int = 256          # pass 2: each person's head region is resized to this for the detector
    face_crop_zoom: float = 3.0        # head region = this many face-widths (the face lands at ~size/zoom px)
    face_crop_conf: float = 0.35       # a face inside a tracked person's head region needs less evidence
    face_crop_max: int = 3             # max magnified looks per frame; with more people they take turns
    face_crop_min_head: float = 10.0   # px: heads smaller than this are not worth magnifying
    min_face_px: int = 20              # faces narrower than this (source pixels) are ignored

    # ---------------- recognition ----------------
    use_arcface: bool = True           # fuse AdaFace + ArcFace scores (more accurate, uses NPU)
    flip_tta: bool = True              # horizontal flip test-time augmentation for AdaFace (cheap on GPU)
    recog_interval_unknown: float = 0.12   # s between recognitions for an unidentified subject
    recog_interval_known: float = 0.6      # s between re-verifications of an identified subject
    q_min_recog: float = 0.22          # min Face.recog_q (pose, light, minimum size) to attempt recognition
    q_min_template: float = 0.55       # min quality for a sample to become a gallery template

    t_accept: float = 0.36             # track-template score to accept an identity
    t_strong: float = 0.48             # single-sample score accepted immediately
    t_margin: float = 0.06             # best minus second-best identity margin
    t_keep: float = 0.22               # hysteresis: keep identity while recent score stays above
    t_reject: float = 0.12             # drop identity if recent score falls below (with enough samples)
    t_switch_margin: float = 0.10      # switch identity only if new one beats current by this much
    # ---------------- continuous learning (see learning.py) ----------------
    learn_known: bool = True           # keep improving profiles of recognised people
    t_harvest: float = 0.45            # min track confidence before a known person's samples are judged
    template_diversity: float = 0.88   # samples more similar than this to a stored one are redundant
    max_templates: int = 40            # per identity (pose-cell capacities sum to 40)
    harvest_interval: float = 0.75     # s between judged samples per identity
    enroll_templates: int = 8          # templates taken when a person is named from the live view

    # ---------------- template quality checks (see quality.py; calibrated on labelled real chips) ----------------
    dev_quality_npu: str = "ov:NPU,ov:CPU"   # occlusion segmentation + eDifFIQA utility (template candidates)
    dev_quality_cpu: str = "ov:CPU"          # face parser + crowd detector (only chips that passed so far)
    quality_cpu_threads: int = 2             # leave the other cores to the live pipeline
    qc_out_of_frame: float = 0.02      # capture: max fraction of the face region outside the camera frame
    qc_hand: float = 0.05              # capture: max fraction of the face box covered by hand discs
    qc_intrusion: float = 0.02         # capture: max fraction of the chip covered by another face
    qc_motion: float = 0.12            # capture: max eye-midpoint speed (inter-ocular distances / frame)
    qc_occlusion: float = 0.13         # chip: max occluded fraction of the face below the eyes (OFIQ seg)
    qc_occlusion_margin: float = 0.12  # per person: occluded if above their own clean level (p25) + margin
    qc_eyes_reliable: float = 0.08     # per person: eye check only if their eyes normally read >= this (p25)
    qc_eyes_rel: float = 0.30          # per person: eyes closed if below 30% of their open-eye level (p75)
    qc_fiqa_floor: float = 0.40        # never accept below this, whatever the camera
    qc_sharp_floor: float = 0.45
    q_template_floor: float = 0.30     # adaptive floor for the geometric gate on low-grade cameras
    q_pool_floor: float = 0.25
    qc_fiqa_min: float = 0.58          # chip: min eDifFIQA(L) utility (all labelled good chips >= 0.618)
    upgrade_dup: float = 0.06          # utility gain needed to replace a near-duplicate view
    upgrade_cell: float = 0.03         # utility gain needed to replace the weakest view of a full pose cell
    guide_min_score: float = 0.28      # guided setup: min match to the profile (above the 0.264 impostor max)
    debug_curation_dir: str = ""       # if set, every template decision is saved there as <time>_<verdict>.jpg
    audit_version: int = 0             # stored templates audited with this judge version (auto-run on bump)
    qc_mouth_vis: float = 0.05         # chip: min visible mouth/lips in the mouth region
    qc_nose_vis: float = 0.50
    qc_eyes_vis: float = 0.05          # chip: min visible eye area (closed eyes / looking down)
    qc_crowd: float = 0.40             # chip: max score of a second face inside the chip
    qc_aniso: float = 0.56             # chip: max gradient anisotropy (directional motion blur)
    qc_sharp_min: float = 0.85         # chip: min regional sharpness (half-smeared frames)
    qc_luma_min: float = 45.0
    qc_luma_max: float = 215.0
    qc_contrast_min: float = 12.0

    # ---------------- unknown-face grouping (see clustering.py) ----------------
    group_unknowns: bool = True        # pool unknown faces and cluster them into unnamed people
    q_pool: float = 0.45               # min quality for an unknown face to enter the pool
    pool_interval: float = 0.25        # s between pooled samples per subject
    cluster_interval: float = 3.0      # s between clustering passes (background, CPU-light)
    tracklet_outlier: float = 0.35     # pool frames less similar than this to their own tracklet are dropped
    cluster_assign: float = 0.40       # tracklet joins an existing person above this (LFW impostor max 0.264)
    cluster_merge: float = 0.40        # agglomerative merge threshold between groups
    cluster_min_samples: int = 6       # good faces needed before a group becomes an unnamed person
    cluster_min_span: float = 1.0      # seconds those faces must span
    cluster_init_templates: int = 12
    cluster_automerge: float = 0.50    # unnamed people this similar are merged automatically
    suggest_min: float = 0.30          # borderline pairs above this are offered as "same person?"
    phantom_guard: float = 0.30        # a group this close to a known person (never seen beside them) is
    phantom_samples: int = 18          # probably that person on a bad day: it needs this many good faces
    phantom_clean: int = 6             # ... this many fully vetted photos
    phantom_span: float = 20.0         # ... over this many seconds before it becomes a person of its own
    pool_days: float = 14.0
    pool_cap: int = 5000

    # ---------------- close contact (hugs, people crossing) ----------------
    face_track_age: float = 0.6        # s a face track survives without a detection
    relink_window: float = 1.5         # s after a body track vanishes in which a new one nearby continues it
    relink_frames: int = 3             # frames a face must prefer another visible body before it moves
    relink_frames_contact: int = 6     # ... while the two people overlap
    relink_decisive: float = 0.5       # fit advantage at which a face moves to another body immediately
    contact_iou: float = 0.20          # body-box overlap that counts as contact
    contact_cooldown: float = 1.0      # s after contact during which nothing is learned, pooled or dropped
    recog_interval_contact: float = 0.25   # s between recognitions of known people while in contact
    swap_samples: int = 2              # consecutive samples reading as the other person before names swap

    # ---------------- body re-id / continuity ----------------
    use_reid: bool = True
    reid_interval: float = 0.4         # s between body embeddings per subject
    t_body: float = 0.70               # OSNet cosine to re-attach a lost identity
    t_body_margin: float = 0.06
    subject_grace: float = 2.0         # s an unseen subject stays "active" (track may resume)
    memory_seconds: float = 900.0      # how long departed people are remembered for re-id
    proximity_bonus: float = 0.12      # added to body score when reappearing near last position

    # ---------------- storage / ui ----------------
    db_path: str = str(ROOT / "data" / "faces.db")
    display: bool = True
    display_width: int = 1280
    draw_skeleton: bool = False
    log_level: str = "INFO"
    strictness: str = "balanced"       # relaxed | balanced | strict  (sets t_accept / t_strong)
    show_faces: bool = True            # GUI: draw face boxes inside person boxes
    show_unknown: bool = True          # GUI: draw boxes for unidentified people

    # ================================================================== extensions (docs/EXTENSIONS_SPEC.md §12)
    # Scalars only; lists are comma strings read with `cfg.list(key)`.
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
    # the built-in catalog (Objects page "Common things"); what is detected is VocabStore.active() (§19.2)
    scene_vocab: str = ("door,cell phone,cup,bottle,wine glass,couch,bed,chair,laptop,keyboard,mouse,remote,tv,"
                        "book,bowl,refrigerator,microwave,dining table,backpack,handbag,umbrella,pizza,banana,"
                        "potted plant,clock,cat,dog,game controller,headphones,guitar")
    # catalog entries enabled by default (entries absent from vocab.json fall back to this)
    scene_vocab_on: str = "door,cell phone,cup,bottle,couch,bed,laptop,remote,tv,refrigerator"
    scene_conf: float = 0.25
    scene_hz: float = 1.0                  # with people in view
    scene_idle_hz: float = 0.2             # empty room
    scene_min_hz: float = 0.2              # governor floor
    scene_governor: bool = True            # slow detection down when it makes the video stutter (Objects page)
    scene_imgsz: int = 640                 # long side of the detector input
    dev_scene: str = "trt:0,ov:GPU.0,ov:CPU"
    scene_build_live: bool = False         # allow a TensorRT build while running (4 GB GPU: off)
    scene_budget_ms: float = 2.0           # allowed rise of pipeline frame ms before throttling
    scene_hold_s: float = 2.5              # max age of detections used by analysers
    scene_event_classes: str = ""          # object_appeared / object_gone for these classes
    # ---------------- vocabulary (editable objects: toggles, custom words, drag-a-box prompts; §19) -------------
    vocab_path: str = str(ROOT / "data" / "vocab" / "vocab.json")
    vocab_max: int = 64                    # max active classes
    vocab_rebuild_debounce_s: float = 3.0  # quiet time after the last edit before the detector is rebuilt
    vocab_embed_device: str = "cpu"        # embedding subprocess device: cpu | cuda (cpu protects the 4 GB card)
    vp_min_box_px: int = 16                # visual prompt: min box side on the still (px)
    vocab_cache_keep: int = 4              # old vocabulary exports (ONNX / TensorRT / NPZ) kept on disk
    show_objects: bool = True              # GUI / web: draw detected objects on Live
    object_near_person: float = 0.6        # object events: "near" = centre within this many body heights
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

    def list(self, key: str) -> list[str]:
        """A comma-string field as a list: split on commas, strip, drop empty entries."""
        if key not in {x.name for x in fields(self)}:
            raise KeyError(f"unknown config key '{key}'")
        return [s.strip() for s in str(getattr(self, key)).split(",") if s.strip()]

    def set(self, key: str, value: str):
        f = {x.name: x for x in fields(self)}
        if key not in f:
            raise KeyError(f"unknown config key '{key}'")
        cur = getattr(self, key)
        if isinstance(cur, bool):
            v = str(value).lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int):
            v = int(value)
        elif isinstance(cur, float):
            v = float(value)
        else:
            v = str(value)
        setattr(self, key, v)

    # ---- persisted UI settings (data/settings.json) ----
    SETTINGS = ROOT / "data" / "settings.json"

    def load_settings(self):
        import json
        if self.SETTINGS.exists():
            for k, v in json.loads(self.SETTINGS.read_text()).items():
                try:
                    self.set(k, v)
                except KeyError:
                    pass

    def save_setting(self, key: str, value):
        import json
        self.set(key, value)
        data = json.loads(self.SETTINGS.read_text()) if self.SETTINGS.exists() else {}
        data[key] = getattr(self, key)
        self.SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        self.SETTINGS.write_text(json.dumps(data, indent=2))

    def load_yaml(self, path: str | Path):
        import yaml
        data = yaml.safe_load(Path(path).read_text()) or {}
        for k, v in data.items():
            self.set(k, v)

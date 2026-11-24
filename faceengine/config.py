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
    yolo_model: str = "yolo26m-pose"   # models/<name>.engine (TensorRT) or .pt fallback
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

"""Run the full pipeline over video clips (frame by frame, deterministic) and measure identity stability.

    python tools/eval_video.py data/bench/videos/*.mp4 [--sheet-dir out] [--set key=value ...]

Uses a scratch database per clip (never the real gallery). Two passes per clip:
  A  learn   - nobody is known; the engine groups the faces it sees into unnamed people
  B  measure - same clip again, starting with what pass A learned. Reported per clip:
        people      identities after pass A (should equal the number of people in the clip)
        phantoms    identities created during pass B (should be 0: everyone is already known)
        named       % of face-frames carrying a name; unknown = no name
        gaps        times a face that had a name lost it (flicker to Unknown)
        switches    times a face track changed from one name to another
        body ids    distinct body-track ids used by the tracker (fragmentation), and bodies relinked
With --sheet-dir, annotated frames of pass B are saved as contact sheets for visual inspection.
"""
import argparse
import glob
import logging
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PALETTE = [(255, 132, 10), (88, 209, 48), (242, 90, 191), (10, 159, 255), (95, 55, 255), (224, 200, 64),
           (230, 92, 94), (10, 214, 255)]


class Runner:
    """The engine's stages driven synchronously on a fixed time base."""

    def __init__(self, cfg, models=None):
        from faceengine.clustering import Clusterer
        from faceengine.gallery import Gallery
        from faceengine.identity import IdentityManager
        self.cfg = cfg
        if models is None:
            from faceengine.engine import PersonTracker
            from faceengine.faces import BodyReID, FaceEmbedder, FaceFinder
            models = dict(person=PersonTracker(cfg), finder=FaceFinder(cfg, 1920, 1080), emb=FaceEmbedder(cfg),
                          reid=BodyReID(cfg) if cfg.use_reid else None)
        self.m = models
        self.g = Gallery(cfg.db_path)
        self.ids = IdentityManager(cfg, self.g)
        self.cl = Clusterer(cfg, self.g, self.ids._event,
                            on_merge=lambda a, b: self.ids.identity_removed(a, into=b))
        self.t = 100.0
        self.body_ids = set()

    def reset_session(self):
        """New session on the same gallery (as if the app was restarted)."""
        from faceengine.identity import IdentityManager
        self.ids = IdentityManager(self.cfg, self.g)
        self.cl.on_event = self.ids._event
        self.cl.on_merge = lambda a, b: self.ids.identity_removed(a, into=b)
        self.m["person"].reset()
        self.body_ids = set()

    def step(self, frame, dt):
        from faceengine.faces import align, assess_quality
        from faceengine.quality import CaptureContext, intrusion_fraction, out_of_frame_fraction
        self.t += dt
        H, W = frame.shape[:2]
        persons = self.m["person"](frame)
        self.body_ids |= {p.track_id for p in persons}
        raw1 = self.m["finder"].pass1(frame)
        faces = []
        for f in self.m["finder"].merge(frame, raw1, self.m["finder"].pass2(frame, persons, raw1)):
            if f.box[2] - f.box[0] < self.cfg.min_face_px:
                continue
            f.chip, f.M = align(frame, f.kps, return_matrix=True)
            assess_quality(f)
            f.ctx = CaptureContext(out_of_frame=out_of_frame_fraction(f.M, W, H))
            faces.append(f)
        for f in faces:
            others = [o.box for o in faces if o is not f]
            if others:
                f.ctx.intrusion = intrusion_fraction(f.M, others)
        views, rjobs, bjobs = self.ids.update(self.t, persons, faces)
        if rjobs:
            ada, arc, norm = self.m["emb"].embed([j.face.chip for j in rjobs])
            for i, j in enumerate(rjobs):
                self.ids.on_face(j, ada[i], None if arc is None else arc[i], float(norm[i]))
        if self.m["reid"] is not None:
            for j in bjobs:
                self.ids.on_body(j, self.m["reid"].embed(frame, [j.box])[0])
        return views, faces, persons


def draw(frame, views, scale=0.5):
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for v in views:
        col = PALETTE[v.identity % len(PALETTE)] if v.identity is not None else (200, 200, 200)
        b = (v.box * scale).astype(int)
        if v.kind == "person":
            cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), col, 1)
            cv2.putText(img, f"T{v.key}", (b[0] + 3, b[3] - 5), 0, 0.4, col, 1, cv2.LINE_AA)
        if v.face is not None:
            fb = (v.face.box * scale).astype(int)
            cv2.rectangle(img, tuple(fb[:2]), tuple(fb[2:]), col, 2)
            txt = (v.label.replace("Unknown #", "?") if v.face_own else "(?)") + (" *" if v.contact else "")
            cv2.putText(img, txt, (fb[0], max(12, fb[1] - 5)), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (fb[0], max(12, fb[1] - 5)), 0, 0.55, col, 1, cv2.LINE_AA)
        elif v.kind == "person":
            cv2.putText(img, v.label.replace("Unknown #", "?"), (b[0] + 3, b[1] + 14), 0, 0.45, col, 1, cv2.LINE_AA)
    return img


def run_clip(path, cfg, models, sheet_dir=None, every=1):
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    cfg.db_path = str(Path(tmp.name) / "clip.db")
    r = Runner(cfg, models)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[1] != 1920:
            fr = cv2.resize(fr, (1920, 1080))
        frames.append(fr)
    cap.release()
    frames = frames[::every]
    dt = every / fps

    # ---- pass A: learn (twice through, so slow-forming groups settle). In real use people are known before
    # they hug; these clips *start* in the hug, so the "learn nothing during contact" rule is lifted here.
    # (and so are the "clean photo" capture vetoes: a face pressed against another is not a clean photo,
    # so the engine would - rightly - learn nobody from a clip that is one long hug)
    saved = {k: getattr(cfg, k) for k in ("contact_cooldown", "qc_intrusion", "qc_hand", "qc_out_of_frame", "qc_motion")}
    cfg.contact_cooldown, cfg.qc_intrusion, cfg.qc_hand, cfg.qc_out_of_frame, cfg.qc_motion = -1.0, 2.0, 2.0, 2.0, 99.0
    for rep in range(2):
        for i, fr in enumerate(frames):
            r.step(fr, dt)
            if i % max(1, int(1.0 / dt)) == 0:
                r.cl.step(force=True)
        r.cl.step(force=True)
        r.t += 5.0
    for k, v in saved.items():
        setattr(cfg, k, v)
    people = {i: n for i, n in r.g.names.items()}
    n_people = len(people)

    # ---- pass B: measure
    r.reset_session()
    r.t += 30.0
    seq = defaultdict(list)          # face track id -> [identity per frame]
    named = unknown = 0
    tiles = []
    relinks = 0
    for i, fr in enumerate(frames):
        before = set(r.ids.subjects)
        views, faces, persons = r.step(fr, dt)
        if i % max(1, int(1.0 / dt)) == 0:
            r.cl.step(force=True)
        for v in views:
            if v.face is None:
                continue
            ft = getattr(v.face, "track", None)
            shown = v.identity if v.face_own else None          # the name displayed on this face
            seq[ft.id if ft else -1].append(shown)
            if i * dt >= 1.0:           # give recognition its first second
                named += shown is not None
                unknown += shown is None
        if sheet_dir and i % max(1, int(0.75 / dt)) == 0:
            tiles.append(draw(fr, views))
    phantoms = len(r.g.names) - n_people
    gaps = switches = 0
    for s in seq.values():
        last_known = None
        for a, b in zip(s, s[1:]):
            if a is not None and b is None:
                gaps += 1
            if a is not None:
                last_known = a
            if b is not None and last_known is not None and b != last_known:
                switches += 1
                last_known = b
    res = dict(clip=Path(path).stem, frames=len(frames), people=n_people, phantoms=phantoms,
               named=100 * named / max(1, named + unknown), gaps=gaps, switches=switches,
               body_ids=len(r.body_ids), face_tracks=len(seq),
               names=sorted(set(r.g.names.values())))
    if sheet_dir and tiles:
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[k:k + cols], 1) for k in range(0, len(tiles), cols)], 0)
        Path(sheet_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(sheet_dir) / f"{Path(path).stem}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    r.g.db.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--sheet-dir")
    ap.add_argument("--every", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("faceengine").setLevel(logging.ERROR)
    from faceengine.config import Config
    from faceengine.engine import PersonTracker
    from faceengine.faces import BodyReID, FaceEmbedder, FaceFinder
    cfg = Config()
    cfg.dev_arcface = "trt:0,ort:cuda"
    for kv in a.set:
        k, _, v = kv.partition("=")
        cfg.set(k, v)
    models = dict(person=PersonTracker(cfg), finder=FaceFinder(cfg, 1920, 1080), emb=FaceEmbedder(cfg),
                  reid=BodyReID(cfg) if cfg.use_reid else None)
    clips = [f for c in a.clips for f in sorted(glob.glob(c))]
    tot = defaultdict(float)
    print(f"{'clip':16s} frames people phantoms  named%  gaps switches  body-ids face-tracks")
    for c in clips:
        t0 = time.time()
        res = run_clip(c, cfg, models, a.sheet_dir, a.every)
        print(f"{res['clip']:16s} {res['frames']:6d} {res['people']:6d} {res['phantoms']:8d} {res['named']:7.1f} "
              f"{res['gaps']:5d} {res['switches']:8d} {res['body_ids']:9d} {res['face_tracks']:11d}   "
              f"({time.time() - t0:.0f}s)", flush=True)
        for k in ("phantoms", "gaps", "switches", "body_ids", "people"):
            tot[k] += res[k]
        tot["named"] += res["named"] / len(clips)
    print(f"{'TOTAL':16s} {'':6s} {int(tot['people']):6d} {int(tot['phantoms']):8d} {tot['named']:7.1f} "
          f"{int(tot['gaps']):5d} {int(tot['switches']):8d} {int(tot['body_ids']):9d}")


if __name__ == "__main__":
    main()

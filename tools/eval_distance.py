"""Detection + recognition as a function of distance (face size in the frame).

    python tools/eval_distance.py [--videos data/bench/videos] [--every 12]

Method ("shrink test"): faces found at full resolution in real footage are the ground truth. Each frame is
then shrunk and pasted on a 1080p canvas so the faces are as small as they would be at a given distance
(for a ~1300 px focal length at 1080p: face width 54 px ~ 12 ft, 43 px ~ 15 ft, 32 px ~ 20 ft, 26 px ~ 25 ft),
with mild sensor noise. For each detector setup we report
    recall      ground-truth faces found (IoU >= 0.4)
    NME         landmark error / inter-ocular distance (alignment accuracy)
    same-person fused cosine between the distant face and the same face up close, and how often it clears
                the recognition threshold (0.36); impostor = distant face vs other people's close-ups
"""
import argparse
import glob
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TARGETS = [(0, "as filmed"), (54, "12 ft"), (43, "15 ft"), (32, "20 ft"), (26, "25 ft")]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(ROOT / "data" / "bench" / "videos"))
    ap.add_argument("--every", type=int, default=12)
    ap.add_argument("--max-frames", type=int, default=400)
    a = ap.parse_args()
    import logging
    logging.disable(logging.WARNING)
    from ultralytics import YOLO
    from faceengine.config import MODELS, Config
    from faceengine.faces import SCRFD, FaceEmbedder, FaceFinder, align, assess_quality, l2n

    cfg = Config()
    cfg.dev_arcface = "trt:0,ort:cuda"
    emb = FaceEmbedder(cfg)
    gt_det = SCRFD(cfg.dev_face_det, 1280, 0.6, model="scrfd_34g.onnx")
    old = SCRFD(cfg.dev_face_det, 640, 0.5, model="scrfd_10g.onnx")            # the previous setup
    finder = FaceFinder(cfg, 1920, 1080)                                         # the new setup (34G crops)
    cfg10 = Config()
    cfg10.face_crop_model = "scrfd_10g"
    finder10 = FaceFinder(cfg10, 1920, 1080)                                     # same, 10G crops
    eng = MODELS / f"{cfg.yolo_model}-e2e.engine"
    yolo = YOLO(str(eng if eng.exists() else MODELS / f"{cfg.yolo_model}.engine"), task="pose")
    rng = np.random.default_rng(0)

    def embed(img, kps):
        ada, arc, _ = emb.embed([align(img, kps)])
        return np.concatenate([ada[0], arc[0]]) / np.sqrt(2)

    def persons_of(img):
        r = yolo.predict(img, conf=cfg.person_conf, classes=[0], imgsz=cfg.yolo_imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        return [SimpleNamespace(box=b, kps=k) for b, k in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy())]

    stats = defaultdict(lambda: defaultdict(list))      # stats[target][metric] -> values
    gallery = []                                        # (video, close-up embedding) for impostor scores
    frames = 0
    for vid in sorted(glob.glob(a.videos + "/*.mp4")):
        cap = cv2.VideoCapture(vid)
        i = -1
        while frames < a.max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            i += 1
            if i % a.every:
                continue
            if fr.shape[1] != 1920:
                fr = cv2.resize(fr, (1920, 1080))
            gts = [f for f in gt_det.detect(fr) if f.box[2] - f.box[0] >= 90]
            if not gts:
                continue
            frames += 1
            near = [embed(fr, f.kps) for f in gts]
            gallery += [(vid, e) for e in near]
            w0 = float(np.median([f.box[2] - f.box[0] for f in gts]))
            for target, _ in TARGETS:
                k = target / w0 if target else 1.0
                if target and k >= 0.9:
                    continue
                small = cv2.resize(fr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                canvas = np.full((1080, 1920, 3), 110, np.uint8)
                oy, ox = (1080 - small.shape[0]) // 2, (1920 - small.shape[1]) // 2
                canvas[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
                canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 2.0, canvas.shape), 0, 255).astype(np.uint8)
                persons = persons_of(canvas)
                dets = {"old 640": old.detect(canvas), "pass 1 only": finder.merge(canvas, finder.pass1(canvas),
                        (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32))),
                        "two-pass 10G": finder10.detect(canvas, persons),
                        "two-pass 34G": finder.detect(canvas, persons)}
                st = stats[target]
                st["persons"].append(len(persons) >= len(gts))
                for gi, g in enumerate(gts):
                    gb = g.box * k + np.float32([ox, oy, ox, oy])
                    gk = g.kps * k + np.float32([ox, oy])
                    iod = float(np.linalg.norm(gk[1] - gk[0])) + 1e-6
                    for name, faces in dets.items():
                        best = max(faces, key=lambda f: iou(f.box, gb), default=None)
                        hit = best is not None and iou(best.box, gb) >= 0.4
                        st[name + " recall"].append(hit)
                        if hit:
                            st[name + " nme"].append(float(np.linalg.norm(best.kps - gk, axis=1).mean()) / iod)
                            best.chip = align(canvas, best.kps)       # what the live engine would judge
                            st[name + " q"].append(assess_quality(best))
                            st[name + " rq"].append(best.recog_q)
                            e = embed(canvas, best.kps)
                            st[name + " sim"].append(float(e @ near[gi]))
                            # impostor: the same distant face vs the close-up of someone else in this frame
                            st[name + " imp"] += [float(e @ near[j]) for j in range(len(gts)) if j != gi]
                        else:
                            st[name + " sim"].append(-1.0)        # not found = not recognised
        cap.release()
    print(f"{frames} frames from {len(glob.glob(a.videos + '/*.mp4'))} videos")
    for target, label in TARGETS:
        st = stats[target]
        if not st["old 640 recall"]:
            continue
        n = len(st["old 640 recall"])
        print(f"\nface {target or 'full-size'} px wide (~{label}):  {n} faces, bodies found in {100 * np.mean(st['persons']):.0f}% of frames")
        for name in ("old 640", "pass 1 only", "two-pass 10G", "two-pass 34G"):
            sims = np.array(st[name + " sim"])
            found = sims >= 0
            imp = st[name + " imp"]
            print(f"  {name:12s} recall {100 * np.mean(st[name + ' recall']):5.1f}%  landmark NME (median) "
                  f"{np.median(st[name + ' nme']) if st[name + ' nme'] else float('nan'):.3f}  | same person: median cos "
                  f"{np.median(sims[found]) if found.any() else float('nan'):.3f}, recognised (>=0.36) "
                  f"{100 * np.mean(sims >= 0.36):5.1f}% of all faces | other person in frame: max "
                  f"{max(imp) if imp else float('nan'):.3f} p99 {np.quantile(imp, 0.99) if imp else float('nan'):.3f} (n={len(imp)})")
            q, rq = np.array(st[name + " q"]), np.array(st[name + " rq"])
            if len(q):
                print(f"  {'':12s} recognition attempted on {100 * np.mean(rq >= cfg.q_min_recog):.0f}% of found faces "
                      f"(the old gate, photo quality >= {cfg.q_min_recog}: {100 * np.mean(q >= cfg.q_min_recog):.0f}%); "
                      f"photo quality median {np.median(q):.2f}, good enough to learn from (>= {cfg.q_pool}) {100 * np.mean(q >= cfg.q_pool):.0f}%")


if __name__ == "__main__":
    main()

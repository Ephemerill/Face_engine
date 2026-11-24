"""Verify recognition accuracy + calibrate thresholds on LFW (10-fold, 6000 pairs) using the live pipeline
(SCRFD detection -> 5-point alignment -> AdaFace / ArcFace / fused).

    python tools/eval_lfw.py <lfw_funneled_dir> <pairs.txt> [--degrade NAME ...] [--pairs N]

--degrade emulates lower-grade cameras before detection (applied to every image):
    clean      as is (face ~110 px)
    half       1/2 resolution  (~55 px face), light noise, JPEG 60     - 720p webcam at arm's length
    quarter    1/4 resolution  (~28 px face), noise, JPEG 40           - 480p camera / person across a room
    eighth     1/8 resolution  (~14 px face), noise, JPEG 30           - far-away face on a poor stream
    soft       full resolution but defocused + noise                   - cheap fixed-focus lens, low light
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from faceengine.config import Config  # noqa: E402
from faceengine.faces import SCRFD, FaceEmbedder, align  # noqa: E402


def load_pairs(p):
    lines = Path(p).read_text().strip().splitlines()[1:]
    out = []
    for l in lines:
        t = l.split("\t")
        if len(t) == 3:
            out.append((f"{t[0]}/{t[0]}_{int(t[1]):04d}.jpg", f"{t[0]}/{t[0]}_{int(t[2]):04d}.jpg", 1))
        else:
            out.append((f"{t[0]}/{t[0]}_{int(t[1]):04d}.jpg", f"{t[2]}/{t[2]}_{int(t[3]):04d}.jpg", 0))
    return out


DEGRADE = {"clean": (1, 0, 0, 0), "half": (2, 2, 0, 60), "quarter": (4, 4, 0, 40), "eighth": (8, 5, 0, 30),
           "soft": (1, 6, 2.2, 0)}      # (downscale, noise sigma, blur sigma, jpeg quality)


def degrade(img, name, rng):
    down, noise, blur, jpeg = DEGRADE[name]
    if down > 1:
        img = cv2.resize(img, (img.shape[1] // down, img.shape[0] // down), interpolation=cv2.INTER_AREA)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise:
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    if jpeg:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR)
    return img


def kfold_acc(s, y, k=10):
    n = len(s)
    idx = np.arange(n)
    accs, ths = [], []
    for f in range(k):
        te = (idx // (n // k)) == f
        tr = ~te
        cands = np.unique(s[tr])
        best = max(cands[::max(1, len(cands) // 2000)], key=lambda t: ((s[tr] >= t) == y[tr]).mean())
        accs.append(((s[te] >= best) == y[te]).mean())
        ths.append(best)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(ths))


def run(lfw, pairs, det, emb, name, fiqa=None):
    rng = np.random.default_rng(0)
    files = sorted({p for a, b, _ in pairs for p in (a, b)})
    E, Q = {}, {}
    miss = 0
    for f in files:
        img = degrade(cv2.imread(str(lfw / f)), name, rng)
        faces = det.detect(img)
        if faces:  # the face nearest the centre (LFW subject)
            c = np.array([img.shape[1] / 2, img.shape[0] / 2])
            face = min(faces, key=lambda x: np.linalg.norm((x.box[:2] + x.box[2:]) / 2 - c))
            chip = align(img, face.kps)
        else:
            miss += 1
            h, w = img.shape[:2]
            chip = cv2.resize(img[int(h * .28):int(h * .72), int(w * .28):int(w * .72)], (112, 112))
        ada, arc, _ = emb.embed([chip])
        E[f] = (ada[0], arc[0])
        if fiqa is not None:
            x = cv2.cvtColor(chip, cv2.COLOR_BGR2RGB).astype(np.float32)
            Q[f] = float(fiqa(np.ascontiguousarray(((x / 255 - 0.5) / 0.5).transpose(2, 0, 1)[None]))[0].ravel()[0])
    y = np.array([p[2] for p in pairs])
    s_fus = np.array([0.5 * (E[a][0] @ E[b][0] + E[a][1] @ E[b][1]) for a, b, _ in pairs])
    acc, sd, th = kfold_acc(s_fus, y)
    imp, gen = s_fus[y == 0], s_fus[y == 1]
    print(f"{name:8s} no-detect {miss:4d}/{len(files)} | acc {acc * 100:5.2f}% | impostor max {imp.max():.3f} p99.9 "
          f"{np.quantile(imp, 0.999):.3f} p99 {np.quantile(imp, 0.99):.3f} | genuine median {np.median(gen):.3f} p5 "
          f"{np.quantile(gen, 0.05):.3f} | at 0.36: FAR {(imp >= 0.36).mean() * 100:.2f}% TAR {(gen >= 0.36).mean() * 100:.1f}%"
          + (f" | eDifFIQA median {np.median(list(Q.values())):.3f} p10 {np.quantile(list(Q.values()), 0.1):.3f}" if Q else ""),
          flush=True)
    return s_fus, y, E, Q


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("lfw")
    ap.add_argument("pairs")
    ap.add_argument("--degrade", nargs="+", default=["clean"], choices=list(DEGRADE))
    ap.add_argument("--pairs-limit", type=int, default=0, help="use only the first N pairs of each fold")
    ap.add_argument("--fiqa", action="store_true", help="also report eDifFIQA(L) quality of the chips")
    a = ap.parse_args()
    import logging
    logging.disable(logging.WARNING)
    cfg = Config()
    cfg.dev_arcface = "trt:0,ort:cuda"  # faster for offline eval
    det = SCRFD(cfg.dev_face_det, 640, 0.3)
    emb = FaceEmbedder(cfg)
    fiqa = None
    if a.fiqa:
        from faceengine.backends import Model
        from faceengine.config import MODELS
        fiqa = Model(MODELS / "ediffiqa_L.onnx", "trt:0,ort:cuda", (1, 3, 112, 112))
    pairs = load_pairs(a.pairs)
    if a.pairs_limit:   # keep the fold structure: 300 same + 300 different per fold
        pairs = [p for k in range(20) for p in pairs[k * 300:k * 300 + a.pairs_limit]]
    for name in a.degrade:
        run(Path(a.lfw), pairs, det, emb, name, fiqa)


if __name__ == "__main__":
    main()

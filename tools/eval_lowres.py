"""How small can a face be before recognition stops being trustworthy?

    python tools/eval_lowres.py <lfw_funneled_dir> <pairs.txt> [--pairs-limit 100]

LFW pairs, with the *probe* image shrunk (plus noise and JPEG artefacts) and the *gallery* image left clean -
the live situation: good stored photos, a small far-away face in the frame. For each face size it reports the
impostor ceiling and the false/true accept rates at the engine's threshold, for all probes and for the probes
the live quality gate (`q_min_recog`) lets through. The gate must close before impostor scores start to rise.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

LEVELS = [(1, 0, 0), (2, 2, 60), (3, 3, 50), (4, 4, 40), (5, 4, 40), (6, 5, 35), (8, 5, 30)]   # (shrink, noise, jpeg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lfw")
    ap.add_argument("pairs")
    ap.add_argument("--pairs-limit", type=int, default=100)
    a = ap.parse_args()
    import logging
    logging.disable(logging.WARNING)
    from eval_lfw import load_pairs
    from faceengine.config import Config
    from faceengine.faces import SCRFD, Face, FaceEmbedder, align, assess_quality
    cfg = Config()
    cfg.dev_arcface = "trt:0,ort:cuda"
    det = SCRFD(cfg.dev_face_det, 640, 0.3)
    emb = FaceEmbedder(cfg)
    pairs = load_pairs(a.pairs)
    if a.pairs_limit:
        pairs = [p for k in range(20) for p in pairs[k * 300:k * 300 + a.pairs_limit]]
    files = sorted({p for x, y, _ in pairs for p in (x, y)})
    lfw = Path(a.lfw)
    y = np.array([p[2] for p in pairs] * 2)
    clean = None
    print(f"{len(files)} images, {len(pairs)} pairs x 2 directions; accept threshold {cfg.t_accept}, "
          f"recognition gate q >= {cfg.q_min_recog}")
    for down, noise, jpeg in LEVELS:
        rng = np.random.default_rng(0)
        E, Q, W = {}, {}, []
        for f in files:
            img = cv2.imread(str(lfw / f))
            if down > 1:
                img = cv2.resize(img, (img.shape[1] // down, img.shape[0] // down), interpolation=cv2.INTER_AREA)
                img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
                img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR)
            faces = det.detect(img)
            if not faces:
                E[f], Q[f] = None, -1.0
                continue
            c = np.array([img.shape[1] / 2, img.shape[0] / 2])
            face: Face = min(faces, key=lambda x: np.linalg.norm((x.box[:2] + x.box[2:]) / 2 - c))
            face.chip = align(img, face.kps)
            assess_quality(face)
            Q[f] = face.recog_q
            W.append(face.box[2] - face.box[0])
            ada, arc, _ = emb.embed([face.chip])
            E[f] = (ada[0], arc[0])
        if clean is None:
            clean = E

        def score(p, g):       # probe (this level) vs gallery (clean)
            if E[p] is None or clean[g] is None:
                return -1.0
            return 0.5 * float(E[p][0] @ clean[g][0] + E[p][1] @ clean[g][1])
        s = np.array([score(x, z) for x, z, _ in pairs] + [score(z, x) for x, z, _ in pairs])
        q = np.array([Q[x] for x, z, _ in pairs] + [Q[z] for x, z, _ in pairs])
        found = s > -1
        gate = found & (q >= cfg.q_min_recog)
        imp, gen = (y == 0), (y == 1)

        def line(m):
            if not (m & imp).any():
                return "none pass"
            return (f"impostor max {s[m & imp].max():.3f} p99.9 {np.quantile(s[m & imp], 0.999):.3f}, false accepts "
                    f"{100 * np.mean(s[m & imp] >= cfg.t_accept):.2f}%, true accepts {100 * np.mean(s[m & gen] >= cfg.t_accept):.1f}%, "
                    f"genuine median {np.median(s[m & gen]):.3f}")
        print(f"\nface ~{np.median(W):.0f} px wide (1/{down} size), detected {100 * found.mean():.0f}%, "
              f"recognition-gate score median {np.median(q[found]):.2f}")
        print(f"   all detected faces : {line(found)}")
        print(f"   passing the gate   : {100 * gate.sum() / max(1, found.sum()):.0f}% of them; {line(gate)}", flush=True)


if __name__ == "__main__":
    main()

"""Holdout check of the template judge on faces it was never tuned on (LFW) plus synthetic damage.

    python tools/eval_holdout.py <lfw_dir> [-n 300]

Clean LFW chips should mostly pass; motion-blurred, truncated (face off the frame edge), dark and
hand-occluded versions of the same faces should mostly be rejected.
"""
import argparse
import glob
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def motion_blur(img, k=11):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lfw")
    ap.add_argument("-n", type=int, default=300)
    a = ap.parse_args()
    import logging
    logging.disable(logging.WARNING)
    from faceengine.config import Config
    from faceengine.faces import SCRFD, align
    from faceengine.quality import ChipAnalyzer
    cfg = Config()
    det = SCRFD(cfg.dev_face_det, 640, 0.5)
    an = ChipAnalyzer(cfg)
    files = glob.glob(a.lfw + "/*/*.jpg")
    random.Random(1).shuffle(files)
    res = {k: Counter() for k in ("clean", "motion_blur", "truncated", "dark", "hand")}
    n = 0
    for f in files:
        if n >= a.n:
            break
        img = cv2.imread(f)
        faces = det.detect(img)
        if not faces:
            continue
        fc = max(faces, key=lambda x: x.score)
        n += 1
        H, W = img.shape[:2]
        variants = {
            "clean": align(img, fc.kps),
            "motion_blur": align(motion_blur(img), fc.kps),
            "dark": (align(img, fc.kps).astype(np.float32) * 0.18).astype(np.uint8),
        }
        # truncated: cut the frame just below the nose so the chin/mouth fall outside it
        cut = int(fc.kps[2, 1] + 0.25 * (fc.kps[3, 1] - fc.kps[2, 1]))
        variants["truncated"] = align(img[:max(cut, 10)], fc.kps)
        # hand: skin-toned blob with finger edges over mouth/cheek (synthetic occluder)
        chip = align(img, fc.kps).copy()
        skin = tuple(int(c) for c in np.median(chip[60:80, 40:72].reshape(-1, 3), 0))
        cv2.ellipse(chip, (60, 96), (36, 22), -15, 0, 360, skin, -1)
        for x in range(30, 92, 12):
            cv2.line(chip, (x, 78), (x + 6, 112), tuple(max(0, c - 40) for c in skin), 2)
        variants["hand"] = chip
        for k, c in variants.items():
            _, ok, why = an.analyze(c)
            res[k]["accepted" if ok else why] += 1
    print(f"{n} LFW faces")
    for k, c in res.items():
        acc = c.get("accepted", 0)
        print(f"  {k:12s} accepted {acc:4d}/{n} ({100 * acc / n:5.1f}%)   rejected for: {dict(c - Counter(accepted=acc))}")


if __name__ == "__main__":
    main()

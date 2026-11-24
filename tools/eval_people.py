"""Starvation check: per-person template acceptance on LFW's most-photographed people, with the fixed
global thresholds vs per-person adaptive baselines (beards read as 'occlusion', squints as 'closed').

    python tools/eval_people.py <lfw_dir> [-k 60]
"""
import argparse
import glob
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PEOPLE = ["George_W_Bush", "Colin_Powell", "Tony_Blair", "Donald_Rumsfeld", "Gerhard_Schroeder",
          "Hugo_Chavez", "Ariel_Sharon", "Junichiro_Koizumi"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lfw")
    ap.add_argument("-k", type=int, default=60)
    a = ap.parse_args()
    import logging
    logging.disable(logging.WARNING)
    from faceengine.config import Config
    from faceengine.faces import SCRFD, align
    from faceengine.quality import Baseline, ChipAnalyzer, judge_chip
    cfg = Config()
    det = SCRFD(cfg.dev_face_det, 640, 0.5)
    an = ChipAnalyzer(cfg)
    for person in PEOPLE:
        qs = []
        for f in sorted(glob.glob(f"{a.lfw}/{person}/*.jpg"))[: a.k]:
            img = cv2.imread(f)
            faces = det.detect(img)
            if not faces:
                continue
            c = (img.shape[1] / 2, img.shape[0] / 2)
            fc = min(faces, key=lambda x: abs((x.box[0] + x.box[2]) / 2 - c[0]) + abs((x.box[1] + x.box[3]) / 2 - c[1]))
            q, _, _ = an.analyze(align(img, fc.kps), early_stop=False)
            qs.append(q)
        base = Baseline.from_values(cfg, [q.occlusion for q in qs], [q.eyes_vis for q in qs])
        fixed = Counter(judge_chip(q, cfg)[1] for q in qs)
        adapt = Counter(judge_chip(q, cfg, base=base)[1] for q in qs)
        n = len(qs)
        print(f"{person:18s} n={n:3d}  fixed: accept {100 * fixed['ok'] / n:5.1f}%   adaptive: accept {100 * adapt['ok'] / n:5.1f}%"
              f"  (occ_thr {base.occ_thr if base.occ_thr is None else round(base.occ_thr, 2)}, eye_thr "
              f"{base.eye_thr if base.eye_thr is None else round(base.eye_thr, 3)})  rejects: {dict(adapt - Counter(ok=adapt['ok']))}")


if __name__ == "__main__":
    main()

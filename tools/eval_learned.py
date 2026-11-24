"""Score learned quality models (eDifFIQA L/T, OFIQ occlusion) on the hand-labelled stored chips.

    python tools/eval_learned.py [--sheet out.png]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.eval_quality import auc, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="ort:cuda,ov:CPU")
    ap.add_argument("--sheet")
    a = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.WARNING)
    from faceengine.learned_quality import LearnedQuality
    lq = LearnedQuality(a.devices, models=("ediffiqa_L", "ediffiqa_T", "occlusion"))
    items = load(str(ROOT / "data" / "faces.db"), str(ROOT / "tests" / "data" / "template_labels.json"))
    for it in items:
        it.update(lq.score(it["chip"]))
    good = [x for x in items if x["label"] == "good"]
    bad = [x for x in items if x["label"] != "good"]
    classes = sorted({x["label"] for x in bad})
    print(f"{len(items)} chips: {len(good)} good / {len(bad)} bad")
    print(f"{'signal':14s} {'AUC':>6s} " + " ".join(f"{c[:9]:>9s}" for c in classes) + "   good med / bad med")
    for n in ("ediffiqa_L", "ediffiqa_T", "occlusion"):
        g = [x[n] for x in good]
        b = [x[n] for x in bad]
        sgn = 1 if auc(b, g) >= 0.5 else -1
        row = [auc([sgn * v for v in b], [sgn * v for v in g])]
        row += [auc([sgn * x[n] for x in bad if x["label"] == c], [sgn * v for v in g]) for c in classes]
        print(f"{n:14s} {row[0]:6.2f} " + " ".join(f"{r:9.2f}" for r in row[1:])
              + f"   {np.median(g):.3f} / {np.median(b):.3f} ({'higher' if sgn > 0 else 'lower'}=bad)")
    print("\nper chip (sorted by label):")
    for x in sorted(items, key=lambda x: (x["label"] != "good", x["label"], x["ediffiqa_L"])):
        print(f"  {x['tid']:4d} {x['label']:9s} L {x['ediffiqa_L']:.3f}  T {x['ediffiqa_T']:.3f}  occ {x['occlusion']:.3f}")
    if a.sheet:
        tiles = []
        for x in sorted(items, key=lambda x: (x["label"], x["tid"]))[:60]:
            m = (x["_occ_mask"] * 255).astype(np.uint8)
            over = x["chip"].copy()
            over[m > 0] = (0.5 * over[m > 0] + [0, 0, 127]).astype(np.uint8)
            t = cv2.copyMakeBorder(np.concatenate([x["chip"], over], 1), 0, 14, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(t, f"{x['tid']} {x['label'][:4]} o{x['occlusion']:.2f} L{x['ediffiqa_L']:.2f}", (2, 123), 0, 0.33, (255, 255, 255), 1)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0)
        cv2.imwrite(a.sheet, cv2.resize(grid, None, fx=1.4, fy=1.4))


if __name__ == "__main__":
    main()

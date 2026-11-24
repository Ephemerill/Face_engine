"""Measure template-quality signals against hand labels of real stored chips.

    python tools/eval_quality.py [--db data/faces.db] [--labels tests/data/template_labels.json] [--sheet out.png]

Prints, per signal, the AUC for separating bad from good chips (overall and per failure class), and
the confusion of the combined judge (faceengine.quality_judge) if available.
"""
import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def auc(pos, neg):
    """P(score_pos > score_neg) with ties = 0.5 (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def load(db_path, labels_path):
    labels = json.loads(Path(labels_path).read_text())["labels"]
    db = sqlite3.connect(db_path)
    rows = db.execute("SELECT id, identity_id, ada, arc, quality, chip FROM templates").fetchall()
    out = []
    for tid, ident, ada, arc, q, chip in rows:
        if str(tid) not in labels:
            continue
        out.append(dict(tid=tid, ident=ident, ada=np.frombuffer(ada, np.float32),
                        arc=np.frombuffer(arc, np.float32) if arc else None, q=q or 0,
                        chip=cv2.imdecode(np.frombuffer(chip, np.uint8), 1), label=labels[str(tid)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "faces.db"))
    ap.add_argument("--labels", default=str(ROOT / "tests" / "data" / "template_labels.json"))
    ap.add_argument("--devices", default="ort:cuda,ov:CPU")
    ap.add_argument("--sheet")
    a = ap.parse_args()

    import logging
    logging.basicConfig(level=logging.WARNING)
    from faceengine.quality import ChipAnalyzer
    items = load(a.db, a.labels)
    an = ChipAnalyzer(a.devices)
    for it in items:
        it["sig"] = an.analyze(it["chip"])
        it["sig"].extra.pop("lab_keep", None)

    # identity consistency: leave-one-out top-3 fused similarity to the person's other templates
    by_id = defaultdict(list)
    for it in items:
        by_id[it["ident"]].append(it)
    for ident, grp in by_id.items():
        F = np.stack([np.concatenate([g["ada"], g["arc"]]) / np.sqrt(2) for g in grp])
        S = F @ F.T
        np.fill_diagonal(S, -9)
        for k, g in enumerate(grp):
            g["loo"] = float(np.sort(S[k])[::-1][:3].mean())

    names = ["truncated", "sharp_min", "sharp_med", "aniso", "luma", "contrast", "eyes_vis", "nose_vis",
             "mouth_vis", "skin_mouth", "crowd"]
    classes = sorted({it["label"] for it in items if it["label"] != "good"})
    good = [it for it in items if it["label"] == "good"]
    bad = [it for it in items if it["label"] != "good"]
    print(f"{len(items)} labelled chips: {len(good)} good, {len(bad)} bad {dict((c, sum(1 for b in bad if b['label'] == c)) for c in classes)}")

    def val(it, n):
        if n == "q":
            return it["q"]
        if n == "loo":
            return it["loo"]
        return it["sig"].as_dict()[n]

    print(f"\n{'signal':12s} {'AUC(all)':>9s} " + " ".join(f"{c[:9]:>9s}" for c in classes) + "   good med / bad med")
    for n in names + ["q", "loo"]:
        g = [val(x, n) for x in good]
        row = []
        # orient so AUC>0.5 means "bad scores higher"
        b_all = [val(x, n) for x in bad]
        sgn = 1 if auc(b_all, g) >= 0.5 else -1
        row.append(auc([sgn * v for v in b_all], [sgn * v for v in g]))
        for c in classes:
            bc = [sgn * val(x, n) for x in bad if x["label"] == c]
            row.append(auc(bc, [sgn * v for v in g]))
        print(f"{n:12s} {row[0]:9.2f} " + " ".join(f"{r:9.2f}" for r in row[1:])
              + f"   {np.median(g):7.3f} / {np.median(b_all):7.3f}  ({'higher=bad' if sgn > 0 else 'lower=bad'})")

    try:
        from faceengine.quality import judge_chip
    except ImportError:
        judge_chip = None
    if judge_chip:
        print("\ncombined judge:")
        conf = defaultdict(lambda: [0, 0])
        for it in items:
            ok, why = judge_chip(it["sig"])
            conf[it["label"]][0 if ok else 1] += 1
            it["verdict"] = (ok, why)
        for lab, (acc, rej) in sorted(conf.items()):
            print(f"  {lab:10s} accepted {acc:3d}  rejected {rej:3d}")
        wrong = [(it["tid"], it["label"], it["verdict"][1]) for it in items
                 if it["verdict"][0] != (it["label"] == "good")]
        print("  errors:", wrong)

    if a.sheet:
        cols, S = 10, 150
        rows = (len(items) + cols - 1) // cols
        img = np.full((rows * (S + 40), cols * S, 3), 25, np.uint8)
        for k, it in enumerate(sorted(items, key=lambda x: (x["label"], x["tid"]))):
            y, x = (k // cols) * (S + 40), (k % cols) * S
            img[y + 2:y + S - 2, x + 2:x + S - 2] = cv2.resize(it["chip"], (S - 4, S - 4))
            d = it["sig"].as_dict()
            cv2.putText(img, f"{it['tid']} {it['label'][:5]}", (x + 3, y + S + 11), 0, 0.38, (255, 255, 255), 1)
            cv2.putText(img, f"e{d["eyes_vis"]:.2f} m{d['mouth_vis']:.2f} n{d['nose_vis']:.2f}", (x + 3, y + S + 23), 0, 0.33, (200, 220, 255), 1)
            cv2.putText(img, f"t{d['truncated']:.2f} s{d['sharp_min']:.2f} c{d['crowd']:.2f}", (x + 3, y + S + 35), 0, 0.33, (200, 220, 255), 1)
        cv2.imwrite(a.sheet, img)


if __name__ == "__main__":
    main()

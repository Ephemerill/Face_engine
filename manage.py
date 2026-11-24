"""Gallery management.

    python manage.py list
    python manage.py enroll "Alice" photos/alice/*.jpg      # enroll / add photos to an identity
    python manage.py rename "Person 3" "Bob"
    python manage.py merge "Person 7" "Bob"                 # Person 7 was a duplicate of Bob
    python manage.py delete "Person 4"
    python manage.py export "Bob" out_dir                   # dump stored face chips
    python manage.py reembed                                # recompute embeddings after a model change
"""
import argparse
import glob
import logging
import sys
import warnings
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")


def _gallery(cfg):
    from faceengine.gallery import Gallery
    return Gallery(cfg.db_path)


def cmd_list(cfg, a):
    import datetime as dt
    g = _gallery(cfg)
    rows = g.listing()
    if not rows:
        print("gallery is empty")
    for i, name, auto, n, created, last, seen in rows:
        ls = dt.datetime.fromtimestamp(last).strftime("%Y-%m-%d %H:%M") if last else "-"
        print(f"{i:4d}  {name:24s} {n:3d} templates  {'(auto)' if auto else '      '}  last seen {ls}  x{seen}")


def cmd_enroll(cfg, a):
    from faceengine.faces import SCRFD, FaceEmbedder, align, assess_quality
    g = _gallery(cfg)
    files = [f for p in a.images for f in (glob.glob(p) or [p])]
    det = SCRFD(cfg.dev_face_det, cfg.face_det_size, 0.5)
    emb = FaceEmbedder(cfg)
    ident = g.find(a.name)
    if ident is None:
        ident = g.add_identity(a.name)
    added = 0
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"  skip {f}: unreadable")
            continue
        faces = det.detect(img)
        if not faces:
            print(f"  skip {f}: no face")
            continue
        face = max(faces, key=lambda x: (x.box[2] - x.box[0]) * (x.box[3] - x.box[1]))
        if len(faces) > 1:
            print(f"  {f}: {len(faces)} faces, using the largest")
        face.chip = align(img, face.kps)
        q = assess_quality(face)
        ada, arc, _ = emb.embed([face.chip])
        if g.count(ident):
            s = g.score_for(ident, ada[0], None if arc is None else arc[0])
            if s < cfg.t_keep:
                print(f"  warning {f}: low similarity ({s:.2f}) to existing templates of {a.name}")
        g.add_template(ident, ada[0], None if arc is None else arc[0], max(q, 0.6), face.chip, "photo", cfg.max_templates)
        added += 1
        print(f"  + {f} (quality {q:.2f})")
    print(f"{a.name}: added {added} templates (total {g.count(ident)})")


def cmd_rename(cfg, a):
    g = _gallery(cfg)
    i = g.find(a.old)
    if i is None:
        sys.exit(f"no identity '{a.old}'")
    g.rename(i, a.new)
    print(f"renamed {a.old} -> {a.new}")


def cmd_merge(cfg, a):
    g = _gallery(cfg)
    s, d = g.find(a.src), g.find(a.dst)
    if s is None or d is None:
        sys.exit("identity not found")
    g.merge(s, d)
    print(f"merged {a.src} into {a.dst}")


def cmd_delete(cfg, a):
    g = _gallery(cfg)
    i = g.find(a.name)
    if i is None:
        sys.exit(f"no identity '{a.name}'")
    g.delete(i)
    print(f"deleted {a.name}")


def cmd_export(cfg, a):
    g = _gallery(cfg)
    i = g.find(a.name)
    if i is None:
        sys.exit(f"no identity '{a.name}'")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, c in enumerate(g.chips(i)):
        cv2.imwrite(str(out / f"{k:03d}.jpg"), c)
    print(f"wrote {len(g.chips(i))} chips to {out}")


def cmd_reembed(cfg, a):
    from faceengine.faces import FaceEmbedder
    import numpy as np
    g = _gallery(cfg)
    emb = FaceEmbedder(cfg)
    rows = g.all_templates()
    for tid, _, jpg, _ in rows:
        chip = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        ada, arc, _ = emb.embed([chip])
        g.update_embeddings(tid, ada[0], None if arc is None else arc[0])
    g._load()
    print(f"re-embedded {len(rows)} templates")


def main():
    from faceengine.config import Config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="database path (default data/faces.db)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("enroll"); p.add_argument("name"); p.add_argument("images", nargs="+")
    p = sub.add_parser("rename"); p.add_argument("old"); p.add_argument("new")
    p = sub.add_parser("merge"); p.add_argument("src"); p.add_argument("dst")
    p = sub.add_parser("delete"); p.add_argument("name")
    p = sub.add_parser("export"); p.add_argument("name"); p.add_argument("out")
    sub.add_parser("reembed")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = Config()
    if a.db:
        cfg.db_path = a.db
    globals()[f"cmd_{a.cmd}"](cfg, a)


if __name__ == "__main__":
    main()

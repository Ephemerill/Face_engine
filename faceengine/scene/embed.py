"""Prompt embeddings for the editable vocabulary (docs/EXTENSIONS_SPEC.md §19.1, §19.3). Run as a subprocess:

    python -m faceengine.scene.embed text   --model M --terms "a,b" [--terms-file F.json] --out DIR
    python -m faceengine.scene.embed visual --model M --image still.jpg --box x1,y1,x2,y2 --out file.npy
                                            [--box-norm x1,y1,x2,y2 instead of --box]
    common: [--device cpu|cuda|N] [--threads N] [--imgsz 640] [--allow-install]

text    one embedding per term -> DIR/text_<sha1(model+term)[:12]>.npy, (D,) float32 L2-normalised
        (YOLOE.get_text_pe: needs the `clip` package + MobileCLIP). Terms whose file exists are skipped, so adding
        one word encodes only that word. --terms-file is a JSON list (for terms containing commas).
visual  the visual-prompt embedding of one box (pixels on the still) -> file.npy, (D,) float32 L2-normalised
        (YOLOEVP{Detect,Seg}Predictor.get_vpe, as YOLOE.predict(visual_prompts=..., refer_image=...) does; no clip).

The device defaults to the CPU (cfg.vocab_embed_device) so the 4 GB card is never touched. Downloads (the .pt, the
MobileCLIP weights) land in models/_cache/yoloe and the .pt is moved to models/, as in scene.export.

Prints one JSON line {"ok": true, "files": {...}, "dim": D, "s": seconds} on stdout.
Exit codes (as scene.export, §10.2): 0 ok, 1 error, 2 bad arguments / unreadable image / bad box, 3 clip missing.
Ultralytics .pt loading unpickles: this runs only from setup and the vocabulary rebuilder, never in the live app.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from ..config import MODELS
from .vocab import CLIP_INSTALL_CMD, l2n, save_vector, text_emb_name

log = logging.getLogger("faceengine.embed")

WORK = MODELS / "_cache" / "yoloe"
EXIT_OK, EXIT_ERROR, EXIT_BAD_INPUT, EXIT_CLIP = 0, 1, 2, 3


class BadInput(ValueError):
    pass


def _terms(args) -> list[str]:
    out: list[str] = []
    if args.terms:
        out += [t.strip() for t in args.terms.split(",")]
    if args.terms_file:
        data = json.loads(Path(args.terms_file).read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise BadInput("--terms-file must hold a JSON list of strings")
        out += [str(t).strip() for t in data]
    seen: set[str] = set()
    terms = []
    for t in out:
        t = " ".join(t.split())
        if t and t not in seen:
            seen.add(t)
            terms.append(t)
    if not terms:
        raise BadInput("no terms given")
    return terms


def _box(s: str) -> list[float]:
    try:
        b = [float(v) for v in s.split(",")]
    except ValueError:
        raise BadInput(f"bad box {s!r}: expected x1,y1,x2,y2") from None
    if len(b) != 4:
        raise BadInput(f"bad box {s!r}: expected x1,y1,x2,y2")
    return b


def _device(d: str) -> str:
    d = (d or "cpu").strip().lower()
    if d in ("cuda", "gpu"):
        return "0"
    return d.removeprefix("cuda:")


def _prepare(args) -> None:
    """Working directory + env for Ultralytics (downloads land in models/_cache/yoloe), torch threads."""
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)
    os.environ["YOLO_AUTOINSTALL"] = "true" if args.allow_install else "false"
    os.environ.setdefault("YOLO_VERBOSE", "false")
    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)


def _load_model(model: str, device: str):
    from ultralytics import YOLOE
    pt = MODELS / f"{model}.pt"
    if pt.exists():
        m = YOLOE(str(pt))
    else:
        m = YOLOE(f"{model}.pt")                    # downloads into the cwd (models/_cache/yoloe)
        got = Path.cwd() / f"{model}.pt"
        if got.exists() and not pt.exists():
            try:
                shutil.move(str(got), str(pt))
            except OSError as e:
                log.warning("could not move %s to models/: %s", got.name, e)
    if device != "cpu":
        m.model.to("cuda:" + device if device.isdigit() else device)
    m.model.eval()
    return m


def run_text(args) -> dict:
    terms = _terms(args)
    out = Path(args.out)
    files = {t: str(out / text_emb_name(args.model, t)) for t in terms}
    todo = [t for t in terms if not Path(files[t]).is_file()]
    if todo:
        if not args.allow_install:
            try:
                import clip  # noqa: F401
            except ImportError:
                print("the text model needs the clip package; install it with:\n  " + CLIP_INSTALL_CMD,
                      file=sys.stderr)
                raise SystemExit(EXIT_CLIP) from None
        _prepare(args)
        m = _load_model(args.model, _device(args.device))
        pe = m.get_text_pe(todo)                    # (1, N, D), already L2-normalised by the head
        arr = pe.detach().float().cpu().numpy().reshape(len(todo), -1)
        for t, v in zip(todo, arr):
            save_vector(files[t], l2n(v))
        dim = int(arr.shape[1])
    else:
        from .vocab import load_vector
        dim = int(load_vector(files[terms[0]]).shape[0])
    return {"ok": True, "files": files, "computed": todo, "dim": dim}


def _read_image(path: str) -> np.ndarray:
    import cv2
    try:
        buf = np.fromfile(path, np.uint8)            # non-ASCII Windows paths: cv2.imread cannot open them
    except OSError as e:
        raise BadInput(f"cannot read image: {e}") from None
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if img is None:
        raise BadInput("cannot decode image")
    return img


def visual_embedding(m, img: np.ndarray, box_px, device: str = "cpu", imgsz: int = 640) -> np.ndarray:
    """(D,) unit embedding of the object in `box_px` (xyxy pixels on the BGR `img`): the predictor setup of
    YOLOE.predict(visual_prompts=..., refer_image=...) (ultralytics 8.4.216 model.py:503-563), without the
    prediction pass that follows it there."""
    from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor
    task = getattr(m.model, "task", None) or m.task
    cls = YOLOEVPSegPredictor if task == "segment" else YOLOEVPDetectPredictor
    overrides = {**m.overrides, "task": task, "mode": "predict", "save": False, "batch": 1, "verbose": False,
                 "device": device, "imgsz": imgsz}
    pred = cls(overrides=overrides, _callbacks=m.callbacks)
    pred.set_prompts({"bboxes": np.asarray([box_px], np.float32), "cls": np.asarray([0])})
    pred.setup_model(model=m.model, verbose=False)
    vpe = pred.get_vpe(img)                          # (1, 1, D)
    return l2n(vpe.detach().float().cpu().numpy().reshape(-1))


def run_visual(args) -> dict:
    img = _read_image(args.image)
    h, w = img.shape[:2]
    if args.box:
        b = _box(args.box)
    elif args.box_norm:
        n = _box(args.box_norm)
        b = [n[0] * w, n[1] * h, n[2] * w, n[3] * h]
    else:
        raise BadInput("give --box (pixels) or --box-norm")
    x1, y1, x2, y2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
    if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
        raise BadInput(f"box {b} is outside the {w}x{h} image")
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise BadInput("box is too small")
    _prepare(args)
    dev = _device(args.device)
    m = _load_model(args.model, dev)
    v = visual_embedding(m, img, [x1, y1, x2, y2], device=dev, imgsz=args.imgsz)
    save_vector(args.out, v)
    return {"ok": True, "files": {"visual": str(Path(args.out))}, "dim": int(v.shape[0]),
            "box": [round(x, 1) for x in (x1, y1, x2, y2)]}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m faceengine.scene.embed", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="YOLOE model name, e.g. yoloe-26s-seg")
    common.add_argument("--device", default="cpu", help="cpu (default) | cuda | <gpu index>")
    common.add_argument("--threads", type=int, default=2, help="torch CPU threads (0 = torch default)")
    common.add_argument("--imgsz", type=int, default=640)
    common.add_argument("--allow-install", action="store_true", help="let Ultralytics install missing packages")
    t = sub.add_parser("text", parents=[common], help="text prompt embeddings (needs clip)")
    t.add_argument("--terms", default="", help='comma list, e.g. "pizza box,red mug"')
    t.add_argument("--terms-file", default="", help="JSON list of terms")
    t.add_argument("--out", required=True, help="output directory")
    v = sub.add_parser("visual", parents=[common], help="visual prompt embedding of one box (no clip)")
    v.add_argument("--image", required=True)
    v.add_argument("--box", default="", help="x1,y1,x2,y2 in pixels of the image")
    v.add_argument("--box-norm", default="", help="x1,y1,x2,y2 normalised to the image")
    v.add_argument("--out", required=True, help="output .npy file")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args.out = str(Path(args.out).resolve())          # before _prepare changes the cwd
    if getattr(args, "image", None):
        args.image = str(Path(args.image).resolve())
    if getattr(args, "terms_file", None):
        args.terms_file = str(Path(args.terms_file).resolve())
    t0 = time.perf_counter()
    try:
        res = run_text(args) if args.cmd == "text" else run_visual(args)
    except SystemExit as e:
        return int(e.code or 0)
    except BadInput as e:
        print(f"bad input: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception as e:                            # noqa: BLE001 - the exit code carries the failure
        log.exception("embedding failed")
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_ERROR
    res["s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(res, ensure_ascii=False))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

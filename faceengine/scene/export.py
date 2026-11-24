"""Export YOLOE-26 seg with a baked-in vocabulary to ONNX + sidecar [+ TensorRT engine] (docs/EXTENSIONS_SPEC.md §10.2,
§19.3). Always run as a SUBPROCESS: it imports torch + Ultralytics, which the live app never does.

    python -m faceengine.scene.export --model yoloe-26s-seg --vocab "door,cell phone,..." --size 640x384
                                      [--build-trt] [--allow-install]
    python -m faceengine.scene.export --model yoloe-26s-seg --embeddings vocab.npz --stem yoloe-26s-seg_v<hash>
                                      --size 640x384

Text vocabulary: the prompt embeddings are computed once with the text model (needs the `clip` package) and cached
as models/_cache/yoloe/<model>_v<vocab_hash>.npz, so a re-export at another size needs no text model.
--embeddings NPZ: names + embeddings arrays ((N, D) or (1, N, D) float; the Ultralytics prompt-embedding layout is
accepted too); `set_classes(names, emb)` is used, so neither the text model nor clip is needed. This is the path
the VocabRebuilder uses for custom words and drag-a-box (visual) prompts.
--stem: the ONNX file stem (it must carry VocabStore.active_hash()); "_<w>x<h>" is appended if it is not already
there. Without it the stem is detector.onnx_stem(model, vocab_hash(names), w, h).

Output: models/_cache/onnx/<stem>.onnx and <stem>.json (the sidecar the detector validates against).
Exit codes: 0 ok, 1 error, 3 clip missing (the install command is printed), 4 bad output layout.

Ultralytics `.pt` loading unpickles the checkpoint: this happens only here and in setup_models.py, never at runtime.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..config import MODELS
from .decode import check_layout
from .detector import load_error_reason, onnx_dir, onnx_path, onnx_stem, sidecar_path
from .types import vocab_hash

log = logging.getLogger("faceengine.scene.export")

CLIP_PKG = "git+https://github.com/ultralytics/CLIP.git"
CLIP_CMD = rf"uv pip install --python .venv\Scripts\python.exe {CLIP_PKG}"
EXIT_OK, EXIT_ERROR, EXIT_CLIP, EXIT_LAYOUT = 0, 1, 3, 4
_DTYPES = {1: "float32", 10: "float16", 11: "float64", 6: "int32", 7: "int64"}


def work_dir() -> Path:
    return MODELS / "_cache" / "yoloe"


def parse_size(s: str) -> tuple[int, int]:
    a, _, b = s.lower().partition("x")
    w, h = int(a), int(b)
    if w <= 0 or h <= 0 or w % 32 or h % 32:
        raise ValueError(f"--size {s!r}: both sides must be positive multiples of 32")
    return w, h


def full_stem(stem: str, w: int, h: int) -> str:
    """`stem` with the "_<w>x<h>" suffix the detector's file selection relies on."""
    suffix = f"_{w}x{h}"
    return stem if stem.endswith(suffix) else stem + suffix


def hash_of_stem(stem: str, model: str, w: int, h: int) -> str | None:
    """The vocabulary hash inside "<model>_v<hash>_<w>x<h>", or None for another layout."""
    pre, suf = f"{model}_v", f"_{w}x{h}"
    if stem.startswith(pre) and stem.endswith(suf) and len(stem) > len(pre) + len(suf):
        return stem[len(pre):-len(suf)]
    return None


def load_embeddings(path: Path) -> tuple[list[str], np.ndarray]:
    """(names, (1, N, D) float32) from an NPZ with `names` + `embeddings`. No pickles."""
    with np.load(path, allow_pickle=False) as d:
        if "names" not in d.files or "embeddings" not in d.files:
            raise ValueError(f"{path.name}: needs 'names' and 'embeddings' arrays (has {d.files})")
        names = [str(n) for n in np.asarray(d["names"]).reshape(-1).tolist()]
        emb = np.asarray(d["embeddings"], np.float32)
    if emb.ndim == 2:
        emb = emb[None]
    if emb.ndim != 3 or emb.shape[0] != 1 or emb.shape[1] != len(names):
        raise ValueError(f"{path.name}: embeddings {emb.shape} do not match {len(names)} names")
    if not np.isfinite(emb).all():
        raise ValueError(f"{path.name}: non-finite embeddings")
    if len(set(names)) != len(names) or not all(names):
        raise ValueError(f"{path.name}: names must be unique and non-empty")
    return names, np.ascontiguousarray(emb)


def inspect_onnx(path: Path) -> tuple[list[int], list[dict]]:
    """(input shape, [{name, shape, dtype}]) of an ONNX, without loading external data."""
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    init = {i.name for i in m.graph.initializer}
    inp = [i for i in m.graph.input if i.name not in init][0]
    in_shape = [int(d.dim_value) for d in inp.type.tensor_type.shape.dim]
    outs = []
    for o in m.graph.output:
        tt = o.type.tensor_type
        outs.append({"name": o.name, "shape": [int(d.dim_value) for d in tt.shape.dim],
                     "dtype": _DTYPES.get(tt.elem_type, str(tt.elem_type))})
    return in_shape, outs


def layout_error(in_shape: list[int], outs: list[dict], w: int, h: int) -> str | None:
    """None if the export is the (1, 300, 38) end-to-end seg head [+ (1, 32, h/4, w/4) prototypes], float."""
    if in_shape != [1, 3, h, w]:
        return f"input {in_shape}, expected [1, 3, {h}, {w}]"
    det = [o for o in outs if len(o["shape"]) == 3]
    proto = [o for o in outs if len(o["shape"]) == 4]
    if len(det) != 1 or len(proto) > 1 or len(outs) != len(det) + len(proto):
        return f"outputs {[o['shape'] for o in outs]}"
    if det[0]["shape"] != [1, 300, 38]:
        return f"detections {det[0]['shape']}, expected [1, 300, 38] (end-to-end head)"
    bad = check_layout(det[0]["shape"], proto[0]["shape"] if proto else None, w, h)
    if bad:
        return bad
    for o in outs:
        if o["dtype"] not in ("float32", "float16"):
            return f"output {o['name']} is {o['dtype']}"
    return None


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _have_clip() -> bool:
    try:
        import clip  # noqa: F401
        return True
    except ImportError:
        return False


def install_clip() -> bool:
    """Install the `clip` package into this interpreter (uv first, then pip). True on success."""
    cmds = []
    uv = shutil.which("uv")
    if uv:
        cmds.append([uv, "pip", "install", "--python", sys.executable, CLIP_PKG])
    cmds.append([sys.executable, "-m", "pip", "install", CLIP_PKG])
    for cmd in cmds:
        print("  installing clip:", " ".join(cmd[:4]), "...", flush=True)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"  [warn] {e}")
            continue
        if r.returncode == 0:
            import importlib
            importlib.invalidate_caches()
            if _have_clip():
                return True
        print("  [warn] " + (r.stderr or r.stdout).strip().splitlines()[-1][:200] if (r.stderr or r.stdout) else "")
    return False


def ensure_pt(model: str) -> Path:
    """models/<model>.pt, downloading it (into the cwd, then moved) like setup_models.get_yolo."""
    pt = MODELS / f"{model}.pt"
    if pt.exists():
        return pt
    from ultralytics import YOLOE
    m = YOLOE(f"{model}.pt")
    src = Path(getattr(m, "ckpt_path", None) or f"{model}.pt")
    if src.exists() and src.resolve() != pt.resolve():
        MODELS.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), pt)
    if not pt.exists():
        raise FileNotFoundError(f"{pt} (download failed)")
    return pt


def export(model: str, names: list[str] | None, w: int, h: int, embeddings: Path | None = None,
           stem: str | None = None, allow_install: bool = False, device: str = "cpu") -> tuple[int, Path | None]:
    """Steps 1-5 of §10.2. Returns (exit code, onnx path)."""
    wd = work_dir()
    wd.mkdir(parents=True, exist_ok=True)
    os.chdir(wd)                                     # Ultralytics downloads (.pt, text model weights) land here
    os.environ["YOLO_AUTOINSTALL"] = "true" if allow_install else "false"
    emb = None
    if embeddings is not None:
        e_names, emb = load_embeddings(embeddings)
        if names and names != e_names:
            print(f"[error] --vocab {names} differs from the names in {embeddings.name} {e_names}")
            return EXIT_ERROR, None
        names = e_names
    if not names:
        print("[error] empty vocabulary")
        return EXIT_ERROR, None
    vh = vocab_hash(names)
    stem = full_stem(stem, w, h) if stem else onnx_stem(model, vh, w, h)
    file_hash = hash_of_stem(stem, model, w, h) or vh
    out = onnx_path(stem)
    pt = ensure_pt(model)
    import torch
    from ultralytics import YOLOE
    # the work copy keeps the checkpoint's file name (the prompt-embedding NPZ is bound to it), in its own folder
    # so the export (written next to the .pt) cannot collide with another one
    job = wd / f"job_{stem}_{os.getpid()}"
    job.mkdir(parents=True, exist_ok=True)
    work_pt = job / pt.name
    shutil.copy(pt, work_pt)
    try:
        m = YOLOE(str(work_pt))
        if emb is not None:
            m.set_classes(names, torch.from_numpy(emb))
        else:
            npz = wd / f"{model}_v{vh}.npz"
            if npz.exists():
                m.load_prompt_embeddings(npz)
            else:
                if not _have_clip():
                    if not (allow_install and install_clip()):
                        print("[error] the text model needs the `clip` package. Install it with:")
                        print(f"    {CLIP_CMD}")
                        return EXIT_CLIP, None
                m.set_classes(names)                 # computes the text prompt embeddings
                m.save_prompt_embeddings(npz)
                print(f"  text embeddings cached: {npz.name}")
        made = Path(m.export(format="onnx", imgsz=[h, w], nms=False, simplify=True, device=device))
        in_shape, outs = inspect_onnx(made)
        bad = layout_error(in_shape, outs, w, h)
        if bad:
            print(f"[error] unexpected detector layout: {bad}")
            return EXIT_LAYOUT, None
        onnx_dir().mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".onnx.tmp")
        shutil.move(str(made), tmp)
        os.replace(tmp, out)
    finally:
        shutil.rmtree(job, ignore_errors=True)
    import ultralytics
    sidecar = {"model": model, "names": list(names), "vocab_hash": file_hash, "input": in_shape, "outputs": outs,
               "ultralytics": ultralytics.__version__, "created": time.time(),
               "source": "embeddings" if emb is not None else "text"}
    _write_json(sidecar_path(out), sidecar)
    print(f"[ok] {out.name} + {sidecar_path(out).name} ({len(names)} classes, outputs "
          f"{[o['shape'] for o in outs]})")
    return EXIT_OK, out


def build_trt(onnx: Path, w: int, h: int) -> int:
    """Step 6: compile (and cache) the TensorRT FP16 engine while the pipeline is not running."""
    from ..backends import Model
    try:
        m = Model(onnx, "trt:0", (1, 3, h, w), batch_outputs=False, name=onnx.stem)
        outs = m.image(np.zeros((h, w, 3), np.uint8), 0.0, 1 / 255.0)
    except Exception as e:
        print(f"[warn] TensorRT build failed: {load_error_reason(e)} (OpenVINO is used instead)")
        return EXIT_ERROR
    print(f"[ok] TensorRT engine on {m.device}: outputs {[tuple(o.shape) for o in outs]}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m faceengine.scene.export", description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="yoloe-26s-seg")
    ap.add_argument("--vocab", default="", help="comma-separated class prompts")
    ap.add_argument("--embeddings", default="", help="NPZ with names + embeddings (no text model needed)")
    ap.add_argument("--stem", default="", help="ONNX stem (carries the vocabulary hash); _WxH is appended")
    ap.add_argument("--size", default="640x384", help="network input WxH (multiples of 32)")
    ap.add_argument("--build-trt", action="store_true", help="also build the TensorRT FP16 engine")
    ap.add_argument("--allow-install", action="store_true", help="install clip / let Ultralytics auto-install")
    ap.add_argument("--device", default="cpu", help="torch device for the export (cpu protects the 4 GB card)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        w, h = parse_size(a.size)
        names = [s.strip() for s in a.vocab.split(",") if s.strip()]
        if len(set(names)) != len(names):
            names = list(dict.fromkeys(names))
        code, out = export(a.model, names or None, w, h, Path(a.embeddings).resolve() if a.embeddings else None,
                           a.stem or None, a.allow_install, a.device)
    except Exception as e:
        log.exception("export failed")
        print(f"[error] export failed: {str(e).splitlines()[0][:200] if str(e) else type(e).__name__}")
        return EXIT_ERROR
    if code != EXIT_OK or out is None:
        return code
    if a.build_trt:
        return build_trt(out, w, h)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())

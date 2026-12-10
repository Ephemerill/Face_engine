"""Download, convert and compile every model the engine needs.

    python setup_models.py               # everything (default YOLO: Config().yolo_model, yolo26l-pose)
    python setup_models.py --yolo yolo26x-pose                   # another body detector size
    python setup_models.py --skip-yolo --yoloe yoloe-26n-seg     # smaller scene detector
    python setup_models.py --skip-yoloe                          # no scene (object) detector

Produces in ./models:
    yolo26*-pose.engine         person detector + 17 keypoints (TensorRT FP16, RTX GPU)
    scrfd_10g.onnx              face detector w/ 5 landmarks (InsightFace SCRFD-10GF)
    adaface_ir101_wf12m.onnx    face recogniser #1 (AdaFace IR-101, WebFace12M)
    arcface_r100_glint360k.onnx face recogniser #2 (ArcFace R100, Glint360K)  [score fusion]
    osnet_ain_x1_0.onnx         person re-identification (OSNet-AIN, MSMT17+Duke+CUHK03)
    yoloe-26s-seg.pt            open-vocabulary scene detector (objects, doors, furniture), exported to
                                _cache/onnx/yoloe-26s-seg_v<hash>_<w>x<h>.onnx + .json [+ _cache/trt engine]

Downloads are only parsed with safe loaders (weights_only=True / ONNX protobuf), except the Ultralytics `.pt`
checkpoints (YOLO pose, YOLOE), whose loading unpickles: that happens only here and in the scene export / embedding
subprocesses, never in the running app.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
DL = MODELS / "_dl"


def _download(url: str, dst: Path):
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    return dst


def _hf(repo: str, filename: str, sub: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, filename, local_dir=str(DL / sub)))


def get_insightface():
    z = _download("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", DL / "buffalo_l.zip")
    out = DL / "buffalo_l"
    if not (out / "det_10g.onnx").exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
    dst = MODELS / "scrfd_10g.onnx"
    if not dst.exists():
        shutil.copy(out / "det_10g.onnx", dst)
    print(f"[ok] {dst.name}")


def get_glint():
    dst = MODELS / "arcface_r100_glint360k.onnx"
    if not dst.exists():
        p = _hf("immich-app/antelopev2", "recognition/model.onnx", "antelopev2")
        shutil.copy(p, dst)
    print(f"[ok] {dst.name}")


def _export(model, dummy, dst: Path, in_name: str, out_name: str):
    import torch
    torch.onnx.export(model, dummy, str(dst), input_names=[in_name], output_names=[out_name],
                      dynamic_axes={in_name: {0: "batch"}, out_name: {0: "batch"}},
                      opset_version=17, dynamo=False)


def _verify(model, dummy, dst: Path, tol=1e-3):
    import onnxruntime as ort
    import torch
    with torch.no_grad():
        ref = model(dummy).numpy()
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})[0]
    cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))
    print(f"  verify {dst.name}: min cosine(torch, onnx) = {cos.min():.6f}")
    assert cos.min() > 1 - tol, "ONNX export mismatch"


def get_adaface():
    dst = MODELS / "adaface_ir101_wf12m.onnx"
    if not dst.exists():
        import torch
        from faceengine.archs.iresnet import load_adaface_ir101
        p = _hf("minchul/cvlface_adaface_ir101_webface12m", "pretrained_model/model.pt", "adaface")
        model = load_adaface_ir101(str(p))
        dummy = torch.randn(2, 3, 112, 112)
        _export(model, dummy, dst, "input", "embedding")
        _verify(model, dummy, dst)
    print(f"[ok] {dst.name}")


def get_osnet():
    dst = MODELS / "osnet_ain_x1_0.onnx"
    if not dst.exists():
        import torch
        from faceengine.archs.osnet import load_osnet_ain_x1_0
        p = _hf("LibreYOLO/LibreReID-osnet", "osnet_ain_x1_0.pt", "osnet")
        model = load_osnet_ain_x1_0(str(p))
        dummy = torch.randn(2, 3, 256, 128)
        _export(model, dummy, dst, "input", "feature")
        _verify(model, dummy, dst)
    print(f"[ok] {dst.name}")


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dst: Path, sha256: str) -> Path:
    """Download to models/_dl and check the hash recorded when the file was vetted."""
    _download(url, dst)
    got = _sha256(dst)
    if got != sha256:
        dst.unlink()
        raise RuntimeError(f"{dst.name}: hash mismatch (got {got[:16]}..., expected {sha256[:16]}...)")
    return dst


def get_scrfd_34g():
    """SCRFD-34GF with landmarks (WIDER FACE val at 960: 94.9 / 94.4 / 89.9 on our harness)."""
    dst = MODELS / "scrfd_34g.onnx"
    if not dst.exists():
        p = _fetch("https://huggingface.co/immich-app/scrfd_34g_gnkps/resolve/main/detection/model.onnx",
                   DL / "scrfd_34g" / "model.onnx", "aa19f0e7f4d120d4cf990086639ab74a0136adceaebd232e0dc4745e0cfd4257")
        shutil.copy(p, dst)       # fixed 640x640 export; per-size copies are made on demand (backends.specialize_onnx)
    print(f"[ok] {dst.name}")


def get_quality_models():
    """Template-quality models: eDifFIQA(L) utility, OFIQ occlusion segmentation, BiSeNet face parser."""
    dst = MODELS / "ediffiqa_L.onnx"
    if not dst.exists():
        import torch
        from faceengine.archs.insight_iresnet import load_ediffiqa
        p = _fetch("https://huggingface.co/LSIbabnikz/eDifFIQA_L/resolve/main/pytorch_model.bin",
                   DL / "fiqa" / "ediffiqa_L.bin", "c288595028e9007eaad58b104938dce1fd4b95eefd567b571e0281a73e356063")
        model = load_ediffiqa(str(p))          # weights_only load into our own IResNet-100 implementation
        dummy = torch.randn(2, 3, 112, 112)
        _export(model, dummy, dst, "input", "quality")
        print(f"  exported {dst.name}")
    print(f"[ok] {dst.name}")

    dst = MODELS / "ofiq_occlusion.onnx"
    if not dst.exists():
        # one member of the ISO/IEC 29794-5 reference implementation's model bundle (422 MB zip)
        z = _download("https://standards.iso.org/iso-iec/29794/-5/ed-1/en/OFIQ-MODELS.zip", DL / "OFIQ-MODELS.zip")
        member = "models/face_occlusion_segmentation/face_occlusion_segmentation_ort.onnx"
        with zipfile.ZipFile(z) as f, open(dst, "wb") as out:
            shutil.copyfileobj(f.open(member), out)
        if _sha256(dst) != "e847464bd8c0c596e8921c18d303fc6bf0ddb4a127ba4d1213c19701ed8790d0":
            dst.unlink()
            raise RuntimeError("ofiq_occlusion.onnx: hash mismatch")
    print(f"[ok] {dst.name}")

    dst = MODELS / "faceparse_r18.onnx"
    if not dst.exists():
        p = _fetch("https://github.com/yakhyo/face-parsing/releases/download/v0.0.2/resnet18.onnx",
                   DL / "faceparse" / "resnet18.onnx", "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f")
        shutil.copy(p, dst)
    print(f"[ok] {dst.name}")


def get_yolo(name: str, imgsz: int):
    """YOLO26-pose as a TensorRT FP16 engine using its NMS-free end-to-end head.

    `nms=False` is what selects that head in this Ultralytics version; the default export silently falls
    back to the one-to-many head + classical NMS, which merges overlapping people (e.g. a hug).
    The engine is named <name>-e2e.engine so an older non-end-to-end export is never picked up by mistake.
    """
    engine = MODELS / f"{name}-e2e.engine"
    if engine.exists():
        print(f"[ok] {engine.name}")
        return
    from ultralytics import YOLO
    pt = MODELS / f"{name}.pt"
    if not pt.exists():
        m = YOLO(f"{name}.pt")  # ultralytics downloads into CWD
        src = Path(m.ckpt_path if hasattr(m, "ckpt_path") and m.ckpt_path else f"{name}.pt")
        if src.resolve() != pt.resolve():
            shutil.move(str(src), pt)
    e2e_pt = MODELS / f"{name}-e2e.pt"
    if not e2e_pt.exists():
        shutil.copy(pt, e2e_pt)
    model = YOLO(str(e2e_pt))
    if _cuda_available():
        try:
            out = model.export(format="engine", half=True, imgsz=imgsz, device=0, workspace=2, simplify=True, nms=False)
            print(f"[ok] {Path(out).name} (TensorRT FP16, end-to-end)")
            return
        except Exception as e:  # keep going: the runtime falls back to OpenVINO / PyTorch
            print(f"[warn] TensorRT export failed ({e}); exporting OpenVINO instead")
    else:
        print("  no NVIDIA GPU: exporting the body detector for OpenVINO (Intel iGPU / NPU / CPU)")
    ov_dir = MODELS / f"{name}-e2e_openvino_model"
    if ov_dir.exists():
        print(f"[ok] {ov_dir.name}")
        return
    out = model.export(format="openvino", half=True, imgsz=imgsz, nms=False)
    print(f"[ok] {Path(out).name} (OpenVINO FP16, end-to-end)")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _run_module(module: str, args: list[str], timeout: float = 3600.0) -> tuple[int, str]:
    """`python -m <module> <args>` from the repo root, its output streamed through. (exit code, output tail)"""
    cmd = [sys.executable, "-m", module, *args]
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return 1, f"{module} timed out after {timeout:.0f} s"
    except OSError as e:
        return 1, str(e)
    out = (r.stdout or "") + (r.stderr or "")
    for line in out.splitlines():
        if line.startswith(("[ok]", "[warn]", "[error]", "  ")) or "uv pip install" in line:
            print("  " + line.strip())
    return r.returncode, out[-600:]


def _ensure_clip() -> bool:
    """The text model needs the `clip` package (§19.1); installed with uv (or pip) when missing."""
    try:
        import clip  # noqa: F401
        return True
    except ImportError:
        pass
    from faceengine.scene.export import CLIP_CMD, install_clip
    if install_clip():
        print("  [ok] clip installed")
        return True
    print(f"  [warn] clip is not installed; custom words need it: {CLIP_CMD}")
    return False


def _precompute_catalog(cfg, model: str) -> None:
    """Text embeddings of the whole built-in catalog, so toggling a built-in never needs the text model at
    runtime (§19.1). Cached per term in models/_cache/yoloe/pe (only missing terms are encoded)."""
    from faceengine.scene.types import _unique, required_names, scene_vocab_list
    try:
        from faceengine.scene.vocab import PE_DIR
    except Exception as e:  # the editable vocabulary is optional
        print(f"  [warn] vocabulary module unavailable ({e}); catalog embeddings skipped")
        return
    terms = _unique(scene_vocab_list(cfg) + required_names(cfg))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(terms, f)
        tf = f.name
    try:
        code, tail = _run_module("faceengine.scene.embed", ["text", "--model", model, "--terms-file", tf, "--out",
                                                             str(PE_DIR), "--device", str(cfg.vocab_embed_device)])
    finally:
        Path(tf).unlink(missing_ok=True)
    if code == 0:
        print(f"  [ok] text embeddings for {len(terms)} catalog entries")
    else:
        last = tail.strip().splitlines()[-1] if tail.strip() else ""
        print(f"  [warn] catalog embeddings failed (exit {code}): {last}")


def _build_runtime_vocab(cfg, size: tuple[int, int], build_trt: bool) -> bool | None:
    """Export the vocabulary the app will actually run (VocabStore.active(), data/vocab/vocab.json or its
    defaults) under its active_hash() stem, with the TensorRT engine. None if the editable vocabulary is
    unavailable, else success."""
    try:
        from faceengine.scene.rebuild import VocabRebuilder
        from faceengine.scene.vocab import VocabStore
    except Exception as e:
        print(f"  [warn] vocabulary modules unavailable ({e}); exporting the default list only")
        return None
    from faceengine.scene.detector import onnx_stem, trt_engine_path
    store = VocabStore(cfg)                  # reads data/vocab/vocab.json (or the defaults); writes nothing
    rb = VocabRebuilder(cfg, store, size=size)
    if build_trt:                            # an engine already built for this exact list is kept
        eng = trt_engine_path(onnx_stem(cfg.scene_model, store.active_hash(), *size), *size)
        build_trt = eng is None or not eng.exists()
    rb.request(trt=build_trt)
    rb.step()
    st = rb.status()
    if st["state"] == "ready":
        print(f"  [ok] active object list: {len(st['names'])} classes (hash {st['hash']})")
        return True
    print(f"  [warn] active object list not built ({st['state']}: {st['last_error'] or st['text']})")
    return False


def get_yoloe(model: str, vocab: list[str], size: tuple[int, int], build_trt: bool = True, cfg=None) -> bool:
    """Open-vocabulary scene detector (YOLOE-26 seg, docs/EXTENSIONS_SPEC.md §10.2, §19).

    1. clip for the text model (installed with uv when missing);
    2. text embeddings of the whole built-in catalog (so toggling a built-in needs no text model at runtime);
    3. ONNX + sidecar of the default vocabulary `vocab` (the detector's fallback while a rebuild runs);
    4. the app's active vocabulary (VocabStore) under its own stem, with the TensorRT engine.
    Each step runs in a subprocess; a failure is reported, never fatal."""
    from faceengine.config import Config
    cfg = cfg or Config()
    w, h = size
    t0 = time.perf_counter()
    try:
        has_clip = _ensure_clip()
        if has_clip:
            _precompute_catalog(cfg, model)
        runtime = _build_runtime_vocab(cfg, size, build_trt) if has_clip else None
        from faceengine.scene.detector import onnx_path, onnx_stem, sidecar_path, trt_engine_path
        from faceengine.scene.types import vocab_hash
        stem = onnx_stem(model, vocab_hash(vocab), w, h)
        want_trt = build_trt and runtime is None
        eng = trt_engine_path(stem, w, h)
        if onnx_path(stem).exists() and sidecar_path(onnx_path(stem)).exists() and \
                (not want_trt or (eng is not None and eng.exists())):
            code = 0
            print(f"  [ok] {stem}.onnx (cached)")
        else:
            code, _ = _run_module("faceengine.scene.export",
                                  ["--model", model, "--vocab", ",".join(vocab), "--size", f"{w}x{h}",
                                   "--allow-install"] + (["--build-trt"] if want_trt else []))
    except Exception as e:  # the scene detector is optional
        print(f"[warn] scene detector not built ({type(e).__name__}: {e})")
        return False
    if code == 0 and runtime is not False:
        print(f"[ok] scene detector {model} {w}x{h} ({time.perf_counter() - t0:.0f} s)")
        return True
    why = {3: "clip missing", 4: "unexpected model layout"}.get(code, f"exit {code}") if code else "active list failed"
    print(f"[warn] scene detector not built ({why}); objects/places detection stays off until it is")
    return False


def main():
    ap = argparse.ArgumentParser()
    from faceengine.config import Config as _Cfg
    ap.add_argument("--yolo", default=_Cfg().yolo_model, help="yolo26{n,s,m,l,x}-pose (default: the configured one)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--skip-yolo", action="store_true")
    ap.add_argument("--yoloe", default=None, help="scene detector (default: Config().scene_model)")
    ap.add_argument("--skip-yoloe", action="store_true", help="skip the open-vocabulary scene detector")
    ap.add_argument("--yoloe-no-trt", action="store_true", help="scene detector: ONNX only (OpenVINO), no TensorRT")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT))
    get_insightface()
    get_glint()
    get_adaface()
    get_osnet()
    get_scrfd_34g()
    get_quality_models()
    if not a.skip_yolo:
        get_yolo(a.yolo, a.imgsz)
    if not a.skip_yoloe:
        from faceengine.config import Config
        from faceengine.scene.decode import input_size
        from faceengine.scene.types import default_active_names
        cfg = Config()
        if a.yoloe:
            cfg.scene_model = a.yoloe
        get_yoloe(cfg.scene_model, default_active_names(cfg),
                  input_size(cfg.cam_width, cfg.cam_height, cfg.scene_imgsz),
                  build_trt=not a.yoloe_no_trt and _cuda_available(), cfg=cfg)
    print("All models ready.")


if __name__ == "__main__":
    main()

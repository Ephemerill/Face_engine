"""Open-vocabulary scene detector: YOLOE-26 seg with the vocabulary baked in at export (docs/EXTENSIONS_SPEC.md §10.1,
§10.3, §19.2).

    det = SceneDetector(cfg, frame_w, frame_h, vocab)      # raises SceneUnavailable(state, reason)
    objects, masks = det.detect(frame_bgr, masks=False)

File selection. The ONNX lives at CACHE/onnx/<stem>.onnx with a sidecar <stem>.json written by scene/export.py, where
stem = onnx_stem(model, vocab.active_hash(), w, h) and (w, h) = input_size(frame, scene_imgsz). If the exact shape
is missing, any shape with the same hash is used (the frame is letterboxed into it). If the active vocabulary has
no export yet (a VocabRebuilder is still building it), the default vocabulary's export (StaticVocab.from_cfg), else
the whole catalog's (StaticVocab.catalog), is used and `stale` is set.

Device policy. dev_scene is tried left to right (backends.Model). Without the TensorRT engine file for the stem,
and with scene_build_live off, the TensorRT entries are dropped: no live 1 GiB-workspace build on the 4 GB card.
OpenVINO on the iGPU compiles in seconds. ort:cpu is appended after ov:CPU (OpenVINO CPU cannot compile the
end-to-end head). A load failure's reason lists every device's error.

The vocabulary is read only through the VocabSource protocol (scene.types); scene.vocab is never imported here.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from ..backends import CACHE
from .decode import Letterbox, check_layout, class_conf, decode_e2e_seg, input_size
from .types import SceneObject, StaticVocab, VocabSource, vocab_hash

log = logging.getLogger("faceengine.scene")

STATES = ("starting", "ok", "missing", "error", "off", "rebuilding")
ORT_CPU = "ort:cpu"                 # appended after ov:CPU by device_policy (see there)


class SceneUnavailable(RuntimeError):
    """The detector cannot run. state: missing (no export for this vocabulary) | error (load / validation)."""

    def __init__(self, state: str, reason: str):
        super().__init__(f"{state}: {reason}")
        self.state = state
        self.reason = reason


# ---------------------------------------------------------------------------------------------- file naming
def onnx_stem(model: str, vh: str, w: int, h: int) -> str:
    """The ONNX stem. The vocabulary hash MUST be in it: the TensorRT cache tag is stem + shape only."""
    return f"{model}_v{vh}_{int(w)}x{int(h)}"


def onnx_dir() -> Path:
    return CACHE / "onnx"


def onnx_path(stem: str) -> Path:
    return onnx_dir() / f"{stem}.onnx"


def sidecar_path(onnx: Path) -> Path:
    return Path(onnx).with_suffix(".json")


def _trt_version() -> str | None:
    """The installed TensorRT version (the engine cache tag carries it), or None without TensorRT."""
    try:
        import tensorrt as trt
        return str(trt.__version__)
    except Exception:
        return None


def trt_engine_path(stem: str, w: int, h: int) -> Path | None:
    """CACHE/trt/<stem>_1x3x<h>x<w>_fp16_trt<ver>.engine, as backends._TRTRunner names it; None without TensorRT."""
    ver = _trt_version()
    if ver is None:
        return None
    return CACHE / "trt" / f"{stem}_1x3x{int(h)}x{int(w)}_fp16_trt{ver}.engine"


def export_command(model: str, names: list[str], w: int, h: int, build_trt: bool = True) -> str:
    vocab = ",".join(names)
    return (f'python -m faceengine.scene.export --model {model} --vocab "{vocab}" --size {w}x{h}'
            + (" --build-trt" if build_trt else ""))


def setup_command(model: str) -> str:
    return f"python setup_models.py --skip-yolo --yoloe {model}"


def missing_reason(model: str, names: list[str], vh: str, w: int, h: int) -> str:
    """The 'missing' reason with a command whose output the detector will find. A --vocab export is named by
    vocab_hash(names); when the active hash differs (a VocabStore list: it also covers custom / visual
    embeddings), only setup_models.py (which exports the active list under its active_hash() stem) or the
    in-app rebuild produce the right file."""
    if vh == vocab_hash(names):
        return (f"no detector for this object list; run: {setup_command(model)} "
                f"(or {export_command(model, names, w, h)})")
    return (f"no detector for this object list (hash {vh}); rebuild it from the Objects settings, or run: "
            f"{setup_command(model)}")


def read_sidecar(onnx: Path) -> dict | None:
    """The sidecar dict next to an ONNX, or None if it is missing or unreadable."""
    p = sidecar_path(onnx)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def validate_sidecar(sc: dict) -> str | None:
    """None if the sidecar describes a usable YOLOE-26 seg end-to-end export, else the reason."""
    names = sc.get("names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        return "sidecar has no class names"
    inp = sc.get("input")
    if not (isinstance(inp, list) and len(inp) == 4 and inp[:2] == [1, 3]):
        return f"sidecar input {inp!r} is not [1, 3, h, w]"
    outs = sc.get("outputs")
    if not isinstance(outs, list) or not 1 <= len(outs) <= 2:
        return "sidecar outputs missing"
    h, w = int(inp[2]), int(inp[3])
    det = [o for o in outs if len(o.get("shape", [])) == 3]
    proto = [o for o in outs if len(o.get("shape", [])) == 4]
    if len(det) != 1 or len(proto) > 1 or len(det) + len(proto) != len(outs):
        return f"sidecar outputs {[o.get('shape') for o in outs]} are not detections (+ prototypes)"
    bad = check_layout(det[0]["shape"], proto[0]["shape"] if proto else None, w, h)
    if bad:
        return bad
    for o in outs:
        if o.get("dtype") not in ("float32", "float16"):
            return f"output {o.get('name')} dtype {o.get('dtype')} is not float"
    return None


def find_onnx(model: str, vh: str, w: int, h: int) -> tuple[Path, dict] | None:
    """(onnx, sidecar) for this model + vocabulary hash: the exact (w, h) if present, else any shape with the same
    hash (the closest aspect first). Files without a valid sidecar are skipped."""
    exact = onnx_path(onnx_stem(model, vh, w, h))
    cands: list[Path] = [exact] if exact.exists() else []
    d = onnx_dir()
    if d.is_dir():
        prefix = f"{model}_v{vh}_"
        others = [p for p in d.glob(f"{prefix}*.onnx") if p != exact and _shape_of(p.stem[len(prefix):])]
        aspect = w / max(h, 1)

        def score(p: Path) -> tuple[float, int]:
            sw, sh = _shape_of(p.stem[len(prefix):])
            return abs(np.log((sw / sh) / aspect)), -sw * sh
        cands += sorted(others, key=score)
    for p in cands:
        sc = read_sidecar(p)
        if sc is not None:
            return p, sc
    return None


def _shape_of(s: str) -> tuple[int, int] | None:
    a, sep, b = s.partition("x")
    if sep and a.isdigit() and b.isdigit() and int(a) > 0 and int(b) > 0:
        return int(a), int(b)
    return None


def device_policy(dev_spec: str, stem: str, w: int, h: int, build_live: bool) -> list[str]:
    """dev_scene entries to try. TensorRT entries (trt:*, ort:trt) are dropped when the engine file for this stem
    and shape does not exist and live builds are off. When the list names OpenVINO CPU but not ONNX Runtime CPU,
    ort:cpu is appended: OpenVINO's CPU plugin rejects the YOLOE-26 end-to-end head (GatherElements shape
    inference), ONNX Runtime CPU runs the same file."""
    devs = [d.strip() for d in str(dev_spec or "").split(",") if d.strip()]
    if any(d.lower() == "ov:cpu" for d in devs) and not any(d.lower() == "ort:cpu" for d in devs):
        devs.append(ORT_CPU)
    if build_live:
        return devs
    eng = trt_engine_path(stem, w, h)
    if eng is not None and eng.exists():
        return devs
    return [d for d in devs if not (d.startswith("trt:") or d == "trt" or d.startswith("ort:trt"))]


def load_error_reason(e: BaseException) -> str:
    """A one-line reason from a backends.Model failure ("[name] no device worked:\\n  dev: first line\\n  ..."):
    every device's line, joined, so the user sees why each device failed (not only the last one)."""
    lines = [ln.strip() for ln in str(e).splitlines() if ln.strip()]
    if len(lines) > 1 and lines[0].endswith("no device worked:"):
        lines = lines[1:]
    s = "; ".join(lines) if lines else type(e).__name__
    return s[:400]


# ---------------------------------------------------------------------------------------------- detector
class SceneDetector:
    """One Model (never shared) + an owned letterbox canvas. Not thread-safe: the scene thread owns it."""

    def __init__(self, cfg, frame_w: int, frame_h: int, vocab: VocabSource | None = None, model_factory=None):
        self.cfg = cfg
        self.vocab: VocabSource = vocab if vocab is not None else StaticVocab.from_cfg(cfg)
        model = cfg.scene_model
        w, h = input_size(int(frame_w), int(frame_h), int(cfg.scene_imgsz))
        want_names, _ = self.vocab.active()
        self.wanted_hash = str(self.vocab.active_hash())
        self.stale = False
        if not want_names:
            raise SceneUnavailable("missing", "no object classes are enabled")
        found = find_onnx(model, self.wanted_hash, w, h)
        if found is None:
            # no export for this list yet: the §19.2 default set's export, else the whole catalog's (both are
            # setup-time exports; a catalog export detects a superset, the class names come from its sidecar)
            for fallback in (StaticVocab.from_cfg(cfg), StaticVocab.catalog(cfg)):
                fh = fallback.active_hash()
                if fh != self.wanted_hash:
                    found = find_onnx(model, fh, w, h)
                    if found is not None:
                        self.stale = True
                        break
        if found is None:
            raise SceneUnavailable("missing", missing_reason(model, want_names, self.wanted_hash, w, h))
        path, sc = found
        bad = validate_sidecar(sc)
        if bad:
            raise SceneUnavailable("error", f"{path.name}: {bad}")
        self.path = path
        self.stem = path.stem
        self.sidecar = sc
        self.names: list[str] = list(sc["names"])
        self.vocab_hash = str(sc.get("vocab_hash") or "")
        ih, iw = int(sc["input"][2]), int(sc["input"][3])
        self.shape: tuple[int, int, int, int] = (1, 3, ih, iw)
        self.size = (iw, ih)
        self.has_proto = any(len(o["shape"]) == 4 for o in sc["outputs"])
        devs = device_policy(cfg.dev_scene, self.stem, iw, ih, bool(cfg.scene_build_live))
        if not devs:
            raise SceneUnavailable("error", f"no usable device in dev_scene={cfg.dev_scene!r} (TensorRT entries "
                                            f"need a prebuilt engine: python setup_models.py)")
        if model_factory is None:
            from ..backends import Model as model_factory
        t0 = time.perf_counter()
        try:
            self.model = model_factory(path, devs, self.shape, batch_outputs=False, name="scene")
        except Exception as e:
            raise SceneUnavailable("error", f"could not load {path.name}: {load_error_reason(e)}") from e
        self.device: str = str(getattr(self.model, "device", "?"))
        self._canvas = np.full((ih, iw, 3), 114, np.uint8)
        self._geom: Letterbox | None = None
        self._conf_ver: object = object()
        self._conf = np.zeros(len(self.names), np.float32)
        outs = self._run(self._canvas)                  # validate the compiled outputs against the sidecar
        got = sorted(tuple(int(s) for s in o.shape) for o in outs)
        want = sorted(tuple(int(s) for s in o["shape"]) for o in sc["outputs"])
        if got != want:
            raise SceneUnavailable("error", f"{path.name}: outputs {got} do not match the sidecar {want}")
        self.load_s = time.perf_counter() - t0
        log.info("scene detector %s on %s, %d classes, input %dx%d%s (%.1f s)", self.stem, self.device,
                 len(self.names), iw, ih, " [default vocabulary until the rebuild finishes]" if self.stale else "",
                 self.load_s)

    def _run(self, canvas: np.ndarray) -> list[np.ndarray]:
        return list(self.model.image(canvas, 0.0, 1 / 255.0))

    def conf_array(self) -> np.ndarray:
        """Per-class thresholds (VocabSource.conf_for overrides scene_conf); refreshed when the vocab version moves."""
        ver = getattr(self.vocab, "version", None)
        if ver != self._conf_ver:
            self._conf = class_conf(self.names, float(self.cfg.scene_conf), getattr(self.vocab, "conf_for", None))
            self._conf_ver = ver
        return self._conf

    def letterbox(self, frame_bgr: np.ndarray) -> Letterbox:
        """Copy the frame into the owned canvas (the frame is never written). Returns the geometry."""
        H, W = frame_bgr.shape[:2]
        iw, ih = self.size
        geom = self._geom
        if geom is None or (geom.W, geom.H) != (W, H):
            geom = self._geom = Letterbox.fit(W, H, iw, ih)
            self._canvas[...] = 114
        g = geom
        if (g.nw, g.nh) == (W, H):
            self._canvas[g.py:g.py + g.nh, g.px:g.px + g.nw] = frame_bgr
        else:
            import cv2
            self._canvas[g.py:g.py + g.nh, g.px:g.px + g.nw] = cv2.resize(frame_bgr, (g.nw, g.nh),
                                                                           interpolation=cv2.INTER_LINEAR)
        return geom

    def detect(self, frame_bgr: np.ndarray, masks: bool = False) -> tuple[list[SceneObject], list[np.ndarray] | None]:
        """Objects with boxes normalised to the frame (display space: the frame as published). With masks=True,
        also per-object bool masks (and SceneObject.poly) when the export has prototypes."""
        geom = self.letterbox(frame_bgr)
        outs = self._run(self._canvas)
        det = next(o for o in outs if o.ndim == 3)
        proto = next((o for o in outs if o.ndim == 4), None)
        return decode_e2e_seg(det, proto, self.conf_array(), self.names, geom, masks=masks)

    def info(self) -> dict:
        return {"stem": self.stem, "device": self.device, "names": list(self.names), "input": list(self.size),
                "vocab_hash": self.vocab_hash, "wanted_hash": self.wanted_hash, "stale": self.stale}

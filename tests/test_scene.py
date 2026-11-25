"""WP4 scene detector: decode, sidecar / device policy, SceneDetector with a fake Model, export helpers, SceneWorker
(rates, stale sources, governor, lazy load + retry, proposals, object events with near_person, reload hot swap,
alignment hand-off). CPU-only, synthetic; no ONNX runtime, no Ultralytics.

    python tests/test_scene.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.config import Config  # noqa: E402
from faceengine.scene import decode as dec  # noqa: E402
from faceengine.scene import detector as detmod  # noqa: E402
from faceengine.scene import export as exp  # noqa: E402
from faceengine.scene.decode import Letterbox, class_conf, decode_e2e_seg, input_size, mask_poly  # noqa: E402
from faceengine.scene.detector import (SceneDetector, SceneUnavailable, device_policy, find_onnx,  # noqa: E402
                                       onnx_stem, validate_sidecar)
from faceengine.scene.types import SceneObject, StaticVocab, VocabSource, vocab_hash  # noqa: E402
from faceengine.scene.worker import SceneWorker, near_person  # noqa: E402
from fakes import Collect, FakeCam, FakeEngine, mk_res, mk_view  # noqa: E402

NAMES = ["door", "cell phone", "cup"]


# ============================================================================================== helpers
def _rows(entries, n=300):
    """(1, n, 38) detections: entries = [(x1, y1, x2, y2, score, cls, coeffs or None)] in canvas px."""
    det = np.zeros((1, n, 38), np.float32)
    for i, e in enumerate(entries):
        x1, y1, x2, y2, s, c = e[:6]
        det[0, i, :6] = (x1, y1, x2, y2, s, c)
        if len(e) > 6 and e[6] is not None:
            det[0, i, 6:] = e[6]
    return det


def _proto_rect(w, h, rect_canvas):
    """(1, 32, h/4, w/4) prototypes: channel 0 is +8 inside `rect_canvas` (x1, y1, x2, y2 canvas px), -8 outside."""
    p = np.full((1, 32, h // 4, w // 4), 0.0, np.float32)
    ch = np.full((h // 4, w // 4), -8.0, np.float32)
    x1, y1, x2, y2 = (int(v / 4) for v in rect_canvas)
    ch[y1:y2, x1:x2] = 8.0
    p[0, 0] = ch
    return p


def _coef0():
    c = np.zeros(32, np.float32)
    c[0] = 1.0
    return c


class TmpCache:
    """Points detector.CACHE at a temp dir (and pins the TensorRT version) for the duration of a test."""

    def __init__(self, trt_ver="10.0.0"):
        self.trt_ver = trt_ver

    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="scene_cache_"))
        self.old_cache, self.old_ver = detmod.CACHE, detmod._trt_version
        detmod.CACHE = self.dir
        detmod._trt_version = lambda: self.trt_ver
        (self.dir / "onnx").mkdir()
        (self.dir / "trt").mkdir()
        return self

    def __exit__(self, *exc):
        detmod.CACHE, detmod._trt_version = self.old_cache, self.old_ver
        shutil.rmtree(self.dir, ignore_errors=True)

    def add(self, model, names, w, h, vh=None, outputs=None, sidecar=True):
        vh = vh or vocab_hash(names)
        stem = onnx_stem(model, vh, w, h)
        p = self.dir / "onnx" / f"{stem}.onnx"
        p.write_bytes(b"not a real onnx")
        if sidecar:
            outs = outputs or [{"name": "output0", "shape": [1, 300, 38], "dtype": "float32"},
                               {"name": "output1", "shape": [1, 32, h // 4, w // 4], "dtype": "float32"}]
            sc = {"model": model, "names": list(names), "vocab_hash": vh, "input": [1, 3, h, w], "outputs": outs,
                  "ultralytics": "8.4.216", "created": 0.0}
            p.with_suffix(".json").write_text(json.dumps(sc), encoding="utf-8")
        return p


class FakeModel:
    """backends.Model stand-in: records the devices and every canvas; returns scripted outputs."""
    instances: list = []

    def __init__(self, path, devs, shape, batch_outputs=True, name=None, outs=None):
        self.path, self.devs, self.shape, self.name = path, list(devs), tuple(shape), name
        self.device = devs[-1]
        h, w = shape[2], shape[3]
        self.outs = outs if outs is not None else [np.zeros((1, 300, 38), np.float32),
                                                   np.zeros((1, 32, h // 4, w // 4), np.float32)]
        self.canvases: list[np.ndarray] = []
        FakeModel.instances.append(self)

    def image(self, img, mean, scale):
        assert mean == 0.0 and abs(scale - 1 / 255.0) < 1e-9
        self.canvases.append(img.copy())
        return [o.copy() for o in self.outs]


class FakeVocab:
    """A VocabSource with entries() (as VocabStore has): name -> (id, kind, events, conf)."""

    def __init__(self, rows: dict, vh: str = "feedbeef"):
        self.rows = dict(rows)
        self.version = 1
        self.vh = vh

    def active(self):
        names = list(self.rows)
        return names, [self.rows[n][0] for n in names]

    def active_hash(self):
        return self.vh

    def conf_for(self, name):
        r = self.rows.get(name)
        return r[3] if r else None

    def entries(self):
        return [{"id": r[0], "name": n, "kind": r[1], "enabled": True, "events": r[2], "conf": r[3]}
                for n, r in self.rows.items()]


def _cfg(**kw) -> Config:
    cfg = Config()
    cfg.scene_enable = True
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


# ============================================================================================== decode
def test_input_size_matches_persons_rule():
    assert input_size(1920, 1080, 640) == (640, 384)
    assert input_size(1280, 720, 640) == (640, 384)
    assert input_size(1080, 1920, 640) == (384, 640)
    assert input_size(640, 480, 640) == (640, 480)


def test_decode_conf_filter_and_class_mapping():
    geom = Letterbox.fit(1920, 1080, 640, 384)
    assert (geom.nw, geom.nh, geom.px, geom.py) == (640, 360, 0, 12)
    det = _rows([(10, 20, 110, 220, 0.9, 2), (300, 100, 400, 200, 0.2, 0), (50, 50, 60, 60, 0.6, 7),
                 (100, 100, 200, 200, 0.5, 1.0000001)])
    objs, masks = decode_e2e_seg(det, None, 0.25, NAMES, geom)
    assert masks is None
    assert [o.cls for o in objs] == ["cup", "cell phone"], [o.cls for o in objs]   # 0.2 filtered, cls 7 dropped
    assert abs(objs[0].conf - 0.9) < 1e-6
    # per-class thresholds: cup needs 0.95 now
    thr = class_conf(NAMES, 0.25, {"cup": 0.95}.get)
    assert np.allclose(thr, [0.25, 0.25, 0.95]) and thr.dtype == np.float32
    objs, _ = decode_e2e_seg(det, None, thr, NAMES, geom)
    assert [o.cls for o in objs] == ["cell phone"]
    # an all-zero (padded) output gives nothing; an empty vocabulary too
    assert decode_e2e_seg(np.zeros((1, 300, 38), np.float32), None, 0.25, NAMES, geom)[0] == []
    assert decode_e2e_seg(det, None, 0.25, [], geom)[0] == []
    try:
        decode_e2e_seg(det, None, np.float32([0.2, 0.3]), NAMES, geom)
    except ValueError:
        pass
    else:
        raise AssertionError("a per-class conf array of the wrong length must raise")


def test_decode_letterbox_inverse_within_one_pixel():
    for (W, H, w, h) in ((1920, 1080, 640, 384), (1280, 960, 640, 384), (1080, 1920, 384, 640), (640, 384, 640, 384)):
        geom = Letterbox.fit(W, H, w, h)
        rng = np.random.default_rng(W + H)
        for _ in range(20):
            x1, x2 = np.sort(rng.uniform(0, W, 2))
            y1, y2 = np.sort(rng.uniform(0, H, 2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            truth = np.float32([x1, y1, x2, y2])
            canvas = geom.to_canvas(truth / np.float32([W, H, W, H]))
            gain = min(w / W, h / H)
            # the network sees the frame scaled by `gain` and shifted by the padding
            assert np.allclose(canvas, truth * gain + np.float32([geom.px, geom.py] * 2), atol=1.0)
            objs, _ = decode_e2e_seg(_rows([(*canvas, 0.9, 0)]), None, 0.25, NAMES, geom)
            got = objs[0].box * np.float32([W, H, W, H])
            assert np.abs(got - truth).max() <= 1.0, (W, H, got, truth)


def test_decode_mask_gives_four_point_poly():
    W, H, w, h = 1920, 1080, 640, 384
    geom = Letterbox.fit(W, H, w, h)
    rect = (200, 100, 360, 300)                       # canvas px, a door-like upright rectangle
    proto = _proto_rect(w, h, rect)
    det = _rows([(196, 96, 364, 304, 0.8, 0, _coef0()), (10, 20, 50, 60, 0.7, 2, None)])   # zero coeffs: p=0.5
    objs, masks = decode_e2e_seg(det, proto, 0.25, NAMES, geom, masks=True)
    assert len(objs) == 2 and len(masks) == 2
    m = masks[0]
    assert m.shape == (geom.nh, geom.nw) and m.dtype == bool
    assert not masks[1].any() and objs[1].poly is None    # an all-negative mask: no poly
    poly = objs[0].poly
    assert poly is not None and poly.shape == (4, 2), poly
    truth = geom.to_norm(np.float32(rect)).reshape(2, 2)  # normalised frame corners
    lo, hi = poly.min(0), poly.max(0)
    tol = 2.0 / geom.nw
    assert np.abs(lo - truth[0]).max() < tol and np.abs(hi - truth[1]).max() < tol, (poly, truth)
    # without masks=True no poly is computed
    objs2, m2 = decode_e2e_seg(det, proto, 0.25, NAMES, geom, masks=False)
    assert m2 is None and objs2[0].poly is None


def test_mask_poly_caps_points():
    import cv2
    m = np.zeros((200, 200), np.uint8)
    cv2.circle(m, (100, 100), 80, 1, -1)
    p = mask_poly(m, max_points=12)
    assert p is not None and 3 <= len(p) <= 12
    assert mask_poly(np.zeros((10, 10), np.uint8)) is None


def test_check_layout():
    assert dec.check_layout((1, 300, 38), (1, 32, 96, 160), 640, 384) is None
    assert dec.check_layout((1, 300, 38), None, 640, 384) is None
    assert dec.check_layout((1, 300, 57), None, 640, 384)            # a pose head
    assert dec.check_layout((1, 300, 38), (1, 32, 80, 80), 640, 384)


# ============================================================================================== detector files
def test_sidecar_validation():
    good = {"names": ["door"], "input": [1, 3, 384, 640],
            "outputs": [{"name": "output0", "shape": [1, 300, 38], "dtype": "float32"},
                        {"name": "output1", "shape": [1, 32, 96, 160], "dtype": "float32"}]}
    assert validate_sidecar(good) is None
    bad = json.loads(json.dumps(good))
    bad["outputs"][0]["shape"] = [1, 300, 57]
    assert validate_sidecar(bad)
    bad = json.loads(json.dumps(good))
    bad["outputs"][1]["dtype"] = "int64"
    assert validate_sidecar(bad)
    assert validate_sidecar({**good, "names": []})
    assert validate_sidecar({**good, "input": [1, 3, 384]})


def test_bad_layout_raises_scene_unavailable():
    cfg = _cfg()
    vocab = StaticVocab(NAMES)
    with TmpCache() as tc:
        try:
            SceneDetector(cfg, 1920, 1080, vocab, model_factory=FakeModel)
        except SceneUnavailable as e:
            assert e.state == "missing" and "setup_models.py" in e.reason and "faceengine.scene.export" in e.reason
        else:
            raise AssertionError("missing export must raise")
        tc.add(cfg.scene_model, NAMES, 640, 384,
               outputs=[{"name": "output0", "shape": [1, 300, 57], "dtype": "float32"}])
        try:
            SceneDetector(cfg, 1920, 1080, vocab, model_factory=FakeModel)
        except SceneUnavailable as e:
            assert e.state == "error", e
        else:
            raise AssertionError("a bad layout must raise")
    # sidecar fine, but the compiled model returns other shapes
    with TmpCache() as tc:
        tc.add(cfg.scene_model, NAMES, 640, 384)

        def factory(path, devs, shape, batch_outputs=True, name=None):
            return FakeModel(path, devs, shape, outs=[np.zeros((1, 100, 38), np.float32)])
        try:
            SceneDetector(cfg, 1920, 1080, vocab, model_factory=factory)
        except SceneUnavailable as e:
            assert e.state == "error" and "sidecar" in e.reason
        else:
            raise AssertionError("output mismatch must raise")

        def broken(*a, **k):
            raise RuntimeError("[scene] no device worked:\n  ov:CPU: boom")
        try:
            SceneDetector(cfg, 1920, 1080, vocab, model_factory=broken)
        except SceneUnavailable as e:
            assert e.state == "error" and "boom" in e.reason
        else:
            raise AssertionError("a load failure must raise")


def test_device_policy_drops_trt_without_engine():
    with TmpCache(trt_ver="10.0.0") as tc:
        stem = "yoloe-26s-seg_vabc_640x384"
        spec = "trt:0,ov:GPU.0,ort:trt,ov:CPU"
        assert device_policy(spec, stem, 640, 384, False) == ["ov:GPU.0", "ov:CPU", "ort:cpu"]
        assert device_policy(spec, stem, 640, 384, True) == ["trt:0", "ov:GPU.0", "ort:trt", "ov:CPU", "ort:cpu"]
        eng = tc.dir / "trt" / f"{stem}_1x3x384x640_fp16_trt10.0.0.engine"
        assert eng == detmod.trt_engine_path(stem, 640, 384)
        eng.write_bytes(b"x")
        assert device_policy(spec, stem, 640, 384, False) == ["trt:0", "ov:GPU.0", "ort:trt", "ov:CPU", "ort:cpu"]
    with TmpCache(trt_ver=None):
        assert device_policy("trt:0,ov:CPU", "s", 640, 384, False) == ["ov:CPU", "ort:cpu"]
        # ort:cpu only after an OpenVINO CPU entry, never twice, and the user's order is kept
        assert device_policy("ov:GPU.0", "s", 640, 384, False) == ["ov:GPU.0"]
        assert device_policy("ort:cpu,ov:CPU", "s", 640, 384, False) == ["ort:cpu", "ov:CPU"]
        assert device_policy("trt:0", "s", 640, 384, False) == []


def test_load_error_reason_lists_every_device():
    e = RuntimeError("[scene] no device worked:\n  ov:GPU.0: device busy\n  ov:CPU: Exception from core.cpp:120:\n"
                     "  ort:cpu: bad model")
    r = detmod.load_error_reason(e)
    assert "ov:GPU.0: device busy" in r and "ov:CPU" in r and "ort:cpu: bad model" in r, r
    assert "no device worked" not in r and "\n" not in r
    assert detmod.load_error_reason(RuntimeError("")) == "RuntimeError"
    assert len(detmod.load_error_reason(RuntimeError("x" * 1000))) <= 400


def test_missing_reason_command_matches_lookup():
    cfg = _cfg()
    with TmpCache():
        # a plain list: the --vocab export is named by vocab_hash(names), which is what find_onnx looks up
        try:
            SceneDetector(cfg, 1920, 1080, StaticVocab(NAMES), model_factory=FakeModel)
        except SceneUnavailable as e:
            assert e.state == "missing" and "--vocab" in e.reason and "setup_models.py" in e.reason, e.reason
        else:
            raise AssertionError("missing export must raise")
        # a VocabStore-like list whose hash also covers embeddings: no --vocab command (it would write another stem)
        fv = FakeVocab({"door": ("door", "builtin", False, None), "Sam's mug": ("v_1", "visual", True, None)})
        try:
            SceneDetector(cfg, 1920, 1080, fv, model_factory=FakeModel)
        except SceneUnavailable as e:
            assert e.state == "missing" and "--vocab" not in e.reason, e.reason
            assert f"setup_models.py --skip-yolo --yoloe {cfg.scene_model}" in e.reason and "feedbeef" in e.reason
        else:
            raise AssertionError("missing export must raise")


def test_detector_selects_file_and_devices():
    cfg = _cfg(dev_scene="trt:0,ov:GPU.0,ov:CPU", scene_build_live=False)
    vocab = StaticVocab(NAMES)
    FakeModel.instances.clear()
    with TmpCache() as tc:
        tc.add(cfg.scene_model, NAMES, 640, 480)           # another shape, same hash: letterboxed
        d = SceneDetector(cfg, 1920, 1080, vocab, model_factory=FakeModel)
        assert d.shape == (1, 3, 480, 640) and d.names == NAMES
        assert FakeModel.instances[-1].devs == ["ov:GPU.0", "ov:CPU", "ort:cpu"]   # no engine file: TRT dropped
        tc.add(cfg.scene_model, NAMES, 640, 384)            # the exact shape wins once it exists
        eng = detmod.trt_engine_path(onnx_stem(cfg.scene_model, vocab_hash(NAMES), 640, 384), 640, 384)
        eng.write_bytes(b"x")
        d = SceneDetector(cfg, 1920, 1080, vocab, model_factory=FakeModel)
        assert d.shape == (1, 3, 384, 640) and d.device == "ort:cpu"
        assert FakeModel.instances[-1].devs == ["trt:0", "ov:GPU.0", "ov:CPU", "ort:cpu"]
        assert not d.stale and d.vocab_hash == vocab_hash(NAMES)
        assert find_onnx(cfg.scene_model, "nohash", 640, 384) is None


def test_detector_falls_back_to_default_vocabulary():
    cfg = _cfg()
    default = StaticVocab.from_cfg(cfg).active()[0]
    fv = FakeVocab({"door": ("door", "builtin", False, None), "Sam's mug": ("v_1", "visual", True, 0.5)})
    assert isinstance(fv, VocabSource)
    with TmpCache() as tc:
        tc.add(cfg.scene_model, default, 640, 384)
        d = SceneDetector(cfg, 1920, 1080, fv, model_factory=FakeModel)
        assert d.stale and d.names == default and d.wanted_hash == "feedbeef"
        tc.add(cfg.scene_model, ["door", "Sam's mug"], 640, 384, vh="feedbeef")
        d = SceneDetector(cfg, 1920, 1080, fv, model_factory=FakeModel)
        assert not d.stale and d.names == ["door", "Sam's mug"]
        assert np.allclose(d.conf_array(), [cfg.scene_conf, 0.5])
        fv.rows["door"] = ("door", "builtin", False, 0.7)
        assert d.conf_array()[0] != 0.7                      # cached until the vocabulary version moves
        fv.version += 1
        assert abs(d.conf_array()[0] - 0.7) < 1e-6


def test_detector_falls_back_to_catalog_export():
    """No export for the active list nor the default set: a setup-time catalog export runs (stale)."""
    cfg = _cfg()
    catalog = StaticVocab.catalog(cfg).active()[0]
    fv = FakeVocab({"door": ("door", "builtin", False, None), "Sam's mug": ("v_1", "visual", True, 0.5)})
    with TmpCache() as tc:
        tc.add(cfg.scene_model, catalog, 640, 384)
        d = SceneDetector(cfg, 1920, 1080, fv, model_factory=FakeModel)
        assert d.stale and d.names == catalog
        default = StaticVocab.from_cfg(cfg).active()[0]
        if default != catalog:                              # the default set's export is preferred once it exists
            tc.add(cfg.scene_model, default, 640, 384)
            d = SceneDetector(cfg, 1920, 1080, fv, model_factory=FakeModel)
            assert d.stale and d.names == default


def test_detector_detect_end_to_end_and_frame_untouched():
    cfg = _cfg(scene_conf=0.3)
    vocab = StaticVocab(NAMES)
    with TmpCache() as tc:
        tc.add(cfg.scene_model, NAMES, 640, 384)
        rect = (200, 100, 360, 300)
        outs = [_rows([(196, 96, 364, 304, 0.8, 0, _coef0()), (400, 200, 440, 240, 0.5, 1)]),
                _proto_rect(640, 384, rect)]

        def factory(path, devs, shape, batch_outputs=True, name=None):
            return FakeModel(path, devs, shape, outs=outs)
        d = SceneDetector(cfg, 1920, 1080, vocab, model_factory=factory)
        frame = np.random.default_rng(1).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
        frame.flags.writeable = False                        # the detector must never write the frame
        objs, masks = d.detect(frame)
        assert masks is None and [o.cls for o in objs] == ["door", "cell phone"]
        assert objs[0].poly is None
        canvas = d.model.canvases[-1]
        assert canvas.shape == (384, 640, 3)
        assert (canvas[:12] == 114).all() and (canvas[-12:] == 114).all()     # letterbox padding
        objs, masks = d.detect(frame, masks=True)
        assert len(masks) == 2 and objs[0].poly is not None and len(objs[0].poly) == 4
        x = objs[1].box * np.float32([1920, 1080, 1920, 1080])
        assert np.abs(x - np.float32([1200, 564, 1320, 684])).max() <= 1.0, x


# ============================================================================================== export helpers
def test_export_helpers():
    assert exp.parse_size("640x384") == (640, 384)
    for bad in ("640x380", "0x384", "abc"):
        try:
            exp.parse_size(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    assert exp.full_stem("yoloe-26s-seg_vabc", 640, 384) == "yoloe-26s-seg_vabc_640x384"
    assert exp.full_stem("yoloe-26s-seg_vabc_640x384", 640, 384) == "yoloe-26s-seg_vabc_640x384"
    assert exp.hash_of_stem("yoloe-26s-seg_vabc123_640x384", "yoloe-26s-seg", 640, 384) == "abc123"
    assert exp.hash_of_stem("other_640x384", "yoloe-26s-seg", 640, 384) is None
    outs = [{"name": "output0", "shape": [1, 300, 38], "dtype": "float32"},
            {"name": "output1", "shape": [1, 32, 96, 160], "dtype": "float32"}]
    assert exp.layout_error([1, 3, 384, 640], outs, 640, 384) is None
    assert exp.layout_error([1, 3, 384, 640], outs[:1], 640, 384) is None
    assert exp.layout_error([1, 3, 640, 640], outs, 640, 384)
    assert exp.layout_error([1, 3, 384, 640], [{**outs[0], "shape": [1, 84, 5040]}], 640, 384)
    assert exp.layout_error([1, 3, 384, 640], [outs[0], {**outs[1], "dtype": "int64"}], 640, 384)
    d = Path(tempfile.mkdtemp(prefix="scene_npz_"))
    try:
        p = d / "v.npz"
        np.savez(p, names=np.asarray(["door", "Sam's mug"]), embeddings=np.ones((2, 512), np.float32),
                 model=np.asarray("yoloe-26s"))
        names, emb = exp.load_embeddings(p)
        assert names == ["door", "Sam's mug"] and emb.shape == (1, 2, 512) and emb.dtype == np.float32
        np.savez(p, names=np.asarray(["a"]), embeddings=np.ones((1, 2, 512), np.float32))
        try:
            exp.load_embeddings(p)
        except ValueError:
            pass
        else:
            raise AssertionError("count mismatch must raise")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ============================================================================================== worker
class FakeDet:
    """detector_factory stand-in: scripted objects, records calls."""
    made: list = []
    fail: Exception | None = None

    def __init__(self, cfg, w, h, vocab=None):
        if FakeDet.fail is not None:
            raise FakeDet.fail
        self.names = list((vocab.active()[0] if vocab is not None else NAMES))
        self.device = "fake:0"
        self.objs: list = []
        self.calls: list[bool] = []
        FakeDet.made.append(self)

    def detect(self, frame, masks=False):
        self.calls.append(masks)
        return list(self.objs), ([np.zeros(frame.shape[:2], bool) for _ in self.objs] if masks else None)


def _worker(cfg=None, vocab=None, **kw):
    FakeDet.made.clear()
    FakeDet.fail = None
    cfg = cfg or _cfg()
    eng = FakeEngine(FakeCam())
    col = Collect()
    w = SceneWorker(cfg, eng, col, detector_factory=FakeDet, vocab=vocab or StaticVocab(NAMES),
                    load_delay_s=kw.pop("load_delay_s", 0.0), **kw)
    return w, eng, col


def _publish(eng, ts, views=(), idx=None, analysed=True, wh=(640, 360)):
    return eng.publish(mk_res(ts, list(views), idx=idx if idx is not None else int(ts * 10), analysed=analysed,
                              wh=wh))


def _drive(w, eng, t0, t1, views=(), dt=0.1, timer=None):
    """Publish a new frame and step every dt from t0 to t1 (manual clock). Returns the end time."""
    t = t0
    while t < t1 - 1e-9:
        if timer is not None:
            eng.timer.v["frame"] = timer(t)
        res = _publish(eng, t, views)
        w.step(res, t)
        t = round(t + dt, 6)
    return t


def test_worker_progress_survives_state_changes():
    """The rebuilder's progress text (set while the worker is "ok": embedding / exporting) is kept across the
    worker's own state changes and cleared only by set_progress("")."""
    w, eng, col = _worker()
    _drive(w, eng, 0.0, 2.0, [mk_view(1, ident=3)])
    assert w.state == "ok"
    w.set_progress("Updating… embedding 1 word")
    w._set_state("ok", "")
    w._set_state("rebuilding", "loading the new object list", emit=False)
    w._set_state("ok", "", emit=False)
    assert w.progress == "Updating… embedding 1 word"
    w.set_progress("")
    assert w.progress == ""
    w.set_progress(None)
    assert w.progress == ""


def test_worker_event_classes_cached_per_vocab_revision():
    class RevVocab(StaticVocab):
        def __init__(self, names):
            super().__init__(names)
            self.events = set()
            self.rev = 0
            self.lookups = 0

        def entries_rev(self):
            return self.rev

        def entry_for(self, name):
            self.lookups += 1
            return {"id": name, "name": name, "kind": "builtin", "events": name in self.events}

    v = RevVocab(NAMES)
    w, eng, col = _worker(vocab=v)
    assert w._event_classes(NAMES) == {}
    n = v.lookups
    for _ in range(5):
        w._event_classes(NAMES)
    assert v.lookups == n                                  # same revision: no per-class lookups
    v.events.add(NAMES[0])
    assert w._event_classes(NAMES) == {}                   # not re-read until the revision moves
    v.rev += 1
    assert list(w._event_classes(NAMES)) == [NAMES[0]] and v.lookups > n


def test_worker_rate_people_vs_idle_and_stale_skipped():
    w, eng, col = _worker()
    person = [mk_view(1, ident=3)]
    _drive(w, eng, 0.0, 10.0, person)
    det = FakeDet.made[0]
    assert 9 <= len(det.calls) <= 11, len(det.calls)               # scene_hz = 1
    assert eng.devices["scene"] == "fake:0" and w.state == "ok"
    n = len(det.calls)
    _drive(w, eng, 10.0, 30.0, ())
    assert 3 <= len(det.calls) - n <= 5, len(det.calls) - n        # scene_idle_hz = 0.2
    assert w.latest is not None and w.latest.src_id == id(eng.camera)
    # the same result object is never detected twice
    n = len(det.calls)
    res = _publish(eng, 30.0, person)
    for i in range(30):
        w.step(res, 31.0 + i)
    assert len(det.calls) == n + 1
    # stale source and preview publishes are skipped
    n = len(det.calls)
    old = mk_res(40.0, person, idx=400, src=FakeCam(name="old"))
    eng.result = old
    w.step(old, 45.0)
    prev = _publish(eng, 46.0, person, analysed=False)
    w.step(prev, 50.0)
    assert len(det.calls) == n
    w.step(None, 51.0)
    # a new source resets latest
    eng.switch(FakeCam(name="Camera 1", source="1"))
    w.step(_publish(eng, 0.0, person, idx=0), 60.0)
    assert w.latest is not None and w.latest.src_id == id(eng.camera) and w.latest.idx == 0


def test_worker_lazy_load_failure_state_and_retry():
    cfg = _cfg()
    eng = FakeEngine(FakeCam())
    col = Collect()
    FakeDet.made.clear()
    FakeDet.fail = SceneUnavailable("missing", "run: python setup_models.py")
    w = SceneWorker(cfg, eng, col, detector_factory=FakeDet, vocab=StaticVocab(NAMES), load_delay_s=5.0)
    try:
        _drive(w, eng, 0.0, 4.9)
        assert w.state == "starting" and not col.of("scene_detector_state")      # nothing before 5 s
        _drive(w, eng, 5.0, 20.0)
        assert w.state == "missing" and "setup_models" in w.reason
        evs = col.of("scene_detector_state")
        assert len(evs) == 1 and evs[0].data["state"] == "missing"               # emitted once
        f = w.request_proposals()
        assert isinstance(f.exception(timeout=0), SceneUnavailable)
        FakeDet.fail = None
        _drive(w, eng, 20.0, 200.0, dt=1.0)
        assert w.state == "missing" and not FakeDet.made                         # retried only after 5 minutes
        _drive(w, eng, 305.0, 307.0)
        assert w.state == "ok" and FakeDet.made
        assert [e.data["state"] for e in col.of("scene_detector_state")] == ["missing", "ok"]
    finally:
        FakeDet.fail = None


def test_worker_governor_halves_and_recovers():
    w, eng, col = _worker()
    person = [mk_view(1, ident=3)]
    # each inference makes the pipeline frame time jump 20 ms for 0.9 s: delta EMA > budget -> halve

    def timer(t):
        return 30.0 + (20.0 if w.passes and 0 < t - w._last_detect <= 0.9 else 0.0)
    _drive(w, eng, 0.0, 3.0, person, timer=timer)
    assert w.budget_delta_ms > cfg_budget(w), w.budget_delta_ms
    assert w.hz_eff <= 0.5 + 1e-9, w.hz_eff
    _drive(w, eng, 3.0, 20.0, person, timer=timer)
    assert abs(w.hz_eff - w.cfg.scene_min_hz) < 1e-9, w.hz_eff                # floor
    # cost disappears: the EMA decays, and after 60 s below budget/2 the rate rises by 10 % steps
    t = 20.0
    while w.budget_delta_ms >= cfg_budget(w) / 2:
        t = _drive(w, eng, t, t + 1.0, person, timer=lambda t: 30.0)
        assert t < 300.0, w.budget_delta_ms
    calm_at = t
    assert abs(w.hz_eff - w.cfg.scene_min_hz) < 1e-9
    t = _drive(w, eng, t, calm_at + 50.0, person, timer=lambda t: 30.0)
    assert abs(w.hz_eff - w.cfg.scene_min_hz) < 1e-9, w.hz_eff                # not before 60 s of calm
    t = _drive(w, eng, t, 600.0, person, timer=lambda t: 30.0, dt=0.5)
    assert w.hz_eff > w.cfg.scene_min_hz * 1.05, w.hz_eff
    _drive(w, eng, t, 2400.0, person, timer=lambda t: 30.0, dt=0.5)
    assert abs(w.hz_eff - w.cfg.scene_hz) < 1e-9, w.hz_eff                    # capped at scene_hz
    assert w.health()["budget_delta_ms"] >= 0.0


def cfg_budget(w) -> float:
    return float(w.cfg.scene_budget_ms)


def test_worker_proposals_via_future():
    seen = {}

    def proposer(objs, masks, store, placement):
        from faceengine.scene.types import Landmark
        seen["masks"] = masks
        return [Landmark(id="proposal_1", name="Door", kind="door", poly=np.float32([[0, 0], [1, 0], [1, 1]]),
                         source="detector", cls=o.cls, conf=o.conf, confirmed=False) for o in objs if o.cls == "door"]
    w, eng, col = _worker(proposer=proposer)
    _drive(w, eng, 0.0, 1.0)
    det = FakeDet.made[0]
    det.objs = [SceneObject("door", 0.8, np.float32([0.1, 0.1, 0.3, 0.9])),
                SceneObject("cup", 0.6, np.float32([0.5, 0.5, 0.6, 0.6]))]
    fut = w.request_proposals()
    assert not fut.done()
    w.step(_publish(eng, 1.05), 1.05)                    # not due by rate, but a proposal forces a masked pass
    assert det.calls[-1] is True and fut.done()
    props = fut.result(timeout=0)
    assert [p.kind for p in props] == ["door"] and props[0].confirmed is False
    assert seen["masks"] is not None and len(seen["masks"]) == 2
    ev = col.last("landmark_proposed")
    assert ev is not None and ev.place_kind == "door"
    # a failing proposer resolves the future with its exception, the worker keeps running
    w.proposer = lambda *a: 1 / 0
    fut = w.request_proposals()
    w.step(_publish(eng, 1.2), 1.2)
    assert isinstance(fut.exception(timeout=0), ZeroDivisionError)
    # the default proposer (scene.landmarks) when it is installed
    try:
        import faceengine.scene.landmarks  # noqa: F401
    except ImportError:
        return
    w.proposer = None
    fut = w.request_proposals()
    w.step(_publish(eng, 1.3), 1.3)
    props = fut.result(timeout=0)
    assert [p.cls for p in props] == ["door"] and props[0].line is not None and not props[0].confirmed


def test_worker_object_events_debounced_with_near_person():
    vocab = FakeVocab({"door": ("door", "builtin", False, None), "Sam's mug": ("v_81bd02", "visual", True, None),
                       "cup": ("cup", "builtin", False, None)})
    cfg = _cfg(scene_event_classes="door")
    w, eng, col = _worker(cfg=cfg, vocab=vocab)
    alice = mk_view(1, ident=3, x=300, y=600, scale=600)          # frame 1920x1080
    wrist = alice.pose[9, :2]
    mug_c = (wrist + np.float32([20, 0])) / np.float32([1920, 1080])
    mug = SceneObject("Sam's mug", 0.7, np.float32([mug_c[0] - 0.01, mug_c[1] - 0.01, mug_c[0] + 0.01,
                                                    mug_c[1] + 0.01]))
    door = SceneObject("door", 0.8, np.float32([0.8, 0.1, 0.95, 0.9]))
    cup = SceneObject("cup", 0.9, np.float32([0.5, 0.5, 0.55, 0.55]))
    t = 0.0
    w.step(eng.publish(mk_res(t, [alice], idx=0, wh=(1920, 1080))), t)
    det = FakeDet.made[0]
    det.objs = [mug, door, cup]
    for k in range(1, 3):
        t = float(k) * 1.01
        w.step(eng.publish(mk_res(t, [alice], idx=k, wh=(1920, 1080))), t)
    assert not col.of("object_appeared")                          # 2 passes: debounced
    t = 3.03
    w.step(eng.publish(mk_res(t, [alice], idx=3, wh=(1920, 1080))), t)
    app = {e.what: e for e in col.of("object_appeared")}
    assert set(app) == {"Sam's mug", "door"}, set(app)            # cup has events off
    e = app["Sam's mug"]
    assert e.data["entry_id"] == "v_81bd02" and e.data["kind"] == "visual" and e.data["name"] == "Sam's mug"
    assert e.data["near_person"] == "id:3" and e.subject == "id:3" and e.identity == 3 and e.name == "Alice"
    assert "near_person" not in app["door"].data and app["door"].data["kind"] == "builtin"
    det.objs = [door]
    for k in range(4, 7):
        t = float(k) * 1.01
        w.step(eng.publish(mk_res(t, [alice], idx=k, wh=(1920, 1080))), t)
    gone = col.of("object_gone")
    assert [g.what for g in gone] == ["Sam's mug"] and gone[0].duration > 2.0
    assert len(col.of("object_appeared")) == 2                    # no re-trigger for the door


def test_near_person_threshold():
    alice = mk_view(1, ident=3, x=300, y=600, scale=600)
    far = SceneObject("cup", 0.9, np.float32([0.9, 0.1, 0.95, 0.15]))
    assert near_person(far, [alice], 1920, 1080, 0.6) is None
    hip = alice.pose[11, :2] / np.float32([1920, 1080])
    near = SceneObject("cup", 0.9, np.float32([hip[0], hip[1], hip[0] + 0.01, hip[1] + 0.01]))
    assert near_person(near, [alice], 1920, 1080, 0.6) is alice
    assert near_person(near, [], 1920, 1080, 0.6) is None


def test_worker_reload_hot_swap_without_gap():
    w, eng, col = _worker()
    _drive(w, eng, 0.0, 2.0, [mk_view(1, ident=3)])
    old = FakeDet.made[0]
    latest = w.latest
    assert latest is not None
    gate = {"go": False}
    orig = FakeDet.__init__

    def slow_init(self, cfg, wd, h, vocab=None):
        while not gate["go"]:
            time.sleep(0.005)
        orig(self, cfg, wd, h, vocab)
    w.detector_factory = type("SlowDet", (FakeDet,), {"__init__": slow_init})
    fut = w.reload()
    assert w.state == "rebuilding"
    again = w.reload()                                    # queued as exactly one follow-up
    assert again.result(timeout=1) is False
    t = _drive(w, eng, 2.0, 4.0, [mk_view(1, ident=3)])
    assert w.detector is old and w.latest is not None and len(old.calls) >= 3     # the old one keeps running
    gate["go"] = True
    assert fut.result(timeout=5) is True
    assert w.detector is not old and w.state == "ok"
    evs = col.of("scene_vocab_changed")
    assert len(evs) == 2 and evs[-1].data["names"] == NAMES and evs[-1].data["device"] == "fake:0"
    # a failing reload keeps the detector and emits scene_vocab_failed
    cur = w.detector
    w.detector_factory = lambda *a, **k: (_ for _ in ()).throw(SceneUnavailable("missing", "no export yet"))
    assert w.reload().result(timeout=5) is False
    assert w.detector is cur and w.state == "ok"
    assert col.last("scene_vocab_failed").data["reason"] == "no export yet"
    _drive(w, eng, t, t + 2.0, [mk_view(1, ident=3)])


def test_worker_set_enabled():
    w, eng, col = _worker()
    _drive(w, eng, 0.0, 2.0)
    assert w.detector is not None
    w.set_enabled(False)
    assert w.state == "off" and w.detector is None and w.latest is None and "scene" not in eng.devices
    _drive(w, eng, 2.0, 4.0)
    assert w.detector is None
    assert isinstance(w.request_proposals().exception(timeout=0), SceneUnavailable)
    w.set_enabled(True)
    _drive(w, eng, 4.0, 5.0)
    assert w.state == "ok" and w.detector is not None


def _slow_factory(gate, hook=None):
    orig = FakeDet.__init__

    def slow_init(self, cfg, wd, h, vocab=None):
        if hook is not None:
            hook()
        while not gate["go"]:
            time.sleep(0.005)
        orig(self, cfg, wd, h, vocab)
    return type("SlowDet", (FakeDet,), {"__init__": slow_init})


def test_worker_disable_during_reload_and_lazy_load():
    # A: off while a reload builds -> the new detector is dropped, detection stays off
    w, eng, col = _worker()
    _drive(w, eng, 0.0, 2.0)
    gate = {"go": False}
    w.detector_factory = _slow_factory(gate)
    fut = w.reload()
    w.set_enabled(False)
    assert w.state == "off" and w.detector is None
    gate["go"] = True
    assert fut.result(timeout=5) is False
    assert w.detector is None and w.state == "off" and "scene" not in eng.devices
    made = FakeDet.made[-1]
    _drive(w, eng, 2.0, 5.0)
    assert not made.calls and w.detector is None                   # never detects while off
    assert not col.of("scene_vocab_changed")
    # B: off while the lazy load builds (on the scene thread) -> not installed; reload() never waits for the build
    w, eng, col = _worker()
    gate = {"go": False}
    timing = {}

    def during_build():
        t = time.perf_counter()
        f = w.reload()                                             # from another thread: must not block on the build
        timing["reload_s"] = time.perf_counter() - t
        timing["fut"] = f
        w.set_enabled(False)
        gate["go"] = True

    def hook():                                                    # first build only: the lazy load
        if "started" not in timing:
            timing["started"] = True
            threading.Thread(target=during_build, daemon=True).start()
    w.detector_factory = _slow_factory(gate, hook=hook)
    w.step(_publish(eng, 0.0), 0.0)
    timing["fut"].result(timeout=5)
    assert timing["reload_s"] < 0.2, timing
    assert w.detector is None and w.state == "off" and not w.enabled and "scene" not in eng.devices


def test_worker_stale_reload_keeps_current_detector():
    w, eng, col = _worker()
    _drive(w, eng, 0.0, 2.0)
    cur = w.detector
    cur.stale, cur.vocab_hash = False, "h1"

    class StaleDet(FakeDet):
        def __init__(self, cfg, wd, h, vocab=None):
            super().__init__(cfg, wd, h, vocab)
            self.stale, self.vocab_hash, self.wanted_hash = True, "default", "h2"
    w.detector_factory = StaleDet
    assert w.reload().result(timeout=5) is False
    assert w.detector is cur and w.state == "ok" and not col.of("scene_vocab_changed")
    # with no detector at all, the default-list fallback is taken
    w.set_enabled(False)
    w.set_enabled(True)
    _drive(w, eng, 2.0, 3.0)
    assert isinstance(w.detector, StaleDet) and w.state == "ok"
    # a stale detector is replaced by another stale one only for another default export
    s1 = w.detector
    assert w.reload().result(timeout=5) is False and w.detector is s1
    w.detector_factory = FakeDet                                   # the real export exists now
    assert w.reload().result(timeout=5) is True and w.detector is not s1


def test_worker_reload_keeps_object_debounce():
    vocab = FakeVocab({"door": ("door", "builtin", True, None), "cup": ("cup", "builtin", True, None)})
    w, eng, col = _worker(vocab=vocab)
    person = [mk_view(1, ident=3)]
    _drive(w, eng, 0.0, 1.0, person)
    door = SceneObject("door", 0.8, np.float32([0.8, 0.1, 0.95, 0.9]))
    cup = SceneObject("cup", 0.9, np.float32([0.5, 0.5, 0.55, 0.55]))
    FakeDet.made[0].objs = [door, cup]
    t = _drive(w, eng, 1.0, 5.0, person)
    assert sorted(e.what for e in col.of("object_appeared")) == ["cup", "door"]
    # reload with the cup removed from the vocabulary: no second door appearance, a closing cup object_gone
    del vocab.rows["cup"]
    vocab.version += 1
    assert w.reload().result(timeout=5) is True
    w.detector.objs = [door]
    t = _drive(w, eng, t, t + 5.0, person)
    assert sorted(e.what for e in col.of("object_appeared")) == ["cup", "door"]
    gone = col.of("object_gone")
    assert [g.what for g in gone] == ["cup"] and gone[0].duration > 1.0 and gone[0].data["entry_id"] == "cup"
    # the door closes on a source change (timed at its last sighting) ...
    eng.switch(FakeCam(name="Camera 1", source="1"))
    w.step(_publish(eng, t, person, idx=0), t)
    gone = col.of("object_gone")
    assert [g.what for g in gone] == ["cup", "door"] and gone[1].duration > 5.0, [g.duration for g in gone]
    # ... and on turning detection off
    t = _drive(w, eng, t + 0.1, t + 5.0, person)
    assert len(col.of("object_appeared")) == 3
    w.set_enabled(False)
    _drive(w, eng, t, t + 0.5, person)
    assert [g.what for g in col.of("object_gone")] == ["cup", "door", "door"]
    assert not w._obj


def test_worker_governor_idle_sample_does_not_floor_people_rate():
    w, eng, col = _worker()

    def timer(t):                                                  # every pass costs the pipeline 20 ms
        return 30.0 + (20.0 if w.passes and 0 < t - w._last_detect <= 0.9 else 0.0)
    _drive(w, eng, 0.0, 5.0, (), timer=timer)                      # idle: 0.2 Hz, one pass, one sample
    assert w.passes >= 1 and w.budget_delta_ms > cfg_budget(w), (w.passes, w.budget_delta_ms)
    assert w._gov_cap >= w.cfg.scene_hz / 2 - 1e-9, w._gov_cap      # one halving, not straight to the floor
    w._has_people = True
    assert w.hz_eff >= w.cfg.scene_hz / 2 - 1e-9, w.hz_eff


def test_worker_rate_setting_and_smoothing_switch():
    """The Objects page slider (scene_hz) applies at once; 'Keep video smooth' off ignores the governor."""
    w, eng, col = _worker()
    person = [mk_view(1, ident=3)]

    def timer(t):                                                  # every pass costs the pipeline 20 ms
        return 30.0 + (20.0 if w.passes and 0 < t - w._last_detect <= 0.9 else 0.0)
    t = _drive(w, eng, 0.0, 20.0, person, timer=timer)
    assert abs(w.hz_eff - w.cfg.scene_min_hz) < 1e-9, w.hz_eff     # governed down to the floor
    assert w.health()["hz_target"] == w.cfg.scene_hz and w.health()["governed"] is True
    # smoothing off: the chosen rate, whatever the cost
    w.cfg.scene_governor = False
    w.cfg.scene_hz = 3.0
    w.set_rate()
    assert abs(w.hz_eff - 3.0) < 1e-9
    n = w.passes
    t = _drive(w, eng, t, t + 4.0, person, timer=timer, dt=0.1)
    assert w.passes - n >= 10, w.passes - n                         # ~3 Hz for 4 s
    assert abs(w.hz_eff - 3.0) < 1e-9 and w._gov_cap == 3.0         # the governor did not act
    # smoothing back on: starts from the chosen rate, then the governor slows it again
    w.cfg.scene_governor = True
    w.set_rate()
    assert abs(w.hz_eff - 3.0) < 1e-9
    _drive(w, eng, t, t + 20.0, person, timer=timer, dt=0.1)
    assert w.hz_eff < 3.0
    # a slow setting: the idle rate never exceeds it, and 0 / silly values are clamped
    w.cfg.scene_hz = 0.1
    w.set_rate()
    w._has_people = False
    assert abs(w.base_hz - 0.1) < 1e-9
    w.cfg.scene_hz = 0.0
    assert w.target_hz == 0.05 and w.hz_eff > 0


def test_worker_drops_detector_that_keeps_failing():
    w, eng, col = _worker()
    t = _drive(w, eng, 0.0, 1.5, [mk_view(1, ident=3)])
    det = w.detector

    def boom(frame, masks=False):
        raise RuntimeError("CUDA error: device lost\nmore detail")
    det.detect = boom
    fut = w.request_proposals()
    t = _drive(w, eng, t, t + 2.5, [mk_view(1, ident=3)])
    assert w.detector is None and w.state == "error" and "device lost" in w.reason, (w.state, w.reason)
    assert "scene" not in eng.devices and w.errors == 3 and fut.done()
    assert col.last("scene_detector_state").data["state"] == "error"
    assert isinstance(w.request_proposals().exception(timeout=0), SceneUnavailable)
    n = len(FakeDet.made)
    _drive(w, eng, t, t + 10.0, [mk_view(1, ident=3)])
    assert len(FakeDet.made) == n                                  # retried only after RETRY_S
    _drive(w, eng, t + 301.0, t + 302.0, [mk_view(1, ident=3)])
    assert w.state == "ok" and w.detector is not None and len(FakeDet.made) == n + 1


class FakeStore:
    def __init__(self):
        self.version = 1
        self.scene = ""
        self.opened = []

    def open_scene(self, slug, frame_wh=None):
        self.opened.append((slug, frame_wh))
        self.scene = slug

    def placement(self, mirror):
        return SimpleNamespace(version=self.version, mirror=mirror, status="ok")


class FakeAligner:
    def __init__(self, cfg, store):
        self.calls = []
        self.needs_redetect = False
        self.state = "ok"
        self.script = []

    def step(self, frame, mirror, boxes, now, objects=None):
        self.calls.append((mirror, len(boxes), objects is not None))
        return self.script.pop(0) if self.script else []


def test_worker_alignment_placement_and_redetect():
    store = FakeStore()
    w, eng, col = _worker(store=store, aligner_factory=FakeAligner)
    al = w.aligner
    assert isinstance(al, FakeAligner)
    _drive(w, eng, 0.0, 1.0, [mk_view(1, ident=3)])
    assert store.opened and store.opened[0][0].startswith("cam-") and store.opened[0][1] == (640, 360)
    assert w.placement is not None and w.placement.mirror is False
    assert len(al.calls) == 10 and al.calls[0][1] == 1                       # every new frame, person boxes passed
    eng.camera.mirror = True                                                  # live mirror toggle
    w.step(_publish(eng, 1.0), 1.0)
    assert w.placement.mirror is True
    store.version += 1
    w.step(_publish(eng, 1.1), 1.1)
    assert w.placement.version == 2
    # view lost: the event is emitted and the next frame forces a detection pass handed to the aligner
    det = FakeDet.made[0]
    n = len(det.calls)
    al.script = [[("view_lost", {"level": "notice", "data": {"fails": 3}})]]
    al.needs_redetect = True
    w.step(_publish(eng, 1.2), 1.2)
    assert col.last("view_lost") is not None and col.last("view_lost").level == "notice"
    w.step(_publish(eng, 1.3), 1.3)
    assert len(det.calls) == n + 1 and al.calls[-1][2] is True
    # detector failures do not stop the aligner
    w.set_enabled(False)
    k = len(al.calls)
    _drive(w, eng, 2.0, 3.0)
    assert len(al.calls) == k + 10


def test_worker_thread_starts_and_stops():
    w, eng, col = _worker()
    _publish(eng, 0.0)
    w.start()
    try:
        time.sleep(0.4)
    finally:
        w.stop()
        w.join(2)
    assert not w.is_alive()
    assert FakeDet.made and FakeDet.made[0].calls


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

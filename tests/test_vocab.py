"""Editable vocabulary (docs/EXTENSIONS_SPEC.md §19): VocabStore, the embed CLI contract and VocabRebuilder.

    python tests/test_vocab.py     (or python -m pytest tests -q)

CPU-only and synthetic: text / visual embeddings and the export are fakes; no Ultralytics, torch or GPU.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fakes import Collect, ManualClock, textured  # noqa: E402

from faceengine.config import Config  # noqa: E402
from faceengine.scene.rebuild import Outcome, VocabRebuilder, onnx_stem, write_npz  # noqa: E402
from faceengine.scene.types import VocabSource, required_names, scene_vocab_list  # noqa: E402
from faceengine.scene.vocab import (NEEDS_SETUP, VocabStore, check_box, clean_name, l2n,  # noqa: E402
                                    load_vector, mean_embedding, save_vector, text_emb_name)

ROOT = Path(__file__).resolve().parent.parent
D = 16


def T():
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def vec(seed: str) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.sha1(seed.encode()).hexdigest()[:8], 16))
    return l2n(rng.standard_normal(D))


def mk(tmp: str, precompute=True, **over):
    """A Config + VocabStore under `tmp` (never data/), with the built-in catalog's text embeddings precomputed."""
    cfg = Config()
    cfg.vocab_path = str(Path(tmp) / "vocab" / "vocab.json")
    for k, v in over.items():
        setattr(cfg, k, v)
    pe = Path(tmp) / "pe"
    if precompute:
        for n in scene_vocab_list(cfg) + required_names(cfg):
            save_vector(pe / text_emb_name(cfg.scene_model, n), vec(n))
    return cfg, VocabStore(cfg, pe_dir=pe)


def ent(store, eid):
    return next(e for e in store.entries() if e["id"] == eid)


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return e
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


class FakeEmbedder:
    def __init__(self, text_ok=True, text_code=0, visual_code=0, garbage=()):
        self.text_ok, self.text_code, self.visual_code = text_ok, text_code, visual_code
        self.garbage = set(garbage)                                                  # terms written as bad files
        self.text_calls: list[list[str]] = []
        self.visual_calls: list[tuple] = []
        self.closed = 0

    def text_available(self):
        return self.text_ok

    def close(self):
        self.closed += 1

    def text(self, model, terms, out_dir):
        self.text_calls.append(list(terms))
        if self.text_code == 0:
            for t in terms:
                p = Path(out_dir) / text_emb_name(model, t)
                if t in self.garbage:
                    p.write_bytes(b"not an embedding")
                else:
                    save_vector(p, vec("text:" + t))
        return Outcome(self.text_code, "" if self.text_code == 0 else "text failed")

    def visual(self, model, image, box, out):
        self.visual_calls.append((Path(image).name, tuple(box), Path(out).name))
        assert Path(image).is_file()
        if self.visual_code == 0:
            save_vector(out, vec(f"vis:{Path(out).name}"))
        return Outcome(self.visual_code, "" if self.visual_code == 0 else "visual failed")


class FakeExporter:
    def __init__(self, cache: Path, code=0, during=None, write=True):
        self.cache, self.code, self.during, self.write = Path(cache), code, during, write
        self.calls: list[dict] = []

    def export(self, model, npz, stem, size, build_trt=False):
        with np.load(npz, allow_pickle=False) as d:
            info = {"names": d["names"].tolist(), "emb": d["embeddings"].copy(), "model": str(d["model"].item())}
        self.calls.append({"stem": stem, "size": size, "trt": build_trt, **info})
        if self.during is not None:
            self.during()
        if self.code != 0:
            return Outcome(self.code, "Traceback ...\nRuntimeError: boom")
        if self.write:                                                               # what scene.export writes
            w, h = size
            p = self.cache / "onnx" / f"{stem}_{w}x{h}.onnx"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"onnx")
            sc = {"model": model, "names": info["names"], "vocab_hash": stem.rpartition("_v")[2],
                  "input": [1, 3, h, w], "source": "embeddings",
                  "outputs": [{"name": "output0", "shape": [1, 300, 38], "dtype": "float32"},
                              {"name": "output1", "shape": [1, 32, h // 4, w // 4], "dtype": "float32"}]}
            p.with_suffix(".json").write_text(json.dumps(sc))
        return Outcome(0)


class Reloads:
    def __init__(self):
        self.n = 0

    def reload(self):
        self.n += 1


def rebuilder(cfg, store, tmp, **kw):
    clk = ManualClock(100.0)
    emit = Collect()
    rl = kw.pop("reload", None) or Reloads()
    cache = Path(tmp) / "cache"
    emb = kw.pop("embedder", None) or FakeEmbedder()
    exp = kw.pop("exporter", None) or FakeExporter(cache)
    rb = VocabRebuilder(cfg, store, emit=emit, reload=rl, embedder=emb, exporter=exp, size=(640, 384),
                        clock=clk, cache_dir=cache, **kw)
    return rb, clk, emit, rl, emb, exp


def settle(rb, clk, quiet=3.1):
    """Let the rebuilder observe the edits (as its 4 Hz poll would), then wait out the debounce and step."""
    rb.step()
    clk.advance(quiet)
    return rb.step()


# ============================================================================================== VocabStore
def test_defaults_required_forced_on():
    with T() as tmp:
        cfg, s = mk(tmp)
        assert isinstance(s, VocabSource)
        es = {e["id"]: e for e in s.entries()}
        assert list(es)[:len(scene_vocab_list(cfg))] == scene_vocab_list(cfg)       # catalog order first
        on = set(cfg.list("scene_vocab_on")) | set(required_names(cfg))
        assert {k for k, e in es.items() if e["enabled"]} == on
        for n in required_names(cfg):
            assert es[n]["required"] and es[n]["reason"].startswith("used by"), es[n]
        assert es["door"]["reason"] == "used by Doors"
        assert "Phone use" in es["cell phone"]["reason"]
        assert "Holding" in es["book"]["reason"]                                    # holding class, off by default
        assert es["book"]["enabled"] and not es["book"]["user_enabled"]
        assert not es["chair"]["enabled"] and not es["chair"]["required"]
        raises(ValueError, s.set_enabled, "door", False)
        names, keys = s.active()
        cat = [n for n in scene_vocab_list(cfg) + required_names(cfg) if n in on]
        assert names == list(dict.fromkeys(cat)), names
        assert len(keys) == len(names) and keys[0] == Path(text_emb_name(cfg.scene_model, names[0])).stem
        assert all(es[n]["active"] for n in names)
        # the runtime fallback without scene.vocab (StaticVocab.from_cfg) runs the same classes
        from faceengine.scene.types import default_active_names
        assert set(names) == set(default_active_names(cfg)), (names, default_active_names(cfg))


def test_roundtrip_bak_and_corrupt():
    with T() as tmp:
        cfg, s = mk(tmp)
        s.set_enabled("chair", True)
        s.set_events("cup", True)
        s.set_conf("cup", 0.4)
        tid = s.add_text("Pizza box")
        vid = s.add_visual("Sam's mug", textured(1, (320, 180)), [0.4, 0.5, 0.6, 0.8])
        assert s.version == 5
        path = Path(cfg.vocab_path)
        assert path.exists() and path.with_name("vocab.json.bak").exists()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["version"] == 1
        kinds = {e["id"]: e["kind"] for e in data["entries"]}
        assert kinds == {"chair": "builtin", "cup": "builtin", tid: "text", vid: "visual"}, kinds
        v = next(e for e in data["entries"] if e["id"] == vid)
        assert v["examples"][0]["still"] == f"{vid}_0.jpg" and v["examples"][0]["emb"] == f"{vid}_0.npy"
        assert (path.parent / f"{vid}_0.jpg").is_file()

        _, s2 = mk(tmp, precompute=False)
        strip = lambda es: [{k: x for k, x in e.items() if k not in ("active", "state")} for e in es]  # noqa: E731
        assert strip(s2.entries()) == strip(s.entries())
        assert s2.conf_for("cup") == 0.4 and s2.conf_for("Pizza box") is None

        # a corrupt main file: loaded from .bak, and the next save keeps the good .bak and moves the bad file aside
        good_bak = path.with_name("vocab.json.bak").read_text(encoding="utf-8")
        path.write_text("{not json", encoding="utf-8")
        _, s3 = mk(tmp, precompute=False)
        assert ent(s3, "cup")["events"] is True                                   # the .bak had cup events on
        s3.set_enabled("bowl", True)
        assert path.with_name("vocab.json.bak").read_text(encoding="utf-8") == good_bak
        assert list(path.parent.glob("vocab.json.corrupt-*"))
        assert json.loads(path.read_text(encoding="utf-8"))["entries"]


def test_validation():
    with T() as tmp:
        cfg, s = mk(tmp, vocab_max=14)
        for bad in ("", "   ", "x" * 41, "a,b", "tab\x07"):
            raises(ValueError, s.add_text, bad)
        assert clean_name("  red   mug ") == "red mug"
        assert len(clean_name("x" * 40)) == 40
        img = textured(2, (320, 180))
        raises(ValueError, s.add_visual, "thing", img, [0.1, 0.1, 0.1 + 15 / 320, 0.5])     # 15 px wide
        raises(ValueError, s.add_visual, "thing", img, [0.1, 0.1, 0.5, 0.1 + 15 / 180])     # 15 px tall
        raises(ValueError, s.add_visual, "thing", img, [-0.2, 0.1, 0.5, 0.5])                # outside
        raises(ValueError, s.add_visual, "thing", img, [0.1, 0.1, 1.3, 0.5])
        raises(ValueError, s.add_visual, "thing", np.zeros((10, 10), np.uint8), [0, 0, 1, 1])
        assert check_box([0.5, 0.5, 0.1, 0.1], (320, 180), 16) == [0.1, 0.1, 0.5, 0.5]       # reordered
        assert check_box([0.0, 0.0, 1.0004, 1.0], (320, 180), 16)[2] == 1.0                   # slack clipped
        raises(ValueError, s.set_conf, "cup", 1.5)
        raises(ValueError, s.set_conf, "cup", 0.0)
        s.set_conf("cup", None)
        raises(KeyError, s.set_enabled, "t_nope", True)
        raises(ValueError, s.rename, "cup", "mug")
        raises(ValueError, s.remove, "cup")
        # vocab_max: 10 default-on + book (holding, required) = 11 wanted; 3 more fit, the 4th is refused
        for n in ("chair", "bowl", "clock"):
            s.set_enabled(n, True)
        e = raises(ValueError, s.set_enabled, "pizza", True)
        assert "14" in str(e)
        raises(ValueError, s.add_text, "pizza box")
        assert len(s.active()[0]) == 14
        v0 = s.version
        raises(ValueError, s.set_enabled, "dog", True)
        assert s.version == v0                                                      # refused edits change nothing


def test_dedupe():
    with T() as tmp:
        cfg, s = mk(tmp)
        assert s.add_text("DOOR") == "door"
        assert s.add_text(" Chair ") == "chair" and ent(s, "chair")["enabled"]       # enables the built-in
        a = s.add_text("pizza box")
        assert s.add_text("Pizza  Box") == a
        assert sum(1 for e in s.entries() if e["kind"] == "text") == 1
        img = textured(3, (320, 180))
        raises(ValueError, s.add_visual, "Cup", img, [0.1, 0.1, 0.5, 0.5])
        raises(ValueError, s.add_visual, "PIZZA box", img, [0.1, 0.1, 0.5, 0.5])
        v = s.add_visual("Sam's mug", img, [0.1, 0.1, 0.5, 0.5])
        assert s.add_visual("sam's MUG", textured(4, (320, 180)), [0.2, 0.2, 0.6, 0.6]) == v
        e = ent(s, v)
        assert e["examples"] == 2 and e["name"] == "Sam's mug"
        assert [x["still"] for x in e["example_list"]] == [f"{v}_0.jpg", f"{v}_1.jpg"]
        assert s.add_text("sam's mug") == v                                           # no duplicate class names
        raises(ValueError, s.rename, a, "Sam's Mug")
        s.rename(a, "pizza boxes")
        assert ent(s, a)["prompt"] == "pizza boxes"
        assert s.visual_names() == ["Sam's mug"]


def test_active_order_hash_and_pending():
    with T() as tmp:
        cfg, s = mk(tmp)
        h0 = s.active_hash()
        assert h0 == s.active_hash() and len(h0) == 8
        _, s2 = mk(tmp)
        assert s2.active_hash() == h0                                                 # same set -> same hash
        s.set_enabled("chair", True)
        h1 = s.active_hash()
        assert h1 != h0
        names = s.active()[0]
        assert names.index("chair") < names.index("laptop")                         # catalog order, not toggle order
        s.set_enabled("chair", False)
        assert s.active_hash() == h0

        # a custom word without an embedding yet: pending, not active, hash unchanged
        t = s.add_text("pizza box")
        assert "pizza box" not in s.active()[0] and s.active_hash() == h0
        assert ent(s, t)["state"] == "pending" and not ent(s, t)["active"]
        save_vector(s.pe_dir / text_emb_name(cfg.scene_model, "pizza box"), vec("pb"))
        assert s.active()[0][-1] == "pizza box"                                      # custom after the catalog
        h2 = s.active_hash()
        assert h2 != h0 and ent(s, t)["active"] and ent(s, t)["state"] == ""

        # visual: active once an example embedding exists; another example changes the hash
        v = s.add_visual("Sam's mug", textured(5, (320, 180)), [0.1, 0.1, 0.5, 0.5])
        assert s.active_hash() == h2
        save_vector(s.dir / f"{v}_0.npy", vec("e0"))
        h3 = s.active_hash()
        assert h3 != h2 and s.active()[0][-2:] == ["pizza box", "Sam's mug"]
        assert s.active()[1][-1] == "visual:" + v
        s.add_visual("Sam's mug", textured(6, (320, 180)), [0.2, 0.2, 0.6, 0.6])
        assert s.active_hash() == h3                                                  # second example not embedded
        save_vector(s.dir / f"{v}_1.npy", vec("e1"))
        h4 = s.active_hash()
        assert h4 != h3
        s.set_enabled(v, False)
        assert "Sam's mug" not in s.active()[0]
        s.set_enabled(v, True)
        assert s.active_hash() == h4
        # removing deletes the stills and embeddings
        s.remove(v)
        assert not list(s.dir.glob(f"{v}_*"))
        assert s.active_hash() == h2


def test_mean_embedding_normalised():
    a, b = vec("a"), vec("b")
    m = mean_embedding([a, b])
    assert abs(float(np.linalg.norm(m)) - 1.0) < 1e-5
    ref = (a + b) / np.linalg.norm(a + b)
    assert np.allclose(m, ref, atol=1e-5)
    assert np.allclose(mean_embedding([a * 5.0]), a, atol=1e-5)                       # one example: itself, unit
    assert np.allclose(mean_embedding([a.reshape(1, 1, D), b.reshape(1, D)]), ref, atol=1e-5)
    raises(ValueError, mean_embedding, [])
    raises(ValueError, mean_embedding, [a, -a])                                      # no direction
    raises(ValueError, mean_embedding, [a, np.ones(D + 1)])
    raises(ValueError, l2n, np.zeros(4))
    with T() as tmp:
        p = Path(tmp) / "x.npy"
        save_vector(p, a.reshape(1, 1, D))
        assert load_vector(p).shape == (D,)


def test_text_emb_name_and_thumbnail():
    n = text_emb_name("yoloe-26s-seg", "pizza box")
    assert n == "text_" + hashlib.sha1(b"yoloe-26s-segpizza box").hexdigest()[:12] + ".npy"
    assert text_emb_name("yoloe-26n-seg", "pizza box") != n
    with T() as tmp:
        cfg, s = mk(tmp)
        v = s.add_visual("thing", textured(7, (640, 360)), [0.25, 0.25, 0.5, 0.75])
        th = s.thumbnail(v)
        assert th is not None and th.shape == (88, 88, 3)
        assert s.thumbnail("nope") is None and s.still_path(v) == s.dir / f"{v}_0.jpg"
        big = s.add_visual("wide", textured(8, (2560, 1440)), [0.1, 0.1, 0.2, 0.2])
        import cv2
        im = cv2.imread(str(s.still_path(big)))
        assert im.shape[1] == 1920                                                   # downscaled, box normalised
        assert ent(s, big)["example_list"][0]["wh"] == [2560, 1440]


def test_concurrent_edits_are_consistent():
    with T() as tmp:
        cfg, s = mk(tmp)
        errs = []

        def worker(i):
            try:
                for k in range(10):
                    s.set_events("cup", (i + k) % 2 == 0)
                    s.add_text(f"thing {i} {k % 3}")
                    s.active_hash()
            except Exception as e:                                                   # noqa: BLE001
                errs.append(e)

        th = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in th:
            t.start()
        for t in th:
            t.join(10)
        assert not errs, errs
        texts = sorted(e["name"] for e in s.entries() if e["kind"] == "text")
        assert texts == sorted(f"thing {i} {k}" for i in range(4) for k in range(3))
        _, s2 = mk(tmp, precompute=False)                                            # the newest snapshot was saved
        assert sorted(e["name"] for e in s2.entries() if e["kind"] == "text") == texts


# ============================================================================================== VocabRebuilder
def test_rebuilder_initial_build_and_npz():
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        assert rb.step() is True                                                     # first look: immediate
        assert len(exp.calls) == 1 and rl.n == 1 and rb.state == "ready"
        c = exp.calls[0]
        names = s.active()[0]
        assert c["names"] == names and c["emb"].shape == (1, len(names), D) and c["emb"].dtype == np.float32
        assert np.allclose(np.linalg.norm(c["emb"][0], axis=1), 1.0, atol=1e-5)
        assert c["model"] == "yoloe-26s" and c["size"] == (640, 384) and not c["trt"]
        assert c["stem"] == onnx_stem(cfg.scene_model, s.active_hash()) == f"{cfg.scene_model}_v{rb.ready_hash}"
        assert emb.text_calls == [] and emb.visual_calls == []                       # catalog precomputed
        assert rb.step() is False                                                    # nothing changed

        # a restart with the ONNX already built: no export, no reload (the worker loads it lazily)
        rb2, _, _, rl2, _, exp2 = rebuilder(cfg, s, tmp)
        assert rb2.step() is True and exp2.calls == [] and rl2.n == 0 and rb2.ready_hash == s.active_hash()


def test_rebuilder_debounce_collapses_toggles():
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        rb.step()
        assert len(exp.calls) == 1
        for n in ("chair", "bowl", "clock", "pizza", "dog"):                         # 5 rapid toggles
            s.set_enabled(n, True)
            clk.advance(0.5)
            assert rb.step() is False
        assert rb.state == "waiting"
        clk.advance(2.9)
        assert rb.step() is False                                                    # 2.9 s after the last edit
        clk.advance(0.2)
        assert rb.step() is True
        assert len(exp.calls) == 2 and rl.n == 2
        assert {"chair", "bowl", "clock", "pizza", "dog"} <= set(exp.calls[1]["names"])
        clk.advance(10)
        assert rb.step() is False and len(exp.calls) == 2

        # toggled on and off again within the debounce: the same vocabulary, nothing rebuilt or reloaded
        s.set_enabled("guitar", True)
        s.set_enabled("guitar", False)
        assert rb.step() is False                                                    # the thread polls 4x / s
        clk.advance(3.5)
        assert rb.step() is True
        assert len(exp.calls) == 2 and rl.n == 2
        # back to an earlier set whose ONNX exists: reload without exporting
        for n in ("chair", "bowl", "clock", "pizza", "dog"):
            s.set_enabled(n, False)
        rb.step()
        clk.advance(3.5)
        rb.step()
        assert len(exp.calls) == 2 and rl.n == 3 and rb.ready_hash == s.active_hash()


def test_rebuilder_mid_build_request_one_followup():
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        rb.step()

        def edits():                                                                 # 3 edits while exporting
            if len(exp.calls) == 2:
                for n in ("bowl", "clock", "pizza"):
                    s.set_enabled(n, True)
                clk.advance(1.0)

        exp.during = edits
        s.set_enabled("chair", True)
        assert settle(rb, clk) is True and len(exp.calls) == 2
        assert "bowl" not in exp.calls[1]["names"]
        for _ in range(20):                                                          # 10 s of polling
            clk.advance(0.5)
            rb.step()
        assert len(exp.calls) == 3, [c["names"][-3:] for c in exp.calls]
        assert {"chair", "bowl", "clock", "pizza"} <= set(exp.calls[2]["names"])
        assert rl.n == 3 and rb.ready_hash == s.active_hash()


def test_rebuilder_failure_keeps_old_detector():
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        rb.step()
        old = rb.ready_hash
        exp.code = 1
        s.set_enabled("chair", True)
        settle(rb, clk)
        assert rl.n == 1 and rb.ready_hash == old and rb.state == "failed"
        ev = emit.last("scene_vocab_failed")
        assert ev is not None and ev.level == "warn"
        assert "boom" in ev.data["tail"] and ev.data["code"] == 1 and "exit 1" in ev.data["reason"]
        assert rb.status()["failures"] == 1
        rb.step()                                                                    # no edit: no retry loop
        assert len(exp.calls) == 2
        exp.code = 0
        rb.request()                                                                 # explicit retry
        rb.step()
        assert len(exp.calls) == 3 and rl.n == 2 and rb.ready_hash == s.active_hash() != old
        rb.optimize()                                                                # TensorRT build on request
        rb.step()
        assert exp.calls[-1]["trt"] is True and len(exp.calls) == 4


def test_rebuilder_embeds_missing_once():
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        rb.step()
        t = s.add_text("pizza box")
        v = s.add_visual("Sam's mug", textured(9, (320, 180)), [0.1, 0.2, 0.5, 0.6])
        s.add_visual("Sam's mug", textured(10, (320, 180)), [0.3, 0.2, 0.7, 0.6])
        settle(rb, clk)
        assert emb.text_calls == [["pizza box"]]
        assert [c[2] for c in emb.visual_calls] == [f"{v}_0.npy", f"{v}_1.npy"]
        assert emb.visual_calls[0][1] == (0.1, 0.2, 0.5, 0.6)
        last = exp.calls[-1]
        assert last["names"][-2:] == ["pizza box", "Sam's mug"]
        mug = last["emb"][0, -1]
        assert np.allclose(mug, mean_embedding([vec(f"vis:{v}_0.npy"), vec(f"vis:{v}_1.npy")]), atol=1e-5)
        assert ent(s, t)["state"] == "" and ent(s, v)["state"] == "" and ent(s, v)["active"]
        s.set_events(t, False)
        settle(rb, clk)                                                                    # events only: same vocabulary
        assert len(emb.text_calls) == 1 and len(emb.visual_calls) == 2 and len(exp.calls) == 2


def test_rebuilder_text_needs_setup_visual_still_works():
    with T() as tmp:
        cfg, s = mk(tmp)
        emb = FakeEmbedder(text_ok=False)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, embedder=emb)
        rb.step()
        t = s.add_text("pizza box")
        v = s.add_visual("Sam's mug", textured(11, (320, 180)), [0.1, 0.2, 0.5, 0.6])
        settle(rb, clk)
        assert emb.text_calls == []                                                  # no subprocess without clip
        assert ent(s, t)["state"] == NEEDS_SETUP and not ent(s, t)["active"]
        assert "uv pip install" in rb.status()["needs_setup"]
        names = exp.calls[-1]["names"]
        assert "Sam's mug" in names and "pizza box" not in names and rl.n == 2
        # clip installed later: retry() embeds the word
        emb.text_ok = True
        s.retry()
        settle(rb, clk)
        assert emb.text_calls == [["pizza box"]] and "pizza box" in exp.calls[-1]["names"]
        assert ent(s, t)["state"] == "" and rb.status()["needs_setup"] == ""


def test_rebuilder_notices_clip_installed_without_edits():
    with T() as tmp:
        cfg, s = mk(tmp)
        emb = FakeEmbedder(text_ok=False)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, embedder=emb)
        rb.step()
        t = s.add_text("pizza box")
        settle(rb, clk)
        assert ent(s, t)["state"] == NEEDS_SETUP and len(exp.calls) == 1             # same set: nothing exported
        n_exports = len(exp.calls)
        clk.advance(40)
        assert rb.step() is False                                                    # still no clip: no build
        emb.text_ok = True                                                           # installed while running
        clk.advance(10)
        assert rb.step() is False                                                    # checked at most every 30 s
        clk.advance(25)
        assert rb.step() is True
        assert emb.text_calls == [["pizza box"]] and len(exp.calls) == n_exports + 1
        assert "pizza box" in exp.calls[-1]["names"] and ent(s, t)["state"] == "" and ent(s, t)["active"]
        clk.advance(60)
        assert rb.step() is False                                                    # no needs_setup: no polling


def test_rebuilder_output_is_what_the_detector_loads():
    """The naming contract between rebuild (NPZ + export stem) and scene.detector (find_onnx by active_hash, per-class
    conf from VocabSource.conf_for): a real SceneDetector with a fake runtime loads exactly the rebuilt export."""
    import faceengine.scene.detector as detmod
    from faceengine.scene.decode import input_size

    class FakeRuntime:
        def __init__(self, path, devs, shape, batch_outputs=True, name=None):
            h, w = shape[2], shape[3]
            self.device = "fake:0"
            self.outs = [np.zeros((1, 300, 38), np.float32), np.zeros((1, 32, h // 4, w // 4), np.float32)]

        def image(self, img, mean, scale):
            return [o.copy() for o in self.outs]

    with T() as tmp:
        cfg, s = mk(tmp)
        s.set_conf("cup", 0.6)
        tid = s.add_text("pizza box")
        s.set_conf(tid, 0.45)
        cache = Path(tmp) / "cache"
        exp = FakeExporter(cache)
        rb = VocabRebuilder(cfg, s, emit=Collect(), reload=Reloads(), embedder=FakeEmbedder(), exporter=exp,
                            frame_size=(1280, 720), clock=ManualClock(5.0), cache_dir=cache)
        assert rb.step() is True
        iw, ih = input_size(1280, 720, cfg.scene_imgsz)
        assert exp.calls[-1]["size"] == (iw, ih)
        old = detmod.CACHE
        detmod.CACHE = cache
        try:
            det = detmod.SceneDetector(cfg, 1280, 720, s, model_factory=FakeRuntime)
        finally:
            detmod.CACHE = old
        names = s.active()[0]
        assert not det.stale and det.names == names and "pizza box" in names
        assert det.wanted_hash == s.active_hash() == rb.ready_hash == det.vocab_hash
        thr = det.conf_array()
        assert abs(thr[names.index("cup")] - 0.6) < 1e-6 and abs(thr[names.index("pizza box")] - 0.45) < 1e-6
        assert abs(thr[names.index("door")] - cfg.scene_conf) < 1e-6
        s.set_conf("door", 0.7)                                                      # conf edits: no rebuild needed
        assert abs(det.conf_array()[names.index("door")] - 0.7) < 1e-6 and s.active_hash() == det.wanted_hash


def test_rebuilder_embedding_failures_not_retried():
    with T() as tmp:
        cfg, s = mk(tmp)
        emb = FakeEmbedder(text_code=1, visual_code=1)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, embedder=emb)
        rb.step()
        t = s.add_text("pizza box")
        v = s.add_visual("Sam's mug", textured(12, (320, 180)), [0.1, 0.2, 0.5, 0.6])
        settle(rb, clk)
        assert ent(s, t)["state"].startswith("error") and ent(s, v)["state"].startswith("error")
        reasons = [e.data["reason"] for e in emit.of("scene_vocab_failed")]
        assert any("pizza box" in r for r in reasons) and any("Sam's mug" in r for r in reasons), reasons
        s.set_enabled("chair", True)
        settle(rb, clk)
        assert len(emb.text_calls) == 1 and len(emb.visual_calls) == 1               # not retried on other edits
        assert "chair" in exp.calls[-1]["names"]


def test_rebuilder_unreadable_embedding_dropped_consistently():
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, embedder=FakeEmbedder(garbage={"pizza box"}))
        emb = rb.embedder
        rb.step()
        # a built-in with a bad file: deleted and learned again in the same build (never left out for good)
        p = s.pe_dir / text_emb_name(cfg.scene_model, "chair")
        p.write_bytes(b"garbage")
        s.set_enabled("chair", True)
        settle(rb, clk)
        assert emb.text_calls == [["chair"]] and "chair" in exp.calls[-1]["names"]
        assert load_vector(p).shape == (D,) and ent(s, "chair")["state"] == ""
        assert rb.ready_hash == s.active_hash()                                      # the store agrees
        # a custom word whose fresh embedding is bad too: learned once more, then left out with an error state
        t = s.add_text("pizza box")
        settle(rb, clk)
        assert emb.text_calls[1:] == [["pizza box"], ["pizza box"]]
        assert "pizza box" not in exp.calls[-1]["names"] and ent(s, t)["state"].startswith("error")
        assert rb.ready_hash == s.active_hash()
        s.set_enabled("bowl", True)                                                  # other edits: not retried
        settle(rb, clk)
        assert len(emb.text_calls) == 3


def test_rebuilder_required_class_recovers_from_a_bad_file_without_clip():
    """A required class (cell phone) whose precomputed file is bad while clip is missing: 'needs setup', not a
    sticky error; once clip appears it is learned again without any edit."""
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, embedder=FakeEmbedder(text_ok=False))
        emb = rb.embedder
        p = s.pe_dir / text_emb_name(cfg.scene_model, "cell phone")
        p.write_bytes(b"\x93NUMPY broken")
        rb.step()
        assert "cell phone" not in exp.calls[-1]["names"] and ent(s, "cell phone")["state"] == NEEDS_SETUP
        emb.text_ok = True
        clk.advance(31)
        assert rb.step() is True
        assert emb.text_calls == [["cell phone"]] and "cell phone" in exp.calls[-1]["names"]
        assert ent(s, "cell phone")["state"] == "" and rb.ready_hash == s.active_hash()


def test_rebuilder_transient_read_error_keeps_the_file():
    import faceengine.scene.rebuild as rbmod
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        p = s.pe_dir / text_emb_name(cfg.scene_model, "cell phone")
        real, fails = rbmod.load_vector, [2]

        def flaky(path):
            if Path(path) == p and fails[0] > 0:
                fails[0] -= 1
                raise PermissionError(13, "being used by another process")
            return real(path)

        rbmod.load_vector = flaky
        try:
            assert rb.step() is True
            assert p.is_file() and exp.calls == [] and ent(s, "cell phone")["state"] == ""
            assert rb.state == "waiting" and emit.of("scene_vocab_failed") == []
            clk.advance(rbmod.RETRY_MIN_S + 0.1)
            rb.step()                                                                # still locked: backoff doubles
            assert exp.calls == [] and rb._retry_at - clk() > rbmod.RETRY_MIN_S
            clk.advance(2 * rbmod.RETRY_MIN_S + 0.1)
            assert rb.step() is True
        finally:
            rbmod.load_vector = real
        assert len(exp.calls) == 1 and "cell phone" in exp.calls[0]["names"] and rb.state == "ready"
        assert rb.ready_hash == s.active_hash() and emb.text_calls == []


class FakeWorker:
    """SceneWorker stand-in: reload() -> Future, state / reason / enabled / detector, set_progress."""

    def __init__(self):
        import concurrent.futures
        self.Future = concurrent.futures.Future
        self.result = True
        self.state, self.reason, self.enabled = "ok", "", True
        self.detector = None
        self.calls = 0
        self.progress: list[str] = []
        self.futs: list = []

    def reload(self):
        self.calls += 1
        f = self.Future()
        self.futs.append(f)
        if self.result is not None:
            f.set_result(self.result)
        return f

    def set_progress(self, text):
        self.progress.append(text)


def test_rebuilder_watches_the_worker_reload():
    from types import SimpleNamespace
    with T() as tmp:
        cfg, s = mk(tmp)
        w = FakeWorker()
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, reload=w)
        rb.step()                                                                    # initial export + reload
        h0 = rb.ready_hash
        w.detector = SimpleNamespace(vocab_hash=h0, stale=False)
        assert w.calls == 1 and rb.state == "ready"
        # the worker fails to load the new list (e.g. the device can't compile it): failed, not "ready"
        w.result = False
        s.set_enabled("chair", True)
        settle(rb, clk)
        assert w.calls == 2 and rb.state == "failed" and rb.ready_hash is None
        assert "could not be loaded" in rb.status()["last_error"]
        assert "Updating…" in w.progress and any(t.startswith("Building detector") for t in w.progress)
        assert w.progress[-1] == ""
        # an edit that lands on the same vocabulary reloads again (no export)
        w.result = True
        s.set_conf("chair", 0.5)
        settle(rb, clk)
        assert w.calls == 3 and len(exp.calls) == 2 and rb.state == "ready" and rb.ready_hash == s.active_hash()
        # a reload queued behind a running one answers False at once: wait for the worker, then check its detector
        w.result, w.state = False, "rebuilding"
        s.set_enabled("bowl", True)
        settle(rb, clk)
        assert w.calls == 4 and rb.state == "ready"
        rb.step()
        assert rb.state == "ready"                                                   # still rebuilding: no verdict
        w.state, w.detector = "ok", SimpleNamespace(vocab_hash=s.active_hash(), stale=False)
        rb.step()
        assert rb.state == "ready" and rb.ready_hash == s.active_hash()
        # detection turned off: not a failure
        w.enabled, w.state = False, "off"
        s.set_enabled("clock", True)
        settle(rb, clk)
        assert rb.state == "ready"
        # a pending Future resolved later
        w.enabled, w.state, w.result = True, "ok", None
        s.set_enabled("pizza", True)
        settle(rb, clk)
        assert rb.state == "ready"
        w.futs[-1].set_result(False)
        rb.step()
        assert rb.state == "failed" and rb.ready_hash is None


def test_rebuilder_worker_passed_as_bound_reload():
    """reload=worker.reload (a bound method) still reaches the worker's state, detector and set_progress."""
    with T() as tmp:
        cfg, s = mk(tmp)
        w = FakeWorker()
        w.result = False
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, reload=w.reload)
        rb.step()
        assert w.calls == 1 and rb.state == "failed" and rb.ready_hash is None
        assert any(t.startswith("Building detector") for t in w.progress)


def test_rebuilder_clip_found_but_broken_backs_off():
    class Emb(FakeEmbedder):
        sig = ("clip", 1)

        def text_signature(self):
            return self.sig

    with T() as tmp:
        cfg, s = mk(tmp)
        emb = Emb(text_code=3)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, embedder=emb)
        rb.step()
        t = s.add_text("pizza box")
        settle(rb, clk)
        assert emb.text_calls == [["pizza box"]] and ent(s, t)["state"] == NEEDS_SETUP
        assert len(emit.of("scene_vocab_failed")) == 1
        for _ in range(6):                                                           # 3 idle minutes
            clk.advance(31)
            assert rb.step() is False
        assert len(emb.text_calls) == 1 and len(emit.of("scene_vocab_failed")) == 1
        s.set_enabled("chair", True)                                                 # an edit: one more try, quiet
        settle(rb, clk)
        assert len(emb.text_calls) == 2 and len(emit.of("scene_vocab_failed")) == 1
        emb.sig, emb.text_code = ("clip", 2), 0                                      # reinstalled: noticed alone
        clk.advance(31)
        assert rb.step() is True
        assert len(emb.text_calls) == 3 and "pizza box" in exp.calls[-1]["names"] and ent(s, t)["state"] == ""


def test_rebuilder_trt_only_failure_keeps_ready():
    class TrtFails(FakeExporter):
        def export(self, model, npz, stem, size, build_trt=False):
            out = super().export(model, npz, stem, size, build_trt)
            return Outcome(1, "[warn] TensorRT build failed: no GPU (OpenVINO is used instead)") if build_trt else out

    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp, exporter=TrtFails(Path(tmp) / "cache"))
        rb.step()
        h = rb.ready_hash
        rb.optimize()
        rb.step()
        st = rb.status()
        assert exp.calls[-1]["trt"] and st["state"] == "ready" and st["hash"] == h and rb.failed_hash is None
        assert "GPU engine build failed" in st["warning"] and emit.of("scene_vocab_failed") == []
        assert rl.n == 1                                                             # same vocabulary: no reload
        # an export that fails before writing the ONNX is still a failure
        rb.exporter.write = False
        s.set_enabled("chair", True)
        rb.step()
        rb.optimize()
        rb.step()
        assert rb.state == "failed" and rb.ready_hash == h and len(emit.of("scene_vocab_failed")) == 1


def test_rebuilder_prunes_old_exports():
    from faceengine.scene.types import StaticVocab
    with T() as tmp:
        cfg, s = mk(tmp, vocab_cache_keep=2)
        cache = Path(tmp) / "cache"
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        dh = StaticVocab.from_cfg(cfg).active_hash()                                 # a setup-time export
        dflt = cache / "onnx" / f"{cfg.scene_model}_v{dh}_640x384.onnx"
        dflt.parent.mkdir(parents=True)
        dflt.write_bytes(b"onnx")
        dflt.with_suffix(".json").write_text("{}")
        other = cache / "onnx" / "yolo11n_v12345678_640x384.onnx"                    # another model: untouched
        other.write_bytes(b"x")
        engine = cache / "trt" / f"{cfg.scene_model}_v{{}}_640x384_1x3x384x640_fp16_trt10.engine"
        hashes = []
        for n in ("chair", "bowl", "clock", "pizza", "dog"):
            s.set_enabled(n, True)
            settle(rb, clk)
            hashes.append(rb.ready_hash)
            e = Path(str(engine).format(rb.ready_hash))
            e.parent.mkdir(exist_ok=True)
            e.write_bytes(b"e")
            time.sleep(0.02)                                                         # distinct "last used" times
        onnx = sorted(p.name for p in (cache / "onnx").glob(f"{cfg.scene_model}_v*.onnx"))
        live = {p.name.split("_v")[1][:8] for p in (cache / "onnx").glob(f"{cfg.scene_model}_v*.onnx")}
        assert hashes[-1] in live and dh in live and dflt.is_file() and other.is_file(), onnx
        assert len(live - {dh}) <= 3, onnx                                           # current + 2 kept
        assert hashes[0] not in live and rb.pruned > 0
        assert not (cache / "yoloe" / f"{cfg.scene_model}_v{hashes[0]}.npz").exists()
        assert not Path(str(engine).format(hashes[0])).exists()
        assert Path(str(engine).format(hashes[-1])).exists()
        assert (cache / "yoloe" / f"{cfg.scene_model}_v{hashes[-1]}.npz").exists()


def test_rebuilder_export_stage_errors_are_reported_and_retry_works():
    class Raises(FakeExporter):
        boom = True

        def export(self, model, npz, stem, size, build_trt=False):
            if self.boom:
                raise OSError(28, "No space left on device")
            return super().export(model, npz, stem, size, build_trt)

    with T() as tmp:
        cfg, s = mk(tmp)
        cache = Path(tmp) / "cache"
        exp = Raises(cache)
        clk = ManualClock(100.0)
        emit = Collect()
        rb = VocabRebuilder(cfg, s, emit=emit, reload=Reloads(), embedder=FakeEmbedder(), exporter=exp,
                            frame_size=lambda: (0, 0), clock=clk, cache_dir=cache)
        assert rb.step() is True
        ev = emit.last("scene_vocab_failed")
        assert rb.state == "failed" and ev is not None and "No space left" in ev.data["reason"]
        assert rb.failed_hash == s.active_hash()
        clk.advance(60)
        assert rb.step() is False                                                    # no edit: no loop
        exp.boom = False
        s.retry()                                                                    # the user's retry
        assert rb.step() is True and rb.state == "ready" and len(exp.calls) == 1
        from faceengine.scene.decode import input_size
        assert exp.calls[0]["size"] == input_size(cfg.cam_width, cfg.cam_height, cfg.scene_imgsz)  # (0, 0) frame
        # an export failure (exit 1) is retried by VocabStore.retry() too
        exp.code = 1
        s.set_enabled("chair", True)
        settle(rb, clk)
        assert rb.state == "failed" and len(exp.calls) == 2
        exp.code = 0
        s.retry()
        assert rb.step() is True and rb.state == "ready" and len(exp.calls) == 3


def test_rebuilder_stop_halts_between_stages_and_closes_subprocesses():
    with T() as tmp:
        cfg, s = mk(tmp)
        rb, clk, emit, rl, emb, exp = rebuilder(cfg, s, tmp)
        exp.close = lambda: setattr(exp, "closed", True)
        exp.during = rb.stop                                                          # quit while exporting
        rb.step()
        assert len(exp.calls) == 1 and rl.n == 0 and emb.closed == 1 and exp.closed


def test_subprocess_runner_close_kills_the_child():
    from faceengine.scene.rebuild import SubprocessRunner
    r = SubprocessRunner(timeout_s=120, poll_s=0.1)
    out: list = []
    th = threading.Thread(target=lambda: out.append(r("timeit", ["-n", "1", "-r", "1", "import time; time.sleep(60)"])))
    th.start()
    t_end = time.time() + 20
    while r._proc is None and time.time() < t_end:
        time.sleep(0.05)
    p = r._proc
    assert p is not None
    time.sleep(0.3)
    t0 = time.time()
    r.close()
    th.join(15)
    assert not th.is_alive() and time.time() - t0 < 15
    assert out[0].code != 0 and "stopped" in out[0].tail and p.poll() is not None
    assert r("timeit", ["pass"]).tail == "stopped"                                  # closed: no new children
    # a timeout kills the child too
    r2 = SubprocessRunner(timeout_s=1, poll_s=0.1)
    t0 = time.time()
    o = r2("timeit", ["-n", "1", "-r", "1", "import time; time.sleep(60)"])
    assert o.code == 1 and "timed out" in o.tail and time.time() - t0 < 20


def test_entries_cached_and_entry_for():
    with T() as tmp:
        cfg, s = mk(tmp)
        a, b = s.entries(), s.entries()
        assert a == b and a is not b and s._view[1] is s._view_locked()[1]
        a[0]["name"] = "mutated"
        assert s.entries()[0]["name"] != "mutated"                                  # callers get copies
        rev = s.entries_rev()
        s.entries()
        s.active()
        assert s.entries_rev() == rev                                               # reads don't invalidate
        assert s.entry_for("cup")["id"] == "cup" and s.entry_for("CUP")["id"] == "cup"
        assert s.entry_for("nope") is None and s.get("cup")["name"] == "cup"
        t = s.add_text("Pizza box")
        assert s.entry_for("pizza box")["id"] == t and s.entry_for("Pizza box")["state"] == "pending"
        s.set_state(t, "error: x")
        assert s.entry_for("Pizza box")["state"] == "error: x" and s.entries_rev() != rev
        save_vector(s.pe_dir / text_emb_name(cfg.scene_model, "Pizza box"), vec("pb"))
        s.set_state(t, "")
        assert not s.entry_for("Pizza box")["active"]                                # existence not seen yet
        s.active()
        assert s.entry_for("Pizza box")["active"] and s.entry_for("Pizza box")["state"] == ""
        v = s.add_visual("mug", textured(1, (320, 180)), [0.1, 0.1, 0.5, 0.5])
        e = s.entry_for("mug")
        e["example_list"][0]["box"][0] = 9.0
        assert s.entry_for("mug")["example_list"][0]["box"][0] == 0.1 and e["id"] == v
        r0 = s.retries
        s.retry()
        assert s.retries == r0 + 1


def test_rebuilder_thread_runs_and_stops():
    with T() as tmp:
        cfg, s = mk(tmp, vocab_rebuild_debounce_s=0.05)
        cache = Path(tmp) / "cache"
        exp = FakeExporter(cache)
        rl = Reloads()
        rb = VocabRebuilder(cfg, s, emit=Collect(), reload=rl.reload, embedder=FakeEmbedder(), exporter=exp,
                            size=(640, 384), cache_dir=cache, poll_s=0.02)
        rb.start()
        try:
            t_end = time.time() + 5
            while len(exp.calls) < 1 and time.time() < t_end:
                time.sleep(0.02)
            s.set_enabled("chair", True)
            while (len(exp.calls) < 2 or rl.n < 2) and time.time() < t_end:    # reload follows the export
                time.sleep(0.02)
            assert len(exp.calls) == 2 and rl.n == 2 and rb.name == "vocab" and rb.daemon
        finally:
            rb.stop()
            rb.join(2)
        assert not rb.is_alive()


def test_write_npz_layout():
    with T() as tmp:
        p = write_npz(Path(tmp) / "a.npz", ["door", "Sam's mug"], [vec("a"), vec("b")], "yoloe-26s-seg")
        with np.load(p, allow_pickle=False) as d:
            assert set(d.files) == {"embeddings", "names", "model"}
            assert d["embeddings"].shape == (1, 2, D) and d["embeddings"].dtype == np.float32
            assert d["names"].dtype.kind == "U" and d["names"].tolist() == ["door", "Sam's mug"]
            assert d["model"].ndim == 0 and str(d["model"].item()) == "yoloe-26s"


# ============================================================================================== embed CLI / imports
def _run(args, timeout=60):
    return subprocess.run([sys.executable, *args], cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)


def test_embed_cli_exit_codes():
    with T() as tmp:
        # clip missing (simulated, so it is checked whether or not clip is installed): exit 3 + the install command
        code = ("import sys; sys.modules['clip'] = None\n"
                "from faceengine.scene.embed import main\n"
                f"sys.exit(main(['text', '--model', 'yoloe-26s-seg', '--terms', 'pizza box', '--out', {tmp!r}]))\n")
        r = _run(["-c", code])
        assert r.returncode == 3 and "uv pip install" in r.stderr, (r.returncode, r.stderr[-500:])
        assert not list(Path(tmp).glob("*.npy"))
        # a term whose embedding exists is not recomputed (no clip / model needed at all)
        save_vector(Path(tmp) / text_emb_name("yoloe-26s-seg", "pizza box"), vec("pb"))
        r = _run(["-c", code])
        assert r.returncode == 0, (r.returncode, r.stderr[-500:])
        out = json.loads(r.stdout.strip().splitlines()[-1])
        assert out["ok"] and out["computed"] == [] and out["dim"] == D
        r = _run(["-m", "faceengine.scene.embed", "visual", "--model", "yoloe-26s-seg", "--image",
                  str(Path(tmp) / "missing.jpg"), "--box", "1,2,30,40", "--out", str(Path(tmp) / "o.npy")])
        assert r.returncode == 2 and "bad input" in r.stderr, (r.returncode, r.stderr[-500:])
        import cv2
        img = Path(tmp) / "still.jpg"
        cv2.imwrite(str(img), textured(1, (64, 48)))
        r = _run(["-m", "faceengine.scene.embed", "visual", "--model", "yoloe-26s-seg", "--image", str(img),
                  "--box", "10,10,500,40", "--out", str(Path(tmp) / "o.npy")])
        assert r.returncode == 2 and "outside" in r.stderr, (r.returncode, r.stderr[-500:])
        r = _run(["-m", "faceengine.scene.embed", "visual", "--model", "m"])
        assert r.returncode == 2                                                     # argparse usage error


def test_subprocess_runner_keeps_the_error_lines():
    """scene.export prints "[error] ..." on stdout and its traceback on stderr: the failure tail carries both."""
    from faceengine.scene.rebuild import SubprocessRunner
    r = SubprocessRunner(timeout_s=120)("faceengine.scene.export", ["--model", "yoloe-26s-seg", "--size", "nonsense"])
    assert r.code == 1 and "[error]" in r.tail and len(r.tail) <= 1200, (r.code, r.tail[-500:])
    r = SubprocessRunner(timeout_s=60)("faceengine.no_such_module", [])
    assert r.code != 0 and "no_such_module" in r.tail


def test_vocab_modules_are_light():
    code = ("import sys\n"
            "import faceengine.scene.vocab, faceengine.scene.rebuild, faceengine.scene.embed\n"
            "bad = [m for m in ('faceengine.engine', 'faceengine.ui', 'cv2', 'torch', 'ultralytics')\n"
            "       if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('ok')\n")
    r = _run(["-c", code])
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

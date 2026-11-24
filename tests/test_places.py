"""WP5 places: PlacesStore (save / .bak / validation / mirror / H inverse / reference), proposals, ZoneTracker.

    python tests/test_places.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.config import Config  # noqa: E402
from faceengine.events.context import FrameCtx, PersonCtx  # noqa: E402
from faceengine.scene.landmarks import (PlacesStore, apply_H, mirror_x, poly_iou,  # noqa: E402
                                        propose_from_detections, validate_line, validate_poly)
from faceengine.scene.types import Landmark, Placement, SceneObject  # noqa: E402
from faceengine.scene.zones import ZoneTracker  # noqa: E402
from fakes import Collect, textured  # noqa: E402

SQ = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]


# ---------------------------------------------------------------------------------------------- helpers
class _Tmp:
    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fe_places_"))
        self.cfg = Config()
        self.cfg.places_dir = str(self.dir)
        return self

    def __exit__(self, *a):
        shutil.rmtree(self.dir, ignore_errors=True)

    def store(self, slug="cam-test", save_delay=0.05):
        s = PlacesStore(self.cfg, save_delay=save_delay)
        s.open_scene(slug, (1920, 1080))
        return s


def _lm(name="Couch", kind="couch", poly=SQ, **kw):
    arr = None if poly is None else np.array(poly, np.float32)
    return Landmark(id=kw.pop("id", ""), name=name, kind=kind, poly=arr, **kw)


def _pctx(pkey, feet, kind="person", center=None, hips=None, ident=None, name="Alice"):
    feet_t = None if feet is None else (float(feet[0]), float(feet[1]))
    c = center if center is not None else (feet_t if feet_t is not None else (0.5, 0.5))
    return PersonCtx(pkey=pkey, vkey=1, view=None, kind=kind, identity=ident, name=name, unnamed=False,
                     contact=False, face_own=True, box_n=np.array([0, 0, 1, 1], np.float32), pose=None, face=None,
                     feet=feet_t, hips=hips if hips is not None else feet_t, center=c, shoulder_w=None)


def _ctx(ts, people, pl, col, present=None, entered=(), left=(), renames=()):
    ctx = FrameCtx(res=None, ts=ts, wall=1e9 + ts, W=1920, H=1080, live=True, scene="cam-test", hour=12,
                   people=list(people), present=set(present if present is not None else [p.pkey for p in people]),
                   entered=list(entered), left=list(left), renames=list(renames), placement=pl, emit=col.emit)
    return ctx


def _placement(lms, status="ok", mirror=False, H=None):
    H = np.eye(3) if H is None else H
    polys = {lm.id: (mirror_x(apply_H(H, lm.poly)) if mirror else apply_H(H, lm.poly))
             for lm in lms if lm.poly is not None}
    lines = {lm.id: (mirror_x(apply_H(H, lm.line)) if mirror else apply_H(H, lm.line))
             for lm in lms if lm.line is not None}
    return Placement(1, "cam-test", H, mirror, status, polys, lines, tuple(lms))


def _zcfg(**kw):
    cfg = Config()
    cfg.zone_enter_s, cfg.zone_leave_s, cfg.zone_margin = 0.7, 2.0, 0.01
    cfg.zone_dwell_s, cfg.dwell_repeat_s = 0.0, 0.0
    cfg.door_margin, cfg.door_confirm_n, cfg.door_cooldown_s, cfg.door_edge_s = 0.03, 2, 3.0, 1.5
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


# ============================================================================================== store
def test_store_atomic_save_round_trip():
    with _Tmp() as t:
        s = t.store()
        a = s.upsert(_lm("Couch", "couch", anchor="hips", dwell_s=600.0))
        b = s.upsert(Landmark(id="", name="Hall", kind="line", poly=None, line=np.array([[0.3, 0.9], [0.4, 0.6]]),
                              zone=False, crossing=True))
        assert a.id == "couch" and b.id == "hall"
        s.flush()
        main = t.dir / "cam-test.json"
        assert main.exists() and not (t.dir / "cam-test.json.tmp").exists()
        d = json.loads(main.read_text(encoding="utf-8"))
        assert d["version"] == 1 and d["scene"] == "cam-test" and d["frame"] == [1920, 1080]
        assert [x["id"] for x in d["landmarks"]] == ["couch", "hall"]
        s.rename("couch", "Sofa")
        s.flush()
        assert (t.dir / "cam-test.json.bak").exists(), "previous version kept as .bak"
        s2 = t.store()
        got = {lm.id: lm for lm in s2.landmarks()}
        assert got["couch"].name == "Sofa" and got["couch"].anchor == "hips" and got["couch"].dwell_s == 600.0
        assert np.allclose(got["couch"].poly, SQ, atol=1e-6)
        assert got["hall"].poly is None and np.allclose(got["hall"].line, [[0.3, 0.9], [0.4, 0.6]], atol=1e-6)
        # debounce: several quick edits -> one write after the delay
        s3 = PlacesStore(t.cfg, save_delay=0.3)
        s3.open_scene("cam-debounce", (640, 360))
        for i in range(5):
            s3.upsert(_lm(f"Zone {i}", "zone", poly=[[0.1 * i, 0.1], [0.1 * i + 0.05, 0.1], [0.1 * i, 0.2]]))
        assert s3.saves == 0
        time.sleep(0.6)
        assert s3.saves == 1 and (t.dir / "cam-debounce.json").exists()
        s.close(); s2.close(); s3.close()


def test_store_bak_fallback_on_corrupt_json():
    with _Tmp() as t:
        s = t.store()
        s.upsert(_lm("Couch"))
        s.flush()
        s.upsert(_lm("Bed", "bed", poly=[[0.7, 0.7], [0.9, 0.7], [0.9, 0.9]]))
        s.flush()                                      # main: couch + bed, bak: couch
        s.close()
        main = t.dir / "cam-test.json"
        main.write_text("{not json", encoding="utf-8")
        s2 = t.store()
        assert [lm.id for lm in s2.landmarks()] == ["couch"], "fell back to the .bak"
        s2.upsert(_lm("Desk", "desk", poly=[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1]]))
        s2.flush()
        aside = list(t.dir.glob("cam-test.corrupt-*.json"))
        assert len(aside) == 1 and aside[0].read_text(encoding="utf-8") == "{not json", "unreadable file kept"
        assert json.loads((t.dir / "cam-test.json.bak").read_text(encoding="utf-8"))["landmarks"][0]["id"] == "couch"
        s2.close()
        assert [lm.id for lm in t.store().landmarks()] == ["couch", "desk"]


def test_store_validation_errors():
    with _Tmp() as t:
        s = t.store()
        bad = [
            dict(poly=[[0.1, 0.1], [0.2, 0.2]]),                                  # 2 points
            dict(poly=[[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]]),           # bow-tie
            dict(poly=[[0.1, 0.1], [1.5, 0.1], [0.5, 0.5]]),                       # out of range
            dict(poly=[[0.1 + 0.01 * i, 0.1 + (i % 2) * 0.01] for i in range(33)]),  # too many
            dict(name="x" * 41),
            dict(name="  "),
            dict(poly=None),                                                      # neither outline nor line
            dict(anchor="knees"),
        ]
        for kw in bad:
            args = dict(name="Zone", kind="zone", poly=SQ)
            args.update(kw)
            try:
                s.upsert(_lm(**args))
            except ValueError as e:
                assert str(e), kw
            else:
                raise AssertionError(f"accepted {kw}")
        s.upsert(_lm("Couch"))
        try:
            s.upsert(_lm("couch", poly=[[0.7, 0.7], [0.9, 0.7], [0.9, 0.9]]))
            raise AssertionError("duplicate name accepted")
        except ValueError as e:
            assert "already" in str(e)
        try:
            validate_line([[0.1, 0.1], [0.1, 0.1]])
            raise AssertionError("zero-length line accepted")
        except ValueError:
            pass
        assert validate_poly(SQ).shape == (4, 2)
        assert len(s.landmarks()) == 1
        s.close()


def test_mirror_display_reference_and_live_toggle():
    with _Tmp() as t:
        s = t.store()
        s.upsert(_lm("Zone", "zone", poly=[[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]]))
        p0 = s.placement(False)
        p1 = s.placement(True)
        assert p0.version == p1.version == s.version, "a mirror toggle changes only the Placement"
        assert np.allclose(p0.polys["zone"][:, 0], [0.1, 0.3, 0.3, 0.1])
        assert np.allclose(p1.polys["zone"][:, 0], [0.9, 0.7, 0.7, 0.9]) and p1.mirror
        assert s.placement(True) is p1, "cached per (version, mirror)"
        v = s.version
        # an edit drawn on the mirrored display is stored unmirrored
        s.set_points("zone", [[0.8, 0.5], [0.95, 0.5], [0.95, 0.7], [0.8, 0.7]], p1)
        ref = s.get("zone").poly
        assert np.allclose(sorted(ref[:, 0]), sorted([0.2, 0.05, 0.05, 0.2]), atol=1e-6)
        assert s.version > v
        assert not p1.polys["zone"].flags.writeable and not p1.H.flags.writeable


def test_set_points_inverse_through_H():
    with _Tmp() as t:
        s = t.store()
        s.set_reference(textured(1, (640, 360)), False, [])
        s.upsert(_lm("Zone", "zone"))
        th = np.deg2rad(3.0)
        H = np.array([[np.cos(th) * 1.05, -np.sin(th), 0.04], [np.sin(th), np.cos(th) * 1.05, -0.02], [0, 0, 1]])
        s.set_alignment(H, "ok", 100)
        pl = s.placement(False)
        assert np.allclose(pl.polys["zone"], apply_H(H, SQ), atol=1e-5)
        disp = [[0.3, 0.3], [0.5, 0.3], [0.5, 0.5], [0.3, 0.5]]
        s.set_points("zone", disp, pl)
        assert np.allclose(s.placement(False).polys["zone"], disp, atol=1e-5), "display round trip"
        assert np.allclose(s.get("zone").poly, apply_H(np.linalg.inv(H), disp), atol=1e-5)
        # mirrored + H
        plm = s.placement(True)
        s.set_points("zone", disp, plm)
        assert np.allclose(s.placement(True).polys["zone"], disp, atol=1e-5)
        # set_reference bakes H: the outline stays where it is on screen, H becomes I
        before = s.placement(False).polys["zone"].copy()
        s.set_reference(textured(2, (640, 360)), False, [])
        assert np.allclose(s.H(), np.eye(3)) and s.status() == "ok"
        assert np.allclose(s.placement(False).polys["zone"], before, atol=1e-5)
        assert np.allclose(s.get("zone").poly, before, atol=1e-5)
        s.close()


def test_reference_image_and_auto_reference():
    with _Tmp() as t:
        s = t.store()
        assert s.reference() is None and s.status() == "unaligned"
        frame = textured(3, (1920, 1080))
        s.frame_provider = lambda: (frame, True, [(100, 100, 400, 900)])
        prop = _lm("Door", "door", confirmed=False)
        out = s.confirm(prop, "Front door")
        assert out.id == "front_door" and out.confirmed and out.zone is False
        ref = s.reference()
        assert ref is not None and ref.image.shape == (720, 1280, 3), "<= 1280 px wide"
        # stored unmirrored: the reference's left edge is the mirrored display's right edge
        small = ref.image.astype(np.float32)
        flip = cv2.resize(np.ascontiguousarray(frame[:, ::-1]), (1280, 720), interpolation=cv2.INTER_AREA)
        assert np.abs(small - flip.astype(np.float32)).mean() < 6.0
        # unmirrored: the mirrored display box x 100..400 px is the sensor's 1520..1820 px
        (x1, y1, x2, y2), = ref.people
        assert abs(x1 - 1520 / 1920) < 1e-3 and abs(x2 - 1820 / 1920) < 1e-3
        s.flush()
        assert (t.dir / "cam-test.ref.jpg").exists()
        s2 = t.store()
        assert s2.reference() is not None and s2.status() == "ok"
        assert s2.confirm(prop, "Back door").id == "back_door"
        s.close(); s2.close()


def test_auto_reference_retried_until_set():
    with _Tmp() as t:
        s = t.store()
        frames = [None]                                # no engine result yet at the first confirm
        s.frame_provider = lambda: frames[0]
        s.confirm(_lm("Door", "door", confirmed=False), "Front door")
        assert s.reference() is None and s.needs_reference and s.status() == "unaligned"
        frames[0] = (textured(4, (1280, 720)), False, [])
        s.confirm(_lm("Bed", "bed", poly=[[0.7, 0.7], [0.9, 0.7], [0.9, 0.9]], confirmed=False), "Bed")
        assert s.reference() is not None and not s.needs_reference and s.status() == "ok"
        rv = s.ref_version
        s.confirm(_lm("Couch", "couch", confirmed=False), "Couch")
        assert s.ref_version == rv, "an existing reference is never replaced automatically"
        s.close()


def test_failed_save_is_retried():
    import faceengine.scene.landmarks as L
    with _Tmp() as t:
        s = t.store()
        real = L.os.replace
        left = {"n": 5}                                # outlasts one save's own os.replace retries

        def flaky(a, b):
            if left["n"] > 0:
                left["n"] -= 1
                raise PermissionError(32, "The process cannot access the file because it is being used")
            return real(a, b)

        L.os.replace = flaky
        try:
            s.upsert(_lm("Couch"))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and s.saves == 0:
                time.sleep(0.05)
        finally:
            L.os.replace = real
        assert s.saves == 1 and not s._dirty and left["n"] == 0, (s.saves, s._dirty, left)
        d = json.loads((t.dir / "cam-test.json").read_text(encoding="utf-8"))
        assert [x["id"] for x in d["landmarks"]] == ["couch"]
        s.close()


def test_store_kind_rename_flip_remove():
    with _Tmp() as t:
        s = t.store()
        s.upsert(_lm("Couch", "couch", anchor="hips"))
        s.set_kind("couch", "zone")
        lm = s.get("couch")
        assert lm.kind == "zone" and lm.anchor == "feet" and lm.zone
        s.set_line("couch", [[0.2, 0.6], [0.6, 0.6]])
        assert s.get("couch").crossing and s.get("couch").inside == "left"
        s.flip_inside("couch")
        assert s.get("couch").inside == "right"
        assert s.set_needs_review(True) == 1 and s.get("couch").needs_review
        s.remove("couch")
        assert s.landmarks() == []
        try:
            s.rename("couch", "x")
            raise AssertionError("missing id accepted")
        except ValueError:
            pass
        s.close()


# ============================================================================================== proposals
def test_propose_from_detections():
    quad = np.array([[0.30, 0.20], [0.50, 0.22], [0.52, 0.80], [0.28, 0.78]])
    # a dense contour along that quad (as the mask decoder produces), with slight noise
    rng = np.random.default_rng(0)
    pts = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        for k in np.linspace(0, 1, 25, endpoint=False):
            pts.append(a + (b - a) * k + rng.normal(0, 0.001, 2))
    door = SceneObject("door", 0.8, [0.28, 0.20, 0.52, 0.80], np.array(pts))
    couch = SceneObject("couch", 0.7, [0.6, 0.5, 0.95, 0.9])
    cup = SceneObject("cup", 0.9, [0.1, 0.1, 0.15, 0.15])
    props = propose_from_detections([door, couch, cup], None, classes="door,couch")
    assert [p.kind for p in props] == ["door", "couch"]
    d, c = props
    assert len(d.poly) == 4 and np.abs(np.sort(d.poly, 0) - np.sort(quad, 0)).max() < 0.01, d.poly
    assert d.line is not None and d.crossing and not d.zone and d.inside == "right"
    assert d.line[0, 0] < d.line[1, 0] and d.line[:, 1].min() > 0.7, "bottom edge, left -> right"
    assert not d.confirmed and d.source == "detector" and d.cls == "door"
    assert c.anchor == "hips" and c.zone and np.allclose(c.poly, [[0.6, 0.5], [0.95, 0.5], [0.95, 0.9], [0.6, 0.9]])
    # a mask instead of a poly
    mask = np.zeros((90, 160), np.uint8)
    mask[20:70, 40:100] = 1
    mprops = propose_from_detections([SceneObject("refrigerator", 0.6, [0, 0, 1, 1])], None,
                                     classes=["refrigerator"], masks=[mask])
    assert mprops[0].kind == "fridge" and np.allclose(mprops[0].poly[:, 0].min(), 40 / 160, atol=0.01)
    # overlap drop against an existing place, and between proposals
    existing = [_lm("Couch", "couch", poly=[[0.61, 0.5], [0.95, 0.5], [0.95, 0.9], [0.61, 0.9]], id="couch")]
    again = propose_from_detections([couch, SceneObject("couch", 0.5, [0.62, 0.5, 0.95, 0.9])], existing,
                                    classes="couch")
    assert again == []
    two = propose_from_detections([couch, SceneObject("couch", 0.5, [0.62, 0.5, 0.95, 0.9])], None, classes="couch")
    assert len(two) == 1 and two[0].conf == 0.7
    # display -> reference through a mirrored placement
    pl = Placement(1, "s", np.eye(3), True, "ok")
    mp = propose_from_detections([couch], pl, classes="couch")
    assert np.allclose(sorted(set(np.round(mp[0].poly[:, 0], 4))), [0.05, 0.4])
    assert poly_iou(SQ, SQ) > 0.99 and poly_iou(SQ, [[0.7, 0.7], [0.9, 0.7], [0.9, 0.9]]) == 0.0


# ============================================================================================== zones
def _zone_setup(**cfg):
    z = _lm("Couch", "zone", id="couch", poly=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]])
    return ZoneTracker(_zcfg(**cfg)), _placement([z]), Collect()


def test_zone_hysteresis_enter_leave_dwell_once():
    zt, pl, col = _zone_setup(zone_dwell_s=5.0)
    ts = 0.0
    # outside, then within the margin band (+-0.01 of the edge x=0.4): never inside
    for x in (0.30, 0.395, 0.405, 0.398, 0.405):
        zt.process(_ctx(ts, [_pctx("id:1", (x, 0.5))], pl, col)); ts += 0.1
    assert col.types() == []
    # well inside: enter after 0.7 s
    for _ in range(8):
        zt.process(_ctx(ts, [_pctx("id:1", (0.5, 0.5))], pl, col)); ts += 0.1
    assert col.types() == ["zone_entered"], col.types()
    ev = col.events[0]
    assert ev.place == "couch" and ev.place_name == "Couch" and ev.subject == "id:1" and ev.place_kind == "zone"
    # back to the margin band: still inside (hysteresis), zones filled
    p = _pctx("id:1", (0.405, 0.5))
    zt.process(_ctx(ts, [p], pl, col)); ts += 0.1
    assert "couch" in p.zones and "zone" in p.zone_kinds
    # dwell fires once at 5 s
    while ts < 9.0:
        zt.process(_ctx(ts, [_pctx("id:1", (0.5, 0.5))], pl, col)); ts += 0.1
    assert col.types() == ["zone_entered", "zone_dwell"]
    assert 5.0 <= col.last("zone_dwell").duration < 5.2
    # leave: after 2 s outside
    t_out = ts
    while ts < t_out + 1.9:
        zt.process(_ctx(ts, [_pctx("id:1", (0.2, 0.5))], pl, col)); ts += 0.1
    assert "zone_left" not in col.types()
    zt.process(_ctx(ts + 0.2, [_pctx("id:1", (0.2, 0.5))], pl, col))
    left = col.last("zone_left")
    # the stay ran from the first inside sample (ts 0.5) to the last inside one (t_out - 0.1)
    assert left is not None and abs(left.duration - (t_out - 0.1 - 0.5)) < 0.15, left
    assert col.types().count("zone_dwell") == 1
    # a short visit (< enter_s) gives nothing
    col.clear()
    for k in range(4):
        zt.process(_ctx(20 + 0.1 * k, [_pctx("id:1", (0.5, 0.5))], pl, col))
    zt.process(_ctx(20.5, [_pctx("id:1", (0.1, 0.5))], pl, col))
    assert col.types() == []


def test_zone_left_on_leave_view_and_repeat_dwell():
    zt, pl, col = _zone_setup(zone_dwell_s=2.0, dwell_repeat_s=1.0)
    ts = 0.0
    while ts < 4.55:
        zt.process(_ctx(ts, [_pctx("id:2", (0.5, 0.5))], pl, col)); ts += 0.1
    assert col.types() == ["zone_entered", "zone_dwell", "zone_dwell", "zone_dwell"], col.types()
    zt.process(_ctx(ts, [], pl, col, present=set(), left=[("id:2", None)]))
    assert col.types()[-1] == "zone_left" and col.last().data["reason"] == "left_view"
    # face-only subjects count only for center-anchored zones
    col.clear()
    for k in range(10):
        zt.process(_ctx(10 + 0.1 * k, [_pctx("anon:3", None, kind="face", center=(0.5, 0.5))], pl, col))
    assert col.types() == []


def test_zones_without_presence_time_out():
    cfg = _zcfg(analysers="all,-presence")
    door = _lm("Door", "door", id="door", poly=[[0.0, 0.3], [0.1, 0.3], [0.1, 0.7], [0.0, 0.7]], zone=False)
    z = _lm("Couch", "zone", id="couch", poly=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]])
    zt, pl, col = ZoneTracker(cfg), _placement([z, door]), Collect()
    assert not zt.require_present
    ts = 0.0
    for i in range(50):                                # 50 short anonymous tracks, each on the couch for 1 s
        for _ in range(10):
            zt.process(_ctx(ts, [_pctx(f"anon:{i}", (0.5, 0.5))], pl, col, present=set())); ts += 0.1
    timeout = cfg.zone_leave_s + cfg.presence_leave_s
    assert len(zt._people) <= timeout / 1.0 + 1, len(zt._people)
    zt.process(_ctx(ts + timeout + 0.5, [], pl, col, present=set()))
    assert zt._people == {} and col.types().count("zone_entered") == 50
    lefts = [e for e in col.events if e.type == "zone_left"]
    assert len(lefts) == 50 and all(e.data["reason"] == "left_view" for e in lefts)
    # vanish through a door still works without presence
    col.clear()
    ts += 100.0
    for x in (0.3, 0.2, 0.08, 0.05):
        zt.process(_ctx(ts, [_pctx("anon:door", (x, 0.5))], pl, col, present=set())); ts += 0.1
    zt.process(_ctx(ts + timeout + 0.5, [], pl, col, present=set()))
    ev = col.last("door_crossed")
    assert ev is not None and ev.direction == "out" and ev.data["method"] == "vanish", col.types()


def _door_line(inside="right", kind="door", poly=None):
    return Landmark(id="hall", name="Hall", kind=kind, poly=None if poly is None else np.array(poly, np.float32),
                    line=np.array([[0.3, 0.5], [0.7, 0.5]], np.float32), inside=inside, zone=False, crossing=True)


def _walk(zt, pl, col, pkey, ys, t0, x=0.5, dt=0.1):
    ts = t0
    for y in ys:
        zt.process(_ctx(ts, [_pctx(pkey, (x, y))], pl, col)); ts += dt
    return ts


def test_line_crossing_in_out_jitter_cooldown():
    lm = _door_line()
    pl = _placement([lm])
    zt, col = ZoneTracker(_zcfg()), Collect()
    # line p0 -> p1 left to right: "right" = below (y > 0.5) = inside
    ts = _walk(zt, pl, col, "id:1", [0.3, 0.35, 0.4, 0.6, 0.65, 0.7], 0.0)
    assert col.types() == ["door_crossed"] and col.last().direction == "in" and col.last().data["method"] == "line"
    # jitter inside the margin (0.03): nothing
    ts = _walk(zt, pl, col, "id:1", [0.52, 0.49, 0.51, 0.48, 0.52, 0.49, 0.51], ts + 5)
    assert len(col) == 1
    # back out after the cooldown
    ts = _walk(zt, pl, col, "id:1", [0.7, 0.4, 0.35, 0.3], ts + 5)
    assert col.types() == ["door_crossed"] * 2 and col.last().direction == "out"
    # immediately in again: suppressed by the 3 s cooldown
    ts = _walk(zt, pl, col, "id:1", [0.6, 0.65], ts)
    assert len(col) == 2
    # the suppressed crossing still moved the side: going back up after the cooldown is an "out"
    ts = _walk(zt, pl, col, "id:1", [0.3, 0.3, 0.3], ts + 5)
    assert len(col) == 3 and col.last().direction == "out"
    # a single sample beyond the line is not a crossing (door_confirm_n = 2)
    ts = _walk(zt, pl, col, "id:1", [0.3, 0.3, 0.6, 0.3, 0.3], ts + 5)
    assert len(col) == 3
    # walking around the end of the line (x = 0.9, beyond the 10 % extension) is not a crossing
    zt2, col2 = ZoneTracker(_zcfg()), Collect()
    _walk(zt2, pl, col2, "id:9", [0.3, 0.3, 0.7, 0.7], 0.0, x=0.9)
    assert len(col2) == 0
    # a "line" kind landmark emits line_crossed; the mirrored display keeps the direction
    tl = _door_line(kind="line", inside="left")
    for mirror in (False, True):
        z3, c3 = ZoneTracker(_zcfg()), Collect()
        _walk(z3, _placement([tl], mirror=mirror), c3, "id:4", [0.3, 0.3, 0.7, 0.7], 0.0)
        assert c3.types() == ["line_crossed"] and c3.last().direction == "out", (mirror, c3.types())


def test_door_appear_and_vanish():
    door = Landmark(id="front", name="Front door", kind="door",
                    poly=np.array([[0.8, 0.2], [0.95, 0.2], [0.95, 0.8], [0.8, 0.8]], np.float32),
                    zone=False, crossing=True)
    pl = _placement([door])
    zt, col = ZoneTracker(_zcfg()), Collect()
    p = _pctx("id:1", (0.85, 0.79))
    zt.process(_ctx(0.0, [p], pl, col, entered=["id:1"]))
    assert col.types() == ["door_crossed"] and col.last().direction == "in" and col.last().data["method"] == "appear"
    # walk to the middle of the room and leave the view there: no vanish
    _walk(zt, pl, col, "id:1", [0.8] * 20, 1.0, x=0.4)       # last sample near the door: 0.0, last seen 2.9
    zt.process(_ctx(6.0, [], pl, col, present=set(), left=[("id:1", p)]))
    assert col.types() == ["door_crossed"]
    # someone else (already present) walks to the door and vanishes there
    col.clear()
    _walk(zt, pl, col, "id:2", [0.8, 0.8], 10.0, x=0.4)
    _walk(zt, pl, col, "id:2", [0.8, 0.8], 11.0, x=0.86)
    zt.process(_ctx(15.0, [], pl, col, present=set(), left=[("id:2", None)]))
    assert col.types() == ["door_crossed"] and col.last().direction == "out" and col.last().data["method"] == "vanish"
    # vanishing at the door long after the last sample there (> door_edge_s) does not count
    col.clear()
    _walk(zt, pl, col, "id:3", [0.8], 20.0, x=0.86)
    _walk(zt, pl, col, "id:3", [0.8] * 10, 21.0, x=0.3)      # last sample 21.9: 1.9 s after the door
    zt.process(_ctx(26.0, [], pl, col, present=set(), left=[("id:3", None)]))
    assert col.types() == []


def test_one_method_per_visit():
    door = Landmark(id="front", name="Front door", kind="door",
                    poly=np.array([[0.3, 0.2], [0.7, 0.2], [0.7, 0.5], [0.3, 0.5]], np.float32),
                    line=np.array([[0.3, 0.5], [0.7, 0.5]], np.float32), inside="right", zone=False, crossing=True)
    pl = _placement([door])
    zt, col = ZoneTracker(_zcfg()), Collect()
    zt.process(_ctx(0.0, [_pctx("id:1", (0.5, 0.45))], pl, col, entered=["id:1"]))
    _walk(zt, pl, col, "id:1", [0.4, 0.4, 0.6, 0.6, 0.7], 0.1)
    assert col.types() == ["door_crossed"] and col.last().data["method"] == "appear", "the line does not double count"


def test_suppressed_while_lost():
    zt, pl, col = _zone_setup()
    lost = _placement(list(pl.landmarks), status="lost")
    ts = _walk(zt, lost, col, "id:1", [0.5] * 12, 0.0)
    assert col.types() == []
    # entered while ok, then the view is lost: the stay is closed (uncertain), nothing else
    ts = _walk(zt, pl, col, "id:1", [0.5] * 10, ts)
    assert col.types() == ["zone_entered"]
    _walk(zt, lost, col, "id:1", [0.5] * 5, ts)
    assert col.types() == ["zone_entered", "zone_left"]
    assert col.last().data == {"reason": "view_lost", "uncertain": True}
    zt.process(_ctx(ts + 1, [_pctx("id:1", (0.5, 0.5))], None, col))
    assert len(col) == 2
    # door crossings are suppressed too
    zl, cl = ZoneTracker(_zcfg()), Collect()
    _walk(zl, _placement([_door_line()], status="lost"), cl, "id:1", [0.3, 0.3, 0.7, 0.7], 0.0)
    assert len(cl) == 0


def test_renames_carry_zone_state():
    zt, pl, col = _zone_setup()
    ts = _walk(zt, pl, col, "anon:7", [0.5] * 10, 0.0)
    assert col.types() == ["zone_entered"] and col.last().subject == "anon:7"
    p = _pctx("id:12", (0.5, 0.5))
    zt.process(_ctx(ts, [p], pl, col, renames=[("anon:7", "id:12")]))
    assert col.types() == ["zone_entered"], "no re-entry after a rename"
    assert "couch" in p.zones
    ts = _walk(zt, pl, col, "id:12", [0.5] * 5, ts + 0.1)
    zt.process(_ctx(ts, [], pl, col, present=set(), left=[("id:12", None)]))
    ev = col.last()
    assert ev.type == "zone_left" and ev.subject == "id:12" and ev.duration > 1.0
    # on_cut closes stays with reason cut
    col.clear()
    ts = _walk(zt, pl, col, "id:5", [0.5] * 10, 50.0)
    zt.on_cut("source", None)
    assert col.types() == ["zone_entered", "zone_left"] and col.last().data["reason"] == "cut"


def test_zones_with_store_placement():
    with _Tmp() as t:
        s = t.store()
        s.upsert(_lm("Bed", "bed", anchor="hips", poly=[[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]))
        zt, col = ZoneTracker(_zcfg()), Collect()
        pl = s.placement(True)                     # mirrored display: the bed is at x 0.6..0.9
        ts = 0.0
        for _ in range(10):
            zt.process(_ctx(ts, [_pctx("id:1", (0.75, 0.6), hips=(0.75, 0.25))], pl, col)); ts += 0.1
        assert col.types() == ["zone_entered"] and col.last().place_kind == "bed"
        s.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

"""WP5 view alignment: ORB + RANSAC homography recovery, lighting gate, occluders, view lost and redetect.

    python tests/test_align.py
"""
from __future__ import annotations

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
from faceengine.scene.align import ViewAligner  # noqa: E402
from faceengine.scene.landmarks import PlacesStore, apply_H, corner_shift  # noqa: E402
from faceengine.scene.types import Landmark, SceneObject  # noqa: E402
from fakes import textured  # noqa: E402

W, H = 1920, 1080
_BIG = None


def _big() -> np.ndarray:
    global _BIG
    if _BIG is None:
        _BIG = textured(7, (2400, 1400))
    return _BIG


def _A0() -> np.ndarray:
    return np.array([[1.0, 0.0, -200.0], [0.0, 1.0, -150.0], [0.0, 0.0, 1.0]])


def _similarity(shift=(0.03, 0.0), deg=2.0, scale=1.0) -> np.ndarray:
    """Reference px -> current px: rotation by `deg` about the centre, then a shift (fraction of the size)."""
    c = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1]], np.float64)
    ci = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1]], np.float64)
    t = np.deg2rad(deg)
    R = np.array([[scale * np.cos(t), -scale * np.sin(t), 0], [scale * np.sin(t), scale * np.cos(t), 0], [0, 0, 1]])
    T = np.array([[1, 0, shift[0] * W], [0, 1, shift[1] * H], [0, 0, 1]], np.float64)
    return T @ c @ R @ ci


def _view(S=None) -> np.ndarray:
    M = (np.eye(3) if S is None else S) @ _A0()
    return cv2.warpAffine(_big(), M[:2], (W, H), flags=cv2.INTER_LINEAR)


def _norm_H(S) -> np.ndarray:
    return np.diag([1.0 / W, 1.0 / H, 1.0]) @ S @ np.diag([float(W), float(H), 1.0])


class _Setup:
    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fe_align_"))
        self.cfg = Config()
        self.cfg.places_dir = str(self.dir)
        self.store = PlacesStore(self.cfg, save_delay=0.05)
        self.store.open_scene("cam-align", (W, H))
        self.ref = _view()
        self.store.set_reference(self.ref, False, [])
        self.al = ViewAligner(self.cfg, self.store)
        return self

    def __exit__(self, *a):
        self.store.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def run(self, frame, n=1, t0=0.0, boxes=(), mirror=False, objects=None):
        evs = []
        for k in range(n):
            evs += self.al.step(frame, mirror, list(boxes), t0 + k * self.cfg.align_check_s, objects=objects)
        return evs


def _types(evs):
    return [t for t, _ in evs]


# ==============================================================================================
def test_recovers_known_similarity():
    with _Setup() as s:
        assert s.run(s.ref) == [] and s.al.state == "ok"
        S = _similarity((0.03, 0.0), 2.0)
        cur = _view(S)
        ev1 = s.al.step(cur, False, [], 10.0)
        assert ev1 == [] and s.al.state == "moved", (ev1, s.al.state, s.al.last)
        ev2 = s.al.step(cur, False, [], 12.0)
        assert _types(ev2) == ["landmarks_realigned"], (ev2, s.al.last)
        data = ev2[0][1]["data"]
        assert data["method"] == "orb" and data["inliers"] >= 40 and data["shift"] > 0.02
        _, err = corner_shift(s.store.H(), _norm_H(S))
        print(f"  corner error {err:.4f} (inliers {data['inliers']})")
        assert err < 0.005, err
        assert s.store.status() == "ok" and s.al.state == "ok"
        # the same moved view again: gate passes, no new event
        assert s.run(cur, 3, 20.0) == []
        # timing of a full match on 1920x1080
        times = []
        for k in range(5):
            s.al.request()
            t0 = time.perf_counter()
            s.al.step(cur, False, [], 100.0 + k)
            times.append((time.perf_counter() - t0) * 1000.0)
        ms = sorted(times)[len(times) // 2]
        print(f"  full match 1920x1080: median {ms:.1f} ms (min {min(times):.1f})")
        assert ms < 40.0, times


def test_lighting_change_gives_no_event():
    with _Setup() as s:
        bright = cv2.add(s.ref, np.full_like(s.ref, 30))
        evs = s.run(bright, 4, 0.0)
        assert evs == [], evs
        assert s.al.state == "ok" and np.allclose(s.store.H(), np.eye(3))
        assert s.al.full_runs >= 1 and s.al.last["shift"] < 0.01, s.al.last


def test_person_occluder_still_recovers():
    with _Setup() as s:
        S = _similarity((-0.02, 0.015), -1.5)
        cur = _view(S).copy()
        box = (700, 150, 1250, 1050)                     # a "person" covering a quarter of the picture
        cur[box[1]:box[3], box[0]:box[2]] = textured(99, (box[2] - box[0], box[3] - box[1]))
        evs = s.run(cur, 2, 0.0, boxes=[box])
        assert _types(evs) == ["landmarks_realigned"], (evs, s.al.last)
        _, err = corner_shift(s.store.H(), _norm_H(S))
        assert err < 0.005, err


def test_mirrored_camera():
    with _Setup() as s:
        s.store.set_reference(cv2.flip(s.ref, 1), True, [])   # the display is mirrored; stored unmirrored
        assert np.abs(s.store.reference().image.astype(int)
                      - cv2.resize(s.ref, (1280, 720), interpolation=cv2.INTER_AREA).astype(int)).mean() < 6
        S = _similarity((0.03, 0.0), 0.0)
        evs = s.run(cv2.flip(_view(S), 1), 2, 0.0, mirror=True)
        assert _types(evs) == ["landmarks_realigned"], evs
        _, err = corner_shift(s.store.H(), _norm_H(S))
        assert err < 0.005, err


def _doors(store):
    a = Landmark(id="", name="Front door", kind="door", cls="door", zone=False, crossing=True,
                 poly=np.array([[0.10, 0.20], [0.25, 0.20], [0.25, 0.80], [0.10, 0.80]], np.float32))
    b = Landmark(id="", name="Back door", kind="door", cls="door", zone=False, crossing=True,
                 poly=np.array([[0.60, 0.15], [0.72, 0.15], [0.72, 0.70], [0.60, 0.70]], np.float32))
    store.upsert(a)
    store.upsert(b)
    return a, b


def _lose(s, frame):
    evs = s.run(frame, int(s.cfg.align_fail_n), 0.0)
    assert _types(evs) == ["view_lost"], evs
    assert s.store.status() == "lost" and s.al.state == "lost" and s.al.needs_redetect
    assert s.store.placement(False).status == "lost"
    return evs


def test_featureless_then_redetect_with_two_doors():
    with _Setup() as s:
        a, b = _doors(s.store)
        flat = np.full((H, W, 3), 128, np.uint8)
        evs = s.run(flat, int(s.cfg.align_fail_n) - 1, 0.0)
        assert evs == [] and s.store.status() == "ok"
        _lose(s, flat)
        dx = 0.03
        objs = [SceneObject("door", 0.8, [0.10 + dx, 0.20, 0.25 + dx, 0.80]),
                SceneObject("door", 0.7, [0.60 + dx, 0.15, 0.72 + dx, 0.70]),
                SceneObject("cup", 0.9, [0.4, 0.4, 0.45, 0.45])]
        evs = s.al.step(flat, False, [], 100.0, objects=objs)
        assert "landmarks_realigned" in _types(evs), evs
        d = dict(evs)["landmarks_realigned"]["data"]
        assert d["method"] == "redetect" and d["matches"] == 2
        moved = apply_H(s.store.H(), [[0.5, 0.5], [0.2, 0.3]]) - np.array([[0.5, 0.5], [0.2, 0.3]])
        assert np.allclose(moved, [[dx, 0.0], [dx, 0.0]], atol=2e-3), moved
        assert s.store.status() == "ok" and not s.al.needs_redetect
        assert not any(lm.needs_review for lm in s.store.landmarks())


def test_redetect_holds_a_view_orb_cannot_match():
    """Night / low-texture view: ORB never matches, the redetect does. No ok -> lost -> ok loop afterwards."""
    with _Setup() as s:
        _doors(s.store)
        flat = np.full((H, W, 3), 128, np.uint8)
        _lose(s, flat)
        same = [SceneObject("door", 0.8, [0.10, 0.20, 0.25, 0.80]),
                SceneObject("door", 0.7, [0.60, 0.15, 0.72, 0.70])]
        evs = s.al.step(flat, False, [], 100.0, objects=same)
        assert evs == [], "the doors are where they were: status restored, no landmarks_realigned"
        assert s.store.status() == "ok" and s.al.state == "ok" and np.allclose(s.store.H(), np.eye(3))
        t, evs = 102.0, []
        while t < 100.0 + 2.5 * float(s.cfg.align_full_s):
            evs += s.al.step(flat, False, [], t, objects=same if s.al.needs_redetect else None)
            t += float(s.cfg.align_check_s)
        assert evs == [] and s.store.status() == "ok", evs
        assert s.al.full_runs >= 3 + 2, "ORB still tries every align_full_s"
        # a real change against the redetected view: ORB failures count again
        other = textured(4242, (W, H))
        evs = s.run(other, int(s.cfg.align_fail_n), t)
        assert _types(evs) == ["view_lost"], evs


def test_lost_view_redetect_survives_restart():
    with _Setup() as s:
        _doors(s.store)
        flat = np.full((H, W, 3), 128, np.uint8)
        _lose(s, flat)
        s.store.flush()
        st2 = PlacesStore(s.cfg, save_delay=0.05)
        st2.open_scene("cam-align", (W, H))
        try:
            al2 = ViewAligner(s.cfg, st2)
            assert al2.step(flat, False, [], 0.0) == [] and st2.status() == "lost"
            assert al2.state == "lost" and al2.needs_redetect, "the pending redetect survives the restart"
            dx = 0.03
            objs = [SceneObject("door", 0.8, [0.10 + dx, 0.20, 0.25 + dx, 0.80]),
                    SceneObject("door", 0.7, [0.60 + dx, 0.15, 0.72 + dx, 0.70])]
            evs = al2.step(flat, False, [], 1.0, objects=objs)
            assert _types(evs) == ["landmarks_realigned"] and st2.status() == "ok", evs
        finally:
            st2.close()


def test_different_image_then_redetect_without_matches():
    with _Setup() as s:
        _doors(s.store)
        other = textured(12345, (W, H))
        _lose(s, other)
        evs = s.al.step(other, False, [], 100.0, objects=[SceneObject("cup", 0.9, [0.4, 0.4, 0.45, 0.45])])
        assert "landmark_lost" in _types(evs), evs
        assert all(lm.needs_review for lm in s.store.landmarks())
        assert s.store.status() == "lost"
        # the original view comes back: ORB matches the stored H again, status ok, review flags cleared
        evs = s.run(s.ref, 2, 200.0)
        assert "view_lost" not in _types(evs) and s.store.status() == "ok", (evs, s.al.last)
        assert not any(lm.needs_review for lm in s.store.landmarks())


def test_single_door_translate_scale():
    with _Setup() as s:
        door = Landmark(id="", name="Door", kind="door", cls="door", zone=False, crossing=True,
                        poly=np.array([[0.40, 0.20], [0.55, 0.20], [0.55, 0.80], [0.40, 0.80]], np.float32))
        s.store.upsert(door)
        flat = np.full((H, W, 3), 128, np.uint8)
        _lose(s, flat)
        evs = s.al.redetect([SceneObject("door", 0.8, [0.41, 0.21, 0.56, 0.81])], False)
        assert _types(evs) == ["landmarks_realigned"] and evs[0][1]["data"]["fit"] == "translate_scale", evs
        c = apply_H(s.store.H(), [[0.475, 0.5]])[0]
        assert np.allclose(c, [0.485, 0.51], atol=1e-3), c


def test_estimate_is_pure():
    with _Setup() as s:
        g_ref = cv2.cvtColor(s.ref, cv2.COLOR_BGR2GRAY)
        S = _similarity((0.0, 0.02), 1.0, 1.03)
        g_cur = cv2.cvtColor(_view(S), cv2.COLOR_BGR2GRAY)
        r = s.al.estimate(g_ref, g_cur)
        assert r is not None and r.ok, r
        assert corner_shift(r.H, _norm_H(S))[1] < 0.005
        assert s.al.estimate(g_ref, np.full_like(g_ref, 50)) is None
        assert np.allclose(s.store.H(), np.eye(3)), "estimate does not touch the store"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

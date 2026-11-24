"""Imported videos: playback control and its clock, and identity memory kept per scene (CPU only).

    python tests/test_video.py
"""
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_identity import Sim, T, box, enrolled, face_for, make, person_vec, pose_for, sample  # noqa: E402

from faceengine.camera import CUT_GAP, Camera, is_file, scene_key  # noqa: E402
from faceengine.identity import PersonDet  # noqa: E402

FPS, N = 30.0, 60          # a 2 s clip


def clip(tmp, name="clip.avi") -> str:
    """Frame i is a flat grey of value 4*i (so the frame shown says where playback is)."""
    path = str(Path(tmp) / name)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    for i in range(N):
        w.write(np.full((48, 64, 3), 4 * i, np.uint8))
    w.release()
    return path


def frame_no(fr) -> int:
    return int(round(float(fr.mean()) / 4))


def read(cam, after, timeout=2.0):
    got = cam.read(after, timeout=timeout, with_meta=True)
    assert got is not None, "no frame"
    return got


def drain(cam, after, secs):
    """Read frames for `secs`; returns the list of (frame, idx, ts, seg, preview, media_pos)."""
    out, t_end = [], time.perf_counter() + secs
    while time.perf_counter() < t_end:
        got = cam.read(after, timeout=0.1, with_meta=True)
        if got is not None:
            out.append(got)
            after = got[1]
    return out


# ------------------------------------------------------------------------------------------------ playback
def test_warmup_holds_first_frame_and_clock():
    with T() as tmp:
        cam = Camera(clip(tmp), warmup=True, hold_at_end=True)
        assert cam.duration > 1.5 and cam.name == "clip.avi"
        cam.start()
        fr, idx, ts, seg, preview, pos = read(cam, -1)
        assert idx == 0 and frame_no(fr) == 0 and not preview and pos < 0.05
        c0 = cam.clock()
        assert drain(cam, 0, 0.4) == [], "nothing may play while the first frame is being analysed"
        assert abs(cam.clock() - c0) < 1e-6, "the clock stands still while held"
        cam.end_warmup()
        got = drain(cam, 0, 0.5)
        assert len(got) >= 8, len(got)
        ts_all = [ts] + [g[2] for g in got]
        assert all(b > a for a, b in zip(ts_all, ts_all[1:])), "timestamps strictly increase"
        assert ts_all[1] - ts_all[0] < 0.2, "the hold is not seen as elapsed time"
        cam.stop()


def test_pause_freezes_clock_and_resume_continues():
    with T() as tmp:
        cam = Camera(clip(tmp), hold_at_end=True)
        cam.start()
        got = drain(cam, -1, 0.3)
        cam.pause()
        time.sleep(0.05)
        last = max(g[1] for g in got)
        tail = drain(cam, last, 0.05)
        last = tail[-1][1] if tail else last
        c0 = cam.clock()
        last_ts = (tail or got)[-1][2]
        assert drain(cam, last, 0.4) == [], "paused: no frames"
        assert abs(cam.clock() - c0) < 1e-6, "paused: the clock stands still"
        cam.resume()
        nxt = read(cam, last)
        assert 0 < nxt[2] - last_ts < 0.2, f"a pause is not elapsed time ({nxt[2] - last_ts:.3f} s)"
        cam.stop()


def test_seek_is_a_cut_and_a_preview_while_paused():
    with T() as tmp:
        cam = Camera(clip(tmp), hold_at_end=True)
        cam.start()
        got = drain(cam, -1, 0.2)
        cam.pause()
        time.sleep(0.05)
        last = drain(cam, got[-1][1], 0.05) or got
        last_idx, last_ts = last[-1][1], last[-1][2]
        cam.seek(1.0)
        assert abs(cam.pos - 1.0) < 1e-6, "the UI sees the new position at once"
        fr, idx, ts, seg, preview, pos = read(cam, last_idx)
        assert seg == 1 and preview, "a seek while paused is a display-only preview of a new segment"
        assert abs(frame_no(fr) - 30) <= 2 and abs(pos - 1.0) < 0.1, (frame_no(fr), pos)
        assert drain(cam, idx, 0.3) == [], "still paused after the seek"
        cam.resume()
        fr2, idx2, ts2, seg2, preview2, pos2 = read(cam, idx)
        assert seg2 == 1 and not preview2 and frame_no(fr2) > frame_no(fr)
        assert ts2 - last_ts >= CUT_GAP - 1e-6, "a cut moves the clock on (pooled tracks must not look simultaneous)"
        cam.stop()


def test_scrubbing_does_not_run_the_clock_away():
    with T() as tmp:
        cam = Camera(clip(tmp), hold_at_end=True)
        cam.start()
        got = drain(cam, -1, 0.2)
        cam.pause()
        time.sleep(0.05)
        last = drain(cam, got[-1][1], 0.05) or got
        last_ts = last[-1][2]
        for k in range(40):                                  # drag the scrubber back and forth
            cam.seek(0.2 + (k % 10) * 0.15)
            time.sleep(0.01)
        time.sleep(0.2)
        cam.resume()
        nxt = [g for g in drain(cam, last[-1][1], 0.4) if not g[4]]
        assert nxt, "plays after scrubbing"
        gap = nxt[0][2] - last_ts
        assert CUT_GAP - 1e-6 <= gap < CUT_GAP + 0.3, f"one cut is one gap, however many seeks ({gap:.2f} s)"
        cam.stop()


def test_seek_during_warmup_still_ends_it():
    with T() as tmp:
        cam = Camera(clip(tmp), warmup=True, hold_at_end=True)
        cam.start()
        cam.pause()
        cam.seek(1.0)                                        # before the first frame was even analysed
        time.sleep(0.2)
        fr, idx, ts, seg, preview, pos = read(cam, -1)
        assert not preview, "during warm-up a seek's frame stands in for the first frame: it must be analysed"
        cam.end_warmup()                                     # (what the engine does after analysing it)
        cam.resume()
        assert len(drain(cam, idx, 0.4)) >= 4, "plays"
        assert not cam.warming
        cam.stop()


def test_end_holds_and_replays():
    with T() as tmp:
        cam = Camera(clip(tmp), hold_at_end=True)
        cam.start()
        got = drain(cam, -1, 2.6)
        assert cam.eof and cam.is_alive(), "a finished video waits for a replay"
        assert frame_no(got[-1][0]) >= N - 3
        c0 = cam.clock()
        time.sleep(0.2)
        assert abs(cam.clock() - c0) < 1e-6, "the clock stands still at the end"
        cam.resume()
        cam.seek(0.0)
        again = drain(cam, got[-1][1], 0.3)                  # (read() returns at once while still at the end,
        assert again, "no frame after replay"                #  like the engine's detect loop polls)
        fr, idx, ts, seg, preview, pos = again[0]
        assert not cam.eof and not preview and frame_no(fr) <= 2
        assert len(drain(cam, idx, 0.3)) >= 4, "plays again"
        cam.stop()


def test_end_without_hold_ends_the_thread():
    with T() as tmp:
        cam = Camera(clip(tmp))
        cam.start()
        drain(cam, -1, 2.4)
        cam.join(timeout=1.5)
        assert cam.eof and not cam.is_alive()


def test_unicode_path_opens():
    with T() as tmp:
        src = clip(tmp)
        d = Path(tmp) / "vidéo dossier 日本"
        d.mkdir()
        dst = d / "clip été.avi"
        shutil.copy(src, dst)
        cam = Camera(str(dst))
        assert cam.width == 64 and cam.duration > 1.5
        cam.cap.release()


def test_missing_file_is_a_clear_error():
    try:
        Camera(r"C:\no\such\video.mp4")
    except RuntimeError as e:
        assert "not found" in str(e)
    else:
        raise AssertionError("expected an error")


def test_source_kinds():
    assert is_file(r"C:\v\a.mp4") and is_file("clip.mp4|sim=640x360")
    assert not is_file("0") and not is_file("rtsp://x/y") and not is_file("")
    assert scene_key("0") == scene_key("1") == scene_key("rtsp://cam") == "live"
    assert scene_key(r"C:\v\a.mp4") == scene_key(r"c:\V\A.MP4|sim=640x360") != "live"
    assert scene_key(r"C:\v\a.mp4") != scene_key(r"C:\v\b.mp4")


# ------------------------------------------------------------------------------------------------ identity memory
def test_people_remembered_live_are_not_reattached_in_a_video():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, bodyA = person_vec(), person_vec()
        ia = enrolled(g, "Alice", A)
        sim = Sim(ids, cl)
        v = sim.run([(1, 100, A, bodyA)], 20)
        assert v[1].identity == ia
        ids.reset_tracks()                                    # -> a video
        ids.enter_scene(scene_key(r"C:\v\party.mp4"))
        sim.t += CUT_GAP
        v = sim.run([(7, 600, None, bodyA)], 10)              # someone in the video dressed like Alice
        assert v[7].identity is None, "a stranger in a video must not inherit a name by clothing"
        assert not any(len(s.samples) for s in ids.subjects.values()), "nor anyone's face samples"
        ids.reset_tracks()                                    # -> back to the camera
        ids.enter_scene("live")
        sim.t += CUT_GAP
        v = sim.run([(9, 600, None, bodyA)], 10)              # Alice, still in the room, facing away
        assert v[9].identity == ia and v[9].source == "body", (v[9].label, v[9].source)


def test_replaying_a_video_remembers_its_people():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, bodyA = person_vec(), person_vec()
        ia = enrolled(g, "Alice", A)
        sim = Sim(ids, cl)
        ids.enter_scene(scene_key(r"C:\v\a.mp4"))
        sim.run([(1, 100, A, bodyA)], 20)
        ids.reset_tracks()                                    # a seek inside the same video: same scene
        sim.t += CUT_GAP
        v = sim.run([(4, 600, None, bodyA)], 10)
        assert v[4].identity == ia and v[4].source == "body"


def test_deleting_a_person_reaches_every_scene():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, bodyA, B = person_vec(), person_vec(), person_vec()
        ia, ib = enrolled(g, "Alice", A), enrolled(g, "Bea", B)
        sim = Sim(ids, cl)
        sim.run([(1, 100, A, bodyA)], 20)
        ids.reset_tracks()
        ids.enter_scene(scene_key(r"C:\v\a.mp4"))             # Alice is now in the stashed "live" memory
        ids.identity_removed(ia, into=ib)                     # merged away while the video plays
        assert all(m.identity == ib for m in ids._scenes["live"] if m.identity is not None)
        ids.identity_removed(ib)                              # then deleted
        assert not any(m.identity == ib for mem in ids._all_memories() for m in mem)


def _view_footage(ids, start_pos, n, A, scene_t, dt=0.15):
    """A person facing the camera in a video: n frames from media time `start_pos`."""
    for i in range(n):
        scene_t[0] += dt
        b = box(100)
        f = face_for(b)
        f.media_pos = start_pos + i * dt
        views, rjobs, _ = ids.update(scene_t[0], [PersonDet(1, b, 0.9, pose_for(b))], [f])
        for j in rjobs:
            ids.on_face(j, sample(A), sample(A), 25.0)


def test_replayed_footage_is_not_pooled_twice():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        ids.enter_scene(scene_key(r"C:\v\a.mp4"))
        A, t = person_vec(), [100.0]
        _view_footage(ids, 0.0, 20, A, t)                    # first viewing: 3 s of a stranger
        first = g.pool_count()[0]
        assert first >= 4, f"first viewing pools normally ({first})"
        ids.reset_tracks()                                   # Play again / seek back
        t[0] += CUT_GAP
        _view_footage(ids, 0.0, 20, A, t)
        assert g.pool_count()[0] == first, "the same moments of the same video are no new evidence"
        ids.reset_tracks()                                   # new footage further on is
        t[0] += CUT_GAP
        _view_footage(ids, 5.0, 20, A, t)
        assert g.pool_count()[0] > first


def test_first_viewing_pools_like_live():
    counts = []
    for media in (False, True):
        with T() as tmp:
            cfg, g, ids, cl = make(tmp)
            if media:
                ids.enter_scene(scene_key(r"C:\v\a.mp4"))
            A, t = person_vec(), [100.0]
            for i in range(20):
                t[0] += 0.15
                b = box(100)
                f = face_for(b)
                if media:
                    f.media_pos = i * 0.15
                _, rjobs, _ = ids.update(t[0], [PersonDet(1, b, 0.9, pose_for(b))], [f])
                for j in rjobs:
                    ids.on_face(j, sample(A), sample(A), 25.0)
            counts.append(g.pool_count()[0])
    assert counts[0] == counts[1], f"a video's first viewing pools exactly like the camera {counts}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

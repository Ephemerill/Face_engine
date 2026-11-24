"""Feed, presence and identity-tap tests (WP3, docs/EXTENSIONS_SPEC.md §4.6, §9.2, §9.3). CPU only.

    python tests/test_presence.py     (or python -m pytest tests -q)
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fakes import Collect, FakeCam, FakeEngine, ManualClock, mk_res, mk_view  # noqa: E402

from faceengine.config import Config  # noqa: E402
from faceengine.events.context import Analyser  # noqa: E402
from faceengine.events.feed import FrameFeed, build_people, make_analysers  # noqa: E402
from faceengine.events.presence import PresenceTracker  # noqa: E402
from faceengine.events.taps import install_taps  # noqa: E402
from faceengine.scene.types import Landmark, Placement, SceneObject, SceneResult  # noqa: E402

FRAME = np.zeros((1080, 1920, 3), np.uint8)
PRESENCE = ("person_entered_view", "person_left_view", "identity_changed", "unknown_appeared")


class Rig:
    """FakeEngine + FrameFeed([PresenceTracker]) driven synchronously through feed.process."""

    def __init__(self, cfg: Config | None = None, cam: FakeCam | None = None, analysers=None, scene=None):
        self.cfg = cfg or Config()
        self.clock = ManualClock(100.0)
        self.eng = FakeEngine(cam or FakeCam(), clock=self.clock)
        self.col = Collect()
        self.presence = PresenceTracker(self.cfg)
        self.feed = FrameFeed(self.cfg, self.eng, self.col.emit,
                              [self.presence] if analysers is None else analysers, scene=scene)
        self.wall = 1_800_000_000.0
        self.idx = 0

    def step(self, ts: float, views, src=None, gen=None, **kw):
        self.clock.set(ts)
        self.idx += 1
        res = mk_res(ts, views, idx=self.idx, src=src or self.eng.camera, frame=FRAME, **kw)
        if gen is not None:
            res.gen = gen                                                 # the engine stamps FrameResult.gen
        return self.feed.process(res, now_wall=self.wall + ts)

    def run(self, t0: float, t1: float, views_fn, dt: float = 0.1):
        ctxs, t = [], t0
        while t <= t1 + 1e-9:
            ctxs.append(self.step(round(t, 6), views_fn(t)))
            t += dt
        return ctxs

    def ptypes(self):
        return [e.type for e in self.col.events if e.type in PRESENCE]

    def of(self, *types):
        return self.col.of(*types)


def alice(key=1, ident=1, **kw):
    return mk_view(key, ident=ident, label=kw.pop("label", "Alice"), **kw)


def wait_for(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


# ---------------------------------------------------------------------------------------------- people
def test_build_people_geometry():
    v = mk_view(1, ident=3, x=960, y=600, scale=600)
    f = mk_view(-2, anon=4, kind="face", x=300, y=200)
    p, q = build_people([v, f], 1920, 1080)
    assert p.pkey == "id:3" and q.pkey == "anon:4" and p.vkey == 1
    assert p.box_n.shape == (4,) and 0 < p.box_n[0] < p.box_n[2] < 1
    assert abs(p.hips[0] - 0.5) < 1e-3 and abs(p.hips[1] - 600 / 1080) < 1e-3
    assert abs(p.feet[1] - (600 + 0.44 * 600) / 1080) < 1e-3          # mean ankles
    assert abs(p.shoulder_w - 0.22 * 600 / 1920) < 1e-3
    assert q.feet is None and q.hips is None and q.pose is None and q.kind == "face"
    nopose = build_people([mk_view(5, ident=5, pose=None)], 1920, 1080)[0]
    b = nopose.box_n
    assert nopose.feet == ((b[0] + b[2]) / 2, b[3]) and nopose.shoulder_w is None


# ---------------------------------------------------------------------------------------------- enter / leave
def test_one_sample_ghost_produces_no_event():
    r = Rig()
    r.step(10.0, [alice()])
    r.run(10.1, 20.0, lambda t: [])
    assert r.ptypes() == [], r.ptypes()


def test_enter_after_n_samples_spanning_enter_s():
    r = Rig()
    c0 = r.step(10.0, [alice()])
    c1 = r.step(10.2, [alice()])
    assert not c0.entered and not c1.entered and not c1.present      # 2 samples but only 0.2 s
    c2 = r.step(10.4, [alice()])
    assert c2.entered == ["id:1"] and c2.present == {"id:1"}
    ev = r.of("person_entered_view")
    assert len(ev) == 1 and ev[0].subject == "id:1" and ev[0].name == "Alice" and ev[0].identity == 1
    assert ev[0].data["view_key"] == 1 and ev[0].ts == 10.4 and ev[0].scene == "cam-camera-0"
    assert not r.of("unknown_appeared")                               # a named person
    r.step(10.5, [alice()])
    assert len(r.of("person_entered_view")) == 1


def test_unknown_appeared_once_per_run():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [mk_view(4, anon=7)])
    assert r.ptypes() == ["person_entered_view", "unknown_appeared"], r.ptypes()
    ua = r.of("unknown_appeared")[0]
    assert ua.subject == "anon:7" and ua.data["stable"] is False
    r.run(11.1, 16.0, lambda t: [])
    r.run(16.1, 17.0, lambda t: [mk_view(4, anon=7)])                 # back: entered again, not announced again
    assert r.ptypes().count("unknown_appeared") == 1 and r.ptypes().count("person_entered_view") == 2


def test_leave_after_leave_s_on_ts_with_duration():
    r = Rig()
    r.run(10.0, 12.0, lambda t: [alice()])
    ctxs = r.run(12.1, 15.3, lambda t: [])
    left = r.of("person_left_view")
    assert len(left) == 1, r.ptypes()
    assert abs(left[0].duration - 2.0) < 1e-6 and left[0].data["reason"] == "timeout"
    assert left[0].ts > 12.0 + r.presence.leave_s
    lc = [c for c in ctxs if c.left]
    assert len(lc) == 1 and lc[0].left[0][0] == "id:1" and lc[0].left[0][1] is not None
    assert lc[0].present == set()


def test_frozen_ts_pause_never_leaves():
    r = Rig(cam=FakeCam(is_file=True, name="clip.mp4", source="clip.mp4"))
    r.run(10.0, 11.0, lambda t: [alice()])
    for _ in range(200):                                              # paused: same ts, nobody detected
        r.step(11.0, [])
    r.feed.tick(r.wall + 500.0)
    assert r.ptypes() == ["person_entered_view"], r.ptypes()


def test_preview_and_unanalysed_results_ignored():
    r = Rig()
    assert r.step(10.0, [alice()], analysed=False) is None
    assert r.step(10.5, [alice()], analysed=False) is None
    res = mk_res(11.0, [], src=r.eng.camera, frame=FRAME)
    del res.analysed                                                  # an engine without the flag
    r.eng.camera.warming = True
    assert r.feed.process(res) is None
    assert r.feed.skipped_preview == 3 and not r.presence.ps
    r.eng.camera.warming = False
    assert r.feed.process(res) is not None                            # empty but analysed: nobody


# ---------------------------------------------------------------------------------------------- identity changes
def test_vkey_relink_same_identity_no_events():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice(key=5)])
    r.run(11.1, 14.0, lambda t: [alice(key=9)])
    assert r.ptypes() == ["person_entered_view"], r.ptypes()


def test_anon_promoted_to_unnamed_one_identity_changed():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [mk_view(3, anon=7)])
    r.col.clear()
    ctxs = r.run(11.1, 14.0, lambda t: [mk_view(3, ident=12, unnamed=True)])
    assert r.ptypes() == ["identity_changed"], r.ptypes()
    ic = r.of("identity_changed")[0]
    assert ic.subject == "id:12" and ic.data["from"] == "anon:7" and ic.data["reason"] == "promoted"
    assert ic.data["from_name"] == "Unknown #7" and ic.name == "Person 12" and "swap" not in ic.data
    with_renames = [c for c in ctxs if c.renames]
    assert len(with_renames) == 1 and with_renames[0].renames == [("anon:7", "id:12")]
    assert abs(with_renames[0].ts - (11.1 + 1.5)) < 0.11
    # while settling the samples stayed with anon:7: present all along, no gap
    assert all(c.present in ({"anon:7"}, {"id:12"}) for c in ctxs)
    st = r.presence.ps["id:12"]
    assert st.first_ts == 10.0 and st.confirmed


def test_recognised_before_confirmation_is_silent():
    r = Rig()
    r.step(10.0, [mk_view(3, anon=7)])
    r.run(10.1, 11.0, lambda t: [alice(key=3)])
    assert r.ptypes() == ["person_entered_view"], r.ptypes()
    assert r.of("person_entered_view")[0].subject == "id:1"
    assert r.presence.ps["id:1"].first_ts == 10.0


def test_contact_freezes_the_change():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice(key=1, ident=1)])
    r.col.clear()
    r.run(11.1, 15.0, lambda t: [mk_view(1, ident=2, label="Bob", contact=True)])
    r.run(15.1, 15.5, lambda t: [mk_view(1, ident=2, label="Bob", face_own=False)])
    assert r.ptypes() == [], r.ptypes()
    r.run(15.6, 16.9, lambda t: [mk_view(1, ident=2, label="Bob")])  # restarts after contact: 1.3 s < 1.5 s
    assert r.ptypes() == [], r.ptypes()
    r.run(17.0, 17.3, lambda t: [mk_view(1, ident=2, label="Bob")])
    ic = r.of("identity_changed")
    assert len(ic) == 1 and ic[0].data["reason"] == "corrected" and ic[0].subject == "id:2", r.ptypes()


def test_swap_exchanges_states():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice(key=1, ident=1), mk_view(2, ident=2, label="Bob", x=900)])
    r.run(11.1, 12.0, lambda t: [alice(key=1, ident=1)] + ([mk_view(2, ident=2, label="Bob", x=900)]))
    first_alice = r.presence.ps["id:1"].first_ts
    r.col.clear()
    ctxs = r.run(12.1, 15.0, lambda t: [mk_view(1, ident=2, label="Bob"), alice(key=2, ident=1, x=900)])
    ic = r.of("identity_changed")
    assert r.ptypes() == ["identity_changed", "identity_changed"], r.ptypes()
    assert all(e.data.get("swap") is True for e in ic)
    assert {(e.data["from"], e.subject) for e in ic} == {("id:1", "id:2"), ("id:2", "id:1")}
    rn = [c.renames for c in ctxs if c.renames]
    assert rn == [[("id:1", "id:2"), ("id:2", "id:1")]], rn
    assert ctxs[-1].present == {"id:1", "id:2"}
    assert r.presence.ps["id:2"].first_ts == first_alice
    assert r.presence.ps["id:1"].name == "Alice" and r.presence.ps["id:2"].name == "Bob"
    r.run(15.1, 17.0, lambda t: [mk_view(1, ident=2, label="Bob"), alice(key=2, ident=1, x=900)])
    assert len(r.of("identity_changed")) == 2                         # settled: no second round


def test_hidden_identity_becomes_anon_reason_hidden():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [mk_view(1, ident=5, label="Carol")])
    r.col.clear()
    r.run(11.1, 13.0, lambda t: [mk_view(1, anon=9)])
    ic = r.of("identity_changed")
    assert r.ptypes() == ["identity_changed"] and ic[0].data["reason"] == "hidden" and ic[0].subject == "anon:9"


def test_rename_same_pkey():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [mk_view(1, ident=12, unnamed=True)])
    r.col.clear()
    r.step(11.1, [mk_view(1, ident=12, label="Bob")])
    ic = r.of("identity_changed")
    assert r.ptypes() == ["identity_changed"] and ic[0].data["reason"] == "renamed"
    assert ic[0].data["from_name"] == "Person 12" and ic[0].name == "Bob" and ic[0].subject == "id:12"
    r.run(11.2, 12.0, lambda t: [mk_view(1, ident=12, label="Bob")])
    assert len(r.of("identity_changed")) == 1


def test_post_alias_merge():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [mk_view(1, ident=7, label="Al")] + ([mk_view(2, ident=3, label="Alice")]
                                                                       if t >= 10.5 else []))
    r.col.clear()
    r.feed.post_alias("id:7", "id:3")
    c = r.step(11.1, [mk_view(1, ident=3, label="Alice"), mk_view(2, ident=3, label="Alice")])
    assert c.renames == [("id:7", "id:3")] and c.present == {"id:3"}
    assert r.presence.ps["id:3"].first_ts == 10.0 and "id:7" not in r.presence.ps
    r.run(11.2, 14.0, lambda t: [mk_view(1, ident=3, label="Alice")])
    assert r.ptypes() == [], r.ptypes()                               # no left / identity_changed for the merge
    r.feed.post_alias("id:40", "id:41")                               # neither present: nothing happens
    c = r.step(14.1, [mk_view(1, ident=3, label="Alice")])
    assert c.renames == [] and r.ptypes() == []


# ---------------------------------------------------------------------------------------------- cuts / flushes
def test_source_change_flushes_lefts():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice(), mk_view(2, anon=4)])
    old_scene = r.of("person_entered_view")[0].scene
    r.col.clear()
    cam2 = FakeCam(is_file=True, name="clip.mp4", source="C:/v/clip.mp4")
    r.eng.switch(cam2)
    c = r.step(12.5, [alice(key=1)])
    left = r.of("person_left_view")
    assert len(left) == 2 and all(e.data["reason"] == "source_changed" for e in left)
    assert all(e.scene == old_scene for e in left)
    sc = r.of("source_changed")
    assert len(sc) == 1 and sc[0].data == {"name": "clip.mp4", "is_file": True, "media_pos": 0.0}
    assert sc[0].scene.startswith("file-") and c.present == set() and not c.live


def test_gen_bump_clears_vkey_map_only():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice(key=1)])
    assert r.presence.vmap
    r.eng.ids.gen += 1
    assert r.step(11.1, [alice(key=1)]) is None and r.feed.skipped_cut == 1   # no res.gen: held once
    c = r.step(11.2, [alice(key=1)])
    assert c.present == {"id:1"} and r.ptypes() == ["person_entered_view"]
    assert list(r.presence.vmap) == [1] and r.presence.vmap[1].pkey == "id:1"
    r.eng.ids.gen += 1                                                # stamped results: cut exactly, no hold
    c = r.step(11.3, [alice(key=1)], gen=r.eng.ids.gen)
    assert c is not None and r.feed.skipped_cut == 1 and r.feed._gen == r.eng.ids.gen


def _seek_race(stamped: bool):
    """Alice (vkey 1) and Bob (vkey 2); a seek bumps ids.gen; the old gen's last result is processed after the
    bump; the restarted tracker then gives Bob vkey 1 and Alice vkey 2."""
    r = Rig()
    both = lambda t: [alice(key=1), mk_view(2, ident=2, label="Bob", x=900)]  # noqa: E731
    r.run(10.0, 11.0, both)
    g0 = r.eng.ids.gen
    r.eng.ids.gen += 1
    r.step(11.1, both(0), gen=g0 if stamped else None)               # stale: produced before the bump
    swapped = lambda t: [mk_view(1, ident=2, label="Bob"), alice(key=2, x=900)]  # noqa: E731
    gen = (lambda: r.eng.ids.gen) if stamped else (lambda: None)
    t = 11.2
    while t <= 15.0:
        r.step(round(t, 6), swapped(t), gen=gen())
        t += 0.1
    return r


def test_seek_race_old_gen_result_after_bump():
    for stamped in (True, False):
        r = _seek_race(stamped)
        assert r.ptypes() == ["person_entered_view", "person_entered_view"], (stamped, r.ptypes())
        assert r.feed.last_ctx.present == {"id:1", "id:2"}
        assert r.presence.vmap[1].pkey == "id:2" and r.presence.vmap[2].pkey == "id:1"


def test_seek_race_reused_vkey_is_a_new_person():
    r = Rig()
    r.run(10.0, 12.0, lambda t: [alice(key=1)])
    r.eng.ids.gen += 1
    r.step(12.1, [alice(key=1)])                                      # the old gen's last result
    r.run(13.7, 17.0, lambda t: [mk_view(1, anon=9)])                 # vkey 1 reused for a stranger
    assert r.ptypes() == ["person_entered_view", "person_entered_view", "unknown_appeared",
                          "person_left_view"], r.ptypes()
    assert r.of("person_left_view")[0].subject == "id:1" and not r.of("identity_changed")
    assert r.of("unknown_appeared")[0].subject == "anon:9"


def test_name_moved_to_another_track():
    """identity.py "<name>: moved from track X to Y": the old key now shows a stranger, Alice the new key."""
    r = Rig()
    r.run(10.0, 12.0, lambda t: [alice(key=1)])
    ctxs = r.run(12.1, 30.0, lambda t: [mk_view(1, anon=9), alice(key=5)])
    assert all("id:1" in c.present for c in ctxs), [c.ts for c in ctxs if "id:1" not in c.present][:3]
    assert not any(c.renames for c in ctxs)
    r.run(30.1, 34.0, lambda t: [])
    types = r.ptypes()
    assert "identity_changed" not in types, types
    assert types[:3] == ["person_entered_view", "person_entered_view", "unknown_appeared"], types
    ent = r.of("person_entered_view")
    assert [e.subject for e in ent] == ["id:1", "anon:9"]
    assert sorted(e.subject for e in r.of("person_left_view")) == ["anon:9", "id:1"]
    alice_left = [e for e in r.of("person_left_view") if e.subject == "id:1"][0]
    assert abs(alice_left.duration - 20.0) < 1e-6


def test_name_moved_from_unconfirmed_key():
    """The same move while the old key's pkey was not yet confirmed: no state moves to the stranger."""
    r = Rig()
    r.step(10.0, [alice(key=1)])
    r.run(10.1, 11.5, lambda t: [mk_view(1, anon=9), alice(key=5)])
    assert r.presence.ps["id:1"].first_ts == 10.0 and r.presence.ps["anon:9"].first_ts == 10.1
    assert r.presence.vmap[5].pkey == "id:1" and r.presence.vmap[1].pkey == "anon:9"
    assert "identity_changed" not in r.ptypes()


def test_gen_bump_drops_pending_change():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice(key=1)])
    r.run(11.1, 12.0, lambda t: [mk_view(1, ident=2, label="Bob")])  # settling (0.9 s)
    r.eng.ids.gen += 1
    r.run(12.1, 12.8, lambda t: [mk_view(1, ident=2, label="Bob")])  # new gen: vkey 1 is Bob from scratch
    assert "id:2" in r.presence.ps and not r.of("identity_changed")


def test_live_idle_flushes_after_stall():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice()])
    last_wall = r.feed.last_ctx.wall
    r.feed.tick(last_wall + 10.0)
    assert not r.of("person_left_view")
    r.feed.tick(last_wall + r.cfg.presence_stall_flush_s + 1.0)
    left = r.of("person_left_view")
    assert len(left) == 1 and left[0].data["reason"] == "source_lost" and not r.presence.ps
    assert left[0].wall == last_wall + r.cfg.presence_stall_flush_s + 1.0
    r.feed.tick(last_wall + 100.0)
    assert len(r.of("person_left_view")) == 1


def test_shutdown_flushes():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice()])
    r.feed.stop()
    left = r.of("person_left_view")
    assert len(left) == 1 and left[0].data["reason"] == "shutdown"
    r.feed.stop()
    assert len(r.of("person_left_view")) == 1


def test_close_then_frames_then_stop_leaves_nothing_open():
    r = Rig()
    r.run(10.0, 12.0, lambda t: [alice()])
    r.feed.close("shutdown")
    assert all(c is None for c in r.run(12.1, 13.0, lambda t: [alice()]))
    r.feed.tick(r.wall + 500.0)
    r.feed.stop()
    assert r.ptypes() == ["person_entered_view", "person_left_view"], r.ptypes()
    # the thread: close() from another thread stops the loop before the flush
    cfg = Config()
    cfg.events_hz = 0.0
    eng = FakeEngine(FakeCam(), clock=time.perf_counter)
    col = Collect()
    feed = _start(FrameFeed(cfg, eng, col.emit, [PresenceTracker(cfg)]))
    try:
        for i in range(8):
            eng.publish(mk_res(eng.clock(), [alice()], idx=i, frame=FRAME))
            time.sleep(0.07)
        assert wait_for(lambda: col.of("person_entered_view")), col.types()
        feed.close("shutdown")
        assert not feed.is_alive()
        for i in range(8):
            eng.publish(mk_res(eng.clock(), [alice()], idx=8 + i, frame=FRAME))
            time.sleep(0.02)
        feed.stop()
    finally:
        eng.stop()
    pres = [e.type for e in col.events if e.type in PRESENCE]
    assert pres == ["person_entered_view", "person_left_view"], pres


def test_stopped_engine_does_not_spin_the_feed():
    cfg = Config()
    eng = FakeEngine(FakeCam())
    calls = [0]
    orig = eng.next_result

    def counting(prev, timeout=0.5):
        calls[0] += 1
        return orig(prev, timeout=timeout)
    eng.next_result = counting
    eng.stop()                                                        # next_result now answers at once
    feed = _start(FrameFeed(cfg, eng, Collect().emit, [PresenceTracker(cfg)]))
    try:
        time.sleep(0.6)
    finally:
        feed.stop()
    assert calls[0] <= 6, calls[0]


def test_switch_to_warming_file_cuts_on_first_preview():
    r = Rig()
    r.run(10.0, 11.0, lambda t: [alice()])
    cam2 = FakeCam(is_file=True, warming=True, name="clip.mp4", source="C:/v/clip.mp4")
    r.eng.switch(cam2)
    assert r.step(11.5, [], src=cam2, analysed=False) is None         # warm-up preview
    left = r.of("person_left_view")
    assert len(left) == 1 and left[0].data["reason"] == "source_changed", r.ptypes()
    assert len(r.of("source_changed")) == 2 and not r.presence.ps
    for i in range(20):                                               # more previews: nothing more
        assert r.step(11.6 + i * 0.1, [], src=cam2, analysed=False) is None
    cam2.warming = False
    c = r.run(14.0, 15.0, lambda t: [alice()])[-1]
    assert len(r.of("source_changed")) == 2 and c.present == {"id:1"}
    assert [e.data["reason"] for e in r.of("person_left_view")] == ["source_changed"]


def test_ticks_ignore_system_clock_steps():
    class Ticks(Analyser):
        name, order = "ticks", 90

        def __init__(self, cfg):
            super().__init__(cfg)
            self.walls = []

        def tick(self, wall, live):
            self.walls.append(wall)
    cfg = Config()
    tk = Ticks(cfg)
    r = Rig(cfg)
    r.feed = FrameFeed(cfg, r.eng, r.col.emit, [r.presence, tk])
    # the step's wall is 1000 s behind time.time(): as if the system clock stepped forward after the frame
    r.wall = time.time() - 1000.0 - 11.0
    r.run(10.0, 11.0, lambda t: [alice()])
    r.feed._maybe_tick()                                             # the thread's tick (wall from the feed)
    assert tk.walls and abs(tk.walls[-1] - (r.wall + 11.0)) < 5.0, tk.walls
    assert not r.of("person_left_view"), r.ptypes()
    # a backward step: the 1 Hz gate is monotonic, so ticks keep coming
    r.wall = time.time() + 5000.0
    r.step(11.1, [alice()])
    n = len(tk.walls)
    r.feed._last_tick = time.monotonic() - 1.5
    r.feed._maybe_tick()
    assert len(tk.walls) == n + 1 and not r.of("person_left_view")


def test_leave_s_clamp():
    cfg = Config()
    cfg.presence_leave_s, cfg.subject_grace = 1.0, 2.0
    assert PresenceTracker(cfg).leave_s == 2.5
    cfg.presence_leave_s = 4.0
    assert PresenceTracker(cfg).leave_s == 4.0


# ---------------------------------------------------------------------------------------------- feed
class _Boom(Analyser):
    name, order = "boom", 5

    def process(self, ctx):
        raise RuntimeError("boom")


def test_raising_analyser_is_disabled_others_keep_running():
    cfg = Config()
    cfg.plugin_max_errors = 3
    boom = _Boom(cfg)
    r = Rig(cfg)
    r.feed = FrameFeed(cfg, r.eng, r.col.emit, [r.presence, boom])
    assert r.feed.analysers[0] is boom
    r.run(10.0, 11.0, lambda t: [alice()])
    assert r.of("person_entered_view") and len(r.of("plugin_disabled")) == 1
    assert r.of("plugin_disabled")[0].what == "boom" and r.feed.stats()["analysers"]["boom"]["disabled"]


def test_make_analysers_selects_presence():
    cfg = Config()
    cfg.analysers = "presence"
    an = make_analysers(cfg)
    assert [a.name for a in an] == ["presence"] and isinstance(an[0], PresenceTracker)


def test_scene_objects_and_placement_attached():
    lm = Landmark("couch", "Couch", "couch", np.array([[0.1, 0.5], [0.4, 0.5], [0.4, 0.9], [0.1, 0.9]]))
    cam = FakeCam()
    pl = Placement(1, "cam-camera-0", np.eye(3), False, "ok", polys={"couch": lm.poly}, landmarks=(lm,))
    scene = SimpleNamespace(latest=None, placement=pl)
    r = Rig(cam=cam, scene=scene)
    obj = SceneObject("cell phone", 0.8, [0.1, 0.1, 0.2, 0.2])
    scene.latest = SceneResult(id(cam), 1, 10.0, 0.0, (1920, 1080), (obj,), 5.0)
    c = r.step(11.0, [alice()])
    assert c.objects == (obj,) and abs(c.objects_age - 1.0) < 1e-9 and c.placement is pl
    c = r.step(13.0, [alice()])                                       # older than scene_hold_s
    assert c.objects == () and c.objects_age is None
    scene.latest = SceneResult(id(FakeCam()), 1, 13.0, 0.0, (1920, 1080), (obj,), 5.0)
    assert r.step(13.1, [alice()]).objects == ()                     # another source's detections
    cam.mirror = True                                                 # live mirror toggle: x flipped
    c = r.step(13.2, [alice()])
    assert c.placement.mirror and abs(c.placement.polys["couch"][0, 0] - 0.9) < 1e-6
    assert r.step(13.3, [alice()]).placement is c.placement           # cached


def _start(feed):
    feed.start()
    return feed


def test_feed_thread_skips_stale_src_and_handles_idx_restart():
    for has_next in (True, False):
        cfg = Config()
        cfg.events_hz = 0.0
        eng = FakeEngine(FakeCam(), next_result=has_next)
        col = Collect()
        feed = _start(FrameFeed(cfg, eng, col.emit, [PresenceTracker(cfg)]))
        try:
            eng.publish(mk_res(10.0, [alice()], idx=5, frame=FRAME))
            assert wait_for(lambda: feed.steps == 1), (has_next, feed.steps)
            old = eng.camera
            eng.switch(FakeCam(name="Camera 1", source="1"))
            eng.publish(mk_res(10.1, [alice()], idx=6, src=old, frame=FRAME))      # stale: old source
            assert wait_for(lambda: feed.skipped_stale == 1), feed.skipped_stale
            eng.publish(mk_res(12.0, [alice()], idx=0, frame=FRAME))               # idx restarts at 0
            assert wait_for(lambda: feed.steps == 2), feed.steps
            eng.publish(mk_res(12.1, [alice()], idx=0, frame=FRAME))               # same idx, new object
            assert wait_for(lambda: feed.steps == 3), feed.steps
            assert [e.data["name"] for e in col.of("source_changed")] == ["Camera 0", "Camera 1"]
        finally:
            feed.stop()
            eng.stop()
        assert not feed.is_alive()


def test_feed_rate_cap_takes_newest():
    cfg = Config()
    cfg.events_hz = 5.0
    eng = FakeEngine(FakeCam())
    feed = _start(FrameFeed(cfg, eng, Collect().emit, [PresenceTracker(cfg)]))
    try:
        t0 = time.time()
        for i in range(30):
            eng.publish(mk_res(10.0 + i * 0.033, [alice()], idx=i, frame=FRAME))
            time.sleep(0.033)
        el = time.time() - t0
        wait_for(lambda: False, 0.3)
        assert feed.steps <= el * 5.0 + 2, (feed.steps, el)
        assert feed.last_ctx.res.idx >= 27, feed.last_ctx.res.idx
    finally:
        feed.stop()


# ---------------------------------------------------------------------------------------------- taps
def test_taps_text_promoted_removed_untap():
    eng = FakeEngine(FakeCam())
    eng.gallery.names[12] = "Person 12"
    col = Collect()
    cfg = Config()
    feed = FrameFeed(cfg, eng, col.emit, [])
    ids, cl = eng.ids, eng.clusterer
    orig_cl = cl.on_event
    untap = install_taps(eng, col, feed)
    ids._event("Recognised Alice (0.71)")
    assert ids.notes == ["Recognised Alice (0.71)"] and len(ids.events) == 1
    note = col.last("identity_note")
    assert note.data == {"text": "Recognised Alice (0.71)"} and note.level == "debug"
    cl.on_event("New person found: Person 12 (5 faces)")
    assert ids.notes[-1] == "New person found: Person 12 (5 faces)" and len(ids.notes) == 2
    pp = col.of("person_promoted")
    assert len(pp) == 1 and pp[0].identity == 12 and pp[0].subject == "id:12" and pp[0].data == {"faces": 5}
    assert col.types().count("identity_note") == 2
    assert ids.identity_removed(7, into=3) is True and ids.removed == [(7, 3)]
    m = col.last("identity_merged")
    assert m.identity == 3 and m.data == {"src": 7, "dst": 3}
    assert feed._aliases.get_nowait() == ("id:7", "id:3")
    cl.on_merge(8, 3)                                                # the automerge lambda resolves the tap
    assert ids.removed[-1] == (8, 3) and col.last("identity_merged").data["src"] == 8
    ids.identity_removed(9)
    assert col.last("identity_removed").identity == 9 and ids.removed[-1] == (9, None)
    untap()
    assert "_event" not in vars(ids) and "identity_removed" not in vars(ids) and cl.on_event == orig_cl
    n = len(col)
    ids._event("after")
    ids.identity_removed(1)
    assert len(col) == n and ids.notes[-1] == "after"
    untap()                                                          # idempotent


def test_tap_failure_never_reaches_identity_code():
    eng = FakeEngine(FakeCam())

    class BadBus:
        def emit(self, *a, **kw):
            raise RuntimeError("bus down")
    untap = install_taps(eng, BadBus(), None)
    try:
        eng.ids._event("hello")
        assert eng.ids.notes == ["hello"]
        assert eng.ids.identity_removed(4, into=2) is True
    finally:
        untap()


def test_taps_on_real_identity_manager():
    from test_identity import make
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg, g, ids, cl = make(tmp)
        eng = SimpleNamespace(ids=ids, clusterer=cl, gallery=g)
        cl.on_event = ids._event                                     # as engine.py wires it
        col = Collect()
        untap = install_taps(eng, col, None)
        ids._event("Recognised Bob (0.80)")
        assert ids.events[-1][1] == "Recognised Bob (0.80)" and len(ids.events) == 1
        ident = g.add_identity("Zed")
        ids.identity_removed(ident)
        assert col.last("identity_removed").identity == ident
        untap()
        assert "_event" not in vars(ids) and "identity_removed" not in vars(ids)
        assert ids._event.__func__ is type(ids)._event


# ---------------------------------------------------------------------------------------------- integration
def test_sim_enrolled_alice_enters_then_leaves():
    from test_identity import Sim, enrolled, make, person_vec
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg, g, ids, cl = make(tmp)
        A = person_vec()
        ia = enrolled(g, "Alice", A)
        sim = Sim(ids, cl)
        eng = FakeEngine(FakeCam(), clock=lambda: sim.t)
        eng.ids, eng.gallery = ids, g
        col = Collect()
        feed = FrameFeed(cfg, eng, col.emit, [PresenceTracker(cfg)])
        untap = install_taps(eng, col, feed)
        try:
            for i in range(30):                                      # ~4.5 s in view
                v = sim.step([(1, 300 + 5 * i, A, person_vec())])
                feed.process(mk_res(sim.t, list(v.values()), idx=i, src=eng.camera, frame=FRAME))
            for i in range(27):                                      # absent for ~4 s
                v = sim.step([])
                feed.process(mk_res(sim.t, list(v.values()), idx=30 + i, src=eng.camera, frame=FRAME))
        finally:
            untap()
        pres = [e for e in col.events if e.type in ("person_entered_view", "person_left_view")]
        assert [e.type for e in pres] == ["person_entered_view", "person_left_view"], [e.type for e in pres]
        assert all(e.subject == f"id:{ia}" and e.name == "Alice" for e in pres), [e.subject for e in pres]
        assert pres[1].data["reason"] == "timeout" and 3.0 < pres[1].duration < 5.0, pres[1].duration
        assert not col.of("identity_changed", "unknown_appeared"), col.types()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

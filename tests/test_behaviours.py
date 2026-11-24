"""WP6 behaviours: trackers, built-ins (phone_use, posture, lying_down, asleep, holding_object), the runner (error
budget, decimation, selection, renames, forced ends) and user drop-ins (plugins/example_fridge_raid.py).

    python tests/test_behaviours.py
"""
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.behaviours import (BEHAVIOURS, BehaviourRunner, EpisodeBehaviour, EpisodeTracker,  # noqa: E402
                                   StateTracker, behaviour)
from faceengine.behaviours.asleep import Asleep  # noqa: E402
from faceengine.behaviours.holding import HoldingObject  # noqa: E402
from faceengine.behaviours.phone_use import PhoneUse  # noqa: E402
from faceengine.behaviours.posture import LyingDown, Posture, classify_pose  # noqa: E402
from faceengine.config import Config  # noqa: E402
from faceengine.events.context import FrameCtx, PersonCtx  # noqa: E402
from faceengine.events.model import pkey_of  # noqa: E402
from faceengine.plugins import ANALYSERS, load_user_plugins, resolve_params  # noqa: E402
from faceengine.scene.types import SceneObject  # noqa: E402
from fakes import Collect, mk_view, pose  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
W, H = 1920, 1080
BUILTINS = ("phone_use", "posture", "lying_down", "asleep", "holding_object")

logging.getLogger("faceengine").setLevel(logging.CRITICAL)     # the error-budget tests log tracebacks on purpose


# ---------------------------------------------------------------------------------------------- helpers
def mk_person(view, zones=(), zone_kinds=()) -> PersonCtx:
    """A PersonCtx built from an identity.View like events.feed.build_people (§9.1)."""
    sc = np.array([W, H, W, H], np.float32)
    box_n = np.asarray(view.box, np.float32) / sc
    kps = view.pose
    cx, cy = float(box_n[0] + box_n[2]) / 2, float(box_n[1] + box_n[3]) / 2
    feet = hips = shoulder_w = None
    if view.kind != "face":
        if kps is not None and kps[15, 2] > 0.4 and kps[16, 2] > 0.4:
            feet = (float(kps[15:17, 0].mean()) / W, float(kps[15:17, 1].mean()) / H)
        else:
            feet = (cx, float(box_n[3]))
        if kps is not None and kps[11, 2] > 0.4 and kps[12, 2] > 0.4:
            hips = (float(kps[11:13, 0].mean()) / W, float(kps[11:13, 1].mean()) / H)
        else:
            hips = (cx, float(box_n[1] + 0.6 * (box_n[3] - box_n[1])))
        if kps is not None and kps[5, 2] > 0.4 and kps[6, 2] > 0.4:
            shoulder_w = abs(float(kps[5, 0] - kps[6, 0])) / W
    return PersonCtx(pkey=pkey_of(view), vkey=view.key, view=view, kind=view.kind, identity=view.identity,
                     name=view.label, unnamed=view.unnamed, contact=view.contact, face_own=view.face_own,
                     box_n=box_n, pose=kps, face=view.face, feet=feet, hips=hips, center=(cx, cy),
                     shoulder_w=shoulder_w, zones=set(zones), zone_kinds=set(zone_kinds))


def mk_ctx(ts, people, emit, present=None, objects=(), objects_age=None, left=(), renames=(), hour=12):
    if present is None:
        present = {p.pkey for p in people}
    return FrameCtx(res=None, ts=float(ts), wall=1795545600.0 + ts, W=W, H=H, live=True, scene="cam-test",
                    hour=hour, people=list(people), present=set(present), entered=[], left=list(left),
                    renames=list(renames), objects=tuple(objects), objects_age=objects_age, placement=None,
                    emit=emit)


def obj(cls, cx, cy, w=40.0, h=60.0, conf=0.8) -> SceneObject:
    """A SceneObject centred at (cx, cy) px."""
    return SceneObject(cls, conf, [(cx - w / 2) / W, (cy - h / 2) / H, (cx + w / 2) / W, (cy + h / 2) / H])


def cfg(**kw) -> Config:
    c = Config()
    c.plugin_dir = ""
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def run(runner, frames, col):
    """frames: iterable of (ts, kwargs for mk_ctx without emit). Returns the last ctx."""
    ctx = None
    for ts, kw in frames:
        ctx = mk_ctx(ts, emit=col, **kw)
        runner.process(ctx)
    return ctx


def steps(t0, t1, dt=0.1):
    n = int(round((t1 - t0) / dt))
    return [round(t0 + i * dt, 6) for i in range(n)]


def wrist(view, i=9):
    return float(view.pose[i, 0]), float(view.pose[i, 1])


def instance(cls, c=None):
    c = c or cfg()
    return cls(c, resolve_params(cls, c))


# ---------------------------------------------------------------------------------------------- params / registry
def test_every_builtin_param_maps_to_a_config_field():
    c = Config()
    for name in BUILTINS:
        cls = BEHAVIOURS.get(name)
        assert cls.params, name
        for local, fld in cls.params.items():
            assert hasattr(c, fld), f"{name}.{local} -> missing Config field {fld}"
        resolve_params(cls, c)
    assert "behaviours" in ANALYSERS and ANALYSERS.get("behaviours").order == 30


# ---------------------------------------------------------------------------------------------- trackers
def _feed(tr, samples, key="id:1"):
    out = []
    for ts, s in samples:
        out += [(k, round(ts, 3), r, ep) for k, ep, r in tr.update(key, ts, s)]
    return out


def test_episode_tracker_starts_after_min_s():
    tr = EpisodeTracker(0.6, 0.35, min_s=2.0, gap_s=1.0)
    tr_out = _feed(tr, [(t, 0.9) for t in steps(0, 3)])
    started = [x for x in tr_out if x[0] == "started"]
    assert len(started) == 1 and abs(started[0][1] - 2.0) < 1e-6, tr_out
    # below on_thr never starts
    tr2 = EpisodeTracker(0.6, 0.35, min_s=1.0, gap_s=1.0)
    assert not _feed(tr2, [(t, 0.5) for t in steps(0, 5)])


def test_episode_dropout_within_gap_keeps_one_episode():
    tr = EpisodeTracker(0.6, 0.35, min_s=1.0, gap_s=2.0)
    samples = [(t, 1.0) for t in steps(0, 3)] + [(t, 0.0) for t in steps(3, 4.5)] + [(t, 1.0) for t in steps(4.5, 8)]
    samples += [(t, 0.0) for t in steps(8, 11)]
    out = _feed(tr, samples)
    kinds = [x[0] for x in out]
    assert kinds == ["started", "ended"], kinds
    ep = out[1][3]
    assert out[1][2] == "off"
    assert abs(ep.duration - 7.9) < 1e-6, ep.duration           # first qualifying 0.0 -> last ok 7.9


def test_episode_dropout_beyond_gap_gives_two():
    tr = EpisodeTracker(0.6, 0.35, min_s=1.0, gap_s=2.0)
    samples = [(t, 1.0) for t in steps(0, 3)] + [(t, 0.0) for t in steps(3, 5.5)] + [(t, 1.0) for t in steps(5.5, 8)]
    samples += [(t, 0.0) for t in steps(8, 11)]
    kinds = [x[0] for x in _feed(tr, samples)]
    assert kinds == ["started", "ended", "started", "ended"], kinds


def test_episode_none_counts_as_gap_and_peak():
    tr = EpisodeTracker(0.6, 0.35, min_s=1.0, gap_s=2.0)
    samples = [(t, 0.8) for t in steps(0, 2)] + [(2.0, 0.95)] + [(t, None) for t in steps(2.1, 3.5)]
    samples += [(t, 0.8) for t in steps(3.5, 5)]                    # 1.4 s of None: same episode
    samples += [(t, None) for t in steps(5, 8)]                     # > gap_s of None: ends with reason gap
    out = _feed(tr, samples)
    assert [x[0] for x in out] == ["started", "ended"], out
    _, _, reason, ep = out[1]
    assert reason == "gap" and abs(ep.peak - 0.95) < 1e-9
    assert abs(ep.duration - 4.9) < 1e-6, ep.duration
    # a candidate interrupted by more than gap_s of None is dropped, not started
    tr2 = EpisodeTracker(0.6, 0.35, min_s=3.0, gap_s=1.0)
    out2 = _feed(tr2, [(t, 0.9) for t in steps(0, 2)] + [(t, None) for t in steps(2, 3.5)] + [(3.5, 0.9)])
    assert [x[0] for x in out2] == ["dropped"], out2


def test_state_tracker_hold():
    st = StateTracker(2.0)
    assert st.update("a", 0.0, "standing") is None                  # first class only seeds
    assert st.update("a", 0.5, "sitting") is None
    assert st.update("a", 1.0, None) is None                        # unknown changes nothing
    assert st.update("a", 2.4, "sitting") is None
    assert st.update("a", 2.5, "sitting") == ("standing", "sitting")
    assert st.update("a", 3.0, "lying") is None
    assert st.update("a", 3.5, "sitting") is None                   # back to current: candidate cleared
    assert st.update("a", 5.6, "lying") is None and st.current("a") == "sitting"
    st.rename("a", "b")
    assert st.current("b") == "sitting" and st.current("a") is None


# ---------------------------------------------------------------------------------------------- phone_use
def _phone_score(view, objects, age=0.5, c=None):
    beh = instance(PhoneUse, c)
    p = mk_person(view)
    return beh.score(p, mk_ctx(10.0, [p], Collect(), objects=objects, objects_age=age))


def test_phone_use_near_either_wrist_with_head_down_is_on():
    v = mk_view(1, ident=3, face=True, pitch=0.15)
    for wi in (9, 10):
        s = _phone_score(v, [obj("cell phone", *wrist(v, wi))])
        assert s is not None and s >= PhoneUse.on_thr, (wi, s)
    # episode through the runner
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[PhoneUse])
    ph = [obj("cell phone", *wrist(v, 10))]
    run(r, [(t, dict(people=[mk_person(v)], objects=ph, objects_age=0.3)) for t in steps(0, 7)], col)
    st = col.of("behaviour_started")
    assert len(st) == 1 and st[0].what == "phone_use" and st[0].subject == "id:3", col.types()
    assert st[0].data.get("object") == "cell phone"
    assert r.active == {"id:3": {"phone_use"}}


def test_phone_use_level_head_stays_below_on_thr():
    v = mk_view(1, ident=3, face=True, pitch=0.0)
    s = _phone_score(v, [obj("cell phone", *wrist(v))])
    assert s is not None and s < PhoneUse.on_thr and s >= PhoneUse.off_thr, s
    # no phone at all: never on
    v2 = mk_view(1, ident=3, face=True, pitch=0.15)
    s2 = _phone_score(v2, [obj("cup", *wrist(v2))])
    assert s2 is not None and s2 < PhoneUse.on_thr, s2
    # phone far from the hands: near = 0
    s3 = _phone_score(v2, [obj("cell phone", 1700.0, 200.0)])
    assert abs(s3 - 0.35) < 1e-6, s3


def test_phone_use_stale_scene_gives_none_or_fallback():
    v = mk_view(1, ident=3, face=True, pitch=0.15)
    assert _phone_score(v, [], age=None) is None                    # hands apart: cannot tell
    k = pose("standing", 200, 600, 600)
    k[9, :2] = (200 + 0.03 * 600, 600 - 0.25 * 600)                 # wrists together in front of the torso
    k[10, :2] = (200 - 0.03 * 600, 600 - 0.25 * 600)
    k[0, 1] = 600 - 0.42 * 600                                      # nose dropped below the ears: head down
    v2 = mk_view(2, ident=4, pose=k)
    assert abs(_phone_score(v2, [], age=None) - 0.45) < 1e-9
    k2 = k.copy()
    k2[0, 1] = 600 - 0.45 * 600                                     # level head: no fallback
    assert _phone_score(mk_view(2, ident=4, pose=k2), [], age=None) is None


def test_phone_pitch_sign_flips():
    c = cfg(phone_pitch_sign=-1)
    v_pos = mk_view(1, ident=3, face=True, pitch=0.15)
    v_neg = mk_view(1, ident=3, face=True, pitch=-0.15)
    assert _phone_score(v_pos, [obj("cell phone", *wrist(v_pos))], c=c) < PhoneUse.on_thr
    assert _phone_score(v_neg, [obj("cell phone", *wrist(v_neg))], c=c) >= PhoneUse.on_thr
    assert _phone_score(v_neg, [obj("cell phone", *wrist(v_neg))]) < PhoneUse.on_thr


# ---------------------------------------------------------------------------------------------- posture
def test_posture_synthetic_poses():
    for kind in ("standing", "sitting", "lying"):
        v = mk_view(1, ident=1, pose=kind)
        p = mk_person(v)
        beh = instance(Posture)
        got = beh.classify(p, mk_ctx(0.0, [p], Collect()))
        assert got == kind, (kind, got)
        assert p.tags["posture"] == kind                            # shared with lying_down / asleep
    k = pose("standing")
    k[11:13, 2] = 0.1                                               # hips hidden
    assert classify_pose(k, None) is None
    assert classify_pose(None, None) is None
    # state_changed through the runner after hold_s
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[Posture])
    fr = [(t, dict(people=[mk_person(mk_view(1, ident=1, pose="standing"))])) for t in steps(0, 1)]
    fr += [(t, dict(people=[mk_person(mk_view(1, ident=1, pose="sitting"))])) for t in steps(1, 4)]
    run(r, fr, col)
    ch = col.of("state_changed")
    assert len(ch) == 1 and ch[0].what == "posture", col.types()
    assert ch[0].data == {"from": "standing", "to": "sitting"}


def test_lying_down_episode():
    col = Collect()
    r = BehaviourRunner(cfg(lying_min_s=2.0), classes=[LyingDown])
    run(r, [(t, dict(people=[mk_person(mk_view(1, ident=1, pose="lying"))])) for t in steps(0, 3)], col)
    assert [e.what for e in col.of("behaviour_started")] == ["lying_down"]


# ---------------------------------------------------------------------------------------------- asleep
def _asleep_run(zone_kinds=("couch",), jitter=0.0, objects=(), age=None, pose_kind="lying"):
    col = Collect()
    r = BehaviourRunner(cfg(asleep_min_s=5.0, asleep_gap_s=2.0), classes=[Asleep])
    rng = np.random.default_rng(0)
    fr = []
    for t in steps(0, 8):
        k = pose(pose_kind, 600, 700, 600)
        if jitter:
            k[:, :2] += rng.normal(0, jitter, (17, 2)).astype(np.float32)
        p = mk_person(mk_view(1, ident=2, pose=k), zones=("sofa",) if zone_kinds else (), zone_kinds=zone_kinds)
        fr.append((t, dict(people=[p], objects=objects, objects_age=age)))
    run(r, fr, col)
    return col


def test_asleep_needs_lying_couch_and_still():
    col = _asleep_run()
    st = col.of("behaviour_started")
    assert len(st) == 1 and st[0].what == "asleep" and st[0].place == "sofa", col.types()
    assert st[0].data.get("place") == "sofa"
    assert not _asleep_run(zone_kinds=()).of("behaviour_started")                 # not on a couch / bed
    assert not _asleep_run(jitter=40.0).of("behaviour_started")                   # moving
    assert not _asleep_run(pose_kind="sitting").of("behaviour_started")           # not lying
    # a fresh bed detection under the person counts like a bed zone
    bed = SceneObject("bed", 0.9, [0.1, 0.4, 0.6, 0.9])
    assert _asleep_run(zone_kinds=(), objects=[bed], age=0.5).of("behaviour_started")


# ---------------------------------------------------------------------------------------------- holding
def test_holding_object_tag():
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[HoldingObject])
    v = mk_view(1, ident=5)
    fr = []
    for i, t in enumerate(steps(0, 4)):
        cls = "bottle" if i % 5 == 0 else "cup"
        fr.append((t, dict(people=[mk_person(v)], objects=[obj(cls, *wrist(v, 10))], objects_age=0.2)))
    fr += [(t, dict(people=[mk_person(v)], objects=[], objects_age=0.2)) for t in steps(4, 7)]
    run(r, fr, col)
    st, en = col.of("behaviour_started"), col.of("behaviour_ended")
    assert len(st) == 1 and len(en) == 1, col.types()
    assert st[0].what == "holding_object" and en[0].data["object"] == "cup", en[0].data
    assert en[0].data["reason"] == "off" and abs(en[0].duration - 3.9) < 1e-6
    # stale detections: cannot tell
    beh = instance(HoldingObject)
    p = mk_person(v)
    assert beh.score(p, mk_ctx(0, [p], Collect(), objects=[obj("cup", *wrist(v))], objects_age=None)) is None
    # a held phone is not a holding_classes object
    assert beh.score(p, mk_ctx(0, [p], Collect(), objects=[obj("cell phone", *wrist(v))], objects_age=0.1)) == 0.0


# ---------------------------------------------------------------------------------------------- runner
class _Always(EpisodeBehaviour):
    name = "t_always"
    defaults = dict(min_s=0.5, gap_s=1.0)

    def score(self, p, ctx):
        return 1.0


class _Boom(EpisodeBehaviour):
    name = "t_boom"
    defaults = dict(min_s=0.5, gap_s=1.0)

    def score(self, p, ctx):
        raise RuntimeError("boom")


def test_forced_end_on_left_and_cut():
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[_Always])
    v = mk_view(1, ident=1)
    last = run(r, [(t, dict(people=[mk_person(v)])) for t in steps(0, 2)], col)
    assert len(col.of("behaviour_started")) == 1
    run(r, [(2.0, dict(people=[], present=set(), left=[("id:1", last.people[0])]))], col)
    en = col.of("behaviour_ended")
    assert len(en) == 1 and en[0].data["reason"] == "left" and en[0].subject == "id:1", col.types()
    assert r.active == {}
    col.clear()
    run(r, [(t, dict(people=[mk_person(v)])) for t in steps(3, 5)], col)
    r.on_cut("source", mk_ctx(5.0, [], col))
    en = col.of("behaviour_ended")
    assert len(en) == 1 and en[0].data["reason"] == "cut"
    col.clear()
    run(r, [(t, dict(people=[mk_person(v)])) for t in steps(6, 8)], col)
    r.close("shutdown", None)
    assert [e.data["reason"] for e in col.of("behaviour_ended")] == ["shutdown"]


def test_rename_transfers_episode():
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[_Always])
    va = mk_view(1, anon=7)
    run(r, [(t, dict(people=[mk_person(va)])) for t in steps(0, 2)], col)
    vb = mk_view(1, ident=12, unnamed=True)
    run(r, [(2.0, dict(people=[mk_person(vb)], renames=[("anon:7", "id:12")]))], col)
    run(r, [(t, dict(people=[mk_person(vb)])) for t in steps(2.1, 3)], col)
    assert len(col.of("behaviour_started")) == 1 and not col.of("behaviour_ended"), col.types()
    assert r.active == {"id:12": {"t_always"}}
    r.close("shutdown", None)
    en = col.of("behaviour_ended")
    assert len(en) == 1 and en[0].subject == "id:12" and en[0].duration > 2.5


def test_cut_and_seek_end_on_the_previous_scene():
    old, new = Collect(scene="cam-a"), Collect(scene="cam-b")
    r = BehaviourRunner(cfg(), classes=[_Always])
    v = mk_view(1, ident=1)
    run(r, [(t, dict(people=[mk_person(v)])) for t in steps(1000, 1002)], old)
    assert len(old.of("behaviour_started")) == 1
    r.on_cut("source", mk_ctx(3.0, [], new))                       # the feed hands over the NEW source's ctx
    assert [e.data["reason"] for e in old.of("behaviour_ended")] == ["cut"], old.types()
    assert not new.of("behaviour_ended")
    # the source clock going back (a seek) ends through the old step's emitter too
    old2, new2 = Collect(scene="cam-a"), Collect(scene="cam-a2")
    r2 = BehaviourRunner(cfg(), classes=[_Always])
    run(r2, [(t, dict(people=[mk_person(v)])) for t in steps(100, 102)], old2)
    run(r2, [(3.0, dict(people=[mk_person(v)]))], new2)
    assert [e.data["reason"] for e in old2.of("behaviour_ended")] == ["cut"], old2.types()
    assert not new2.of("behaviour_ended")


def test_merge_keeps_one_episode_swap_exchanges():
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[_Always, Posture])
    v3, v7 = mk_view(1, ident=3, pose="standing"), mk_view(2, ident=7, pose="sitting")
    run(r, [(t, dict(people=[mk_person(v3), mk_person(v7)])) for t in steps(0, 2)], col)
    assert sorted(e.subject for e in col.of("behaviour_started")) == ["id:3", "id:7"]
    post = [mk_person(v3)]
    run(r, [(2.0, dict(people=post, present={"id:3"}, renames=[("id:7", "id:3")]))], col)
    en = col.of("behaviour_ended")
    assert [(e.subject, e.data["reason"]) for e in en] == [("id:7", "merged")], [(e.subject, e.data) for e in en]
    run(r, [(t, dict(people=[mk_person(v3)])) for t in steps(2.1, 6)], col)
    assert len(col.of("behaviour_ended")) == 1, col.types()                      # id:3 never stopped
    slot_a, slot_p = r.slots
    assert slot_a.tracker.keys() == ["id:3"] and sorted(slot_p.states.st) == ["id:3"]
    assert slot_p.states.current("id:3") == "standing"                           # the target's own state stays
    assert r.active == {"id:3": {"t_always"}}
    r.close("shutdown", None)
    en = col.of("behaviour_ended")
    assert [(e.subject, e.data["reason"]) for e in en] == [("id:7", "merged"), ("id:3", "shutdown")]
    assert en[1].duration > 5.5                                                  # id:3's own start (0.5)
    # a swap (both ways in one step) exchanges the two keys' episodes and states
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[_Always, Posture])
    run(r, [(t, dict(people=[mk_person(v3), mk_person(v7)])) for t in steps(0, 2)], col)
    run(r, [(2.0, dict(people=[], present={"id:3", "id:7"}, renames=[("id:3", "id:7"), ("id:7", "id:3")]))], col)
    tr = r.slots[0].tracker
    assert tr.get("id:7").who["subject"] == "id:3" and tr.get("id:3").who["subject"] == "id:7"
    assert tr.get("id:7").key == "id:7" and tr.get("id:3").key == "id:3"
    assert r.slots[1].states.current("id:7") == "standing" and r.slots[1].states.current("id:3") == "sitting"
    assert not col.of("behaviour_ended")
    # a merge where only the source has state is a plain move
    tr = EpisodeTracker(0.6, 0.35, 0.0, 1.0)
    tr.update("anon:1", 0.0, 1.0)
    assert tr.merge("anon:1", "id:2") is None and tr.keys() == ["id:2"] and tr.get("id:2").key == "id:2"


def test_needs_leaving_the_vocabulary_ends_episodes():
    class _Pizza(EpisodeBehaviour):
        name = "t_pizza"
        needs = ("pizza box",)
        defaults = dict(min_s=0.0, gap_s=1.0)

        def score(self, p, ctx):
            return 1.0

    class _Vocab:
        version = 1
        names = ["pizza box"]

        def active(self):
            return list(self.names), list(self.names)

    from types import SimpleNamespace
    voc = _Vocab()
    col = Collect()
    r = BehaviourRunner(cfg(), services=SimpleNamespace(vocab=voc), classes=[_Pizza])
    v = mk_view(1, ident=1)
    run(r, [(t, dict(people=[mk_person(v)])) for t in steps(0, 2)], col)
    assert len(col.of("behaviour_started")) == 1
    voc.names, voc.version = [], 2
    r.tick(0.0, True)
    assert r.status() == {"t_pizza": "inactive"}
    en = col.of("behaviour_ended")
    assert len(en) == 1 and en[0].data["reason"] == "inactive" and abs(en[0].duration - 1.9) < 1e-6, col.types()
    assert r.active == {} and not r.slots[0].tracker.keys()
    run(r, [(t, dict(people=[mk_person(v)])) for t in steps(2, 4)], col)
    assert len(col.of("behaviour_ended")) == 1 and len(col.of("behaviour_started")) == 1


def test_published_active_is_never_changed():
    col = Collect()
    r = BehaviourRunner(cfg(), classes=[_Always])
    v = mk_view(1, ident=1)
    prev = None
    snaps = []
    for t in steps(0, 3):
        ctx = mk_ctx(t, [mk_person(v)], col)
        if prev is not None:
            ctx.active = prev.active                                     # what feed.py does
        r.process(ctx)
        snaps.append((ctx.active, {k: set(x) for k, x in ctx.active.items()}))
        prev = ctx
    left = mk_ctx(3.0, [], col, present=set(), left=[("id:1", None)])
    left.active = prev.active
    r.process(left)
    r.on_cut("source", mk_ctx(4.0, [], col))
    for m, copy in snaps:                                               # every published map as it was handed out
        assert {k: set(x) for k, x in m.items()} == copy
    assert snaps[-1][1] == {"id:1": {"t_always"}} and left.active == {}


def test_one_failing_person_does_not_disable_the_plugin():
    class _Picky(EpisodeBehaviour):
        name = "t_picky"
        defaults = dict(min_s=0.5, gap_s=1.0)

        def score(self, p, ctx):
            if p.pkey == "id:1":
                return p.pose[99, 0]                                    # a drop-in that trips over one person
            return 1.0

    col = Collect()
    r = BehaviourRunner(cfg(plugin_max_errors=5), classes=[_Picky])
    people = [mk_person(mk_view(1, ident=1)), mk_person(mk_view(2, ident=2))]
    run(r, [(t, dict(people=people)) for t in steps(0, 5)], col)
    assert r.status() == {"t_picky": "ok"} and not col.of("plugin_disabled"), col.types()
    assert [e.subject for e in col.of("behaviour_started")] == ["id:2"]
    assert r.slots[0].person_errors == 50
    # alone in view, nobody can be evaluated: one budget error per step, disabled as before
    col = Collect()
    r = BehaviourRunner(cfg(plugin_max_errors=5), classes=[_Picky])
    run(r, [(t, dict(people=people[:1])) for t in steps(0, 1)], col)
    assert r.status() == {"t_picky": "disabled"} and len(col.of("plugin_disabled")) == 1


def test_plugin_errors_are_masked():
    @behaviour("wp6_tmp_leak")
    class _Leak(EpisodeBehaviour):
        defaults = dict(min_s=0.5, gap_s=1.0)

        def score(self, p, ctx):
            raise ConnectionError("POST https://hooks.example/x?token=SECRET123 via rtsp://admin:hunter2@10.0.0.5/s")

    @behaviour("wp6_tmp_leak_setup")
    class _LeakSetup(EpisodeBehaviour):
        defaults = dict(min_s=0.5, gap_s=1.0)

        def __init__(self, cfg, p):
            raise RuntimeError("cannot reach rtsp://admin:hunter2@10.0.0.5/s")

    try:
        col = Collect()
        r = BehaviourRunner(cfg(plugin_max_errors=2), classes=[_Leak, _LeakSetup])
        run(r, [(t, dict(people=[mk_person(mk_view(1, ident=1))])) for t in steps(0, 0.5)], col)
        dis = col.of("plugin_disabled")
        assert sorted(e.what for e in dis) == ["wp6_tmp_leak", "wp6_tmp_leak_setup"], col.types()
        rows = [row for row in r.plugins() if row["name"].startswith("wp6_tmp_leak")]
        texts = [e.data["error"] for e in dis] + [row["reason"] for row in rows]
        assert len(texts) == 4
        for s in texts:
            assert "hunter2" not in s and "SECRET123" not in s and "***" in s, s
    finally:
        BEHAVIOURS.unregister("wp6_tmp_leak")
        BEHAVIOURS.unregister("wp6_tmp_leak_setup")


def test_ctx_active_previous_then_current():
    col = Collect()
    seen = []

    class _Peek(EpisodeBehaviour):
        name = "t_peek"
        defaults = dict(min_s=0.0, gap_s=1.0)

        def score(self, p, ctx):
            seen.append(ctx.is_active(p.pkey, "t_always"))
            return 0.0

    r = BehaviourRunner(cfg(), classes=[_Always, _Peek])
    v = mk_view(1, ident=1)
    ctxs = []
    for t in steps(0, 1.0):
        ctx = mk_ctx(t, [mk_person(v)], col)
        r.process(ctx)
        ctxs.append(ctx)
    i_on = next(i for i, c in enumerate(ctxs) if c.is_active("id:1", "t_always"))   # current after the runner
    assert seen[i_on] is False and seen[i_on + 1] is True, (i_on, seen)


def test_raising_plugin_disabled_others_keep_emitting():
    col = Collect()
    r = BehaviourRunner(cfg(plugin_max_errors=5), classes=[_Boom, _Always])
    v = mk_view(1, ident=1)
    run(r, [(t, dict(people=[mk_person(v)])) for t in steps(0, 3)], col)
    dis = col.of("plugin_disabled")
    assert len(dis) == 1 and dis[0].what == "t_boom" and "boom" in dis[0].data["error"], col.types()
    assert r.status() == {"t_boom": "disabled", "t_always": "ok"}
    st = col.of("behaviour_started")
    assert len(st) == 1 and st[0].what == "t_always"
    slot = r.slots[0]
    assert slot.budget.calls == 5                                   # not called after being disabled


def test_budget_decimation_with_fake_timer():
    cost = {"ms": 10.0}
    t = {"v": 0.0}
    calls = {"n": 0}

    def clock():
        t["v"] += cost["ms"] / 2000.0                               # two reads per evaluation = cost ms
        return t["v"]

    class _Slow(EpisodeBehaviour):
        name = "t_slow"
        defaults = dict(min_s=1.0, gap_s=1.0)

        def score(self, p, ctx):
            calls["n"] += 1
            return 0.0

    col = Collect()
    r = BehaviourRunner(cfg(plugin_budget_ms=3.0), classes=[_Slow], clock=clock)
    v = mk_view(1, ident=1)
    run(r, [(x, dict(people=[mk_person(v)])) for x in steps(0, 6)], col)
    slot = r.slots[0]
    assert slot.k == 8 and r.status() == {"t_slow": "decimated"}, (slot.k, slot.ms)
    assert calls["n"] < 20, calls                                    # 60 steps, mostly skipped
    cost["ms"] = 0.1
    run(r, [(x, dict(people=[mk_person(v)])) for x in steps(6, 40)], col)
    assert slot.k == 1 and r.status() == {"t_slow": "ok"}, (slot.k, slot.ms)


def test_needs_missing_makes_plugin_inactive():
    class _Uni(EpisodeBehaviour):
        name = "t_unicorn"
        needs = ("unicorn",)
        defaults = dict(min_s=0.0, gap_s=1.0)

        def score(self, p, ctx):
            raise AssertionError("an inactive plugin must not run")

    class _Vocab:
        version = 1

        def active(self):
            return ["unicorn"], ["unicorn"]

    r = BehaviourRunner(cfg(), classes=[_Uni, PhoneUse])
    assert r.status() == {"t_unicorn": "inactive", "phone_use": "ok"}       # cell phone is always required
    run(r, [(0.0, dict(people=[mk_person(mk_view(1, ident=1))]))], Collect())
    # the services' vocabulary gains the class: active after the next tick
    from types import SimpleNamespace
    svc = SimpleNamespace(vocab=_Vocab())
    r2 = BehaviourRunner(cfg(), services=svc, classes=[_Uni])
    assert r2.status() == {"t_unicorn": "ok"}
    svc.vocab = None
    r2.tick(0.0, True)
    assert r2.status() == {"t_unicorn": "inactive"}


def test_bad_params_reported_not_fatal():
    class _NoMin(EpisodeBehaviour):
        name = "t_nomin"
        defaults = dict(gap_s=1.0)

    class _BadField(EpisodeBehaviour):
        name = "t_badfield"
        params = {"min_s": "no_such_field", "gap_s": "phone_gap_s"}

    col = Collect()
    r = BehaviourRunner(cfg(), classes=[_NoMin, _BadField, _Always])
    assert r.status() == {"t_nomin": "disabled", "t_badfield": "disabled", "t_always": "ok"}
    run(r, [(t, dict(people=[mk_person(mk_view(1, ident=1))])) for t in steps(0, 1)], col)
    assert sorted(e.what for e in col.of("plugin_disabled")) == ["t_badfield", "t_nomin"]
    assert col.of("behaviour_started")


def test_selection_all_minus():
    c = cfg(behaviours="all,-posture,-sitting")                     # "sitting" is unknown: warned and ignored
    names = [s.name for s in BehaviourRunner(c).slots]
    assert "posture" not in names, names
    for n in ("phone_use", "lying_down", "asleep", "holding_object"):
        assert n in names, names
    assert [s.name for s in BehaviourRunner(cfg(behaviours="posture,phone_use")).slots] == ["posture", "phone_use"]
    assert BehaviourRunner(cfg(behaviours="")).slots == []


def test_load_user_plugins_tempdir():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "good_wp6.py").write_text(
            "from faceengine.behaviours import EpisodeBehaviour, behaviour\n"
            "@behaviour('wp6_tmp_good')\n"
            "class Good(EpisodeBehaviour):\n"
            "    defaults = dict(min_s=0.2, gap_s=1.0)\n"
            "    def score(self, p, ctx):\n"
            "        return 1.0\n", encoding="utf-8")
        (Path(d) / "bad_wp6.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
        (Path(d) / "_private.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
        try:
            c = cfg(plugin_dir=d, behaviours="wp6_tmp_good,phone_use")
            r = BehaviourRunner(c)
            assert "wp6_tmp_good" in BEHAVIOURS.names()
            assert len(r.load_errors) == 1 and r.load_errors[0].startswith("bad_wp6.py"), r.load_errors
            assert [s.name for s in r.slots] == ["wp6_tmp_good", "phone_use"]
            col = Collect()
            run(r, [(t, dict(people=[mk_person(mk_view(1, ident=1))])) for t in steps(0, 1)], col)
            assert [e.what for e in col.of("behaviour_started")] == ["wp6_tmp_good"]
            assert [e.what for e in col.of("plugin_disabled")] == ["bad_wp6.py"]
        finally:
            BEHAVIOURS.unregister("wp6_tmp_good")
            sys.modules.pop("fe_user.good_wp6", None)


def test_example_fridge_raid_loads_emits_and_takes_opts():
    errs = load_user_plugins(ROOT / "plugins")
    assert not errs, errs
    assert "fridge_raid" in BEHAVIOURS.names()
    c = cfg(plugin_dir=str(ROOT / "plugins"), behaviours="all", plugin_opts="fridge_raid.min_s=3")
    r = BehaviourRunner(c)
    slot = next(s for s in r.slots if s.name == "fridge_raid")
    assert slot.inst.p.min_s == 3.0 and isinstance(slot.inst.p.min_s, float) and slot.inst.p.after_hour == 23
    assert set(BUILTINS) <= {s.name for s in r.slots}
    col = Collect()
    v = mk_view(1, ident=9)
    fr = [(t, dict(people=[mk_person(v, zones=("fridge1",), zone_kinds=("fridge",))], hour=23))
          for t in steps(0, 4)]
    run(r, fr, col)
    st = [e for e in col.of("behaviour_started") if e.what == "fridge_raid"]
    assert len(st) == 1 and st[0].place == "fridge1" and st[0].subject == "id:9", col.types()
    # at noon nothing
    col2 = Collect()
    r2 = BehaviourRunner(cfg(plugin_dir=str(ROOT / "plugins"), behaviours="fridge_raid"))
    run(r2, [(t, dict(people=[mk_person(v, zone_kinds=("fridge",))], hour=12)) for t in steps(0, 30, 0.5)], col2)
    assert not col2.of("behaviour_started")
    rows = {row["name"]: row for row in r2.plugins()}
    assert rows["fridge_raid"]["enabled"] and not rows["fridge_raid"]["builtin"]
    assert rows["phone_use"]["state"] == "off" and rows["phone_use"]["builtin"]


def test_decorator_registers_and_duplicate_raises():
    @behaviour("wp6_tmp_dec")
    class Dec(EpisodeBehaviour):
        defaults = dict(min_s=1.0, gap_s=1.0)
    try:
        assert Dec.name == "wp6_tmp_dec" and BEHAVIOURS.get("wp6_tmp_dec") is Dec
        try:
            @behaviour("wp6_tmp_dec")
            class Dec2(EpisodeBehaviour):
                pass
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate name must raise")
    finally:
        BEHAVIOURS.unregister("wp6_tmp_dec")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

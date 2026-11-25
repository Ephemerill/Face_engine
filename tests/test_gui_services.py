"""WP9 Qt GUI: ServicesBridge (events / places / proposals / vocabulary / detections / board / plugins), the Bridge
service hooks + credential masking, and an offscreen QML load of every page (no warnings).

CPU only, offscreen Qt platform, temp files for settings / places / vocabulary (data/ is never touched).

    python tests/test_gui_services.py
"""
from __future__ import annotations

import concurrent.futures
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PySide6.QtCore import QObject, Signal  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

from faceengine.config import Config  # noqa: E402
from faceengine.events.bus import EventBus  # noqa: E402
from faceengine.gui import services_bridge as sbm  # noqa: E402
from faceengine.gui.services_bridge import (PlacesImages, ServicesBridge, VocabImages, behaviour_selection,  # noqa: E402
                                            behaviour_spec, device_label, inside_below, unique_name)
from faceengine.scene.landmarks import PlacesStore, to_display  # noqa: E402
from faceengine.scene.types import Landmark, SceneObject, SceneResult  # noqa: E402
from fakes import FakeCam, FakeEngine, mk_res, mk_view, textured  # noqa: E402

APP = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------------------------- doubles
class _Tmp:
    def __enter__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fe_gui_"))
        c = Config()
        c.SETTINGS = self.dir / "settings.json"          # instance attribute: save_setting never touches data/
        c.places_dir = str(self.dir / "places")
        c.vocab_path = str(self.dir / "vocab" / "vocab.json")
        c.events_dir = str(self.dir / "events")
        self.cfg = c
        return self

    def __exit__(self, *a):
        shutil.rmtree(self.dir, ignore_errors=True)


class _Toasts(QObject):
    toast = Signal(str, str)

    def __init__(self):
        super().__init__()
        self.got: list[tuple[str, str]] = []
        self.toast.connect(lambda t, k: self.got.append((t, k)))

    def texts(self) -> list[str]:
        return [t for t, _ in self.got]


class FakeScene:
    def __init__(self):
        self.latest = None
        self.hz_eff = 1.0
        self.state = "ok"
        self.aligner = SimpleNamespace(last={"inliers": 212}, requested=0)
        self.aligner.request = lambda: setattr(self.aligner, "requested", self.aligner.requested + 1)
        self.fut: concurrent.futures.Future | None = None

    def health(self):
        return {"state": self.state, "reason": "", "progress": "", "device": "ov:GPU.0", "classes": 12,
                "hz_eff": self.hz_eff}

    def request_proposals(self):
        self.fut = concurrent.futures.Future()
        return self.fut


class FakeStore:
    def __init__(self):
        self.calls = 0

    def leaderboard(self, metric, day=None, days=1):
        self.calls += 1
        if metric == "phone_minutes":
            return [("id:3", "Alice", 42.0), ("anon", "Unknown", 7.0)]
        return []


class FakeServices:
    def __init__(self, cfg, engine, vocab=True):
        from faceengine.scene.vocab import VocabStore
        self.cfg, self.engine = cfg, engine
        self.bus = EventBus(cfg, "test-run")
        self.bus.start()
        self.places = PlacesStore(cfg)
        self.places.open_scene("cam-0", (640, 360))
        self.vocab = VocabStore(cfg, pe_dir=Path(cfg.vocab_path).parent / "pe") if vocab else None
        self.scene = FakeScene()
        self.rebuilder = SimpleNamespace(status=lambda: {"state": "ready", "text": "", "elapsed_s": 0.0,
                                                         "needs_setup": "", "warning": ""},
                                         optimize=lambda: None)
        self.store = FakeStore()
        self.feed = None
        self.health = SimpleNamespace(snapshot=lambda: {"state": "ok", "camera": {"fps": np.float32(29.6),
                                                                                  "reconnects": 1, "stalls": 0},
                                                        "queues": {"events_dropped": 0}, "reasons": []})
        self.errors: dict = {}
        self.settings: list = []

    def web_url(self):
        return "http://127.0.0.1:8765/"

    def on_setting(self, k, v):
        self.settings.append((k, v))
        return True

    def stop(self):
        self.bus.stop()
        self.places.close()


def _wait(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def _rig(t, mirror=False, vocab=True):
    cam = FakeCam(mirror=mirror, wh=(640, 360))
    eng = FakeEngine(cam)
    eng.publish(mk_res(1.0, [mk_view(1, ident=3)], wh=(640, 360), frame=textured(1, (640, 360))))
    svc = FakeServices(t.cfg, eng, vocab=vocab)
    br = _Toasts()
    br.cfg, br.engine, br.gallery, br.services = t.cfg, eng, SimpleNamespace(avatar=lambda i: 77), svc
    sb = ServicesBridge(br, inline=True, timer=False)
    return sb, br, svc, eng


# ---------------------------------------------------------------------------------------------- pure helpers
def test_helpers():
    assert device_label("ov:GPU.0") == "iGPU" and device_label("trt:0") == "RTX · TensorRT"
    assert device_label("ov:NPU") == "NPU" and device_label("ort:cpu") == "CPU" and device_label("") == ""
    names = ["phone_use", "posture", "asleep"]
    assert behaviour_selection("all", names) == set(names)
    assert behaviour_selection("all,-posture", names) == {"phone_use", "asleep"}
    assert behaviour_selection("asleep,nosuch", names) == {"asleep"}
    assert behaviour_spec({"phone_use", "asleep"}, names) == "all,-posture"
    assert behaviour_spec(set(names), names) == "all" and behaviour_spec(set(), names) == "none"
    assert behaviour_selection(behaviour_spec({"asleep"}, names), names) == {"asleep"}
    assert inside_below([[0.2, 0.6], [0.8, 0.6]]) == "right"          # p0 -> p1 to the right: below is right
    assert inside_below([[0.8, 0.6], [0.2, 0.6]]) == "left"
    assert unique_name("Zone", ["zone", "Zone 2"]) == "Zone 3" and unique_name("Door", ["Zone"]) == "Door"
    from faceengine.events.model import Event, render_title
    assert sbm.event_title(Event("behaviour_ended", name="Alice", what="phone_use", duration=125.0),
                           render_title) == "Alice stopped phone use after 125 s"
    assert sbm.event_title(Event("scene_detector_state", data={"state": "ok", "reason": ""}),
                           render_title) == "Object detector ok"


# ---------------------------------------------------------------------------------------------- events
def test_events_feed_filter_cap_and_toasts():
    with _Tmp() as t:
        sb, br, svc, _ = _rig(t)
        try:
            sb.tick()                                          # subscribes
            svc.bus.emit("person_entered_view", name="Alice", subject="id:3", identity=3)
            svc.bus.emit("door_crossed", name="Alice", place_name="Front door", direction="in")
            svc.bus.emit("source_stalled", name="Camera 0", level="warn")
            svc.bus.emit("identity_note", data={"text": "dbg"}, level="debug")
            assert _wait(lambda: svc.bus.seq >= 4 and len(sb._sub) >= 3)
            sb.tick()
            rows = sb.eventsModel.items()
            assert [r["type"] for r in rows] == ["person_entered_view", "door_crossed", "source_stalled"], rows
            assert rows[0]["title"] == "Alice came into view" and rows[0]["group"] == "people"
            assert rows[1]["group"] == "places" and rows[1]["icon"] == "door" and rows[2]["group"] == "system"
            assert rows[0]["ident"] == 3 and rows[0]["time"] == "just now"
            assert "Camera Camera 0 stalled" in br.texts()       # warn -> toast
            sb.setEventFilter("places")
            assert [r["type"] for r in sb.eventsModel.items()] == ["door_crossed"]
            sb.setEventFilter("all")
            assert sb.eventsModel.count == 3
            # cap + toast rate limit (one per 3 s)
            n_toasts = len(br.got)
            for i in range(250):
                svc.bus.emit("pipeline_recovered", duration=float(i), level="notice")
            assert _wait(lambda: svc.bus.seq >= 254)
            assert _wait(lambda: len(sb._sub) >= 250)
            sb.tick()
            assert sb.eventsModel.count == sbm.EVENTS_MAX
            assert len(br.got) - n_toasts <= 1
            keys = [r["key"] for r in sb.eventsModel.items()]
            assert keys == sorted(keys)                          # append-only, oldest first (BottomToTop view)
        finally:
            sb.shutdown()
            svc.stop()


def test_toast_notifier():
    from faceengine.events.notify import Message
    from faceengine.events.model import Event
    from faceengine.plugins import NOTIFIERS
    with _Tmp() as t:
        sb, br, svc, _ = _rig(t)
        try:
            assert "toast" in NOTIFIERS and NOTIFIERS.get("toast").bypass_dry_run
            n = NOTIFIERS.get("toast")(t.cfg, "toast", {})
            n.send(Message(rule="fridge", title="Fridge raid!", text="Alice at the fridge", event=Event("rule_fired")))
            sb.tick()
            assert "Fridge raid!" in br.texts()
        finally:
            sb.shutdown()
            svc.stop()


# ---------------------------------------------------------------------------------------------- places
def test_places_edit_on_mirrored_still():
    with _Tmp() as t:
        sb, br, svc, eng = _rig(t, mirror=True)
        try:
            sb.tick()
            sb.captureStill()
            assert sb.state["hasStill"] and sb.state["stillW"] == 640
            img = PlacesImages(sb).requestImage("still?v=1", None, None)
            assert img.width() == 640 and img.height() == 360
            sb.addPlace("zone")
            sb.addPlace("door")
            sb.tick()
            rows = {r["name"]: r for r in sb.placesModel.items()}
            assert set(rows) == {"Zone", "Door"}, rows
            z = rows["Zone"]
            assert np.allclose(z["spoly"], sbm.DEFAULT_QUAD, atol=1e-4)    # drawn where it was put on the still
            assert np.allclose(z["poly"], z["spoly"], atol=1e-4)           # live == still (same H)
            d = rows["Door"]
            assert len(d["sline"]) == 2 and d["crossing"] and d["sinside"] == "right"   # room side below on screen
            # stored in reference space: unmirrored
            lm = svc.places.get(z["key"])
            assert abs(float(lm.poly[0][0]) - (1 - 0.38)) < 1e-4
            # edit through the still: the store gets the inverse, the model shows the new points
            new = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]
            sb.setPoints(z["key"], new)
            sb.tick()
            z2 = {r["name"]: r for r in sb.placesModel.items()}["Zone"]
            assert np.allclose(z2["spoly"], new, atol=1e-4) and np.allclose(z2["poly"], new, atol=1e-4)
            # the view moves (realign): live outline follows H, the still outline does not
            H = np.array([[1, 0, 0.05], [0, 1, 0.0], [0, 0, 1]], np.float64)
            svc.places.set_alignment(H, "moved", 50)
            sb.tick()
            z3 = {r["name"]: r for r in sb.placesModel.items()}["Zone"]
            assert np.allclose(z3["spoly"], new, atol=1e-4)
            assert not np.allclose(z3["poly"], new, atol=1e-3)
            exp = to_display(svc.places.get(z["key"]).poly, H, True)
            assert np.allclose(z3["poly"], exp, atol=1e-4)
            assert sb.state["align"]["status"] == "unaligned"      # no reference view yet
            assert sb.state["align"]["text"] == "Set a reference view"
            # editing on the old still keeps mapping through the still's own H
            sb.setPoints(z["key"], [[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4]])
            sb.tick()
            z4 = {r["name"]: r for r in sb.placesModel.items()}["Zone"]
            assert np.allclose(z4["spoly"], [[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4]], atol=1e-4)
            # rename / kind / flip / delete
            sb.renamePlace(z["key"], "Kitchen")
            sb.flipDoor(d["key"])
            sb.tick()
            rows = {r["name"]: r for r in sb.placesModel.items()}
            assert "Kitchen" in rows and rows["Door"]["sinside"] == "left"
            sb.renamePlace(rows["Kitchen"]["key"], "Door")       # duplicate name -> user-facing toast
            sb.tick()
            assert any("already a place" in x for x in br.texts())
            sb.deletePlace(rows["Door"]["key"])
            sb.tick()
            assert [r["name"] for r in sb.placesModel.items()] == ["Kitchen"]
            # reference from the still: H is baked, the still now edits at identity
            sb.setReference()
            sb.tick()
            assert svc.places.reference() is not None and np.allclose(svc.places.H(), np.eye(3))
            assert np.allclose(sb._still.H, np.eye(3))
            sb.realignNow()
            assert svc.scene.aligner.requested == 1
        finally:
            sb.shutdown()
            svc.stop()


def test_proposals_confirm_and_dismiss():
    with _Tmp() as t:
        sb, br, svc, _ = _rig(t)
        try:
            sb.tick()
            sb.proposePlaces()                                  # captures a still too
            assert sb.state["proposing"] and sb._still is not None
            quad = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.6], [0.1, 0.6]], np.float32)
            lms = [Landmark(id="proposal_1", name="Door", kind="door", poly=quad, cls="door", conf=0.81,
                            confirmed=False, line=quad[[3, 2]], inside="right"),
                   Landmark(id="proposal_2", name="Bed", kind="bed", poly=quad + 0.3, cls="bed", conf=0.6,
                            confirmed=False)]
            svc.scene.fut.set_result(lms)
            sb.tick()
            props = sb.proposalsModel.items()
            assert [p["kind"] for p in props] == ["door", "bed"] and props[0]["kindIndex"] == 0
            assert np.allclose(props[0]["poly"], quad, atol=1e-4)
            assert not sb.state["proposing"]
            sb.confirmProposal(props[0]["key"], "Front door", "door")
            sb.dismissProposal(props[1]["key"])
            sb.tick()
            assert sb.proposalsModel.count == 0
            assert [r["name"] for r in sb.placesModel.items()] == ["Front door"]
            assert any("Added Front door" in x for x in br.texts())
            # a failing request is a toast, never an exception
            sb.proposePlaces()
            svc.scene.fut.set_exception(RuntimeError("object detection is off"))
            sb.tick()
            assert any("Can't look for places" in x for x in br.texts())
        finally:
            sb.shutdown()
            svc.stop()


def test_proposal_door_line_edit_flip_and_follow():
    """A suggested door's threshold can be dragged and flipped before Confirm, and follows a reshaped outline
    (bottom edge) until it is dragged by hand."""
    for mirror in (False, True):
        with _Tmp() as t:
            sb, br, svc, _ = _rig(t, mirror=mirror)
            try:
                sb.tick()
                sb.proposePlaces()
                quad = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.6], [0.1, 0.6]], np.float32)   # reference
                svc.scene.fut.set_result([Landmark(id="proposal_1", name="Door", kind="door", poly=quad, cls="door",
                                                   conf=0.8, confirmed=False, line=quad[[3, 2]], inside="right")])
                sb.tick()
                p = sb.proposalsModel.items()[0]
                key = p["key"]
                assert p["inside"] == inside_below(p["line"]), (mirror, p)       # room side below on screen
                # reshape: the line follows the new bottom edge, inside stays below
                new = [[0.5, 0.2], [0.7, 0.2], [0.72, 0.8], [0.48, 0.8]]
                sb.setProposalPoints(key, new)
                p = sb.proposalsModel.items()[0]
                assert sorted(map(tuple, np.round(p["line"], 4))) == [(0.48, 0.8), (0.72, 0.8)], p["line"]
                assert p["inside"] == inside_below(p["line"])
                # flip, then reshape again: the flip is kept
                sb.flipProposal(key)
                p = sb.proposalsModel.items()[0]
                assert p["inside"] != inside_below(p["line"])
                sb.setProposalPoints(key, [[0.5, 0.2], [0.7, 0.2], [0.7, 0.7], [0.5, 0.7]])
                p = sb.proposalsModel.items()[0]
                assert np.allclose(sorted(p["line"]), [[0.5, 0.7], [0.7, 0.7]], atol=1e-4)
                assert p["inside"] != inside_below(p["line"])
                # drag the threshold by hand: kept, and a later reshape no longer moves it
                hand = [[0.52, 0.66], [0.69, 0.68]]
                sb.setProposalLine(key, hand)
                sb.setProposalPoints(key, [[0.5, 0.2], [0.7, 0.2], [0.7, 0.75], [0.5, 0.75]])
                p = sb.proposalsModel.items()[0]
                assert np.allclose(p["line"], hand, atol=1e-4), p["line"]
                shown_inside = p["inside"]
                sb.setProposalLine(key, [[0.5]])                           # unusable: a toast, nothing changes
                assert np.allclose(sb.proposalsModel.items()[0]["line"], hand, atol=1e-4)
                sb.confirmProposal(key, "Front door", "door")
                sb.tick()
                row = sb.placesModel.items()[0]
                assert np.allclose(row["sline"], hand, atol=1e-4) and row["sinside"] == shown_inside, row
                assert key not in sb._prop_line_set
            finally:
                sb.shutdown()
                svc.stop()


# ---------------------------------------------------------------------------------------------- threaded paths
def _threaded_rig(t):
    sb, br, svc, eng = _rig(t)
    sb.shutdown()                                              # drop the inline bridge; build the real one
    sb = ServicesBridge(br, inline=False, timer=False)
    return sb, br, svc, eng


def test_threaded_writes_run_one_at_a_time_in_order():
    with _Tmp() as t:
        sb, br, svc, _ = _threaded_rig(t)
        try:
            assert sb._pool is not None
            running, peak, done = [0], [0], []

            def slow(tag):
                def run():
                    running[0] += 1
                    peak[0] = max(peak[0], running[0])
                    time.sleep(0.15)
                    done.append(tag)
                    running[0] -= 1
                    return tag
                return run

            def bad():
                running[0] += 1
                peak[0] = max(peak[0], running[0])
                running[0] -= 1
                done.append("bad")
                raise ValueError("That name is taken")

            def broken():
                done.append("broken")
                raise RuntimeError("disk on fire")

            sb._submit("first", slow("a"), ok=lambda r: f"did {r}")
            sb._submit("second", bad)
            sb._submit("third", broken)
            sb._submit("fourth", slow("b"), ok="did b")
            assert done == [] or done == ["a"]                    # the UI thread did not wait
            assert _wait(lambda: len(done) == 4, 3.0), done
            assert done == ["a", "bad", "broken", "b"] and peak[0] == 1
            assert _wait(lambda: len(sb._results) == 4)
            sb.tick()                                             # results come back as toasts on the UI thread
            assert br.got[-4:] == [("did a", "success"), ("That name is taken", "info"),
                                   ("Couldn't third (see the log)", "info"), ("did b", "success")], br.got
            # a real slot through the pool: a store write that fails is a toast
            sb.addPlace("zone")
            sb.addPlace("zone")
            assert _wait(lambda: len(svc.places.landmarks()) == 2)
            sb.renamePlace(svc.places.landmarks()[1].id, svc.places.landmarks()[0].name)
            assert _wait(lambda: any("already a place" in x for _, x in list(sb._results)), 3.0), list(sb._results)
            sb.tick()
            assert any("already a place" in x for x in br.texts())
            sb.tick()
            assert sb.placesModel.count == 2
        finally:
            sb.shutdown()
            svc.stop()
        sb._submit("after shutdown", lambda: None)                # never raises


def test_threaded_leaderboard_hand_off():
    with _Tmp() as t:
        sb, br, svc, _ = _threaded_rig(t)
        try:
            gate = concurrent.futures.Future()
            orig = svc.store.leaderboard

            def slow_board(metric, day=None, days=1):
                gate.result(timeout=3.0)
                return orig(metric, day, days)
            svc.store.leaderboard = slow_board
            sb.tick()
            assert sb._board_busy and not sb.board["ready"]       # running on svc-board, the tick did not block
            sb.tick()
            assert svc.store.calls == 0                           # no second request while one is running
            gate.set_result(True)
            assert _wait(lambda: not sb._board_busy and sb._board_pending is not None, 3.0)
            seen = []
            sb.boardChanged.connect(lambda: seen.append(1))
            sb.tick()                                             # the UI thread applies the result
            assert sb._board_pending is None and seen
            b = sb.board
            assert b["ready"] and b["phone_minutes"][0]["name"] == "Alice" and b["couch_hours"] == []
            # a failing store still clears busy and leaves an empty (ready) board
            svc.store.leaderboard = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db locked"))
            sb._board_t = -1e18
            sb.tick()
            assert _wait(lambda: not sb._board_busy, 3.0)
            sb.tick()
            assert sb.board["ready"] and sb.board["phone_minutes"] == []
        finally:
            sb.shutdown()
            svc.stop()


# ---------------------------------------------------------------------------------------------- vocabulary
def test_vocab_models_and_slots():
    with _Tmp() as t:
        sb, br, svc, _ = _rig(t)
        try:
            sb.tick()
            common = sb.vocabCommonModel.items()
            assert common and all(r["kind"] == "builtin" for r in common)
            on = [r["enabled"] for r in common]
            assert on == sorted(on, reverse=True), on              # enabled ones first
            assert sb.vocabState["commonOn"] == sum(on)
            req = next(r for r in common if r["required"])
            assert req["reason"].startswith("used by")
            # a required class can't be switched off: user-facing toast
            sb.setVocabEnabled(req["key"], False)
            sb.tick()
            assert any("stays on" in x for x in br.texts())
            off = next(r for r in common if not r["enabled"])
            sb.setVocabEnabled(off["key"], True)
            sb.tick()
            row = next(r for r in sb.vocabCommonModel.items() if r["key"] == off["key"])
            assert row["enabled"] and row["order"] == off["order"]  # no jump under the click
            sb.resortVocab()
            assert sb.vocabState["commonOn"] == sum(on) + 1
            assert next(r for r in sb.vocabCommonModel.items() if r["key"] == off["key"])["order"] < sum(on) + 1
            # custom words
            sb.addVocabText("pizza box")
            sb.tick()
            words = sb.vocabWordsModel.items()
            assert [w["name"] for w in words] == ["pizza box"] and words[0]["stateKind"] == "pending"
            sb.setVocabEvents(words[0]["key"], False)
            sb.tick()
            assert sb.vocabWordsModel.items()[0]["events"] is False
            # visual prompt on the still
            sb.addVisualPrompt("Sam's mug", 0.2, 0.2, 0.05, 0.05)    # needs a still first
            sb.tick()
            assert any("Capture the view first" in x for x in br.texts())
            sb.captureStill()
            sb.addVisualPrompt("Sam's mug", 0.4, 0.5, 0.2, 0.2)       # reversed corners are normalised
            sb.addVisualPrompt("tiny", 0.5, 0.5, 0.51, 0.51)          # < 16 px: refused with a toast
            sb.tick()
            objs = sb.vocabObjectsModel.items()
            assert [o["name"] for o in objs] == ["Sam's mug"] and objs[0]["examples"] == 1
            assert any("bigger box" in x for x in br.texts())
            sb.addVisualPrompt("Sam's mug", 0.1, 0.1, 0.4, 0.4)       # same name: a second example
            sb.tick()
            assert sb.vocabObjectsModel.items()[0]["examples"] == 2
            assert sb.visualNames("sa") == ["Sam's mug"] and sb.visualNames("x") == []
            img = VocabImages(sb).requestImage(objs[0]["key"] + "?v=2", None, None)
            assert img.width() == 88 and not img.isNull()
            sb.removeVocab(objs[0]["key"])
            sb.removeVocab(words[0]["key"])
            sb.tick()
            assert sb.vocabObjectsModel.count == 0 and sb.vocabWordsModel.count == 0
            assert sb.vocabState["state"] == "ok" and "iGPU" in sb.vocabState["label"]
        finally:
            sb.shutdown()
            svc.stop()


def test_vocab_state_labels():
    with _Tmp() as t:
        sb, br, svc, _ = _rig(t)
        try:
            svc.rebuilder.status = lambda: {"state": "exporting", "text": "Building the detector", "elapsed_s": 20.4,
                                            "needs_setup": "", "warning": ""}
            sb.tick()
            assert sb.vocabState["busy"] and sb.vocabState["label"] == "Updating… 20 s"
            svc.rebuilder.status = lambda: {"state": "ready", "text": "", "elapsed_s": 0, "warning": "",
                                            "needs_setup": "uv pip install --python x clip"}
            svc.scene.state = "missing"
            svc.scene.health = lambda: {"state": "missing", "reason": "no export yet: run python setup_models.py",
                                        "device": "", "classes": 0, "hz_eff": 0.0}
            sb.tick()
            assert sb.vocabState["state"] == "setup" and sb.vocabState["command"] == "python setup_models.py"
            svc.scene = None
            sb.tick()
            assert sb.vocabState["state"] == "off" and sb.state["scene"]["state"] == "off"
        finally:
            sb.shutdown()
            svc.stop()


# ---------------------------------------------------------------------------------------------- detections
def test_scene_objects_and_staleness():
    with _Tmp() as t:
        sb, br, svc, eng = _rig(t)
        try:
            objs = (SceneObject("cup", 0.82, [0.1, 0.2, 0.2, 0.3]), SceneObject("cup", 0.5, [0.5, 0.5, 0.6, 0.6]),
                    SceneObject("door", 0.9, [-0.05, 0.0, 0.3, 1.02]))
            svc.scene.latest = SceneResult(id(eng.camera), 1, 1.0, time.time(), (640, 360), objs, 12.0)
            sb.tick()
            rows = sb.objectsModel.items()
            assert [r["key"] for r in rows] == ["cup#0", "cup#1", "door#0"]
            assert rows[2]["x1"] == 0.0 and rows[2]["y2"] == 1.0          # clamped to the picture
            assert rows[0]["kind"] == "builtin" and rows[0]["conf"] == 0.82
            # another camera's result, or an old one, is not drawn
            svc.scene.latest = SceneResult(12345, 2, 2.0, time.time(), (640, 360), objs, 12.0)
            sb.tick()
            assert sb.objectsModel.count == 0
            svc.scene.latest = SceneResult(id(eng.camera), 3, 3.0, time.time() - 60, (640, 360), objs, 12.0)
            sb.tick()
            assert sb.objectsModel.count == 0
        finally:
            sb.shutdown()
            svc.stop()


def test_still_detections_match_the_still_and_source_switch_drops_it():
    with _Tmp() as t:
        sb, br, svc, eng = _rig(t)
        try:
            # the scene analysed an older frame: the still is frozen on THAT frame, with its detections
            analysed = mk_res(0.5, [], wh=(640, 360), frame=textured(7, (640, 360)))
            analysed.src = eng.camera
            objs = (SceneObject("cup", 0.8, [0.1, 0.2, 0.2, 0.3]),)
            lat = SceneResult(id(eng.camera), int(analysed.idx), 0.5, time.time(), (640, 360), objs, 12.0)
            svc.scene.latest_pair = lambda: (lat, analysed)
            sb.captureStill()
            assert np.array_equal(sb._still.frame, analysed.frame)
            assert [r["key"] for r in sb.stillObjectsModel.items()] == ["cup#0"]
            # an old pass (or none): the newest frame, and no detections drawn on it
            lat_old = SceneResult(id(eng.camera), int(analysed.idx), 0.5, time.time() - 60, (640, 360), objs, 12.0)
            svc.scene.latest_pair = lambda: (lat_old, analysed)
            sb.captureStill()
            assert np.array_equal(sb._still.frame, eng.result.frame) and sb.stillObjectsModel.count == 0
            sb.refreshStill(120)                                          # fresh: kept
            v = sb.state["stillVersion"]
            sb.refreshStill(120)
            assert sb.state["stillVersion"] == v
            sb._still.wall -= 600                                         # re-opened after a long gap: recaptured
            sb.refreshStill(120)
            sb.tick()
            assert sb.state["stillVersion"] == v + 1
            # a source switch drops the previous camera's still
            eng.switch(FakeCam(wh=(640, 360)))
            sb.tick()
            assert sb._still is None and sb.state["hasStill"] is False
        finally:
            sb.shutdown()
            svc.stop()


def test_live_objects_page_freeze_newest_and_release():
    """The Objects page is live: a press freezes exactly the on-screen (newest) frame, not the detector's older one,
    and Track / Cancel release it so the page goes back to live."""
    with _Tmp() as t:
        sb, br, svc, eng = _rig(t)
        try:
            analysed = mk_res(0.5, [], wh=(640, 360), frame=textured(7, (640, 360)))
            analysed.src = eng.camera
            objs = (SceneObject("cup", 0.8, [0.1, 0.2, 0.2, 0.3]),)
            lat = SceneResult(id(eng.camera), int(analysed.idx), 0.5, time.time(), (640, 360), objs, 12.0)
            svc.scene.latest_pair = lambda: (lat, analysed)
            sb.freezeStill(False)                                         # drag on empty space: what is on screen
            assert np.array_equal(sb._still.frame, eng.result.frame) and sb.stillObjectsModel.count == 0
            box_still = sb._still
            sb.addVisualPrompt("Sam's mug", 0.1, 0.1, 0.4, 0.5)
            sb.releaseStill()                                             # back to live right after Track
            assert sb._still is None and sb.state["hasStill"] is False
            assert box_still.frame is not None                            # the prompt keeps its own frame
            sb.freezeStill(True)                                          # press on a detection: its own frame
            assert np.array_equal(sb._still.frame, analysed.frame)
            assert [r["key"] for r in sb.stillObjectsModel.items()] == ["cup#0"]
            sb.releaseStill()
            assert sb.stillObjectsModel.count == 0
            sb.releaseStill()                                             # idempotent
        finally:
            sb.shutdown()
            svc.stop()


def test_extra_video_sinks_get_the_same_frame():
    from faceengine.gui.bridge import Bridge

    class Sink:
        def __init__(self, dead=False):
            self.frames, self.dead = [], dead

        def setVideoFrame(self, vf):
            if self.dead:
                raise RuntimeError("Internal C++ object already deleted.")
            self.frames.append(vf)

    b = Bridge.__new__(Bridge)
    b._sink, b._extra_sinks, b._vp = None, [], (640, 360)
    live, objects, gone = Sink(), Sink(), Sink(dead=True)
    b.setVideoSink(live)
    b.addVideoSink(objects)
    b.addVideoSink(objects)                                               # no duplicates
    b.addVideoSink(live)                                                  # the main sink is never doubled
    b.addVideoSink(gone)
    frame = textured(3, (64, 36))
    b._push_frame(frame)
    b._push_frame(frame)
    assert len(live.frames) == 2 and len(objects.frames) == 2
    assert live.frames[0] is objects.frames[0]                            # one conversion, shared
    assert gone not in b._extra_sinks                                     # a destroyed view is dropped
    b.removeVideoSink(objects)
    b._push_frame(frame)
    assert len(objects.frames) == 2 and len(live.frames) == 3


def test_vocab_conf_slot_and_no_rebuilder_state():
    with _Tmp() as t:
        sb, br, svc, _ = _rig(t)
        try:
            svc.rebuilder = None                                          # object detection off at start-up
            sb.addVocabText("pizza box")
            sb.tick()
            w = sb.vocabWordsModel.items()[0]
            assert w["stateKind"] == "off" and "Turn on object detection" in w["stateText"], w
            assert any("turn on object detection" in x for x in br.texts())
            sb.setVocabConf(w["key"], 0.5)
            sb.tick()
            assert sb.vocabWordsModel.items()[0]["conf"] == 0.5
            assert svc.vocab.conf_for("pizza box") == 0.5
            sb.setVocabConf(w["key"], 0.0)                                # back to the global setting
            sb.tick()
            assert sb.vocabWordsModel.items()[0]["conf"] == 0.0 and svc.vocab.conf_for("pizza box") is None
            sb.setVocabConf(w["key"], 1.5)                                # out of range: a toast, unchanged
            sb.tick()
            assert any("between 0.01 and 0.99" in x for x in br.texts())
        finally:
            sb.shutdown()
            svc.stop()


# ---------------------------------------------------------------------------------------------- board / plugins
def test_board_state_health_and_plugins():
    import faceengine.behaviours  # noqa: F401  (registers the built-ins)
    from faceengine.plugins import BEHAVIOURS
    with _Tmp() as t:
        sb, br, svc, _ = _rig(t)
        try:
            sb.tick()
            b = sb.board
            assert b["ready"] and b["phone_minutes"][0] == {"name": "Alice", "value": 42.0, "text": "42 min",
                                                            "ident": 3, "avatar": 77}
            assert b["phone_minutes"][1]["ident"] == 0 and b["couch_hours"] == []
            calls = svc.store.calls
            sb.tick()
            assert svc.store.calls == calls                     # every 30 s, not every tick
            assert sb.health["camera"]["fps"] > 29 and isinstance(sb.health["camera"]["fps"], float)
            st = sb.state
            assert st["ready"] and st["webUrl"].startswith("http://127.0.0.1") and st["scene"]["deviceLabel"] == "iGPU"
            assert st["align"]["text"]
            names = BEHAVIOURS.names()
            assert names and [p["name"] for p in sb.plugins] == names
            first = names[0]
            sb.setPluginEnabled(first, False)
            assert t.cfg.behaviours == f"all,-{first}"
            saved = (t.dir / "settings.json").read_text()
            assert f"-{first}" in saved
            row = next(p for p in sb.plugins if p["name"] == first)
            assert row["enabled"] is False
            sb.setPluginEnabled(first, True)
            assert t.cfg.behaviours == "all"
        finally:
            sb.shutdown()
            svc.stop()


def test_no_services_defaults():
    br = _Toasts()
    br.cfg, br.engine, br.services = Config(), None, None
    sb = ServicesBridge(br, inline=True, timer=False)
    sb.tick()
    assert sb.state["ready"] is False and sb.state["scene"]["state"] == "off" and sb.board["phone_minutes"] == []
    assert sb.vocabState["label"] and sb.events.count == 0 and sb.webUrl() == ""
    sb.captureStill()                                           # no engine: a toast, never an exception
    sb.addPlace("zone")
    sb.setVocabEnabled("door", True)
    assert any("No camera picture" in x for x in br.texts()) and any("Places aren't available" in x for x in br.texts())
    img = PlacesImages(sb).requestImage("still", None, None)
    assert not img.isNull()
    sb.shutdown()


# ---------------------------------------------------------------------------------------------- Bridge (§4.5)
def _bridge(t):
    from faceengine.gui.bridge import Bridge
    b = Bridge(t.cfg)
    b.timer.stop()
    b.slow.stop()
    got = []
    b.toast.connect(lambda txt, k: got.append(txt))
    return b, got


def test_bridge_masks_and_never_saves_passwords():
    with _Tmp() as t:
        t.cfg.source = "rtsp://admin:s3cret@10.0.0.5:554/live"
        b, got = _bridge(t)
        try:
            s = b.settings
            assert "s3cret" not in s["source"] and "***" in s["source"]
            for k in ("show_zones", "show_objects", "http_enable", "scene_enable", "events_enable", "notify_dry_run"):
                assert k in s, k
            switched = []
            b.engine = SimpleNamespace(switch_source=lambda src: switched.append(src) or None, stop=lambda: None,
                                       camera=SimpleNamespace(name="10.0.0.5", source="", is_file=False))
            b.setCamera(s["source"])                              # the masked prefill resubmitted
            assert _wait(lambda: switched, 2.0) and switched[0] == t.cfg.source
            assert _wait(lambda: getattr(b, "_switch_result", None) is not None)
            b._update_video = lambda force=False: None
            b.refreshCameras = lambda: None
            b._poll_switch()
            assert not (t.dir / "settings.json").exists()          # the literal password is never written
            assert any("password not saved" in x for x in got)
            b.setCamera("rtsp://***@10.9.9.9/other")              # masked, but not one we know
            assert any("Type the stream password again" in x for x in got)
            # a placeholder URL is saved
            b._switching = False
            b.setCamera("rtsp://${CAM_USER}:${CAM_PASS}@10.0.0.5/live")
            assert _wait(lambda: len(switched) == 2)
            assert _wait(lambda: getattr(b, "_switch_result", None) is not None)
            b._poll_switch()
            assert "${CAM_PASS}" in (t.dir / "settings.json").read_text()
        finally:
            b.shutdown()


def test_bridge_services_attach_failure_and_setting_forward():
    import faceengine.service.runtime as rt
    with _Tmp() as t:
        b, got = _bridge(t)
        orig = rt.attach_services
        try:
            def boom(*a, **k):
                raise RuntimeError("simulated services failure")
            rt.attach_services = boom
            b._attach_services(SimpleNamespace())                  # never raises; the app runs without them
            assert b.services is None
            calls = []
            rt.attach_services = lambda eng, cfg, mode: SimpleNamespace(
                on_setting=lambda k, v: calls.append((k, v)) or k != "http_enable",
                errors={"http": "port 8765 in use"}, stop=lambda: calls.append(("stop", None)))
            b._attach_services(SimpleNamespace())
            assert b.services is not None
            b.setSetting("show_zones", False)
            b.setSetting("http_enable", True)
            assert ("show_zones", False) in calls and ("http_enable", True) in calls
            assert any("Web viewer couldn't start" in x for x in got)
            b.shutdown()
            assert ("stop", None) in calls
        finally:
            rt.attach_services = orig


# ---------------------------------------------------------------------------------------------- QML
def test_qml_pages_load_without_warnings():
    from PySide6.QtCore import QCoreApplication, QEventLoop
    from PySide6.QtQml import QQmlApplicationEngine
    from faceengine.gui.bridge import Bridge, FaceImages
    with _Tmp() as t:
        b = Bridge(t.cfg)
        b.timer.stop()
        b.slow.stop()
        cam = FakeCam(wh=(640, 360))
        eng = FakeEngine(cam)
        eng.publish(mk_res(1.0, [], wh=(640, 360), frame=textured(2, (640, 360))))
        svc_rt = FakeServices(t.cfg, eng)
        sb = ServicesBridge(b, timer=False, inline=True)
        warnings: list[str] = []
        qe = QQmlApplicationEngine()
        qe.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
        qe.addImageProvider("faces", FaceImages(b))
        qe.addImageProvider("places", PlacesImages(sb))
        qe.addImageProvider("vocab", VocabImages(sb))
        qe.rootContext().setContextProperty("backend", b)
        qe.rootContext().setContextProperty("svc", sb)
        qe.load(str(ROOT / "faceengine" / "gui" / "qml" / "Main.qml"))
        try:
            assert qe.rootObjects(), warnings
            win = qe.rootObjects()[0]

            def pump(ms=150):
                end = time.time() + ms / 1000
                while time.time() < end:
                    QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
                    time.sleep(0.01)
            for page in (0, 1, 2, 3, 4, 5, 99):
                win.setProperty("page", page)
                pump()
            # now with services: places, proposals, events, vocabulary, detections
            b.engine, b.services = eng, svc_rt
            sb.tick()
            sb.captureStill()
            sb.addPlace("zone")
            sb.addPlace("door")
            sb.addVocabText("pizza box")
            sb.addVisualPrompt("Sam's mug", 0.2, 0.2, 0.5, 0.6)
            svc_rt.scene.latest = SceneResult(id(cam), 1, 1.0, time.time(), (640, 360),
                                              (SceneObject("cup", 0.8, [0.1, 0.1, 0.3, 0.3]),), 10.0)
            sb.proposePlaces()
            quad = np.array([[0.6, 0.1], [0.8, 0.1], [0.8, 0.5], [0.6, 0.5]], np.float32)
            svc_rt.scene.fut.set_result([Landmark(id="proposal_1", name="Fridge", kind="fridge", poly=quad,
                                                  cls="refrigerator", conf=0.7, confirmed=False)])
            svc_rt.bus.emit("person_entered_view", name="Alice", identity=3, subject="id:3")
            svc_rt.bus.emit("zone_entered", name="Alice", place_name="Zone", place_kind="zone")
            _wait(lambda: svc_rt.bus.seq >= 2 and len(sb._sub) >= 2)
            sb.tick()
            assert sb.places.count == 2 and sb.proposals.count == 1 and sb.events.count >= 2
            for page in (0, 3, 4, 5, 99, 0):
                win.setProperty("page", page)
                pump(250)
            sb.setEventFilter("places")
            pump()
            bad = [w for w in warnings if "faceengine/gui/qml" in w.replace("\\", "/") or "qml" in w.lower()]
            assert not bad, "\n".join(bad)
        finally:
            for o in qe.rootObjects():
                o.setProperty("visible", False)
            sb.shutdown()
            svc_rt.stop()
            del qe


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

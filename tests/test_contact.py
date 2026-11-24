"""Close-contact scenarios (hugs, track breaks, mis-attached faces) with synthetic embeddings.

    python tests/test_contact.py     (or python -m pytest tests -q)

Each test checks every frame: a known person must never be shown as Unknown, names must sit on the
right face, and no phantom person may be created.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_identity import CHIP, enrolled, make, person_vec, sample  # noqa: E402

from faceengine.faces import Face  # noqa: E402
from faceengine.identity import PersonDet  # noqa: E402
from faceengine.quality import CaptureContext  # noqa: E402


def T():
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def face_at(x, y, w=80.0, q=0.8):
    """Face box with top-left (x, y) and consistent 5 landmarks."""
    box = np.array([x, y, x + w, y + w * 1.25], np.float32)
    kps = np.array([[x + .25 * w, y + .45 * w], [x + .75 * w, y + .45 * w], [x + .5 * w, y + .70 * w],
                    [x + .30 * w, y + .95 * w], [x + .70 * w, y + .95 * w]], np.float32)
    f = Face(box, kps, 0.9, CHIP, q)
    f.ctx = CaptureContext()
    return f


def body(tid, x, y=100.0, w=220.0, h=520.0, head=None):
    """Person box; `head` = a Face whose landmarks the pose head keypoints agree with (None: no head kps)."""
    k = np.zeros((17, 3), np.float32)
    if head is not None:
        k[0] = [*head.kps[2], 0.9]
        k[1] = [*head.kps[0], 0.9]
        k[2] = [*head.kps[1], 0.9]
    k[5] = [x + 0.2 * w, y + 0.3 * h, 0.9]
    k[6] = [x + 0.8 * w, y + 0.3 * h, 0.9]
    return PersonDet(tid, np.array([x, y, x + w, y + h], np.float32), 0.9, k)


def glide(a, b, i, n):
    """Position i of n moving smoothly from a to b (people don't teleport)."""
    return a + (b - a) * min(1.0, (i + 1) / n)


class Scene:
    def __init__(self, ids, cl=None):
        self.ids, self.cl, self.t, self.n = ids, cl, 100.0, 0
        self.log = []          # per frame: {label of the subject carrying each face-id}

    def step(self, persons, faces, dt=1 / 15):
        """faces: list of (Face, embedding base, noise). Returns {key: view}."""
        self.t += dt
        self.n += 1
        fl = [f for f, _, _ in faces]
        truth = {id(f): (b, n) for f, b, n in faces}
        views, rjobs, _ = self.ids.update(self.t, persons, fl)
        for j in rjobs:
            b, n = truth[id(j.face)]
            self.ids.on_face(j, sample(b, n), sample(b, n), 25.0)
        if self.cl is not None and self.n % 15 == 0:
            self.cl.step(force=True)
        return {v.key: v for v in views}


def who_has(views, face):
    """Label of the subject the given face is attached to this frame."""
    for v in views.values():
        if v.face is face:
            return v.label
    return None


def test_body_track_id_change_keeps_name_every_frame():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A = person_vec()
        enrolled(g, "Alice", A)
        sc = Scene(ids)
        for _ in range(20):
            f = face_at(170, 120)
            v = sc.step([body(1, 100, head=f)], [(f, A, 0.035)])
        assert who_has(v, f) == "Alice"
        for tid in (5, 9, 12):                       # the tracker keeps renumbering the same body
            for _ in range(8):
                f = face_at(172, 121)
                v = sc.step([body(tid, 102, head=f)], [(f, A, 0.035)])
                assert who_has(v, f) == "Alice", f"lost the name on track {tid}: {who_has(v, f)}"
                assert v[tid].identity is not None and v[tid].label == "Alice"


def test_body_lost_while_face_stays_visible():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        enrolled(g, "Alice", A)
        enrolled(g, "Bob", B)
        sc = Scene(ids, cl)
        for _ in range(20):
            fa, fb = face_at(170, 120), face_at(470, 120)
            v = sc.step([body(1, 100, head=fa), body(2, 400, head=fb)], [(fa, A, .035), (fb, B, .035)])
        assert who_has(v, fa) == "Alice" and who_has(v, fb) == "Bob"
        for i in range(10):                          # they walk toward each other
            fa, fb = face_at(glide(170, 250, i, 10), 120), face_at(glide(470, 340, i, 10), 122)
            v = sc.step([body(1, glide(100, 180, i, 10), head=fa), body(2, glide(400, 270, i, 10), head=fb)],
                        [(fa, A, .035), (fb, B, .035)])
            assert who_has(v, fa) == "Alice" and who_has(v, fb) == "Bob", (i, who_has(v, fa), who_has(v, fb))
        for i in range(30):                          # hug: the detector only returns one merged body
            fa, fb = face_at(250, 120), face_at(340, 122)
            v = sc.step([body(1, 180, w=300, head=fa)], [(fa, A, .035), (fb, B, .035)])
            assert who_has(v, fa) == "Alice" and who_has(v, fb) == "Bob", (i, who_has(v, fa), who_has(v, fb))
        for i in range(25):                          # they separate; Bob's body comes back with a new id
            fa, fb = face_at(glide(250, 170, i, 10), 120), face_at(glide(340, 470, i, 10), 122)
            v = sc.step([body(1, glide(180, 100, i, 10), head=fa), body(7, glide(270, 400, i, 10), head=fb)],
                        [(fa, A, .035), (fb, B, .035)])
            assert who_has(v, fa) == "Alice" and who_has(v, fb) == "Bob", (i, who_has(v, fa), who_has(v, fb))
        assert v[7].label == "Bob" and v[1].label == "Alice"
        assert len(g.names) == 2, f"phantom identity created: {g.names}"


def test_face_attached_to_wrong_body_in_hug_never_loses_names():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        enrolled(g, "Alice", A)
        enrolled(g, "Bob", B)
        sc = Scene(ids, cl)
        for _ in range(20):
            fa, fb = face_at(170, 120), face_at(470, 120)
            v = sc.step([body(1, 100, head=fa), body(2, 400, head=fb)], [(fa, A, .035), (fb, B, .035)])
        for i in range(10):                          # they walk toward each other
            fa, fb = face_at(glide(170, 300, i, 10), 120), face_at(glide(470, 380, i, 10), 122)
            v = sc.step([body(1, glide(100, 200, i, 10), head=fa), body(2, glide(400, 260, i, 10), head=fb)],
                        [(fa, A, .035), (fb, B, .035)])
        # hug: boxes overlap; Bob's face is buried; the pose model puts *Bob's* head keypoints on Alice's face
        for _ in range(45):
            fa = face_at(300, 120)
            v = sc.step([body(1, 200, head=None), body(2, 260, head=fa)], [(fa, A, .035)])
            assert who_has(v, fa) == "Alice", f"Alice's face shown as {who_has(v, fa)}"
            labels = sorted(x.label for x in v.values())
            assert not any(lb.startswith("Unknown") for lb in labels), labels
        # they separate, both faces visible on the right bodies
        for i in range(30):
            fa, fb = face_at(glide(300, 170, i, 10), 120), face_at(glide(380, 470, i, 10), 122)
            v = sc.step([body(1, glide(200, 100, i, 10), head=fa), body(2, glide(260, 400, i, 10), head=fb)],
                        [(fa, A, .035), (fb, B, .035)])
            assert who_has(v, fa) == "Alice", who_has(v, fa)
            labels = sorted(x.label for x in v.values())
            assert not any(lb.startswith("Unknown") for lb in labels), (i, labels)
        assert who_has(v, fb) == "Bob" and v[1].label == "Alice" and v[2].label == "Bob", {k: x.label for k, x in v.items()}
        assert len(g.names) == 2


def test_degraded_face_in_contact_creates_no_phantom_and_keeps_name():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        enrolled(g, "Alice", A)
        enrolled(g, "Bob", B)
        sc = Scene(ids, cl)
        for _ in range(20):
            fa, fb = face_at(170, 120), face_at(470, 120)
            v = sc.step([body(1, 100, head=fa), body(2, 400, head=fb)], [(fa, A, .035), (fb, B, .035)])
        for i in range(10):
            fa, fb = face_at(glide(170, 250, i, 10), 120), face_at(glide(470, 335, i, 10), 122)
            v = sc.step([body(1, glide(100, 180, i, 10), head=fa), body(2, glide(400, 250, i, 10), head=fb)],
                        [(fa, A, .035), (fb, B, .035)])
        junk = person_vec()                          # Bob's face, squashed against Alice: reads as nobody
        for _ in range(90):                          # 6 s cheek to cheek
            fa, fb = face_at(250, 120), face_at(335, 122)
            fb.ctx.intrusion = 0.2
            v = sc.step([body(1, 180, head=fa), body(2, 250, head=fb)], [(fa, A, .035), (fb, junk, .02)])
            assert who_has(v, fa) == "Alice"
            assert who_has(v, fb) == "Bob", f"Bob dropped to {who_has(v, fb)} while in contact"
        cl.step(force=True)
        assert g.pool_count()[0] == 0, "faces were pooled during contact"
        assert len(g.names) == 2, f"phantom identity created: {g.names}"


def test_names_swapped_by_tracker_are_exchanged_atomically():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        enrolled(g, "Alice", A)
        enrolled(g, "Bob", B)
        sc = Scene(ids)
        for _ in range(20):
            fa, fb = face_at(170, 120), face_at(470, 120)
            v = sc.step([body(1, 100, head=fa), body(2, 400, head=fb)], [(fa, A, .035), (fb, B, .035)])
        seen_unknown = False
        for _ in range(30):      # people crossed: track 1 is now on Bob (and his face), track 2 on Alice
            fb, fa = face_at(170, 120), face_at(470, 120)
            v = sc.step([body(1, 100, head=fb), body(2, 400, head=fa)], [(fb, B, .035), (fa, A, .035)])
            seen_unknown |= any(x.label.startswith("Unknown") for x in v.values())
        assert who_has(v, fa) == "Alice" and who_has(v, fb) == "Bob", (who_has(v, fa), who_has(v, fb))
        assert not seen_unknown, "a name passed through Unknown during the exchange"


def test_tracker_exchanges_body_ids_while_faces_stay_put():
    """Found in review: two faces changing bodies in the same frame swapped the names twice (= not at all)."""
    import test_identity as ti
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        ia, ib = enrolled(g, "Alice", A), enrolled(g, "Bob", B)
        sim = ti.Sim(ids)
        v = sim.run([(1, 100, A, person_vec()), (2, 900, B, person_vec())], 20)
        assert v[1].identity == ia and v[2].identity == ib
        for k in range(6):                       # ids exchanged; no recognition result arrives in time
            sim.t += 0.15
            persons = [PersonDet(2, ti.box(100), 0.9, ti.pose_for(ti.box(100))),
                       PersonDet(1, ti.box(900), 0.9, ti.pose_for(ti.box(900)))]
            fa, fb = ti.face_for(ti.box(100)), ti.face_for(ti.box(900))
            views, _, _ = ids.update(sim.t, persons, [fa, fb])
            vv = {x.key: x for x in views}
            assert vv[2].identity == ia and vv[1].identity == ib, \
                f"frame {k}: Alice's face shows {vv[2].label}, Bob's shows {vv[1].label}"
            assert fa.track.ident == ia and fb.track.ident == ib


def test_face_lands_on_a_body_that_holds_someone_elses_name():
    """Found in review: Alice's body track ends in a hug and her face fits Bob's body (his face is buried).
    She must keep her name, and Bob's identity must not be erased."""
    import test_identity as ti
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B, bA, bB = person_vec(), person_vec(), person_vec(), person_vec()
        ia, ib = enrolled(g, "Alice", A), enrolled(g, "Bob", B)
        sim = ti.Sim(ids)
        for x2 in (900, 700, 500, 350, 250, 180):
            sim.step([(1, 100, A, bA), (2, x2, B, bB)])
        v = sim.run([(1, 100, A, bA), (2, 180, B, bB)], 15)
        assert v[1].identity == ia and v[2].identity == ib
        for i in range(12):                      # body 1 gone, only Alice's face visible, on body 2
            sim.t += 0.15
            b2 = ti.box(140)
            f = ti.face_for(b2)
            views, rj, bj = ids.update(sim.t, [PersonDet(2, b2, 0.9, ti.pose_for(b2))], [f])
            shown = [x for x in views if x.face is f]
            assert shown and shown[0].identity == ia, f"frame {i}: Alice's face is labelled {shown[0].label if shown else None}"
            for j in rj:
                ids.on_face(j, sample(A), sample(A), 25.0)
        for i in range(30):                      # the old track is retired: Bob must be remembered, not lost
            sim.step([(2, 140, A, bA)])
        known = {s.identity for s in ids.subjects.values()} | {m.identity for m in ids.memory}
        assert ib in known, "Bob's identity vanished"
        v = sim.run([(2, 140, A, bA), (5, 700, B, bB)], 8)      # Bob steps out of the hug
        assert v[2].identity == ia and v[5].identity == ib, {k: x.label for k, x in v.items()}


def test_strangers_sitting_shoulder_to_shoulder_are_still_learned():
    """Bodies overlap (a couch, a shared desk) but the heads are well apart: both must be grouped as people.
    Only *faces* that could be confused stop learning."""
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        sc = Scene(ids, cl)
        for _ in range(120):                         # 8 s side by side, body boxes overlapping by ~40%
            fa, fb = face_at(160, 120), face_at(310, 120)          # heads almost two face-widths apart
            v = sc.step([body(1, 100, head=fa), body(2, 230, head=fb)], [(fa, A, .035), (fb, B, .035)])
        assert v[1].contact and v[2].contact, "the scene is meant to be a body-overlap one"
        unnamed = [i for i in g.names if g.auto[i]]
        assert len(unnamed) == 2, f"expected both people to be learned, got {len(unnamed)}"
        assert v[1].identity is not None and v[2].identity is not None and v[1].identity != v[2].identity


def test_ids_exchanged_while_one_face_is_briefly_hidden():
    """The tracker exchanges two body ids; one face is missed for a frame and returns the next. A name must
    follow its face, however the bodies are numbered (exchanging per body would swap twice here)."""
    import test_identity as ti
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        ia, ib = enrolled(g, "Alice", A), enrolled(g, "Bob", B)
        sim = ti.Sim(ids)
        v = sim.run([(1, 100, A, person_vec()), (2, 900, B, person_vec())], 20)
        assert v[1].identity == ia and v[2].identity == ib

        def frame(with_bob):
            sim.t += 0.15
            persons = [PersonDet(2, ti.box(100), 0.9, ti.pose_for(ti.box(100))),      # ids exchanged
                       PersonDet(1, ti.box(900), 0.9, ti.pose_for(ti.box(900)))]
            fa, fb = ti.face_for(ti.box(100)), ti.face_for(ti.box(900))
            views, _, _ = ids.update(sim.t, persons, [fa, fb] if with_bob else [fa])
            return {id(x.face): x for x in views if x.face is not None}, fa, fb, {x.key: x for x in views}

        vf, fa, fb, vk = frame(with_bob=False)
        assert vf[id(fa)].identity == ia
        for k in range(5):
            vf, fa, fb, vk = frame(with_bob=True)
            assert vf[id(fa)].identity == ia, f"frame {k}: Alice's face shows {vf[id(fa)].label}"
            assert vf[id(fb)].identity == ib, f"frame {k}: Bob's face shows {vf[id(fb)].label}"


def test_new_face_on_a_named_body_during_a_hug_does_not_take_the_name_away():
    """Alice's face is hidden in a hug; a face nobody has recognised yet shows up on her body box and then
    moves to its own body. Alice's name must stay with Alice's body."""
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, C = person_vec(), person_vec()
        ia = enrolled(g, "Alice", A)
        sc = Scene(ids, cl)
        for _ in range(20):
            fa = face_at(170, 120)
            v = sc.step([body(1, 100, head=fa)], [(fa, A, .035)])
        assert v[1].identity == ia
        for _ in range(4):                               # stranger's body arrives, overlapping; no faces seen
            v = sc.step([body(1, 100), body(2, 220)], [])
        for _ in range(3):                               # the stranger's face pops up inside Alice's box only
            fc = face_at(215, 118)
            v = sc.step([body(1, 100, head=fc), body(2, 220)], [(fc, C, .035)])
        for i in range(10):                              # ... then is clearly on the stranger's own body
            fc = face_at(glide(215, 300, i, 5), 118)
            v = sc.step([body(1, 100), body(2, 220, head=fc)], [(fc, C, .035)])
        assert v[1].identity == ia, f"Alice's body lost her name: {v[1].label}"
        assert v[2].identity != ia, "the stranger was given Alice's name"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

"""Identity / continuity / grouping / learning tests with synthetic embeddings (no camera or GPU needed).

    python tests/test_identity.py     (or python -m pytest tests -q)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from faceengine.clustering import Clusterer  # noqa: E402
from faceengine.config import Config  # noqa: E402
from faceengine.faces import Face, l2n  # noqa: E402
from faceengine.gallery import Gallery  # noqa: E402
from faceengine.identity import IdentityManager, PersonDet  # noqa: E402

rng = np.random.default_rng(0)
CHIP = np.full((112, 112, 3), 128, np.uint8)


def person_vec():
    return l2n(rng.standard_normal(512).astype(np.float32))


def sample(base, noise=0.035):
    # per-dim noise 0.035 -> cosine to base ~0.78, between two samples ~0.6 (webcam-like)
    return l2n(base + rng.standard_normal(512).astype(np.float32) * noise)


def make(tmp):
    cfg = Config()
    cfg.db_path = str(Path(tmp) / "t.db")
    g = Gallery(cfg.db_path)
    ids = IdentityManager(cfg, g)
    ids._wall0 = __import__("time").time() - 100.0   # sim t starts at 100 -> realistic wall clock
    return cfg, g, ids, Clusterer(cfg, g)


def box(x):
    return np.array([x, 100, x + 200, 600], np.float32)


def face_for(b, q=0.8, yaw=0.0):
    fb = np.array([b[0] + 60, b[1] + 20, b[0] + 140, b[1] + 120], np.float32)
    kps = np.array([[b[0] + 80, b[1] + 55], [b[0] + 120, b[1] + 55], [b[0] + 100, b[1] + 75],
                    [b[0] + 85, b[1] + 95], [b[0] + 115, b[1] + 95]], np.float32)
    return Face(fb, kps, 0.9, CHIP, q, yaw=yaw)


def pose_for(b):
    k = np.zeros((17, 3), np.float32)
    k[0] = [b[0] + 100, b[1] + 75, 0.9]
    k[1] = [b[0] + 80, b[1] + 55, 0.9]
    k[2] = [b[0] + 120, b[1] + 55, 0.9]
    return k


class Sim:
    """Drives the manager like the engine does, feeding embeddings for scheduled jobs."""

    def __init__(self, ids, clusterer=None):
        self.ids, self.cl, self.t = ids, clusterer, 100.0

    def step(self, people, dt=0.15, yaw=0.0):
        self.t += dt
        persons, faces, truth = [], [], {}
        for tid, x, fb, bv in people:
            b = box(x)
            persons.append(PersonDet(tid, b, 0.9, pose_for(b)))
            if fb is not None:
                f = face_for(b, yaw=yaw)
                faces.append(f)
                truth[id(f)] = fb
        views, rjobs, bjobs = self.ids.update(self.t, persons, faces)
        for j in rjobs:
            fb = truth[id(j.face)]
            self.ids.on_face(j, sample(fb), sample(fb), 25.0)
        bodies = {tid: bv for tid, _, _, bv in people}
        for j in bjobs:
            if bodies.get(j.key) is not None:
                self.ids.on_body(j, sample(bodies[j.key], 0.02))
        return {v.key: v for v in views}

    def run(self, people, n, cluster_every=10, **kw):
        v = None
        for i in range(n):
            v = self.step(people, **kw)
            if self.cl and i % cluster_every == cluster_every - 1:
                self.cl.step(force=True)
        return v


def enrolled(g, name, base, n=5):
    i = g.add_identity(name)
    for _ in range(n):
        g.add_template(i, sample(base), sample(base), 0.8, CHIP)
    return i


def T():
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


# ------------------------------------------------------------------------------------------------
def test_unknown_grouped_into_unnamed_person_and_persists_without_face():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        sim = Sim(ids, cl)
        A, bodyA = person_vec(), person_vec()
        v = sim.run([(1, 100, A, bodyA)], 40)
        assert v[1].identity is not None and v[1].unnamed, "unknown face should become an unnamed person"
        ident = v[1].identity
        assert g.auto[ident] and g.count(ident) >= 1
        v = sim.run([(1, 120, None, bodyA)], 60)  # turned away for 9 s
        assert v[1].identity == ident and v[1].source == "face"


def test_same_unknown_person_across_sessions_is_one_group():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        sim = Sim(ids, cl)
        A = person_vec()
        sim.run([(1, 100, A, person_vec())], 40)
        sim.run([], 30)                                    # leaves
        sim.t += 3600                                      # an hour later, different clothes
        v = sim.run([(9, 400, A, person_vec())], 30)
        unnamed = [i for i in g.names if g.auto[i]]
        assert len(unnamed) == 1, f"expected one group, got {len(unnamed)}"
        assert v[9].identity == unnamed[0]


def test_people_seen_together_never_merge():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        cfg.cluster_automerge = 0.30          # make merging tempting
        sim = Sim(ids, cl)
        A = person_vec()
        B = l2n(A * 0.75 + person_vec() * 0.66)   # a lookalike (cos(A,B) ~ 0.75)
        sim.run([(1, 100, A, person_vec()), (2, 900, B, person_vec())], 50)
        unnamed = [i for i in g.names if g.auto[i]]
        assert len(unnamed) == 2, f"two people seen together must stay separate, got {len(unnamed)}"


def test_reidentify_by_body_after_leaving():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, bodyA = person_vec(), person_vec()
        ia = enrolled(g, "Alice", A)
        sim = Sim(ids, cl)
        v = sim.run([(1, 100, A, bodyA)], 20)
        assert v[1].identity == ia
        sim.run([], 30)
        assert ids.stats()["memory"] == 1
        v = sim.run([(7, 600, None, bodyA)], 10)          # back, facing away, new track
        assert v[7].identity == ia and v[7].source == "body", (v[7].label, v[7].source)


def test_new_person_does_not_inherit_identity():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, bodyA, B, bodyB = person_vec(), person_vec(), person_vec(), person_vec()
        ia = enrolled(g, "Alice", A)
        sim = Sim(ids, cl)
        sim.run([(1, 100, A, bodyA)], 20)
        sim.run([], 30)
        v = sim.run([(2, 100, None, bodyB)], 4)
        assert v[2].identity is None, "different clothes/person must not be re-attached"
        v = sim.run([(2, 100, B, bodyB)], 40)
        assert v[2].identity is not None and v[2].identity != ia


def test_identity_switch_on_track_swap():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A, B = person_vec(), person_vec()
        ia, ib = enrolled(g, "Alice", A), enrolled(g, "Bob", B)
        sim = Sim(ids)
        v = sim.run([(1, 100, A, person_vec()), (2, 900, B, person_vec())], 20)
        assert v[1].identity == ia and v[2].identity == ib
        v = sim.run([(1, 100, B, person_vec()), (2, 900, A, person_vec())], 40)   # tracker swapped ids
        assert v[1].identity == ib and v[2].identity == ia, (v[1].label, v[2].label)


def test_stranger_not_accepted():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        cfg.group_unknowns = False
        A = person_vec()
        ia = enrolled(g, "Alice", A)
        sim = Sim(ids)
        v = sim.run([(3, 100, person_vec(), person_vec())], 20)
        assert v[3].identity is None
        v = sim.run([(4, 500, A, person_vec())], 10)
        assert v[4].identity == ia


def test_learning_saturates_and_judges():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A = person_vec()
        ia = enrolled(g, "Alice", A, n=2)
        sim = Sim(ids)
        sim.run([(1, 100, A, person_vec())], 400)               # ~60 s of frontal frames
        n_frontal = g.count(ia)
        st = g.stats[ia]
        assert n_frontal <= 8, f"frontal cell must saturate (cap 8), got {n_frontal}"
        assert st.get("saturated", 0) + st.get("redundant", 0) > 0, st
        sim.run([(1, 100, A, person_vec())], 60, yaw=0.25)     # new head angle -> new useful views
        assert g.count(ia) > n_frontal, "a new pose should be learned"
        assert g.count(ia) <= cfg.max_templates


def test_person_in_view_follows_a_merge_of_their_profile():
    """Found in review: when two profiles of the same person are merged (by the clusterer or the user) while
    that person is in view, the live label must follow - never show a deleted profile."""
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        A = person_vec()
        old = enrolled(g, "Alice", A)
        new = enrolled(g, "Alice (older profile)", A)
        g.delete(new)                                        # leave one profile to recognise against ...
        sim = Sim(ids, cl)
        v = sim.run([(1, 100, A, person_vec())], 20)
        assert v[1].identity == old
        dst = enrolled(g, "Alice B", A)                      # ... then a second one appears and absorbs it
        g.merge(old, dst, cfg.max_templates)
        ids.identity_removed(old, into=dst)
        v = sim.step([(1, 100, A, person_vec())])
        assert v[1].identity == dst and v[1].label == "Alice B", v[1].label
        third = enrolled(g, "Alice C", A)                    # merged with nobody telling the identity manager:
        g.merge(dst, third, cfg.max_templates)
        for _ in range(12):                                  # the stale name is dropped at once, then re-found
            v = sim.step([(1, 100, A, person_vec())])
            assert v[1].identity in (None, third), f"shows a deleted profile: {v[1].label}"
        assert v[1].identity == third


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

"""Phantom-person guard: degraded views of someone already known must not become a new person.

    python tests/test_phantom.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_identity import Sim, T, enrolled, make, person_vec  # noqa: E402

from faceengine.faces import l2n  # noqa: E402


def lookalike(base, cos=0.44):
    """A face that matches `base` in the grey zone: too weak to be accepted, too strong to be a stranger
    (what a half-hidden or badly lit view of that person looks like to the recognisers)."""
    other = person_vec()
    other = l2n(other - (other @ base) * base)
    return l2n(cos * base + np.sqrt(1 - cos * cos) * other)


def grey(cfg, g, v):
    m = g.match(v, v)
    assert cfg.phantom_guard <= m.score < cfg.t_accept, f"test calibration: score {m.score:.3f} not in the grey zone"


def test_weak_match_to_known_person_makes_no_new_person():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        M = person_vec()
        im = enrolled(g, "Madi", M)
        fb = lookalike(M)
        grey(cfg, g, fb)
        sim = Sim(ids, cl)
        sim.run([(1, 100, fb, person_vec())], 60)            # 9 s of weak views, nobody else around
        assert [i for i in g.names if g.auto[i]] == [], "a weak match to a known person must not create a person"
        assert g.count(im) == 5, "and nothing may be learned into the known profile from it"


def test_persistent_lookalike_does_become_a_person_with_a_suggestion():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        M = person_vec()
        im = enrolled(g, "Madi", M)
        fb = lookalike(M)
        grey(cfg, g, fb)
        sim = Sim(ids, cl)
        sim.run([(1, 100, fb, person_vec())], 400)           # a full minute of consistent, good views
        unnamed = [i for i in g.names if g.auto[i]]
        assert len(unnamed) == 1, f"a consistent lookalike is a real person eventually, got {len(unnamed)}"
        assert any({a, b} == {unnamed[0], im} for a, b, _ in cl.suggestions), "and the user is asked if it's Madi"


def test_lookalike_seen_next_to_the_known_person_is_a_new_person_at_once():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        M = person_vec()
        im = enrolled(g, "Madi", M)
        fb = lookalike(M)
        sim = Sim(ids, cl)
        v = sim.run([(1, 100, M, person_vec()), (2, 900, fb, person_vec())], 60)
        assert v[1].identity == im
        unnamed = [i for i in g.names if g.auto[i]]
        assert len(unnamed) == 1 and v[2].identity == unnamed[0], "seen together = certainly someone else"


def test_stranger_is_unaffected():
    with T() as tmp:
        cfg, g, ids, cl = make(tmp)
        enrolled(g, "Madi", person_vec())
        sim = Sim(ids, cl)
        v = sim.run([(1, 100, person_vec(), person_vec())], 40)
        assert v[1].identity is not None and v[1].unnamed


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

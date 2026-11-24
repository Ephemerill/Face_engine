"""Benchmark the per-frame event analysis (FrameFeed.process: presence -> zones -> behaviours) on a synthetic scene.

    python tools/bench_events.py [--people 6] [--steps 3000] [--hz 10] [--seed 0] [--check] [--set key=value ...]

The default world is the spec's acceptance case (docs/EXTENSIONS_SPEC.md §9.2, §16): 6 people walking through
10 places (2 doors with thresholds, a tripwire, couch, bed, fridge, desk, tv, kitchen and living-room zones),
every built-in behaviour selected (phone_use, posture, lying_down, asleep, holding_object), fresh scene
detections (static furniture + phones / cups in hand) refreshed at 1 Hz, people sitting, lying, holding things,
leaving and coming back (new view keys), and one anonymous person promoted to an unnamed identity.

Only FrameFeed.process is timed (the views, the scene result and the bus delivery are built / run outside the
timed region; bus.emit itself runs inside it, as live). Prints feed p50 / p95 / p99 / max and the same per
analyser, plus the events produced. --check exits 1 when feed p95 is not under --budget-ms (1.5 ms, §16).

CPU only, no models, no GPU, no files written. `SyntheticWorld` is also used by tools/replay_events.py
--synthetic.
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("faceengine.bench_events")

W, H = 1920, 1080
FEED_P95_BUDGET_MS = 1.5          # §16 acceptance: feed p95 under 1.5 ms
WARMUP_STEPS = 20

# ---------------------------------------------------------------------------------------------- poses
# COCO order; offsets in units of the standing height relative to the hip midpoint (y down), the same shapes
# as tests/fakes.py (odd = the person's left = the image right for someone facing the camera).
_STANDING = np.array([
    [0.00, -0.45], [0.02, -0.47], [-0.02, -0.47], [0.045, -0.46], [-0.045, -0.46],
    [0.11, -0.34], [-0.11, -0.34], [0.14, -0.19], [-0.14, -0.19], [0.15, -0.06], [-0.15, -0.06],
    [0.07, 0.00], [-0.07, 0.00], [0.07, 0.22], [-0.07, 0.22], [0.07, 0.44], [-0.07, 0.44]], np.float32)
_SITTING = _STANDING.copy()
_SITTING[11:13, 0] = (0.03, -0.03)
_SITTING[13:15] = ((0.21, 0.02), (0.17, 0.02))
_SITTING[15:17] = ((0.21, 0.25), (0.17, 0.25))
_LYING = np.stack([_STANDING[:, 1], _STANDING[:, 0]], axis=1)
_POSES = {"standing": _STANDING, "sitting": _SITTING, "lying": _LYING}
# wrists held together in front of the chest, looking at a phone
_PHONE_HANDS = np.array([[0.025, -0.25], [-0.025, -0.25]], np.float32)

NAMES = ("Alice", "Bob", "Carol", "Dan")


def make_pose(kind: str, x: float, y: float, scale: float, rng: np.random.Generator | None = None,
              phone: bool = False, jitter: float = 2.0) -> np.ndarray:
    """17x3 px keypoints with the hip midpoint at (x, y); `phone` brings both wrists to the chest."""
    off = _POSES[kind]
    if phone and kind != "lying":
        off = off.copy()
        off[9:11] = _PHONE_HANDS
    k = np.empty((17, 3), np.float32)
    k[:, 0] = x + off[:, 0] * scale
    k[:, 1] = y + off[:, 1] * scale
    if rng is not None and jitter > 0:
        k[:, :2] += rng.normal(0.0, jitter, (17, 2)).astype(np.float32)
    k[:, 2] = 0.9
    return k


def box_of(kps: np.ndarray, scale: float) -> np.ndarray:
    m = 0.06 * scale
    return np.array([kps[:, 0].min() - m, kps[:, 1].min() - 1.4 * m,
                     kps[:, 0].max() + m, kps[:, 1].max() + 0.5 * m], np.float32)


def make_face(kps: np.ndarray, scale: float, pitch: float):
    """A faces.Face at the nose of a pose (box width 0.09 x scale)."""
    from faceengine.faces import Face
    w = 0.09 * scale
    h = 1.25 * w
    cx, top = float(kps[0, 0]), float(kps[0, 1]) - 0.06 * scale
    box = np.array([cx - w / 2, top, cx + w / 2, top + h], np.float32)
    fk = np.array([[cx - 0.2 * w, top + 0.40 * h], [cx + 0.2 * w, top + 0.40 * h], [cx, top + 0.58 * h],
                   [cx - 0.16 * w, top + 0.76 * h], [cx + 0.16 * w, top + 0.76 * h]], np.float32)
    return Face(box=box, kps=fk, score=0.9, quality=0.8, yaw=0.0, pitch=pitch)


# ---------------------------------------------------------------------------------------------- places
def _ro(a) -> np.ndarray:
    b = np.array(a, np.float32)
    b.flags.writeable = False
    return b


def _rect(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def make_placement(scene: str = ""):
    """10 places in display space (H = I, not mirrored, status ok)."""
    from faceengine.scene.types import Landmark, Placement
    spec = [
        # id, name, kind, poly, line, extra
        ("front_door", "Front door", "door", _rect(0.00, 0.25, 0.09, 0.97), [[0.07, 0.97], [0.07, 0.30]],
         dict(crossing=True)),
        ("back_door", "Back door", "door", _rect(0.91, 0.25, 1.00, 0.97), [[0.93, 0.30], [0.93, 0.97]],
         dict(crossing=True)),
        ("couch", "Couch", "couch", _rect(0.15, 0.70, 0.38, 0.95), None, {}),
        ("bed", "Bed", "bed", _rect(0.40, 0.72, 0.62, 0.98), None, {}),
        ("fridge", "Fridge", "fridge", _rect(0.80, 0.70, 0.90, 0.98), None, {}),
        ("desk", "Desk", "desk", _rect(0.64, 0.70, 0.78, 0.98), None, {}),
        ("tv", "TV corner", "tv", _rect(0.40, 0.55, 0.60, 0.71), None, {}),
        ("kitchen", "Kitchen", "zone", _rect(0.62, 0.60, 0.99, 0.99), None, dict(dwell_s=20.0)),
        ("living", "Living room", "zone", _rect(0.10, 0.60, 0.62, 0.99), None, dict(dwell_s=30.0)),
        ("hall", "Hall line", "line", None, [[0.50, 0.60], [0.50, 0.99]], dict(zone=False, crossing=True)),
    ]
    lms, polys, lines = [], {}, {}
    for lid, name, kind, poly, line, extra in spec:
        lm = Landmark(id=lid, name=name, kind=kind, poly=None if poly is None else _ro(poly),
                      line=None if line is None else _ro(line), **extra)
        lms.append(lm)
        if poly is not None:
            polys[lid] = _ro(poly)
        if line is not None:
            lines[lid] = _ro(line)
    Hm = np.eye(3)
    Hm.flags.writeable = False
    return Placement(1, scene, Hm, False, "ok", polys, lines, tuple(lms))


STATIC_OBJECTS = (("door", (0.00, 0.25, 0.09, 0.97)), ("door", (0.91, 0.25, 1.00, 0.97)),
                  ("couch", (0.15, 0.66, 0.38, 0.90)), ("bed", (0.40, 0.70, 0.62, 0.92)),
                  ("refrigerator", (0.80, 0.30, 0.90, 0.90)), ("tv", (0.42, 0.30, 0.58, 0.50)))


# ---------------------------------------------------------------------------------------------- people
# One cycle of a person's script: (start_s, end_s, action, x0, x1, extra). x in normalised display units.
# Stations: couch 0.26, bed 0.45 (lying), desk 0.71, fridge 0.85, tv 0.50.
CYCLE_S = 130.0
_ACTIVITIES = [
    ("sit", 0.24, dict(phone=True)),            # couch, phone
    ("lie", 0.44, {}),                          # bed
    ("stand", 0.85, dict(cup=True)),            # fridge, cup
    ("sit", 0.30, {}),                          # couch
    ("stand", 0.71, dict(phone=True)),          # desk, phone
    ("lie", 0.47, {}),                          # bed
]


def person_script(i: int) -> list[tuple]:
    a = _ACTIVITIES[i % len(_ACTIVITIES)]
    b = _ACTIVITIES[(i + 2) % len(_ACTIVITIES)]
    return [
        (0.0, 6.0, "absent", 0.0, 0.0, {}),
        (6.0, 14.0, "walk", 0.03, a[1], {}),
        (14.0, 44.0, a[0], a[1], a[1], a[2]),
        (44.0, 52.0, "walk", a[1], b[1], {}),
        (52.0, 80.0, b[0], b[1], b[1], b[2]),
        (80.0, 90.0, "walk", b[1], 0.97, {}),
        (90.0, 100.0, "absent", 0.0, 0.0, {}),
        (100.0, 108.0, "walk", 0.97, 0.52, {}),
        (108.0, 116.0, "stand", 0.52, 0.52, dict(cup=True)),
        (116.0, 126.0, "walk", 0.52, 0.02, {}),
        (126.0, CYCLE_S, "absent", 0.0, 0.0, {}),
    ]


class SyntheticWorld:
    """A deterministic household: `views(t)` -> identity.View list, `scene(t, src)` -> SceneResult.

    people: number of people (each with its own script phase). Persons 0-3 are named ids 1-4, person 4 is an
    unnamed id (5), the others are anonymous; person 5 is promoted to unnamed id 16 after `promote_s`."""

    def __init__(self, people: int = 6, seed: int = 0, promote_s: float = 60.0):
        from faceengine.identity import View
        self._View = View
        self.n = int(people)
        self.rng = np.random.default_rng(seed)
        self.promote_s = float(promote_s)
        self.scripts = [person_script(i) for i in range(self.n)]
        self.phase = [11.0 * i for i in range(self.n)]
        self.scale = [520.0 + 25.0 * (i % 4) for i in range(self.n)]
        self._vkey = [0] * self.n
        self._was_present = [False] * self.n
        self._next_key = 1
        self.placement = make_placement()

    # ------------------------------------------------------------------ script
    def state(self, i: int, t: float) -> tuple | None:
        """(action, x_norm, extra) of person i at time t, or None when out of view."""
        tc = (t + self.phase[i]) % CYCLE_S
        for s, e, act, x0, x1, extra in self.scripts[i]:
            if s <= tc < e:
                if act == "absent":
                    return None
                if act == "walk":
                    k = (tc - s) / max(1e-6, e - s)
                    return act, x0 + (x1 - x0) * k, extra
                return act, x0, extra
        return None

    def identity_of(self, i: int, t: float) -> tuple[int | None, int, str, bool]:
        """(identity, color_key, label, unnamed)."""
        if i < len(NAMES):
            return i + 1, i + 1, NAMES[i], False
        if i == 4:
            return 5, 5, "Person 5", True
        if i == 5 and t >= self.promote_s:
            return 16, 16, "Person 16", True
        return None, -(i + 1), f"Unknown #{i + 1}", False

    def _key(self, i: int, present: bool) -> int:
        if present and not self._was_present[i]:
            self._vkey[i] = self._next_key        # a new track every time someone comes back
            self._next_key += 1
        self._was_present[i] = present
        return self._vkey[i]

    def person(self, i: int, t: float):
        """(View | None, objects held [(cls, box_norm)])."""
        st = self.state(i, t)
        if st is None:
            self._key(i, False)
            return None, []
        act, xn, extra = st
        scale = self.scale[i]
        x = xn * W
        kind = {"walk": "standing", "stand": "standing", "sit": "sitting", "lie": "lying"}[act]
        y = {"standing": 0.55 * H, "sitting": 0.70 * H, "lying": 0.85 * H}[kind]
        if act == "walk":                         # a small gait bob
            y += 6.0 * math.sin(t * 6.0 + i)
        phone, cup = bool(extra.get("phone")), bool(extra.get("cup"))
        kps = make_pose(kind, x, y, scale, self.rng, phone=phone, jitter=0.5 if kind == "lying" else 2.0)
        box = box_of(kps, scale)
        face = make_face(kps, scale, 0.15 if phone else 0.0) if kind != "lying" else None
        ident, ck, label, unnamed = self.identity_of(i, t)
        key = self._key(i, True)
        v = self._View(key, "person", box, kps, face, label, ident, 0.9, "face" if ident is not None else None, ck,
                       "", unnamed, False, True)
        held = []
        if phone:
            c = (kps[9, :2] + kps[10, :2]) * 0.5
            held.append(("cell phone", self._obj_box(c, 0.045 * scale, 0.08 * scale)))
        if cup:
            c = kps[9, :2]
            held.append(("cup", self._obj_box(c, 0.05 * scale, 0.07 * scale)))
        return v, held

    @staticmethod
    def _obj_box(c, w: float, h: float) -> tuple[float, float, float, float]:
        return ((float(c[0]) - w / 2) / W, (float(c[1]) - h / 2) / H, (float(c[0]) + w / 2) / W,
                (float(c[1]) + h / 2) / H)

    # ------------------------------------------------------------------ frames
    def step(self, t: float) -> tuple[list, list]:
        """Views at time t and the objects people hold."""
        views, held = [], []
        for i in range(self.n):
            v, h = self.person(i, t)
            if v is not None:
                views.append(v)
                held.extend(h)
        return views, held

    @staticmethod
    def scene_result(t: float, src, held, idx: int = 0):
        from faceengine.scene.types import SceneObject, SceneResult
        objs = [SceneObject(c, 0.8, b) for c, b in STATIC_OBJECTS]
        objs += [SceneObject(c, 0.7, b) for c, b in held]
        return SceneResult(id(src), idx, t, time.time(), (W, H), tuple(objs), 5.0)


class FakeScene:
    """What the feed reads from a SceneWorker: `latest` (SceneResult) and `placement`."""

    def __init__(self, placement=None):
        self.latest = None
        self.placement = placement


def make_source(name: str = "Bench camera", is_file: bool = False):
    return SimpleNamespace(is_file=is_file, paused=False, warming=False, mirror=False, name=name, source="0",
                           width=W, height=H, pos=0.0)


# ---------------------------------------------------------------------------------------------- bench
class _CountSink:
    def __init__(self):
        self.counts: Counter = Counter()
        self.what: Counter = Counter()           # behaviour_started / state_changed per behaviour name

    def write(self, batch) -> None:
        for ev in batch:
            self.counts[ev.type] += 1
            if ev.type in ("behaviour_started", "state_changed") and ev.what:
                self.what[ev.what] += 1


def _timed(fn, out: list[float]):
    def wrapper(*a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            out.append((time.perf_counter() - t0) * 1000.0)
    return wrapper


def pct(xs, q: float) -> float:
    return float(np.percentile(np.asarray(xs, np.float64), q)) if len(xs) else float("nan")


def run_bench(people: int = 6, steps: int = 3000, hz: float = 10.0, seed: int = 0, cfg=None,
              scene_hz: float = 1.0) -> dict:
    """Run the synthetic world through FrameFeed.process `steps` times at `hz` (source time). Returns the
    timings (ms lists), percentiles and event counts."""
    from faceengine.config import Config
    from faceengine.events.bus import EventBus, new_run_id
    from faceengine.events.feed import FrameFeed, make_analysers

    if cfg is None:
        cfg = Config()
        cfg.plugin_dir = ""                      # built-in behaviours only (the spec's 5)
    world = SyntheticWorld(people, seed)
    src = make_source()
    clock = SimpleNamespace(ts=0.0)
    engine = SimpleNamespace(camera=src, ids=SimpleNamespace(gen=0), clock=lambda: clock.ts, result=None)
    wall0 = time.time()
    bus = EventBus(cfg, new_run_id(), clock=lambda: wall0 + clock.ts)
    sink = _CountSink()
    bus.add_sink(sink)
    scene = FakeScene(world.placement)
    analysers = make_analysers(cfg, None)
    per: dict[str, list[float]] = {}
    for a in analysers:
        per[a.name or type(a).__name__] = lst = []
        a.process = _timed(a.process, lst)
    behaviours = []
    for a in analysers:
        for s in getattr(a, "slots", ()):
            behaviours.append(f"{s.name}({s.status()})")
    feed = FrameFeed(cfg, engine, bus.emit, analysers, scene=scene)
    dt = 1.0 / hz
    frame = np.zeros((H, W, 3), np.uint8)
    times: list[float] = []
    next_scene = 0.0
    t0_ts = 100.0
    try:
        for k in range(steps):
            ts = t0_ts + k * dt
            clock.ts = ts
            views, held = world.step(ts - t0_ts)
            if ts >= next_scene:
                scene.latest = world.scene_result(ts, src, held, k)
                next_scene = ts + 1.0 / scene_hz
            res = SimpleNamespace(frame=frame, idx=k, ts=ts, views=views, timings={}, src=src, analysed=True)
            t0 = time.perf_counter()
            feed.process(res, now_wall=wall0 + ts)
            times.append((time.perf_counter() - t0) * 1000.0)
            if k % 50 == 0:
                bus.pump()
        feed.close("shutdown")
        bus.pump()
    finally:
        bus.stop(0.5)
    meas = times[WARMUP_STEPS:] if len(times) > 2 * WARMUP_STEPS else times
    per_m = {n: (v[WARMUP_STEPS:] if len(v) > 2 * WARMUP_STEPS else v) for n, v in per.items()}
    return dict(times=meas, per=per_m, counts=sink.counts, what=sink.what, behaviours=behaviours, people=people,
                places=len(world.placement.landmarks), steps=steps, hz=hz,
                p50=pct(meas, 50), p95=pct(meas, 95), p99=pct(meas, 99),
                max=max(meas) if meas else float("nan"), mean=float(np.mean(meas)) if meas else float("nan"),
                disabled=[n for n, st in feed.stats()["analysers"].items() if st["disabled"]])


def _line(name: str, xs) -> str:
    mx = max(xs) if xs else float("nan")
    mean = float(np.mean(xs)) if xs else float("nan")
    return (f"{name:<12s} p50 {pct(xs, 50):6.3f} ms   p95 {pct(xs, 95):6.3f} ms   p99 {pct(xs, 99):6.3f} ms   "
            f"max {mx:6.3f} ms   mean {mean:6.3f} ms")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--people", type=int, default=6)
    ap.add_argument("--steps", type=int, default=3000, help="feed steps (default 3000 = 5 min at 10 Hz)")
    ap.add_argument("--hz", type=float, default=10.0, help="feed rate in source time (events_hz)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-ms", type=float, default=FEED_P95_BUDGET_MS)
    ap.add_argument("--check", action="store_true", help="exit 1 when feed p95 is not under --budget-ms")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("faceengine").setLevel(logging.WARNING)
    from faceengine.config import Config
    cfg = Config()
    cfg.plugin_dir = ""
    for kv in a.set:
        k, _, v = kv.partition("=")
        try:
            cfg.set(k.strip(), v)
        except (KeyError, ValueError) as e:
            print(f"bad --set {kv!r}: {e}", file=sys.stderr)
            return 2
    t0 = time.perf_counter()
    r = run_bench(a.people, a.steps, a.hz, a.seed, cfg)
    total = time.perf_counter() - t0
    print(f"bench_events: {r['people']} people, {r['places']} places, {len(r['behaviours'])} behaviours "
          f"[{', '.join(r['behaviours'])}]")
    print(f"             {r['steps']} steps ({r['steps'] / r['hz']:.0f} s of source time at {r['hz']:g} Hz), "
          f"{WARMUP_STEPS} warm-up steps excluded, wall {total:.1f} s")
    print(_line("feed", r["times"]))
    for name, xs in r["per"].items():
        print(_line("  " + name, xs))
    counts: Counter = r["counts"]
    n_ev = sum(counts.values())
    print(f"events: {n_ev}  " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))
    if r["what"]:
        print("behaviours fired: " + ", ".join(f"{k} {v}" for k, v in r["what"].most_common()))
    if r["disabled"]:
        print(f"WARNING: analysers disabled during the run: {', '.join(r['disabled'])}")
    ok = r["p95"] < a.budget_ms and not r["disabled"]
    print(f"acceptance: feed p95 {r['p95']:.3f} ms {'<' if r['p95'] < a.budget_ms else '>='} {a.budget_ms:g} ms"
          f"  -> {'OK' if ok else 'FAIL'}")
    return 0 if (ok or not a.check) else 1


if __name__ == "__main__":
    sys.exit(main())

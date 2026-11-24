"""Replay a video clip through the event layer, synchronously and deterministically, and print the event timeline.

    python tools/replay_events.py clip.mp4 [--out events.jsonl] [--learn] [--gallery] [--places PATH|SLUG]
                                  [--scene] [--hz 10] [--every N] [--trace] [--verbose] [--set key=value ...]
    python tools/replay_events.py --synthetic [--seconds 130]        # CPU only: no models, no GPU, no clip

Clip mode drives the engine's stages frame by frame with `tools/eval_video.Runner` (person tracker, face finder,
embedder, re-id, IdentityManager, Clusterer on a fixed time base), wraps each step's views into a FrameResult-like
object (`frame idx ts views src analysed gen`; the source is a file: data.media_pos is stamped on every event) and
feeds `FrameFeed.process` (presence -> zones -> behaviours) at `--hz` of source time. The identity taps are
installed on the Runner, so person_promoted / identity_merged (+ the merge alias) appear as in the live app.
(docs/EXTENSIONS_SPEC.md §17 WP10)

  --learn     first run the clip twice to learn who is in it (eval_video pass A), then replay with that gallery
  --gallery   start from a COPY of the real gallery (cfg.db_path, read through a read-only connection), so known
              people are recognised by name. Without it the gallery is an empty scratch database. The real
              database is never opened for writing.
  --places    a places file (data/places/<slug>.json) or slug, read only; by default the clip's own places file
              (place_scene_key of the clip) is used when it exists. The clip is assumed to show the reference view
              (the stored alignment H is applied, no realignment runs).
  --scene     run the object detector (scene.detector.SceneDetector, the exported YOLOE model) at scene_hz so
              phone_use / holding_object see objects; without it behaviours use their no-scene fallbacks
  --trace     once a second, one line per person: pitch of the face (Face.pitch), the keypoint head-down cue,
              posture, zones and active episodes -- for checking the phone_pitch_sign (§9.6, §18)

Output: every event as one JSONL line (`--out`, default data/events/replay/<clip>-<stamp>.jsonl), the timeline
printed as it happens (`mm:ss.ss  type  title`, media time) and saved next to it as <out>.timeline.txt, then a
per-type count and a per-person summary. Debug-level events (identity_note) are written to the JSONL but only
printed with --verbose.

Synthetic mode replays tools/bench_events.SyntheticWorld (6 scripted people, 10 places, objects in hand) through
the same path, which makes it a model-free smoke test of the replay pipeline.
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("faceengine.replay_events")

FRAME_W, FRAME_H = 1920, 1080          # eval_video.Runner's FaceFinder is built for 1920x1080


# ---------------------------------------------------------------------------------------------- source / sinks
class ReplaySource:
    """The camera stand-in a FrameResult points at: a video file (is_file, pos = media seconds)."""

    def __init__(self, path: str, width: int = FRAME_W, height: int = FRAME_H, fps: float = 25.0):
        from faceengine.redact import mask_text
        p = str(path)
        self.source = p if "://" in p else str(Path(p).resolve())
        self.name = mask_text(Path(p).name if "://" not in p else p)
        self.is_file = True
        self.paused = self.warming = self.mirror = self.eof = False
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.pos = 0.0


class JsonlWriter:
    """Bus sink: one `Event.to_json()` line per event into a single file (flushed per batch)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8", newline="\n")
        self.written = 0

    def write(self, batch) -> None:
        if self._f is None:
            return
        for ev in batch:
            self._f.write(ev.to_json() + "\n")
            self.written += 1
        self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def fmt_t(t: float) -> str:
    t = max(0.0, float(t))
    m, s = divmod(t, 60.0)
    return f"{int(m):02d}:{s:05.2f}"


class Timeline:
    """Bus sink: renders `mm:ss.ss  type  title` lines in media time, prints them as they arrive (echo), keeps
    them for the timeline file and collects the per-type / per-person summary."""

    def __init__(self, time_fn: Callable[[], float], echo: bool = True, verbose: bool = False,
                 out: Callable[[str], None] | None = None):
        self.time_fn = time_fn
        self.echo = echo
        self.verbose = verbose
        self.out = out or print
        self.lines: list[str] = []
        self.counts: Counter = Counter()
        self.events: list = []
        self.people: dict[str, dict] = defaultdict(lambda: dict(name="", entered=0, in_view_s=0.0, first=None,
                                                                behaviours=Counter(), zones=Counter()))

    def when(self, ev) -> float:
        pos = (ev.data or {}).get("media_pos")
        return float(pos) if isinstance(pos, (int, float)) else float(self.time_fn())

    def write(self, batch) -> None:
        from faceengine.events.model import render_title
        for ev in batch:
            self.counts[ev.type] += 1
            self.events.append(ev)
            t = self.when(ev)
            self._summarise(ev, t)
            if ev.level == "debug" and not self.verbose:
                continue
            line = f"{fmt_t(t)}  {ev.type:<20s} {render_title(ev)}"
            self.lines.append(line)
            if self.echo:
                self.out(line)

    def _summarise(self, ev, t: float) -> None:
        if not ev.subject:
            return
        p = self.people[ev.subject]
        if ev.name:
            p["name"] = ev.name
        if ev.type == "person_entered_view":
            p["entered"] += 1
            if p["first"] is None:
                p["first"] = t
        elif ev.type == "person_left_view" and ev.duration:
            p["in_view_s"] += float(ev.duration)
        elif ev.type == "behaviour_started" and ev.what:
            p["behaviours"][ev.what] += 1
        elif ev.type == "zone_entered" and ev.place_name:
            p["zones"][ev.place_name] += 1

    def summary(self) -> list[str]:
        out = [f"events: {sum(self.counts.values())}  "
               + ", ".join(f"{k} {v}" for k, v in self.counts.most_common())]
        for subj, p in sorted(self.people.items(), key=lambda kv: (kv[1]["first"] is None, kv[1]["first"] or 0)):
            if not p["entered"]:
                continue
            extra = []
            if p["behaviours"]:
                extra.append("behaviours " + ", ".join(f"{k} x{v}" for k, v in p["behaviours"].most_common()))
            if p["zones"]:
                extra.append("places " + ", ".join(f"{k} x{v}" for k, v in p["zones"].most_common()))
            out.append(f"  {subj:<10s} {p['name'] or '?':<16s} first {fmt_t(p['first'] or 0.0)}  "
                       f"in view {p['in_view_s']:6.1f} s over {p['entered']} visit(s)"
                       + ("  " + "; ".join(extra) if extra else ""))
        return out


# ---------------------------------------------------------------------------------------------- places / scene
def load_placement(path: Path, scene: str = ""):
    """A Placement from a places JSON file (read only; confirmed landmarks, stored H, not mirrored).
    None when the file has no usable landmark."""
    import json

    from faceengine.scene.landmarks import to_display
    from faceengine.scene.types import Landmark, Placement
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        Hm = np.asarray((d.get("alignment") or {}).get("H", np.eye(3)), np.float64).reshape(3, 3)
        if not np.isfinite(Hm).all() or abs(Hm[2, 2]) < 1e-12:
            raise ValueError("bad H")
        Hm = Hm / Hm[2, 2]
    except (TypeError, ValueError):
        Hm = np.eye(3)
    lms, polys, lines = [], {}, {}
    for raw in d.get("landmarks") or []:
        try:
            lm = Landmark.from_dict(raw)
        except Exception as e:
            log.warning("places %s: landmark %r skipped (%s)", path, raw.get("id") if isinstance(raw, dict) else raw,
                        e)
            continue
        if not lm.confirmed:
            continue
        if lm.poly is not None and len(lm.poly) >= 3:
            a = to_display(lm.poly, Hm, False)
            a.flags.writeable = False
            polys[lm.id] = a
        if lm.line is not None:
            a = to_display(lm.line, Hm, False)
            a.flags.writeable = False
            lines[lm.id] = a
        lms.append(lm)
    if not lms:
        return None
    Hm.flags.writeable = False
    return Placement(1, scene, Hm, False, "ok", polys, lines, tuple(lms))


def resolve_places(cfg, spec: str | None, src) -> Path | None:
    """--places PATH | SLUG | none; None = the source's own places file when it exists."""
    from faceengine.scene.types import place_scene_key
    if spec and spec.lower() == "none":
        return None
    if spec:
        p = Path(spec)
        if p.is_file():
            return p
        p = Path(cfg.places_dir) / f"{spec}.json"
        if p.is_file():
            return p
        raise FileNotFoundError(f"no places file {spec!r} (nor {p})")
    p = Path(cfg.places_dir) / f"{place_scene_key(src)}.json"
    return p if p.is_file() else None


class ReplayScene:
    """What the feed reads from a SceneWorker: `latest` (SceneResult) and `placement`."""

    def __init__(self, placement=None):
        self.latest = None
        self.placement = placement


# ---------------------------------------------------------------------------------------------- the replayer
class Replayer:
    """FrameFeed + a synchronous EventBus (pumped after every step) + JSONL / timeline sinks.

    step(views, ts, pos, ...) builds the FrameResult-like object and runs one feed step when `hz` allows it (source
    time); close() flushes every analyser (reason "shutdown"), delivers what is left and closes the files.
    With `ids` (a real IdentityManager) the identity taps are installed on (ids, clusterer, gallery)."""

    def __init__(self, cfg, src, *, ids=None, clusterer=None, gallery=None, placement=None, out: Path | None = None,
                 hz: float | None = None, echo: bool = True, verbose: bool = False, trace: bool = False,
                 wall0: float | None = None, printer: Callable[[str], None] | None = None):
        from faceengine.events.bus import EventBus, new_run_id
        from faceengine.events.feed import FrameFeed, make_analysers
        self.cfg, self.src = cfg, src
        self.print = printer or print
        self.wall0 = time.time() if wall0 is None else float(wall0)
        self.pos = 0.0
        hz = float(cfg.events_hz if hz is None else hz)
        self.period = 1.0 / hz if hz > 0 else 0.0
        self._next_ts: float | None = None
        self._ts = 0.0
        self.trace = trace
        self._next_trace = 0.0
        self.ids = ids if ids is not None else SimpleNamespace(gen=0)
        self.engine = SimpleNamespace(camera=src, ids=self.ids, clusterer=clusterer, gallery=gallery,
                                      clock=lambda: self._ts, result=None)
        self.scene = ReplayScene(placement)
        self.bus = EventBus(cfg, new_run_id(), scene_fn=lambda: getattr(self.feed, "_scene_key", ""),
                            clock=lambda: self.wall0 + self.pos, maxsize=1_000_000)
        self.timeline = Timeline(lambda: self.pos, echo=echo, verbose=verbose, out=self.print)
        self.writer = JsonlWriter(out) if out is not None else None
        if self.writer is not None:
            self.bus.add_sink(self.writer)
        self.bus.add_sink(self.timeline)
        self.analysers = make_analysers(cfg, None)
        self.feed = FrameFeed(cfg, self.engine, self.bus.emit, self.analysers, scene=self.scene)
        self._untap = None
        if ids is not None and hasattr(ids, "_event"):
            from faceengine.events.taps import install_taps
            self._untap = install_taps(self.engine, self.bus, self.feed)
        self.steps = 0
        self.closed = False

    def behaviours(self) -> list[str]:
        return [f"{s.name}({s.status()})" for a in self.analysers for s in getattr(a, "slots", ())]

    def step(self, views, ts: float, pos: float, frame=None, idx: int = 0, gen: int | None = None):
        """One engine result. Returns the FrameCtx when the feed ran on it, else None (rate-limited / skipped)."""
        self._ts, self.pos = float(ts), float(pos)
        self.src.pos = self.pos
        if self._next_ts is not None and ts < self._next_ts - 1e-9:
            return None
        self._next_ts = ts + self.period
        if frame is None:
            frame = np.zeros((1, 1, 3), np.uint8)
            frame = np.broadcast_to(frame, (self.src.height, self.src.width, 3))
        res = SimpleNamespace(frame=frame, idx=idx, ts=float(ts), views=list(views), timings={}, src=self.src,
                              analysed=True, gen=getattr(self.ids, "gen", 0) if gen is None else gen)
        ctx = self.feed.process(res, now_wall=self.wall0 + self.pos)
        self.bus.pump(self.wall0 + self.pos)
        self.steps += 1
        if self.trace and ctx is not None and self.pos >= self._next_trace:
            self._next_trace = self.pos + 1.0
            for line in trace_lines(ctx, self.pos):
                self.print(line)
        return ctx

    def set_scene(self, result) -> None:
        self.scene.latest = result

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.feed.close("shutdown")
            self.bus.pump(self.wall0 + self.pos)
        finally:
            if self._untap is not None:
                self._untap()
            self.bus.stop(0.5)
            if self.writer is not None:
                self.writer.close()


def trace_lines(ctx, pos: float) -> list[str]:
    """Per-person diagnostics: face pitch, keypoint head-down cue, posture, zones, active episodes."""
    from faceengine.behaviours import kp
    out = []
    for p in ctx.people:
        if ctx.present and p.pkey not in ctx.present:
            continue
        face = p.face
        pitch = f"{float(face.pitch):+.3f}" if face is not None else "  -   "
        try:
            sw = kp.body_scale(p, ctx.W, ctx.H)
            hd = kp.head_down_kp(p.pose, sw)
        except Exception:
            hd = None
        post = p.tags.get("posture") if isinstance(p.tags, dict) else None
        act = sorted(ctx.active.get(p.pkey, ()))
        out.append(f"{fmt_t(pos)}  . {p.pkey:<9s} {p.name[:16]:<16s} pitch {pitch}  kp_head_down "
                   f"{'-' if hd is None else ('yes' if hd else 'no '):<3s}  posture {str(post or '-'):<8s} "
                   f"zones {','.join(sorted(p.zones)) or '-':<16s} active {','.join(act) or '-'}")
    return out


# ---------------------------------------------------------------------------------------------- clip mode
def copy_gallery(src_db: Path, dst_db: Path) -> None:
    """Copy the gallery through a READ-ONLY connection (the source file is never opened for writing)."""
    src = sqlite3.connect(Path(src_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        dst = sqlite3.connect(str(dst_db))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def iter_frames(path: str, every: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """(frame index, BGR frame resized to 1920x1080) of every `every`-th frame."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {Path(path).name}")
    try:
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % every == 0:
                if fr.shape[1] != FRAME_W or fr.shape[0] != FRAME_H:
                    fr = cv2.resize(fr, (FRAME_W, FRAME_H))
                yield i, fr
            i += 1
    finally:
        cap.release()


def clip_fps(path: str) -> float:
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        return float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    finally:
        cap.release()


def learn_pass(r, path: str, every: int, dt: float, cfg) -> None:
    """eval_video pass A: twice through the clip with the contact / capture vetoes lifted, clustering every second,
    so the people in a short clip exist before the replay."""
    keys = ("contact_cooldown", "qc_intrusion", "qc_hand", "qc_out_of_frame", "qc_motion")
    saved = {k: getattr(cfg, k) for k in keys}
    cfg.contact_cooldown, cfg.qc_intrusion, cfg.qc_hand, cfg.qc_out_of_frame, cfg.qc_motion = -1.0, 2.0, 2.0, 2.0, 99.0
    try:
        per_s = max(1, int(round(1.0 / dt)))
        for _rep in range(2):
            for n, (_i, fr) in enumerate(iter_frames(path, every)):
                r.step(fr, dt)
                if n % per_s == 0:
                    r.cl.step(force=True)
            r.cl.step(force=True)
            r.t += 5.0
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)
    r.reset_session()
    r.t += 30.0


def make_scene_fn(cfg, src):
    """(frame, ts, idx) -> SceneResult, or None when the detector is unavailable (reason printed)."""
    from faceengine.scene.detector import SceneDetector, SceneUnavailable
    from faceengine.scene.types import SceneResult
    try:
        det = SceneDetector(cfg, src.width, src.height)
    except SceneUnavailable as e:
        print(f"[warn] scene detector unavailable ({e}); replaying without objects")
        return None
    except Exception as e:
        print(f"[warn] scene detector failed to load ({type(e).__name__}: {e}); replaying without objects")
        return None
    print(f"scene detector: {det.stem} on {det.device}, {len(det.names)} classes")

    def run(frame, ts: float, idx: int):
        t0 = time.perf_counter()
        objs, _ = det.detect(frame)
        return SceneResult(id(src), idx, ts, time.time(), (src.width, src.height), tuple(objs),
                           (time.perf_counter() - t0) * 1000.0)
    return run


def replay_clip(path: str, cfg, a, models=None) -> Replayer:
    import tools.eval_video as ev
    fps = clip_fps(path)
    every = max(1, int(a.every))
    dt = every / fps
    src = ReplaySource(path, FRAME_W, FRAME_H, fps)
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    real_db = Path(cfg.db_path)
    cfg.db_path = str(Path(tmp.name) / "replay.db")          # never the real gallery
    if a.gallery:
        if real_db.is_file():
            copy_gallery(real_db, Path(cfg.db_path))
            print(f"gallery: a copy of {real_db.name}")
        else:
            print(f"[warn] no gallery at {real_db}; starting empty")
    places = resolve_places(cfg, a.places, src)
    placement = load_placement(places) if places is not None else None
    print(f"places: {places.name if places else 'none'}"
          + (f" ({len(placement.landmarks)} landmarks)" if placement is not None else ""))
    r = ev.Runner(cfg, models)
    if a.learn:
        t0 = time.perf_counter()
        learn_pass(r, path, every, dt, cfg)
        print(f"learn pass: {len(r.g.names)} people ({time.perf_counter() - t0:.0f} s)")
    scene_fn = make_scene_fn(cfg, src) if a.scene else None
    scene_period = 1.0 / max(1e-3, float(cfg.scene_hz))
    out = Path(a.out) if a.out else default_out(cfg, Path(path).stem)
    rep = Replayer(cfg, src, ids=r.ids, clusterer=r.cl, gallery=r.g, placement=placement, out=out, hz=a.hz,
                   verbose=a.verbose, trace=a.trace, echo=not a.quiet)
    print(f"behaviours: {', '.join(rep.behaviours()) or 'none'}")
    print(f"replaying {src.name}: {fps:.1f} fps, every {every} frame(s), feed at "
          f"{(1.0 / rep.period) if rep.period else fps / every:.1f} Hz")
    per_s = max(1, int(round(1.0 / dt)))
    next_scene = -1.0
    t0 = time.perf_counter()
    try:
        for n, (i, fr) in enumerate(iter_frames(path, every)):
            views, _faces, _persons = r.step(fr, dt)
            if n % per_s == 0:
                r.cl.step(force=True)
            pos = i / fps
            if scene_fn is not None and pos >= next_scene:
                rep.set_scene(scene_fn(fr, r.t, i))
                next_scene = pos + scene_period
            rep.step(views, r.t, pos, fr, i, gen=r.ids.gen)
        r.cl.step(force=True)
    finally:
        rep.close()
        r.g.db.close()
        tmp.cleanup()
    print(f"({rep.steps} feed steps, {time.perf_counter() - t0:.0f} s)")
    return rep


def default_out(cfg, stem: str) -> Path:
    return Path(cfg.events_dir) / "replay" / f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"


# ---------------------------------------------------------------------------------------------- synthetic mode
def replay_synthetic(cfg, seconds: float = 130.0, hz: float | None = None, out: Path | None = None,
                     people: int = 6, seed: int = 0, echo: bool = True, verbose: bool = False, trace: bool = False,
                     placement=None, fps: float = 10.0, printer: Callable[[str], None] | None = None) -> Replayer:
    """tools/bench_events.SyntheticWorld through the replay path (no models). Returns the closed Replayer."""
    from tools.bench_events import SyntheticWorld
    world = SyntheticWorld(people, seed)
    src = ReplaySource("synthetic.mp4", FRAME_W, FRAME_H, fps)
    rep = Replayer(cfg, src, placement=world.placement if placement is None else placement, out=out, hz=hz,
                   echo=echo, verbose=verbose, trace=trace, wall0=1795545600.0, printer=printer)
    dt = 1.0 / fps
    ts0 = 100.0
    next_scene = 0.0
    try:
        for k in range(int(round(seconds * fps))):
            pos = k * dt
            views, held = world.step(pos)
            if pos >= next_scene:
                rep.set_scene(world.scene_result(ts0 + pos, src, held, k))
                next_scene = pos + 1.0 / max(1e-3, float(cfg.scene_hz))
            rep.step(views, ts0 + pos, pos, None, k)
    finally:
        rep.close()
    return rep


# ---------------------------------------------------------------------------------------------- main
def write_timeline(rep: Replayer, out: Path | None, header: Iterable[str]) -> Path | None:
    if out is None:
        return None
    p = out.with_suffix(".timeline.txt")
    p.write_text("\n".join([*header, *rep.timeline.lines, "", *rep.timeline.summary()]) + "\n", encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clip", nargs="?", help="video file")
    ap.add_argument("--synthetic", action="store_true", help="replay the bench_events synthetic world (no models)")
    ap.add_argument("--seconds", type=float, default=130.0, help="synthetic: length in seconds")
    ap.add_argument("--out", help="JSONL output (default data/events/replay/<clip>-<stamp>.jsonl)")
    ap.add_argument("--hz", type=float, default=None, help="feed rate in source time (default events_hz)")
    ap.add_argument("--every", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--learn", action="store_true", help="learn the people of the clip first (two passes)")
    ap.add_argument("--gallery", action="store_true", help="start from a read-only copy of the real gallery")
    ap.add_argument("--places", help="places file or slug ('none' = no places; default: the clip's own)")
    ap.add_argument("--scene", action="store_true", help="run the object detector at scene_hz")
    ap.add_argument("--trace", action="store_true", help="per-person pitch / head-down / posture lines at 1 Hz")
    ap.add_argument("--verbose", action="store_true", help="also print debug events (identity notes)")
    ap.add_argument("--quiet", action="store_true", help="do not print the timeline while replaying")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    if not a.synthetic and not a.clip:
        ap.error("a clip (or --synthetic) is required")
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("faceengine").setLevel(logging.ERROR)
    from faceengine.config import Config
    from faceengine.redact import mask_text
    cfg = Config()
    for kv in a.set:
        k, _, v = kv.partition("=")
        try:
            cfg.set(k.strip(), v)
        except (KeyError, ValueError) as e:
            print(f"bad --set {mask_text(kv)!r}: {e}", file=sys.stderr)
            return 2
    if a.synthetic:
        out = Path(a.out) if a.out else default_out(cfg, "synthetic")
        placement = None
        if a.places and a.places.lower() != "none":
            placement = load_placement(resolve_places(cfg, a.places, ReplaySource("synthetic.mp4")))
        rep = replay_synthetic(cfg, a.seconds, a.hz, out, echo=not a.quiet, verbose=a.verbose, trace=a.trace,
                               placement=placement)
        header = [f"# synthetic replay, {a.seconds:g} s"]
    else:
        if not Path(a.clip).is_file():
            print(f"no such clip: {mask_text(a.clip)}", file=sys.stderr)
            return 2
        rep = replay_clip(a.clip, cfg, a)
        out = rep.writer.path if rep.writer is not None else None
        header = [f"# replay of {Path(a.clip).name}"]
    for line in rep.timeline.summary():
        print(line)
    tl = write_timeline(rep, out, header)
    if out is not None:
        print(f"jsonl: {out}  ({rep.writer.written if rep.writer else 0} events)")
    if tl is not None:
        print(f"timeline: {tl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

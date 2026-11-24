"""WP8: the read-only web viewer (docs/EXTENSIONS_SPEC.md §13.5, §19.4) and the annotated frame. CPU-only: a
WebServer on 127.0.0.1 port 0 with a stub Services (FakeEngine, a real EventBus + RingSink, an in-memory
EventStore). Never binds a non-loopback address.

Run: .venv\\Scripts\\python.exe tests\\test_http.py
"""
from __future__ import annotations

import http.client
import json
import logging
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine.config import Config  # noqa: E402
from faceengine.events.bus import EventBus  # noqa: E402
from faceengine.events.sinks import RingSink  # noqa: E402
from faceengine.events.stats import EventStore  # noqa: E402
from faceengine.scene.types import Landmark, Placement, SceneObject, SceneResult, StaticVocab  # noqa: E402
from faceengine.service.annotate import draw_small  # noqa: E402
from faceengine.service.http import WebServer, is_loopback  # noqa: E402
from fakes import FakeCam, FakeEngine, mk_res, mk_view, textured  # noqa: E402


# ---------------------------------------------------------------------------------------------- stubs
class StubHealth:
    def __init__(self):
        self.state = "ok"
        self.reasons: list[str] = []

    def snapshot(self) -> dict:
        return {"ok": self.state != "failed", "state": self.state, "reasons": list(self.reasons), "run": "r",
                "camera": {"name": "Camera 0"}, "pipeline": {"fps": 25.0}}

    def fatal_for(self) -> float:
        return 0.0


class Rig:
    """A started WebServer + bus around a FakeEngine. Use as a context manager."""

    def __init__(self, token: str = "", max_streams: int = 3, **svc_over):
        self.cfg = Config()
        self.cfg.http_max_streams = max_streams
        self.cfg.web_fps = 20.0
        self.cam = FakeCam()
        self.engine = FakeEngine(self.cam)
        self.bus = EventBus(self.cfg, "20261124-120000-1")
        self.ring = RingSink(self.cfg)
        self.bus.add_sink(self.ring)
        self.store = EventStore(self.cfg, path=":memory:")
        self.health = StubHealth()
        self.svc = SimpleNamespace(engine=self.engine, bus=self.bus, ring=self.ring, health=self.health,
                                   store=self.store, places=None, scene=None, vocab=StaticVocab(["door", "cup"]),
                                   rebuilder=None, feed=None)
        for k, v in svc_over.items():
            setattr(self.svc, k, v)
        self.web = WebServer(self.cfg, self.svc, host="127.0.0.1", port=0, token=token)

    def __enter__(self) -> "Rig":
        self.bus.start()
        self.web.start()
        self.base = f"http://127.0.0.1:{self.web.port}"
        return self

    def __exit__(self, *exc) -> None:
        self.web.stop()
        self.bus.stop()
        self.store.close()
        assert not self.web.is_alive()

    def get(self, path: str, headers: dict | None = None, timeout: float = 5.0) -> tuple[int, dict, bytes]:
        req = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def stream(self, path: str, headers: dict | None = None, timeout: float = 5.0):
        conn = http.client.HTTPConnection("127.0.0.1", self.web.port, timeout=timeout)
        conn.request("GET", path, headers=headers or {})
        return conn, conn.getresponse()

    def publish_frame(self, wh=(1280, 720)):
        frame = textured(1, wh)
        return self.engine.publish(mk_res(1.0, [mk_view(1, ident=1, x=400, y=420, scale=500)], frame=frame, wh=wh))


def read_sse(resp, n: int, timeout: float = 5.0) -> list[dict]:
    """The next n SSE messages as {"id", "event", "data"} (comments skipped)."""
    out: list[dict] = []
    cur: dict = {}
    end = time.monotonic() + timeout
    while len(out) < n:
        if time.monotonic() > end:
            raise AssertionError(f"only {len(out)} of {n} SSE messages: {out}")
        line = resp.readline()
        if not line:
            raise AssertionError(f"SSE stream closed after {len(out)} messages")
        line = line.decode("utf-8").rstrip("\r\n")
        if not line:
            if "data" in cur:
                out.append(cur)
            cur = {}
            continue
        if line.startswith(":") or line.startswith("retry:"):
            continue
        k, _, v = line.partition(": ")
        cur[k] = json.loads(v) if k == "data" else v
    return out


# ---------------------------------------------------------------------------------------------- tests
def test_is_loopback():
    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1") and is_loopback("[::1]")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.168.1.5") and not is_loopback("")


def test_healthz_200_then_503_and_api_health():
    with Rig() as r:
        code, hdr, body = r.get("/healthz")
        assert code == 200 and json.loads(body) == {"ok": True, "state": "ok", "reasons": []}
        assert hdr.get("Cache-Control") == "no-store"
        r.health.state, r.health.reasons = "failed", ["detect thread is not running"]
        code, _, body = r.get("/healthz")
        assert code == 503 and json.loads(body)["reasons"] == ["detect thread is not running"]
        code, _, body = r.get("/api/health")
        d = json.loads(body)
        assert code == 200 and d["state"] == "failed" and d["http"]["requests"] >= 3 and "mjpeg" in d["http"]


def test_index_404_405():
    with Rig() as r:
        code, hdr, body = r.get("/")
        assert code == 200 and b"<title>Face Engine</title>" in body and hdr["Content-Type"].startswith("text/html")
        assert b"stream.mjpg" in body and b"EventSource" in body
        assert r.get("/nope")[0] == 404
        conn = http.client.HTTPConnection("127.0.0.1", r.web.port, timeout=5)
        conn.request("POST", "/api/events", body=b"{}")
        resp = conn.getresponse()
        assert resp.status == 405 and resp.getheader("Allow") == "GET"
        conn.close()


def test_sse_live_and_replay():
    with Rig() as r:
        conn, resp = r.stream("/events")
        try:
            assert resp.status == 200 and resp.getheader("Content-Type").startswith("text/event-stream")
            time.sleep(0.1)                                          # the handler subscribes before replying
            r.bus.emit("person_entered_view", subject="id:1", identity=1, name="Alice")
            r.bus.emit("identity_note", level="debug", data={"text": "hidden"})   # debug: not sent
            r.bus.emit("zone_entered", subject="id:1", name="Alice", place="z1", place_name="Couch")
            msgs = read_sse(resp, 2)
        finally:
            resp.close()
            conn.close()
        a, b = msgs
        assert a["event"] == "person_entered_view" and a["data"]["name"] == "Alice"
        assert a["data"]["title"] == "Alice came into view" and a["data"]["category"] == "presence"
        assert int(a["id"]) == a["data"]["seq"] == 1 and a["data"]["run"] == "20261124-120000-1"
        assert b["event"] == "zone_entered" and int(b["id"]) == 3 and b["data"]["title"] == "Alice entered Couch"
        # Last-Event-ID replays what came after it from the ring
        conn, resp = r.stream("/events", {"Last-Event-ID": "1"})
        try:
            got = read_sse(resp, 1)
            assert got[0]["id"] == "3", got
            r.bus.emit("person_left_view", subject="id:1", name="Alice", duration=5.0)
            got = read_sse(resp, 1)
            assert got[0]["event"] == "person_left_view" and got[0]["id"] == "4", got   # no duplicate of 3
        finally:
            resp.close()
            conn.close()
        # an id above the newest seq (the service restarted): the whole ring; ?plain=1 drops "event:"
        conn, resp = r.stream("/events?plain=1&lastEventId=999")
        try:
            got = read_sse(resp, 3)
            assert [m["id"] for m in got] == ["1", "3", "4"] and all("event" not in m for m in got), got
        finally:
            resp.close()
            conn.close()
        code, _, body = r.get("/api/events?since=1&limit=10")
        d = json.loads(body)
        assert code == 200 and [e["seq"] for e in d["events"]] == [2, 3, 4] and d["last_seq"] == 4
        assert d["events"][1]["title"] == "Alice entered Couch"
        assert r.get("/api/events?since=x")[0] == 400


def test_snapshot_and_mjpeg():
    with Rig(max_streams=1) as r:
        assert r.get("/snapshot.jpg")[0] == 503                       # no frame yet
        r.publish_frame()
        code, hdr, body = r.get("/snapshot.jpg")
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        assert code == 200 and hdr["Content-Type"] == "image/jpeg" and img is not None
        assert img.shape[1] == r.cfg.web_width and img.shape[0] == 540, img.shape   # resized to web_width
        conn, resp = r.stream("/stream.mjpg")
        try:
            assert resp.status == 200 and "multipart/x-mixed-replace; boundary=frame" in resp.getheader("Content-Type")
            line = resp.readline()
            assert line == b"--frame\r\n", line
            heads = {}
            while True:
                h = resp.readline().decode().strip()
                if not h:
                    break
                k, _, v = h.partition(": ")
                heads[k] = v
            assert heads["Content-Type"] == "image/jpeg"
            jpg = resp.read(int(heads["Content-Length"]))
            assert cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) is not None
            assert r.web.mjpeg.running and r.web.mjpeg.clients == 1
            assert r.get("/stream.mjpg")[0] == 503                    # http_max_streams = 1
            r.publish_frame()                                         # a new result: a new frame follows
            assert resp.readline() == b"\r\n" and resp.readline() == b"--frame\r\n"
        finally:
            resp.close()
            conn.close()
        end = time.monotonic() + 5
        while (r.web.mjpeg.clients or r.web.mjpeg.running) and time.monotonic() < end:
            time.sleep(0.05)
        assert r.web.mjpeg.clients == 0 and not r.web.mjpeg.running   # the encoder runs only with clients
        # a new client restarts the encoder
        conn, resp = r.stream("/stream.mjpg")
        try:
            assert resp.status == 200 and resp.readline() == b"--frame\r\n"
            assert r.web.mjpeg.runs == 2
        finally:
            resp.close()
            conn.close()


def test_non_loopback_needs_token():
    cfg = Config()
    svc = SimpleNamespace(engine=None, bus=None, ring=None, health=None)
    web = WebServer(cfg, svc, host="0.0.0.0", port=0, token="")
    try:
        web.start()
        raise AssertionError("served on 0.0.0.0 without a token")
    except RuntimeError as e:
        assert "token" in str(e)
    assert web.httpd is None and not web.is_alive()


def test_token_required():
    with Rig(token="s3cret") as r:
        assert r.get("/healthz")[0] == 401
        assert r.get("/healthz?token=wrong")[0] == 401
        assert r.get("/healthz", {"Authorization": "Bearer nope"})[0] == 401
        assert r.get("/healthz", {"Authorization": "Bearer s3cret"})[0] == 200
        assert r.get("/healthz?token=s3cret")[0] == 200
        conn, resp = r.stream("/events?token=s3cret")
        try:
            assert resp.status == 200
        finally:
            resp.close()
            conn.close()


def test_host_header_guard_without_token():
    with Rig() as r:                                                 # DNS rebinding: a foreign Host is refused
        for host in ("evil.example", "evil.example:8765", "127.0.0.1.evil.example", "[::2]", "bad:port:x"):
            code, _, body = r.get("/snapshot.jpg", {"Host": host})
            assert code == 403, (host, code)
        assert r.get("/stream.mjpg", {"Host": "evil.example"})[0] == 403
        assert r.get("/api/events", {"Host": "evil.example"})[0] == 403
        for host in (f"127.0.0.1:{r.web.port}", f"localhost:{r.web.port}", "localhost", "LOCALHOST.",
                     f"[::1]:{r.web.port}"):
            assert r.get("/healthz", {"Host": host})[0] == 200, host
        conn = http.client.HTTPConnection("127.0.0.1", r.web.port, timeout=5)   # no Host header: not a browser
        conn.putrequest("GET", "/healthz", skip_host=True)
        conn.endheaders()
        assert conn.getresponse().status == 200
        conn.close()
    with Rig(token="s3cret") as r:                                   # with a token, the token is the guard
        assert r.get("/healthz?token=s3cret", {"Host": "cam.example"})[0] == 200
        assert r.get("/healthz", {"Host": "cam.example"})[0] == 401
    web = WebServer(Config(), SimpleNamespace(), host="127.0.0.2", port=0, token="")
    assert web.host_allowed("127.0.0.2:8765") and web.host_allowed("localhost")
    assert not web.host_allowed("myhost.lan:8765") and not web.host_allowed("")


def test_slow_client_does_not_block_the_bus():
    with Rig() as r:
        conn, resp = r.stream("/events")                             # never read: its socket buffer fills up
        try:
            assert resp.status == 200
            time.sleep(0.1)
            n = 20000
            t0 = time.perf_counter()
            for i in range(n):
                r.bus.emit("identity_note", data={"text": "x" * 200, "i": i})
            emit_s = time.perf_counter() - t0
            end = time.monotonic() + 10
            while r.bus.seq + r.bus.dropped < n and time.monotonic() < end:
                time.sleep(0.02)
            assert emit_s < 1.0, emit_s
            assert r.bus.seq + r.bus.dropped == n, (r.bus.seq, r.bus.dropped)   # the bus thread kept delivering
            assert r.get("/healthz")[0] == 200                       # and the server still answers
        finally:
            resp.close()
            conn.close()


def test_api_stats_vocab_places():
    lm = Landmark("z1", "Couch", "couch", np.float32([[0.1, 0.5], [0.4, 0.5], [0.4, 0.9], [0.1, 0.9]]))
    pl = Placement(3, "cam-camera-0", np.eye(3), False, "ok", polys={"z1": lm.poly}, landmarks=(lm,))
    places = SimpleNamespace(scene="cam-camera-0", placement=lambda mirror: pl, landmarks=lambda: [lm],
                             status=lambda: "ok")
    with Rig(places=places) as r:
        code, _, body = r.get("/api/stats")
        d = json.loads(body)
        assert code == 200 and d["boards"] == {} and "day" in d and "quiet day" in d["text"]
        code, _, body = r.get("/api/stats?metric=phone_minutes&days=7")
        d = json.loads(body)
        assert code == 200 and d["metric"] == "phone_minutes" and d["board"] == [] and d["days"] == 7
        assert r.get("/api/stats?metric=nope")[0] == 404
        assert r.get("/api/stats?day=yesterday")[0] == 400
        code, _, body = r.get("/api/vocab")
        d = json.loads(body)
        assert code == 200 and d["active"] == ["door", "cup"] and [e["name"] for e in d["entries"]] == ["door", "cup"]
        assert d["hash"] and d["scene"]["state"] == "off"
        code, _, body = r.get("/api/places")
        d = json.loads(body)
        assert code == 200 and d["placement"]["status"] == "ok" and d["placement"]["places"][0]["name"] == "Couch"
        assert d["placement"]["places"][0]["poly"][0] == [0.1, 0.5] and d["landmarks"][0]["kind"] == "couch"
    with Rig(vocab=None, store=None) as r:
        assert r.get("/api/vocab")[0] == 503 and r.get("/api/stats")[0] == 503 and r.get("/api/places")[0] == 503


def test_draw_small_resizes_first_and_draws():
    frame = textured(3, (1920, 1080))
    before = frame.copy()
    cam = FakeCam()
    res = mk_res(10.0, [mk_view(1, ident=1, x=600, y=600), mk_view(2, anon=4, x=1400, y=600)], src=cam, frame=frame)
    door = Landmark("d1", "Front door", "door", np.float32([[0.6, 0.1], [0.8, 0.1], [0.8, 0.9], [0.6, 0.9]]),
                    line=np.float32([[0.6, 0.9], [0.8, 0.9]]), crossing=True)
    pl = Placement(1, "s", np.eye(3), False, "ok", polys={"d1": door.poly}, lines={"d1": door.line},
                   landmarks=(door,))
    scene = SceneResult(id(cam), 1, 9.5, time.time(), (1920, 1080),
                        (SceneObject("cup", 0.8, np.float32([0.1, 0.1, 0.2, 0.2])),), 5.0)
    img = draw_small(res, pl, scene, width=960, active={"id:1": frozenset({"phone_use"})})
    assert img.shape == (540, 960, 3) and np.array_equal(frame, before)          # a new image; frame untouched
    plain = cv2.resize(before, (960, 540), interpolation=cv2.INTER_AREA)
    diff = np.abs(img.astype(int) - plain.astype(int)).sum(axis=2) > 30
    assert diff[54:108, 96:192].any()                                            # the cup box
    assert diff[50:490, 576:768].mean() > 0.05                                   # the door zone fill + outline
    stale = SceneResult(id(cam), 1, 1.0, time.time(), (1920, 1080), scene.objects, 5.0)   # 9 s old: not drawn
    img2 = draw_small(res, None, stale, width=960)
    d2 = np.abs(img2.astype(int) - plain.astype(int)).sum(axis=2) > 30
    assert not d2[60:100, 100:190].any()
    assert draw_small(SimpleNamespace(frame=None), None, None) is None
    small = textured(4, (640, 360))
    assert draw_small(mk_res(0.0, [], frame=small, src=cam), None, None, width=960).shape == (360, 640, 3)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname).1s %(name)s: %(message)s")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)

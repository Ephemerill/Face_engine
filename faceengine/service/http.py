"""The read-only web viewer: stdlib ThreadingHTTPServer on thread "http" (docs/EXTENSIONS_SPEC.md §13.5, §19.4).

    web = WebServer(cfg, services)          # binds http_host:http_port (port 0 = any free port, tests)
    web.start() ... web.url ... web.stop()

    GET /                 web/index.html (live MJPEG, event feed, health pill, today's boards, objects)
    GET /healthz          200 {ok, state, reasons}; 503 when the state is failed
    GET /api/health       the full HealthMonitor snapshot
    GET /events           SSE: "id: <seq>", "event: <type>", "data: <json>"; Last-Event-ID (or ?lastEventId=) replays
                          from the RingSink (an id above the ring's newest seq = a new run: the whole ring); one
                          Subscription(256) per client, whose overflow sends ": dropped N"; keepalive every 15 s;
                          ?plain=1 leaves out the "event:" line (every type arrives as "message"); ?debug=1 also
                          sends debug-level events. Payloads are Event.to_dict() + "title" + "category".
    GET /api/events       ?since=&limit= (ring, capped at 500)
    GET /api/stats        ?day=&metric=&days= (EventStore: one leaderboard, or the daily summary)
    GET /api/places       the current Placement (display-normalised) and the stored landmark list
    GET /api/vocab        the object vocabulary (read-only) + rebuild / detector state
    GET /snapshot.jpg     the newest annotated frame
    GET /stream.mjpg      multipart/x-mixed-replace; boundary=frame; at most http_max_streams clients (others: 503)

Security: there are no mutating endpoints. A non-loopback host requires a token (http_token or the environment
variable FACEENGINE_HTTP_TOKEN; the server refuses to start without one). When a token is set every request must
carry it as `Authorization: Bearer <token>` or `?token=` (an <img> / EventSource cannot send headers); it is
compared with hmac.compare_digest and never logged. Without a token (loopback only) the Host header must name a
loopback address or http_host, else 403 (a DNS-rebinding guard). Each request runs in its own try/except; sockets time out
after 10 s, so a stuck client only ever costs its own thread.

MjpegEncoder (thread "mjpeg") runs only while at least one stream client is connected: at web_fps it takes the
newest engine.result (skipping one it already encoded), annotates it (annotate.draw_small: resize first) and
encodes ONE JPEG that every client shares through a Condition.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ..events.model import EVENT_TYPES, render_title
from ..redact import mask_text
from .annotate import annotated_jpeg, placement_of

log = logging.getLogger("faceengine.http")

WEB_DIR = Path(__file__).resolve().parent / "web"
TOKEN_ENV = "FACEENGINE_HTTP_TOKEN"
SOCKET_TIMEOUT_S = 10.0
SSE_KEEPALIVE_S = 15.0
SSE_MAXLEN = 256
SSE_MAX_CLIENTS = 32
MJPEG_RESEND_S = 5.0          # without new frames, the last one is sent again this often
EVENTS_LIMIT = 500
_ABORTS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout, TimeoutError)


def is_loopback(host: str) -> bool:
    h = str(host or "").strip().strip("[]").lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _json_default(o: Any):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def dumps(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=_json_default).encode("utf-8")


def _arr(a) -> list | None:
    if a is None:
        return None
    try:
        return [[round(float(x), 5) for x in row] for row in a]
    except TypeError:
        return None


# ---------------------------------------------------------------------------------------------- mjpeg
class MjpegEncoder:
    """Shared JPEG producer for /stream.mjpg (see the module docstring). Clients call add_client() (False when
    http_max_streams are connected), start_seq(), then wait(last, timeout) in a loop, and remove_client()."""

    def __init__(self, cfg, services, max_clients: int | None = None, fps: float | None = None):
        self.cfg = cfg
        self.services = services
        self.max_clients = int(max_clients if max_clients is not None else getattr(cfg, "http_max_streams", 3))
        self.fps = float(fps if fps is not None else getattr(cfg, "web_fps", 5.0))
        self.cond = threading.Condition()
        self.clients = 0
        self.jpeg: bytes | None = None
        self.seq = 0
        self.frames = 0
        self.encode_ms = 0.0
        self.runs = 0                              # encoder thread starts (it stops when the last client leaves)
        self._res = None
        self._thread: threading.Thread | None = None
        self._halt = threading.Event()
        self._last_err = -1e18

    # ------------------------------------------------------------------ clients
    def add_client(self) -> bool:
        with self.cond:
            if self._halt.is_set() or self.clients >= self.max_clients:
                return False
            self.clients += 1
            if self._thread is None:
                t = threading.Thread(target=self._loop, name="mjpeg", daemon=True)
                self._thread = t
                self.runs += 1
                t.start()
            return True

    def remove_client(self) -> None:
        with self.cond:
            self.clients = max(0, self.clients - 1)
            self.cond.notify_all()

    def start_seq(self) -> int:
        """The `last` a new client starts from: the cached frame (if any) is sent at once."""
        with self.cond:
            return self.seq - 1 if self.jpeg is not None else self.seq

    def wait(self, last: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        """(seq, jpeg) once a frame newer than `last` exists, or the current pair after `timeout` / stop."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last or self._halt.is_set(), timeout)
            return self.seq, self.jpeg

    def stop(self) -> None:
        self._halt.set()
        with self.cond:
            self.cond.notify_all()
            t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(2.0)

    @property
    def running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    # ------------------------------------------------------------------ frames
    def _engine_result(self):
        eng = getattr(self.services, "engine", None)
        return getattr(eng, "result", None) if eng is not None else None

    def render(self, res) -> bytes | None:
        t0 = time.perf_counter()
        jpg = annotated_jpeg(res, self.services, self.cfg)
        ms = (time.perf_counter() - t0) * 1000.0
        self.encode_ms = ms if self.frames == 0 else 0.9 * self.encode_ms + 0.1 * ms
        return jpg

    def snapshot(self) -> bytes | None:
        """The newest annotated frame: the shared JPEG when it is of the newest result, else encoded now."""
        res = self._engine_result()
        if res is None:
            return None
        with self.cond:
            if res is self._res and self.jpeg is not None:
                return self.jpeg
        return annotated_jpeg(res, self.services, self.cfg)

    def _loop(self) -> None:
        me = threading.current_thread()
        period = 1.0 / max(0.1, self.fps)
        try:
            while not self._halt.is_set():
                with self.cond:
                    if self.clients <= 0:
                        # give up the slot under the same lock add_client() takes: a client arriving now starts a
                        # new encoder instead of finding this exiting one
                        if self._thread is me:
                            self._thread = None
                        return
                t0 = time.perf_counter()
                res = self._engine_result()
                if res is not None and res is not self._res and getattr(res, "frame", None) is not None:
                    try:
                        jpg = self.render(res)
                    except Exception:
                        jpg = None
                        now = time.monotonic()
                        if now - self._last_err >= 30.0:
                            self._last_err = now
                            log.exception("mjpeg frame failed")
                    with self.cond:
                        self._res = res
                        if jpg is not None:
                            self.jpeg = jpg
                            self.seq += 1
                            self.frames += 1
                            self.cond.notify_all()
                self._halt.wait(max(0.005, period - (time.perf_counter() - t0)))
        finally:
            with self.cond:
                if self._thread is me:
                    self._thread = None

    def stats(self) -> dict:
        return {"clients": self.clients, "frames": self.frames, "encode_ms": round(self.encode_ms, 2),
                "running": self.running}


# ---------------------------------------------------------------------------------------------- server
class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"     # on Windows SO_REUSEADDR lets a second process bind the same port
    request_queue_size = 16
    app: "WebServer"

    def handle_error(self, request, client_address):   # a client that went away is not an error worth a traceback
        log.debug("http request from %s failed", client_address, exc_info=True)


class _Server6(_Server):
    address_family = socket.AF_INET6


class WebServer(threading.Thread):
    """See the module docstring. `services` is duck-typed: .engine .bus .ring .health .store .scene .places .vocab
    .rebuilder .feed (any may be None; the endpoints that need a missing piece answer 503)."""

    def __init__(self, cfg, services, host: str | None = None, port: int | None = None, token: str | None = None):
        super().__init__(name="http", daemon=True)
        self.cfg = cfg
        self.services = services
        self.host = str(host if host is not None else getattr(cfg, "http_host", "127.0.0.1"))
        self.req_port = int(port if port is not None else getattr(cfg, "http_port", 8765))
        if token is None:
            token = str(getattr(cfg, "http_token", "") or "") or os.environ.get(TOKEN_ENV, "")
        self.token = str(token or "")
        self.port = 0
        self.httpd: _Server | None = None
        self.mjpeg = MjpegEncoder(cfg, services)
        self.stopping = threading.Event()
        self.keepalive_s = SSE_KEEPALIVE_S
        self.sse_clients = 0
        self.requests = 0
        self.errors = 0
        self._lock = threading.Lock()
        self._index: bytes | None = None

    # ------------------------------------------------------------------ lifecycle
    def bind(self) -> None:
        if self.httpd is not None:
            return
        if not is_loopback(self.host) and not self.token:
            raise RuntimeError(f"refusing to serve on non-loopback host {self.host!r} without a token "
                               f"(set http_token or the {TOKEN_ENV} environment variable)")
        cls = _Server6 if ":" in self.host.strip("[]") else _Server
        httpd = cls((self.host.strip("[]"), self.req_port), _Handler)
        httpd.app = self
        self.httpd = httpd
        self.port = int(httpd.server_address[1])

    def start(self) -> None:
        """Bind (raising on failure, e.g. the port is taken or a token is missing), then serve on thread "http"."""
        self.bind()
        super().start()
        log.info("web viewer on %s%s", self.url, " (token required)" if self.token else "")

    def run(self) -> None:
        try:
            self.httpd.serve_forever(poll_interval=0.25)
        except Exception:
            log.exception("http server stopped with an error")

    def stop(self, timeout: float = 2.0) -> None:
        self.stopping.set()
        self.mjpeg.stop()
        httpd = self.httpd
        if httpd is not None:
            try:
                if self.is_alive():
                    httpd.shutdown()
                httpd.server_close()
            except Exception:
                log.exception("http server shutdown failed")
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    @property
    def url(self) -> str:
        h = self.host.strip("[]")
        if h in ("", "0.0.0.0", "::"):
            h = "127.0.0.1"
        if ":" in h:
            h = f"[{h}]"
        return f"http://{h}:{self.port}/"

    def stats(self) -> dict:
        return {"url": self.url, "requests": self.requests, "errors": self.errors, "sse_clients": self.sse_clients,
                "mjpeg": self.mjpeg.stats()}

    # ------------------------------------------------------------------ helpers for the handler
    def host_allowed(self, host_header: str | None) -> bool:
        """DNS-rebinding guard. Without a token, a request whose Host header names anything but a loopback address
        or the configured http_host is refused (a page on evil.example resolving to 127.0.0.1 must not read the
        camera). With a token the token is the guard. A request without a Host header is not from a browser."""
        if self.token or host_header is None:
            return True
        try:
            name = urlsplit("//" + host_header.strip()).hostname or ""
        except ValueError:
            return False
        name = name.rstrip(".").lower()
        if not name:
            return False
        return is_loopback(name) or name == self.host.strip().strip("[]").lower()

    def authorized(self, auth: str | None, query: dict) -> bool:
        if not self.token:
            return True
        want = self.token.encode("utf-8")
        if auth and auth.startswith("Bearer "):
            if hmac.compare_digest(auth[7:].strip().encode("utf-8"), want):
                return True
        for t in query.get("token", []):
            if hmac.compare_digest(str(t).encode("utf-8"), want):
                return True
        return False

    def index_html(self) -> bytes:
        if self._index is None:
            try:
                self._index = (WEB_DIR / "index.html").read_bytes()
            except OSError:
                self._index = b"<!doctype html><title>Face Engine</title><p>web/index.html is missing.</p>"
        return self._index

    def sse_acquire(self) -> bool:
        with self._lock:
            if self.sse_clients >= SSE_MAX_CLIENTS:
                return False
            self.sse_clients += 1
            return True

    def sse_release(self) -> None:
        with self._lock:
            self.sse_clients = max(0, self.sse_clients - 1)


def _q1(q: dict, key: str, default=None):
    v = q.get(key)
    return v[0] if v else default


class _Handler(BaseHTTPRequestHandler):
    server_version = "FaceEngine/1"
    sys_version = ""
    timeout = SOCKET_TIMEOUT_S
    protocol_version = "HTTP/1.0"              # streams end with the connection; no chunking needed
    server: _Server

    # ------------------------------------------------------------------ plumbing
    def log_message(self, format, *args):      # noqa: A002 (BaseHTTPRequestHandler API)
        return                                  # the request line can carry ?token=: never logged

    def _headers(self, code: int, ctype: str, length: int | None = None, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _body(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self._headers(code, ctype, len(body), extra)
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._body(code, dumps(obj), "application/json; charset=utf-8")

    def _err(self, code: int, msg: str) -> None:
        self._json(code, {"error": msg})

    def do_GET(self):                          # noqa: N802 (BaseHTTPRequestHandler API)
        app = self.server.app
        app.requests += 1
        try:
            u = urlsplit(self.path)
            q = parse_qs(u.query, keep_blank_values=True)
            if not app.host_allowed(self.headers.get("Host")):
                self._err(403, "forbidden host")
                return
            if not app.authorized(self.headers.get("Authorization"), q):
                self._body(401, dumps({"error": "unauthorized"}), "application/json; charset=utf-8",
                           {"WWW-Authenticate": "Bearer"})
                return
            fn = _ROUTES.get(u.path.rstrip("/") or "/")
            if fn is None:
                self._err(404, "not found")
                return
            fn(self, q)
        except _ABORTS:
            pass
        except Exception:
            app.errors += 1
            log.exception("http %s failed", urlsplit(self.path).path)
            try:
                self._err(500, "internal error")
            except Exception:
                pass

    def _not_allowed(self):
        self.server.app.requests += 1
        try:
            self._body(405, dumps({"error": "read-only API"}), "application/json; charset=utf-8", {"Allow": "GET"})
        except _ABORTS:
            pass

    do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _not_allowed   # noqa: N815

    @property
    def svc(self):
        return self.server.app.services

    # ------------------------------------------------------------------ routes
    def r_index(self, q):
        self._body(200, self.server.app.index_html(), "text/html; charset=utf-8")

    def r_healthz(self, q):
        h = getattr(self.svc, "health", None)
        if h is None:
            self._json(503, {"ok": False, "state": "unknown", "reasons": ["health monitor not running"]})
            return
        s = h.snapshot()
        state = s.get("state", "unknown")
        self._json(503 if state == "failed" else 200,
                   {"ok": state != "failed", "state": state, "reasons": list(s.get("reasons", []))})

    def r_health(self, q):
        h = getattr(self.svc, "health", None)
        if h is None:
            self._err(503, "health monitor not running")
            return
        s = dict(h.snapshot())
        web = self.server.app
        s["http"] = web.stats()
        self._json(200, s)

    def r_api_events(self, q):
        ring = getattr(self.svc, "ring", None)
        if ring is None:
            self._err(503, "events are off")
            return
        try:
            limit = max(1, min(EVENTS_LIMIT, int(_q1(q, "limit", EVENTS_LIMIT))))
            since = _q1(q, "since")
            evs = ring.since(int(since), limit) if since not in (None, "") else ring.last(limit)
        except ValueError:
            self._err(400, "since and limit must be integers")
            return
        bus = getattr(self.svc, "bus", None)
        self._json(200, {"run": getattr(bus, "run_id", ""), "last_seq": ring.last_seq,
                         "events": [event_view(e) for e in evs]})

    def r_stats(self, q):
        store = getattr(self.svc, "store", None)
        if store is None:
            self._err(503, "the event store is off")
            return
        from ..events.stats import get_metric, parse_day
        day = _q1(q, "day") or None
        try:
            d = parse_day(day)
            days = max(1, min(366, int(_q1(q, "days", 1) or 1)))
        except ValueError:
            self._err(400, "day must be YYYY-MM-DD and days an integer")
            return
        metric = _q1(q, "metric")
        if metric:
            try:
                m = get_metric(metric)
            except KeyError:
                self._err(404, f"unknown metric {metric!r}")
                return
            rows = store.leaderboard(m, d, days)
            self._json(200, {"day": d.isoformat(), "days": days, "metric": m.name, "title": m.label, "unit": m.unit,
                             "board": [{"subject": s, "name": n, "value": v} for s, n, v in rows]})
            return
        out = dict(store.daily_summary(d))
        out["day"] = d.isoformat()
        self._json(200, out)

    def r_places(self, q):
        svc = self.svc
        places = getattr(svc, "places", None)
        eng = getattr(svc, "engine", None)
        res = getattr(eng, "result", None) if eng is not None else None
        if places is None and getattr(svc, "scene", None) is None:
            self._err(503, "places are off")
            return
        pl = placement_of(svc, res if res is not None else SimpleNamespace(src=getattr(eng, "camera", None)))
        out: dict[str, Any] = {"scene": getattr(places, "scene", "") if places is not None else "",
                               "placement": None, "landmarks": []}
        if pl is not None:
            out["placement"] = {
                "scene": pl.scene, "version": pl.version, "status": pl.status, "mirror": pl.mirror,
                "places": [{"id": lm.id, "name": lm.name, "kind": lm.kind, "poly": _arr(pl.polys.get(lm.id)),
                            "line": _arr(pl.lines.get(lm.id)), "inside": lm.inside, "anchor": lm.anchor,
                            "zone": lm.zone, "crossing": lm.crossing, "dwell_s": lm.dwell_s,
                            "needs_review": lm.needs_review} for lm in pl.landmarks]}
        if places is not None:
            try:
                out["landmarks"] = [lm.to_dict() for lm in places.landmarks()]
                out["status"] = places.status()
            except Exception:
                log.exception("places listing failed")
        self._json(200, out)

    def r_vocab(self, q):
        svc = self.svc
        vocab = getattr(svc, "vocab", None)
        scene = getattr(svc, "scene", None)
        rb = getattr(svc, "rebuilder", None)
        if vocab is None:
            self._err(503, "the object vocabulary is unavailable")
            return
        out: dict[str, Any] = {"entries": [], "active": [], "hash": "", "state": None,
                               "scene": {"state": "off", "reason": "object detection is off"}}
        fn = getattr(vocab, "entries", None)
        if callable(fn):
            out["entries"] = list(fn())
        try:
            out["active"] = list(vocab.active()[0])
            out["hash"] = vocab.active_hash()
        except Exception:
            log.exception("vocabulary state unavailable")
        if rb is not None:
            try:
                out["state"] = rb.status()
            except Exception:
                log.exception("vocabulary rebuild state unavailable")
        if scene is not None:
            try:
                out["scene"] = scene.health() if hasattr(scene, "health") else {"state": getattr(scene, "state", "")}
            except Exception:
                log.exception("scene state unavailable")
        self._json(200, out)

    def r_snapshot(self, q):
        jpg = self.server.app.mjpeg.snapshot()
        if jpg is None:
            self._err(503, "no frame yet")
            return
        self._body(200, jpg, "image/jpeg")

    def r_stream(self, q):
        app = self.server.app
        enc = app.mjpeg
        if getattr(self.svc, "engine", None) is None:
            self._err(503, "no engine")
            return
        if not enc.add_client():
            self._err(503, f"too many video streams (max {enc.max_clients})")
            return
        try:
            self._headers(200, "multipart/x-mixed-replace; boundary=frame", None, {"Pragma": "no-cache"})
            last = enc.start_seq()
            last_write = time.monotonic()
            while not app.stopping.is_set():
                seq, jpg = enc.wait(last, 1.0)
                now = time.monotonic()
                if jpg is None or seq <= last:
                    # no new frame (a paused file, a stalled camera): notice a viewer that went away, and resend
                    # the frame now and then so the browser (and any proxy) keeps the stream open
                    if self._peer_closed():
                        return
                    if jpg is None or now - last_write < MJPEG_RESEND_S:
                        continue
                last = seq
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                self.wfile.flush()
                last_write = now
        finally:
            enc.remove_client()

    def _peer_closed(self) -> bool:
        """True when the client closed its side (the socket reads as EOF). A GET client sends nothing more, so
        readable means closed (or junk we would ignore anyway)."""
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            if not r:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def r_events(self, q):
        app = self.server.app
        svc = self.svc
        bus = getattr(svc, "bus", None)
        ring = getattr(svc, "ring", None)
        if bus is None:
            self._err(503, "events are off")
            return
        if not app.sse_acquire():
            self._err(503, "too many event streams")
            return
        sub = bus.subscribe(maxlen=SSE_MAXLEN)        # before the replay: nothing falls between the two
        try:
            debug = _q1(q, "debug", "") in ("1", "true", "yes")
            named = _q1(q, "plain", "") not in ("1", "true", "yes")
            last_id = self.headers.get("Last-Event-ID") or _q1(q, "lastEventId") or _q1(q, "since")
            self._headers(200, "text/event-stream; charset=utf-8", None, {"X-Accel-Buffering": "no"})
            self.wfile.write(b"retry: 3000\n\n")
            sent = 0
            if last_id not in (None, "") and ring is not None:
                try:
                    lid = int(str(last_id).strip())
                except ValueError:
                    lid = None
                if lid is not None:
                    cap = int(getattr(ring, "maxlen", 1000) or 1000)
                    # an id above the newest seq: the service restarted (seq restarts per run): replay everything
                    replay = ring.since(0 if lid > ring.last_seq else lid, cap)
                    chunk = []
                    for ev in replay:
                        if debug or ev.level != "debug":
                            chunk.append(_sse(ev, named))
                        sent = max(sent, ev.seq)
                    if chunk:
                        self.wfile.write("".join(chunk).encode("utf-8"))
            self.wfile.flush()
            dropped0 = sub.dropped
            last_write = time.monotonic()
            while not app.stopping.is_set() and not sub.closed:
                evs = sub.get(timeout=1.0)
                if not evs and self._peer_closed():
                    return                              # the viewer went away: free its subscription now
                out = []
                if sub.dropped != dropped0:
                    out.append(f": dropped {sub.dropped - dropped0}\n\n")
                    dropped0 = sub.dropped
                for ev in evs:
                    if ev.seq and ev.seq <= sent:
                        continue
                    sent = max(sent, ev.seq)
                    if debug or ev.level != "debug":
                        out.append(_sse(ev, named))
                now = time.monotonic()
                if not out and now - last_write >= app.keepalive_s:
                    out.append(": keepalive\n\n")
                if out:
                    self.wfile.write("".join(out).encode("utf-8"))
                    self.wfile.flush()
                    last_write = now
        finally:
            try:
                bus.unsubscribe(sub)
            except Exception:
                pass
            app.sse_release()


def event_view(ev) -> dict:
    """Event.to_dict() plus the rendered one-line `title` and the type's `category` (for the viewer page)."""
    d = ev.to_dict()
    try:
        d["title"] = render_title(ev)
        et = EVENT_TYPES.get(ev.type)
        d["category"] = et.category if et is not None else ""
    except Exception:
        d["title"] = str(getattr(ev, "type", "?"))
    return d


def _sse(ev, named: bool = True) -> str:
    """One SSE message: `id: <seq>`, `event: <type>` (left out when not `named`: the page's ?plain=1 gets every
    type as a plain "message"), `data: <json>` (one line: json.dumps escapes newlines)."""
    try:
        data = json.dumps(event_view(ev), ensure_ascii=False, separators=(",", ":"), default=_json_default)
    except Exception:
        data = json.dumps({"type": getattr(ev, "type", "?"), "seq": getattr(ev, "seq", 0),
                           "error": "unserialisable"})
    head = f"id: {int(ev.seq)}\n"
    if named:
        etype = str(getattr(ev, "type", "message")).replace("\n", " ").replace("\r", " ")
        head += f"event: {etype}\n"
    return f"{head}data: {mask_text(data)}\n\n"


_ROUTES = {
    "/": _Handler.r_index,
    "/index.html": _Handler.r_index,
    "/healthz": _Handler.r_healthz,
    "/api/health": _Handler.r_health,
    "/events": _Handler.r_events,
    "/api/events": _Handler.r_api_events,
    "/api/stats": _Handler.r_stats,
    "/api/places": _Handler.r_places,
    "/api/vocab": _Handler.r_vocab,
    "/snapshot.jpg": _Handler.r_snapshot,
    "/stream.mjpg": _Handler.r_stream,
}

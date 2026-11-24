"""Service mode: the runtime that wires the event layer to an Engine, health, the HTTP viewer and the supervisor
(docs/EXTENSIONS_SPEC.md §13, §19.4).

    runtime.py     Services, attach_services(engine, cfg, mode), run_service(cfg, args)
    health.py      HealthMonitor (thread "health"), heartbeat writer
    http.py        WebServer (thread "http"): /, /healthz, /api/*, SSE /events, MJPEG /stream.mjpg
    annotate.py    draw_small(res, placement, scene, width): the small annotated frame for the web viewer
    supervisor.py  supervise(argv): restarts `run.py --no-display` on crashes / hangs (stdlib + config.py only)
    web/index.html the viewer page

Importing this package imports nothing heavy (the modules are imported where they are used).
"""
from __future__ import annotations

VERSION = "1"

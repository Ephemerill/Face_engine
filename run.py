"""Face Engine - real-time person/face detection, tracking and recognition.

    python run.py                       # default webcam
    python run.py --source video.mp4
    python run.py --source 1 --set cam_width=1280 --set cam_height=720
    python run.py --no-display --duration 60
    python run.py --serve               # headless service + web viewer on http://127.0.0.1:8765
    python run.py --supervise --serve   # the same, restarted on crashes and hangs

Exit codes: 0 intentional end (signal, --duration, end of a video file), 1 startup failure, 2 usage or
configuration error, 3 watchdog (the service was unhealthy for watchdog_s).
"""
import argparse
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="camera index, video file or stream URL")
    ap.add_argument("--config", help="YAML file with Config overrides")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any Config field")
    ap.add_argument("--no-display", action="store_true", help="headless service mode (events, health, watchdog)")
    ap.add_argument("--duration", type=float, help="headless: stop after N seconds")
    ap.add_argument("--no-grouping", action="store_true", help="do not pool/cluster unknown faces")
    ap.add_argument("--serve", action="store_true", help="headless service with the web viewer (implies --no-display)")
    ap.add_argument("--http", type=int, metavar="PORT", help="enable the web viewer on PORT")
    ap.add_argument("--events-stdout", action="store_true", help="print one line per event on stdout (headless)")
    ap.add_argument("--no-scene", action="store_true", help="turn the object / scene detector off")
    ap.add_argument("--rules", metavar="PATH", help="rules file (default data/rules.yaml)")
    ap.add_argument("--supervise", action="store_true",
                    help="run the headless service as a child process and restart it on crashes / hangs")
    return ap


def main():
    if "--supervise" in sys.argv[1:]:          # before any heavy import: the supervisor is stdlib + config only
        from faceengine.service.supervisor import supervise
        sys.exit(supervise(sys.argv[1:]))

    from faceengine.config import Config
    a = build_parser().parse_args()

    from faceengine.logsetup import setup_logging
    from faceengine.redact import mask_text, mask_url
    cfg = Config()
    setup_logging(cfg)                    # provisional (default log_level): configuration errors reach the log
    try:
        cfg.load_settings()
        if a.config:
            cfg.load_yaml(a.config)
        for kv in a.set:
            k, _, v = kv.partition("=")
            cfg.set(k.strip(), v.strip())
    except Exception as e:                # unknown key, bad value, unreadable / malformed file: a usage error
        logging.getLogger("faceengine").error("bad configuration: %s", mask_text(str(e)))
        sys.exit(2)
    if a.source is not None:
        cfg.source = a.source
    if a.no_display or a.serve:
        cfg.display = False
    if a.no_grouping:
        cfg.group_unknowns = False
    if a.serve:
        cfg.http_enable = True
    if a.http is not None:
        cfg.http_enable = True
        cfg.http_port = int(a.http)
    if a.events_stdout:
        cfg.events_stdout = True
    if a.no_scene:
        cfg.scene_enable = False
    if a.rules:
        cfg.rules_path = str(Path(a.rules).resolve())

    setup_logging(cfg)                    # re-level from the configuration (replaces its own handlers)
    log = logging.getLogger("faceengine")
    log.info("---- starting (source=%s) ----", mask_url(cfg.source))

    if not cfg.display:
        from faceengine.service.runtime import run_service
        code = run_service(cfg, a)
        logging.shutdown()
        sys.exit(code)

    from faceengine.engine import Engine
    from faceengine.ui import App
    try:
        engine = Engine(cfg)
        engine.start()
    except Exception:
        log.exception("startup failed")
        sys.exit(1)
    services = None
    if cfg.events_enable:
        try:
            from faceengine.service.runtime import attach_services
            services = attach_services(engine, cfg, "display")
        except Exception:
            log.exception("event services failed to start; continuing without them")
    try:
        App(engine).run()
    except KeyboardInterrupt:
        pass
    finally:
        if services is not None:
            services.stop()
        engine.stop()


if __name__ == "__main__":
    main()

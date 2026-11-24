"""Face Engine - real-time person/face detection, tracking and recognition.

    python run.py                       # default webcam
    python run.py --source video.mp4
    python run.py --source 1 --set cam_width=1280 --set cam_height=720
    python run.py --no-display --duration 60
"""
import argparse
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")


def main():
    from faceengine.config import Config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="camera index, video file or stream URL")
    ap.add_argument("--config", help="YAML file with Config overrides")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any Config field")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--duration", type=float, help="headless: stop after N seconds")
    ap.add_argument("--no-grouping", action="store_true", help="do not pool/cluster unknown faces")
    a = ap.parse_args()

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
    if a.no_display:
        cfg.display = False
    if a.no_grouping:
        cfg.group_unknowns = False

    setup_logging(cfg)                    # re-level from the configuration (replaces its own handlers)
    logging.getLogger("faceengine").info("---- starting (source=%s) ----", mask_url(cfg.source))

    from faceengine.engine import Engine
    from faceengine.ui import App, run_headless
    try:
        engine = Engine(cfg)
        engine.start()
    except Exception:
        logging.getLogger("faceengine").exception("startup failed")
        sys.exit(1)
    try:
        if cfg.display:
            App(engine).run()
        else:
            run_headless(engine, a.duration)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()


if __name__ == "__main__":
    main()

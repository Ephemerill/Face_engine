"""Logging setup shared by run.py and the Qt app: a rotating file in data/ plus stderr, every line redacted.

`setup_logging` manages its own handlers (tagged `_fe`) instead of using `basicConfig`, so it can be called
twice: once provisionally before the configuration is parsed (so configuration errors reach the log file), and
again once `log_level` is known. Every handler formats through `RedactingFormatter`, so stream credentials never
reach a log line - not in a message, its arguments or a traceback (docs/EXTENSIONS_SPEC.md §5).

Several processes (the GUI, run.py, the tests' run.py subprocesses) append to the same file. On Windows a file
another process holds open cannot be renamed, so a plain RotatingFileHandler fails its rollover on every record and
drops each one; `SharedRotatingFileHandler` instead keeps appending and tries the rollover again later.
"""
from __future__ import annotations

import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import ROOT
from .redact import RedactingFormatter

LOG_FILE = ROOT / "data" / "faceengine.log"
FORMAT = "%(asctime)s %(levelname).1s %(name)s: %(message)s"
DATEFMT = "%H:%M:%S"
NOISY = ("ultralytics", "modelopt", "onnxscript")


class SharedRotatingFileHandler(RotatingFileHandler):
    """A RotatingFileHandler whose failed rollover (the file is open in another process: WinError 32) never loses
    the record: it reopens the file for appending, writes on past maxBytes, and retries after `retry_s`."""

    def __init__(self, *args, retry_s: float = 60.0, **kw):
        super().__init__(*args, **kw)
        self.retry_s = float(retry_s)
        self._retry_at = 0.0
        self.rollover_failures = 0

    def shouldRollover(self, record) -> bool:
        if time.monotonic() < self._retry_at:
            return False
        return bool(super().shouldRollover(record))

    def doRollover(self):
        try:
            super().doRollover()
        except OSError:
            self.rollover_failures += 1
            self._retry_at = time.monotonic() + self.retry_s
            if self.stream is None:                # super() closed it before the rename failed
                self.stream = self._open()


def _level(cfg, level) -> int:
    v = level if level is not None else getattr(cfg, "log_level", "INFO")
    if isinstance(v, int):
        return v
    return getattr(logging, str(v).strip().upper(), logging.INFO)


def setup_logging(cfg, log_file: str | Path | None = LOG_FILE, level: str | int | None = None) -> list[logging.Handler]:
    """(Re)configure the root logger: removes the handlers a previous call added, adds a SharedRotatingFileHandler
    (2 MB x 3, utf-8) on `log_file` (None: no file) and a StreamHandler when stderr exists (None under pythonw),
    each with a RedactingFormatter. The level is `level`, else `cfg.log_level`. Returns the handlers added."""
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_fe", False):
            root.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    fmt = RedactingFormatter(FORMAT, DATEFMT)
    added: list[logging.Handler] = []
    file_error = None
    if log_file is not None:
        try:
            p = Path(log_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            added.append(SharedRotatingFileHandler(p, maxBytes=2_000_000, backupCount=2, encoding="utf-8"))
        except OSError as e:                     # a read-only data folder must not stop the app
            file_error = e
    if sys.stderr is not None:
        added.append(logging.StreamHandler())
    for h in added:
        h.setFormatter(fmt)
        h._fe = True                             # ours: replaced by the next call
        root.addHandler(h)
    root.setLevel(_level(cfg, level))
    for noisy in NOISY:
        logging.getLogger(noisy).setLevel(logging.ERROR)
    if file_error is not None:
        logging.getLogger("faceengine").warning("could not open the log file %s: %s", log_file, file_error)
    return added

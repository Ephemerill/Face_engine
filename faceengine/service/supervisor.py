"""Supervisor: keeps `run.py --no-display` running (docs/EXTENSIONS_SPEC.md §13.4). Stdlib + config.py (+ redact.py
for the log formatter) only, so it starts instantly and never loads a model.

    python run.py --supervise --serve [other run.py flags]

- The child is [python, run.py, *argv without --supervise, --no-display], in a new process group on Windows so a
  CTRL_BREAK_EVENT reaches only it (run_service handles SIGBREAK like Ctrl+C: a clean stop, exit 0).
- Exit codes (run.py): 0 intentional end -> stop; 2 usage / config error -> stop; 3 watchdog -> restart after 2 s;
  1 startup failure and anything else (a crash, taskkill) -> restart with backoff 2 * 2^k s up to
  supervise_backoff_max_s; k resets once a child ran supervise_healthy_s.
- Hang detection: every 5 s, once supervise_boot_s have passed since the spawn, a heartbeat file (heartbeat_path,
  written every 2 s by the child's HealthMonitor, or by run_service itself while it retries a source that is down
  and when the monitor failed to build) older than supervise_hang_s means a hung child: break, wait
  shutdown_grace_s, kill, restart after 2 s (whatever exit code the killed child reports). No heartbeat from this
  child yet counts from the spawn (a hang while loading the models). An unwritable heartbeat path turns hang
  detection off (logged) instead of killing healthy children.
- The config is built as run.py builds the child's: data/settings.json, --config YAML, --set. Relative --config /
  --source files are made absolute for the child (it runs with cwd=ROOT).
- Ctrl+C / SIGTERM / SIGBREAK on the supervisor: forward a break to the child, wait, kill, return 0.
- Log: data/supervisor.log (its own RotatingFileHandler: two processes rotating one file fails on Windows), masked.
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

from ..config import ROOT, Config
from ..redact import RedactingFormatter, mask_argv, mask_text

log = logging.getLogger("faceengine.supervisor")

LOG_FILE = ROOT / "data" / "supervisor.log"
POLL_S = 5.0
WATCHDOG_DELAY_S = 2.0
STOP_CODES = (0, 2)
CREATE_NEW_PROCESS_GROUP = 0x00000200


def next_delay(code: int, uptime: float, k: int, cfg) -> float | None:
    """Seconds to wait before restarting a child that exited with `code` after `uptime` s, the k-th consecutive
    restart; None = stop supervising. Pure."""
    if code in STOP_CODES:
        return None
    if code == 3:
        return WATCHDOG_DELAY_S
    if uptime >= float(cfg.supervise_healthy_s):
        k = 0
    return float(min(float(cfg.supervise_backoff_max_s), 2.0 * 2.0 ** max(0, int(k))))


def argv_without(argv: Sequence[str], flag: str) -> list[str]:
    return [a for a in argv if a != flag]


PATH_FLAGS = ("--config", "--source")


def _abs_if_file(v: str) -> str:
    """A relative path naming an existing file, made absolute (the child runs with cwd=ROOT)."""
    try:
        p = Path(v)
        if not p.is_absolute() and p.is_file():
            return str(p.resolve())
    except (OSError, ValueError):
        pass
    return v


def child_command(argv: Sequence[str]) -> list[str]:
    args = argv_without(argv, "--supervise")
    out: list[str] = []
    i = 0
    while i < len(args):                            # --config / --source files relative to the caller's cwd
        a = args[i]
        if a in PATH_FLAGS and i + 1 < len(args):
            out += [a, _abs_if_file(args[i + 1])]
            i += 2
            continue
        flag, eq, v = a.partition("=")
        out.append(f"{flag}={_abs_if_file(v)}" if eq and flag in PATH_FLAGS else a)
        i += 1
    if "--no-display" not in out:
        out.append("--no-display")
    return [sys.executable, str(ROOT / "run.py"), *out]


def _flag_values(items: Sequence[str], flag: str) -> list[str]:
    """Values of `flag V` and `flag=V` in argv order."""
    vals = []
    for i, a in enumerate(items):
        if a == flag and i + 1 < len(items):
            vals.append(items[i + 1])
        elif a.startswith(flag + "="):
            vals.append(a[len(flag) + 1:])
    return vals


def supervisor_config(argv: Sequence[str]) -> Config:
    """Config as run.py builds it for the child: data/settings.json, then the --config YAML, then the --set
    overrides (the supervisor reads supervise_*, shutdown_grace_s, heartbeat_path). Bad values are ignored here:
    the child reports them (exit 2)."""
    cfg = Config()
    try:
        cfg.load_settings()
    except Exception:                               # noqa: BLE001 - the child reports configuration errors
        pass
    items = list(argv)
    for path in _flag_values(items, "--config")[-1:]:   # argparse keeps the last one
        try:
            cfg.load_yaml(path)
        except Exception:                           # noqa: BLE001
            pass
    for i, a in enumerate(items):
        kv = None
        if a == "--set" and i + 1 < len(items):
            kv = items[i + 1]
        elif a.startswith("--set="):
            kv = a[len("--set="):]
        if kv:
            k, _, v = kv.partition("=")
            try:
                cfg.set(k.strip(), v.strip())
            except Exception:                       # noqa: BLE001
                pass
    return cfg


def _setup_log(log_file) -> logging.Handler | None:
    if log_file is None:
        return None
    try:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        h = logging.handlers.RotatingFileHandler(p, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    except OSError:
        return None
    h.setFormatter(RedactingFormatter("%(asctime)s %(levelname).1s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(h)
    if log.level == logging.NOTSET or log.level > logging.INFO:
        log.setLevel(logging.INFO)
    return h


def _heartbeat_mtime(path) -> float | None:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def heartbeat_file(cfg) -> Path | None:
    """cfg.heartbeat_path as the child sees it (a relative path is relative to ROOT, the child's cwd)."""
    raw = str(getattr(cfg, "heartbeat_path", "") or "")
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def heartbeat_writable(path: Path) -> bool:
    """Can a heartbeat be written next to `path`? (A probe file is created and removed.)"""
    probe = path.with_name(path.name + ".probe")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(probe, "w", encoding="utf-8") as f:
            f.write("{}")
        probe.unlink()
        return True
    except OSError:
        return False


class Supervisor:
    """supervise() as an object (tests drive it with tiny timeouts)."""

    def __init__(self, argv: Sequence[str], cfg=None, cmd: Sequence[str] | None = None, poll_s: float = POLL_S,
                 log_file=LOG_FILE, clock: Callable[[], float] = time.monotonic):
        self.argv = list(argv)
        self.cfg = cfg if cfg is not None else supervisor_config(self.argv)
        self.cmd = list(cmd) if cmd is not None else child_command(self.argv)
        self.poll_s = float(poll_s)
        self.log_file = log_file
        self.clock = clock
        self.stop_evt = threading.Event()
        self.proc: subprocess.Popen | None = None
        self.spawns = 0
        self.hangs = 0
        self.codes: list[int] = []
        self.hb_file: Path | None = heartbeat_file(self.cfg)   # re-checked (writable?) when run() starts

    # ------------------------------------------------------------------ child
    def _spawn(self) -> subprocess.Popen:
        flags = CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        kw = {"start_new_session": True} if sys.platform != "win32" else {}
        self.spawns += 1
        log.info("starting child #%d: %s", self.spawns, subprocess.list2cmdline(mask_argv(self.cmd)))
        return subprocess.Popen(self.cmd, cwd=str(ROOT), creationflags=flags, **kw)

    def _break(self, proc: subprocess.Popen) -> None:
        try:
            if sys.platform == "win32":
                os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGTERM)
        except (OSError, ValueError):
            pass

    def stop_child(self, proc: subprocess.Popen) -> int | None:
        """Break, wait shutdown_grace_s, then kill. Returns the exit code."""
        if proc.poll() is not None:
            return proc.returncode
        self._break(proc)
        try:
            return proc.wait(max(0.1, float(self.cfg.shutdown_grace_s)))
        except subprocess.TimeoutExpired:
            log.warning("child %d did not stop in %.0f s; killing it", proc.pid, float(self.cfg.shutdown_grace_s))
            proc.kill()
            try:
                return proc.wait(5.0)
            except subprocess.TimeoutExpired:
                return None

    def _hung(self, spawn_mono: float, spawn_wall: float) -> bool:
        cfg = self.cfg
        if self.hb_file is None or self.clock() - spawn_mono < float(cfg.supervise_boot_s):
            return False
        mt = _heartbeat_mtime(self.hb_file)
        last = mt if (mt is not None and mt >= spawn_wall - 1.0) else spawn_wall   # older files: a previous child
        return time.time() - last > float(cfg.supervise_hang_s)

    # ------------------------------------------------------------------ loop
    def run(self) -> int:
        handler = _setup_log(self.log_file)
        try:
            return self._run()
        finally:
            if handler is not None:
                log.removeHandler(handler)
                handler.close()

    def _run(self) -> int:
        k = 0
        log.info("supervisor started (pid %d)", os.getpid())
        self.hb_file = heartbeat_file(self.cfg)
        if self.hb_file is None:
            log.warning("no heartbeat_path: hang detection is off")
        elif not heartbeat_writable(self.hb_file):
            log.warning("the heartbeat file %s cannot be written: hang detection is off", self.hb_file)
            self.hb_file = None
        while not self.stop_evt.is_set():
            spawn_mono, spawn_wall = self.clock(), time.time()
            try:
                proc = self._spawn()
            except OSError as e:
                log.error("could not start the child: %s", mask_text(str(e)))
                return 1
            self.proc = proc
            hung = False
            while proc.poll() is None:
                if self.stop_evt.wait(self.poll_s):
                    code = self.stop_child(proc)
                    log.info("supervisor stopping (child exited with %s)", code)
                    return 0
                if proc.poll() is None and self._hung(spawn_mono, spawn_wall):
                    self.hangs += 1
                    hung = True
                    log.error("child %d hung (heartbeat older than %g s); restarting it", proc.pid,
                              float(self.cfg.supervise_hang_s))
                    self.stop_child(proc)
                    break
            code = proc.returncode if proc.returncode is not None else -1
            self.codes.append(code)
            uptime = self.clock() - spawn_mono
            if uptime >= float(self.cfg.supervise_healthy_s):
                k = 0
            if hung:
                delay: float | None = WATCHDOG_DELAY_S
            else:
                delay = next_delay(code, uptime, k, self.cfg)
            if delay is None:
                log.info("child exited with %d after %.0f s; not restarting", code, uptime)
                return 0 if code == 0 else code
            if not hung and code != 3:
                k += 1
            log.warning("child exited with %d after %.0f s; restarting in %g s", code, uptime, delay)
            if self.stop_evt.wait(delay):
                break
        return 0


def supervise(argv: Sequence[str], **kw) -> int:
    """run.py --supervise: restart the service child until it ends intentionally. Returns the exit code for run.py
    (0, or 2 when the child reported a usage / configuration error)."""
    sup = Supervisor(argv, **kw)
    console = logging.StreamHandler() if sys.stderr is not None else None
    if console is not None:
        console.setFormatter(RedactingFormatter("%(asctime)s %(levelname).1s %(name)s: %(message)s", "%H:%M:%S"))
        log.addHandler(console)
    log.propagate = False
    old = []
    if threading.current_thread() is threading.main_thread():
        def handler(signum, frame):                 # noqa: ARG001
            log.info("signal %s: stopping the child", signum)
            sup.stop_evt.set()
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    old.append((sig, signal.signal(sig, handler)))
                except (ValueError, OSError):
                    pass
    try:
        return sup.run()
    finally:
        for sig, h in old:
            try:
                signal.signal(sig, h)
            except (ValueError, OSError, TypeError):
                pass
        if console is not None:
            log.removeHandler(console)

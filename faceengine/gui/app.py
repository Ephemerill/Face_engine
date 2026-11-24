"""Face Engine desktop app (Qt Quick).

The UI is GPU-composited by Qt's scene graph on the display GPU (the Intel iGPU on this laptop), so
the RTX/NPU stay dedicated to inference. All text, icons and shapes are vectors (sharp at any size/DPI).
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def _setup_logging(cfg):
    log_dir = ROOT / "data"
    log_dir.mkdir(exist_ok=True)
    handlers = [RotatingFileHandler(log_dir / "faceengine.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8")]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO), handlers=handlers,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("ultralytics", "modelopt", "onnxscript"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def main(argv=None):
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT))
    from faceengine.config import Config
    cfg = Config()
    cfg.load_settings()
    args = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(args):          # minimal CLI: --source X, --set k=v
        if a == "--source" and i + 1 < len(args):
            cfg.source = args[i + 1]
        if a == "--set" and i + 1 < len(args):
            k, _, v = args[i + 1].partition("=")
            cfg.set(k, v)
    _setup_logging(cfg)
    logging.getLogger("faceengine").info("---- starting GUI (source=%s) ----", cfg.source)

    os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication, QIcon
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuick import QQuickWindow

    from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    qtlog = logging.getLogger("faceengine.qt")

    def _qt_msg(mode, ctx, msg):
        lvl = {QtMsgType.QtDebugMsg: logging.DEBUG, QtMsgType.QtInfoMsg: logging.INFO,
               QtMsgType.QtWarningMsg: logging.WARNING}.get(mode, logging.ERROR)
        qtlog.log(logging.INFO if msg.startswith("DBG") else lvl, msg)
    qInstallMessageHandler(_qt_msg)

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QQuickWindow.setTextRenderType(QQuickWindow.TextRenderType.CurveTextRendering)
    app = QGuiApplication(sys.argv)
    app.setApplicationName("Face Engine")
    app.setOrganizationName("FaceEngine")
    icon = ROOT / "launcher" / "FaceEngine.ico"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    for f in sorted((HERE / "fonts").glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))
    font = QFont("Inter")
    font.setPixelSize(13)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)

    from faceengine.gui.bridge import Bridge, FaceImages
    bridge = Bridge(cfg)
    engine = QQmlApplicationEngine()
    qlog = logging.getLogger("faceengine.qml")
    engine.warnings.connect(lambda ws: [qlog.warning(w.toString()) for w in ws])
    engine.addImageProvider("faces", FaceImages(bridge))
    engine.rootContext().setContextProperty("backend", bridge)
    if os.environ.get("FACEENGINE_SHOTS"):
        # dev screenshots: render off-screen and never take focus, so it doesn't disturb whoever is working
        engine.setInitialProperties({"x": -6000, "y": 60})
    engine.load(str(HERE / "qml" / "Main.qml"))
    if not engine.rootObjects():
        logging.getLogger("faceengine").error("QML failed to load")
        return 1
    bridge.boot()
    app.aboutToQuit.connect(bridge.shutdown)

    shots = os.environ.get("FACEENGINE_SHOTS")   # dev aid: "<dir>;<wait s>" -> screenshot every page, quit
    if shots:
        from PySide6.QtCore import QTimer
        out, _, wait = shots.partition(";")
        win = engine.rootObjects()[0]
        win.setFlag(Qt.WindowType.WindowDoesNotAcceptFocus, True)
        seq = [0, 1, 2, 3, 0]
        guide_for = os.environ.get("FACEENGINE_SHOTS_GUIDE")   # identity id: also capture the guided-setup panel

        def step(i=0):
            if i:
                win.grabWindow().save(str(Path(out) / f"page{i - 1}_{seq[i - 1]}.png"))
            if i >= len(seq):
                if guide_for and not getattr(step, "guided", False):
                    step.guided = True
                    bridge.startGuide(int(guide_for), 0)
                    QTimer.singleShot(2500, lambda: (win.grabWindow().save(str(Path(out) / "guide.png")),
                                                     bridge.cancelGuide(), app.quit()))
                    return
                app.quit()
                return
            win.setProperty("page", seq[i])
            QTimer.singleShot(1500, lambda: step(i + 1))
        QTimer.singleShot(int(float(wait or 20) * 1000), step)
    code = app.exec()
    del engine
    return code


if __name__ == "__main__":
    sys.exit(main())

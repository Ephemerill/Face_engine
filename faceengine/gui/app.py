"""Face Engine desktop app (Qt Quick).

The UI is GPU-composited by Qt's scene graph on the display GPU (the Intel iGPU on this laptop), so
the RTX/NPU stay dedicated to inference. All text, icons and shapes are vectors (sharp at any size/DPI).
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main(argv=None):
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT))
    from faceengine.config import Config
    from faceengine.logsetup import setup_logging
    from faceengine.redact import mask_text, mask_url
    cfg = Config()
    setup_logging(cfg)                    # provisional: a bad setting / --set is logged, not a silent crash
    try:
        cfg.load_settings()
    except Exception as e:                # malformed settings.json / a stored value of the wrong type: like run.py,
        # a usage error with its cause in data/faceengine.log (under pythonw there is no stderr; the launcher
        # shows the log tail on an error exit). Not started on half-applied settings.
        logging.getLogger("faceengine").error("bad configuration in %s: %s", Config.SETTINGS, mask_text(str(e)))
        return 2
    args = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(args):          # minimal CLI: --source X, --set k=v
        if a == "--source" and i + 1 < len(args):
            cfg.source = args[i + 1]
        if a == "--set" and i + 1 < len(args):
            k, _, v = args[i + 1].partition("=")
            try:
                cfg.set(k.strip(), v.strip())
            except (KeyError, ValueError) as e:   # the app still starts; the bad override is ignored
                logging.getLogger("faceengine").warning("ignoring --set %s: %s", mask_text(k.strip()),
                                                        mask_text(str(e)))
    setup_logging(cfg)                    # re-level from the configuration (replaces its own handlers)
    logging.getLogger("faceengine").info("---- starting GUI (source=%s) ----", mask_url(cfg.source))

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
    from faceengine.gui.services_bridge import PlacesImages, ServicesBridge, VocabImages
    bridge = Bridge(cfg)
    engine = QQmlApplicationEngine()
    qlog = logging.getLogger("faceengine.qml")
    engine.warnings.connect(lambda ws: [qlog.warning(w.toString()) for w in ws])
    engine.addImageProvider("faces", FaceImages(bridge))
    engine.rootContext().setContextProperty("backend", bridge)
    svc = ServicesBridge(bridge)          # events / places / objects; empty until the services are up
    engine.rootContext().setContextProperty("svc", svc)
    engine.addImageProvider("places", PlacesImages(svc))
    engine.addImageProvider("vocab", VocabImages(svc))
    if os.environ.get("FACEENGINE_SHOTS"):
        # dev screenshots: render off-screen and never take focus, so it doesn't disturb whoever is working
        props = {"x": -6000, "y": 60}
        w, _, h = os.environ.get("FACEENGINE_SHOTS_SIZE", "").partition("x")   # e.g. "1203x707" (1280x752 x 0.94)
        if w.isdigit() and h.isdigit():
            props.update(width=int(w), height=int(h))
        engine.setInitialProperties(props)
    engine.load(str(HERE / "qml" / "Main.qml"))
    if not engine.rootObjects():
        logging.getLogger("faceengine").error("QML failed to load")
        return 1
    bridge.boot()
    app.aboutToQuit.connect(svc.shutdown)
    app.aboutToQuit.connect(bridge.shutdown)

    shots = os.environ.get("FACEENGINE_SHOTS")   # dev aid: "<dir>;<wait s>" -> screenshot every page, quit
    if shots:
        from PySide6.QtCore import QTimer
        out, _, wait = shots.partition(";")
        win = engine.rootObjects()[0]
        win.setFlag(Qt.WindowType.WindowDoesNotAcceptFocus, True)
        seq = [0, 1, 2, 3, 4, 5, 99, 0]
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

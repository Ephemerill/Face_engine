"""OpenCV display + interaction (runs on the main thread; never blocks inference)."""
from __future__ import annotations

import colorsys
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT
from .engine import Engine

log = logging.getLogger("faceengine.ui")

SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9),
            (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
FONT = cv2.FONT_HERSHEY_SIMPLEX
WIN = "Face Engine"

HELP = [
    "click     select a person",
    "n         name / rename selected (type, Enter)",
    "x x       delete selected identity from DB",
    "a         toggle unknown-face grouping",
    "k         toggle pose skeleton",
    "p         save screenshot",
    "h         toggle this help",
    "q / Esc   quit",
]


def color_for(key: int, known: bool):
    if not known:
        return (150, 150, 150)
    h = (key * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def put_label(img, text, x, y, color, scale=0.55, thick=1, bg=True):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    y = max(th + 4, y)
    if bg:
        cv2.rectangle(img, (x, y - th - 6), (x + tw + 8, y + base - 2), color, -1)
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        tc = (0, 0, 0) if lum > 140 else (255, 255, 255)
    else:
        tc = color
    cv2.putText(img, text, (x + 4, y - 4), FONT, scale, tc, thick, cv2.LINE_AA)


class App:
    def __init__(self, engine: Engine):
        self.e = engine
        self.selected: int | None = None
        self.typing: str | None = None
        self.show_help = False
        self.toast = None
        self.forget_armed = 0.0
        self.views = []
        self.scale = 1.0
        self.disp_times = []

    def _toast(self, msg):
        self.toast = (time.time(), msg)
        log.info(msg)

    def _on_mouse(self, ev, x, y, flags, _):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        X, Y = x / self.scale, y / self.scale
        hits = [v for v in self.views if v.box[0] <= X <= v.box[2] and v.box[1] <= Y <= v.box[3]]
        if hits:
            v = min(hits, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]))
            self.selected = v.key
        else:
            self.selected = None

    # ------------------------------------------------------------------ drawing
    def draw(self, res):
        cfg = self.e.cfg
        frame = res.frame
        h, w = frame.shape[:2]
        self.scale = s = cfg.display_width / w if cfg.display_width else 1.0
        img = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s != 1 else frame.copy()
        for v in sorted(res.views, key=lambda v: v.identity is not None):
            known = v.identity is not None
            col = color_for(v.color_key, known)
            b = (v.box * s).astype(int)
            sel = v.key == self.selected
            if v.kind == "person":
                cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (255, 255, 255) if sel else col, 3 if sel or known else 1)
                if cfg.draw_skeleton and v.pose is not None:
                    P = v.pose
                    for a, c in SKELETON:
                        if P[a, 2] > 0.4 and P[c, 2] > 0.4:
                            cv2.line(img, tuple((P[a, :2] * s).astype(int)), tuple((P[c, :2] * s).astype(int)), col, 2)
            if v.face is not None:
                fb = (v.face.box * s).astype(int)
                cv2.rectangle(img, tuple(fb[:2]), tuple(fb[2:]), col, 2 if v.kind == "face" else 1)
                for p in v.face.kps:
                    cv2.circle(img, tuple((p * s).astype(int)), 2, (0, 255, 255), -1)
            src = {"face": "", "body": " [body re-id]", "memory": " [memory]"}.get(v.source, "")
            txt = v.label + (f" {v.conf:.2f}" if known and v.source == "face" else "") + src
            anchor = b if v.kind == "person" else (v.face.box * s).astype(int) if v.face is not None else b
            put_label(img, txt, int(anchor[0]), int(anchor[1]) - 2, col, 0.6 if known else 0.5, 1)
            if v.detail:
                put_label(img, v.detail, int(anchor[0]), int(anchor[3]) + 18, (60, 60, 60), 0.45, 1)
            if v.face is not None and sel:
                put_label(img, f"q={v.face.quality:.2f}", int(anchor[0]), int(anchor[1]) + 20, (40, 40, 40), 0.45)
        self._hud(img, res)
        return img

    def _hud(self, img, res):
        e, cfg = self.e, self.e.cfg
        t = res.timings
        now = time.perf_counter()
        self.disp_times = [x for x in self.disp_times if now - x < 1.0] + [now]
        st = e.ids.stats()
        lines = [
            f"camera {e.camera.fps:4.1f} fps | pipeline {e.fps_det:4.1f} fps | display {len(self.disp_times):3d} fps",
            "person {:.1f}ms  face {:.1f}ms  frame {:.1f}ms".format(t.get("person", 0), t.get("face det", 0), t.get("frame", 0)),
            "recog {:.1f}ms/face  reid {:.1f}ms".format(t.get("recog/face", 0), t.get("reid", 0)),
            f"tracking {st['subjects']}  remembered {st['memory']}  gallery {len(e.gallery.names)} ids",
            f"grouping unknowns {'ON' if cfg.group_unknowns else 'OFF'}   (h = help)",
        ]
        dev = "  ".join(f"{k}:{v}" for k, v in e.devices.items())
        y0 = 8
        box_w = 470
        over = img.copy()
        cv2.rectangle(over, (6, y0), (6 + box_w, y0 + 22 * len(lines) + 26), (0, 0, 0), -1)
        cv2.addWeighted(over, 0.55, img, 0.45, 0, img)
        for i, l in enumerate(lines):
            cv2.putText(img, l, (14, y0 + 20 + 22 * i), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, dev, (14, y0 + 20 + 22 * len(lines)), FONT, 0.36, (180, 220, 255), 1, cv2.LINE_AA)
        H = img.shape[0]
        # events
        ev = [m for (ts, m) in list(e.ids.events) if time.time() - ts < 6]
        if self.toast and time.time() - self.toast[0] < 4:
            ev.append(self.toast[1])
        for i, m in enumerate(ev[-4:][::-1]):
            put_label(img, m, 10, H - 14 - 26 * i, (40, 40, 40), 0.55)
        if self.typing is not None:
            put_label(img, f"Name: {self.typing}_   (Enter=save, Esc=cancel)", 10, H - 130, (0, 120, 255), 0.75, 2)
        if self.show_help:
            yy = 200
            for l in HELP:
                put_label(img, l, 14, yy, (30, 30, 30), 0.55)
                yy += 26

    # ------------------------------------------------------------------ keys
    def key(self, k) -> bool:
        if k < 0:
            return True
        cfg = self.e.cfg
        if self.typing is not None:
            if k in (13, 10):
                name = self.typing.strip()
                self.typing = None
                if name and self.selected is not None:
                    self._toast(self.e.ids.name_subject(self.selected, name))
            elif k == 27:
                self.typing = None
            elif k == 8:
                self.typing = self.typing[:-1]
            elif 32 <= (k & 0xFF) < 127:
                self.typing += chr(k & 0xFF)
            return True
        c = chr(k & 0xFF).lower() if (k & 0xFF) < 128 else ""
        if c == "q" or k == 27:
            return False
        if c in ("n", "x") and self.selected is None and len(self.views) == 1:
            self.selected = self.views[0].key   # only one person on screen: no need to click
        if c == "n":
            if self.selected is None:
                self._toast("click a person first")
            else:
                self.typing = ""
        elif c == "x":
            if self.selected is None:
                self._toast("click a person first")
            elif time.time() - self.forget_armed < 2.5:
                self._toast(self.e.ids.forget_subject(self.selected))
                self.forget_armed = 0
            else:
                self.forget_armed = time.time()
                self._toast("press x again to delete this identity")
        elif c == "a":
            cfg.group_unknowns = not cfg.group_unknowns
            self._toast(f"grouping unknowns {'ON' if cfg.group_unknowns else 'OFF'}")
        elif c == "k":
            cfg.draw_skeleton = not cfg.draw_skeleton
        elif c == "h":
            self.show_help = not self.show_help
        elif c == "p":
            d = ROOT / "data" / "snapshots"
            d.mkdir(parents=True, exist_ok=True)
            p = d / time.strftime("snap_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(str(p), self.last_img)
            self._toast(f"saved {p.name}")
        return True

    # ------------------------------------------------------------------ main loop
    def run(self):
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(WIN, self._on_mouse)
        last = -1
        sized = False
        self.last_img = None
        while self.e.running:
            res = self.e.latest(last, timeout=0.1)
            if res is not None and res.idx != last:
                last = res.idx
                self.views = res.views
                img = self.draw(res)
                self.last_img = img
                if not sized:
                    cv2.resizeWindow(WIN, img.shape[1], img.shape[0])
                    sized = True
                cv2.imshow(WIN, img)
            if not self.key(cv2.waitKeyEx(1)):
                break
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()


def run_headless(engine: Engine, duration: float | None = None):
    t0 = time.time()
    last_log = 0
    last = -1
    while engine.running and (duration is None or time.time() - t0 < duration):
        res = engine.latest(last, timeout=0.5)
        if res is None:
            continue
        last = res.idx
        if time.time() - last_log > 2:
            last_log = time.time()
            people = ", ".join(f"{v.label}{'(' + v.source + ')' if v.source else ''}" for v in res.views) or "-"
            t = res.timings
            log.info("pipeline %.1f fps | person %.1f face %.1f recog %.1f/face reid %.1f ms | %s",
                     engine.fps_det, t.get("person", 0), t.get("face det", 0), t.get("recog/face", 0),
                     t.get("reid", 0), people)

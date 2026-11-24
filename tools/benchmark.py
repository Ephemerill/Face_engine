"""Time every model on every accelerator so device placement is chosen from measurements.

    python tools/benchmark.py [--only scrfd,adaface] [--devices ov:NPU,ov:GPU.0,ort:trt]
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from faceengine.backends import Model  # noqa: E402

M = ROOT / "models"
JOBS = {
    "scrfd640": (M / "scrfd_10g.onnx", (1, 3, 640, 640), False),
    "scrfd960": (M / "scrfd_10g.onnx", (1, 3, 960, 960), False),
    "adaface_b1": (M / "adaface_ir101_wf12m.onnx", (1, 3, 112, 112), True),
    "adaface_b4": (M / "adaface_ir101_wf12m.onnx", (4, 3, 112, 112), True),
    "glint_b1": (M / "arcface_r100_glint360k.onnx", (1, 3, 112, 112), True),
    "glint_b4": (M / "arcface_r100_glint360k.onnx", (4, 3, 112, 112), True),
    "osnet_b1": (M / "osnet_ain_x1_0.onnx", (1, 3, 256, 128), True),
    "osnet_b8": (M / "osnet_ain_x1_0.onnx", (8, 3, 256, 128), True),
}


def bench_yolo(n=60):
    from ultralytics import YOLO
    for f in sorted(M.glob("yolo26*-pose.engine")):
        m = YOLO(str(f), task="pose")
        img = (np.random.rand(720, 1280, 3) * 255).astype(np.uint8)
        for _ in range(10):
            m.predict(img, verbose=False, imgsz=640, half=True)
        t = time.perf_counter()
        for _ in range(n):
            r = m.predict(img, verbose=False, imgsz=640, half=True)
        dt = (time.perf_counter() - t) / n * 1000
        sp = r[0].speed
        print(f"{f.stem:22s} ort:TRT(ultralytics) total {dt:7.2f} ms  (pre {sp['preprocess']:.1f} / inf {sp['inference']:.1f} / post {sp['postprocess']:.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--devices", default="ov:NPU,ov:GPU.0,ort:trt,ort:cuda,ov:CPU")
    ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--yolo", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if a.yolo:
        bench_yolo()
    only = [s for s in a.only.split(",") if s]
    for job, (path, shape, bo) in JOBS.items():
        if only and not any(job.startswith(o) for o in only):
            continue
        for dev in a.devices.split(","):
            try:
                t0 = time.perf_counter()
                m = Model(path, dev, shape, batch_outputs=bo)
                tc = time.perf_counter() - t0
                x = np.random.randn(*shape).astype(np.float32)
                for _ in range(5):
                    m(x)
                t = time.perf_counter()
                for _ in range(a.n):
                    m(x)
                dt = (time.perf_counter() - t) / a.n * 1000
                print(f"{job:12s} {dev:9s} {dt:8.2f} ms/call  {dt / shape[0]:7.2f} ms/item   (compile {tc:5.1f}s)", flush=True)
            except Exception as e:
                print(f"{job:12s} {dev:9s}   FAILED: {str(e).splitlines()[-1][:120]}", flush=True)


if __name__ == "__main__":
    main()

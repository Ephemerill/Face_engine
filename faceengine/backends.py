"""Unified ONNX inference over heterogeneous accelerators.

Device spec strings (tried left-to-right until one compiles):
    ov:NPU      Intel AI Boost NPU (OpenVINO)          -- static shapes, FP16
    ov:GPU.0    Intel Arc iGPU (OpenVINO)
    ov:CPU      OpenVINO CPU
    ort:trt     NVIDIA via ONNX Runtime TensorRT EP (FP16, engine cache)
    ort:cuda    NVIDIA via ONNX Runtime CUDA EP
    ort:cpu     ONNX Runtime CPU

All models are compiled with a *fixed* input shape (batch included). Larger inputs are split into
chunks, smaller ones padded; this keeps every accelerator on its fast static-shape path.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("faceengine.backend")

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "models" / "_cache"

_ov_core = None
_ov_lock = threading.Lock()
_dll_lock = threading.Lock()
_dlls_ready = False


def ov_core():
    global _ov_core
    with _ov_lock:
        if _ov_core is None:
            import openvino as ov
            CACHE.mkdir(parents=True, exist_ok=True)
            _ov_core = ov.Core()
            _ov_core.set_property({"CACHE_DIR": str(CACHE / "openvino")})
        return _ov_core


def _prepare_nvidia_dlls():
    """Make CUDA/cuDNN (shipped with torch) and TensorRT (pip wheel) DLLs visible to ONNX Runtime."""
    global _dlls_ready
    with _dll_lock:
        if _dlls_ready:
            return
        try:
            import torch  # noqa: F401  (loads cudart/cublas/cudnn into the process)
            tl = Path(torch.__file__).parent / "lib"
            if tl.exists():
                os.add_dll_directory(str(tl))
        except Exception:
            pass
        try:
            import tensorrt_libs  # noqa: F401
            os.add_dll_directory(str(Path(tensorrt_libs.__file__).parent))
        except Exception:
            pass
        try:
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls(directory="")
        except Exception:
            pass
        _dlls_ready = True


class _Runner:
    name = "?"

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        raise NotImplementedError

    def run_image(self, img: np.ndarray, mean: float, scale: float) -> list[np.ndarray]:
        """One HxWx3 BGR uint8 image -> (RGB - mean) * scale, NCHW. Backends may override to do the
        conversion on their device."""
        import cv2
        return self.run(cv2.dnn.blobFromImage(img, scale, (img.shape[1], img.shape[0]), (mean, mean, mean), swapRB=True))


class _OVRunner(_Runner):
    def __init__(self, path: Path, device: str, shape, fp16: bool, cpu_threads: int = 0):
        import openvino as ov
        core = ov_core()
        model = core.read_model(str(path))
        model.reshape({model.inputs[0].any_name: ov.PartialShape(list(shape))})
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if device.startswith("GPU") and fp16:
            cfg["INFERENCE_PRECISION_HINT"] = "f16"
        if device == "CPU" and cpu_threads:
            cfg["INFERENCE_NUM_THREADS"] = int(cpu_threads)   # background work: leave cores for the pipeline
        self.compiled = core.compile_model(model, device, cfg)
        self.req = self.compiled.create_infer_request()
        self.n_out = len(self.compiled.outputs)
        self.name = f"ov:{device}"

    def run(self, x):
        self.req.infer({0: x}, share_inputs=True)
        return [self.req.get_output_tensor(i).data.copy() for i in range(self.n_out)]


class _ORTRunner(_Runner):
    def __init__(self, path: Path, kind: str, shape, fp16: bool):
        _prepare_nvidia_dlls()
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        if kind == "trt":
            tdir = CACHE / "trt"
            tdir.mkdir(parents=True, exist_ok=True)
            inp = "{}:{}".format(_onnx_input_name(path), "x".join(map(str, shape)))
            providers = [("TensorrtExecutionProvider", {
                "trt_fp16_enable": fp16,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(tdir),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(tdir),
                "trt_profile_min_shapes": inp, "trt_profile_max_shapes": inp, "trt_profile_opt_shapes": inp,
            })]
        elif kind == "cuda":
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "EXHAUSTIVE"})]
        else:
            providers = ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(path), so, providers=providers)
        used = self.sess.get_providers()[0]
        wanted = {"trt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider",
                  "cpu": "CPUExecutionProvider"}[kind]
        if used != wanted:
            raise RuntimeError(f"{wanted} unavailable (got {used})")
        self.in_name = self.sess.get_inputs()[0].name
        self.name = f"ort:{kind}"
        self.sess.run(None, {self.in_name: np.zeros(shape, np.float32)})  # build/warm

    def run(self, x):
        return self.sess.run(None, {self.in_name: x})


def specialize_onnx(path: Path, w: int, h: int, base: int = 640) -> Path:
    """Size-specific copy of a detector exported at a fixed `base` x `base` input.

    Some exports (e.g. SCRFD-34G with GroupNorm) bake the feature-map sizes into Reshape constants
    (1, C, base/8, base/8) ..., so the graph only runs at that size. This rewrites the input shape and
    those constants for (h, w) and caches the result. Graphs without such constants are returned as is.
    """
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(path))
    g = m.graph
    init = {i.name: i for i in g.initializer}
    consts = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    grid = {(base // s, base // s): (h // s, w // s) for s in (4, 8, 16, 32, 64)}

    def tensor(name):
        if name in init:
            return init[name]
        if name in consts:
            return next((a.t for a in consts[name].attribute if a.name == "value"), None)
        return None

    hits = set()        # shape operands of Reshape (target shape) and Resize (output sizes)
    for n in g.node:
        name = n.input[1] if n.op_type == "Reshape" and len(n.input) > 1 else \
            n.input[3] if n.op_type == "Resize" and len(n.input) > 3 else None
        t = tensor(name) if name else None
        if t is not None:
            v = numpy_helper.to_array(t)
            if v.ndim == 1 and len(v) == 4 and (int(v[2]), int(v[3])) in grid:
                hits.add(name)
    in_dims = g.input[0].type.tensor_type.shape.dim
    # symbolic H/W (det_10g names both "?", which TensorRT reads as "height == width") also need pinning
    static_ok = len(in_dims) == 4 and in_dims[2].dim_value == h and in_dims[3].dim_value == w
    if not hits and static_ok:
        return path
    out = CACHE / "onnx" / f"{path.stem}_{w}x{h}.onnx"
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    for name in hits:
        t = tensor(name)
        v = numpy_helper.to_array(t).copy()
        v[2], v[3] = grid[(int(v[2]), int(v[3]))]
        t.CopyFrom(numpy_helper.from_array(v, t.name))
    dims = g.input[0].type.tensor_type.shape.dim
    for d, v in zip(dims, (1, 3, h, w)):
        d.ClearField("dim_param")
        d.dim_value = v
    del g.value_info[:]
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out))
    return out


_trt_build_lock = threading.Lock()


class _TRTRunner(_Runner):
    """Native TensorRT (>=10) engine, FP16 via ModelOpt AutoCast (TRT 11 is strongly typed).

    Engines are cached in models/_cache/trt keyed by model name + shape. Inference runs on a private
    CUDA stream so it overlaps with YOLO (which uses its own stream) on the same GPU.
    """

    def __init__(self, path: Path, dev: str, shape, fp16: bool):
        _prepare_nvidia_dlls()
        import tensorrt as trt
        import torch
        self.torch = torch
        self.device = torch.device(f"cuda:{int(dev or 0)}")
        tdir = CACHE / "trt"
        tdir.mkdir(parents=True, exist_ok=True)
        tag = f"{path.stem}_{'x'.join(map(str, shape))}_{'fp16' if fp16 else 'fp32'}_trt{trt.__version__}"
        eng_path = tdir / f"{tag}.engine"
        self.logger = trt.Logger(trt.Logger.ERROR)
        if not eng_path.exists():
            with _trt_build_lock:
                if not eng_path.exists():
                    log.warning("building TensorRT engine %s (one-time, may take a few minutes)", eng_path.name)
                    self._build(trt, path, shape, fp16, eng_path)
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(eng_path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=self.device)
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        assert len(self.inputs) == 1
        self.ctx.set_input_shape(self.inputs[0], tuple(shape))
        dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.in_buf = torch.empty(tuple(shape), dtype=dt[self.engine.get_tensor_dtype(self.inputs[0])], device=self.device)
        self.out_bufs = []
        for n in self.outputs:
            shp = tuple(self.ctx.get_tensor_shape(n))
            self.out_bufs.append(torch.empty(shp, dtype=dt[self.engine.get_tensor_dtype(n)], device=self.device))
            self.ctx.set_tensor_address(n, self.out_bufs[-1].data_ptr())
        self.ctx.set_tensor_address(self.inputs[0], self.in_buf.data_ptr())
        self.pinned_in = torch.empty(tuple(shape), dtype=torch.float32).pin_memory()
        self.pinned_u8 = None
        self.name = f"trt:{self.device.index}"

    def _build(self, trt, path, shape, fp16, eng_path):
        import onnx
        src = str(path)
        if fp16:
            from modelopt.onnx import autocast
            fp16_path = eng_path.with_suffix(".fp16.onnx")
            rng = np.random.default_rng(0)
            calib = (rng.standard_normal(shape) * 0.5).clip(-1, 1).astype(np.float32)
            m = autocast.convert_to_mixed_precision(
                src, low_precision_type="fp16", data_max=float(np.finfo(np.float16).max) / 4,
                keep_io_types=True, calibration_data={_onnx_input_name(path): calib})
            onnx.save(m, str(fp16_path))
            src = str(fp16_path)
        builder = trt.Builder(self.logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse_from_file(src):
            raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        inp = network.get_input(0)
        prof = builder.create_optimization_profile()
        prof.set_shape(inp.name, tuple(shape), tuple(shape), tuple(shape))
        cfg.add_optimization_profile(prof)
        if fp16 and hasattr(trt.BuilderFlag, "FP16") and int(trt.__version__.split(".")[0]) < 11:
            cfg.set_flag(trt.BuilderFlag.FP16)
        blob = builder.build_serialized_network(network, cfg)
        if blob is None:
            raise RuntimeError("TensorRT build failed")
        tmp = eng_path.with_suffix(".tmp")          # a half-written engine must never be picked up later
        tmp.write_bytes(bytes(blob))
        tmp.replace(eng_path)

    def run(self, x):
        torch = self.torch
        with torch.cuda.stream(self.stream):
            self.pinned_in.numpy()[...] = x
            self.in_buf.copy_(self.pinned_in, non_blocking=True)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            outs = [b.float().cpu() for b in self.out_bufs]
        self.stream.synchronize()
        return [o.numpy() for o in outs]

    def run_image(self, img, mean, scale):
        torch = self.torch
        if self.in_buf.dtype != torch.float32 or self.in_buf.shape[0] != 1:
            return super().run_image(img, mean, scale)
        with torch.cuda.stream(self.stream):
            if self.pinned_u8 is None or tuple(self.pinned_u8.shape) != img.shape:
                self.pinned_u8 = torch.empty(img.shape, dtype=torch.uint8).pin_memory()
            self.pinned_u8.numpy()[...] = img
            g = self.pinned_u8.to(self.device, non_blocking=True)
            self.in_buf[0].copy_(g.permute(2, 0, 1).flip(0))          # HWC BGR uint8 -> CHW RGB float
            self.in_buf.sub_(mean).mul_(scale)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            outs = [b.float().cpu() for b in self.out_bufs]
        self.stream.synchronize()
        return [o.numpy() for o in outs]


def _onnx_input_name(path: Path) -> str:
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    init = {i.name for i in m.graph.initializer}
    return [i.name for i in m.graph.input if i.name not in init][0]


def _error_line(e: BaseException, limit: int = 160) -> str:
    """The first line of an exception message that says something. OpenVINO messages start with a location line
    ("Exception from src\\inference\\src\\cpp\\core.cpp:120:") and put the cause ("Check '...' failed at ...")
    after it: lines starting with "Exception from" or ending with ':' are skipped while a later line exists."""
    lines = [ln.strip() for ln in str(e).splitlines() if ln.strip()]
    if not lines:
        return type(e).__name__
    for ln in lines:
        if not (ln.startswith("Exception from") or ln.endswith(":")):
            return ln[:limit]
    return lines[0][:limit]


class Model:
    """A compiled model with a fixed input shape, placed on the first device that works."""

    def __init__(self, path, devices: str | list[str], shape, fp16: bool = True, name: str | None = None,
                 batch_outputs: bool = True, cpu_threads: int = 0):
        self.batch_outputs = batch_outputs
        self.path = Path(path)
        self.shape = tuple(int(s) for s in shape)
        self.batch = self.shape[0]
        self.label = name or self.path.stem
        self.lock = threading.Lock()
        devs = devices.split(",") if isinstance(devices, str) else list(devices)
        errors = []
        self.runner: _Runner | None = None
        for d in (d.strip() for d in devs if d.strip()):
            try:
                be, _, dev = d.partition(":")
                if be == "ov":
                    self.runner = _OVRunner(self.path, dev, self.shape, fp16, cpu_threads)
                elif be == "ort":
                    self.runner = _ORTRunner(self.path, dev, self.shape, fp16)
                elif be == "trt":
                    self.runner = _TRTRunner(self.path, dev, self.shape, fp16)
                else:
                    raise ValueError(f"unknown backend '{be}'")
                self.runner.run(np.zeros(self.shape, np.float32))  # warm-up / validate
                break
            except Exception as e:  # try next device
                errors.append(f"{d}: {_error_line(e)}")
                self.runner = None
        if self.runner is None:
            raise RuntimeError(f"[{self.label}] no device worked:\n  " + "\n  ".join(errors))
        if errors:
            log.info("[%s] fell back past: %s", self.label, "; ".join(errors))
        log.info("[%s] running on %s, input %s", self.label, self.device, self.shape)

    @property
    def device(self) -> str:
        return self.runner.name

    def image(self, img: np.ndarray, mean: float = 127.5, scale: float = 1.0 / 128) -> list[np.ndarray]:
        """Run a batch-1 model on one HxWx3 BGR uint8 image of exactly the compiled size."""
        with self.lock:
            return self.runner.run_image(img, mean, scale)

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        """Run on N inputs (N may differ from compiled batch). Returns outputs concatenated over N."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        n = x.shape[0]
        if n == 0:
            return []
        B = self.batch
        outs: list[list[np.ndarray]] = []
        with self.lock:
            for s in range(0, n, B):
                chunk = x[s:s + B]
                k = chunk.shape[0]
                if k < B:
                    pad = np.zeros((B - k,) + chunk.shape[1:], np.float32)
                    chunk = np.concatenate([chunk, pad], 0)
                res = self.runner.run(chunk)
                outs.append([r[:k] if self.batch_outputs else r for r in res])
        if len(outs) == 1:
            return outs[0]
        return [np.concatenate([o[i] for o in outs], 0) for i in range(len(outs[0]))]

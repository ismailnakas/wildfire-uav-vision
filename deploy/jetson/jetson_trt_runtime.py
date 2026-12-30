"""Zero-PyTorch YOLO11-seg TensorRT / ONNX Runtime engine & zero-VRAM spectral terrain pipeline for Jetson Nano/Orin.

Designed for 4 GB shared-memory embedded flight computers (NVIDIA Jetson Nano Maxwell sm_53, Jetson Orin Nano/NX sm_87)
where importing PyTorch + HuggingFace Transformers alone would consume ~1.4 GB RAM.
Requires ONLY: numpy, opencv-python, PyYAML, and either TensorRT (`tensorrt` + `pycuda`/`cuda`) or `onnxruntime`.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.analysis.hlz_analyzer import HLZAnalyzer, HLZResult  # noqa: E402
from src.analysis.spread_risk_analyzer import (  # noqa: E402
    FireSpreadRiskAnalyzer,
    NadirViewClassifier,
    SpreadRiskResult,
    ViewModeResult,
)
from src.config import load_mission_config, resolve_project_path  # noqa: E402
from src.mapping.georeferencing import GeoReferencer, SimulatedTelemetryProvider  # noqa: E402


@dataclass
class EdgeFireSegOutput:
    """Decoded YOLO11-seg instance segmentation result produced with zero PyTorch dependency."""

    fire_mask: np.ndarray
    smoke_mask: np.ndarray
    raw_smoke_mask: np.ndarray
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    inference_ms: float = 0.0

    @property
    def fire_area_px(self) -> int:
        return int(np.count_nonzero(self.fire_mask))

    @property
    def smoke_area_px(self) -> int:
        return int(np.count_nonzero(self.smoke_mask))


@dataclass
class EdgeWaterBody:
    """Lightweight water supply component compatible with tactical HUD and telemetry."""

    centroid_xy: tuple[float, float]
    area_px: int
    area_pct: float
    area_m2: float | None = None
    distance_to_fire_m: float | None = None
    gps: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "centroid_xy": [round(self.centroid_xy[0], 1), round(self.centroid_xy[1], 1)],
            "area_px": self.area_px,
            "area_pct": round(self.area_pct, 3),
            "area_m2": round(self.area_m2, 1) if self.area_m2 is not None else None,
            "distance_to_fire_m": round(self.distance_to_fire_m, 1) if self.distance_to_fire_m is not None else None,
            "gps": [round(self.gps[0], 6), round(self.gps[1], 6)] if self.gps is not None else None,
        }


@dataclass
class EdgeTerrainMasks:
    """Zero-VRAM spectral terrain masks drop-in compatible with TerrainMasks."""

    road_mask: np.ndarray
    open_area_mask: np.ndarray
    obstacle_mask: np.ndarray
    water_mask: np.ndarray
    sky_mask: np.ndarray
    elevation_mask: np.ndarray
    water_sources: list[EdgeWaterBody] = field(default_factory=list)
    non_aerial_ratio: float = 0.0
    updated: bool = True


def letterbox_bgr(
    frame_bgr: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize BGR image with aspect-ratio-preserving Ultralytics letterbox padding.

    Returns:
        padded_bgr: Letterboxed image of shape (target_h, target_w, 3)
        gain: Scale factor applied to original (h, w)
        pad_xy: (pad_left, pad_top) integer pixel offsets
    """
    orig_h, orig_w = frame_bgr.shape[:2]
    target_w, target_h = int(target_size[0]), int(target_size[1])
    gain = min(target_w / max(float(orig_w), 1.0), target_h / max(float(orig_h), 1.0))

    new_w = max(1, int(round(orig_w * gain)))
    new_h = max(1, int(round(orig_h * gain)))

    resized = (
        cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w != orig_w or new_h != orig_h)
        else frame_bgr
    )

    dw = (target_w - new_w) * 0.5
    dh = (target_h - new_h) * 0.5
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return padded, float(gain), (left, top)


def nms_numpy(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45, max_det: int = 100) -> np.ndarray:
    """Pure vectorized NumPy Non-Maximum Suppression returning kept indices."""
    if len(boxes_xyxy) == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes_xyxy[:, 0].astype(np.float32)
    y1 = boxes_xyxy[:, 1].astype(np.float32)
    x2 = boxes_xyxy[:, 2].astype(np.float32)
    y2 = boxes_xyxy[:, 3].astype(np.float32)
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]

    return np.array(keep, dtype=np.int64)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float32), -24.0, 24.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def decode_yolo11_seg_outputs(
    pred_raw: np.ndarray,
    proto_raw: np.ndarray,
    orig_shape: tuple[int, int],
    input_shape: tuple[int, int],
    gain: float,
    pad_xy: tuple[int, int],
    fire_conf: float = 0.35,
    smoke_conf: float = 0.45,
    smoke_veto_conf: float = 0.15,
    detect_smoke: bool = False,
    iou_threshold: float = 0.45,
    num_classes: int = 2,
) -> EdgeFireSegOutput:
    """Decode raw YOLO11-seg ONNX/TensorRT tensors (output0, output1) into full-res binary masks in pure NumPy.

    Args:
        pred_raw: Tensor of shape (1, 4 + num_classes + 32, N) or (4 + num_classes + 32, N)
        proto_raw: Tensor of shape (1, 32, Hp, Wp) or (32, Hp, Wp)
        orig_shape: Original image (orig_h, orig_w)
        input_shape: Model input (inp_h, inp_w), e.g. (640, 640) or (416, 416)
        gain: Letterbox scale factor
        pad_xy: Letterbox (pad_left, pad_top)
    """
    orig_h, orig_w = orig_shape
    inp_h, inp_w = input_shape
    empty_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    pred = pred_raw[0] if pred_raw.ndim == 3 else pred_raw
    protos = proto_raw[0] if proto_raw.ndim == 4 else proto_raw

    # Transpose (38, N) -> (N, 38)
    if pred.shape[0] == 4 + num_classes + protos.shape[0] and pred.shape[1] != pred.shape[0]:
        pred = pred.T
    pred_f32 = pred.astype(np.float32)
    protos_f32 = protos.astype(np.float32)

    nm = protos_f32.shape[0]
    proto_h, proto_w = protos_f32.shape[1], protos_f32.shape[2]

    boxes_cxcywh = pred_f32[:, :4]
    cls_scores = pred_f32[:, 4 : 4 + num_classes]
    mask_coeffs = pred_f32[:, 4 + num_classes : 4 + num_classes + nm]

    min_gate = min(fire_conf, smoke_veto_conf, smoke_conf if detect_smoke else 1.0)
    class_ids = np.argmax(cls_scores, axis=1)
    max_scores = cls_scores[np.arange(len(cls_scores)), class_ids]

    keep_gate = max_scores >= min_gate
    if not np.any(keep_gate):
        return EdgeFireSegOutput(
            fire_mask=empty_mask,
            smoke_mask=empty_mask.copy(),
            raw_smoke_mask=empty_mask.copy(),
            boxes_xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int32),
        )

    boxes_cxcywh = boxes_cxcywh[keep_gate]
    class_ids = class_ids[keep_gate].astype(np.int32)
    max_scores = max_scores[keep_gate]
    mask_coeffs = mask_coeffs[keep_gate]

    # Convert cx, cy, w, h -> x1, y1, x2, y2 in letterboxed input space
    half_w = boxes_cxcywh[:, 2] * 0.5
    half_h = boxes_cxcywh[:, 3] * 0.5
    boxes_in = np.stack(
        [
            boxes_cxcywh[:, 0] - half_w,
            boxes_cxcywh[:, 1] - half_h,
            boxes_cxcywh[:, 0] + half_w,
            boxes_cxcywh[:, 1] + half_h,
        ],
        axis=1,
    )

    # Class-offset NMS (matches Ultralytics agnostic=False NMS)
    class_offset = class_ids.astype(np.float32) * float(max(inp_w, inp_h) * 2)
    nms_boxes = boxes_in + class_offset[:, None]
    nms_idx = nms_numpy(nms_boxes, max_scores, iou_threshold=iou_threshold, max_det=64)

    boxes_in = boxes_in[nms_idx]
    class_ids = class_ids[nms_idx]
    max_scores = max_scores[nms_idx]
    mask_coeffs = mask_coeffs[nms_idx]

    # Matrix multiply kept mask coefficients (K, 32) @ (32, Hp*Wp) -> (K, Hp, Wp)
    logits = mask_coeffs @ protos_f32.reshape(nm, -1)
    masks_proto = _sigmoid(logits).reshape(-1, proto_h, proto_w)

    # Crop prototype masks to each detection's bounding box in prototype coordinates
    sx = proto_w / float(inp_w)
    sy = proto_h / float(inp_h)
    gy, gx = np.indices((proto_h, proto_w))

    for idx in range(len(boxes_in)):
        bx1 = boxes_in[idx, 0] * sx
        by1 = boxes_in[idx, 1] * sy
        bx2 = boxes_in[idx, 2] * sx
        by2 = boxes_in[idx, 3] * sy
        in_box = (gx >= bx1) & (gx <= bx2) & (gy >= by1) & (gy <= by2)
        masks_proto[idx] *= in_box.astype(np.float32)

    # Unpad letterbox region in prototype space before upsampling to original resolution
    pad_left, pad_top = pad_xy
    unpad_x1 = int(np.clip(round(pad_left * sx), 0, proto_w - 1))
    unpad_y1 = int(np.clip(round(pad_top * sy), 0, proto_h - 1))
    unpad_x2 = int(np.clip(round((pad_left + orig_w * gain) * sx), unpad_x1 + 1, proto_w))
    unpad_y2 = int(np.clip(round((pad_top + orig_h * gain) * sy), unpad_y1 + 1, proto_h))

    fire_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    smoke_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    raw_smoke_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    kept_orig_boxes: list[np.ndarray] = []
    kept_scores: list[float] = []
    kept_classes: list[int] = []

    for idx in range(len(boxes_in)):
        cid = int(class_ids[idx])
        sc = float(max_scores[idx])
        cropped_proto = masks_proto[idx, unpad_y1:unpad_y2, unpad_x1:unpad_x2]
        full_prob = cv2.resize(cropped_proto, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        bin_m = (full_prob > 0.5).astype(np.uint8)

        ox1 = float(np.clip((boxes_in[idx, 0] - pad_left) / max(gain, 1e-6), 0.0, orig_w))
        oy1 = float(np.clip((boxes_in[idx, 1] - pad_top) / max(gain, 1e-6), 0.0, orig_h))
        ox2 = float(np.clip((boxes_in[idx, 2] - pad_left) / max(gain, 1e-6), 0.0, orig_w))
        oy2 = float(np.clip((boxes_in[idx, 3] - pad_top) / max(gain, 1e-6), 0.0, orig_h))

        if cid == 0 and sc >= fire_conf:
            fire_mask = cv2.bitwise_or(fire_mask, bin_m)
            kept_orig_boxes.append(np.array([ox1, oy1, ox2, oy2], dtype=np.float32))
            kept_scores.append(sc)
            kept_classes.append(cid)
        elif cid == 1:
            if sc >= smoke_veto_conf:
                raw_smoke_mask = cv2.bitwise_or(raw_smoke_mask, bin_m)
            if detect_smoke and sc >= smoke_conf:
                smoke_mask = cv2.bitwise_or(smoke_mask, bin_m)
                kept_orig_boxes.append(np.array([ox1, oy1, ox2, oy2], dtype=np.float32))
                kept_scores.append(sc)
                kept_classes.append(cid)

    boxes_out = np.stack(kept_orig_boxes, axis=0) if kept_orig_boxes else np.empty((0, 4), dtype=np.float32)
    return EdgeFireSegOutput(
        fire_mask=fire_mask,
        smoke_mask=smoke_mask,
        raw_smoke_mask=raw_smoke_mask,
        boxes_xyxy=boxes_out,
        scores=np.array(kept_scores, dtype=np.float32),
        class_ids=np.array(kept_classes, dtype=np.int32),
    )


class _NativeTensorRTBackend:
    """Direct TensorRT 8.x / 10.x Python API runner for serialized `.engine` plans on Jetson."""

    def __init__(self, engine_path: Path) -> None:
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
        import tensorrt as trt

        self._cuda = cuda
        self._trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as fh, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(fh.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.inputs: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []
        self.bindings: list[int] = []

        # Compatible with both TensorRT 8 (JetPack 4.6/5.x) and TensorRT 10 (JetPack 6.x)
        is_trt10 = hasattr(self.engine, "num_io_tensors")
        num_io = self.engine.num_io_tensors if is_trt10 else self.engine.num_bindings

        for i in range(num_io):
            if is_trt10:
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = trt.nptype(self.engine.get_tensor_dtype(name))
                is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            else:
                name = self.engine.get_binding_name(i)
                shape = tuple(self.engine.get_binding_shape(i))
                dtype = trt.nptype(self.engine.get_binding_dtype(i))
                is_input = self.engine.binding_is_input(i)

            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, dtype)
            dev_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(dev_mem))
            if is_trt10:
                self.context.set_tensor_address(name, int(dev_mem))
            entry = {"name": name, "host": host_mem, "device": dev_mem, "shape": shape, "dtype": dtype}
            if is_input:
                self.inputs.append(entry)
            else:
                self.outputs.append(entry)

        inp_shape = self.inputs[0]["shape"]
        self.input_hw = (int(inp_shape[2]), int(inp_shape[3]))
        self.input_dtype = self.inputs[0]["dtype"]
        self.provider_name = "TensorRT Native Engine"

    def infer(self, chw_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cuda = self._cuda
        np.copyto(self.inputs[0]["host"], chw_batch.astype(self.input_dtype).ravel())
        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)
        if hasattr(self.context, "execute_async_v3"):
            self.context.execute_async_v3(stream_handle=self.stream.handle)
        else:
            self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)
        self.stream.synchronize()

        arrays = [out["host"].reshape(out["shape"]).copy() for out in self.outputs]
        if arrays[0].ndim == 4:
            return arrays[1], arrays[0]
        return arrays[0], arrays[1]


_DLL_DIR_HANDLES: list[Any] = []


def _register_windows_cuda_dll_dirs() -> None:
    """Register local CUDA/cuDNN DLL directories on Windows without importing PyTorch."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates: list[Path] = []
    cuda_env = os.environ.get("CUDA_PATH")
    if cuda_env:
        candidates.append(Path(cuda_env) / "bin")
    for pkg, rel in (("nvidia.cudnn", "bin"), ("nvidia.cublas", "bin"), ("torch", "lib")):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        if spec is not None and spec.submodule_search_locations:
            candidates.append(Path(list(spec.submodule_search_locations)[0]) / rel)
    cur_path = os.environ.get("PATH", "")
    for directory in candidates:
        if directory.is_dir():
            d_str = str(directory)
            if d_str not in cur_path:
                os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(d_str))
            except OSError:
                pass


def _get_process_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) in MB using stdlib OS calls."""
    if os.name == "nt":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
        return 0.0
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss_kb) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    except Exception:
        return 0.0


class _OnnxRuntimeBackend:
    """Zero-PyTorch ONNX Runtime runner prioritizing TensorRT -> CUDA -> CPU execution providers."""

    def __init__(self, onnx_path: Path, prefer_trt_ep: bool = True) -> None:
        _register_windows_cuda_dll_dirs()
        import onnxruntime as ort

        self._ort = ort
        self._onnx_path = onnx_path
        avail = ort.get_available_providers()
        providers: list[str] = []
        if prefer_trt_ep and "TensorrtExecutionProvider" in avail:
            providers.append("TensorrtExecutionProvider")
        if "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self._opts = ort.SessionOptions()
        self._opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._opts.intra_op_num_threads = min(4, os.cpu_count() or 2)

        self.session = ort.InferenceSession(str(onnx_path), sess_options=self._opts, providers=providers)
        self.provider_name = f"ONNXRuntime ({self.session.get_providers()[0]})"

        inp_meta = self.session.get_inputs()[0]
        self.input_name = inp_meta.name
        raw_shape = inp_meta.shape
        ih = int(raw_shape[2]) if isinstance(raw_shape[2], int) else 640
        iw = int(raw_shape[3]) if isinstance(raw_shape[3], int) else 640
        self.input_hw = (ih, iw)
        self.input_dtype = np.float16 if "float16" in str(inp_meta.type).lower() else np.float32

    def infer(self, chw_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        try:
            outs = self.session.run(None, {self.input_name: chw_batch.astype(self.input_dtype)})
        except Exception:
            if "CPUExecutionProvider" not in self.provider_name:
                self.session = self._ort.InferenceSession(
                    str(self._onnx_path), sess_options=self._opts, providers=["CPUExecutionProvider"]
                )
                self.provider_name = "ONNXRuntime (CPUExecutionProvider)"
                outs = self.session.run(None, {self.input_name: chw_batch.astype(self.input_dtype)})
            else:
                raise
        if outs[0].ndim == 4:
            return outs[1], outs[0]
        return outs[0], outs[1]


class JetsonFireSegEngine:
    """Zero-PyTorch fire/smoke segmentation engine running `.engine` (TensorRT) or `.onnx` (ONNX Runtime)."""

    def __init__(
        self,
        model_path: str | Path,
        fire_conf: float = 0.35,
        smoke_conf: float = 0.45,
        smoke_veto_conf: float = 0.15,
        detect_smoke: bool = False,
        iou_threshold: float = 0.45,
    ) -> None:
        resolved = resolve_project_path(model_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Edge model file not found: {resolved}")
        self.model_path = resolved
        self.fire_conf = float(fire_conf)
        self.smoke_conf = float(smoke_conf)
        self.smoke_veto_conf = float(smoke_veto_conf)
        self.detect_smoke = bool(detect_smoke)
        self.iou_threshold = float(iou_threshold)

        if resolved.suffix.lower() in {".engine", ".plan", ".trt"}:
            self._backend: Any = _NativeTensorRTBackend(resolved)
        else:
            self._backend = _OnnxRuntimeBackend(resolved, prefer_trt_ep=False)

        self.input_hw: tuple[int, int] = self._backend.input_hw
        self.provider_name: str = self._backend.provider_name

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf_override: float | None = None,
        detect_smoke_override: bool | None = None,
    ) -> EdgeFireSegOutput:
        """Run end-to-end letterbox -> TensorRT/ONNX inference -> NumPy prototype mask decoding."""
        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]
        inp_h, inp_w = self.input_hw

        padded, gain, pad_xy = letterbox_bgr(frame_bgr, target_size=(inp_w, inp_h))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = (np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)) / 255.0

        pred_raw, proto_raw = self._backend.infer(chw)
        fire_c = self.fire_conf if conf_override is None else float(conf_override)
        smk_on = self.detect_smoke if detect_smoke_override is None else bool(detect_smoke_override)

        decoded = decode_yolo11_seg_outputs(
            pred_raw=pred_raw,
            proto_raw=proto_raw,
            orig_shape=(orig_h, orig_w),
            input_shape=(inp_h, inp_w),
            gain=gain,
            pad_xy=pad_xy,
            fire_conf=fire_c,
            smoke_conf=self.smoke_conf,
            smoke_veto_conf=self.smoke_veto_conf,
            detect_smoke=smk_on,
            iou_threshold=self.iou_threshold,
        )
        decoded.inference_ms = (time.perf_counter() - t0) * 1000.0
        return decoded


class LightweightSpectralTerrain:
    """Zero-VRAM (< 1.2 ms CPU) spectral/texture terrain & water estimator for 4 GB Jetson Nano."""

    def __init__(self, stride: int = 6, proxy_max_dim: int = 320) -> None:
        self.stride = max(1, int(stride))
        self.proxy_max_dim = max(160, int(proxy_max_dim))
        self._frame_counter: int = 0
        self._cached: EdgeTerrainMasks | None = None

    def reset(self) -> None:
        self._frame_counter = 0
        self._cached = None

    def segment(
        self,
        frame_bgr: np.ndarray,
        fire_mask: np.ndarray | None = None,
        smoke_veto_mask: np.ndarray | None = None,
        force_update: bool = False,
    ) -> EdgeTerrainMasks:
        """Classify open clearings, canopy obstacles, roads, horizon sky, and smoke-vetoed water in pure OpenCV."""
        h, w = frame_bgr.shape[:2]
        shape_changed = self._cached is None or self._cached.open_area_mask.shape != (h, w)
        should_run = force_update or shape_changed or (self._frame_counter % self.stride == 0)
        self._frame_counter += 1

        if not should_run and self._cached is not None:
            return EdgeTerrainMasks(
                road_mask=self._cached.road_mask,
                open_area_mask=self._cached.open_area_mask,
                obstacle_mask=self._cached.obstacle_mask,
                water_mask=self._cached.water_mask,
                sky_mask=self._cached.sky_mask,
                elevation_mask=self._cached.elevation_mask,
                water_sources=list(self._cached.water_sources),
                non_aerial_ratio=self._cached.non_aerial_ratio,
                updated=False,
            )

        scale = min(1.0, float(self.proxy_max_dim) / float(max(h, w, 1)))
        pw = max(64, int(round(w * scale)))
        ph = max(64, int(round(h * scale)))
        small = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 0.99 else frame_bgr

        b = small[:, :, 0].astype(np.int16)
        g = small[:, :, 1].astype(np.int16)
        r = small[:, :, 2].astype(np.int16)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.int16)
        val = hsv[:, :, 2].astype(np.int16)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        tex = cv2.blur(lap, (9, 9))

        smoke_s = (
            cv2.resize((smoke_veto_mask > 0).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
            if smoke_veto_mask is not None and np.any(smoke_veto_mask)
            else np.zeros((ph, pw), dtype=np.uint8)
        )
        fire_s = (
            cv2.resize((fire_mask > 0).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
            if fire_mask is not None and np.any(fire_mask)
            else np.zeros((ph, pw), dtype=np.uint8)
        )

        # 1. Horizon Sky Detection (upper-half low-texture bright cyan/blue/haze band, excluding smoke plumes)
        yy, _ = np.indices((ph, pw))
        upper_band = yy < int(ph * 0.46)
        sky_s = (
            upper_band
            & (val >= 148)
            & (tex < 7.5)
            & ((b >= r - 6) | (sat < 38))
            & (smoke_s == 0)
            & (fire_s == 0)
        ).astype(np.uint8)
        # Keep only sky components touching top border so white roofs/ground patches aren't marked sky
        num_sky, sky_lbls, sky_stats, _ = cv2.connectedComponentsWithStats(sky_s, connectivity=8)
        clean_sky_s = np.zeros_like(sky_s)
        for lbl in range(1, num_sky):
            if sky_stats[lbl, cv2.CC_STAT_TOP] <= 3 and sky_stats[lbl, cv2.CC_STAT_AREA] >= int(pw * ph * 0.025):
                clean_sky_s[sky_lbls == lbl] = 1
        sky_s = clean_sky_s

        # 2. Smoke-Vetoed Optical Water Detection
        is_daylight = float(val.mean()) >= 88.0 and float(r.mean() - b.mean()) < 20.0
        sky_pct = float(np.count_nonzero(sky_s)) / float(max(ph * pw, 1)) * 100.0
        if is_daylight and sky_pct < 25.0:
            water_cand = (
                ((b - r) >= 38)
                & ((b - g) >= 8)
                & (sat >= 78)
                & (val >= 62)
                & (val <= 238)
                & (tex < 22.0)
                & (clean_sky_s == 0)
                & (fire_s == 0)
            ).astype(np.uint8)
            if np.any(smoke_s):
                smk_dil = cv2.dilate(smoke_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                water_cand[smk_dil > 0] = 0
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            water_cand = cv2.morphologyEx(water_cand, cv2.MORPH_OPEN, k3)
            water_cand = cv2.morphologyEx(water_cand, cv2.MORPH_CLOSE, k3)
            min_w_area = max(40, int(ph * pw * 0.008))
            nw, w_lbls, w_stats, _ = cv2.connectedComponentsWithStats(water_cand, connectivity=8)
            water_s = np.zeros_like(water_cand)
            for lbl in range(1, nw):
                if w_stats[lbl, cv2.CC_STAT_AREA] >= min_w_area:
                    water_s[w_lbls == lbl] = 1
        else:
            water_s = np.zeros((ph, pw), dtype=np.uint8)

        # 3. Canopy Obstacles vs Smooth Open Landing Clearings vs Roads
        exg = 2 * g - r - b
        excl = (sky_s > 0) | (water_s > 0) | (fire_s > 0)

        # Dense forest canopy & rough structural obstacles exhibit high local Laplacian texture or deep canopy shadow
        obstacle_s = (((tex >= 16.5) | ((exg > 18) & (val < 95)) | (val < 42)) & (~excl)).astype(np.uint8)
        road_s = (
            (~excl)
            & (obstacle_s == 0)
            & (sat < 38)
            & (val >= 95)
            & (val <= 215)
            & (np.abs(r - b) < 18)
            & (tex < 11.5)
        ).astype(np.uint8)
        open_s = ((~excl) & (obstacle_s == 0) & (road_s == 0) & (tex < 16.5) & (val >= 52)).astype(np.uint8)

        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        open_s = cv2.morphologyEx(open_s, cv2.MORPH_OPEN, k5)
        obstacle_s = cv2.morphologyEx(obstacle_s, cv2.MORPH_CLOSE, k5)

        def up(m: np.ndarray) -> np.ndarray:
            return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) if scale < 0.99 else m

        water_mask = up(water_s)
        water_sources: list[EdgeWaterBody] = []
        if np.any(water_mask):
            total_px = float(max(h * w, 1))
            n_src, _, stats, centroids = cv2.connectedComponentsWithStats(water_mask, connectivity=8)
            for lbl in range(1, n_src):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area > 0:
                    water_sources.append(
                        EdgeWaterBody(
                            centroid_xy=(float(centroids[lbl][0]), float(centroids[lbl][1])),
                            area_px=area,
                            area_pct=(area / total_px) * 100.0,
                        )
                    )
            water_sources.sort(key=lambda s: s.area_px, reverse=True)

        self._cached = EdgeTerrainMasks(
            road_mask=up(road_s),
            open_area_mask=up(open_s),
            obstacle_mask=up(obstacle_s),
            water_mask=water_mask,
            sky_mask=up(sky_s),
            elevation_mask=np.zeros((h, w), dtype=np.uint8),
            water_sources=water_sources,
            non_aerial_ratio=0.0,
            updated=True,
        )
        return self._cached


class JetsonEdgeMissionRunner:
    """Complete Zero-PyTorch Jetson Nano (4 GB) / Orin Edge Mission Pipeline.

    Executes YOLO11-seg (TensorRT/ONNX) + Zero-VRAM Spectral Terrain + Nadir View Gate +
    Burned->Unburned Dipole Spread + Forward Risk Zone + Safe Zone (HLZ) + Edge HUD
    without loading PyTorch, Ultralytics, SAHI, or HuggingFace Transformers into memory.
    """

    def __init__(
        self,
        model_path: str | Path = "models/trained/fire_seg_v1.onnx",
        config_path: str | Path | None = None,
        max_proc_width: int = 640,
    ) -> None:
        self.config = load_mission_config(config_path)
        self.max_proc_width = max(256, int(max_proc_width))

        fcfg = self.config.get("models", {}).get("fire_seg", {})
        self.fire_engine = JetsonFireSegEngine(
            model_path=model_path,
            fire_conf=fcfg.get("conf", 0.35),
            smoke_conf=fcfg.get("smoke_conf", 0.45),
            smoke_veto_conf=fcfg.get("smoke_veto_conf", 0.15),
            detect_smoke=fcfg.get("detect_smoke", False),
            iou_threshold=fcfg.get("iou", 0.45),
        )
        self.terrain_engine = LightweightSpectralTerrain(stride=6, proxy_max_dim=320)
        self.view_classifier = NadirViewClassifier.from_config(self.config)
        self.spread_analyzer = FireSpreadRiskAnalyzer.from_config(self.config)
        self.hlz_analyzer = HLZAnalyzer.from_config(self.config)
        self.georeferencer = GeoReferencer()
        self.telemetry_provider = SimulatedTelemetryProvider.from_config(self.config)

        self._smooth_centroid: tuple[float, float] | None = None
        self._smooth_fps: float | None = None

    def reset(self) -> None:
        self.terrain_engine.reset()
        self.view_classifier.reset()
        self.spread_analyzer.reset()
        self.hlz_analyzer.reset()
        self._smooth_centroid = None
        self._smooth_fps = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        video_fps: float = 30.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Process one frame in Zero-PyTorch mode and return (hud_bgr, telemetry_dict)."""
        t0 = time.perf_counter()
        if frame_bgr.shape[1] > self.max_proc_width:
            sc = self.max_proc_width / float(frame_bgr.shape[1])
            nh = max(64, int(round(frame_bgr.shape[0] * sc)))
            frame_bgr = cv2.resize(frame_bgr, (self.max_proc_width, nh), interpolation=cv2.INTER_AREA)

        h, w = frame_bgr.shape[:2]
        fire_out = self.fire_engine.predict(frame_bgr)
        terrain = self.terrain_engine.segment(
            frame_bgr,
            fire_mask=fire_out.fire_mask,
            smoke_veto_mask=fire_out.raw_smoke_mask,
        )
        view_mode = self.view_classifier.classify(
            frame_bgr=frame_bgr,
            sky_mask=terrain.sky_mask,
            non_aerial_ratio=terrain.non_aerial_ratio,
        )

        tel = self.telemetry_provider.get_telemetry(frame_idx=frame_idx, fps=video_fps)
        gsd = self.georeferencer.compute_gsd(tel, w, h)

        moments = cv2.moments((fire_out.fire_mask > 0).astype(np.uint8))
        area = float(moments["m00"])
        if area >= 35.0:
            cx, cy = float(moments["m10"] / area), float(moments["m01"] / area)
            self._smooth_centroid = (
                (cx, cy)
                if self._smooth_centroid is None
                else (0.18 * cx + 0.82 * self._smooth_centroid[0], 0.18 * cy + 0.82 * self._smooth_centroid[1])
            )
            fire_active = True
        else:
            self._smooth_centroid = None
            fire_active = False

        spread = self.spread_analyzer.analyze(
            frame_bgr=frame_bgr,
            fire_mask=fire_out.fire_mask,
            fire_centroid=self._smooth_centroid,
            road_mask=terrain.road_mask,
            water_mask=terrain.water_mask,
            sky_mask=terrain.sky_mask,
            is_nadir_view=view_mode.is_nadir,
            gsd_m_per_px=gsd,
        )
        hlz = self.hlz_analyzer.analyze(
            open_area_mask=terrain.open_area_mask,
            obstacle_mask=terrain.obstacle_mask,
            water_mask=terrain.water_mask,
            fire_mask=fire_out.fire_mask,
            smoke_mask=fire_out.smoke_mask,
            fire_centroid=self._smooth_centroid,
            risk_zone_mask=spread.risk_zone_mask if view_mode.is_nadir else None,
            is_nadir_view=view_mode.is_nadir,
            gsd_m_per_px=gsd,
        )

        inst_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        self._smooth_fps = inst_fps if self._smooth_fps is None else (0.15 * inst_fps + 0.85 * self._smooth_fps)

        hud = self._draw_edge_hud(frame_bgr, fire_out, view_mode, spread, hlz, self._smooth_fps)
        total_px = float(max(h * w, 1))
        payload = {
            "frame_idx": frame_idx,
            "fps": round(self._smooth_fps, 2),
            "backend": self.fire_engine.provider_name,
            "input_hw": list(self.fire_engine.input_hw),
            "fire_active": fire_active,
            "fire_area_pct": round(fire_out.fire_area_px / total_px * 100.0, 3),
            "view_mode": view_mode.to_dict(),
            "spread_risk": spread.to_dict(),
            "hlz": hlz.to_dict(),
            "water_sources": [ws.to_dict() for ws in terrain.water_sources],
        }
        return hud, payload

    @staticmethod
    def _draw_edge_hud(
        frame_bgr: np.ndarray,
        fire_out: EdgeFireSegOutput,
        view_mode: ViewModeResult,
        spread: SpreadRiskResult,
        hlz: HLZResult,
        fps: float,
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        vis = frame_bgr.copy()
        if np.any(fire_out.fire_mask):
            tint = vis.copy()
            tint[fire_out.fire_mask > 0] = (0, 52, 255)
            vis = cv2.addWeighted(tint, 0.38, vis, 0.62, 0)
            cnts, _ = cv2.findContours(fire_out.fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 220, 255), 2, cv2.LINE_AA)

        if view_mode.is_nadir and spread.active:
            if np.any(spread.risk_zone_mask):
                yy, xx = np.indices((h, w))
                stripe = ((xx + yy) % 12 < 2) & (spread.risk_zone_mask > 0)
                vis[stripe] = (0, 175, 255)
            if spread.origin_xy is not None and spread.target_xy is not None:
                p0 = (int(round(spread.origin_xy[0])), int(round(spread.origin_xy[1])))
                p1 = (int(round(spread.target_xy[0])), int(round(spread.target_xy[1])))
                cv2.arrowedLine(vis, p0, p1, (0, 235, 255), 3, cv2.LINE_AA, tipLength=0.22)

        if view_mode.is_nadir and hlz.found and hlz.center_xy is not None:
            hc = (int(round(hlz.center_xy[0])), int(round(hlz.center_xy[1])))
            cv2.circle(vis, hc, max(12, int(round(hlz.radius_px))), (65, 235, 105), 2, cv2.LINE_AA)
            cv2.putText(vis, "H", (hc[0] - 5, hc[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (65, 235, 105), 2, cv2.LINE_AA)

        cv2.rectangle(vis, (10, 10), (315, 102), (12, 16, 22), -1)
        cv2.rectangle(vis, (10, 10), (315, 102), (0, 210, 255), 1)
        cv2.putText(vis, f"JETSON EDGE ZERO-PYTORCH | {fps:.1f} FPS", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 225, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"Mod: {view_mode.mode_code} | Yayilim: {spread.compass}", (18, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(vis, f"Guvenli Bolge: {hlz.risk_status}", (18, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (110, 240, 155), 1, cv2.LINE_AA)
        return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-PyTorch Jetson Nano/Orin Edge Wildfire Runner")
    parser.add_argument("--model", type=str, default="models/trained/fire_seg_v1.onnx", help="Path to .engine or .onnx")
    parser.add_argument("--source", type=str, default=None, help="Path to UAV video (optional)")
    parser.add_argument("--max-frames", type=int, default=45, help="Maximum frames to process")
    args = parser.parse_args()

    runner = JetsonEdgeMissionRunner(model_path=args.model)
    print(f"[JETSON EDGE] Backend: {runner.fire_engine.provider_name} | Input: {runner.fire_engine.input_hw} | PyTorch Loaded: {'torch' in sys.modules}")

    if args.source:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {args.source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = 0
        t0 = time.perf_counter()
        while n < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            _, tel = runner.process_frame(frame, frame_idx=n, video_fps=fps)
            n += 1
        cap.release()
        dt = max(time.perf_counter() - t0, 1e-6)
        rss_mb = _get_process_rss_mb()
        print(
            f"[JETSON EDGE] Processed {n} frames in {dt:.2f}s ({n / dt:.1f} FPS) | "
            f"Host Process RSS: {rss_mb:.1f} MB | PyTorch Loaded: {'torch' in sys.modules}"
        )


if __name__ == "__main__":
    main()

"""Export 640x640 (Orin/Workstation) & 416x416 (Jetson Nano 4GB) ONNX models and benchmark PyTorch vs Zero-PyTorch Edge."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from deploy.jetson.jetson_trt_runtime import JetsonFireSegEngine  # noqa: E402
from src.config import (  # noqa: E402
    ensure_writable_cache_dirs,
    get_yolo_fp16_kwargs,
    load_mission_config,
    resolve_project_path,
)

ensure_writable_cache_dirs()

# Help ONNX Runtime locate CUDA/cuDNN DLLs bundled with PyTorch on Windows
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.exists():
        os.add_dll_directory(str(torch_lib))

import onnxruntime as ort  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def export_to_onnx(
    pt_path: Path,
    onnx_dst: Path,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
    half: bool = True,
) -> tuple[Path, bool]:
    """Export YOLO11s-seg PyTorch weights to ONNX at target resolution with graceful FP16/FP32 handling."""
    use_gpu = torch.cuda.is_available()
    use_half = bool(half and use_gpu)
    device: int | str = 0 if use_gpu else "cpu"

    model = YOLO(str(pt_path))
    fp16_kw = get_yolo_fp16_kwargs(use_half)
    try:
        exported_path = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            device=device,
            **fp16_kw,
        )
    except Exception as exc:
        if use_half:
            print(f"[UYARI] FP16 ONNX export basarisiz ({exc}); FP32 ile yeniden deneniyor...")
            use_half = False
            exported_path = model.export(
                format="onnx",
                imgsz=imgsz,
                opset=opset,
                simplify=simplify,
                half=False,
                device=device,
            )
        else:
            raise

    src_path = Path(exported_path)
    onnx_dst.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() != onnx_dst.resolve():
        src_path.replace(onnx_dst)
    return onnx_dst, use_half


def benchmark_pytorch(
    pt_path: Path,
    sample_bgr: np.ndarray,
    imgsz: int,
    warmup: int,
    iters: int,
    use_half: bool,
) -> dict[str, Any]:
    """Benchmark PyTorch (.pt) inference latency and FPS."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    half_flag = bool(use_half and device.startswith("cuda"))
    model = YOLO(str(pt_path))
    model.to(device)
    fp16_kw = get_yolo_fp16_kwargs(half_flag)

    with torch.inference_mode():
        for _ in range(warmup):
            model.predict(
                source=sample_bgr,
                imgsz=imgsz,
                conf=0.35,
                retina_masks=True,
                device=device,
                verbose=False,
                **fp16_kw,
            )
        _sync_cuda()

        times_ms: list[float] = []
        for _ in range(iters):
            _sync_cuda()
            t0 = time.perf_counter()
            model.predict(
                source=sample_bgr,
                imgsz=imgsz,
                conf=0.35,
                retina_masks=True,
                device=device,
                verbose=False,
                **fp16_kw,
            )
            _sync_cuda()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    return {
        "backend": f"PyTorch (.pt {imgsz}x{imgsz})",
        "provider": f"{device} ({'FP16' if half_flag else 'FP32'})",
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def benchmark_jetson_zero_pytorch_engine(
    onnx_path: Path,
    sample_bgr: np.ndarray,
    label: str,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Benchmark full Zero-PyTorch JetsonFireSegEngine (letterbox + ONNXRuntime + NumPy NMS & mask decode)."""
    engine = JetsonFireSegEngine(model_path=onnx_path, fire_conf=0.35)
    for _ in range(warmup):
        engine.predict(sample_bgr)
    _sync_cuda()

    times_ms: list[float] = []
    for _ in range(iters):
        _sync_cuda()
        t0 = time.perf_counter()
        engine.predict(sample_bgr)
        _sync_cuda()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    return {
        "backend": label,
        "provider": engine.provider_name,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def load_sample_frame(imgsz: int) -> np.ndarray:
    """Grab an active fire frame from test_videos/ if available, else generate a deterministic synthetic frame."""
    vid_dir = resolve_project_path("test_videos")
    if vid_dir.exists():
        for p in sorted(vid_dir.iterdir()):
            if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
                cap = cv2.VideoCapture(str(p))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total > 190:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 195)
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    return frame
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX Export (640 + 416 Jetson Nano) & Edge Benchmark")
    parser.add_argument("--config", type=str, default=None, help="Path to mission_config.yaml")
    parser.add_argument("--iters", type=int, default=None, help="Post-warmup benchmark iterations")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations")
    parser.add_argument("--export-nano", action="store_true", default=True, help="Also export 416x416 Jetson Nano ONNX")
    args = parser.parse_args()

    cfg = load_mission_config(args.config)
    bcfg = cfg.get("benchmark", {})
    pt_path = resolve_project_path(cfg["models"]["fire_seg"]["weights"])
    onnx_640_path = resolve_project_path(bcfg.get("onnx_path", "models/trained/fire_seg_v1.onnx"))
    onnx_416_path = resolve_project_path(bcfg.get("nano_onnx_path", "models/trained/fire_seg_v1_nano416.onnx"))
    results_path = resolve_project_path(bcfg.get("results_path", "runs/benchmarks/benchmark_results.json"))

    imgsz = int(bcfg.get("imgsz", 640))
    nano_imgsz = int(bcfg.get("nano_imgsz", 416))
    opset = int(bcfg.get("opset", 17))
    simplify = bool(bcfg.get("simplify", True))
    half = bool(bcfg.get("half", True))
    warmup = int(args.warmup if args.warmup is not None else bcfg.get("warmup_iters", 10))
    iters = int(args.iters if args.iters is not None else bcfg.get("benchmark_iters", 50))

    if not pt_path.exists():
        raise FileNotFoundError(f"Trained PyTorch weights not found: {pt_path}")

    # Export 416x416 first (moves default fire_seg_v1.onnx -> fire_seg_v1_nano416.onnx), then 640x640
    print(f"[1/4] Jetson Nano Edge ONNX Export ({nano_imgsz}x{nano_imgsz}): {pt_path.name} -> {onnx_416_path.name}")
    exported_416, _ = export_to_onnx(pt_path, onnx_416_path, imgsz=nano_imgsz, opset=opset, simplify=simplify, half=half)

    print(f"[2/4] Standard ONNX Export ({imgsz}x{imgsz}): {pt_path.name} -> {onnx_640_path.name}")
    exported_640, exported_half = export_to_onnx(pt_path, onnx_640_path, imgsz=imgsz, opset=opset, simplify=simplify, half=half)

    sample_frame = load_sample_frame(imgsz)

    print(f"[3/4] Running PyTorch vs Zero-PyTorch Edge Benchmarks ({warmup} warmup + {iters} frames)...")
    pt_640 = benchmark_pytorch(pt_path, sample_frame, imgsz=imgsz, warmup=warmup, iters=iters, use_half=half)
    ort_640 = benchmark_jetson_zero_pytorch_engine(
        exported_640, sample_frame, label=f"Zero-PyTorch Edge ({imgsz}x{imgsz})", warmup=warmup, iters=iters
    )
    ort_416 = benchmark_jetson_zero_pytorch_engine(
        exported_416, sample_frame, label=f"Jetson Nano Profile ({nano_imgsz}x{nano_imgsz})", warmup=warmup, iters=iters
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    payload = {
        "hardware": gpu_name,
        "opset": opset,
        "simplify": simplify,
        "onnx_half": exported_half,
        "warmup_iters": warmup,
        "benchmark_iters": iters,
        "pt_model_size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "onnx_640_size_mb": round(exported_640.stat().st_size / (1024 * 1024), 2),
        "onnx_416_size_mb": round(exported_416.stat().st_size / (1024 * 1024), 2),
        "pytorch_640": pt_640,
        "zero_pytorch_edge_640": ort_640,
        "jetson_nano_edge_416": ort_416,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 92)
    print(f"  BENCHMARK SONUCLARI | Donanim: {gpu_name} | {iters} kare (Mask Decode Dahil)")
    print("=" * 92)
    print(f"  {'Backend / Profil':<32} {'Saglayici':<30} {'Ort. (ms)':>9} {'P95 (ms)':>9} {'FPS':>8}")
    print("-" * 92)
    for m in (pt_640, ort_640, ort_416):
        print(f"  {m['backend']:<32} {m['provider']:<30} {m['mean_ms']:>9.2f} {m['p95_ms']:>9.2f} {m['fps']:>8.1f}")
    print("=" * 92)


if __name__ == "__main__":
    main()

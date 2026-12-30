"""Export fire_seg_v1.pt to ONNX and benchmark PyTorch vs ONNX Runtime inference speed."""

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

from src.config import ensure_writable_cache_dirs, load_mission_config, resolve_project_path  # noqa: E402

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
    """Export YOLO11s-seg PyTorch weights to ONNX with graceful FP16/FP32 handling."""
    use_gpu = torch.cuda.is_available()
    use_half = bool(half and use_gpu)
    device: int | str = 0 if use_gpu else "cpu"

    model = YOLO(str(pt_path))
    exported_path: str | None = None

    try:
        exported_path = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            half=use_half,
            device=device,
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

    with torch.inference_mode():
        for _ in range(warmup):
            model.predict(
                source=sample_bgr,
                imgsz=imgsz,
                conf=0.35,
                retina_masks=True,
                half=half_flag,
                device=device,
                verbose=False,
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
                half=half_flag,
                device=device,
                verbose=False,
            )
            _sync_cuda()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    p50_ms = float(np.percentile(times_ms, 50))
    p95_ms = float(np.percentile(times_ms, 95))
    return {
        "backend": "PyTorch (.pt)",
        "provider": f"{device} ({'FP16' if half_flag else 'FP32'})",
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def benchmark_onnxruntime(
    onnx_path: Path,
    sample_bgr: np.ndarray,
    imgsz: int,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Benchmark ONNX Runtime (.onnx) inference latency and FPS (including preprocessing)."""
    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    active_provider = session.get_providers()[0]
    inp_meta = session.get_inputs()[0]
    input_name = inp_meta.name
    expect_fp16 = "float16" in str(inp_meta.type).lower()
    np_dtype = np.float16 if expect_fp16 else np.float32

    def preprocess(img_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]
        return (chw.astype(np.float32) / 255.0).astype(np_dtype)

    for _ in range(warmup):
        inp = preprocess(sample_bgr)
        session.run(None, {input_name: inp})
    _sync_cuda()

    times_ms: list[float] = []
    for _ in range(iters):
        _sync_cuda()
        t0 = time.perf_counter()
        inp = preprocess(sample_bgr)
        session.run(None, {input_name: inp})
        _sync_cuda()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    p50_ms = float(np.percentile(times_ms, 50))
    p95_ms = float(np.percentile(times_ms, 95))
    precision = "FP16" if expect_fp16 else "FP32"
    return {
        "backend": "ONNX Runtime (.onnx)",
        "provider": f"{active_provider} ({precision})",
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def load_sample_frame(imgsz: int) -> np.ndarray:
    """Grab a real frame from test_videos/ if available, else generate a deterministic synthetic frame."""
    vid_dir = resolve_project_path("test_videos")
    if vid_dir.exists():
        for p in sorted(vid_dir.iterdir()):
            if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
                cap = cv2.VideoCapture(str(p))
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    return frame
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX Export & PyTorch vs ONNX Runtime Benchmark")
    parser.add_argument("--config", type=str, default=None, help="Path to mission_config.yaml")
    parser.add_argument("--iters", type=int, default=None, help="Post-warmup benchmark iterations")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations")
    args = parser.parse_args()

    cfg = load_mission_config(args.config)
    bcfg = cfg.get("benchmark", {})
    pt_path = resolve_project_path(cfg["models"]["fire_seg"]["weights"])
    onnx_path = resolve_project_path(bcfg.get("onnx_path", "models/trained/fire_seg_v1.onnx"))
    results_path = resolve_project_path(bcfg.get("results_path", "runs/benchmarks/benchmark_results.json"))

    imgsz = int(bcfg.get("imgsz", 640))
    opset = int(bcfg.get("opset", 17))
    simplify = bool(bcfg.get("simplify", True))
    half = bool(bcfg.get("half", True))
    warmup = int(args.warmup if args.warmup is not None else bcfg.get("warmup_iters", 10))
    iters = int(args.iters if args.iters is not None else bcfg.get("benchmark_iters", 50))

    if not pt_path.exists():
        raise FileNotFoundError(f"Trained PyTorch weights not found: {pt_path}")

    print(f"[1/3] ONNX Export baslatiliyor: {pt_path} -> {onnx_path} (opset={opset}, simplify={simplify}, half={half})")
    exported_onnx, exported_half = export_to_onnx(
        pt_path=pt_path,
        onnx_dst=onnx_path,
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        half=half,
    )
    print(f"      ONNX hazir: {exported_onnx} ({exported_onnx.stat().st_size / (1024 * 1024):.2f} MB)")

    sample_frame = load_sample_frame(imgsz)

    print(f"[2/3] PyTorch (.pt) benchmark calisiyor ({warmup} warmup + {iters} kare)...")
    pt_metrics = benchmark_pytorch(pt_path, sample_frame, imgsz=imgsz, warmup=warmup, iters=iters, use_half=half)

    print(f"[3/3] ONNX Runtime (.onnx) benchmark calisiyor ({warmup} warmup + {iters} kare)...")
    ort_metrics = benchmark_onnxruntime(exported_onnx, sample_frame, imgsz=imgsz, warmup=warmup, iters=iters)

    speedup = round(pt_metrics["mean_ms"] / max(ort_metrics["mean_ms"], 1e-6), 2)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    payload = {
        "hardware": gpu_name,
        "imgsz": imgsz,
        "opset": opset,
        "simplify": simplify,
        "onnx_half": exported_half,
        "warmup_iters": warmup,
        "benchmark_iters": iters,
        "pt_model_size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2),
        "onnx_model_size_mb": round(exported_onnx.stat().st_size / (1024 * 1024), 2),
        "pytorch": pt_metrics,
        "onnxruntime": ort_metrics,
        "speedup_x": speedup,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print("\n" + "=" * 86)
    print(f"  BENCHMARK SONUCLARI | Donanim: {gpu_name} | imgsz={imgsz} | {iters} kare")
    print("=" * 86)
    print(f"  {'Backend':<24} {'Saglayici':<30} {'Ort. (ms)':>10} {'P95 (ms)':>10} {'FPS':>8}")
    print("-" * 86)
    for m in (pt_metrics, ort_metrics):
        print(f"  {m['backend']:<24} {m['provider']:<30} {m['mean_ms']:>10.2f} {m['p95_ms']:>10.2f} {m['fps']:>8.1f}")
    print("-" * 86)
    print(f"  Hizlanma Orani (ONNX / PyTorch): {speedup:.2f}x")
    print(f"  JSON Raporu: {results_path}")
    print("=" * 86)


if __name__ == "__main__":
    main()

"""INT8 Entropy Calibrator (IInt8EntropyCalibrator2) for NVIDIA Jetson Orin Nano / Orin NX TensorRT builds.

Hardware Precision Note:
- Classic Jetson Nano (4 GB, Maxwell GM20B `sm_53`) has native FP16 execution (2x FP32 throughput)
  but NO INT8 Tensor Cores -> always compile with `--fp16` at `416x416` on Jetson Nano.
- Jetson Xavier NX (`sm_72`) and Jetson Orin Nano / Orin NX (`sm_87`) include INT8 Tensor Cores & DLA ->
  use this entropy calibrator to generate an INT8 calibration cache (`fire_seg_int8.calib`) for maximum FPS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from deploy.jetson.jetson_trt_runtime import letterbox_bgr


def preprocess_calibration_batch(image_paths: Sequence[Path], input_hw: tuple[int, int] = (640, 640)) -> np.ndarray:
    """Load and letterbox-normalize a batch of calibration images into contiguous NCHW float32."""
    ih, iw = input_hw
    batch: list[np.ndarray] = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        padded, _, _ = letterbox_bgr(img, target_size=(iw, ih))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        batch.append(chw)
    if not batch:
        raise ValueError("No readable images found in calibration batch.")
    return np.ascontiguousarray(np.stack(batch, axis=0), dtype=np.float32)


def build_trt_int8_calibrator(
    calib_dir: str | Path,
    cache_file: str | Path = "deploy/jetson/fire_seg_int8.calib",
    input_hw: tuple[int, int] = (640, 640),
    batch_size: int = 8,
    max_images: int = 256,
) -> object:
    """Create a TensorRT IInt8EntropyCalibrator2 instance on Jetson Xavier / Orin targets."""
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda
    import tensorrt as trt

    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs = sorted(p for p in Path(calib_dir).rglob("*") if p.suffix.lower() in img_exts)[:max_images]
    if not all_imgs:
        raise FileNotFoundError(f"No calibration images found under: {calib_dir}")

    cache_path = Path(cache_file)

    class WildfireEntropyCalibrator(trt.IInt8EntropyCalibrator2):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.batch_size = batch_size
            self.cursor = 0
            nbytes = int(batch_size * 3 * input_hw[0] * input_hw[1] * np.dtype(np.float32).itemsize)
            self.device_input = cuda.mem_alloc(nbytes)

        def get_batch_size(self) -> int:
            return self.batch_size

        def get_batch(self, names: list[str]) -> list[int] | None:  # noqa: ARG002
            if self.cursor + self.batch_size > len(all_imgs):
                return None
            slice_paths = all_imgs[self.cursor : self.cursor + self.batch_size]
            self.cursor += self.batch_size
            host_batch = preprocess_calibration_batch(slice_paths, input_hw=input_hw)
            cuda.memcpy_htod(self.device_input, host_batch)
            return [int(self.device_input)]

        def read_calibration_cache(self) -> bytes | None:
            return cache_path.read_bytes() if cache_path.exists() else None

        def write_calibration_cache(self, cache: bytes) -> None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(cache)

    return WildfireEntropyCalibrator()

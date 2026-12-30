"""Unit, parity, and Zero-PyTorch subprocess isolation tests for NVIDIA Jetson Nano/Orin edge suite."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from deploy.jetson.jetson_trt_runtime import (
    JetsonFireSegEngine,
    LightweightSpectralTerrain,
    decode_yolo11_seg_outputs,
    letterbox_bgr,
    nms_numpy,
)
from src.config import PROJECT_ROOT, apply_hardware_profile, load_mission_config
from src.detection.fire_detector import FireDetector
from src.pipeline.mission_engine import MissionEngine


def test_yolo11_seg_numpy_decoder_box_cropping_and_nms() -> None:
    """Pure NumPy YOLO11-seg decoder unpads letterbox, suppresses duplicates, and crops prototype bleed."""
    orig_h, orig_w = 360, 640
    inp_h, inp_w = 416, 416
    proto_h, proto_w = 104, 104

    dummy = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    _, gain, pad_xy = letterbox_bgr(dummy, target_size=(inp_w, inp_h))
    pad_l, pad_t = pad_xy

    # Create prototype #0 active everywhere to verify bounding-box cropping suppresses outside bleed
    protos = np.zeros((1, 32, proto_h, proto_w), dtype=np.float32)
    protos[0, 0, :, :] = 4.0

    # Place two overlapping fire boxes (NMS test) around original box (200, 100, 320, 220) + one low-conf smoke box
    bx1 = 200.0 * gain + pad_l
    by1 = 100.0 * gain + pad_t
    bx2 = 320.0 * gain + pad_l
    by2 = 220.0 * gain + pad_t
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    bw, bh = bx2 - bx1, by2 - by1

    pred = np.zeros((1, 38, 20), dtype=np.float32)
    # Anchor 0: strong fire detection (score=0.88)
    pred[0, 0:4, 0] = [cx, cy, bw, bh]
    pred[0, 4, 0] = 0.88
    pred[0, 6, 0] = 3.0
    # Anchor 1: duplicate overlapping fire detection (score=0.71) -> should be removed by NMS
    pred[0, 0:4, 1] = [cx + 2.0, cy + 1.0, bw, bh]
    pred[0, 4, 1] = 0.71
    pred[0, 6, 1] = 3.0
    # Anchor 2: weak smoke detection (score=0.22 -> above veto 0.15, below display 0.45)
    pred[0, 0:4, 2] = [80.0, 150.0, 50.0, 50.0]
    pred[0, 5, 2] = 0.22
    pred[0, 6, 2] = 3.0

    out = decode_yolo11_seg_outputs(
        pred_raw=pred,
        proto_raw=protos,
        orig_shape=(orig_h, orig_w),
        input_shape=(inp_h, inp_w),
        gain=gain,
        pad_xy=pad_xy,
        fire_conf=0.35,
        smoke_conf=0.45,
        smoke_veto_conf=0.15,
        detect_smoke=False,
    )

    assert len(out.boxes_xyxy) == 1
    assert out.fire_area_px > 4000
    # Outside box (200..320, 100..220), prototype bleed must be strictly 0
    assert np.count_nonzero(out.fire_mask[:85, :]) == 0
    assert np.count_nonzero(out.fire_mask[:, :185]) == 0
    assert np.count_nonzero(out.fire_mask[:, 335:]) == 0
    # Smoke display is off, but internal raw_smoke_mask must capture the 0.22 veto region
    assert out.smoke_area_px == 0
    assert int(np.count_nonzero(out.raw_smoke_mask)) > 100


def test_lightweight_spectral_terrain_water_smoke_veto_and_clearings() -> None:
    """LightweightSpectralTerrain runs in 0 MB VRAM, detects blue water, vetoes smoke, and separates clearings."""
    h, w = 360, 640
    frame = np.full((h, w, 3), (72, 132, 86), dtype=np.uint8)  # Smooth open grass clearing
    # Deep blue reservoir on bottom-left
    cv2.ellipse(frame, (150, 260), (95, 55), 0, 0, 360, (185, 110, 32), -1)
    # Bluish-grey smoke plume on bottom-right that must be vetoed by smoke_veto_mask
    cv2.rectangle(frame, (430, 180), (600, 320), (165, 145, 120), -1)

    smoke_veto = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(smoke_veto, (430, 180), (600, 320), 1, -1)

    engine = LightweightSpectralTerrain(stride=1)
    masks = engine.segment(frame, smoke_veto_mask=smoke_veto)

    assert len(masks.water_sources) == 1
    assert 80.0 < masks.water_sources[0].centroid_xy[0] < 230.0
    assert np.count_nonzero(masks.water_mask[180:320, 430:600]) == 0
    assert np.count_nonzero(masks.open_area_mask) > int(h * w * 0.25)


def test_hardware_profile_edge_nano_skips_heavy_models() -> None:
    """edge_nano hardware profile disables SegFormer & SAHI/LivingDetector, keeping active VRAM ultra-low."""
    cfg = load_mission_config()
    nano_cfg = apply_hardware_profile(cfg, "edge_nano")
    assert nano_cfg["models"]["fire_seg"]["imgsz"] == 416
    assert nano_cfg["pipeline"]["max_proc_width"] == 640
    assert nano_cfg["models"]["living"]["enabled"] is False
    assert nano_cfg["models"]["terrain"]["enabled"] is False
    assert nano_cfg["models"]["terrain"]["mode"] == "spectral_zero_vram"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    engine = MissionEngine(config=cfg, profile="edge_nano")
    assert engine.living_detector is None
    assert engine.terrain_segmenter.enabled is False

    frame = np.full((480, 640, 3), (45, 105, 52), dtype=np.uint8)
    frame[:, :260] = (32, 33, 35)
    cv2.circle(frame, (270, 240), 32, (10, 85, 255), -1)
    out = engine.process_frame(frame, frame_idx=0, video_fps=25.0)
    assert out.hud_frame.shape[1] <= 640
    assert out.tactical_map_frame.shape == (520, 640, 3)

    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        assert peak_mb < 350.0, f"edge_nano VRAM unexpectedly high: {peak_mb:.1f} MB"


def test_zero_pytorch_subprocess_isolation() -> None:
    """Verify deploy/jetson tactical stack executes end-to-end when torch/ultralytics/transformers are blocked."""
    code = """
import sys
for blocked in ('torch', 'torchvision', 'ultralytics', 'transformers', 'sahi', 'timm'):
    sys.modules[blocked] = None

import numpy as np
from deploy.jetson.jetson_trt_runtime import (
    LightweightSpectralTerrain,
    decode_yolo11_seg_outputs,
    letterbox_bgr,
)
from src.analysis.hlz_analyzer import HLZAnalyzer
from src.analysis.spread_risk_analyzer import FireSpreadRiskAnalyzer, NadirViewClassifier

frame = np.full((320, 480, 3), (42, 115, 50), dtype=np.uint8)
frame[:, :200] = (32, 34, 35)
_, gain, pad = letterbox_bgr(frame, (416, 416))
pred = np.zeros((1, 38, 10), dtype=np.float32)
pred[0, :4, 0] = [208.0, 208.0, 60.0, 60.0]
pred[0, 4, 0] = 0.90
pred[0, 6, 0] = 3.0
proto = np.ones((1, 32, 104, 104), dtype=np.float32)
seg = decode_yolo11_seg_outputs(pred, proto, (320, 480), (416, 416), gain, pad)
terr = LightweightSpectralTerrain(stride=1).segment(frame, fire_mask=seg.fire_mask)
vm = NadirViewClassifier().classify(frame, sky_mask=terr.sky_mask)
sp = FireSpreadRiskAnalyzer().analyze(frame, seg.fire_mask, (200.0, 160.0), is_nadir_view=vm.is_nadir)
hlz = HLZAnalyzer(min_hlz_radius_px=15).analyze(
    terr.open_area_mask, terr.obstacle_mask, terr.water_mask, seg.fire_mask, seg.smoke_mask,
    risk_zone_mask=sp.risk_zone_mask, is_nadir_view=vm.is_nadir
)
assert seg.fire_area_px > 500
assert vm.is_nadir is True
assert sp.active is True and sp.compass == 'D'
assert sys.modules.get('torch') is None
print('ZERO_PYTORCH_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-PyTorch subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "ZERO_PYTORCH_OK" in proc.stdout


def test_onnx_parity_with_pytorch_when_exported() -> None:
    """When fire_seg_v1.onnx exists, verify Zero-PyTorch mask decoder matches PyTorch fire_seg_v1.pt (IoU >= 0.88)."""
    onnx_path = PROJECT_ROOT / "models" / "trained" / "fire_seg_v1.onnx"
    vid_path = PROJECT_ROOT / "test_videos" / "wildfire_test.f397.mp4"
    if not onnx_path.exists() or not vid_path.exists():
        pytest.skip("Local ONNX export or sample video not present in CI")

    cap = cv2.VideoCapture(str(vid_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 195)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        pytest.skip("Could not read sample frame")

    pt_det = FireDetector(conf=0.35)
    edge_det = JetsonFireSegEngine(model_path=onnx_path, fire_conf=0.35)

    pt_mask = pt_det.detect(frame).fire_mask > 0
    edge_mask = edge_det.predict(frame).fire_mask > 0

    inter = float(np.count_nonzero(pt_mask & edge_mask))
    union = float(np.count_nonzero(pt_mask | edge_mask))
    assert union > 200.0
    iou = inter / union
    assert iou >= 0.88, f"ONNX vs PyTorch mask IoU too low: {iou:.3f}"

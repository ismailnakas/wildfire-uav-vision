"""Unit and end-to-end smoke tests for Wildfire UAV Vision tactical pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.analysis.hlz_analyzer import HLZAnalyzer
from src.analysis.spread_risk_analyzer import FireSpreadRiskAnalyzer, NadirViewClassifier
from src.config import PROJECT_ROOT, load_mission_config
from src.detection.living_detector import LivingDetection, LivingDetector
from src.detection.terrain_segmenter import TerrainMasks, TerrainSegmenter
from src.mapping.georeferencing import GeoReferencer, SimulatedTelemetryProvider, UAVTelemetry
from src.mapping.tactical_map import (
    EgoMotionEstimator,
    TacticalMapRenderer,
    VisualMosaicMapper,
    WorldGeoMapper,
)
from src.pipeline.mission_engine import MissionEngine
from src.pipeline.run_mission import VIDEO_EXTS, parse_args, run_mission


# ---------------------------------------------------------------------------
# 1. Unit Tests: Nadir View Gating, Burned->Unburned Spread & Risk, HLZ, Water
# ---------------------------------------------------------------------------


def test_nadir_view_classifier_gates_oblique_sky_indoor_and_night() -> None:
    """NadirViewClassifier accepts top-down forest views and rejects horizon-sky, indoor, and gimbal-oblique views."""
    clf = NadirViewClassifier(confirm_frames=2)
    h, w = 360, 640

    # 1. Top-down daylight forest frame -> Nadir True
    forest = np.full((h, w, 3), (45, 95, 52), dtype=np.uint8)
    no_sky = np.zeros((h, w), dtype=np.uint8)
    vm_nadir = clf.classify(forest, sky_mask=no_sky, non_aerial_ratio=0.0)
    assert vm_nadir.is_nadir is True
    assert vm_nadir.mode_code == "DIKEY"

    # 2. Oblique horizon sky in top 25% -> switches to Oblique False after confirm_frames
    sky_oblique = np.zeros((h, w), dtype=np.uint8)
    sky_oblique[:90, :] = 1
    clf.classify(forest, sky_mask=sky_oblique, non_aerial_ratio=0.0)
    vm_oblique = clf.classify(forest, sky_mask=sky_oblique, non_aerial_ratio=0.0)
    assert vm_oblique.is_nadir is False
    assert vm_oblique.mode_code == "EGIK"

    # 3. Indoor / horizontal non-aerial scene with scene_cut -> immediate Oblique False
    vm_indoor = clf.classify(forest, sky_mask=no_sky, non_aerial_ratio=0.45, scene_cut=True)
    assert vm_indoor.is_nadir is False

    # 4. Explicit shallow gimbal pitch (-25 deg) -> Oblique False
    vm_pitch = clf.classify(forest, sky_mask=no_sky, non_aerial_ratio=0.0, explicit_pitch_deg=-25.0, scene_cut=True)
    assert vm_pitch.is_nadir is False


def test_fire_spread_risk_burned_to_unburned_dipole_and_angular_stability() -> None:
    """FireSpreadRiskAnalyzer points steadily East (D ~90 deg) from burned charcoal/ash on left to green fuel on right."""
    h, w = 360, 640
    analyzer = FireSpreadRiskAnalyzer(max_turn_deg_per_frame=2.0, deadband_deg=5.0)

    # Left half: charred black/grey burned scar; Right half: vivid green unburned forest canopy
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :320] = (34, 35, 36)     # Charcoal / dark ash on West (left)
    frame[:, 320:] = (38, 128, 52)    # Green unburned forest on East (right)

    fire_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(fire_mask, (305, 110), (335, 250), 1, -1)  # North-South flame front at x=320

    res = analyzer.analyze(
        frame_bgr=frame,
        fire_mask=fire_mask,
        fire_centroid=(320.0, 180.0),
        is_nadir_view=True,
        gsd_m_per_px=0.25,
    )
    assert res.active is True
    assert res.gated_by_view is False
    assert res.compass == "D"
    assert res.azimuth_deg is not None and 75.0 <= res.azimuth_deg <= 105.0
    assert res.burned_area_pct > 1.0
    assert res.risk_area_m2 is not None and res.risk_area_m2 > 20.0

    # Verify Forward Risk Zone lies strictly ahead (to the East / right of x=320) of the fire front
    ys_r, xs_r = np.where(res.risk_zone_mask > 0)
    assert len(xs_r) > 200
    assert float(xs_r.mean()) > 345.0

    # Verify angular rate limiting prevents abrupt single-frame jumps when perturbed
    perturbed = frame.copy()
    perturbed[:180, :] = (38, 128, 52)  # Sudden North fuel perturbation
    res2 = analyzer.analyze(
        frame_bgr=perturbed,
        fire_mask=fire_mask,
        fire_centroid=(320.0, 180.0),
        is_nadir_view=True,
        gsd_m_per_px=0.25,
    )
    assert res2.azimuth_deg is not None and res.azimuth_deg is not None
    step_deg = abs((res2.azimuth_deg - res.azimuth_deg + 180.0) % 360.0 - 180.0)
    assert step_deg <= 2.05

    # Verify oblique view gating suppresses both spread and risk zone
    res_gated = analyzer.analyze(
        frame_bgr=frame,
        fire_mask=fire_mask,
        fire_centroid=(320.0, 180.0),
        is_nadir_view=False,
    )
    assert res_gated.active is False
    assert res_gated.gated_by_view is True
    assert np.count_nonzero(res_gated.risk_zone_mask) == 0


def test_hlz_analyzer_excludes_forward_risk_zone_and_gates_oblique() -> None:
    """HLZAnalyzer avoids placing Safe Zone inside forward risk zone and disables cleanly in oblique mode."""
    h, w = 300, 500
    open_area = np.zeros((h, w), dtype=np.uint8)
    zeros = np.zeros((h, w), dtype=np.uint8)
    fire = np.zeros((h, w), dtype=np.uint8)

    # Two clearings: slightly larger clearing on East (380, 150) r=55, safe clearing behind fire on West (110, 150) r=42
    cv2.circle(open_area, (380, 150), 55, 1, -1)
    cv2.circle(open_area, (110, 150), 42, 1, -1)
    cv2.circle(fire, (240, 150), 18, 1, -1)

    # Risk zone covers the Eastern clearing (fire advancing East)
    risk_zone = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(risk_zone, (255, 60), (470, 240), 1, -1)

    analyzer = HLZAnalyzer(fire_buffer_px=35, min_hlz_radius_px=24)
    res = analyzer.analyze(
        open_area_mask=open_area,
        obstacle_mask=zeros,
        water_mask=zeros,
        fire_mask=fire,
        smoke_mask=zeros,
        fire_centroid=(240.0, 150.0),
        risk_zone_mask=risk_zone,
        is_nadir_view=True,
        gsd_m_per_px=0.3,
    )
    assert res.found is True
    assert res.center_xy is not None
    # Must choose the Western clearing (~110, 150) outside the forward risk zone!
    assert res.center_xy[0] < 170.0

    # Oblique view gating
    res_oblique = analyzer.analyze(
        open_area_mask=open_area,
        obstacle_mask=zeros,
        water_mask=zeros,
        fire_mask=fire,
        smoke_mask=zeros,
        is_nadir_view=False,
    )
    assert res_oblique.found is False
    assert "PASIF" in res_oblique.risk_status


def test_hlz_hysteresis_lock_prevents_jumping() -> None:
    """HLZAnalyzer stays locked on an existing safe clearing instead of jumping to a barely larger one."""
    h, w = 300, 500
    open_area = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(open_area, (110, 150), 42, 1, -1)
    cv2.circle(open_area, (390, 150), 40, 1, -1)
    zeros = np.zeros((h, w), dtype=np.uint8)

    hlz = HLZAnalyzer(min_hlz_radius_px=24, switch_improvement_ratio=1.22, switch_confirm_frames=4)
    first = hlz.analyze(open_area, zeros, zeros, zeros, zeros)
    assert first.found and first.center_xy is not None and first.center_xy[0] < 160.0

    open_area2 = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(open_area2, (110, 150), 42, 1, -1)
    cv2.circle(open_area2, (390, 150), 45, 1, -1)
    second = hlz.analyze(open_area2, zeros, zeros, zeros, zeros)
    assert second.found and second.center_xy is not None and second.center_xy[0] < 160.0


def test_georeferencer_nadir_oblique_and_footprint() -> None:
    """GeoReferencer projects nadir/oblique pixels, computes footprint corners, and scales GSD."""
    geo = GeoReferencer()
    tel = UAVTelemetry(lat=37.1833, lon=28.3667, alt_m=120.0, yaw_deg=0.0, pitch_deg=-90.0, roll_deg=0.0)

    center_gps = geo.pixel_to_gps(320.0, 240.0, 640, 480, tel)
    assert center_gps is not None
    assert math.isclose(center_gps[0], tel.lat, abs_tol=1e-6)
    assert math.isclose(center_gps[1], tel.lon, abs_tol=1e-6)

    north_gps = geo.pixel_to_gps(320.0, 100.0, 640, 480, tel)
    east_gps = geo.pixel_to_gps(500.0, 240.0, 640, 480, tel)
    assert north_gps is not None and north_gps[0] > tel.lat
    assert east_gps is not None and east_gps[1] > tel.lon

    footprint = geo.compute_ground_footprint_gps(640, 480, tel)
    assert len(footprint) == 4

    sky = np.zeros((480, 640), dtype=np.uint8)
    sky[:160, :] = 1
    est_pitch = geo.estimate_pitch_from_sky(sky, default_pitch_deg=-90.0, fov_v_deg=48.0)
    assert -85.0 <= est_pitch <= -14.0

    gsd_120 = geo.compute_gsd(tel, 640, 480)
    tel_240 = UAVTelemetry(lat=37.1833, lon=28.3667, alt_m=240.0, yaw_deg=0.0, pitch_deg=-90.0)
    gsd_240 = geo.compute_gsd(tel_240, 640, 480)
    assert gsd_120 > 0.0
    assert math.isclose(gsd_240 / gsd_120, 2.0, rel_tol=0.02)

    sim = SimulatedTelemetryProvider()
    t0 = sim.get_telemetry(0, fps=30.0)
    t30 = sim.get_telemetry(30, fps=30.0)
    assert t30.timestamp_s > t0.timestamp_s


def test_living_detector_aerial_false_positive_filters() -> None:
    """LivingDetector rejects giant field/sky/smoke hallucinations while preserving valid small aerial targets."""
    cfg = load_mission_config()
    detector = LivingDetector.from_config(cfg)
    h, w = 854, 480

    sky_mask = np.zeros((h, w), dtype=np.uint8)
    sky_mask[:320, :] = 1
    smoke_mask = np.zeros((h, w), dtype=np.uint8)
    smoke_mask[350:550, 100:350] = 1
    fire_mask = np.zeros((h, w), dtype=np.uint8)

    raw = [
        LivingDetection("person", "person", 0.78, (10, 10, 250, 435), (130, 222)),
        LivingDetection("person", "person", 0.85, (150, 100, 210, 180), (180, 140)),
        LivingDetection("animal", "bear", 0.70, (150, 400, 200, 450), (175, 425)),
        LivingDetection("person", "person", 0.65, (60, 620, 82, 660), (71, 640)),
        LivingDetection("vehicle", "truck", 0.62, (280, 700, 355, 745), (317, 722)),
    ]

    kept = detector.filter_detections(
        raw_detections=raw,
        frame_shape=(h, w),
        fire_mask=fire_mask,
        smoke_mask=smoke_mask,
        sky_mask=sky_mask,
    )
    kept_labels = [(d.class_group, d.label) for d in kept]
    assert kept_labels == [("person", "person"), ("vehicle", "truck")]


def test_water_refinement_rejects_smoke_and_detects_lake() -> None:
    """TerrainSegmenter._refine_water_mask rejects grey smoke haze while detecting real daylight lakes."""
    cfg = load_mission_config()
    seg = TerrainSegmenter.from_config(cfg)
    h, w = 540, 960

    frame = np.full((h, w, 3), (75, 118, 82), dtype=np.uint8)
    cv2.ellipse(frame, (260, 330), (170, 110), 10, 0, 360, (165, 105, 38), -1)
    cv2.rectangle(frame, (600, 150), (880, 420), (145, 140, 136), -1)

    wprob = np.zeros((128, 128), dtype=np.float32)
    warg = np.zeros((128, 128), dtype=np.float32)
    wprob[55:105, 12:58] = 0.85
    warg[55:105, 12:58] = 1.0
    wprob[35:100, 78:118] = 0.85
    warg[35:100, 78:118] = 1.0

    sky_mask = np.zeros((h, w), dtype=np.uint8)
    fire_mask = np.zeros((h, w), dtype=np.uint8)
    smoke_veto = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(smoke_veto, (600, 150), (880, 420), 1, -1)

    refined = seg._refine_water_mask(frame, wprob, warg, sky_mask, fire_mask, smoke_veto)
    sources = seg.extract_water_sources(refined)
    assert len(sources) == 1
    assert 150.0 < sources[0].centroid_xy[0] < 380.0
    assert np.count_nonzero(refined[150:420, 600:880]) == 0


def test_cartographic_map_world_radar_and_autocropped_mosaic() -> None:
    """TacticalMapRenderer, WorldGeoMapper, and VisualMosaicMapper render cartographic panels without route clutter."""
    h, w = 240, 320
    frame = np.full((h, w, 3), (42, 110, 50), dtype=np.uint8)
    frame[:, :130] = (32, 34, 36)
    terrain = TerrainMasks.empty(h, w)
    terrain.open_area_mask[:, :] = 1
    terrain.road_mask[40:58, :] = 1
    terrain.water_mask[175:220, 20:90] = 1
    terrain.water_sources = TerrainSegmenter.extract_water_sources(terrain.water_mask)
    fire = np.zeros((h, w), dtype=np.uint8)
    smoke = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(fire, (140, 120), 20, 1, -1)

    view_mode = NadirViewClassifier().classify(frame, sky_mask=terrain.sky_mask)
    spread = FireSpreadRiskAnalyzer().analyze(
        frame_bgr=frame,
        fire_mask=fire,
        fire_centroid=(140.0, 120.0),
        road_mask=terrain.road_mask,
        water_mask=terrain.water_mask,
        is_nadir_view=True,
        gsd_m_per_px=0.25,
    )
    hlz = HLZAnalyzer(fire_buffer_px=20, min_hlz_radius_px=18).analyze(
        terrain.open_area_mask,
        terrain.obstacle_mask,
        terrain.water_mask,
        fire,
        smoke,
        (140.0, 120.0),
        risk_zone_mask=spread.risk_zone_mask,
        is_nadir_view=True,
    )
    living = [
        LivingDetection(
            "person",
            "person",
            0.85,
            (175, 110, 195, 135),
            (185, 122),
            in_danger_zone=True,
            gps=(37.1834, 28.3668),
        )
    ]

    tmap = TacticalMapRenderer(map_width=640, map_height=520).render(
        frame_shape=(h, w),
        terrain=terrain,
        fire_mask=fire,
        smoke_mask=smoke,
        fire_centroid=(140.0, 120.0),
        living_detections=living,
        hlz=hlz,
        spread_risk=spread,
        view_mode=view_mode,
        frame_bgr=frame,
        gsd_m_per_px=0.25,
    )
    assert tmap.shape == (520, 640, 3)
    assert tmap.dtype == np.uint8

    tel = UAVTelemetry(lat=37.1833, lon=28.3667, alt_m=120.0, yaw_deg=15.0, pitch_deg=-90.0)
    geo = GeoReferencer()
    footprint = geo.compute_ground_footprint_gps(w, h, tel)
    spread.risk_polygon_gps = [
        pt for pt in (geo.pixel_to_gps(px, py, w, h, tel) for px, py in spread.risk_polygon_xy) if pt is not None
    ]
    wmap = WorldGeoMapper(map_size=520, range_m=320.0).update(
        tel, footprint, (37.1835, 28.3669), terrain.water_sources, hlz, living, spread_risk=spread, is_nadir=True
    )
    assert wmap.shape == (520, 520, 3)

    ego = EgoMotionEstimator()
    rng = np.random.default_rng(1)
    dummy = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
    h_step, _, cut = ego.estimate(dummy)
    assert h_step.shape == (3, 3) and cut is False

    mosaic = VisualMosaicMapper(canvas_size=640, output_width=640, output_height=520)
    m1 = mosaic.update(dummy, None, fire, terrain.water_mask, spread.risk_zone_mask, scene_cut=False)
    assert m1.shape == (520, 640, 3)
    # Verify auto-cropped mosaic fills panel rather than leaving an empty black frame
    non_black_ratio = float(np.count_nonzero(m1.mean(axis=2) > 10.0)) / float(520 * 640)
    assert non_black_ratio > 0.85


# ---------------------------------------------------------------------------
# 2. End-to-End MissionEngine Tests (Synthetic + Real UAV Video)
# ---------------------------------------------------------------------------


def _create_synthetic_video(path: Path, num_frames: int = 12, width: int = 480, height: int = 320) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), (38, 104, 46), dtype=np.uint8)
        frame[:, : 160 + i * 2] = (32, 33, 35)
        cv2.rectangle(frame, (0, 250), (width, 276), (115, 120, 125), -1)
        cv2.circle(frame, (170 + i * 2, 150), 25 + i // 2, (10, 95, 255), -1)
        cv2.circle(frame, (170 + i * 2, 145), 14 + i // 3, (80, 220, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_mission_engine_synthetic_end_to_end(tmp_path: Path) -> None:
    """End-to-end MissionEngine smoke test on a synthetic multi-frame video."""
    syn_vid = _create_synthetic_video(tmp_path / "synthetic_fire.mp4", num_frames=12)
    out_dir = tmp_path / "mission_out"

    args = parse_args(
        [
            "--source",
            str(syn_vid),
            "--max-frames",
            "12",
            "--output-dir",
            str(out_dir),
            "--save",
        ]
    )
    report = run_mission(args)

    assert report["processed_frames"] == 12
    assert report["video_output"] is not None
    assert Path(report["video_output"]).exists()
    json_reports = list(out_dir.glob("*_report.json"))
    assert len(json_reports) == 1
    loaded = json.loads(json_reports[0].read_text(encoding="utf-8"))
    assert len(loaded["frames"]) == 12
    f0 = loaded["frames"][0]
    assert "water_area_pct" in f0
    assert "view_mode" in f0
    assert "spread_risk" in f0
    assert "route" not in f0
    if torch.cuda.is_available():
        assert report["peak_vram_mb"] < 7500.0


def test_mission_engine_real_uav_video_30_frames() -> None:
    """Live end-to-end test on first 30 frames of a real UAV wildfire video in test_videos/."""
    video_dir = PROJECT_ROOT / "test_videos"
    real_videos = (
        sorted(p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if video_dir.exists()
        else []
    )
    if not real_videos:
        pytest.skip("No real video found in test_videos/")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    cfg = load_mission_config()
    engine = MissionEngine(config=cfg)
    cap = cv2.VideoCapture(str(real_videos[0]))
    assert cap.isOpened()
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    processed = 0
    last_out = None
    try:
        while processed < 30:
            ret, frame = cap.read()
            if not ret:
                break
            last_out = engine.process_frame(frame, frame_idx=processed, video_fps=vid_fps)
            processed += 1
    finally:
        cap.release()

    assert processed == 30
    assert last_out is not None
    assert last_out.hud_frame.ndim == 3
    assert last_out.tactical_map_frame.shape == (520, 640, 3)
    assert last_out.world_map_frame.shape == (520, 520, 3)
    assert last_out.combined_frame.shape[0] == last_out.hud_frame.shape[0]
    assert last_out.telemetry.gsd_m_per_px > 0.0
    assert last_out.telemetry.smoke_area_pct == 0.0
    assert "route" not in last_out.telemetry.to_dict()

    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        assert peak_mb < 7500.0, f"VRAM budget exceeded: {peak_mb:.1f} MB"

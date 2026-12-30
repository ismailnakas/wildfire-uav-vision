"""Unified UAV wildfire tactical mission engine integrating perception, nadir-gated spread/risk, HLZ, and mapping."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from deploy.jetson.jetson_trt_runtime import LightweightSpectralTerrain
from src.analysis.hlz_analyzer import HLZAnalyzer, HLZResult
from src.analysis.spread_risk_analyzer import (
    FireSpreadRiskAnalyzer,
    NadirViewClassifier,
    SpreadRiskResult,
    ViewModeResult,
)
from src.config import apply_hardware_profile, load_mission_config
from src.detection.fire_detector import FireDetectionResult, FireDetector
from src.detection.living_detector import LivingDetection, LivingDetector
from src.detection.terrain_segmenter import TerrainMasks, TerrainSegmenter, WaterSource
from src.mapping.georeferencing import GeoReferencer, SimulatedTelemetryProvider, UAVTelemetry
from src.mapping.tactical_map import (
    EgoMotionEstimator,
    TacticalMapRenderer,
    VisualMosaicMapper,
    WorldGeoMapper,
    draw_dashed_contours,
    to_ascii_tr,
)


@dataclass
class FrameTelemetry:
    """Structured per-frame tactical telemetry payload."""

    frame_idx: int
    timestamp_s: float
    fps: float
    fire_area_pct: float
    burned_area_pct: float
    smoke_area_pct: float
    water_area_pct: float
    fire_active: bool
    fire_centroid_xy: tuple[float, float] | None
    fire_centroid_gps: tuple[float, float] | None
    view_mode: dict[str, Any]
    spread_risk: dict[str, Any]
    water_sources: list[dict[str, Any]]
    living_detections: list[dict[str, Any]]
    living_counts: dict[str, int]
    hlz: dict[str, Any]
    uav_telemetry: dict[str, Any]
    footprint_gps: list[list[float]]
    gsd_m_per_px: float
    scene_cut: bool = False
    alerts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame telemetry to a JSON-compatible dictionary."""
        return {
            "frame_idx": self.frame_idx,
            "timestamp_s": round(self.timestamp_s, 3),
            "fps": round(self.fps, 2),
            "fire_area_pct": round(self.fire_area_pct, 3),
            "burned_area_pct": round(self.burned_area_pct, 3),
            "smoke_area_pct": round(self.smoke_area_pct, 3),
            "water_area_pct": round(self.water_area_pct, 3),
            "fire_active": self.fire_active,
            "fire_centroid_xy": (
                [round(self.fire_centroid_xy[0], 1), round(self.fire_centroid_xy[1], 1)]
                if self.fire_centroid_xy
                else None
            ),
            "fire_centroid_gps": (
                [round(self.fire_centroid_gps[0], 6), round(self.fire_centroid_gps[1], 6)]
                if self.fire_centroid_gps
                else None
            ),
            "view_mode": self.view_mode,
            "spread_risk": self.spread_risk,
            "water_sources": self.water_sources,
            "living_detections": self.living_detections,
            "living_counts": self.living_counts,
            "hlz": self.hlz,
            "uav_telemetry": self.uav_telemetry,
            "footprint_gps": self.footprint_gps,
            "gsd_m_per_px": round(self.gsd_m_per_px, 4),
            "scene_cut": self.scene_cut,
            "alerts": self.alerts,
        }


@dataclass
class MissionFrameOutput:
    """Complete visual and telemetry output for one processed frame."""

    hud_frame: np.ndarray
    tactical_map_frame: np.ndarray
    world_map_frame: np.ndarray
    combined_frame: np.ndarray
    telemetry: FrameTelemetry
    mosaic_frame: np.ndarray | None = None


class MissionEngine:
    """Orchestrates FireDetector, LivingDetector, TerrainSegmenter, Nadir Spread/Risk, HLZ, and Cartographic Mapping."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        device: str | int | None = None,
        profile: str | None = None,
        enable_terrain: bool | None = None,
        use_sahi: bool | None = None,
        enable_mosaic: bool | None = None,
    ) -> None:
        base_cfg = config if config is not None else load_mission_config(config_path)
        self.profile = profile or base_cfg.get("pipeline", {}).get("active_profile") or "gcs_workstation"
        self.config = apply_hardware_profile(base_cfg, profile) if profile else base_cfg
        self.hud_alpha = float(self.config.get("pipeline", {}).get("hud_alpha", 0.38))
        raw_max_w = self.config.get("pipeline", {}).get("max_proc_width", 960)
        self.max_proc_width: int | None = int(raw_max_w) if raw_max_w else None

        if use_sahi is not None:
            self.config.setdefault("models", {}).setdefault("living", {})["use_sahi"] = bool(use_sahi)
        if enable_terrain is not None:
            self.config.setdefault("models", {}).setdefault("terrain", {})["enabled"] = bool(enable_terrain)
        if enable_mosaic is not None:
            self.config.setdefault("mapping", {})["enable_mosaic"] = bool(enable_mosaic)

        self.enable_living = bool(self.config.get("models", {}).get("living", {}).get("enabled", True))
        self.terrain_mode = str(self.config.get("models", {}).get("terrain", {}).get("mode", "segformer"))

        self.fire_detector = FireDetector.from_config(self.config, device=device)
        self.living_detector: LivingDetector | None = (
            LivingDetector.from_config(self.config, device=device) if self.enable_living else None
        )
        self.terrain_segmenter = TerrainSegmenter.from_config(self.config, device=device)
        self.spectral_terrain = LightweightSpectralTerrain(
            stride=int(self.config.get("models", {}).get("terrain", {}).get("stride", 6))
        )

        self.view_classifier = NadirViewClassifier.from_config(self.config)
        self.spread_risk_analyzer = FireSpreadRiskAnalyzer.from_config(self.config)
        self.hlz_analyzer = HLZAnalyzer.from_config(self.config)

        self.georeferencer = GeoReferencer()
        self.telemetry_provider = SimulatedTelemetryProvider.from_config(self.config)
        self.auto_horizon_pitch = bool(self.config.get("georeferencing", {}).get("auto_horizon_pitch", True))
        self.tactical_map_renderer = TacticalMapRenderer.from_config(self.config)
        self.world_geo_mapper = WorldGeoMapper.from_config(self.config)
        self.ego_motion_estimator = EgoMotionEstimator.from_config(self.config)

        map_cfg = self.config.get("mapping", {})
        self.enable_mosaic = bool(map_cfg.get("enable_mosaic", True))
        mosaic_size = int(map_cfg.get("mosaic_canvas_size", 832))
        mos_out_w = int(map_cfg.get("mosaic_output_width", 640))
        mos_out_h = int(map_cfg.get("mosaic_output_height", 520))
        self.mosaic_mapper: VisualMosaicMapper | None = (
            VisualMosaicMapper(canvas_size=mosaic_size, output_width=mos_out_w, output_height=mos_out_h)
            if self.enable_mosaic
            else None
        )
        self._smooth_fps: float | None = None
        self._smooth_fire_centroid: tuple[float, float] | None = None
        self._fire_dropout_count: int = 0

    def reset(self) -> None:
        """Reset stateful trackers, locks, and caches before processing a new video stream."""
        if self.living_detector is not None:
            self.living_detector.reset()
        self.terrain_segmenter.reset()
        self.spectral_terrain.reset()
        self.view_classifier.reset()
        self.spread_risk_analyzer.reset()
        self.hlz_analyzer.reset()
        self.world_geo_mapper.reset()
        self.ego_motion_estimator.reset()
        self._smooth_fps = None
        self._smooth_fire_centroid = None
        self._fire_dropout_count = 0
        if self.mosaic_mapper is not None:
            self.mosaic_mapper.reset()

    def _track_fire_centroid(
        self,
        fire_mask: np.ndarray,
        min_area_px: float = 35.0,
        scene_cut: bool = False,
    ) -> tuple[bool, tuple[float, float] | None]:
        """Compute temporally smoothed fire centroid with brief dropout tolerance."""
        if scene_cut:
            self._smooth_fire_centroid = None
            self._fire_dropout_count = 0

        moments = cv2.moments((fire_mask > 0).astype(np.uint8))
        area = float(moments["m00"])
        if area < min_area_px:
            self._fire_dropout_count += 1
            if self._fire_dropout_count <= 4 and self._smooth_fire_centroid is not None:
                return True, self._smooth_fire_centroid
            self._smooth_fire_centroid = None
            return False, None

        self._fire_dropout_count = 0
        cx = float(moments["m10"] / area)
        cy = float(moments["m01"] / area)
        if self._smooth_fire_centroid is None:
            self._smooth_fire_centroid = (cx, cy)
        else:
            a = 0.16
            self._smooth_fire_centroid = (
                a * cx + (1.0 - a) * self._smooth_fire_centroid[0],
                a * cy + (1.0 - a) * self._smooth_fire_centroid[1],
            )
        return True, self._smooth_fire_centroid

    @staticmethod
    def compose_side_by_side(hud_frame: np.ndarray, tactical_map_frame: np.ndarray) -> np.ndarray:
        """Combine UAV HUD and 2D Tactical Map horizontally at matching heights."""
        hud_h = hud_frame.shape[0]
        map_h, map_w = tactical_map_frame.shape[:2]
        if map_h != hud_h:
            target_w = max(1, int(round(map_w * (hud_h / max(map_h, 1)))))
            resized_map = cv2.resize(tactical_map_frame, (target_w, hud_h), interpolation=cv2.INTER_AREA)
        else:
            resized_map = tactical_map_frame

        divider = np.full((hud_h, 4, 3), (0, 175, 235), dtype=np.uint8)
        return np.hstack([hud_frame, divider, resized_map])

    def _build_alerts(
        self,
        fire_active: bool,
        view_mode: ViewModeResult,
        spread_risk: SpreadRiskResult,
        terrain: TerrainMasks,
        living: list[LivingDetection],
        hlz: HLZResult,
    ) -> list[str]:
        alerts: list[str] = []
        danger_living = [d for d in living if d.in_danger_zone]
        if danger_living:
            alerts.append(f"KRİTİK: Yangın/yayılım risk bölgesinde {len(danger_living)} canlı veya araç tespit edildi!")

        if view_mode.is_nadir and spread_risk.active:
            risk_s = f" ({spread_risk.risk_area_m2:.0f} m² risk alanı)" if spread_risk.risk_area_m2 is not None else ""
            az_s = f" {spread_risk.azimuth_deg:.0f}°" if spread_risk.azimuth_deg is not None else ""
            alerts.append(
                f"UYARI: Yangın yanmış alandan {spread_risk.compass_full_tr} ({spread_risk.compass}{az_s}) yönüne ilerliyor{risk_s}."
            )
        elif fire_active and not view_mode.is_nadir:
            alerts.append("BİLGİ: Eğik kamera açısı algılandı — 2D yayılım ve güvenli bölge (HLZ) göstergeleri gizlendi.")

        if view_mode.is_nadir:
            if hlz.found and hlz.risk_status == "TEHLIKELI":
                dist_s = f"{hlz.distance_to_fire_m:.0f} m" if hlz.distance_to_fire_m is not None else "yakın"
                alerts.append(f"KRİTİK: Güvenli bölge (HLZ) yangına çok yakın ({dist_s})!")
            elif hlz.found and hlz.risk_status == "SINIRDA":
                dist_s = f"{hlz.distance_to_fire_m:.0f} m" if hlz.distance_to_fire_m is not None else "-"
                alerts.append(f"UYARI: Güvenli bölge (HLZ) sınır güvenlik mesafesinde ({dist_s}).")
            elif fire_active and not hlz.found:
                alerts.append(f"UYARI: Uygun güvenli iniş bölgesi (HLZ) bulunamadı ({hlz.risk_status}).")

        if terrain.water_sources:
            ws = terrain.water_sources[0]
            if ws.distance_to_fire_m is not None and fire_active:
                alerts.append(f"BİLGİ: Doğrulanmış su ikmal kaynağı mevcut (Yangına mesafe: {ws.distance_to_fire_m:.0f} m).")

        return alerts

    def _draw_hud(
        self,
        frame_bgr: np.ndarray,
        fire_res: FireDetectionResult,
        fire_active: bool,
        fire_centroid: tuple[float, float] | None,
        view_mode: ViewModeResult,
        spread_risk: SpreadRiskResult,
        terrain: TerrainMasks,
        living: list[LivingDetection],
        hlz: HLZResult,
        uav_tel: UAVTelemetry,
        fps: float,
        smoke_enabled: bool = False,
    ) -> np.ndarray:
        """Draw defense-grade HUD with fire, water, nadir-gated spread vector, hatched risk zone, and safe zone."""
        h, w = frame_bgr.shape[:2]
        total_px = float(max(h * w, 1))
        is_nadir = view_mode.is_nadir
        overlay = frame_bgr.copy()

        # 1. Verified water & road subtle overlays
        if np.any(terrain.water_mask > 0):
            overlay[terrain.water_mask > 0] = (195, 120, 24)

        # 2. Smoke & Active Fire overlays
        if np.any(fire_res.smoke_mask > 0):
            overlay[fire_res.smoke_mask > 0] = (205, 200, 180)
        if np.any(fire_res.fire_mask > 0):
            overlay[fire_res.fire_mask > 0] = (0, 52, 255)

        vis = cv2.addWeighted(overlay, self.hud_alpha, frame_bgr, 1.0 - self.hud_alpha, 0)

        # 3. Forward Risk Zone ahead of fire spread (ONLY in vertical/nadir UAV view)
        if is_nadir and spread_risk.active and np.any(spread_risk.risk_zone_mask > 0):
            rmask = spread_risk.risk_zone_mask > 0
            risk_tint = vis.copy()
            risk_tint[rmask] = (15, 85, 245)
            vis = cv2.addWeighted(risk_tint, 0.28, vis, 0.72, 0)

            # Diagonal 45-degree hazard hatch stripes
            yy, xx = np.indices((h, w))
            stripe = ((xx + yy) % 14 < 2) & rmask
            vis[stripe] = (0, 175, 255)

            r_cnts, _ = cv2.findContours(spread_risk.risk_zone_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            draw_dashed_contours(vis, r_cnts, (0, 195, 255), thickness=2, dash_len=10, gap_len=6)

            # Place RISKLI BOLGE callout pill near forward target tip
            if spread_risk.target_xy is not None:
                rx = int(np.clip(round(spread_risk.target_xy[0]) - 54, 10, max(10, w - 135)))
                ry = int(np.clip(round(spread_risk.target_xy[1]) + 22, 28, max(28, h - 14)))
                cv2.rectangle(vis, (rx - 4, ry - 14), (rx + 116, ry + 5), (14, 20, 28), -1)
                cv2.rectangle(vis, (rx - 4, ry - 14), (rx + 116, ry + 5), (0, 180, 255), 1)
                cv2.putText(vis, "RISKLI BOLGE", (rx + 2, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 205, 255), 1, cv2.LINE_AA)

        # 4. Crisp contours for water, smoke, and active fire
        if np.any(terrain.water_mask > 0):
            w_cnts, _ = cv2.findContours(terrain.water_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, w_cnts, -1, (255, 205, 95), 2, cv2.LINE_AA)
        if np.any(fire_res.smoke_mask > 0):
            s_cnts, _ = cv2.findContours(fire_res.smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, s_cnts, -1, (220, 220, 195), 1, cv2.LINE_AA)
        if np.any(fire_res.fire_mask > 0):
            f_cnts, _ = cv2.findContours(fire_res.fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, f_cnts, -1, (0, 215, 255), 2, cv2.LINE_AA)

        # 5. Water source badges (shift outside top-left HUD telemetry card region if overlapping)
        for idx, ws in enumerate(terrain.water_sources[:2]):
            wx, wy = int(round(ws.centroid_xy[0])), int(round(ws.centroid_xy[1]))
            if wx < 362 and wy < 206:
                wx = min(w - 135, 368) if w > 500 else wx
                wy = max(214, wy) if w <= 500 else wy
            cv2.circle(vis, (wx, wy), 11, (14, 24, 38), -1, cv2.LINE_AA)
            cv2.circle(vis, (wx, wy), 11, (255, 205, 95), 2, cv2.LINE_AA)
            cv2.putText(vis, "S", (wx - 5, wy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 230, 135), 2, cv2.LINE_AA)
            if idx == 0:
                lbl = f"SU ({ws.area_m2:.0f}m2)" if ws.area_m2 is not None else "SU KAYNAGI"
                lx = min(wx + 15, max(8, w - 125))
                ly = max(22, wy + 5)
                cv2.rectangle(vis, (lx - 3, ly - 13), (lx + len(lbl) * 8 + 2, ly + 4), (14, 22, 32), -1)
                cv2.putText(vis, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 225, 130), 1, cv2.LINE_AA)

        # 6. Safe Zone / HLZ Circle & Badge (ONLY in vertical/nadir UAV view)
        if is_nadir and hlz.found and hlz.center_xy is not None:
            hx, hy = int(round(hlz.center_xy[0])), int(round(hlz.center_xy[1]))
            hr = max(14, int(round(hlz.radius_px)))
            if hlz.risk_status == "TEHLIKELI":
                hcol = (35, 35, 255)
            elif hlz.risk_status == "SINIRDA":
                hcol = (0, 190, 255)
            else:
                hcol = (65, 235, 105)

            hlz_tint = vis.copy()
            cv2.circle(hlz_tint, (hx, hy), hr, hcol, -1, cv2.LINE_AA)
            vis = cv2.addWeighted(hlz_tint, 0.14, vis, 0.86, 0)
            cv2.circle(vis, (hx, hy), hr, hcol, 2, cv2.LINE_AA)
            cv2.circle(vis, (hx, hy), 13, (14, 20, 26), -1, cv2.LINE_AA)
            cv2.circle(vis, (hx, hy), 13, hcol, 2, cv2.LINE_AA)
            cv2.putText(vis, "H", (hx - 6, hy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.54, hcol, 2, cv2.LINE_AA)

            rad_txt = f" ({hlz.radius_m:.0f}m)" if hlz.radius_m is not None else ""
            hlz_lbl = f"GUVENLI BOLGE{rad_txt}" if hlz.risk_status == "GUVENLI" else f"HLZ {hlz.risk_status}{rad_txt}"
            tx = max(8, min(w - 165, hx - 62))
            ty = hy + hr + 20 if (hy + hr + 24 < h) else max(22, hy - hr - 10)
            cv2.rectangle(vis, (tx - 4, ty - 14), (tx + len(hlz_lbl) * 8 + 4, ty + 5), (14, 20, 26), -1)
            cv2.rectangle(vis, (tx - 4, ty - 14), (tx + len(hlz_lbl) * 8 + 4, ty + 5), hcol, 1)
            cv2.putText(vis, hlz_lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, hcol, 1, cv2.LINE_AA)

        # 7. Steady Burned -> Unburned Fire Spread Indicator Bar (ONLY in vertical/nadir UAV view)
        if (
            is_nadir
            and spread_risk.active
            and spread_risk.origin_xy is not None
            and spread_risk.target_xy is not None
        ):
            ox_i, oy_i = int(round(spread_risk.origin_xy[0])), int(round(spread_risk.origin_xy[1]))
            tx_i, ty_i = int(round(spread_risk.target_xy[0])), int(round(spread_risk.target_xy[1]))

            # Burned-side tail ring -> dark halo shaft -> bright cyan-amber vector arrow
            cv2.circle(vis, (ox_i, oy_i), 6, (25, 28, 34), -1, cv2.LINE_AA)
            cv2.circle(vis, (ox_i, oy_i), 6, (200, 210, 220), 2, cv2.LINE_AA)
            cv2.arrowedLine(vis, (ox_i, oy_i), (tx_i, ty_i), (12, 16, 22), 6, cv2.LINE_AA, tipLength=0.22)
            cv2.arrowedLine(vis, (ox_i, oy_i), (tx_i, ty_i), (0, 235, 255), 3, cv2.LINE_AA, tipLength=0.22)

            az_deg_s = f" {spread_risk.azimuth_deg:.0f}deg" if spread_risk.azimuth_deg is not None else ""
            sp_lbl = f"YAYILIM: {spread_risk.compass}{az_deg_s}"
            sx_l = int(np.clip(tx_i - 52, 10, max(10, w - 155)))
            sy_l = int(np.clip(ty_i - 12, 24, max(24, h - 16)))
            cv2.rectangle(vis, (sx_l - 4, sy_l - 14), (sx_l + len(sp_lbl) * 8 + 4, sy_l + 5), (12, 18, 26), -1)
            cv2.rectangle(vis, (sx_l - 4, sy_l - 14), (sx_l + len(sp_lbl) * 8 + 4, sy_l + 5), (0, 235, 255), 1)
            cv2.putText(vis, sp_lbl, (sx_l, sy_l), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 235, 255), 1, cv2.LINE_AA)

        # 8. Fire Centroid Core Pin
        if fire_active and fire_centroid is not None:
            cx, cy = int(round(fire_centroid[0])), int(round(fire_centroid[1]))
            cv2.circle(vis, (cx, cy), 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 10, (0, 50, 255), 2, cv2.LINE_AA)

        # 9. Living Target Bounding Boxes
        box_colors = {
            "person": (255, 85, 255),
            "animal": (0, 225, 255),
            "vehicle": (255, 205, 75),
        }
        for det in living:
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            col = (25, 25, 255) if det.in_danger_zone else box_colors.get(det.class_group, (230, 230, 230))
            thickness = 3 if det.in_danger_zone else 2
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, thickness)
            tag = f"{to_ascii_tr(det.group_tr)}:{det.label} {det.conf:.2f}"
            if det.in_danger_zone:
                tag = "RISK! " + tag
            cv2.putText(
                vis,
                tag,
                (max(4, x1), max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                col,
                1 if not det.in_danger_zone else 2,
                cv2.LINE_AA,
            )

        # 10. Aerospace Corner Framing Brackets
        b_len = min(22, w // 16, h // 16)
        frame_col = (0, 205, 245) if is_nadir else (70, 175, 235)
        for bx, by, dx_s, dy_s in ((6, 6, 1, 1), (w - 7, 6, -1, 1), (6, h - 7, 1, -1), (w - 7, h - 7, -1, -1)):
            cv2.line(vis, (bx, by), (bx + dx_s * b_len, by), frame_col, 2)
            cv2.line(vis, (bx, by), (bx, by + dy_s * b_len), frame_col, 2)

        # 11. Top-Right Camera View Mode Badge (when frame is wide enough not to collide with telemetry card)
        mode_pill = "DIKEY / KUSBAKISI IHA" if is_nadir else "EGIK GORUNTU (YAYILIM/HLZ PASIF)"
        pill_w = len(mode_pill) * 7 + 18
        if w >= 365 + pill_w + 24:
            px1, py1 = w - pill_w - 14, 14
            px2, py2 = w - 14, 38
        else:
            px1, py1 = 14, h - 38
            px2, py2 = min(w - 14, 14 + pill_w), h - 14
        pill_bg = (18, 56, 38) if is_nadir else (18, 42, 64)
        pill_fg = (95, 245, 165) if is_nadir else (85, 200, 255)
        p_layer = vis.copy()
        cv2.rectangle(p_layer, (px1, py1), (px2, py2), pill_bg, -1)
        vis = cv2.addWeighted(p_layer, 0.82, vis, 0.18, 0)
        cv2.rectangle(vis, (px1, py1), (px2, py2), pill_fg, 1)
        cv2.putText(vis, mode_pill, (px1 + 9, py1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, pill_fg, 1, cv2.LINE_AA)

        # 12. Top-Left Glassmorphic Tactical Telemetry Card (no route clutter)
        panel_w = min(w - 24, 342)
        panel_h = 186
        panel = vis.copy()
        cv2.rectangle(panel, (12, 12), (12 + panel_w, 12 + panel_h), (12, 16, 22), -1)
        vis = cv2.addWeighted(panel, 0.76, vis, 0.24, 0)
        cv2.rectangle(vis, (12, 12), (12 + panel_w, 12 + panel_h), (48, 72, 92), 1)
        cv2.rectangle(vis, (12, 12), (16, 12 + panel_h), (0, 210, 255), -1)

        fire_pct = (fire_res.fire_area_px / total_px) * 100.0
        smoke_pct = (fire_res.smoke_area_px / total_px) * 100.0
        water_pct = (float(np.count_nonzero(terrain.water_mask)) / total_px) * 100.0
        danger_cnt = sum(1 for d in living if d.in_danger_zone)
        status_txt = "YANGIN AKTIF" if fire_active else "SAHA TEMIZ"

        if smoke_enabled:
            second_metric = f"Duman: %{smoke_pct:.2f}"
        elif is_nadir:
            second_metric = f"Yanmis: %{spread_risk.burned_area_pct:.2f}"
        else:
            second_metric = "Mod: Egik"

        if not is_nadir:
            spread_line = "Yayilim: PASIF (Sadece Dikey Mod)"
            spread_col = (145, 175, 198)
            hlz_line = "Guvenli: PASIF (Sadece Dikey Mod)"
            hlz_col = (145, 175, 198)
        else:
            if spread_risk.active:
                az_txt = f" {spread_risk.azimuth_deg:.0f}deg" if spread_risk.azimuth_deg is not None else ""
                rk_txt = f"{spread_risk.risk_area_m2:.0f}m2" if spread_risk.risk_area_m2 is not None else f"%{spread_risk.risk_area_pct:.1f}"
                spread_line = f"Yayilim: {spread_risk.compass}{az_txt} | Risk: {rk_txt}"
                spread_col = (0, 230, 255)
            else:
                spread_line = "Yayilim: BEKLEMEDE | Risk: 0m2"
                spread_col = (185, 200, 215)

            hlz_s = to_ascii_tr(hlz.risk_status)
            if hlz.found and hlz.radius_m is not None:
                hlz_s += f" (r={hlz.radius_m:.0f}m)"
            hlz_line = f"Guvenli: {hlz_s}"
            hlz_col = (95, 240, 145) if hlz.found else (0, 185, 255)

        hud_lines = [
            ("IHA YANGIN TAKTIK HUD", (0, 220, 255)),
            (f"Durum  : {status_txt} | FPS: {fps:.1f}", (60, 165, 255) if fire_active else (130, 245, 160)),
            (f"Ates   : %{fire_pct:.2f} | {second_metric}", (235, 240, 245)),
            (spread_line, spread_col),
            (hlz_line, hlz_col),
            (
                f"Su: %{water_pct:.1f} ({len(terrain.water_sources)}) | Canli: {len(living)} (Risk:{danger_cnt})",
                (70, 90, 255) if danger_cnt > 0 else ((255, 215, 130) if terrain.water_sources else (215, 225, 235)),
            ),
            (f"GPS    : {uav_tel.lat:.4f}N {uav_tel.lon:.4f}E | {uav_tel.alt_m:.0f}m", (170, 210, 238)),
        ]

        for idx, (text, color) in enumerate(hud_lines):
            cv2.putText(
                vis,
                text,
                (23, 34 + idx * 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48 if idx == 0 else 0.41,
                color,
                2 if idx == 0 else 1,
                cv2.LINE_AA,
            )

        return vis

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        video_fps: float = 30.0,
        uav_telemetry: UAVTelemetry | None = None,
        conf_override: float | None = None,
        detect_smoke_override: bool | None = None,
        living_conf_override: float | None = None,
        use_sahi_override: bool | None = None,
        enable_terrain_override: bool | None = None,
        nadir_only_override: bool | None = None,
        profile_override: str | None = None,
        alt_m_override: float | None = None,
        fire_buffer_px_override: int | None = None,
        max_proc_width_override: int | None = None,
        render_combined: bool = True,
        render_mosaic: bool | None = None,
    ) -> MissionFrameOutput:
        """Process one BGR video frame through perception, nadir-gated tactical physics, and cartographic mapping."""
        t0 = time.perf_counter()

        active_prof = profile_override or self.profile
        prof_cfg = self.config.get("hardware_profiles", {}).get(active_prof, {})
        prof_imgsz: int | None = int(prof_cfg["fire_imgsz"]) if "fire_imgsz" in prof_cfg else None
        prof_terrain_mode = str(prof_cfg.get("terrain_mode", self.terrain_mode))
        prof_enable_living = bool(prof_cfg.get("enable_living", self.enable_living))
        eff_use_sahi = bool(prof_cfg["use_sahi"]) if (use_sahi_override is None and "use_sahi" in prof_cfg) else use_sahi_override

        max_w = self.max_proc_width if max_proc_width_override is None else max_proc_width_override
        if max_proc_width_override is None and "max_proc_width" in prof_cfg:
            max_w = int(prof_cfg["max_proc_width"])
        if max_w is not None and max_w > 0 and frame_bgr.shape[1] > max_w:
            scale = max_w / float(frame_bgr.shape[1])
            new_h = max(64, int(round(frame_bgr.shape[0] * scale)))
            frame_bgr = cv2.resize(frame_bgr, (int(max_w), new_h), interpolation=cv2.INTER_AREA)

        frame_h, frame_w = frame_bgr.shape[:2]

        # 1. Perception Layer (Fire + SegFormer or Zero-VRAM Spectral Terrain/Water)
        smoke_enabled = (
            self.fire_detector.detect_smoke if detect_smoke_override is None else bool(detect_smoke_override)
        )
        fire_res = self.fire_detector.detect(
            frame_bgr,
            conf_override=conf_override,
            detect_smoke_override=smoke_enabled,
            imgsz_override=prof_imgsz,
        )
        if prof_terrain_mode == "spectral_zero_vram" and enable_terrain_override is not False:
            spec_t = self.spectral_terrain.segment(
                frame_bgr,
                fire_mask=fire_res.fire_mask,
                smoke_veto_mask=fire_res.raw_smoke_mask,
            )
            terrain = TerrainMasks(
                road_mask=spec_t.road_mask,
                open_area_mask=spec_t.open_area_mask,
                obstacle_mask=spec_t.obstacle_mask,
                water_mask=spec_t.water_mask,
                sky_mask=spec_t.sky_mask,
                elevation_mask=spec_t.elevation_mask,
                water_sources=[
                    WaterSource(centroid_xy=ws.centroid_xy, area_px=ws.area_px, area_pct=ws.area_pct)
                    for ws in spec_t.water_sources
                ],
                non_aerial_ratio=spec_t.non_aerial_ratio,
                updated=spec_t.updated,
            )
        else:
            terrain = self.terrain_segmenter.segment(
                frame_bgr,
                enabled=enable_terrain_override,
                fire_mask=fire_res.fire_mask,
                smoke_veto_mask=fire_res.raw_smoke_mask,
            )

        # 2. Ego-Motion & Scene-Cut Detection (stabilizes spread rotation, nadir switching, and mosaic stitching)
        exclude = fire_res.fire_mask
        if terrain.sky_mask is not None and np.any(terrain.sky_mask > 0):
            exclude = cv2.bitwise_or(exclude, terrain.sky_mask)
        step_h, h_valid, scene_cut = self.ego_motion_estimator.estimate(frame_bgr, exclude_mask=exclude)

        # 3. Camera Geometry / Nadir View Classification
        explicit_pitch = uav_telemetry.pitch_deg if uav_telemetry is not None else None
        view_mode = self.view_classifier.classify(
            frame_bgr=frame_bgr,
            sky_mask=terrain.sky_mask,
            non_aerial_ratio=terrain.non_aerial_ratio,
            explicit_pitch_deg=explicit_pitch,
            nadir_only_override=nadir_only_override,
            scene_cut=scene_cut,
        )

        # 4. Telemetry, Dynamic Pitch Estimation & GSD
        if uav_telemetry is not None:
            tel = uav_telemetry
        else:
            pitch_override: float | None = None
            if self.auto_horizon_pitch and not view_mode.is_nadir:
                pitch_override = self.georeferencer.estimate_pitch_from_sky(
                    terrain.sky_mask,
                    default_pitch_deg=-45.0,
                    fov_v_deg=self.telemetry_provider.fov_v_deg,
                )
            tel = self.telemetry_provider.get_telemetry(
                frame_idx=frame_idx,
                fps=video_fps,
                alt_m_override=alt_m_override,
                pitch_deg_override=pitch_override,
            )

        gsd = self.georeferencer.compute_gsd(tel, frame_w, frame_h)

        # 5. Spatial Tactical Analysis (Fire Centroid, Burned->Unburned Spread & Forward Risk, Safe Zone HLZ)
        fire_active, fire_centroid = self._track_fire_centroid(fire_res.fire_mask, scene_cut=scene_cut)

        spread_risk = self.spread_risk_analyzer.analyze(
            frame_bgr=frame_bgr,
            fire_mask=fire_res.fire_mask,
            fire_centroid=fire_centroid,
            road_mask=terrain.road_mask,
            water_mask=terrain.water_mask,
            sky_mask=terrain.sky_mask,
            is_nadir_view=view_mode.is_nadir,
            step_homography_prev_to_curr=step_h if h_valid else None,
            gsd_m_per_px=gsd,
            scene_cut=scene_cut,
        )

        hlz = self.hlz_analyzer.analyze(
            open_area_mask=terrain.open_area_mask,
            obstacle_mask=terrain.obstacle_mask,
            water_mask=terrain.water_mask,
            fire_mask=fire_res.fire_mask,
            smoke_mask=fire_res.smoke_mask,
            fire_centroid=fire_centroid,
            risk_zone_mask=spread_risk.risk_zone_mask if view_mode.is_nadir else None,
            is_nadir_view=view_mode.is_nadir,
            fire_buffer_px_override=fire_buffer_px_override,
            gsd_m_per_px=gsd,
        )

        if prof_enable_living and self.living_detector is not None:
            living = self.living_detector.detect(
                frame_bgr,
                fire_mask=fire_res.fire_mask,
                smoke_mask=fire_res.raw_smoke_mask,
                sky_mask=terrain.sky_mask,
                extra_danger_mask=spread_risk.risk_zone_mask if (view_mode.is_nadir and spread_risk.active) else None,
                use_sahi=eff_use_sahi,
                conf_override=living_conf_override,
                danger_zone_dilation_px=fire_buffer_px_override,
            )
        else:
            living = []

        # 6. GPS Georeferencing of Critical Points, Forward Risk Sector, & Water Resupply Sources
        fire_gps = (
            self.georeferencer.pixel_to_gps(fire_centroid[0], fire_centroid[1], frame_w, frame_h, tel)
            if fire_centroid is not None
            else None
        )
        if spread_risk.active and spread_risk.risk_polygon_xy:
            poly_gps: list[tuple[float, float]] = []
            for px_x, px_y in spread_risk.risk_polygon_xy:
                g_pt = self.georeferencer.pixel_to_gps(px_x, px_y, frame_w, frame_h, tel)
                if g_pt is not None:
                    poly_gps.append(g_pt)
            spread_risk.risk_polygon_gps = poly_gps

        for det in living:
            det.gps = self.georeferencer.pixel_to_gps(det.center_xy[0], det.center_xy[1], frame_w, frame_h, tel)
        if view_mode.is_nadir and hlz.found and hlz.center_xy is not None:
            hlz.gps = self.georeferencer.pixel_to_gps(hlz.center_xy[0], hlz.center_xy[1], frame_w, frame_h, tel)

        for ws in terrain.water_sources:
            ws.area_m2 = float(ws.area_px * (gsd ** 2)) if gsd > 0 else None
            ws.gps = self.georeferencer.pixel_to_gps(ws.centroid_xy[0], ws.centroid_xy[1], frame_w, frame_h, tel)
            if fire_centroid is not None and gsd > 0:
                ws.distance_to_fire_m = float(
                    math.hypot(ws.centroid_xy[0] - fire_centroid[0], ws.centroid_xy[1] - fire_centroid[1]) * gsd
                )
            else:
                ws.distance_to_fire_m = None

        # 7. Alerts & Smoothed FPS
        alerts = self._build_alerts(fire_active, view_mode, spread_risk, terrain, living, hlz)
        inst_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        self._smooth_fps = inst_fps if self._smooth_fps is None else (0.15 * inst_fps + 0.85 * self._smooth_fps)
        proc_fps = self._smooth_fps

        # 8. Multi-Layer Visual Rendering
        hud_frame = self._draw_hud(
            frame_bgr=frame_bgr,
            fire_res=fire_res,
            fire_active=fire_active,
            fire_centroid=fire_centroid,
            view_mode=view_mode,
            spread_risk=spread_risk,
            terrain=terrain,
            living=living,
            hlz=hlz,
            uav_tel=tel,
            fps=proc_fps,
            smoke_enabled=smoke_enabled,
        )
        tactical_map = self.tactical_map_renderer.render(
            frame_shape=(frame_h, frame_w),
            terrain=terrain,
            fire_mask=fire_res.fire_mask,
            smoke_mask=fire_res.smoke_mask,
            fire_centroid=fire_centroid,
            living_detections=living,
            hlz=hlz,
            spread_risk=spread_risk,
            view_mode=view_mode,
            frame_bgr=frame_bgr,
            gsd_m_per_px=gsd,
            yaw_deg=tel.yaw_deg,
            uav_tel=tel,
        )
        footprint_gps = self.georeferencer.compute_ground_footprint_gps(
            frame_w=frame_w,
            frame_h=frame_h,
            telemetry=tel,
            sky_mask=terrain.sky_mask,
        )
        world_map = self.world_geo_mapper.update(
            uav_tel=tel,
            footprint_gps=footprint_gps,
            fire_gps=fire_gps,
            water_sources=terrain.water_sources,
            hlz=hlz,
            living_detections=living,
            spread_risk=spread_risk,
            is_nadir=view_mode.is_nadir,
        )
        combined = self.compose_side_by_side(hud_frame, tactical_map) if render_combined else hud_frame

        need_mosaic = (
            (self.mosaic_mapper is not None)
            if render_mosaic is None
            else (render_mosaic and self.mosaic_mapper is not None)
        )
        mosaic_frame = None
        if need_mosaic and self.mosaic_mapper is not None:
            mosaic_frame = self.mosaic_mapper.update(
                frame_bgr=frame_bgr,
                step_homography_prev_to_curr=step_h if h_valid else None,
                fire_mask=fire_res.fire_mask,
                water_mask=terrain.water_mask,
                risk_zone_mask=spread_risk.risk_zone_mask if (view_mode.is_nadir and spread_risk.active) else None,
                scene_cut=scene_cut,
            )

        total_px = float(max(frame_h * frame_w, 1))
        water_pct = (float(np.count_nonzero(terrain.water_mask)) / total_px) * 100.0
        living_counts = {
            "person": sum(1 for d in living if d.class_group == "person"),
            "animal": sum(1 for d in living if d.class_group == "animal"),
            "vehicle": sum(1 for d in living if d.class_group == "vehicle"),
            "total": len(living),
            "in_danger": sum(1 for d in living if d.in_danger_zone),
        }

        frame_telemetry = FrameTelemetry(
            frame_idx=frame_idx,
            timestamp_s=tel.timestamp_s,
            fps=proc_fps,
            fire_area_pct=(fire_res.fire_area_px / total_px) * 100.0,
            burned_area_pct=spread_risk.burned_area_pct if view_mode.is_nadir else 0.0,
            smoke_area_pct=(fire_res.smoke_area_px / total_px) * 100.0,
            water_area_pct=water_pct,
            fire_active=fire_active,
            fire_centroid_xy=fire_centroid,
            fire_centroid_gps=fire_gps,
            view_mode=view_mode.to_dict(),
            spread_risk=spread_risk.to_dict(),
            water_sources=[ws.to_dict() for ws in terrain.water_sources],
            living_detections=[d.to_dict() for d in living],
            living_counts=living_counts,
            hlz=hlz.to_dict(),
            uav_telemetry=tel.to_dict(),
            footprint_gps=[[round(lat, 6), round(lon, 6)] for lat, lon in footprint_gps],
            gsd_m_per_px=gsd,
            scene_cut=scene_cut,
            alerts=alerts,
        )

        return MissionFrameOutput(
            hud_frame=hud_frame,
            tactical_map_frame=tactical_map,
            world_map_frame=world_map,
            combined_frame=combined,
            telemetry=frame_telemetry,
            mosaic_frame=mosaic_frame,
        )

"""Nadir UAV view gating, burned-scar-to-unburned-fuel fire spread physics, and forward risk zone analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

COMPASS_SECTORS_TR: tuple[str, ...] = ("K", "KD", "D", "GD", "G", "GB", "B", "KB")
COMPASS_FULL_TR: dict[str, str] = {
    "K": "Kuzey",
    "KD": "Kuzeydogu",
    "D": "Dogu",
    "GD": "Guneydogu",
    "G": "Guney",
    "GB": "Guneybati",
    "B": "Bati",
    "KB": "Kuzeybati",
}


def _wrap_angle_deg(angle_deg: float) -> float:
    """Wrap angle into [0, 360)."""
    return float(angle_deg % 360.0)


def _shortest_angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """Signed shortest angular difference (target - current) in [-180, 180]."""
    diff = (target_deg - current_deg + 180.0) % 360.0 - 180.0
    return float(diff)


@dataclass
class ViewModeResult:
    """Classification of whether the UAV camera view is vertical/nadir or oblique/horizon."""

    is_nadir: bool
    mode_code: str
    mode_label_tr: str
    sky_pct: float
    top_sky_pct: float
    non_aerial_pct: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize view mode classification for telemetry and GCS UI."""
        return {
            "is_nadir": self.is_nadir,
            "mode_code": self.mode_code,
            "mode_label_tr": self.mode_label_tr,
            "sky_pct": round(self.sky_pct, 2),
            "top_sky_pct": round(self.top_sky_pct, 2),
            "non_aerial_pct": round(self.non_aerial_pct, 2),
            "reason": self.reason,
        }


class NadirViewClassifier:
    """Determines whether the UAV view is top-down vertical (nadir) or oblique/ground-level."""

    def __init__(
        self,
        nadir_only_tactical: bool = True,
        max_sky_pct: float = 5.0,
        max_top_sky_pct: float = 15.0,
        max_indoor_pct: float = 25.0,
        min_pitch_nadir_deg: float = -55.0,
        confirm_frames: int = 4,
    ) -> None:
        self.nadir_only_tactical = bool(nadir_only_tactical)
        self.max_sky_pct = float(max_sky_pct)
        self.max_top_sky_pct = float(max_top_sky_pct)
        self.max_indoor_pct = float(max_indoor_pct)
        self.min_pitch_nadir_deg = float(min_pitch_nadir_deg)
        self.confirm_frames = max(1, int(confirm_frames))

        self._locked_nadir: bool | None = None
        self._locked_reason: str = "DIKEY_IHA"
        self._pending_state: bool | None = None
        self._pending_count: int = 0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "NadirViewClassifier":
        """Instantiate NadirViewClassifier from centralized mission configuration."""
        cfg = config.get("analysis", {}).get("view_gating", {})
        return cls(
            nadir_only_tactical=cfg.get("nadir_only_tactical", True),
            max_sky_pct=cfg.get("max_sky_pct", 5.0),
            max_top_sky_pct=cfg.get("max_top_sky_pct", 15.0),
            max_indoor_pct=cfg.get("max_indoor_pct", 25.0),
            min_pitch_nadir_deg=cfg.get("min_pitch_nadir_deg", -55.0),
            confirm_frames=cfg.get("confirm_frames", 4),
        )

    def reset(self) -> None:
        """Reset hysteresis state between video streams or scene cuts."""
        self._locked_nadir = None
        self._locked_reason = "DIKEY_IHA"
        self._pending_state = None
        self._pending_count = 0

    def classify(
        self,
        frame_bgr: np.ndarray,
        sky_mask: np.ndarray | None = None,
        non_aerial_ratio: float = 0.0,
        explicit_pitch_deg: float | None = None,
        nadir_only_override: bool | None = None,
        scene_cut: bool = False,
    ) -> ViewModeResult:
        """Classify frame camera geometry with temporal hysteresis."""
        if scene_cut:
            self.reset()

        h, w = frame_bgr.shape[:2]
        total_px = float(max(h * w, 1))
        sky_pct = 0.0
        top_sky_pct = 0.0
        if sky_mask is not None and sky_mask.shape[:2] == (h, w):
            sky_pct = float(np.count_nonzero(sky_mask)) / total_px * 100.0
            top_h = max(1, h // 4)
            top_sky_pct = float(np.count_nonzero(sky_mask[:top_h, :])) / float(max(top_h * w, 1)) * 100.0

        non_aerial_pct = float(non_aerial_ratio) * 100.0

        gating_enabled = self.nadir_only_tactical if nadir_only_override is None else bool(nadir_only_override)
        if not gating_enabled:
            return ViewModeResult(
                is_nadir=True,
                mode_code="DIKEY",
                mode_label_tr="DİKEY MOD (ZORUNLU AKTİF)",
                sky_pct=sky_pct,
                top_sky_pct=top_sky_pct,
                non_aerial_pct=non_aerial_pct,
                reason="MANUEL_AKTIF",
            )

        # Fast thumbnail illumination profile for night-horizon / dark ground-level flame shots
        thumb = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        val = hsv[:, :, 2].astype(np.float32)
        top_r = thumb[:45, :, 2].astype(np.float32)
        top_b = thumb[:45, :, 0].astype(np.float32)
        bot_v = float(val[45:, :].mean())
        mean_v = float(val.mean())
        night_horizon = ((float(top_r.mean() - top_b.mean()) > 40.0) and (bot_v < 45.0)) or (mean_v < 45.0)

        raw_is_nadir = True
        raw_reason = "DIKEY_KUSBAKISI"

        if explicit_pitch_deg is not None and explicit_pitch_deg > self.min_pitch_nadir_deg:
            raw_is_nadir = False
            raw_reason = f"GIMBAL_EGIK ({explicit_pitch_deg:.0f} deg)"
        elif sky_pct >= self.max_sky_pct or top_sky_pct >= self.max_top_sky_pct:
            raw_is_nadir = False
            raw_reason = f"UFUK_GOKYUZU (%{sky_pct:.1f})"
        elif non_aerial_pct >= self.max_indoor_pct:
            raw_is_nadir = False
            raw_reason = "IC_MEKAN_YATAY"
        elif night_horizon:
            raw_is_nadir = False
            raw_reason = "GECE_UFUK_ACISI"

        if self._locked_nadir is None:
            self._locked_nadir = raw_is_nadir
            self._locked_reason = raw_reason
        elif raw_is_nadir == self._locked_nadir:
            self._pending_state = None
            self._pending_count = 0
            self._locked_reason = raw_reason
        else:
            if self._pending_state == raw_is_nadir:
                self._pending_count += 1
            else:
                self._pending_state = raw_is_nadir
                self._pending_count = 1
            if self._pending_count >= self.confirm_frames:
                self._locked_nadir = raw_is_nadir
                self._locked_reason = raw_reason
                self._pending_state = None
                self._pending_count = 0

        is_nadir = bool(self._locked_nadir)
        return ViewModeResult(
            is_nadir=is_nadir,
            mode_code="DIKEY" if is_nadir else "EGIK",
            mode_label_tr="DİKEY / KUŞBAKIŞI İHA" if is_nadir else "EĞİK GÖRÜNTÜ (YAYILIM/HLZ PASİF)",
            sky_pct=sky_pct,
            top_sky_pct=top_sky_pct,
            non_aerial_pct=non_aerial_pct,
            reason=self._locked_reason,
        )


@dataclass
class SpreadRiskResult:
    """Result of physical burned-to-unburned fire spread direction and forward risk sector analysis."""

    active: bool
    gated_by_view: bool
    azimuth_deg: float | None
    compass: str
    compass_full_tr: str
    confidence: float
    burned_area_pct: float
    risk_area_pct: float
    risk_area_m2: float | None
    unit_vector_xy: tuple[float, float] | None
    origin_xy: tuple[float, float] | None
    target_xy: tuple[float, float] | None
    burned_mask: np.ndarray
    risk_zone_mask: np.ndarray
    risk_polygon_xy: list[tuple[float, float]] = field(default_factory=list)
    risk_polygon_gps: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize spread & forward risk analysis for JSON reports and GCS UI."""
        return {
            "active": self.active,
            "gated_by_view": self.gated_by_view,
            "azimuth_deg": round(self.azimuth_deg, 1) if self.azimuth_deg is not None else None,
            "compass": self.compass,
            "compass_full_tr": self.compass_full_tr,
            "confidence": round(self.confidence, 3),
            "burned_area_pct": round(self.burned_area_pct, 3),
            "risk_area_pct": round(self.risk_area_pct, 3),
            "risk_area_m2": round(self.risk_area_m2, 1) if self.risk_area_m2 is not None else None,
            "origin_xy": [round(self.origin_xy[0], 1), round(self.origin_xy[1], 1)] if self.origin_xy else None,
            "target_xy": [round(self.target_xy[0], 1), round(self.target_xy[1], 1)] if self.target_xy else None,
            "risk_polygon_gps": [[round(lat, 6), round(lon, 6)] for lat, lon in self.risk_polygon_gps],
        }


class FireSpreadRiskAnalyzer:
    """Computes steady burned-scar -> unburned-fuel spread vector and forward risk zone in nadir UAV views."""

    def __init__(
        self,
        proxy_max_dim: int = 320,
        min_fire_area_px: int = 35,
        fuel_green_weight: float = 1.35,
        fuel_dry_weight: float = 0.55,
        burned_charcoal_weight: float = 1.35,
        burned_ash_weight: float = 0.85,
        ema_alpha: float = 0.08,
        max_turn_deg_per_frame: float = 2.0,
        deadband_deg: float = 5.0,
        compass_hysteresis_deg: float = 12.0,
        risk_reach_scale: float = 2.15,
        min_risk_reach_px: int = 65,
        max_risk_reach_px: int = 175,
        risk_lateral_spread_deg: float = 26.0,
    ) -> None:
        self.proxy_max_dim = max(128, int(proxy_max_dim))
        self.min_fire_area_px = max(10, int(min_fire_area_px))
        self.fuel_green_weight = float(fuel_green_weight)
        self.fuel_dry_weight = float(fuel_dry_weight)
        self.burned_charcoal_weight = float(burned_charcoal_weight)
        self.burned_ash_weight = float(burned_ash_weight)
        self.ema_alpha = float(np.clip(ema_alpha, 0.02, 0.50))
        self.max_turn_deg_per_frame = max(0.3, float(max_turn_deg_per_frame))
        self.deadband_deg = max(0.0, float(deadband_deg))
        self.compass_hysteresis_deg = max(2.0, float(compass_hysteresis_deg))
        self.risk_reach_scale = max(1.0, float(risk_reach_scale))
        self.min_risk_reach_px = max(25, int(min_risk_reach_px))
        self.max_risk_reach_px = max(self.min_risk_reach_px, int(max_risk_reach_px))
        self.risk_lateral_spread_deg = float(np.clip(risk_lateral_spread_deg, 10.0, 55.0))

        self._locked_azimuth_deg: float | None = None
        self._locked_compass_idx: int | None = None
        self._locked_confidence: float = 0.0
        self._dropout_count: int = 0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FireSpreadRiskAnalyzer":
        """Instantiate FireSpreadRiskAnalyzer from centralized mission configuration."""
        cfg = config.get("analysis", {}).get("spread_risk", {})
        return cls(
            proxy_max_dim=cfg.get("proxy_max_dim", 320),
            min_fire_area_px=cfg.get("min_fire_area_px", 35),
            fuel_green_weight=cfg.get("fuel_green_weight", 1.35),
            fuel_dry_weight=cfg.get("fuel_dry_weight", 0.55),
            burned_charcoal_weight=cfg.get("burned_charcoal_weight", 1.35),
            burned_ash_weight=cfg.get("burned_ash_weight", 0.85),
            ema_alpha=cfg.get("ema_alpha", 0.08),
            max_turn_deg_per_frame=cfg.get("max_turn_deg_per_frame", 2.0),
            deadband_deg=cfg.get("deadband_deg", 5.0),
            compass_hysteresis_deg=cfg.get("compass_hysteresis_deg", 12.0),
            risk_reach_scale=cfg.get("risk_reach_scale", 2.15),
            min_risk_reach_px=cfg.get("min_risk_reach_px", 65),
            max_risk_reach_px=cfg.get("max_risk_reach_px", 175),
            risk_lateral_spread_deg=cfg.get("risk_lateral_spread_deg", 26.0),
        )

    def reset(self) -> None:
        """Reset stabilized azimuth and compass hysteresis state."""
        self._locked_azimuth_deg = None
        self._locked_compass_idx = None
        self._locked_confidence = 0.0
        self._dropout_count = 0

    def _azimuth_to_compass_with_hysteresis(self, azimuth_deg: float) -> str:
        """Map 0..360 azimuth (0=North/Up, 90=East/Right) to 8-way compass with boundary hysteresis."""
        cand_idx = int(((azimuth_deg + 22.5) % 360.0) // 45.0)
        if self._locked_compass_idx is None:
            self._locked_compass_idx = cand_idx
            return COMPASS_SECTORS_TR[cand_idx]

        if cand_idx != self._locked_compass_idx:
            locked_center = self._locked_compass_idx * 45.0
            diff = abs(_shortest_angle_diff_deg(azimuth_deg, locked_center))
            if diff >= (22.5 + 0.5 * self.compass_hysteresis_deg):
                self._locked_compass_idx = cand_idx

        return COMPASS_SECTORS_TR[self._locked_compass_idx]

    @staticmethod
    def _extract_polygon_xy(mask: np.ndarray, max_vertices: int = 18) -> list[tuple[float, float]]:
        """Extract a simplified outer polygon from a binary risk zone mask."""
        if not np.any(mask > 0):
            return []
        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        largest = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(largest) < 25.0:
            return []
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, max(2.0, 0.018 * peri), True)
        pts = [(float(pt[0][0]), float(pt[0][1])) for pt in approx[:max_vertices]]
        return pts

    def analyze(
        self,
        frame_bgr: np.ndarray,
        fire_mask: np.ndarray,
        fire_centroid: tuple[float, float] | None,
        road_mask: np.ndarray | None = None,
        water_mask: np.ndarray | None = None,
        sky_mask: np.ndarray | None = None,
        is_nadir_view: bool = True,
        step_homography_prev_to_curr: np.ndarray | None = None,
        gsd_m_per_px: float | None = None,
        scene_cut: bool = False,
    ) -> SpreadRiskResult:
        """Compute stabilized burned->unburned spread direction and forward risk zone mask."""
        if scene_cut:
            self.reset()

        h, w = frame_bgr.shape[:2]
        empty_u8 = np.zeros((h, w), dtype=np.uint8)

        if not is_nadir_view:
            self.reset()
            return SpreadRiskResult(
                active=False,
                gated_by_view=True,
                azimuth_deg=None,
                compass="PASIF",
                compass_full_tr="Egik Goruntu (Devre Disi)",
                confidence=0.0,
                burned_area_pct=0.0,
                risk_area_pct=0.0,
                risk_area_m2=None,
                unit_vector_xy=None,
                origin_xy=None,
                target_xy=None,
                burned_mask=empty_u8,
                risk_zone_mask=empty_u8,
            )

        fire_area_full = int(np.count_nonzero(fire_mask > 0))
        if fire_area_full < self.min_fire_area_px or fire_centroid is None:
            self._dropout_count += 1
            if self._dropout_count > 5:
                self.reset()
            return SpreadRiskResult(
                active=False,
                gated_by_view=False,
                azimuth_deg=None,
                compass="-",
                compass_full_tr="Yangin Yok",
                confidence=0.0,
                burned_area_pct=0.0,
                risk_area_pct=0.0,
                risk_area_m2=0.0 if gsd_m_per_px is not None else None,
                unit_vector_xy=None,
                origin_xy=None,
                target_xy=None,
                burned_mask=empty_u8,
                risk_zone_mask=empty_u8,
            )

        self._dropout_count = 0

        # Downscale to fast proxy resolution (~320 px max dim) for O(1) sub-millisecond dipole physics
        scale = min(1.0, float(self.proxy_max_dim) / float(max(h, w, 1)))
        pw = max(48, int(round(w * scale)))
        ph = max(48, int(round(h * scale)))

        small_bgr = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 0.99 else frame_bgr
        fire_s = cv2.resize((fire_mask > 0).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
        road_s = (
            cv2.resize((road_mask > 0).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
            if road_mask is not None
            else np.zeros((ph, pw), dtype=np.uint8)
        )
        water_s = (
            cv2.resize((water_mask > 0).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
            if water_mask is not None
            else np.zeros((ph, pw), dtype=np.uint8)
        )
        sky_s = (
            cv2.resize((sky_mask > 0).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
            if sky_mask is not None
            else np.zeros((ph, pw), dtype=np.uint8)
        )

        # Spectral classification of Burned/Charred Ground vs Unburned Fuel
        b = small_bgr[:, :, 0].astype(np.int16)
        g = small_bgr[:, :, 1].astype(np.int16)
        r = small_bgr[:, :, 2].astype(np.int16)
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.int16)
        val = hsv[:, :, 2].astype(np.int16)

        # Excess Green index separates living foliage from charcoal, ash, and bare soil
        exg = 2 * g - r - b
        excluded = (fire_s > 0) | (water_s > 0) | (sky_s > 0) | (road_s > 0)

        # 1. Burned ground: dark black charcoal + grey wood ash / scorched bare ground
        charcoal = (val < 82) & (exg < 8) & (~excluded)
        grey_ash = (~charcoal) & (sat < 48) & (np.abs(r - g) < 16) & (exg < 6) & (val >= 45) & (val < 185) & (~excluded)

        # 2. Unburned fuel: green canopy foliage + dry golden brush/grass
        green_fuel = (exg > 10) & (g > r + 4) & (val >= 35) & (~excluded)
        dry_fuel = (~green_fuel) & (sat >= 48) & (r > b + 18) & (g > b + 8) & (val >= 85) & (~excluded)

        burned_weight = (
            self.burned_charcoal_weight * charcoal.astype(np.float32)
            + self.burned_ash_weight * grey_ash.astype(np.float32)
        )
        fuel_weight = (
            self.fuel_green_weight * green_fuel.astype(np.float32)
            + self.fuel_dry_weight * dry_fuel.astype(np.float32)
        )

        # Distance from active fire perimeter at proxy scale
        dist_from_fire_s = cv2.distanceTransform((1 - fire_s).astype(np.uint8), cv2.DIST_L2, 3)
        fire_px_s = max(1.0, float(np.count_nonzero(fire_s)))
        r_eq_s = math.sqrt(fire_px_s / math.pi)
        outer_r_s = float(np.clip(3.2 * r_eq_s, 36.0, 98.0))

        # Burned scar mask restricted to fire neighborhood so distant unrelated dark tree shadows aren't counted
        scar_zone_s = ((charcoal | grey_ash) & (dist_from_fire_s <= outer_r_s * 1.25)).astype(np.uint8)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        scar_zone_s = cv2.morphologyEx(scar_zone_s, cv2.MORPH_OPEN, k3)
        scar_zone_s = cv2.morphologyEx(scar_zone_s, cv2.MORPH_CLOSE, k3)
        burned_mask = cv2.resize(scar_zone_s, (w, h), interpolation=cv2.INTER_NEAREST)
        burned_area_pct = float(np.count_nonzero(burned_mask)) / float(max(h * w, 1)) * 100.0

        # Annulus Dipole Vector: pushes AWAY from burned scar (-burned_weight) and TOWARD unburned fuel (+fuel_weight)
        annulus = (dist_from_fire_s >= 2.0) & (dist_from_fire_s <= outer_r_s) & (~excluded)
        fcx_s = float(fire_centroid[0] * scale)
        fcy_s = float(fire_centroid[1] * scale)

        ys, xs = np.where(annulus)
        raw_azimuth_deg: float | None = None
        raw_conf = 0.0

        if len(xs) >= 16:
            vx = xs.astype(np.float32) - fcx_s
            vy = ys.astype(np.float32) - fcy_s
            norms = np.hypot(vx, vy)
            valid_n = norms > 1.0
            if np.any(valid_n):
                ux = vx[valid_n] / norms[valid_n]
                uy = vy[valid_n] / norms[valid_n]
                d_vals = dist_from_fire_s[ys[valid_n], xs[valid_n]]
                radial_decay = np.exp(-d_vals / max(0.65 * outer_r_s, 1.0))
                net_pull = (fuel_weight[ys[valid_n], xs[valid_n]] - burned_weight[ys[valid_n], xs[valid_n]]) * radial_decay
                fx = float(np.sum(net_pull * ux))
                fy = float(np.sum(net_pull * uy))
                mag = math.hypot(fx, fy)
                denom = float(np.sum(np.abs(net_pull))) + 1e-6
                raw_conf = float(np.clip((mag / denom) * 2.2, 0.0, 1.0))
                if mag > 1e-3:
                    # Image (fx, fy) -> Navigation Azimuth: 0 deg = North (0, -1), 90 deg = East (1, 0)
                    raw_azimuth_deg = _wrap_angle_deg(math.degrees(math.atan2(fx, -fy)))

        # Compensate locked azimuth for small camera yaw rotation if valid homography is provided
        if (
            self._locked_azimuth_deg is not None
            and step_homography_prev_to_curr is not None
            and step_homography_prev_to_curr.shape == (3, 3)
        ):
            d_rot_deg = math.degrees(math.atan2(float(step_homography_prev_to_curr[1, 0]), float(step_homography_prev_to_curr[0, 0])))
            if abs(d_rot_deg) <= 12.0:
                # Image clockwise rotation +d_rot shifts image-space azimuth by +d_rot
                self._locked_azimuth_deg = _wrap_angle_deg(self._locked_azimuth_deg + d_rot_deg)

        # Temporal Lock: Deadband + Circular EMA + Max Angular Rate Limit
        if raw_azimuth_deg is not None:
            if self._locked_azimuth_deg is None:
                self._locked_azimuth_deg = raw_azimuth_deg
                self._locked_confidence = max(0.25, raw_conf)
            else:
                diff = _shortest_angle_diff_deg(raw_azimuth_deg, self._locked_azimuth_deg)
                if abs(diff) > self.deadband_deg:
                    eff_diff = math.copysign(abs(diff) - self.deadband_deg, diff)
                    step = np.clip(
                        self.ema_alpha * eff_diff,
                        -self.max_turn_deg_per_frame,
                        self.max_turn_deg_per_frame,
                    )
                    self._locked_azimuth_deg = _wrap_angle_deg(self._locked_azimuth_deg + float(step))
                self._locked_confidence = 0.15 * raw_conf + 0.85 * self._locked_confidence

        if self._locked_azimuth_deg is None:
            return SpreadRiskResult(
                active=False,
                gated_by_view=False,
                azimuth_deg=None,
                compass="BELIRSIZ",
                compass_full_tr="Dengeli Cephe",
                confidence=0.0,
                burned_area_pct=burned_area_pct,
                risk_area_pct=0.0,
                risk_area_m2=0.0 if gsd_m_per_px is not None else None,
                unit_vector_xy=None,
                origin_xy=None,
                target_xy=None,
                burned_mask=burned_mask,
                risk_zone_mask=empty_u8,
            )

        az_rad = math.radians(self._locked_azimuth_deg)
        dx = float(math.sin(az_rad))
        dy = float(-math.cos(az_rad))
        compass = self._azimuth_to_compass_with_hysteresis(self._locked_azimuth_deg)
        compass_full = COMPASS_FULL_TR.get(compass, compass)

        # Forward Risk Zone: Multi-step directional front advection along stabilized vector (dx, dy)
        r_eq_full = math.sqrt(float(fire_area_full) / math.pi)
        reach_full_px = float(
            np.clip(
                self.risk_reach_scale * r_eq_full,
                float(self.min_risk_reach_px),
                float(self.max_risk_reach_px),
            )
        )
        reach_s = max(12.0, reach_full_px * scale)
        tan_lat = math.tan(math.radians(self.risk_lateral_spread_deg))

        risk_accum = np.zeros((ph, pw), dtype=np.float32)
        for frac in (0.18, 0.34, 0.52, 0.70, 0.88, 1.00):
            shift_d = frac * reach_s
            lat_rad = max(2, int(round(1.5 + shift_d * tan_lat * 0.55)))
            k_lat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * lat_rad + 1, 2 * lat_rad + 1))
            dil = cv2.dilate(fire_s, k_lat)
            m_shift = np.float32([[1.0, 0.0, dx * shift_d], [0.0, 1.0, dy * shift_d]])
            shifted = cv2.warpAffine(dil, m_shift, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0)
            risk_accum += shifted.astype(np.float32) * (1.15 - 0.35 * frac)

        blur_k = max(5, int(round(reach_s * 0.18)) | 1)
        risk_smooth = cv2.GaussianBlur(risk_accum, (blur_k, blur_k), 0)
        risk_s = (risk_smooth >= 0.72).astype(np.uint8)

        # Exclude active fire itself, water bodies, sky, and burned scar strictly behind the fire front
        yy, xx = np.mgrid[0:ph, 0:pw]
        proj_along = (xx.astype(np.float32) - fcx_s) * dx + (yy.astype(np.float32) - fcy_s) * dy
        behind_burned = (scar_zone_s > 0) & (proj_along < 0.0)
        risk_s[(fire_s > 0) | (water_s > 0) | (sky_s > 0) | behind_burned] = 0

        # Smooth upscaling to full frame resolution for organic, non-jagged risk zone contours
        risk_up = cv2.resize(risk_s.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        risk_zone_mask = (risk_up >= 0.45).astype(np.uint8)
        risk_zone_mask[fire_mask > 0] = 0
        if water_mask is not None:
            risk_zone_mask[water_mask > 0] = 0
        if sky_mask is not None:
            risk_zone_mask[sky_mask > 0] = 0

        risk_px = int(np.count_nonzero(risk_zone_mask))
        risk_area_pct = float(risk_px) / float(max(h * w, 1)) * 100.0
        risk_area_m2 = float(risk_px * (gsd_m_per_px ** 2)) if (gsd_m_per_px is not None and gsd_m_per_px > 0) else None

        # Anchor steady spread indicator bar from burned tail -> fire centroid -> forward risk front
        cx, cy = fire_centroid
        tail_len = float(np.clip(0.65 * r_eq_full, 18.0, 48.0))
        head_len = float(np.clip(0.82 * reach_full_px, 48.0, 128.0))
        origin_xy = (
            float(np.clip(cx - dx * tail_len, 8.0, max(8.0, w - 9.0))),
            float(np.clip(cy - dy * tail_len, 8.0, max(8.0, h - 9.0))),
        )
        target_xy = (
            float(np.clip(cx + dx * head_len, 8.0, max(8.0, w - 9.0))),
            float(np.clip(cy + dy * head_len, 8.0, max(8.0, h - 9.0))),
        )

        risk_poly_xy = self._extract_polygon_xy(risk_zone_mask)

        return SpreadRiskResult(
            active=True,
            gated_by_view=False,
            azimuth_deg=self._locked_azimuth_deg,
            compass=compass,
            compass_full_tr=compass_full,
            confidence=self._locked_confidence,
            burned_area_pct=burned_area_pct,
            risk_area_pct=risk_area_pct,
            risk_area_m2=risk_area_m2,
            unit_vector_xy=(dx, dy),
            origin_xy=origin_xy,
            target_xy=target_xy,
            burned_mask=burned_mask,
            risk_zone_mask=risk_zone_mask,
            risk_polygon_xy=risk_poly_xy,
        )

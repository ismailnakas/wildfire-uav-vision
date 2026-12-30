"""UAV telemetry models, pinhole ray-plane GPS georeferencing, footprint projection, and GSD computation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

METERS_PER_DEG_LAT = 111_320.0


@dataclass
class UAVTelemetry:
    """Instantaneous UAV navigation and camera intrinsics/extrinsics telemetry."""

    lat: float
    lon: float
    alt_m: float
    yaw_deg: float = 0.0
    pitch_deg: float = -90.0
    roll_deg: float = 0.0
    fov_h_deg: float = 78.0
    fov_v_deg: float = 48.0
    timestamp_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry for JSON reports and GCS HUD."""
        return {
            "lat": round(self.lat, 6),
            "lon": round(self.lon, 6),
            "alt_m": round(self.alt_m, 1),
            "yaw_deg": round(self.yaw_deg, 1),
            "pitch_deg": round(self.pitch_deg, 1),
            "roll_deg": round(self.roll_deg, 1),
            "fov_h_deg": round(self.fov_h_deg, 1),
            "fov_v_deg": round(self.fov_v_deg, 1),
            "timestamp_s": round(self.timestamp_s, 3),
        }


class GeoReferencer:
    """Projects image pixel coordinates (u, v) onto local ENU meters and WGS-84 (lat, lon)."""

    @staticmethod
    def enu_to_gps(east_m: float, north_m: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
        """Convert local ENU offset (meters) relative to (ref_lat, ref_lon) into WGS-84 (lat, lon)."""
        dlat = north_m / METERS_PER_DEG_LAT
        cos_lat = max(math.cos(math.radians(ref_lat)), 1e-6)
        dlon = east_m / (METERS_PER_DEG_LAT * cos_lat)
        return (ref_lat + dlat, ref_lon + dlon)

    @staticmethod
    def gps_to_enu(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
        """Convert WGS-84 (lat, lon) to local ENU (east_m, north_m) relative to (ref_lat, ref_lon)."""
        north_m = (lat - ref_lat) * METERS_PER_DEG_LAT
        cos_lat = max(math.cos(math.radians(ref_lat)), 1e-6)
        east_m = (lon - ref_lon) * (METERS_PER_DEG_LAT * cos_lat)
        return (float(east_m), float(north_m))

    @staticmethod
    def _camera_to_enu_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
        """Build 3x3 rotation matrix mapping camera frame (right, down, forward) to ENU (east, north, up).

        Conventions:
        - yaw_deg: clockwise heading from North (0=N, 90=E, 180=S, 270=W)
        - pitch_deg: elevation angle (-90 = nadir straight down, 0 = level forward)
        - roll_deg: right wing down positive
        """
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        roll = math.radians(roll_deg)

        r_base = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )

        cr, sr = math.cos(roll), math.sin(roll)
        r_roll = np.array(
            [
                [cr, -sr, 0.0],
                [sr, cr, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        cp, sp = math.cos(pitch), math.sin(pitch)
        r_pitch = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cp, -sp],
                [0.0, sp, cp],
            ],
            dtype=np.float64,
        )

        cy, sy = math.cos(yaw), math.sin(yaw)
        r_yaw = np.array(
            [
                [cy, sy, 0.0],
                [-sy, cy, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        return r_yaw @ r_base @ r_pitch @ r_roll

    @staticmethod
    def estimate_pitch_from_sky(
        sky_mask: np.ndarray | None,
        default_pitch_deg: float = -90.0,
        fov_v_deg: float = 48.0,
    ) -> float:
        """Estimate effective oblique pitch angle when sky horizon is visible in the frame."""
        if sky_mask is None or not np.any(sky_mask > 0):
            return float(default_pitch_deg)
        h, w = sky_mask.shape[:2]
        sky_ratio = float(np.count_nonzero(sky_mask)) / float(max(h * w, 1))
        if sky_ratio < 0.03:
            return float(default_pitch_deg)
        # Approximate horizon line using 92nd percentile of sky rows
        sky_rows = np.where(np.any(sky_mask > 0, axis=1))[0]
        if len(sky_rows) == 0:
            return float(default_pitch_deg)
        horizon_y = float(np.percentile(sky_rows, 92))
        horizon_frac = np.clip(horizon_y / max(float(h), 1.0), 0.05, 0.85)
        # Center of frame looks downward relative to horizon by (0.5 - horizon_frac) * fov_v
        pitch_est = (0.5 - horizon_frac) * fov_v_deg
        # Clamp to realistic tactical drone gimbal pitch [-85, -35] to prevent grazing-ray GSD blow-up
        return float(np.clip(pitch_est, -85.0, -35.0))

    def pixel_to_enu(
        self,
        u: float,
        v: float,
        frame_w: int,
        frame_h: int,
        telemetry: UAVTelemetry,
        max_range_m: float = 1500.0,
    ) -> tuple[float, float] | None:
        """Intersect pinhole camera ray for pixel (u, v) with the flat ground plane Z=0."""
        if frame_w <= 0 or frame_h <= 0 or telemetry.alt_m <= 0.0:
            return None

        eff_fov_h = telemetry.fov_h_deg
        eff_fov_v = telemetry.fov_v_deg
        if frame_h > frame_w and eff_fov_h > eff_fov_v:
            eff_fov_h, eff_fov_v = eff_fov_v, eff_fov_h

        fx = (0.5 * frame_w) / max(math.tan(math.radians(eff_fov_h) * 0.5), 1e-6)
        fy = (0.5 * frame_h) / max(math.tan(math.radians(eff_fov_v) * 0.5), 1e-6)

        ray_cam = np.array(
            [
                (float(u) - 0.5 * frame_w) / fx,
                (float(v) - 0.5 * frame_h) / fy,
                1.0,
            ],
            dtype=np.float64,
        )
        ray_cam /= np.linalg.norm(ray_cam)

        rot = self._camera_to_enu_matrix(telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg)
        ray_enu = rot @ ray_cam

        if ray_enu[2] >= -1e-4:
            return None

        scale = -telemetry.alt_m / ray_enu[2]
        east_m = float(scale * ray_enu[0])
        north_m = float(scale * ray_enu[1])
        dist = math.hypot(east_m, north_m)
        if dist > max_range_m:
            ratio = max_range_m / dist
            east_m *= ratio
            north_m *= ratio
        return (east_m, north_m)

    def pixel_to_gps(
        self,
        u: float,
        v: float,
        frame_w: int,
        frame_h: int,
        telemetry: UAVTelemetry,
    ) -> tuple[float, float] | None:
        """Convert pixel coordinate (u, v) to geographic (lat, lon) in decimal degrees."""
        enu = self.pixel_to_enu(u, v, frame_w, frame_h, telemetry)
        if enu is None:
            return None
        return self.enu_to_gps(enu[0], enu[1], telemetry.lat, telemetry.lon)

    def compute_ground_footprint_gps(
        self,
        frame_w: int,
        frame_h: int,
        telemetry: UAVTelemetry,
        sky_mask: np.ndarray | None = None,
    ) -> list[tuple[float, float]]:
        """Compute 4 ground footprint corners (WGS-84 lat/lon) of the camera field of view."""
        top_y = 0.0
        if sky_mask is not None and np.any(sky_mask > 0):
            sky_ratio = float(np.count_nonzero(sky_mask)) / float(max(frame_w * frame_h, 1))
            if sky_ratio >= 0.05:
                sky_rows = np.where(np.any(sky_mask > 0, axis=1))[0]
                if len(sky_rows) > 0:
                    top_y = min(float(frame_h) * 0.7, float(np.percentile(sky_rows, 90)) + 8.0)

        corners_uv = [
            (0.0, top_y),
            (float(frame_w - 1), top_y),
            (float(frame_w - 1), float(frame_h - 1)),
            (0.0, float(frame_h - 1)),
        ]
        poly: list[tuple[float, float]] = []
        for u, v in corners_uv:
            gps = self.pixel_to_gps(u, v, frame_w, frame_h, telemetry)
            if gps is not None:
                poly.append(gps)
        return poly

    def compute_gsd(self, telemetry: UAVTelemetry, frame_w: int, frame_h: int) -> float:
        """Compute Ground Sample Distance (meters/pixel) at the image center."""
        if frame_w <= 0 or frame_h <= 0 or telemetry.alt_m <= 0.0:
            return 0.0

        cx, cy = 0.5 * frame_w, 0.5 * frame_h
        p_center = self.pixel_to_enu(cx, cy, frame_w, frame_h, telemetry)
        p_right = self.pixel_to_enu(cx + 1.0, cy, frame_w, frame_h, telemetry)
        p_down = self.pixel_to_enu(cx, cy + 1.0, frame_w, frame_h, telemetry)

        if p_center is not None and p_right is not None and p_down is not None:
            gsd_x = math.hypot(p_right[0] - p_center[0], p_right[1] - p_center[1])
            gsd_y = math.hypot(p_down[0] - p_center[0], p_down[1] - p_center[1])
            return float(0.5 * (gsd_x + gsd_y))

        footprint_w = 2.0 * telemetry.alt_m * math.tan(math.radians(telemetry.fov_h_deg) * 0.5)
        return float(footprint_w / max(frame_w, 1))


class SimulatedTelemetryProvider:
    """Produces realistic simulated UAV telemetry for GPS-less demos (MAVLink-ready interface)."""

    def __init__(
        self,
        lat: float = 37.183300,
        lon: float = 28.366700,
        alt_m: float = 120.0,
        yaw_deg: float = 0.0,
        pitch_deg: float = -90.0,
        roll_deg: float = 0.0,
        fov_h_deg: float = 78.0,
        fov_v_deg: float = 48.0,
        speed_m_s: float = 3.5,
    ) -> None:
        self.base_lat = float(lat)
        self.base_lon = float(lon)
        self.alt_m = float(alt_m)
        self.base_yaw_deg = float(yaw_deg)
        self.pitch_deg = float(pitch_deg)
        self.roll_deg = float(roll_deg)
        self.fov_h_deg = float(fov_h_deg)
        self.fov_v_deg = float(fov_v_deg)
        self.speed_m_s = float(speed_m_s)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SimulatedTelemetryProvider":
        """Instantiate SimulatedTelemetryProvider from centralized mission configuration."""
        cfg = config.get("georeferencing", {})
        return cls(
            lat=cfg.get("default_lat", 37.183300),
            lon=cfg.get("default_lon", 28.366700),
            alt_m=cfg.get("default_alt_m", 120.0),
            yaw_deg=cfg.get("default_yaw_deg", 0.0),
            pitch_deg=cfg.get("default_pitch_deg", -90.0),
            roll_deg=cfg.get("default_roll_deg", 0.0),
            fov_h_deg=cfg.get("fov_h_deg", 78.0),
            fov_v_deg=cfg.get("fov_v_deg", 48.0),
            speed_m_s=cfg.get("simulated_speed_m_s", 3.5),
        )

    def get_telemetry(
        self,
        frame_idx: int,
        fps: float = 30.0,
        alt_m_override: float | None = None,
        pitch_deg_override: float | None = None,
    ) -> UAVTelemetry:
        """Generate smooth reconnaissance loiter telemetry for a given frame index."""
        t = float(frame_idx) / max(float(fps), 1.0)
        alt = self.alt_m if alt_m_override is None else float(alt_m_override)
        pitch = self.pitch_deg if pitch_deg_override is None else float(pitch_deg_override)

        # Gentle orbital reconnaissance sweep
        yaw = (self.base_yaw_deg + 1.8 * math.sin(0.12 * t)) % 360.0
        dist = self.speed_m_s * t
        yaw_rad = math.radians(self.base_yaw_deg)
        north_m = dist * math.cos(yaw_rad)
        east_m = dist * math.sin(yaw_rad)

        dlat = north_m / METERS_PER_DEG_LAT
        cos_lat = max(math.cos(math.radians(self.base_lat)), 1e-6)
        dlon = east_m / (METERS_PER_DEG_LAT * cos_lat)

        return UAVTelemetry(
            lat=self.base_lat + dlat,
            lon=self.base_lon + dlon,
            alt_m=alt,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=self.roll_deg,
            fov_h_deg=self.fov_h_deg,
            fov_v_deg=self.fov_v_deg,
            timestamp_s=t,
        )

"""Temporally locked Helicopter Landing Zone (HLZ) identification and spatial fire-proximity risk analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class HLZResult:
    """Result of HLZ search and spatial clearance risk evaluation."""

    found: bool
    center_xy: tuple[float, float] | None
    radius_px: float
    radius_m: float | None
    risk_status: str
    distance_to_fire_px: float | None
    distance_to_fire_m: float | None
    clearance_px: float | None
    clearance_m: float | None
    fire_buffer_mask: np.ndarray
    safe_mask: np.ndarray
    gps: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize HLZ result for JSON reporting and GCS UI."""
        return {
            "found": self.found,
            "center_xy": [round(self.center_xy[0], 1), round(self.center_xy[1], 1)] if self.center_xy else None,
            "radius_px": round(self.radius_px, 1),
            "radius_m": round(self.radius_m, 2) if self.radius_m is not None else None,
            "risk_status": self.risk_status,
            "distance_to_fire_px": round(self.distance_to_fire_px, 1) if self.distance_to_fire_px is not None else None,
            "distance_to_fire_m": round(self.distance_to_fire_m, 1) if self.distance_to_fire_m is not None else None,
            "clearance_px": round(self.clearance_px, 1) if self.clearance_px is not None else None,
            "clearance_m": round(self.clearance_m, 1) if self.clearance_m is not None else None,
            "gps": [round(self.gps[0], 6), round(self.gps[1], 6)] if self.gps is not None else None,
        }


class HLZAnalyzer:
    """Identifies safest HLZ via L2 distance transform with hysteresis lock and spatial fire clearance."""

    def __init__(
        self,
        fire_buffer_px: int = 45,
        min_hlz_radius_px: int = 24,
        danger_clearance_ratio: float = 0.50,
        caution_clearance_ratio: float = 1.50,
        lock_ema_alpha: float = 0.18,
        switch_improvement_ratio: float = 1.22,
        switch_confirm_frames: int = 6,
        hold_frames: int = 6,
    ) -> None:
        self.fire_buffer_px = max(1, int(fire_buffer_px))
        self.min_hlz_radius_px = max(1, int(min_hlz_radius_px))
        self.danger_clearance_ratio = float(danger_clearance_ratio)
        self.caution_clearance_ratio = float(caution_clearance_ratio)
        self.lock_ema_alpha = float(np.clip(lock_ema_alpha, 0.05, 1.0))
        self.switch_improvement_ratio = max(1.0, float(switch_improvement_ratio))
        self.switch_confirm_frames = max(1, int(switch_confirm_frames))
        self.hold_frames = max(0, int(hold_frames))

        self._locked_center: tuple[float, float] | None = None
        self._locked_radius: float = 0.0
        self._switch_counter: int = 0
        self._hold_counter: int = 0

    def reset(self) -> None:
        """Clear HLZ lock state between video streams."""
        self._locked_center = None
        self._locked_radius = 0.0
        self._switch_counter = 0
        self._hold_counter = 0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HLZAnalyzer":
        """Instantiate HLZAnalyzer from centralized mission configuration."""
        cfg = config.get("analysis", {}).get("hlz", {})
        return cls(
            fire_buffer_px=cfg.get("fire_buffer_px", 45),
            min_hlz_radius_px=cfg.get("min_hlz_radius_px", 24),
            danger_clearance_ratio=cfg.get("danger_clearance_ratio", 0.50),
            caution_clearance_ratio=cfg.get("caution_clearance_ratio", 1.50),
            lock_ema_alpha=cfg.get("lock_ema_alpha", 0.18),
            switch_improvement_ratio=cfg.get("switch_improvement_ratio", 1.22),
            switch_confirm_frames=cfg.get("switch_confirm_frames", 6),
            hold_frames=cfg.get("hold_frames", 6),
        )

    @staticmethod
    def build_fire_buffer(fire_mask: np.ndarray, buffer_px: int) -> np.ndarray:
        """Dilate active fire mask by a circular safety radius in pixels."""
        bin_fire = (fire_mask > 0).astype(np.uint8)
        if not np.any(bin_fire) or buffer_px <= 0:
            return bin_fire
        h, w = bin_fire.shape[:2]
        if max(h, w) > 512 and buffer_px >= 16:
            scale = 0.5
            sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            small = cv2.resize(bin_fire, (sw, sh), interpolation=cv2.INTER_NEAREST)
            s_buf = max(1, int(round(buffer_px * scale)))
            ksize = 2 * s_buf + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            dilated_small = cv2.dilate(small, kernel)
            return cv2.resize(dilated_small, (w, h), interpolation=cv2.INTER_NEAREST)
        ksize = 2 * int(buffer_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        return cv2.dilate(bin_fire, kernel)

    @staticmethod
    def _min_distance_to_fire(center_xy: tuple[float, float], fire_mask: np.ndarray) -> float | None:
        """Compute exact Euclidean distance in pixels from center_xy to nearest active fire pixel."""
        if not np.any(fire_mask > 0):
            return None
        ys, xs = np.where(fire_mask > 0)
        if len(xs) == 0:
            return None
        # Subsample dense fire masks safely for O(1) sub-millisecond distance check
        if len(xs) > 4096:
            step = max(1, len(xs) // 4096)
            xs = xs[::step]
            ys = ys[::step]
        d2 = (xs.astype(np.float64) - center_xy[0]) ** 2 + (ys.astype(np.float64) - center_xy[1]) ** 2
        return float(math.sqrt(float(d2.min())))

    def _stabilize_hlz_selection(
        self,
        dist_map: np.ndarray,
        fire_buffer_mask: np.ndarray,
    ) -> tuple[tuple[float, float] | None, float]:
        """Keep a steady HLZ lock and prevent frame-to-frame teleportation between near-equal maxima."""
        h, w = dist_map.shape
        max_idx = int(np.argmax(dist_map))
        cand_y, cand_x = np.unravel_index(max_idx, dist_map.shape)
        cand_radius = float(dist_map[cand_y, cand_x])
        cand_center = (float(cand_x), float(cand_y))

        locked_valid = False
        locked_dist = 0.0
        if self._locked_center is not None:
            lx = int(np.clip(round(self._locked_center[0]), 0, w - 1))
            ly = int(np.clip(round(self._locked_center[1]), 0, h - 1))
            locked_dist = float(dist_map[ly, lx])
            if locked_dist >= self.min_hlz_radius_px:
                locked_valid = True
            elif fire_buffer_mask[ly, lx] == 0 and self._hold_counter < self.hold_frames:
                self._hold_counter += 1
                return self._locked_center, max(self._locked_radius, float(self.min_hlz_radius_px))

        if cand_radius < self.min_hlz_radius_px:
            if locked_valid and self._locked_center is not None:
                self._hold_counter = 0
                return self._locked_center, locked_dist
            self.reset()
            return None, cand_radius

        self._hold_counter = 0

        if not locked_valid or self._locked_center is None:
            self._locked_center = cand_center
            self._locked_radius = cand_radius
            self._switch_counter = 0
            return cand_center, cand_radius

        shift_px = math.hypot(cand_center[0] - self._locked_center[0], cand_center[1] - self._locked_center[1])
        a = self.lock_ema_alpha
        if shift_px <= max(36.0, self._locked_radius * 0.75):
            self._locked_center = (
                a * cand_center[0] + (1.0 - a) * self._locked_center[0],
                a * cand_center[1] + (1.0 - a) * self._locked_center[1],
            )
            self._locked_radius = a * cand_radius + (1.0 - a) * self._locked_radius
            self._switch_counter = 0
        elif cand_radius > locked_dist * self.switch_improvement_ratio:
            self._switch_counter += 1
            if self._switch_counter >= self.switch_confirm_frames:
                self._locked_center = cand_center
                self._locked_radius = cand_radius
                self._switch_counter = 0
            else:
                self._locked_radius = a * locked_dist + (1.0 - a) * self._locked_radius
        else:
            self._switch_counter = max(0, self._switch_counter - 1)
            self._locked_radius = a * locked_dist + (1.0 - a) * self._locked_radius

        return self._locked_center, self._locked_radius

    def analyze(
        self,
        open_area_mask: np.ndarray,
        obstacle_mask: np.ndarray,
        water_mask: np.ndarray,
        fire_mask: np.ndarray,
        smoke_mask: np.ndarray,
        fire_centroid: tuple[float, float] | None = None,
        risk_zone_mask: np.ndarray | None = None,
        is_nadir_view: bool = True,
        fire_buffer_px_override: int | None = None,
        gsd_m_per_px: float | None = None,
    ) -> HLZResult:
        """Locate largest safe HLZ circle with lock hysteresis, excluding forward risk zone and gating oblique views."""
        buffer_px = self.fire_buffer_px if fire_buffer_px_override is None else max(1, int(fire_buffer_px_override))
        fire_buffer_mask = self.build_fire_buffer(fire_mask, buffer_px)
        h_mask, w_mask = fire_buffer_mask.shape[:2]

        if not is_nadir_view:
            self.reset()
            return HLZResult(
                found=False,
                center_xy=None,
                radius_px=0.0,
                radius_m=None,
                risk_status="EGIK ACI (PASIF)",
                distance_to_fire_px=None,
                distance_to_fire_m=None,
                clearance_px=None,
                clearance_m=None,
                fire_buffer_mask=fire_buffer_mask,
                safe_mask=np.zeros((h_mask, w_mask), dtype=np.uint8),
            )

        hazard = (
            (obstacle_mask > 0)
            | (water_mask > 0)
            | (fire_buffer_mask > 0)
            | (smoke_mask > 0)
        )
        if risk_zone_mask is not None and risk_zone_mask.shape[:2] == (h_mask, w_mask):
            hazard = hazard | (risk_zone_mask > 0)
        hazard_u8 = hazard.astype(np.uint8)
        safe_mask = ((open_area_mask > 0) & (~hazard)).astype(np.uint8)

        if not np.any(safe_mask):
            if self._locked_center is not None and self._hold_counter < self.hold_frames:
                h, w = fire_buffer_mask.shape[:2]
                lx = int(np.clip(round(self._locked_center[0]), 0, w - 1))
                ly = int(np.clip(round(self._locked_center[1]), 0, h - 1))
                if hazard_u8[ly, lx] == 0:
                    self._hold_counter += 1
                    center_xy = self._locked_center
                    radius_px = max(self._locked_radius, float(self.min_hlz_radius_px))
                else:
                    self.reset()
                    return HLZResult(
                        found=False,
                        center_xy=None,
                        radius_px=0.0,
                        radius_m=0.0 if gsd_m_per_px is not None else None,
                        risk_status="HLZ BULUNAMADI",
                        distance_to_fire_px=None,
                        distance_to_fire_m=None,
                        clearance_px=None,
                        clearance_m=None,
                        fire_buffer_mask=fire_buffer_mask,
                        safe_mask=safe_mask,
                    )
            else:
                self.reset()
                return HLZResult(
                    found=False,
                    center_xy=None,
                    radius_px=0.0,
                    radius_m=0.0 if gsd_m_per_px is not None else None,
                    risk_status="HLZ BULUNAMADI",
                    distance_to_fire_px=None,
                    distance_to_fire_m=None,
                    clearance_px=None,
                    clearance_m=None,
                    fire_buffer_mask=fire_buffer_mask,
                    safe_mask=safe_mask,
                )
        else:
            sh_orig, sw_orig = safe_mask.shape[:2]
            if max(sh_orig, sw_orig) > 480:
                dt_scale = 320.0 / float(max(sh_orig, sw_orig))
                dt_w = max(32, int(round(sw_orig * dt_scale)))
                dt_h = max(32, int(round(sh_orig * dt_scale)))
                safe_small = cv2.resize(safe_mask, (dt_w, dt_h), interpolation=cv2.INTER_NEAREST)
                dist_small = cv2.distanceTransform(safe_small, cv2.DIST_L2, 5) / dt_scale
                dist_map = cv2.resize(dist_small, (sw_orig, sh_orig), interpolation=cv2.INTER_LINEAR)
            else:
                dist_map = cv2.distanceTransform(safe_mask, cv2.DIST_L2, 5)
            center_xy, radius_px = self._stabilize_hlz_selection(dist_map, hazard_u8)
            if center_xy is None or radius_px < self.min_hlz_radius_px:
                return HLZResult(
                    found=False,
                    center_xy=None,
                    radius_px=radius_px,
                    radius_m=float(radius_px * gsd_m_per_px) if gsd_m_per_px is not None else None,
                    risk_status="YETERSIZ ALAN",
                    distance_to_fire_px=None,
                    distance_to_fire_m=None,
                    clearance_px=None,
                    clearance_m=None,
                    fire_buffer_mask=fire_buffer_mask,
                    safe_mask=safe_mask,
                )

        radius_m = float(radius_px * gsd_m_per_px) if gsd_m_per_px is not None else None

        # Compute true clearance from nearest fire pixel to HLZ boundary
        dist_fire_px = self._min_distance_to_fire(center_xy, fire_mask)
        if dist_fire_px is None and fire_centroid is not None:
            dist_fire_px = float(math.hypot(center_xy[0] - fire_centroid[0], center_xy[1] - fire_centroid[1]))

        dist_fire_m: float | None = None
        clearance_px: float | None = None
        clearance_m: float | None = None
        risk_status = "GUVENLI"

        if dist_fire_px is not None:
            dist_fire_m = float(dist_fire_px * gsd_m_per_px) if gsd_m_per_px is not None else None
            # Edge-to-buffer clearance beyond HLZ rotor/pad radius and fire safety buffer
            edge_dist_px = max(0.0, dist_fire_px - radius_px)
            clearance_px = float(edge_dist_px - buffer_px)
            clearance_m = float(clearance_px * gsd_m_per_px) if gsd_m_per_px is not None else None

            if clearance_px < buffer_px * self.danger_clearance_ratio:
                risk_status = "TEHLIKELI"
            elif clearance_px < buffer_px * self.caution_clearance_ratio:
                risk_status = "SINIRDA"
            else:
                risk_status = "GUVENLI"

        return HLZResult(
            found=True,
            center_xy=center_xy,
            radius_px=radius_px,
            radius_m=radius_m,
            risk_status=risk_status,
            distance_to_fire_px=dist_fire_px,
            distance_to_fire_m=dist_fire_m,
            clearance_px=clearance_px,
            clearance_m=clearance_m,
            fire_buffer_mask=fire_buffer_mask,
            safe_mask=safe_mask,
        )

"""Cartographic 2D tactical map, persistent ENU/GPS world radar, ego-motion estimation, and auto-cropped mosaic."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.analysis.hlz_analyzer import HLZResult
from src.analysis.spread_risk_analyzer import SpreadRiskResult, ViewModeResult
from src.mapping.georeferencing import GeoReferencer, UAVTelemetry

if TYPE_CHECKING:
    from src.detection.living_detector import LivingDetection
    from src.detection.terrain_segmenter import TerrainMasks, WaterSource


def to_ascii_tr(text: str) -> str:
    """Transliterate Turkish diacritics to ASCII for OpenCV Hershey font compatibility."""
    table = str.maketrans(
        {
            "Ç": "C",
            "ç": "c",
            "Ğ": "G",
            "ğ": "g",
            "İ": "I",
            "ı": "i",
            "Ö": "O",
            "ö": "o",
            "Ş": "S",
            "ş": "s",
            "Ü": "U",
            "ü": "u",
        }
    )
    return text.translate(table)


def draw_dashed_contours(
    canvas: np.ndarray,
    contours: list[np.ndarray],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 9,
    gap_len: int = 6,
) -> None:
    """Draw clean dashed polylines along OpenCV contours for tactical risk perimeters."""
    step = max(4, dash_len + gap_len)
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) < 2:
            continue
        closed = np.vstack([pts, pts[0:1]])
        diffs = np.diff(closed.astype(np.float32), axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        dist_acc = 0.0
        for i in range(len(diffs)):
            slen = float(seg_lens[i])
            if slen < 1e-3:
                continue
            p0 = closed[i].astype(np.float32)
            v = diffs[i] / slen
            d = 0.0
            while d < slen:
                phase = (dist_acc + d) % step
                if phase < dash_len:
                    draw_d = min(dash_len - phase, slen - d)
                    a = p0 + v * d
                    b = p0 + v * (d + draw_d)
                    cv2.line(
                        canvas,
                        (int(round(float(a[0]))), int(round(float(a[1])))),
                        (int(round(float(b[0]))), int(round(float(b[1])))),
                        color,
                        thickness,
                        cv2.LINE_AA,
                    )
                    d += max(draw_d, 1.0)
                else:
                    d += max(step - phase, 1.0)
            dist_acc += slen


class EgoMotionEstimator:
    """Fast ORB + RANSAC homography estimator with shot/scene-cut detection."""

    def __init__(
        self,
        orb_features: int = 450,
        min_homography_matches: int = 12,
        ransac_reproj_threshold: float = 4.0,
        scene_cut_hist_threshold: float = 0.58,
    ) -> None:
        self.min_homography_matches = int(min_homography_matches)
        self.ransac_reproj_threshold = float(ransac_reproj_threshold)
        self.scene_cut_hist_threshold = float(scene_cut_hist_threshold)

        self._orb = cv2.ORB_create(nfeatures=int(orb_features))
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._prev_gray: np.ndarray | None = None
        self._prev_kp: list[cv2.KeyPoint] | None = None
        self._prev_des: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EgoMotionEstimator":
        """Instantiate EgoMotionEstimator from centralized mission configuration."""
        cfg = config.get("mapping", {}).get("ego_motion", {})
        return cls(
            orb_features=cfg.get("orb_features", 450),
            min_homography_matches=cfg.get("min_homography_matches", 12),
            ransac_reproj_threshold=cfg.get("ransac_reproj_threshold", 4.0),
            scene_cut_hist_threshold=cfg.get("scene_cut_hist_threshold", 0.58),
        )

    def reset(self) -> None:
        """Reset previous frame feature and histogram caches."""
        self._prev_gray = None
        self._prev_kp = None
        self._prev_des = None
        self._prev_hist = None

    @staticmethod
    def _is_valid_homography(homography: np.ndarray | None) -> bool:
        if homography is None or homography.shape != (3, 3):
            return False
        if not np.all(np.isfinite(homography)):
            return False
        det = float(np.linalg.det(homography[:2, :2]))
        if det < 0.30 or det > 3.5:
            return False
        if abs(homography[2, 0]) > 2e-3 or abs(homography[2, 1]) > 2e-3:
            return False
        return True

    def estimate(
        self,
        frame_bgr: np.ndarray,
        exclude_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool, bool]:
        """Return (H_prev_to_curr, homography_valid, scene_cut_detected)."""
        identity = np.eye(3, dtype=np.float64)
        orig_h, orig_w = frame_bgr.shape[:2]

        small_bgr = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_small], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        scene_cut = False
        if self._prev_hist is not None:
            corr = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < self.scene_cut_hist_threshold:
                scene_cut = True
        self._prev_hist = hist

        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, 480.0 / max(float(orig_w), 1.0))
        if scale < 0.99:
            sw = max(64, int(round(orig_w * scale)))
            sh = max(64, int(round(orig_h * scale)))
            gray = cv2.resize(gray_full, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = orig_w, orig_h
            gray = gray_full

        feat_mask: np.ndarray | None = None
        if exclude_mask is not None and exclude_mask.shape == (orig_h, orig_w):
            excl = exclude_mask if scale >= 0.99 else cv2.resize(exclude_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
            feat_mask = ((excl == 0).astype(np.uint8)) * 255

        kp, des = self._orb.detectAndCompute(gray, feat_mask)
        homography = identity
        valid = False

        if (
            not scene_cut
            and self._prev_gray is not None
            and self._prev_gray.shape == gray.shape
            and self._prev_des is not None
            and des is not None
            and self._prev_kp is not None
            and len(self._prev_des) >= self.min_homography_matches
            and len(des) >= self.min_homography_matches
        ):
            matches = self._matcher.match(self._prev_des, des)
            if len(matches) >= self.min_homography_matches:
                matches = sorted(matches, key=lambda m: m.distance)
                good = matches[: max(self.min_homography_matches, int(len(matches) * 0.7))]
                src_pts = np.float32([self._prev_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                cand_h, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_reproj_threshold)
                inlier_count = int(inliers.sum()) if inliers is not None else 0
                if inlier_count >= max(8, self.min_homography_matches // 2) and self._is_valid_homography(cand_h):
                    if scale < 0.99:
                        sx = sw / float(orig_w)
                        sy = sh / float(orig_h)
                        s_mat = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        s_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                        cand_h = s_inv @ cand_h @ s_mat
                    if self._is_valid_homography(cand_h):
                        homography = cand_h.astype(np.float64)
                        valid = True

        self._prev_gray = gray
        self._prev_kp = kp
        self._prev_des = des
        return homography, valid, scene_cut


class TacticalMapRenderer:
    """Renders a cartographic shaded-relief 2D Tactical Map with forward risk sector, spread bar, and telemetry sidebar."""

    def __init__(self, map_width: int = 640, map_height: int = 520) -> None:
        self.map_width = max(480, int(map_width))
        self.map_height = max(400, int(map_height))
        self._clahe = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TacticalMapRenderer":
        """Instantiate TacticalMapRenderer from centralized mission configuration."""
        cfg = config.get("mapping", {})
        w = cfg.get("tactical_map_width", 640)
        h = cfg.get("tactical_map_height", 520)
        return cls(map_width=w, map_height=h)

    def _build_shaded_cartographic_base(
        self,
        draw_w: int,
        draw_h: int,
        frame_bgr: np.ndarray | None,
        open_m: np.ndarray,
        obs_m: np.ndarray,
        elev_m: np.ndarray,
        sky_m: np.ndarray,
    ) -> np.ndarray:
        """Synthesize a military GIS shaded-relief terrain base from semantic classes and optical hillshade."""
        base = np.full((draw_h, draw_w, 3), (40, 54, 46), dtype=np.float32)
        base[open_m > 0] = (56.0, 96.0, 62.0)      # Open terrain / clearing (sage olive)
        base[obs_m > 0] = (32.0, 62.0, 40.0)       # Forest canopy / obstacle (deep pine)
        base[elev_m > 0] = (54.0, 64.0, 74.0)      # Steep ridge / mountain (highland slate)
        base[sky_m > 0] = (20.0, 25.0, 33.0)       # Above horizon (radar slate)

        if frame_bgr is not None and frame_bgr.ndim == 3:
            small_src = cv2.resize(frame_bgr, (draw_w, draw_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small_src, cv2.COLOR_BGR2GRAY)
            eq = self._clahe.apply(gray)
            gx = cv2.Sobel(eq, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(eq, cv2.CV_32F, 0, 1, ksize=3)
            # Northwest directional hillshade + normalized optical luminance relief
            hillshade = np.clip(0.5 + (-0.65 * gx - 0.65 * gy) / 620.0, 0.25, 0.85)
            lum_norm = eq.astype(np.float32) / 255.0
            relief_gain = np.clip(0.62 + 0.44 * lum_norm + 0.34 * (hillshade - 0.5), 0.48, 1.32)
            relief_gain[sky_m > 0] = 0.85
            shaded = np.clip(base * relief_gain[:, :, None], 0, 255).astype(np.uint8)

            # Subtle topographic isoline contours from smoothed luminance
            smooth_lum = cv2.GaussianBlur(eq, (9, 9), 0)
            quant = (smooth_lum // 36).astype(np.uint8)
            iso_edges = cv2.Canny(quant * 36, 18, 45)
            iso_mask = (iso_edges > 0) & (sky_m == 0)
            if np.any(iso_mask):
                shaded[iso_mask] = np.clip(shaded[iso_mask].astype(np.int16) + 16, 0, 255).astype(np.uint8)
            return shaded

        return base.astype(np.uint8)

    def render(
        self,
        frame_shape: tuple[int, int],
        terrain: TerrainMasks,
        fire_mask: np.ndarray,
        smoke_mask: np.ndarray,
        fire_centroid: tuple[float, float] | None,
        living_detections: list[LivingDetection],
        hlz: HLZResult,
        spread_risk: SpreadRiskResult | None = None,
        view_mode: ViewModeResult | None = None,
        frame_bgr: np.ndarray | None = None,
        gsd_m_per_px: float | None = None,
        yaw_deg: float = 0.0,
        uav_tel: UAVTelemetry | None = None,
    ) -> np.ndarray:
        """Render the instantaneous cartographic 2D tactical map panel as a BGR uint8 image."""
        src_h, src_w = frame_shape
        w_tot, h_tot = self.map_width, self.map_height
        is_nadir = True if view_mode is None else bool(view_mode.is_nadir)

        header_h = 36
        footer_h = 38
        sidebar_w = 186
        arena_x = 12
        arena_y = header_h + 6
        arena_w = w_tot - sidebar_w - 24
        arena_h = h_tot - header_h - footer_h - 12

        canvas = np.full((h_tot, w_tot, 3), (12, 16, 22), dtype=np.uint8)

        # Arena background with subtle engineering grid (fills margins cleanly for portrait & landscape videos)
        cv2.rectangle(canvas, (arena_x, arena_y), (arena_x + arena_w, arena_y + arena_h), (17, 23, 30), -1)
        for gx in range(arena_x + 28, arena_x + arena_w, 28):
            cv2.line(canvas, (gx, arena_y), (gx, arena_y + arena_h), (23, 31, 40), 1)
        for gy in range(arena_y + 28, arena_y + arena_h, 28):
            cv2.line(canvas, (arena_x, gy), (arena_x + arena_w, gy), (23, 31, 40), 1)

        inner_pad = 10
        avail_w = max(64, arena_w - 2 * inner_pad)
        avail_h = max(64, arena_h - 2 * inner_pad)
        scale = min(avail_w / max(src_w, 1), avail_h / max(src_h, 1))
        draw_w = max(16, int(round(src_w * scale)))
        draw_h = max(16, int(round(src_h * scale)))
        pad_x = arena_x + (arena_w - draw_w) // 2
        pad_y = arena_y + (arena_h - draw_h) // 2

        def map_pt(pt: tuple[float, float]) -> tuple[int, int]:
            return (
                int(np.clip(round(pad_x + pt[0] * scale), pad_x + 2, pad_x + draw_w - 3)),
                int(np.clip(round(pad_y + pt[1] * scale), pad_y + 2, pad_y + draw_h - 3)),
            )

        def vpt_pt(pt: tuple[float, float]) -> tuple[int, int]:
            return (
                int(np.clip(round(pt[0] * scale), 1, draw_w - 2)),
                int(np.clip(round(pt[1] * scale), 1, draw_h - 2)),
            )

        def resize_mask(mask: np.ndarray | None) -> np.ndarray:
            if mask is None or mask.size == 0:
                return np.zeros((draw_h, draw_w), dtype=np.uint8)
            return cv2.resize((mask > 0).astype(np.uint8), (draw_w, draw_h), interpolation=cv2.INTER_NEAREST)

        obs_m = resize_mask(terrain.obstacle_mask)
        elev_m = resize_mask(terrain.elevation_mask)
        open_m = resize_mask(terrain.open_area_mask)
        road_m = resize_mask(terrain.road_mask)
        water_m = resize_mask(terrain.water_mask)
        sky_m = resize_mask(terrain.sky_mask)
        smoke_m = resize_mask(smoke_mask)
        fire_m = resize_mask(fire_mask)
        burned_m = resize_mask(spread_risk.burned_mask) if (spread_risk is not None and is_nadir) else np.zeros((draw_h, draw_w), dtype=np.uint8)
        risk_m = resize_mask(spread_risk.risk_zone_mask) if (spread_risk is not None and is_nadir and spread_risk.active) else np.zeros((draw_h, draw_w), dtype=np.uint8)

        # 1. Shaded Cartographic Relief Base
        viewport = self._build_shaded_cartographic_base(draw_w, draw_h, frame_bgr, open_m, obs_m, elev_m, sky_m)

        # 2. Burned / Charred Scar Layer (dark charcoal tint + subtle ash stipple)
        if np.any(burned_m > 0):
            burn_layer = viewport.copy()
            burn_layer[burned_m > 0] = (24, 24, 28)
            viewport = cv2.addWeighted(burn_layer, 0.68, viewport, 0.32, 0)
            burn_cnts, _ = cv2.findContours(burned_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(viewport, burn_cnts, -1, (75, 78, 86), 1, cv2.LINE_AA)

        # 3. Roads (cartographic casing + inner surface)
        if np.any(road_m > 0):
            road_cnts, _ = cv2.findContours(road_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(viewport, road_cnts, -1, (70, 76, 84), 2, cv2.LINE_AA)
            viewport[road_m > 0] = (156, 164, 172)

        # 4. Verified Water Bodies (bathymetric gradient + shoreline)
        if np.any(water_m > 0):
            viewport[water_m > 0] = (182, 112, 24)
            w_inner = cv2.erode(water_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            if np.any(w_inner > 0):
                viewport[w_inner > 0] = (155, 92, 18)
            water_cnts, _ = cv2.findContours(water_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(viewport, water_cnts, -1, (255, 205, 95), 2, cv2.LINE_AA)

        # 5. Optional Smoke Plume
        if np.any(smoke_m > 0):
            smk_layer = viewport.copy()
            smk_layer[smoke_m > 0] = (170, 170, 160)
            viewport = cv2.addWeighted(smk_layer, 0.26, viewport, 0.74, 0)

        # 6. Forward Risk Zone (45-degree diagonal hazard hatch + amber-crimson sector + dashed contour)
        if is_nadir and np.any(risk_m > 0):
            risk_overlay = viewport.copy()
            risk_overlay[risk_m > 0] = (18, 86, 245)
            viewport = cv2.addWeighted(risk_overlay, 0.34, viewport, 0.66, 0)

            yy, xx = np.indices((draw_h, draw_w))
            hatch = ((xx + yy) % 11 < 2) & (risk_m > 0)
            viewport[hatch] = (0, 175, 255)

            risk_cnts, _ = cv2.findContours(risk_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            draw_dashed_contours(viewport, risk_cnts, (0, 195, 255), thickness=2, dash_len=8, gap_len=5)

        # 7. Active Fire Front (thermal outer crimson + glowing yellow core)
        if np.any(fire_m > 0):
            viewport[fire_m > 0] = (18, 42, 248)
            fire_core = cv2.erode(fire_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            if np.any(fire_core > 0):
                viewport[fire_core > 0] = (75, 225, 255)
            fire_cnts, _ = cv2.findContours(fire_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(viewport, fire_cnts, -1, (0, 225, 255), 2, cv2.LINE_AA)

        # 8. Safe Zone / HLZ Circle (only in Nadir UAV mode, clipped cleanly inside viewport)
        hlz_color = (65, 235, 105)
        if is_nadir and hlz.found and hlz.center_xy is not None:
            vhx, vhy = vpt_pt(hlz.center_xy)
            vhr = max(9, int(round(hlz.radius_px * scale)))
            if hlz.risk_status == "TEHLIKELI":
                hlz_color = (45, 45, 255)
            elif hlz.risk_status == "SINIRDA":
                hlz_color = (0, 190, 255)
            hlz_fill = viewport.copy()
            cv2.circle(hlz_fill, (vhx, vhy), vhr, hlz_color, -1, cv2.LINE_AA)
            viewport = cv2.addWeighted(hlz_fill, 0.18, viewport, 0.82, 0)
            cv2.circle(viewport, (vhx, vhy), vhr, hlz_color, 2, cv2.LINE_AA)
            cv2.line(viewport, (vhx - min(vhr - 3, 12), vhy), (vhx + min(vhr - 3, 12), vhy), hlz_color, 1, cv2.LINE_AA)
            cv2.line(viewport, (vhx, vhy - min(vhr - 3, 12)), (vhx, vhy + min(vhr - 3, 12)), hlz_color, 1, cv2.LINE_AA)

        # Subtle cartographic grid lines inside viewport
        grid_step = max(42, min(draw_w, draw_h) // 4)
        for gx in range(grid_step, draw_w, grid_step):
            cv2.line(viewport, (gx, 0), (gx, draw_h), (52, 66, 62), 1)
        for gy in range(grid_step, draw_h, grid_step):
            cv2.line(viewport, (0, gy), (draw_w, gy), (52, 66, 62), 1)

        # Blit viewport onto canvas and draw crisp GIS frame & tick marks
        canvas[pad_y : pad_y + draw_h, pad_x : pad_x + draw_w] = viewport
        cv2.rectangle(canvas, (pad_x, pad_y), (pad_x + draw_w, pad_y + draw_h), (92, 132, 156), 1)

        # Corner aerospace reticle brackets on map viewport
        br = 12
        bcol = (0, 210, 255) if is_nadir else (0, 175, 255)
        for bx, by, sx_d, sy_d in (
            (pad_x, pad_y, 1, 1),
            (pad_x + draw_w, pad_y, -1, 1),
            (pad_x, pad_y + draw_h, 1, -1),
            (pad_x + draw_w, pad_y + draw_h, -1, -1),
        ):
            cv2.line(canvas, (bx, by), (bx + sx_d * br, by), bcol, 2)
            cv2.line(canvas, (bx, by), (bx, by + sy_d * br), bcol, 2)

        # Border tick marks
        for tx in range(pad_x + grid_step, pad_x + draw_w - 8, grid_step):
            cv2.line(canvas, (tx, pad_y), (tx, pad_y - 4), (110, 145, 165), 1)
            cv2.line(canvas, (tx, pad_y + draw_h), (tx, pad_y + draw_h + 4), (110, 145, 165), 1)
        for ty in range(pad_y + grid_step, pad_y + draw_h - 8, grid_step):
            cv2.line(canvas, (pad_x, ty), (pad_x - 4, ty), (110, 145, 165), 1)
            cv2.line(canvas, (pad_x + draw_w, ty), (pad_x + draw_w + 4, ty), (110, 145, 165), 1)

        # 9. Stabilized Burned->Unburned Spread Indicator Vector & Forward Risk Tag (Nadir Only)
        if (
            is_nadir
            and spread_risk is not None
            and spread_risk.active
            and spread_risk.origin_xy is not None
            and spread_risk.target_xy is not None
        ):
            p_orig = map_pt(spread_risk.origin_xy)
            p_targ = map_pt(spread_risk.target_xy)
            cv2.circle(canvas, p_orig, 5, (30, 34, 40), -1, cv2.LINE_AA)
            cv2.circle(canvas, p_orig, 5, (180, 190, 200), 1, cv2.LINE_AA)
            cv2.arrowedLine(canvas, p_orig, p_targ, (10, 15, 22), 5, cv2.LINE_AA, tipLength=0.24)
            cv2.arrowedLine(canvas, p_orig, p_targ, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.24)

            az_txt = f"YAYILIM: {spread_risk.compass}"
            if spread_risk.azimuth_deg is not None:
                az_txt += f" ({spread_risk.azimuth_deg:.0f}deg)"
            pill_w = len(az_txt) * 6 + 8
            ux_v, uy_v = spread_risk.unit_vector_xy if spread_risk.unit_vector_xy is not None else (0.0, -1.0)
            anchor_x = p_targ[0] + (8 if ux_v >= 0.0 else -(pill_w + 8))
            anchor_y = p_targ[1] + (15 if uy_v >= 0.25 else (-8 if uy_v <= -0.25 else -10))
            lx = int(np.clip(anchor_x, pad_x + 6, max(pad_x + 6, pad_x + draw_w - pill_w - 4)))
            ly = int(np.clip(anchor_y, pad_y + 16, pad_y + draw_h - 8))
            cv2.rectangle(canvas, (lx - 3, ly - 11), (lx + pill_w, ly + 4), (12, 18, 26), -1)
            cv2.rectangle(canvas, (lx - 3, ly - 11), (lx + pill_w, ly + 4), (0, 190, 230), 1)
            cv2.putText(canvas, az_txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 235, 255), 1, cv2.LINE_AA)

        # 10. Fire Core Marker
        if fire_centroid is not None:
            fc = map_pt(fire_centroid)
            cv2.circle(canvas, fc, 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, fc, 9, (0, 65, 255), 2, cv2.LINE_AA)

        # 11. Water Source Markers ("SU")
        for idx, ws in enumerate(terrain.water_sources[:3]):
            wp = map_pt(ws.centroid_xy)
            cv2.circle(canvas, wp, 8, (14, 24, 38), -1, cv2.LINE_AA)
            cv2.circle(canvas, wp, 8, (255, 205, 95), 2, cv2.LINE_AA)
            cv2.putText(canvas, "S", (wp[0] - 4, wp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 230, 145), 1, cv2.LINE_AA)
            if idx == 0 and ws.area_m2 is not None:
                lbl = f"SU {ws.area_m2:.0f}m2"
                cv2.putText(
                    canvas,
                    lbl,
                    (min(wp[0] + 10, max(pad_x + 4, pad_x + draw_w - 72)), max(pad_y + 14, wp[1] + 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 225, 135),
                    1,
                    cv2.LINE_AA,
                )

        # 12. Safe Zone (HLZ) Emblem & Label (Nadir Only)
        if is_nadir and hlz.found and hlz.center_xy is not None:
            hc = map_pt(hlz.center_xy)
            hr = max(9, int(round(hlz.radius_px * scale)))
            cv2.circle(canvas, hc, 9, (14, 20, 26), -1, cv2.LINE_AA)
            cv2.circle(canvas, hc, 9, hlz_color, 1, cv2.LINE_AA)
            cv2.putText(canvas, "H", (hc[0] - 5, hc[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hlz_color, 2, cv2.LINE_AA)
            rad_txt = f"{hlz.radius_m:.0f}m" if hlz.radius_m is not None else f"{hlz.radius_px:.0f}px"
            lbl = f"GUVENLI ({rad_txt})" if hlz.risk_status == "GUVENLI" else f"HLZ:{hlz.risk_status}"
            tx = int(np.clip(hc[0] - 42, pad_x + 4, max(pad_x + 4, pad_x + draw_w - 108)))
            off_r = max(hr, 11)
            ty = hc[1] + off_r + 13 if (hc[1] + off_r + 13 <= pad_y + draw_h - 5) else max(pad_y + 14, hc[1] - off_r - 6)
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.35, hlz_color, 1, cv2.LINE_AA)

        # 13. Living Target Pins
        group_colors = {
            "person": (255, 95, 255),
            "animal": (0, 225, 255),
            "vehicle": (255, 205, 85),
        }
        for det in living_detections:
            dp = map_pt(det.center_xy)
            col = (35, 35, 255) if det.in_danger_zone else group_colors.get(det.class_group, (220, 220, 220))
            if det.in_danger_zone:
                cv2.circle(canvas, dp, 8, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(canvas, dp, 4, col, -1, cv2.LINE_AA)
            short_tag = {"person": "I", "animal": "H", "vehicle": "A"}.get(det.class_group, "?")
            cv2.putText(canvas, short_tag, (dp[0] + 5, dp[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)

        # 14. Oblique View Gating Notice Banner inside Map Arena
        if not is_nadir:
            ban_y1, ban_y2 = arena_y + 8, arena_y + 32
            ban_overlay = canvas.copy()
            cv2.rectangle(ban_overlay, (arena_x + 10, ban_y1), (arena_x + arena_w - 10, ban_y2), (16, 26, 38), -1)
            canvas = cv2.addWeighted(ban_overlay, 0.85, canvas, 0.15, 0)
            cv2.rectangle(canvas, (arena_x + 10, ban_y1), (arena_x + arena_w - 10, ban_y2), (0, 175, 255), 1)
            cv2.putText(
                canvas,
                "EGIK GORUNTU: YAYILIM VE GUVENLI BOLGE DEVRE DISI",
                (arena_x + 20, ban_y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (90, 205, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(canvas, (arena_x, arena_y), (arena_x + arena_w, arena_y + arena_h), (48, 68, 86), 1)

        # 15. Right-Side Tactical Readout Column (eliminates empty space & provides instant situational awareness)
        sx = arena_x + arena_w + 10
        sw = w_tot - sx - 10
        cv2.rectangle(canvas, (sx, arena_y), (sx + sw, arena_y + arena_h), (16, 22, 30), -1)
        cv2.rectangle(canvas, (sx, arena_y), (sx + sw, arena_y + arena_h), (48, 68, 86), 1)

        # Compass Rose + Metric Scale inside top of sidebar
        cr_x, cr_y = sx + 34, arena_y + 36
        cv2.circle(canvas, (cr_x, cr_y), 21, (12, 16, 22), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cr_x, cr_y), 21, (85, 118, 142), 1, cv2.LINE_AA)
        yaw_rad = math.radians(-yaw_deg)
        nx = int(round(cr_x + 14 * math.sin(yaw_rad)))
        ny = int(round(cr_y - 14 * math.cos(yaw_rad)))
        cv2.arrowedLine(canvas, (cr_x, cr_y + 6), (nx, ny), (0, 220, 255), 2, cv2.LINE_AA, tipLength=0.38)
        cv2.putText(canvas, "K", (cr_x - 4, cr_y - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA)

        # Metric Scale Bar next to compass
        sb_x1, sb_y = sx + 72, arena_y + 44
        sb_px = min(84, sw - 84)
        cv2.line(canvas, (sb_x1, sb_y), (sb_x1 + sb_px, sb_y), (220, 235, 245), 2)
        cv2.line(canvas, (sb_x1, sb_y - 4), (sb_x1, sb_y + 4), (220, 235, 245), 1)
        cv2.line(canvas, (sb_x1 + sb_px, sb_y - 4), (sb_x1 + sb_px, sb_y + 4), (220, 235, 245), 1)
        if gsd_m_per_px is not None and gsd_m_per_px > 0:
            sb_m = (sb_px / max(scale, 1e-6)) * gsd_m_per_px
            sb_lbl = f"OLCEK: {sb_m:.0f} m"
        else:
            sb_lbl = f"OLCEK: {int(sb_px / max(scale, 1e-6))} px"
        cv2.putText(canvas, sb_lbl, (sb_x1, sb_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (195, 215, 230), 1, cv2.LINE_AA)
        if gsd_m_per_px is not None and gsd_m_per_px > 0:
            cv2.putText(canvas, f"GSD: {gsd_m_per_px*100:.1f} cm/px", (sb_x1, sb_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (145, 168, 188), 1, cv2.LINE_AA)

        # Structured Readout Rows in Sidebar
        total_src_px = float(max(src_h * src_w, 1))
        fire_pct = float(np.count_nonzero(fire_mask > 0)) / total_src_px * 100.0
        burn_pct = spread_risk.burned_area_pct if (spread_risk is not None and is_nadir) else 0.0
        if not is_nadir:
            spread_val = "PASIF (EGIK)"
            spread_col = (130, 155, 175)
            risk_val = "PASIF (EGIK)"
            risk_col = (130, 155, 175)
            hlz_val = "PASIF (EGIK)"
            hlz_col = (130, 155, 175)
        else:
            if spread_risk is not None and spread_risk.active:
                az_s = f" {spread_risk.azimuth_deg:.0f}deg" if spread_risk.azimuth_deg is not None else ""
                spread_val = f"{spread_risk.compass} ({spread_risk.compass_full_tr}){az_s}"[:21]
                spread_col = (0, 230, 255)
                if spread_risk.risk_area_m2 is not None:
                    risk_val = f"{spread_risk.risk_area_m2:.0f} m2 (%{spread_risk.risk_area_pct:.1f})"
                else:
                    risk_val = f"%{spread_risk.risk_area_pct:.1f} saha"
                risk_col = (60, 165, 255)
            else:
                spread_val = "BEKLEMEDE"
                spread_col = (160, 175, 190)
                risk_val = "0 m2"
                risk_col = (160, 175, 190)

            if hlz.found:
                r_s = f" ({hlz.radius_m:.0f}m)" if hlz.radius_m is not None else ""
                hlz_val = f"{to_ascii_tr(hlz.risk_status)}{r_s}"
                hlz_col = hlz_color
            else:
                hlz_val = to_ascii_tr(hlz.risk_status)
                hlz_col = (0, 180, 255)

        if terrain.water_sources:
            ws0 = terrain.water_sources[0]
            w_val = f"{ws0.area_m2:.0f} m2 ({len(terrain.water_sources)})" if ws0.area_m2 is not None else f"{len(terrain.water_sources)} KAYNAK"
            w_col = (255, 210, 110)
        else:
            w_val = "TESPIT YOK"
            w_col = (150, 165, 180)

        mode_str = "DIKEY / KUSBAKISI" if is_nadir else "EGIK / UFUK ACISI"
        mode_col = (90, 240, 155) if is_nadir else (70, 195, 255)

        cards = [
            ("KAMERA MODU", mode_str, mode_col),
            ("ATES / YANMIS ALAN", f"%{fire_pct:.2f} / %{burn_pct:.2f}", (80, 140, 255) if fire_pct > 0 else (180, 205, 220)),
            ("YAYILIM VEKTORU", spread_val, spread_col),
            ("RISKLI BOLGE (ON)", risk_val, risk_col),
            ("GUVENLI BOLGE (HLZ)", hlz_val, hlz_col),
            ("SU IKMAL KAYNAGI", w_val, w_col),
        ]

        cy_row = arena_y + 74
        for label_txt, val_txt, v_col in cards:
            cv2.line(canvas, (sx + 8, cy_row), (sx + sw - 8, cy_row), (32, 44, 56), 1)
            cv2.putText(canvas, label_txt, (sx + 10, cy_row + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (135, 158, 180), 1, cv2.LINE_AA)
            cv2.putText(canvas, to_ascii_tr(val_txt), (sx + 10, cy_row + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.40, v_col, 1, cv2.LINE_AA)
            cy_row += 57

        # 16. Header Bar
        cv2.rectangle(canvas, (0, 0), (w_tot, header_h - 2), (10, 14, 19), -1)
        cv2.line(canvas, (0, header_h - 2), (w_tot, header_h - 2), (0, 175, 235), 1)
        title_txt = "2D KARTOGRAFIK TAKTIK HARITA"
        if uav_tel is not None:
            title_txt += f"  |  {uav_tel.lat:.4f}N {uav_tel.lon:.4f}E  |  {uav_tel.alt_m:.0f}m"
        cv2.putText(canvas, title_txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

        badge_txt = "DIKEY IHA" if is_nadir else "EGIK ACI"
        badge_bg = (20, 68, 44) if is_nadir else (22, 54, 82)
        badge_fg = (100, 245, 165) if is_nadir else (95, 205, 255)
        bx1 = w_tot - 94
        cv2.rectangle(canvas, (bx1, 7), (w_tot - 12, 27), badge_bg, -1)
        cv2.rectangle(canvas, (bx1, 7), (w_tot - 12, 27), badge_fg, 1)
        cv2.putText(canvas, badge_txt, (bx1 + 9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.37, badge_fg, 1, cv2.LINE_AA)

        # 17. Footer Legend (zero route clutter)
        fy = h_tot - footer_h
        cv2.rectangle(canvas, (0, fy), (w_tot, h_tot), (10, 14, 19), -1)
        cv2.line(canvas, (0, fy), (w_tot, fy), (45, 62, 76), 1)

        legend = [
            ((18, 42, 248), "Ates"),
            ((36, 36, 42), "Yanmis"),
            ((0, 175, 255), "Riskli Bolge"),
            ((0, 235, 255), "Yayilim"),
            ((65, 235, 105), "Guvenli (HLZ)"),
            ((182, 112, 24), "Su"),
            ((156, 164, 172), "Yol"),
            ((255, 95, 255), "Canli"),
        ]
        lx = 12
        for col, name in legend:
            cv2.rectangle(canvas, (lx, h_tot - 24), (lx + 10, h_tot - 14), col, -1)
            cv2.rectangle(canvas, (lx, h_tot - 24), (lx + 10, h_tot - 14), (170, 185, 195), 1)
            cv2.putText(canvas, name, (lx + 14, h_tot - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (205, 218, 228), 1, cv2.LINE_AA)
            lx += 16 + len(name) * 6 + 11

        return canvas


class WorldGeoMapper:
    """Persistent georeferenced 2D ENU/GPS world radar accumulating UAV path, FOV, fire, forward risk, water, and HLZ."""

    def __init__(self, map_size: int = 520, range_m: float = 320.0) -> None:
        self.map_size = max(320, int(map_size))
        self.base_range_m = max(80.0, float(range_m))
        self.range_m = self.base_range_m
        self.origin_lat: float | None = None
        self.origin_lon: float | None = None

        self.uav_track_enu: list[tuple[float, float]] = []
        self.fire_points_enu: list[tuple[float, float]] = []
        self.water_points_enu: list[tuple[float, float]] = []
        self.hlz_enu: tuple[float, float, float, str] | None = None
        self.risk_polygon_enu: list[tuple[float, float]] = []
        self.living_enu: list[tuple[float, float, str, bool]] = []
        self.fov_polygon_enu: list[tuple[float, float]] = []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "WorldGeoMapper":
        """Instantiate WorldGeoMapper from centralized mission configuration."""
        cfg = config.get("mapping", {})
        return cls(
            map_size=cfg.get("world_map_size", 520),
            range_m=cfg.get("world_map_range_m", 320.0),
        )

    def reset(self) -> None:
        """Clear accumulated persistent world map state."""
        self.origin_lat = None
        self.origin_lon = None
        self.range_m = self.base_range_m
        self.uav_track_enu.clear()
        self.fire_points_enu.clear()
        self.water_points_enu.clear()
        self.hlz_enu = None
        self.risk_polygon_enu.clear()
        self.living_enu.clear()
        self.fov_polygon_enu.clear()

    def _to_enu(self, gps: tuple[float, float]) -> tuple[float, float]:
        assert self.origin_lat is not None and self.origin_lon is not None
        return GeoReferencer.gps_to_enu(gps[0], gps[1], self.origin_lat, self.origin_lon)

    def update(
        self,
        uav_tel: UAVTelemetry,
        footprint_gps: list[tuple[float, float]],
        fire_gps: tuple[float, float] | None,
        water_sources: list[WaterSource],
        hlz: HLZResult,
        living_detections: list[LivingDetection],
        spread_risk: SpreadRiskResult | None = None,
        is_nadir: bool = True,
    ) -> np.ndarray:
        """Update persistent world state and render georeferenced 2D mission radar map."""
        if self.origin_lat is None or self.origin_lon is None:
            self.origin_lat = uav_tel.lat
            self.origin_lon = uav_tel.lon

        uav_e, uav_n = self._to_enu((uav_tel.lat, uav_tel.lon))
        if not self.uav_track_enu or math.hypot(uav_e - self.uav_track_enu[-1][0], uav_n - self.uav_track_enu[-1][1]) >= 1.5:
            self.uav_track_enu.append((uav_e, uav_n))
            if len(self.uav_track_enu) > 600:
                self.uav_track_enu = self.uav_track_enu[-600:]

        self.fov_polygon_enu = [self._to_enu(g) for g in footprint_gps]

        if fire_gps is not None:
            fe, fn = self._to_enu(fire_gps)
            if not self.fire_points_enu or math.hypot(fe - self.fire_points_enu[-1][0], fn - self.fire_points_enu[-1][1]) >= 3.0:
                self.fire_points_enu.append((fe, fn))
                if len(self.fire_points_enu) > 400:
                    self.fire_points_enu = self.fire_points_enu[-400:]

        for ws in water_sources[:3]:
            if ws.gps is not None:
                we, wn = self._to_enu(ws.gps)
                if not any(math.hypot(we - px, wn - py) < 18.0 for px, py in self.water_points_enu):
                    self.water_points_enu.append((we, wn))
                    if len(self.water_points_enu) > 60:
                        self.water_points_enu = self.water_points_enu[-60:]

        if is_nadir and hlz.found and hlz.gps is not None:
            he, hn = self._to_enu(hlz.gps)
            self.hlz_enu = (he, hn, float(hlz.radius_m or 10.0), hlz.risk_status)
        elif not is_nadir:
            self.hlz_enu = None

        if is_nadir and spread_risk is not None and spread_risk.active and len(spread_risk.risk_polygon_gps) >= 3:
            self.risk_polygon_enu = [self._to_enu(g) for g in spread_risk.risk_polygon_gps]
        else:
            self.risk_polygon_enu = []

        self.living_enu = []
        for det in living_detections:
            if det.gps is not None:
                le, ln = self._to_enu(det.gps)
                self.living_enu.append((le, ln, det.class_group, det.in_danger_zone))

        max_abs = max(abs(uav_e), abs(uav_n), 40.0)
        if max_abs > self.range_m * 0.42:
            self.range_m = max(self.base_range_m, max_abs * 2.5)

        return self._render_canvas(uav_e, uav_n, uav_tel, is_nadir)

    def _render_canvas(self, uav_e: float, uav_n: float, uav_tel: UAVTelemetry, is_nadir: bool) -> np.ndarray:
        size = self.map_size
        header_h = 36
        footer_h = 36
        plot_size = size - header_h - footer_h - 8
        ox = (size - plot_size) // 2
        oy = header_h + 4

        canvas = np.full((size, size, 3), (12, 16, 22), dtype=np.uint8)
        cx_map = ox + plot_size // 2
        cy_map = oy + plot_size // 2
        px_per_m = plot_size / max(self.range_m, 1.0)

        def enu_to_px(e: float, n: float) -> tuple[int, int]:
            px = int(round(cx_map + e * px_per_m))
            py = int(round(cy_map - n * px_per_m))
            return (
                int(np.clip(px, ox + 3, ox + plot_size - 4)),
                int(np.clip(py, oy + 3, oy + plot_size - 4)),
            )

        # Radar background & metric grid
        cv2.rectangle(canvas, (ox, oy), (ox + plot_size, oy + plot_size), (18, 24, 31), -1)
        grid_m = 50.0 if self.range_m <= 400.0 else 100.0
        half_m = self.range_m * 0.5
        step_k = int(half_m // grid_m)
        for k in range(-step_k, step_k + 1):
            offset_px = int(round(k * grid_m * px_per_m))
            col = (52, 70, 84) if k == 0 else (28, 38, 46)
            cv2.line(canvas, (cx_map + offset_px, oy), (cx_map + offset_px, oy + plot_size), col, 1)
            cv2.line(canvas, (ox, cy_map + offset_px), (ox + plot_size, cy_map + offset_px), col, 1)

        for ring_m in (50.0, 100.0, 150.0):
            rr = int(round(ring_m * px_per_m))
            if 20 < rr < plot_size // 2 - 4:
                cv2.circle(canvas, (cx_map, cy_map), rr, (42, 58, 70), 1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    f"{int(ring_m)}m",
                    (cx_map + 4, cy_map - rr + 11),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (95, 125, 145),
                    1,
                    cv2.LINE_AA,
                )

        # Cardinal labels
        cv2.putText(canvas, "K", (cx_map - 4, oy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 210, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "G", (cx_map - 4, oy + plot_size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 150, 170), 1, cv2.LINE_AA)
        cv2.putText(canvas, "B", (ox + 6, cy_map + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 150, 170), 1, cv2.LINE_AA)
        cv2.putText(canvas, "D", (ox + plot_size - 14, cy_map + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 150, 170), 1, cv2.LINE_AA)

        # Ground FOV Footprint Polygon
        if len(self.fov_polygon_enu) >= 3:
            fov_pts = np.array([enu_to_px(e, n) for e, n in self.fov_polygon_enu], dtype=np.int32).reshape(-1, 1, 2)
            fov_overlay = canvas.copy()
            cv2.fillPoly(fov_overlay, [fov_pts], (42, 82, 108))
            canvas = cv2.addWeighted(fov_overlay, 0.24, canvas, 0.76, 0)
            cv2.polylines(canvas, [fov_pts], True, (0, 195, 240), 1, cv2.LINE_AA)

        # Georeferenced Forward Risk Sector Polygon (Nadir Only)
        if len(self.risk_polygon_enu) >= 3:
            r_pts = np.array([enu_to_px(e, n) for e, n in self.risk_polygon_enu], dtype=np.int32).reshape(-1, 1, 2)
            r_overlay = canvas.copy()
            cv2.fillPoly(r_overlay, [r_pts], (18, 90, 245))
            canvas = cv2.addWeighted(r_overlay, 0.34, canvas, 0.66, 0)
            draw_dashed_contours(canvas, [r_pts], (0, 190, 255), thickness=2, dash_len=7, gap_len=5)

        # Accumulated Water Resupply Locations
        for we, wn in self.water_points_enu:
            wp = enu_to_px(we, wn)
            cv2.circle(canvas, wp, 8, (185, 115, 25), -1, cv2.LINE_AA)
            cv2.circle(canvas, wp, 9, (255, 210, 110), 1, cv2.LINE_AA)
            cv2.putText(canvas, "S", (wp[0] - 4, wp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 240, 200), 1, cv2.LINE_AA)

        # Accumulated Fire Trail
        for idx, (fe, fn) in enumerate(self.fire_points_enu):
            fp = enu_to_px(fe, fn)
            is_last = idx == len(self.fire_points_enu) - 1
            cv2.circle(canvas, fp, 7 if is_last else 4, (20, 48, 255), -1, cv2.LINE_AA)
            if is_last:
                cv2.circle(canvas, fp, 12, (0, 205, 255), 1, cv2.LINE_AA)

        # Safe Zone / HLZ in World Coordinates
        if self.hlz_enu is not None:
            he, hn, rad_m, status = self.hlz_enu
            hp = enu_to_px(he, hn)
            hr = max(8, int(round(rad_m * px_per_m)))
            hcol = (40, 40, 255) if status == "TEHLIKELI" else ((0, 185, 255) if status == "SINIRDA" else (65, 235, 105))
            cv2.circle(canvas, hp, hr, hcol, 2, cv2.LINE_AA)
            cv2.putText(canvas, "H", (hp[0] - 5, hp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, hcol, 2, cv2.LINE_AA)

        # Living / Vehicle Markers
        for le, ln, _, in_danger in self.living_enu:
            lp = enu_to_px(le, ln)
            col = (30, 30, 255) if in_danger else (255, 95, 255)
            cv2.circle(canvas, lp, 4, col, -1, cv2.LINE_AA)

        # UAV Flight Path & Heading Icon
        if len(self.uav_track_enu) >= 2:
            tpts = np.array([enu_to_px(e, n) for e, n in self.uav_track_enu], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [tpts], False, (0, 220, 255), 2, cv2.LINE_AA)

        ux, uy = enu_to_px(uav_e, uav_n)
        yaw_rad = math.radians(uav_tel.yaw_deg)
        nose = (int(round(ux + 11 * math.sin(yaw_rad))), int(round(uy - 11 * math.cos(yaw_rad))))
        left_w = (int(round(ux + 8 * math.sin(yaw_rad - 2.35))), int(round(uy - 8 * math.cos(yaw_rad - 2.35))))
        right_w = (int(round(ux + 8 * math.sin(yaw_rad + 2.35))), int(round(uy - 8 * math.cos(yaw_rad + 2.35))))
        tri = np.array([nose, left_w, right_w], dtype=np.int32)
        cv2.fillPoly(canvas, [tri], (0, 255, 255))
        cv2.polylines(canvas, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (ox, oy), (ox + plot_size, oy + plot_size), (75, 105, 128), 1)

        # Header
        cv2.rectangle(canvas, (0, 0), (size, header_h - 2), (10, 14, 19), -1)
        cv2.line(canvas, (0, header_h - 2), (size, header_h - 2), (0, 175, 235), 1)
        mode_tag = "DIKEY" if is_nadir else "EGIK"
        cv2.putText(
            canvas,
            f"GPS DUNYA RADARI (+/-{self.range_m*0.5:.0f}m) | IHA {uav_tel.alt_m:.0f}m [{mode_tag}]",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

        # Footer
        fy = size - footer_h
        cv2.rectangle(canvas, (0, fy), (size, size), (10, 14, 19), -1)
        cv2.line(canvas, (0, fy), (size, fy), (45, 62, 76), 1)
        cv2.putText(
            canvas,
            f"Merkez: {self.origin_lat:.5f}N, {self.origin_lon:.5f}E | Su:{len(self.water_points_enu)} | Yangin:{len(self.fire_points_enu)}",
            (10, size - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            (195, 215, 230),
            1,
            cv2.LINE_AA,
        )
        return canvas


class VisualMosaicMapper:
    """Homography-accumulated local 2D orthophoto mosaic with active-region auto-cropping and tactical overlays."""

    def __init__(
        self,
        canvas_size: int = 832,
        frame_scale: float = 0.50,
        output_width: int = 640,
        output_height: int = 520,
    ) -> None:
        self.canvas_size = max(384, int(canvas_size))
        self.frame_scale = float(frame_scale)
        self.output_width = max(384, int(output_width))
        self.output_height = max(320, int(output_height))
        self.canvas = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
        self.fire_canvas = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.water_canvas = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.risk_canvas = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self._h_frame_to_canvas: np.ndarray | None = None
        self._initialized = False
        self._stitched_count = 0

    def reset(self) -> None:
        """Clear accumulated mosaic buffers."""
        self.canvas[:] = 0
        self.fire_canvas[:] = 0
        self.water_canvas[:] = 0
        self.risk_canvas[:] = 0
        self._h_frame_to_canvas = None
        self._initialized = False
        self._stitched_count = 0

    def update(
        self,
        frame_bgr: np.ndarray,
        step_homography_prev_to_curr: np.ndarray | None = None,
        fire_mask: np.ndarray | None = None,
        water_mask: np.ndarray | None = None,
        risk_zone_mask: np.ndarray | None = None,
        scene_cut: bool = False,
    ) -> np.ndarray:
        """Warp frame and tactical masks onto local mosaic, then auto-crop active coverage into a clean map panel."""
        if scene_cut:
            self.reset()

        h, w = frame_bgr.shape[:2]
        if not self._initialized or self._h_frame_to_canvas is None:
            s = min(self.frame_scale, (self.canvas_size * 0.56) / max(w, h, 1))
            tx = 0.5 * (self.canvas_size - w * s)
            ty = 0.5 * (self.canvas_size - h * s)
            self._h_frame_to_canvas = np.array(
                [[s, 0.0, tx], [0.0, s, ty], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            self._initialized = True
        elif step_homography_prev_to_curr is not None:
            try:
                h_curr_to_prev = np.linalg.inv(step_homography_prev_to_curr)
                cand = self._h_frame_to_canvas @ h_curr_to_prev
                if abs(cand[2, 2]) > 1e-8:
                    cand /= cand[2, 2]
                det = float(np.linalg.det(cand[:2, :2]))
                center_pt = cand @ np.array([w * 0.5, h * 0.5, 1.0], dtype=np.float64)
                cx_c = float(center_pt[0] / max(center_pt[2], 1e-6))
                cy_c = float(center_pt[1] / max(center_pt[2], 1e-6))
                in_bounds = (45.0 < cx_c < self.canvas_size - 45.0) and (45.0 < cy_c < self.canvas_size - 45.0)
                if np.all(np.isfinite(cand)) and 0.04 < det < 3.5 and in_bounds:
                    self._h_frame_to_canvas = cand
                else:
                    self.reset()
                    return self.update(frame_bgr, None, fire_mask, water_mask, risk_zone_mask, scene_cut=False)
            except np.linalg.LinAlgError:
                pass

        warped = cv2.warpPerspective(
            frame_bgr,
            self._h_frame_to_canvas,
            (self.canvas_size, self.canvas_size),
            flags=cv2.INTER_LINEAR,
        )
        valid = np.any(warped > 0, axis=2)
        existing = np.any(self.canvas > 0, axis=2)
        overlap = valid & existing
        only_new = valid & (~existing)
        self.canvas[only_new] = warped[only_new]
        if np.any(overlap):
            self.canvas[overlap] = (0.32 * warped[overlap] + 0.68 * self.canvas[overlap]).astype(np.uint8)

        if fire_mask is not None and np.any(fire_mask > 0):
            warped_fire = cv2.warpPerspective(
                (fire_mask > 0).astype(np.uint8),
                self._h_frame_to_canvas,
                (self.canvas_size, self.canvas_size),
                flags=cv2.INTER_NEAREST,
            )
            self.fire_canvas = cv2.bitwise_or(self.fire_canvas, warped_fire)

        if water_mask is not None and np.any(water_mask > 0):
            warped_water = cv2.warpPerspective(
                (water_mask > 0).astype(np.uint8),
                self._h_frame_to_canvas,
                (self.canvas_size, self.canvas_size),
                flags=cv2.INTER_NEAREST,
            )
            self.water_canvas = cv2.bitwise_or(self.water_canvas, warped_water)

        if risk_zone_mask is not None and np.any(risk_zone_mask > 0):
            self.risk_canvas = cv2.warpPerspective(
                (risk_zone_mask > 0).astype(np.uint8),
                self._h_frame_to_canvas,
                (self.canvas_size, self.canvas_size),
                flags=cv2.INTER_NEAREST,
            )
        else:
            self.risk_canvas[:] = 0

        self._stitched_count += 1
        vis_full = self.canvas.copy()

        if np.any(self.water_canvas > 0):
            w_layer = vis_full.copy()
            w_layer[self.water_canvas > 0] = (195, 120, 28)
            vis_full = cv2.addWeighted(w_layer, 0.48, vis_full, 0.52, 0)

        if np.any(self.risk_canvas > 0):
            r_layer = vis_full.copy()
            r_layer[self.risk_canvas > 0] = (18, 88, 245)
            vis_full = cv2.addWeighted(r_layer, 0.35, vis_full, 0.65, 0)

        if np.any(self.fire_canvas > 0):
            f_layer = vis_full.copy()
            f_layer[self.fire_canvas > 0] = (10, 50, 255)
            vis_full = cv2.addWeighted(f_layer, 0.60, vis_full, 0.40, 0)

        # Draw current camera frame footprint outline on mosaic
        corners = np.float32([[[0, 0]], [[w - 1, 0]], [[w - 1, h - 1]], [[0, h - 1]]])
        warped_corners = cv2.perspectiveTransform(corners, self._h_frame_to_canvas).astype(np.int32)
        cv2.polylines(vis_full, [warped_corners], True, (0, 225, 255), 2, cv2.LINE_AA)

        # Auto-crop tight bounding box of valid mosaic pixels so there is no huge black void
        active_mask = np.any(self.canvas > 0, axis=2)
        ys, xs = np.where(active_mask)
        if len(xs) > 10:
            margin = 18
            x1 = max(0, int(xs.min()) - margin)
            y1 = max(0, int(ys.min()) - margin)
            x2 = min(self.canvas_size, int(xs.max()) + margin)
            y2 = min(self.canvas_size, int(ys.max()) + margin)
            cropped = vis_full[y1:y2, x1:x2]
            cropped_mask = active_mask[y1:y2, x1:x2]
        else:
            cropped = vis_full
            cropped_mask = active_mask

        # Replace raw black background outside rotated mosaic footprint with clean dark cartographic slate
        bg_crop = cropped.copy()
        bg_crop[~cropped_mask] = (18, 24, 31)

        out_w, out_h = self.output_width, self.output_height
        header_h = 36
        footer_h = 34
        avail_w = out_w - 24
        avail_h = out_h - header_h - footer_h - 12

        panel = np.full((out_h, out_w, 3), (12, 16, 22), dtype=np.uint8)
        cv2.rectangle(panel, (12, header_h + 6), (12 + avail_w, header_h + 6 + avail_h), (18, 24, 31), -1)
        for gx in range(12 + 32, 12 + avail_w, 32):
            cv2.line(panel, (gx, header_h + 6), (gx, header_h + 6 + avail_h), (24, 32, 41), 1)
        for gy in range(header_h + 6 + 32, header_h + 6 + avail_h, 32):
            cv2.line(panel, (12, gy), (12 + avail_w, gy), (24, 32, 41), 1)

        ch, cw = bg_crop.shape[:2]
        sc = min(avail_w / max(cw, 1), avail_h / max(ch, 1))
        dw = max(16, int(round(cw * sc)))
        dh = max(16, int(round(ch * sc)))
        resized = cv2.resize(bg_crop, (dw, dh), interpolation=cv2.INTER_LINEAR)
        px = 12 + (avail_w - dw) // 2
        py = header_h + 6 + (avail_h - dh) // 2
        panel[py : py + dh, px : px + dw] = resized
        cv2.rectangle(panel, (px, py), (px + dw, py + dh), (82, 118, 142), 1)

        # Header & Footer
        cv2.rectangle(panel, (0, 0), (out_w, header_h - 2), (10, 14, 19), -1)
        cv2.line(panel, (0, header_h - 2), (out_w, header_h - 2), (0, 175, 235), 1)
        cv2.putText(
            panel,
            f"HOMOGRAFI ORTOFOTO MOZAIK | Birlestirilen Kare: {self._stitched_count}",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

        fy = out_h - footer_h
        cv2.rectangle(panel, (0, fy), (out_w, out_h), (10, 14, 19), -1)
        cv2.line(panel, (0, fy), (out_w, fy), (45, 62, 76), 1)
        cv2.putText(
            panel,
            "Cyan Cerceve: Anlik Kamera FOV | Kirmizi: Birikimli Yangin | Turuncu: Ileri Risk Bolgesi | Mavi: Su",
            (12, out_h - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (190, 210, 225),
            1,
            cv2.LINE_AA,
        )
        return panel

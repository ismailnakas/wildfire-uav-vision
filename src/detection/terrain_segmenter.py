"""Semantic terrain segmentation using SegFormer-B0 (ADE20K) with hybrid optical/semantic water validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from src.config import resolve_device, resolve_project_path

# ADE20K tactical label keywords mapped dynamically via model.config.id2label
ROAD_KEYWORDS = {"road", "path", "dirt track", "sidewalk", "runway"}
OPEN_AREA_KEYWORDS = {"grass", "earth", "field", "sand", "land", "floor", "ground"}
OBSTACLE_KEYWORDS = {
    "tree",
    "building",
    "house",
    "rock",
    "pole",
    "fence",
    "wall",
    "skyscraper",
    "tower",
    "hovel",
    "palm",
    "plant",
    "tent",
    "bannister",
    "bridge",
    "pillar",
}
ELEVATION_KEYWORDS = {"mountain", "hill"}
# Exclude "waterfall" (113): white wildfire smoke plumes frequently trigger waterfall in ADE20K
WATER_KEYWORDS = {"water", "river", "lake", "sea", "swimming pool"}
SKY_KEYWORDS = {"sky"}
NON_AERIAL_KEYWORDS = {
    "wall",
    "ceiling",
    "windowpane",
    "table",
    "chair",
    "sofa",
    "seat",
    "lamp",
    "counter",
    "bus",
    "van",
    "cabinet",
    "curtain",
    "bed",
    "desk",
}

# Fallback ADE20K 0-indexed class IDs in case label metadata is unavailable
FALLBACK_ROAD_IDS = {6, 11, 52, 54, 91}
FALLBACK_OPEN_IDS = {3, 9, 13, 29, 46, 94}
FALLBACK_OBSTACLE_IDS = {0, 1, 4, 17, 25, 32, 34, 48, 72, 79, 84, 93, 114}
FALLBACK_ELEVATION_IDS = {16, 68}
FALLBACK_WATER_IDS = {21, 26, 60, 109, 128}
FALLBACK_SKY_IDS = {2}
FALLBACK_NON_AERIAL_IDS = {0, 5, 8, 10, 15, 18, 19, 23, 31, 33, 36, 45, 80, 102}


@dataclass
class WaterSource:
    """Detected verified water supply body for aerial/ground firefighting resupply."""

    centroid_xy: tuple[float, float]
    area_px: int
    area_pct: float
    area_m2: float | None = None
    distance_to_fire_m: float | None = None
    gps: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize water source summary for JSON reporting and UI."""
        return {
            "centroid_xy": [round(self.centroid_xy[0], 1), round(self.centroid_xy[1], 1)],
            "area_px": self.area_px,
            "area_pct": round(self.area_pct, 3),
            "area_m2": round(self.area_m2, 1) if self.area_m2 is not None else None,
            "distance_to_fire_m": round(self.distance_to_fire_m, 1) if self.distance_to_fire_m is not None else None,
            "gps": [round(self.gps[0], 6), round(self.gps[1], 6)] if self.gps is not None else None,
        }


@dataclass
class TerrainMasks:
    """Binary uint8 (0/1) tactical terrain masks."""

    road_mask: np.ndarray
    open_area_mask: np.ndarray
    obstacle_mask: np.ndarray
    water_mask: np.ndarray
    sky_mask: np.ndarray | None = None
    elevation_mask: np.ndarray | None = None
    water_sources: list[WaterSource] = field(default_factory=list)
    non_aerial_ratio: float = 0.0
    updated: bool = False

    def __post_init__(self) -> None:
        if self.sky_mask is None:
            self.sky_mask = np.zeros_like(self.road_mask, dtype=np.uint8)
        if self.elevation_mask is None:
            self.elevation_mask = np.zeros_like(self.road_mask, dtype=np.uint8)

    @classmethod
    def empty(cls, height: int, width: int) -> "TerrainMasks":
        """Create empty terrain masks of the given spatial shape."""
        return cls(
            road_mask=np.zeros((height, width), dtype=np.uint8),
            open_area_mask=np.zeros((height, width), dtype=np.uint8),
            obstacle_mask=np.zeros((height, width), dtype=np.uint8),
            water_mask=np.zeros((height, width), dtype=np.uint8),
            sky_mask=np.zeros((height, width), dtype=np.uint8),
            elevation_mask=np.zeros((height, width), dtype=np.uint8),
            water_sources=[],
            non_aerial_ratio=0.0,
            updated=False,
        )


class TerrainSegmenter:
    """SegFormer-B0 ADE20K terrain segmenter with smooth probability upscaling and verified water detection."""

    def __init__(
        self,
        model_id: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        local_cache_dir: str | Path = "models/pretrained/segformer-b0-ade",
        stride: int = 10,
        half: bool = True,
        enabled: bool = True,
        temporal_ema_alpha: float = 0.45,
        water_cfg: dict[str, Any] | None = None,
        device: str | int = "auto",
    ) -> None:
        self.model_id = model_id
        self.local_cache_dir = resolve_project_path(local_cache_dir)
        self.stride = max(1, int(stride))
        self.enabled = bool(enabled)
        self.temporal_ema_alpha = float(np.clip(temporal_ema_alpha, 0.1, 1.0))
        self.device = resolve_device(device)
        self.use_half = bool(half and self.device.startswith("cuda"))

        wcfg = water_cfg or {}
        self.water_min_prob = float(wcfg.get("min_prob", 0.60))
        self.water_min_argmax_support = float(wcfg.get("min_argmax_support", 0.45))
        self.water_min_area_ratio = float(wcfg.get("min_area_ratio", 0.007))
        self.water_min_area_px = int(wcfg.get("min_area_px", 450))
        self.water_max_smoke_overlap = float(wcfg.get("max_smoke_overlap", 0.14))
        self.water_min_sat = float(wcfg.get("min_saturation", 50.0))
        self.water_min_vivid_sat = float(wcfg.get("min_vivid_saturation", 66.0))
        self.water_min_val = float(wcfg.get("min_value", 58.0))
        self.water_min_lap = float(wcfg.get("min_texture_laplacian", 4.0))
        self.water_enable_optical_rescue = bool(wcfg.get("enable_optical_rescue", True))
        self.water_optical_min_br = float(wcfg.get("optical_min_b_minus_r", 50.0))
        self.water_optical_min_sat = float(wcfg.get("optical_min_saturation", 100.0))

        self._processor: AutoImageProcessor | None = None
        self._model: SegformerForSemanticSegmentation | None = None
        self._road_ids: set[int] = set(FALLBACK_ROAD_IDS)
        self._open_ids: set[int] = set(FALLBACK_OPEN_IDS)
        self._obstacle_ids: set[int] = set(FALLBACK_OBSTACLE_IDS)
        self._elevation_ids: set[int] = set(FALLBACK_ELEVATION_IDS)
        self._water_ids: set[int] = set(FALLBACK_WATER_IDS)
        self._sky_ids: set[int] = set(FALLBACK_SKY_IDS)
        self._non_aerial_ids: set[int] = set(FALLBACK_NON_AERIAL_IDS)
        self._class_lut = np.zeros(256, dtype=np.uint8)
        self._rebuild_lut()

        self._frame_counter: int = 0
        self._cached_masks: TerrainMasks | None = None
        self._ema_probs: dict[str, np.ndarray] | None = None

        if self.enabled:
            self._load_model()

    def _load_model(self) -> None:
        """Load SegFormer-B0 from local cache if available, else HuggingFace Hub."""
        if self._model is not None:
            return
        source = str(self.local_cache_dir) if (self.local_cache_dir / "config.json").exists() else self.model_id
        self._processor = AutoImageProcessor.from_pretrained(source)
        self._model = SegformerForSemanticSegmentation.from_pretrained(source)
        self._model.eval()
        self._model.to(self.device)
        if self.use_half:
            self._model.half()

        self._build_class_id_sets()

    def _build_class_id_sets(self) -> None:
        """Derive tactical class ID groups directly from model.config.id2label."""
        assert self._model is not None
        id2label = getattr(self._model.config, "id2label", None)
        if not id2label:
            return

        road_ids: set[int] = set()
        open_ids: set[int] = set()
        obstacle_ids: set[int] = set()
        elevation_ids: set[int] = set()
        water_ids: set[int] = set()
        sky_ids: set[int] = set()
        non_aerial_ids: set[int] = set()

        for raw_id, raw_label in id2label.items():
            cid = int(raw_id)
            label = str(raw_label).lower().strip()
            tokens = {t.strip() for t in label.replace(",", "/").split("/") if t.strip()}
            tokens.add(label)

            if any(k in tokens for k in NON_AERIAL_KEYWORDS):
                non_aerial_ids.add(cid)

            if any(k in tokens for k in SKY_KEYWORDS):
                sky_ids.add(cid)
            elif any(k in tokens or any(k == tok for tok in tokens) for k in ROAD_KEYWORDS):
                road_ids.add(cid)
            elif any(k in tokens for k in WATER_KEYWORDS):
                water_ids.add(cid)
            elif any(k in tokens for k in OPEN_AREA_KEYWORDS):
                open_ids.add(cid)
            elif any(k in tokens for k in ELEVATION_KEYWORDS):
                elevation_ids.add(cid)
            elif any(k in tokens for k in OBSTACLE_KEYWORDS):
                obstacle_ids.add(cid)

        if road_ids:
            self._road_ids = road_ids
        if open_ids:
            self._open_ids = open_ids
        if obstacle_ids:
            self._obstacle_ids = obstacle_ids
        if elevation_ids:
            self._elevation_ids = elevation_ids
        if water_ids:
            self._water_ids = water_ids
        if sky_ids:
            self._sky_ids = sky_ids
        if non_aerial_ids:
            self._non_aerial_ids = non_aerial_ids
        self._rebuild_lut()

    def _rebuild_lut(self) -> None:
        """Build O(1) class lookup table: 1=road, 2=open, 3=obstacle, 4=water, 5=sky, 6=elevation."""
        lut = np.zeros(256, dtype=np.uint8)
        for cid in self._open_ids:
            if 0 <= cid < 256:
                lut[cid] = 2
        for cid in self._road_ids:
            if 0 <= cid < 256:
                lut[cid] = 1
        for cid in self._elevation_ids:
            if 0 <= cid < 256:
                lut[cid] = 6
        for cid in self._obstacle_ids:
            if 0 <= cid < 256:
                lut[cid] = 3
        for cid in self._water_ids:
            if 0 <= cid < 256:
                lut[cid] = 4
        for cid in self._sky_ids:
            if 0 <= cid < 256:
                lut[cid] = 5
        self._class_lut = lut

    @classmethod
    def from_config(cls, config: dict[str, Any], device: str | int | None = None) -> "TerrainSegmenter":
        """Instantiate TerrainSegmenter from centralized mission configuration."""
        cfg = config.get("models", {}).get("terrain", {})
        resolved_dev = device if device is not None else config.get("pipeline", {}).get("device", "auto")
        return cls(
            model_id=cfg.get("model_id", "nvidia/segformer-b0-finetuned-ade-512-512"),
            stride=cfg.get("stride", 10),
            half=cfg.get("half", True),
            enabled=cfg.get("enabled", True),
            temporal_ema_alpha=cfg.get("temporal_ema_alpha", 0.45),
            water_cfg=cfg.get("water"),
            device=resolved_dev,
        )

    def reset(self) -> None:
        """Reset stride counter, temporal EMA buffers, and cached masks between video streams."""
        self._frame_counter = 0
        self._cached_masks = None
        self._ema_probs = None

    @staticmethod
    def extract_water_sources(water_mask: np.ndarray) -> list[WaterSource]:
        """Extract connected water supply components ordered from largest to smallest."""
        if not np.any(water_mask > 0):
            return []
        h, w = water_mask.shape[:2]
        total_px = float(max(h * w, 1))
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats((water_mask > 0).astype(np.uint8), connectivity=8)
        sources: list[WaterSource] = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area <= 0:
                continue
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            sources.append(
                WaterSource(
                    centroid_xy=(cx, cy),
                    area_px=area,
                    area_pct=(area / total_px) * 100.0,
                )
            )
        sources.sort(key=lambda s: s.area_px, reverse=True)
        return sources

    def _refine_water_mask(
        self,
        frame_bgr: np.ndarray,
        water_prob_small: np.ndarray,
        water_arg_small: np.ndarray,
        sky_mask: np.ndarray,
        fire_mask: np.ndarray | None,
        smoke_veto_mask: np.ndarray | None,
    ) -> np.ndarray:
        """Fuse SegFormer water probabilities with spectral, texture, and smoke-veto checks."""
        h, w = frame_bgr.shape[:2]
        b = frame_bgr[:, :, 0].astype(np.int16)
        g = frame_bgr[:, :, 1].astype(np.int16)
        r = frame_bgr[:, :, 2].astype(np.int16)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        is_daylight = float(val.mean()) >= 95.0 and float(np.median(val)) >= 80.0 and float(r.mean() - b.mean()) < 18.0
        sky_pct = float(np.count_nonzero(sky_mask)) / float(max(h * w, 1)) * 100.0

        wprob_up = cv2.resize(water_prob_small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        warg_up = cv2.resize(water_arg_small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        sem_cand = (wprob_up >= self.water_min_prob) & (warg_up >= self.water_min_argmax_support)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        smooth_map = cv2.blur(lap, (13, 13))

        # Daylight nadir optical water rescue (recovers vivid lakes/reservoirs missed by ground-level ADE20K)
        if self.water_enable_optical_rescue and is_daylight and sky_pct < 15.0:
            opt_cand = (
                ((b - r) >= self.water_optical_min_br)
                & ((b - g) >= 12)
                & (sat >= self.water_optical_min_sat)
                & (val >= 75)
                & (val <= 235)
                & (smooth_map < 24.0)
            )
        else:
            opt_cand = np.zeros((h, w), dtype=bool)

        cand = (sem_cand | opt_cand).astype(np.uint8)
        if not np.any(cand):
            return np.zeros((h, w), dtype=np.uint8)

        if fire_mask is not None and np.any(fire_mask):
            cand[fire_mask > 0] = 0
        if np.any(sky_mask):
            cand[sky_mask > 0] = 0

        # Physical per-pixel exclusions: warm dry soil, grey bright smoke haze, dark burnt shadow
        warm_soil = (r - b > 14) & (r > g)
        grey_haze = (sat < 48) & (val > 118)
        dark_shadow = (val < self.water_min_val) & ((b - r) < 28)
        cand[warm_soil | grey_haze | dark_shadow] = 0

        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k5)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k5)

        smoke_dil = None
        frame_smoke_pct = 0.0
        if smoke_veto_mask is not None and np.any(smoke_veto_mask):
            frame_smoke_pct = float(np.count_nonzero(smoke_veto_mask)) / float(max(h * w, 1))
            k_smk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
            smoke_dil = cv2.dilate((smoke_veto_mask > 0).astype(np.uint8), k_smk)

        min_area = max(self.water_min_area_px, int(h * w * self.water_min_area_ratio))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        out = np.zeros((h, w), dtype=np.uint8)

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp = labels == lbl

            smoke_ov = float(np.count_nonzero(smoke_dil[comp])) / float(area) if smoke_dil is not None else 0.0
            if smoke_ov >= self.water_max_smoke_overlap:
                continue

            mean_sat = float(sat[comp].mean())
            mean_val = float(val[comp].mean())
            mean_br = float((b[comp] - r[comp]).mean())
            mean_gr = float((g[comp] - r[comp]).mean())
            mean_wprob = float(wprob_up[comp].mean())
            mean_lap = float(lap[comp].mean())

            if mean_val < self.water_min_val or mean_sat < self.water_min_sat:
                continue
            if mean_br < 6.0 and mean_gr < 8.0:
                continue
            # Reject soft featureless clouds / mist (low texture + low saturation)
            if mean_lap < self.water_min_lap and mean_sat < 85.0:
                continue
            if sky_pct > 55.0 and mean_sat < 85.0:
                continue
            # In heavy-smoke frames, reject moderately desaturated haze unless vivid blue/teal water
            if frame_smoke_pct > 0.20 and mean_sat < 75.0 and mean_wprob < 0.88:
                continue

            vivid_water = (mean_sat >= self.water_min_vivid_sat) and (mean_br >= 22.0 or mean_gr >= 12.0)
            semantic_water = (
                mean_wprob >= 0.76
                and mean_sat >= self.water_min_sat
                and (mean_br >= 10.0 or mean_gr >= 10.0)
                and smoke_ov < 0.10
                and sky_pct < 50.0
                and mean_lap >= self.water_min_lap
            )
            if not (vivid_water or semantic_water):
                continue
            if mean_wprob < 0.20 and not (
                self.water_enable_optical_rescue
                and is_daylight
                and sky_pct < 15.0
                and mean_br >= self.water_optical_min_br
                and mean_sat >= self.water_optical_min_sat
            ):
                continue

            out[comp] = 1

        return out

    def segment(
        self,
        frame_bgr: np.ndarray,
        enabled: bool | None = None,
        force_update: bool = False,
        fire_mask: np.ndarray | None = None,
        smoke_veto_mask: np.ndarray | None = None,
    ) -> TerrainMasks:
        """Return tactical terrain masks with smooth edges and hybrid verified water detection."""
        frame_h, frame_w = frame_bgr.shape[:2]
        is_enabled = self.enabled if enabled is None else bool(enabled)
        if not is_enabled:
            return TerrainMasks.empty(frame_h, frame_w)

        self._load_model()
        assert self._processor is not None and self._model is not None

        shape_changed = (
            self._cached_masks is None or self._cached_masks.road_mask.shape != (frame_h, frame_w)
        )
        should_run = force_update or shape_changed or (self._frame_counter % self.stride == 0)
        self._frame_counter += 1

        if not should_run and self._cached_masks is not None:
            return TerrainMasks(
                road_mask=self._cached_masks.road_mask,
                open_area_mask=self._cached_masks.open_area_mask,
                obstacle_mask=self._cached_masks.obstacle_mask,
                water_mask=self._cached_masks.water_mask,
                sky_mask=self._cached_masks.sky_mask,
                elevation_mask=self._cached_masks.elevation_mask,
                water_sources=list(self._cached_masks.water_sources),
                non_aerial_ratio=self._cached_masks.non_aerial_ratio,
                updated=False,
            )

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self._processor(images=frame_rgb, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        if self.use_half:
            pixel_values = pixel_values.half()

        with torch.inference_mode():
            outputs = self._model(pixel_values=pixel_values)
            logits = outputs.logits  # (1, 150, 128, 128)
            probs = F.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()
            seg_small = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)

        tac_small = self._class_lut[seg_small]
        non_aerial_mask_small = np.isin(seg_small, list(self._non_aerial_ids))
        non_aerial_ratio = float(np.count_nonzero(non_aerial_mask_small)) / float(max(seg_small.size, 1))
        water_id_list = [cid for cid in sorted(self._water_ids) if cid < probs.shape[0]]
        water_prob_small = probs[water_id_list].sum(axis=0) if water_id_list else np.zeros_like(tac_small, dtype=np.float32)
        water_arg_small = (tac_small == 4).astype(np.float32)

        raw_small = {
            "road": (tac_small == 1).astype(np.float32),
            "open": (tac_small == 2).astype(np.float32),
            "obstacle": (tac_small == 3).astype(np.float32),
            "elevation": (tac_small == 6).astype(np.float32),
            "sky": (tac_small == 5).astype(np.float32),
        }

        if self._ema_probs is None or self._ema_probs["road"].shape != tac_small.shape:
            self._ema_probs = raw_small
        else:
            a = self.temporal_ema_alpha
            for key in raw_small:
                self._ema_probs[key] = a * raw_small[key] + (1.0 - a) * self._ema_probs[key]

        # Bilinear upscale probability maps before thresholding -> smooth non-blocky terrain contours
        def _up_smooth(prob_map: np.ndarray, thresh: float = 0.45) -> np.ndarray:
            up = cv2.resize(prob_map.astype(np.float32), (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
            return (up >= thresh).astype(np.uint8)

        road_mask = _up_smooth(self._ema_probs["road"], 0.45)
        open_area_mask = _up_smooth(self._ema_probs["open"], 0.45)
        tree_building_mask = _up_smooth(self._ema_probs["obstacle"], 0.45)
        elevation_mask = _up_smooth(self._ema_probs["elevation"], 0.45)
        sky_mask = _up_smooth(self._ema_probs["sky"], 0.45)
        # Prevent dense white smoke plumes in nadir drone views from triggering false sky pixels
        if smoke_veto_mask is not None and np.any(smoke_veto_mask):
            sky_mask = sky_mask & (~(smoke_veto_mask > 0)).astype(np.uint8)

        water_mask = self._refine_water_mask(
            frame_bgr=frame_bgr,
            water_prob_small=water_prob_small,
            water_arg_small=water_arg_small,
            sky_mask=sky_mask,
            fire_mask=fire_mask,
            smoke_veto_mask=smoke_veto_mask,
        )

        # Mountain/hill ridges act as obstacles for helicopter landing and ground routing,
        # while elevation_mask stays distinct for tactical map relief coloring.
        obstacle_mask = (tree_building_mask > 0) | (elevation_mask > 0)
        obstacle_mask = obstacle_mask.astype(np.uint8)

        # Mutual exclusivity priority: sky > water > obstacle > road > open_area
        water_mask = water_mask & (~sky_mask & 1)
        obstacle_mask = obstacle_mask & (~sky_mask & 1) & (~water_mask & 1)
        elevation_mask = elevation_mask & (~sky_mask & 1) & (~water_mask & 1)
        road_mask = road_mask & (~sky_mask & 1) & (~water_mask & 1) & (~obstacle_mask & 1)
        open_area_mask = open_area_mask & (~sky_mask & 1) & (~water_mask & 1) & (~obstacle_mask & 1) & (~road_mask & 1)

        water_sources = self.extract_water_sources(water_mask)

        self._cached_masks = TerrainMasks(
            road_mask=road_mask,
            open_area_mask=open_area_mask,
            obstacle_mask=obstacle_mask,
            water_mask=water_mask,
            sky_mask=sky_mask,
            elevation_mask=elevation_mask,
            water_sources=water_sources,
            non_aerial_ratio=non_aerial_ratio,
            updated=True,
        )
        return self._cached_masks

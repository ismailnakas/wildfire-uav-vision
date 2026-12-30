"""Living target & vehicle detector using YOLO11s + SAHI with aerial false-positive rejection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.config import ensure_writable_cache_dirs, get_yolo_fp16_kwargs, resolve_device, resolve_project_path

ensure_writable_cache_dirs()
from sahi import AutoDetectionModel  # noqa: E402
from sahi.predict import get_sliced_prediction  # noqa: E402
from ultralytics import YOLO  # noqa: E402

GROUP_LABELS_TR: dict[str, str] = {
    "person": "İnsan",
    "animal": "Hayvan",
    "vehicle": "Araç",
}

DEFAULT_TARGET_CLASSES: dict[str, list[int]] = {
    "person": [0],
    "animal": [14, 15, 16, 17, 18, 19, 21],
    "vehicle": [2, 3, 7],
}

DEFAULT_GROUP_CONF: dict[str, float] = {
    "person": 0.52,
    "animal": 0.55,
    "vehicle": 0.45,
}

DEFAULT_MAX_AREA_RATIO: dict[str, float] = {
    "person": 0.035,
    "animal": 0.035,
    "vehicle": 0.080,
}

DEFAULT_MAX_DIM_RATIO: dict[str, float] = {
    "person": 0.22,
    "animal": 0.22,
    "vehicle": 0.32,
}

COCO_ID_TO_NAME: dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    7: "truck",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    21: "bear",
}


@dataclass
class LivingDetection:
    """Single detected living target or vehicle with tactical danger-zone status."""

    class_group: str
    label: str
    conf: float
    bbox_xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    in_danger_zone: bool = False
    gps: tuple[float, float] | None = None

    @property
    def group_tr(self) -> str:
        """Turkish tactical group label."""
        return GROUP_LABELS_TR.get(self.class_group, self.class_group)

    def as_tuple(
        self,
    ) -> tuple[str, str, float, tuple[float, float, float, float], tuple[float, float], bool]:
        """Return canonical 6-tuple (class_group, label, conf, bbox_xyxy, center_xy, in_danger_zone)."""
        return (
            self.class_group,
            self.label,
            self.conf,
            self.bbox_xyxy,
            self.center_xy,
            self.in_danger_zone,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize detection for JSON reporting and UI tables."""
        return {
            "class_group": self.class_group,
            "group_tr": self.group_tr,
            "label": self.label,
            "conf": round(self.conf, 4),
            "bbox_xyxy": [round(v, 1) for v in self.bbox_xyxy],
            "center_xy": [round(v, 1) for v in self.center_xy],
            "in_danger_zone": self.in_danger_zone,
            "gps": [round(self.gps[0], 6), round(self.gps[1], 6)] if self.gps is not None else None,
        }


@dataclass
class _TrackCandidate:
    """Internal lightweight track state for multi-frame temporal confirmation."""

    class_group: str
    center_xy: tuple[float, float]
    hits: int
    missed: int = 0


class LivingDetector:
    """High-altitude small-target detector (person/animal/vehicle) with geometric, semantic, and temporal filtering."""

    def __init__(
        self,
        weights_path: str | Path = "models/pretrained/yolo11s.pt",
        conf: float = 0.50,
        group_conf_thresholds: dict[str, float] | None = None,
        stride: int = 3,
        use_sahi: bool = True,
        slice_height: int = 512,
        slice_width: int = 512,
        overlap_ratio: float = 0.2,
        half: bool = True,
        danger_zone_dilation_px: int = 45,
        min_box_side_px: int = 10,
        max_box_area_ratio: dict[str, float] | None = None,
        max_box_dim_ratio: dict[str, float] | None = None,
        max_sky_overlap_ratio: float = 0.30,
        max_smoke_overlap_ratio: float = 0.45,
        max_fire_overlap_ratio: float = 0.45,
        min_confirm_hits: int = 2,
        device: str | int = "auto",
        target_classes: dict[str, list[int]] | None = None,
    ) -> None:
        candidate = resolve_project_path(weights_path)
        if candidate.exists():
            self.weights_path = str(candidate)
        else:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            self.weights_path = str(candidate)
        self.conf = float(conf)
        self.group_conf_thresholds = {
            **DEFAULT_GROUP_CONF,
            **({k: float(v) for k, v in group_conf_thresholds.items()} if group_conf_thresholds else {}),
        }
        self.stride = max(1, int(stride))
        self.use_sahi = bool(use_sahi)
        self.slice_height = int(slice_height)
        self.slice_width = int(slice_width)
        self.overlap_ratio = float(overlap_ratio)
        self.device = resolve_device(device)
        self.use_half = bool(half and self.device.startswith("cuda"))
        self._fp16_kwargs = get_yolo_fp16_kwargs(self.use_half)
        self.danger_zone_dilation_px = max(1, int(danger_zone_dilation_px))

        # Aerial physical & semantic false-positive rejection parameters
        self.min_box_side_px = max(4, int(min_box_side_px))
        self.max_box_area_ratio = {
            **DEFAULT_MAX_AREA_RATIO,
            **({k: float(v) for k, v in max_box_area_ratio.items()} if max_box_area_ratio else {}),
        }
        self.max_box_dim_ratio = {
            **DEFAULT_MAX_DIM_RATIO,
            **({k: float(v) for k, v in max_box_dim_ratio.items()} if max_box_dim_ratio else {}),
        }
        self.max_sky_overlap_ratio = float(max_sky_overlap_ratio)
        self.max_smoke_overlap_ratio = float(max_smoke_overlap_ratio)
        self.max_fire_overlap_ratio = float(max_fire_overlap_ratio)
        self.min_confirm_hits = max(1, int(min_confirm_hits))

        self.target_classes = target_classes or DEFAULT_TARGET_CLASSES
        self._id_to_group: dict[int, str] = {}
        for group_name, ids in self.target_classes.items():
            for cid in ids:
                self._id_to_group[int(cid)] = group_name
        self._allowed_ids: list[int] = sorted(self._id_to_group.keys())

        self._sahi_model: Any | None = None
        self._yolo_model: YOLO | None = None
        self._frame_counter: int = 0
        self._cached_detections: list[LivingDetection] = []
        self._tracks: list[_TrackCandidate] = []

        self._init_models()

    def _init_models(self) -> None:
        """Initialize the underlying YOLO11s model and SAHI wrapper."""
        self._yolo_model = YOLO(self.weights_path)
        self._yolo_model.to(self.device)
        if self.use_sahi:
            self._ensure_sahi_model()

    def _ensure_sahi_model(self) -> None:
        """Lazily initialize SAHI AutoDetectionModel sharing the device budget."""
        if self._sahi_model is None:
            self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=self.weights_path,
                confidence_threshold=self.conf,
                device=self.device,
            )

    @classmethod
    def from_config(cls, config: dict[str, Any], device: str | int | None = None) -> "LivingDetector":
        """Instantiate LivingDetector from the centralized mission configuration."""
        cfg = config.get("models", {}).get("living", {})
        resolved_dev = device if device is not None else config.get("pipeline", {}).get("device", "auto")
        overlap = float(cfg.get("overlap_height_ratio", cfg.get("overlap_ratio", 0.2)))
        return cls(
            weights_path=cfg.get("weights", "models/pretrained/yolo11s.pt"),
            conf=cfg.get("conf", 0.50),
            group_conf_thresholds=cfg.get("group_conf_thresholds"),
            stride=cfg.get("stride", 3),
            use_sahi=cfg.get("use_sahi", True),
            slice_height=cfg.get("slice_height", 512),
            slice_width=cfg.get("slice_width", 512),
            overlap_ratio=overlap,
            half=cfg.get("half", True),
            danger_zone_dilation_px=cfg.get("danger_zone_dilation_px", 45),
            min_box_side_px=cfg.get("min_box_side_px", 10),
            max_box_area_ratio=cfg.get("max_box_area_ratio"),
            max_box_dim_ratio=cfg.get("max_box_dim_ratio"),
            max_sky_overlap_ratio=cfg.get("max_sky_overlap_ratio", 0.30),
            max_smoke_overlap_ratio=cfg.get("max_smoke_overlap_ratio", 0.45),
            max_fire_overlap_ratio=cfg.get("max_fire_overlap_ratio", 0.45),
            min_confirm_hits=cfg.get("min_confirm_hits", 2),
            device=resolved_dev,
            target_classes=cfg.get("target_classes", DEFAULT_TARGET_CLASSES),
        )

    def reset(self) -> None:
        """Reset stride counter, detection cache, and temporal tracks between videos."""
        self._frame_counter = 0
        self._cached_detections = []
        self._tracks = []

    def _build_danger_mask(self, fire_mask: np.ndarray | None, dilation_px: int | None = None) -> np.ndarray | None:
        if fire_mask is None or not np.any(fire_mask):
            return None
        rad = self.danger_zone_dilation_px if dilation_px is None else max(1, int(dilation_px))
        bin_fire = (fire_mask > 0).astype(np.uint8)
        h, w = bin_fire.shape[:2]
        if max(h, w) > 512 and rad >= 16:
            sw, sh = max(16, w // 2), max(16, h // 2)
            small = cv2.resize(bin_fire, (sw, sh), interpolation=cv2.INTER_NEAREST)
            s_rad = max(1, rad // 2)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s_rad + 1, 2 * s_rad + 1))
            dil_small = cv2.dilate(small, kernel)
            return cv2.resize(dil_small, (w, h), interpolation=cv2.INTER_NEAREST)
        ksize = 2 * rad + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        return cv2.dilate(bin_fire, kernel)

    @staticmethod
    def _mask_overlap_ratio(bbox_xyxy: tuple[float, float, float, float], mask: np.ndarray | None) -> float:
        """Fraction of pixels inside bbox_xyxy that are active (>0) in mask."""
        if mask is None or not np.any(mask):
            return 0.0
        h, w = mask.shape[:2]
        x1 = int(np.clip(np.floor(bbox_xyxy[0]), 0, w - 1))
        y1 = int(np.clip(np.floor(bbox_xyxy[1]), 0, h - 1))
        x2 = int(np.clip(np.ceil(bbox_xyxy[2]), 0, w))
        y2 = int(np.clip(np.ceil(bbox_xyxy[3]), 0, h))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        roi = mask[y1:y2, x1:x2]
        return float(np.count_nonzero(roi) / max(roi.size, 1))

    @staticmethod
    def _is_in_danger(
        bbox_xyxy: tuple[float, float, float, float],
        center_xy: tuple[float, float],
        danger_mask: np.ndarray | None,
    ) -> bool:
        if danger_mask is None:
            return False
        h, w = danger_mask.shape[:2]
        cx = int(np.clip(round(center_xy[0]), 0, w - 1))
        cy = int(np.clip(round(center_xy[1]), 0, h - 1))
        if danger_mask[cy, cx] > 0:
            return True
        x1 = int(np.clip(np.floor(bbox_xyxy[0]), 0, w - 1))
        y1 = int(np.clip(np.floor(bbox_xyxy[1]), 0, h - 1))
        x2 = int(np.clip(np.ceil(bbox_xyxy[2]), 0, w))
        y2 = int(np.clip(np.ceil(bbox_xyxy[3]), 0, h))
        if x2 > x1 and y2 > y1:
            return bool(np.any(danger_mask[y1:y2, x1:x2] > 0))
        return False

    def _effective_threshold(self, class_group: str, conf_override: float | None) -> float:
        if conf_override is not None:
            return float(conf_override)
        return float(self.group_conf_thresholds.get(class_group, self.conf))

    def filter_detections(
        self,
        raw_detections: list[LivingDetection],
        frame_shape: tuple[int, int],
        conf_override: float | None = None,
        fire_mask: np.ndarray | None = None,
        smoke_mask: np.ndarray | None = None,
        sky_mask: np.ndarray | None = None,
    ) -> list[LivingDetection]:
        """Reject giant field/smoke/sky hallucinations and geometrically implausible boxes."""
        frame_h, frame_w = frame_shape
        frame_area = float(max(frame_h * frame_w, 1))
        filtered: list[LivingDetection] = []

        for det in raw_detections:
            req_conf = self._effective_threshold(det.class_group, conf_override)
            if det.conf < req_conf:
                continue

            x1, y1, x2, y2 = det.bbox_xyxy
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw < self.min_box_side_px or bh < self.min_box_side_px:
                continue

            # 1. Aerial physical size bounds (rejects giant field / helicopter hose / smoke cloud boxes)
            area_ratio = (bw * bh) / frame_area
            max_area = self.max_box_area_ratio.get(det.class_group, 0.04)
            if area_ratio > max_area:
                continue

            max_dim = self.max_box_dim_ratio.get(det.class_group, 0.25)
            if (bw / max(frame_w, 1)) > max_dim or (bh / max(frame_h, 1)) > max_dim:
                continue

            # 2. Aspect ratio sanity check
            aspect = bw / max(bh, 1e-6)
            if det.class_group == "person" and not (0.20 <= aspect <= 2.20):
                continue
            if det.class_group in {"animal", "vehicle"} and not (0.22 <= aspect <= 4.20):
                continue

            # 3. Semantic exclusion: sky, dense smoke plume, or active flame body
            if det.label != "bird" and self._mask_overlap_ratio(det.bbox_xyxy, sky_mask) >= self.max_sky_overlap_ratio:
                continue
            if self._mask_overlap_ratio(det.bbox_xyxy, smoke_mask) >= self.max_smoke_overlap_ratio:
                continue
            if self._mask_overlap_ratio(det.bbox_xyxy, fire_mask) >= self.max_fire_overlap_ratio:
                continue

            filtered.append(det)

        return filtered

    def _apply_temporal_confirmation(
        self,
        detections: list[LivingDetection],
        frame_shape: tuple[int, int],
        bypass: bool = False,
    ) -> list[LivingDetection]:
        """Confirm persistent targets across inference cycles to suppress single-frame flickers."""
        if bypass or self.min_confirm_hits <= 1:
            return detections

        match_radius = max(36.0, 0.07 * math.hypot(frame_shape[0], frame_shape[1]))
        matched_tracks: set[int] = set()
        confirmed: list[LivingDetection] = []
        new_tracks: list[_TrackCandidate] = []

        for det in detections:
            best_idx = -1
            best_dist = match_radius
            for idx, tr in enumerate(self._tracks):
                if idx in matched_tracks or tr.class_group != det.class_group:
                    continue
                dist = math.hypot(det.center_xy[0] - tr.center_xy[0], det.center_xy[1] - tr.center_xy[1])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx >= 0:
                matched_tracks.add(best_idx)
                tr = self._tracks[best_idx]
                tr.center_xy = det.center_xy
                tr.hits += 1
                tr.missed = 0
                if tr.hits >= self.min_confirm_hits:
                    confirmed.append(det)
            else:
                new_tracks.append(_TrackCandidate(class_group=det.class_group, center_xy=det.center_xy, hits=1))

        # Age unmatched tracks and prune stale ones
        surviving: list[_TrackCandidate] = []
        for idx, tr in enumerate(self._tracks):
            if idx in matched_tracks:
                surviving.append(tr)
            else:
                tr.missed += 1
                if tr.missed <= 1:
                    surviving.append(tr)
        surviving.extend(new_tracks)
        self._tracks = surviving
        return confirmed

    def _run_sahi(self, frame_bgr: np.ndarray, base_conf: float) -> list[LivingDetection]:
        self._ensure_sahi_model()
        assert self._sahi_model is not None
        self._sahi_model.confidence_threshold = base_conf

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        slice_h = min(self.slice_height, h)
        slice_w = min(self.slice_width, w)

        with torch.inference_mode():
            if self.use_half:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    sahi_result = get_sliced_prediction(
                        image=frame_rgb,
                        detection_model=self._sahi_model,
                        slice_height=slice_h,
                        slice_width=slice_w,
                        overlap_height_ratio=self.overlap_ratio,
                        overlap_width_ratio=self.overlap_ratio,
                        perform_standard_pred=False,
                        postprocess_type="NMS",
                        postprocess_match_threshold=0.45,
                        verbose=0,
                    )
            else:
                sahi_result = get_sliced_prediction(
                    image=frame_rgb,
                    detection_model=self._sahi_model,
                    slice_height=slice_h,
                    slice_width=slice_w,
                    overlap_height_ratio=self.overlap_ratio,
                    overlap_width_ratio=self.overlap_ratio,
                    perform_standard_pred=False,
                    postprocess_type="NMS",
                    postprocess_match_threshold=0.45,
                    verbose=0,
                )

        detections: list[LivingDetection] = []
        for pred in sahi_result.object_prediction_list:
            cls_id = int(pred.category.id)
            if cls_id not in self._id_to_group:
                continue
            score = float(pred.score.value)
            if score < base_conf:
                continue
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            label = COCO_ID_TO_NAME.get(cls_id, str(pred.category.name))
            detections.append(
                LivingDetection(
                    class_group=self._id_to_group[cls_id],
                    label=label,
                    conf=score,
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    center_xy=(float(cx), float(cy)),
                    in_danger_zone=False,
                )
            )
        return detections

    def _run_direct(self, frame_bgr: np.ndarray, base_conf: float) -> list[LivingDetection]:
        assert self._yolo_model is not None
        with torch.inference_mode():
            results = self._yolo_model.predict(
                source=frame_bgr,
                conf=base_conf,
                classes=self._allowed_ids,
                device=self.device,
                verbose=False,
                **self._fp16_kwargs,
            )

        detections: list[LivingDetection] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return detections

        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        cls_ids = boxes.cls.detach().cpu().numpy().astype(int)

        for box, score, cls_id in zip(xyxy_arr, confs, cls_ids):
            if cls_id not in self._id_to_group:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            detections.append(
                LivingDetection(
                    class_group=self._id_to_group[cls_id],
                    label=COCO_ID_TO_NAME.get(cls_id, str(cls_id)),
                    conf=float(score),
                    bbox_xyxy=(x1, y1, x2, y2),
                    center_xy=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                    in_danger_zone=False,
                )
            )
        return detections

    def detect(
        self,
        frame_bgr: np.ndarray,
        fire_mask: np.ndarray | None = None,
        smoke_mask: np.ndarray | None = None,
        sky_mask: np.ndarray | None = None,
        extra_danger_mask: np.ndarray | None = None,
        use_sahi: bool | None = None,
        conf_override: float | None = None,
        danger_zone_dilation_px: int | None = None,
        force_update: bool = False,
    ) -> list[LivingDetection]:
        """Detect living targets & vehicles with stride caching, false-positive filtering, and danger-zone checks."""
        frame_h, frame_w = frame_bgr.shape[:2]
        should_run = force_update or (self._frame_counter % self.stride == 0)
        self._frame_counter += 1

        if should_run:
            sahi_enabled = self.use_sahi if use_sahi is None else bool(use_sahi)
            if conf_override is not None:
                base_conf = float(conf_override)
            else:
                base_conf = min(self.conf, min(self.group_conf_thresholds.values()))

            raw = self._run_sahi(frame_bgr, base_conf) if sahi_enabled else self._run_direct(frame_bgr, base_conf)
            clean = self.filter_detections(
                raw_detections=raw,
                frame_shape=(frame_h, frame_w),
                conf_override=conf_override,
                fire_mask=fire_mask,
                smoke_mask=smoke_mask,
                sky_mask=sky_mask,
            )
            self._cached_detections = self._apply_temporal_confirmation(
                clean,
                frame_shape=(frame_h, frame_w),
                bypass=force_update,
            )

        danger_mask = self._build_danger_mask(fire_mask, dilation_px=danger_zone_dilation_px)
        if extra_danger_mask is not None and np.any(extra_danger_mask > 0):
            extra_bin = (extra_danger_mask > 0).astype(np.uint8)
            danger_mask = extra_bin if danger_mask is None else cv2.bitwise_or(danger_mask, extra_bin)
        updated: list[LivingDetection] = []
        for det in self._cached_detections:
            in_danger = self._is_in_danger(det.bbox_xyxy, det.center_xy, danger_mask)
            updated.append(
                LivingDetection(
                    class_group=det.class_group,
                    label=det.label,
                    conf=det.conf,
                    bbox_xyxy=det.bbox_xyxy,
                    center_xy=det.center_xy,
                    in_danger_zone=in_danger,
                    gps=det.gps,
                )
            )
        return updated

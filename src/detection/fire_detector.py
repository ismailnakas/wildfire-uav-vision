"""Fire and smoke instance segmentation detector wrapping YOLO11s-seg."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.config import ensure_writable_cache_dirs, get_yolo_fp16_kwargs, resolve_device, resolve_project_path

ensure_writable_cache_dirs()
from ultralytics import YOLO  # noqa: E402


@dataclass
class FireDetection:
    """Single fire or smoke detection box with confidence."""

    cls_id: int
    label: str
    conf: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass
class FireDetectionResult:
    """Structured output from FireDetector for a single frame."""

    fire_mask: np.ndarray
    smoke_mask: np.ndarray
    raw_smoke_mask: np.ndarray | None = None
    detections: list[FireDetection] = field(default_factory=list)
    fire_area_px: int = 0
    smoke_area_px: int = 0
    max_fire_conf: float = 0.0
    max_smoke_conf: float = 0.0

    def __post_init__(self) -> None:
        if self.raw_smoke_mask is None:
            self.raw_smoke_mask = self.smoke_mask


class FireDetector:
    """Wrapper around custom-trained YOLO11s-seg (fire_seg_v1.pt) with FP16 & internal smoke veto."""

    def __init__(
        self,
        weights_path: str | Path = "models/trained/fire_seg_v1.pt",
        conf: float = 0.35,
        smoke_conf: float = 0.45,
        smoke_veto_conf: float = 0.15,
        detect_smoke: bool = False,
        iou: float = 0.45,
        imgsz: int = 640,
        retina_masks: bool = True,
        half: bool = True,
        device: str | int = "auto",
        class_names: dict[int, str] | None = None,
    ) -> None:
        self.weights_path = resolve_project_path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Fire segmentation model not found: {self.weights_path}")

        self.conf = float(conf)
        self.smoke_conf = float(smoke_conf)
        self.smoke_veto_conf = float(smoke_veto_conf)
        self.detect_smoke = bool(detect_smoke)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.retina_masks = bool(retina_masks)
        self.device = resolve_device(device)
        self.use_half = bool(half and self.device.startswith("cuda"))
        self._fp16_kwargs = get_yolo_fp16_kwargs(self.use_half)
        self.class_names = class_names or {0: "fire", 1: "smoke"}

        self.model = YOLO(str(self.weights_path))
        self.model.to(self.device)

    @classmethod
    def from_config(cls, config: dict[str, Any], device: str | int | None = None) -> "FireDetector":
        """Instantiate FireDetector from the centralized mission configuration."""
        cfg = config.get("models", {}).get("fire_seg", {})
        resolved_dev = device if device is not None else config.get("pipeline", {}).get("device", "auto")
        raw_names = cfg.get("class_names", {0: "fire", 1: "smoke"})
        class_names = {int(k): str(v) for k, v in raw_names.items()}
        return cls(
            weights_path=cfg.get("weights", "models/trained/fire_seg_v1.pt"),
            conf=cfg.get("conf", 0.35),
            smoke_conf=cfg.get("smoke_conf", 0.45),
            smoke_veto_conf=cfg.get("smoke_veto_conf", 0.15),
            detect_smoke=cfg.get("detect_smoke", False),
            iou=cfg.get("iou", 0.45),
            imgsz=cfg.get("imgsz", 640),
            retina_masks=cfg.get("retina_masks", True),
            half=cfg.get("half", True),
            device=resolved_dev,
            class_names=class_names,
        )

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_override: float | None = None,
        detect_smoke_override: bool | None = None,
        imgsz_override: int | None = None,
    ) -> FireDetectionResult:
        """Run fire & smoke segmentation, always building internal raw_smoke_mask for water/false-positive veto."""
        frame_h, frame_w = frame_bgr.shape[:2]
        fire_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        smoke_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        raw_smoke_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        detections: list[FireDetection] = []
        max_fire_conf = 0.0
        max_smoke_conf = 0.0

        conf_thresh = self.conf if conf_override is None else float(conf_override)
        smoke_enabled = self.detect_smoke if detect_smoke_override is None else bool(detect_smoke_override)
        smoke_min_conf = max(conf_thresh, self.smoke_conf)
        pred_conf = min(conf_thresh, self.smoke_veto_conf)
        eff_imgsz = self.imgsz if imgsz_override is None else int(imgsz_override)

        with torch.inference_mode():
            results = self.model.predict(
                source=frame_bgr,
                conf=pred_conf,
                iou=self.iou,
                imgsz=eff_imgsz,
                classes=[0, 1],
                device=self.device,
                retina_masks=self.retina_masks,
                verbose=False,
                **self._fp16_kwargs,
            )

        if not results:
            return FireDetectionResult(fire_mask=fire_mask, smoke_mask=smoke_mask, raw_smoke_mask=raw_smoke_mask)

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return FireDetectionResult(fire_mask=fire_mask, smoke_mask=smoke_mask, raw_smoke_mask=raw_smoke_mask)

        boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)

        masks_np = None
        if result.masks is not None and result.masks.data is not None:
            masks_np = result.masks.data.detach().cpu().numpy()

        for idx, (box, score, cls_id) in enumerate(zip(boxes_xyxy, confs, classes)):
            score_f = float(score)
            if cls_id == 0 and score_f < conf_thresh:
                continue
            if cls_id == 1 and score_f < self.smoke_veto_conf:
                continue

            bin_mask: np.ndarray | None = None
            if masks_np is not None and idx < len(masks_np):
                bin_mask = (masks_np[idx] > 0.5).astype(np.uint8)
                if bin_mask.shape != (frame_h, frame_w):
                    bin_mask = cv2.resize(bin_mask, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)

            if cls_id == 0:
                label = self.class_names.get(0, "fire")
                detections.append(
                    FireDetection(
                        cls_id=0,
                        label=label,
                        conf=score_f,
                        bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    )
                )
                max_fire_conf = max(max_fire_conf, score_f)
                if bin_mask is not None:
                    fire_mask = cv2.bitwise_or(fire_mask, bin_mask)
            elif cls_id == 1:
                if bin_mask is not None:
                    raw_smoke_mask = cv2.bitwise_or(raw_smoke_mask, bin_mask)
                if smoke_enabled and score_f >= smoke_min_conf:
                    label = self.class_names.get(1, "smoke")
                    detections.append(
                        FireDetection(
                            cls_id=1,
                            label=label,
                            conf=score_f,
                            bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        )
                    )
                    max_smoke_conf = max(max_smoke_conf, score_f)
                    if bin_mask is not None:
                        smoke_mask = cv2.bitwise_or(smoke_mask, bin_mask)

        return FireDetectionResult(
            fire_mask=fire_mask,
            smoke_mask=smoke_mask,
            raw_smoke_mask=raw_smoke_mask,
            detections=detections,
            fire_area_px=int(np.count_nonzero(fire_mask)),
            smoke_area_px=int(np.count_nonzero(smoke_mask)),
            max_fire_conf=max_fire_conf,
            max_smoke_conf=max_smoke_conf,
        )

"""Convert binary PNG segmentation masks into normalized YOLO11-seg polygon annotation files."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def mask_to_yolo_polygons(
    mask: np.ndarray,
    class_id: int = 0,
    min_area_px: float = 36.0,
    approx_eps_ratio: float = 0.004,
) -> list[str]:
    """Extract normalized YOLO segmentation polygon lines from a binary uint8 mask."""
    h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return []
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines: list[str] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area_px:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.0, approx_eps_ratio * peri), True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            continue
        coords: list[str] = []
        for x, y in pts:
            nx = float(np.clip(x / float(w), 0.0, 1.0))
            ny = float(np.clip(y / float(h), 0.0, 1.0))
            coords.append(f"{nx:.6f} {ny:.6f}")
        lines.append(f"{class_id} " + " ".join(coords))
    return lines


def convert_directory(mask_dir: Path, output_dir: Path, class_id: int = 0) -> int:
    """Convert all PNG binary masks in mask_dir into YOLO polygon .txt files in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    for mask_path in sorted(mask_dir.glob("*.png")):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        lines = mask_to_yolo_polygons(mask, class_id=class_id)
        (output_dir / f"{mask_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        converted += 1
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Binary PNG masks -> YOLO11-seg polygon converter")
    parser.add_argument("--mask-dir", type=Path, required=True, help="Input directory containing binary PNG masks")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for YOLO .txt labels")
    parser.add_argument("--class-id", type=int, default=0, help="Target YOLO class ID (default: 0=fire)")
    args = parser.parse_args()

    count = convert_directory(args.mask_dir, args.output_dir, class_id=args.class_id)
    print(f"Converted {count} masks into YOLO-seg labels at: {args.output_dir}")


if __name__ == "__main__":
    main()

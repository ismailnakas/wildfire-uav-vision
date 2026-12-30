"""Detection layer modules for fire/smoke, living targets, and terrain."""

from src.detection.fire_detector import FireDetection, FireDetectionResult, FireDetector
from src.detection.living_detector import LivingDetection, LivingDetector
from src.detection.terrain_segmenter import TerrainMasks, TerrainSegmenter

__all__ = [
    "FireDetection",
    "FireDetectionResult",
    "FireDetector",
    "LivingDetection",
    "LivingDetector",
    "TerrainMasks",
    "TerrainSegmenter",
]

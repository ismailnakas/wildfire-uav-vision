"""Centralized configuration loader and runtime environment utilities."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "mission_config.yaml"


def ensure_writable_cache_dirs() -> None:
    """Ensure cache directories used by Ultralytics/HuggingFace are writable."""
    cache_root = PROJECT_ROOT / ".cache"
    yolo_dir = cache_root / "ultralytics"
    if "YOLO_CONFIG_DIR" not in os.environ:
        try:
            appdata = os.environ.get("APPDATA")
            if appdata:
                default_yolo = Path(appdata) / "Ultralytics" / "settings.json"
                # Probe readability/writability; fallback to project-local cache if blocked
                if default_yolo.exists():
                    with open(default_yolo, "r", encoding="utf-8"):
                        pass
                else:
                    default_yolo.parent.mkdir(parents=True, exist_ok=True)
            else:
                yolo_dir.mkdir(parents=True, exist_ok=True)
                os.environ["YOLO_CONFIG_DIR"] = str(yolo_dir)
        except OSError:
            yolo_dir.mkdir(parents=True, exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = str(yolo_dir)


def resolve_project_path(path_like: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def resolve_device(device_spec: str | int = "auto") -> str:
    """Resolve compute device string ('cuda:0' or 'cpu') with lazy torch import for zero-PyTorch edge compatibility."""
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        cuda_ok = False

    if isinstance(device_spec, int):
        return f"cuda:{device_spec}" if cuda_ok else "cpu"
    spec = str(device_spec).lower().strip()
    if spec == "auto":
        return "cuda:0" if cuda_ok else "cpu"
    if spec.startswith("cuda") and not cuda_ok:
        return "cpu"
    return spec


def load_mission_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the centralized YAML mission configuration."""
    path = resolve_project_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Mission configuration not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML configuration in {path}")
    return data


def apply_hardware_profile(config: dict[str, Any], profile_name: str | None) -> dict[str, Any]:
    """Return a deep-copied mission configuration tuned for the specified hardware profile."""
    cfg = copy.deepcopy(config)
    if not profile_name:
        return cfg
    profiles = cfg.get("hardware_profiles", {})
    if profile_name not in profiles:
        valid = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown hardware profile '{profile_name}'. Available profiles: {valid}")

    p = profiles[profile_name]
    cfg.setdefault("pipeline", {})["active_profile"] = profile_name
    if "max_proc_width" in p:
        cfg["pipeline"]["max_proc_width"] = int(p["max_proc_width"])
    if "fire_imgsz" in p:
        cfg.setdefault("models", {}).setdefault("fire_seg", {})["imgsz"] = int(p["fire_imgsz"])
    if "use_sahi" in p:
        cfg.setdefault("models", {}).setdefault("living", {})["use_sahi"] = bool(p["use_sahi"])
    if "living_stride" in p:
        cfg.setdefault("models", {}).setdefault("living", {})["stride"] = int(p["living_stride"])
    if "enable_living" in p:
        cfg.setdefault("models", {}).setdefault("living", {})["enabled"] = bool(p["enable_living"])

    terrain_mode = str(p.get("terrain_mode", "segformer"))
    tcfg = cfg.setdefault("models", {}).setdefault("terrain", {})
    tcfg["mode"] = terrain_mode
    if terrain_mode == "spectral_zero_vram":
        tcfg["enabled"] = False
    elif "terrain_stride" in p:
        tcfg["stride"] = int(p["terrain_stride"])

    if "enable_mosaic" in p:
        cfg.setdefault("mapping", {})["enable_mosaic"] = bool(p["enable_mosaic"])
    return cfg


def get_yolo_fp16_kwargs(use_half: bool) -> dict[str, Any]:
    """Return FP16 inference kwargs compatible with both Ultralytics >=8.4 (`quantize`) and older (`half`)."""
    if not use_half:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}

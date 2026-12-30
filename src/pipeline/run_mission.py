"""CLI runner for executing full UAV wildfire tactical analysis missions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import torch

# Ensure project root is on sys.path when invoked as `python src/pipeline/run_mission.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_mission_config, resolve_project_path  # noqa: E402
from src.pipeline.mission_engine import MissionEngine  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def find_default_video(video_dir: Path) -> Path:
    """Locate the first valid video file inside test_videos/."""
    if not video_dir.exists():
        raise FileNotFoundError(f"Video klasoru bulunamadi: {video_dir.resolve()}")
    videos = sorted(p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise FileNotFoundError(
            f"{video_dir.resolve()} icinde video bulunamadi (.mp4/.avi/.mov/.mkv/.webm)."
        )
    return videos[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="IHA Orman Yangini Taktik Gorev Motoru (CLI)",
    )
    parser.add_argument("--source", type=str, default=None, help="Video yolu (bossa test_videos/ ilk video)")
    parser.add_argument("--config", type=str, default=None, help="mission_config.yaml yolu")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=["edge_nano", "orin_nx", "gcs_workstation"],
        help="Donanim profili: edge_nano (Jetson Nano 4GB), orin_nx (Jetson Orin), gcs_workstation (Tam GCS)",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Islenecek maksimum kare sayisi")
    parser.add_argument("--conf", type=float, default=None, help="Yangin/duman guven esigi")
    parser.add_argument("--smoke", action="store_true", default=None, help="Duman tespitini ac")
    parser.add_argument("--no-smoke", action="store_true", help="Duman tespitini kapat")
    parser.add_argument("--no-sahi", action="store_true", help="SAHI dilimli tespiti kapat")
    parser.add_argument("--no-terrain", action="store_true", help="SegFormer arazi segmentasyonunu kapat")
    parser.add_argument("--force-nadir", action="store_true", help="Egik goruntulerde de yayilim ve HLZ zorla goster")
    parser.add_argument("--alt-m", type=float, default=None, help="IHA irtifasi (metre)")
    parser.add_argument("--fire-buffer", type=int, default=None, help="Yangin guvenlik tamponu (px)")
    parser.add_argument("--output-dir", type=str, default=None, help="Cikti dizini (varsayilan: runs/missions)")
    parser.add_argument("--save", action="store_true", help="Yan yana MP4 video ve JSON gorev raporu kaydet")
    parser.add_argument("--show", action="store_true", help="Canli OpenCV penceresinde goster")
    return parser.parse_args(argv)


def run_mission(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a full mission on the specified video source and optionally save video + JSON."""
    config = load_mission_config(args.config)
    default_vid_dir = resolve_project_path(config.get("pipeline", {}).get("default_video_dir", "test_videos"))
    video_path = resolve_project_path(args.source) if args.source else find_default_video(default_vid_dir)
    if not video_path.exists():
        raise FileNotFoundError(f"Video dosyasi bulunamadi: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    engine = MissionEngine(
        config=config,
        profile=args.profile,
        use_sahi=False if args.no_sahi else None,
        enable_terrain=False if args.no_terrain else None,
    )

    out_dir = resolve_project_path(args.output_dir or config.get("pipeline", {}).get("output_dir", "runs/missions"))
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_out_path: Path | None = None
    json_out_path: Path | None = None
    writer: cv2.VideoWriter | None = None

    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        video_out_path = out_dir / f"{video_path.stem}_{timestamp_tag}_tactical.mp4"
        json_out_path = out_dir / f"{video_path.stem}_{timestamp_tag}_report.json"

    print(
        f"[GOREV BASLATILDI] Kaynak: {video_path.name} | Profil: {engine.profile} | "
        f"FPS: {vid_fps:.1f} | Toplam Kare: {total_video_frames}"
    )
    frame_records: list[dict[str, Any]] = []
    all_alerts: list[str] = []
    processed = 0
    t_start = time.perf_counter()

    try:
        while True:
            if args.max_frames is not None and processed >= args.max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            smoke_override = False if args.no_smoke else (True if args.smoke else None)
            nadir_only_override = False if args.force_nadir else None
            out = engine.process_frame(
                frame_bgr=frame,
                frame_idx=processed,
                video_fps=vid_fps,
                conf_override=args.conf,
                detect_smoke_override=smoke_override,
                use_sahi_override=False if args.no_sahi else None,
                enable_terrain_override=False if args.no_terrain else None,
                nadir_only_override=nadir_only_override,
                alt_m_override=args.alt_m,
                fire_buffer_px_override=args.fire_buffer,
            )

            if args.save and video_out_path is not None:
                if writer is None:
                    ch, cw = out.combined_frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_out_path), fourcc, vid_fps, (cw, ch))
                writer.write(out.combined_frame)

            tel_dict = out.telemetry.to_dict()
            frame_records.append(tel_dict)
            for alert in out.telemetry.alerts:
                if alert not in all_alerts:
                    all_alerts.append(alert)

            if args.show:
                cv2.imshow("IHA Orman Yangini - Taktik Gorev", out.combined_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            processed += 1
            if processed % 15 == 0:
                sp = out.telemetry.spread_risk
                vm = out.telemetry.view_mode
                print(
                    f"  Kare {processed}: FPS={out.telemetry.fps:.1f} | "
                    f"Mod={vm['mode_code']} | "
                    f"Ates=%{out.telemetry.fire_area_pct:.2f} | "
                    f"Yayilim={sp['compass']} | "
                    f"Su=%{out.telemetry.water_area_pct:.2f} ({len(out.telemetry.water_sources)}) | "
                    f"HLZ={out.telemetry.hlz['risk_status']}"
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    avg_fps = processed / elapsed
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    report: dict[str, Any] = {
        "mission_timestamp": timestamp_tag,
        "source_video": str(video_path),
        "processed_frames": processed,
        "elapsed_seconds": round(elapsed, 2),
        "average_fps": round(avg_fps, 2),
        "peak_vram_mb": peak_vram_mb,
        "video_output": str(video_out_path) if video_out_path else None,
        "summary": {
            "fire_detected_frames": sum(1 for f in frame_records if f["fire_active"]),
            "nadir_view_frames": sum(1 for f in frame_records if f["view_mode"]["is_nadir"]),
            "spread_active_frames": sum(1 for f in frame_records if f["spread_risk"]["active"]),
            "max_fire_area_pct": round(max((f["fire_area_pct"] for f in frame_records), default=0.0), 3),
            "max_burned_area_pct": round(max((f["burned_area_pct"] for f in frame_records), default=0.0), 3),
            "water_detected_frames": sum(1 for f in frame_records if f["water_area_pct"] > 0.0),
            "max_water_area_pct": round(max((f["water_area_pct"] for f in frame_records), default=0.0), 3),
            "max_living_in_frame": max((f["living_counts"]["total"] for f in frame_records), default=0),
            "hlz_found_frames": sum(1 for f in frame_records if f["hlz"]["found"]),
            "unique_alerts": all_alerts,
        },
        "frames": frame_records,
    }

    if args.save and json_out_path is not None:
        with open(json_out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print(f"[KAYDEDILDI] Video : {video_out_path}")
        print(f"[KAYDEDILDI] Rapor : {json_out_path}")

    print(
        f"[GOREV TAMAMLANDI] {processed} kare {elapsed:.2f} sn ({avg_fps:.2f} FPS) | "
        f"Tepe VRAM: {peak_vram_mb:.1f} MB"
    )
    return report


def main() -> None:
    args = parse_args()
    run_mission(args)


if __name__ == "__main__":
    main()

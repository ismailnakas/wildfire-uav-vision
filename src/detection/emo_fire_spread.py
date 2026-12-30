import argparse
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def find_default_video(video_dir: Path) -> Path:
    """test_videos/ klasöründeki ilk video dosyasını otomatik bulur."""
    if not video_dir.exists():
        raise FileNotFoundError(f"Klasor bulunamadi: {video_dir.resolve()}")
    videos = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise FileNotFoundError(
            f"{video_dir.resolve()} icinde video bulunamadi. "
            "Bir IHA yangin videosu (.mp4) ekleyip tekrar dene."
        )
    return videos[0]


def get_mask_centroid(binary_mask: np.ndarray):
    """İkili (0/1) maskenin ağırlık merkezini (cx, cy) ve alanını (piksel) döndürür."""
    moments = cv2.moments(binary_mask)
    area = moments["m00"]
    if area < 50:  # Çok küçük gürültüleri yoksay
        return None, 0.0
    cx = moments["m10"] / area
    cy = moments["m01"] / area
    return (cx, cy), float(area)


def angle_to_compass(deg: float) -> str:
    """0° = Yukarı (Kuzey), 90° = Sağ (Doğu) olacak şekilde pusula yönü döndürür."""
    dirs = ["K", "KD", "D", "GD", "G", "GB", "B", "KB"]
    idx = int(((deg + 22.5) % 360) // 45)
    return dirs[idx]


class FireSpreadAnalyzer:
    """Ardışık segmentasyon maskelerinden yangın yayılım yönü ve hızını hesaplar."""

    def __init__(self, history_len: int = 15, ema_alpha: float = 0.25, min_growth_px: int = 60):
        self.mask_history = deque(maxlen=history_len)
        self.centroid_history = deque(maxlen=history_len)
        self.ema_alpha = ema_alpha
        self.min_growth_px = min_growth_px
        self.smooth_vec = np.array([0.0, 0.0], dtype=np.float32)

    def update(self, fire_mask: np.ndarray, fps: float):
        centroid, area = get_mask_centroid(fire_mask)

        if centroid is None:
            self.mask_history.clear()
            self.centroid_history.clear()
            self.smooth_vec *= 0.0
            return {
                "active": False,
                "centroid": None,
                "vector": (0.0, 0.0),
                "angle_deg": None,
                "compass": "-",
                "speed_px_s": 0.0,
                "area_px": 0.0,
                "status": "YANGIN YOK",
            }

        raw_dx, raw_dy = 0.0, 0.0
        dt = max(len(self.mask_history) / max(fps, 1.0), 1e-3)

        if len(self.mask_history) == self.mask_history.maxlen:
            prev_mask = self.mask_history[0]
            prev_centroid = self.centroid_history[0]

            # Yeni tutuşan cephe: şimdiki maskede olup N kare önce olmayan pikseller
            new_front = cv2.bitwise_and(fire_mask, cv2.bitwise_not(prev_mask))
            front_centroid, growth_area = get_mask_centroid(new_front)

            if front_centroid is not None and growth_area >= self.min_growth_px:
                raw_dx = (front_centroid[0] - prev_centroid[0]) / dt
                raw_dy = (front_centroid[1] - prev_centroid[1]) / dt
            else:
                # Belirgin yeni cephe yoksa merkez kaymasına (centroid shift) bak
                raw_dx = (centroid[0] - prev_centroid[0]) / dt
                raw_dy = (centroid[1] - prev_centroid[1]) / dt

        self.mask_history.append(fire_mask.copy())
        self.centroid_history.append(centroid)

        # EMA ile ok titreşimini yumuşat
        raw_vec = np.array([raw_dx, raw_dy], dtype=np.float32)
        self.smooth_vec = self.ema_alpha * raw_vec + (1.0 - self.ema_alpha) * self.smooth_vec

        speed = float(np.linalg.norm(self.smooth_vec))
        if speed >= 4.0:  # Anlamlı yayılım eşiği (px/sn)
            # Ekran koordinatlarında Yukarı (-Y) = 0°, Sağ (+X) = 90°
            angle_deg = (math.degrees(math.atan2(self.smooth_vec[0], -self.smooth_vec[1])) + 360.0) % 360.0
            compass = angle_to_compass(angle_deg)
            status = "YAYILIYOR"
        else:
            angle_deg = None
            compass = "-"
            status = "STABIL / LOKAL"

        return {
            "active": True,
            "centroid": centroid,
            "vector": (float(self.smooth_vec[0]), float(self.smooth_vec[1])),
            "angle_deg": angle_deg,
            "compass": compass,
            "speed_px_s": speed,
            "area_px": area,
            "status": status,
        }


def extract_class_masks(result, frame_h: int, frame_w: int):
    """YOLO segmentasyon çıktısından fire(0) ve smoke(1) ikili maskelerini üretir."""
    fire_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    smoke_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)

    if result.masks is None or result.boxes is None:
        return fire_mask, smoke_mask

    masks_np = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    for mask, cls_id in zip(masks_np, classes):
        bin_mask = (mask > 0.5).astype(np.uint8)
        if bin_mask.shape != (frame_h, frame_w):
            bin_mask = cv2.resize(bin_mask, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)

        if cls_id == 0:
            fire_mask = cv2.bitwise_or(fire_mask, bin_mask)
        elif cls_id == 1:
            smoke_mask = cv2.bitwise_or(smoke_mask, bin_mask)

    return fire_mask, smoke_mask


def draw_hud(frame: np.ndarray, fire_mask: np.ndarray, smoke_mask: np.ndarray, info: dict, fps: float):
    """Maskeleri, yayılım vektörü okunu ve telemetri panelini kareye çizer."""
    h, w = frame.shape[:2]
    total_px = float(h * w)
    overlay = frame.copy()

    # 1. Yarı saydam segmentasyon maskeleri
    overlay[smoke_mask > 0] = (210, 200, 170)  # Açık gri-camgöbeği (smoke)
    overlay[fire_mask > 0] = (0, 65, 255)      # Turuncu-kırmızı (fire)
    vis = cv2.addWeighted(overlay, 0.42, frame, 0.58, 0)

    # Kontur sınırları
    smoke_cnts, _ = cv2.findContours(smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fire_cnts, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, smoke_cnts, -1, (220, 220, 180), 1)
    cv2.drawContours(vis, fire_cnts, -1, (0, 140, 255), 2)

    # 2. Yangın merkezi ve yayılım yönü oku
    if info["active"] and info["centroid"] is not None:
        cx, cy = int(info["centroid"][0]), int(info["centroid"][1])
        cv2.circle(vis, (cx, cy), 6, (0, 255, 255), -1)
        cv2.circle(vis, (cx, cy), 10, (0, 0, 255), 2)

        if info["angle_deg"] is not None:
            vx, vy = info["vector"]
            mag = max(math.hypot(vx, vy), 1e-6)
            # Ok uzunluğunu hıza göre ölçekle (min 50px, max 160px)
            arrow_len = min(max(mag * 2.2, 50.0), 160.0)
            end_x = int(np.clip(cx + (vx / mag) * arrow_len, 10, w - 10))
            end_y = int(np.clip(cy + (vy / mag) * arrow_len, 10, h - 10))

            cv2.arrowedLine(vis, (cx, cy), (end_x, end_y), (0, 255, 255), 3, tipLength=0.28)
            cv2.putText(
                vis,
                f"YAYILIM: {info['angle_deg']:.0f} deg ({info['compass']})",
                (min(end_x + 8, w - 230), max(end_y - 8, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

    # 3. Sol üst taktik HUD paneli
    fire_pct = (np.count_nonzero(fire_mask) / total_px) * 100.0
    smoke_pct = (np.count_nonzero(smoke_mask) / total_px) * 100.0
    angle_str = f"{info['angle_deg']:.1f} deg ({info['compass']})" if info["angle_deg"] is not None else "-"

    panel = vis.copy()
    cv2.rectangle(panel, (12, 12), (350, 175), (20, 20, 25), -1)
    vis = cv2.addWeighted(panel, 0.72, vis, 0.28, 0)
    cv2.rectangle(vis, (12, 12), (350, 175), (0, 180, 255), 1)

    lines = [
        ("FAZ 1 - IHA YANGIN ANALIZI", (0, 200, 255)),
        (f"Durum  : {info['status']}", (0, 255, 255) if info["active"] else (180, 255, 180)),
        (f"Ates   : %{fire_pct:.2f} | Duman: %{smoke_pct:.2f}", (240, 240, 240)),
        (f"Yon    : {angle_str}", (240, 240, 240)),
        (f"Hiz    : {info['speed_px_s']:.1f} px/sn | FPS: {fps:.1f}", (200, 220, 255)),
    ]

    for i, (text, color) in enumerate(lines):
        cv2.putText(
            vis,
            text,
            (24, 42 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58 if i > 0 else 0.62,
            color,
            2 if i == 0 else 1,
            cv2.LINE_AA,
        )

    return vis


def parse_args():
    parser = argparse.ArgumentParser(description="Faz 1: YOLO11-seg Yangın & Yayılım Yönü Demosu")
    parser.add_argument("--model", type=str, default="models/trained/fire_seg_v1.pt", help="Eğitilmiş model yolu")
    parser.add_argument("--source", type=str, default=None, help="Video yolu (boşsa test_videos/ ilk video)")
    parser.add_argument("--conf", type=float, default=0.35, help="Güven eşiği (F1 optimum: 0.35)")
    parser.add_argument("--imgsz", type=int, default=640, help="Çıkarım çözünürlüğü")
    parser.add_argument("--save", action="store_true", help="İşlenmiş videoyu runs/demo/ altına kaydeder")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model bulunamadi: {model_path.resolve()}")

    video_path = Path(args.source) if args.source else find_default_video(Path("test_videos"))
    if not video_path.exists():
        raise FileNotFoundError(f"Video bulunamadi: {video_path.resolve()}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Model yukleniyor: {model_path} (device={device}, conf={args.conf})")
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save:
        out_dir = Path("runs/demo")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{video_path.stem}_phase1_demo.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, vid_fps, (frame_w, frame_h))
        print(f"Demo kaydi acik: {out_path}")

    # Yaklaşık 0.6 saniyelik geçmiş penceresi
    analyzer = FireSpreadAnalyzer(history_len=max(8, int(vid_fps * 0.6)), ema_alpha=0.25)

    print("Baslatildi! Duraklatmak icin [SPACE], cikmak icin [Q] veya [ESC] tusuna bas.")
    paused = False

    while True:
        if not paused:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(
                source=frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=device,
                retina_masks=True,
                verbose=False,
            )

            fire_mask, smoke_mask = extract_class_masks(results[0], frame_h, frame_w)
            info = analyzer.update(fire_mask, vid_fps)

            inf_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
            vis_frame = draw_hud(frame, fire_mask, smoke_mask, info, inf_fps)

            if writer is not None:
                writer.write(vis_frame)

            cv2.imshow("Wildfire UAV Vision - Faz 1 Demo", vis_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # q veya ESC
            break
        elif key == ord(" "):      # Space ile duraklat/devam
            paused = not paused

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("Demo sonlandirildi.")


if __name__ == "__main__":
    main()
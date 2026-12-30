import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

# ==========================================
# AYARLAR
# ==========================================
DATA_YAML = Path("configs/fire_seg.yaml")
PRETRAINED_MODEL = Path("models/pretrained/yolo11s-seg.pt")
EXPORT_BEST_PATH = Path("models/trained/fire_seg_v1.pt")

PROJECT_DIR = "runs/fire_seg"
RUN_NAME = "yolo11s_v1"


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Config dosyasi bulunamadi: {DATA_YAML.resolve()}. "
            "Once bbox_to_sam2_seg.py scriptinin tamamlandigindan emin ol."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU algilanamadi! PyTorch CUDA kurulumunu kontrol et.")

    PRETRAINED_MODEL.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_BEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"GPU Aktif: {torch.cuda.get_device_name(0)}")
    model = YOLO(str(PRETRAINED_MODEL))

    results = model.train(
        data=str(DATA_YAML.resolve()),
        epochs=80,
        patience=20,          # 20 epoch boyunca mAP artmazsa erken durdurur
        imgsz=640,
        batch=16,              # 8GB VRAM + Segmentasyon icin guvenli (VRAM %70 altindaysa 12 yapilabilir)
        device=0,
        workers=4,            # Windows'ta RAM/CPU dengesi icin ideal
        amp=True,             # Mixed Precision (FP16): Hiz artirir, VRAM tasarrufu saglar
        cache=False,          # Diskten okuma (sistem RAM'ini sisirmez)
        cos_lr=True,          # Cosine LR: Son epoch'larda maske sinirlarini daha ince ogrenir
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,

        # --- IHA Orman Yangini Icin Ozel Veri Artirma (Augmentation) ---
        degrees=15.0,         # IHA kamera egimi / ruzgar salinimi
        scale=0.5,            # Farkli ucus irtifalari (yakin/uzak yangin)
        fliplr=0.5,           # Yatay cevirme
        flipud=0.0,           # Dikey cevirme KAPALI (duman her zaman yukari yukselir)
        hsv_h=0.015,          # Renk tonu kaymasi DUSUK (alev turuncu/kirmizi tonunu kaybetmemeli)
        hsv_s=0.5,            # Farkli gun isigi / bulutlu hava doygunlugu
        hsv_v=0.4,            # Golge / parlak gunes kosullari
        mosaic=1.0,           # Kucuk alev/duman hedeflerini ogrenmeyi guclendirir
        close_mosaic=10,      # Son 10 epoch'ta mosaic kapanir, gercek sahne oranina odaklanir
    )

    # En iyi agirligi models/trained/ altina kopyala
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, EXPORT_BEST_PATH)
        print(f"\nEgitim tamamlandi! En iyi model kaydedildi: {EXPORT_BEST_PATH}")

        # Test seti uzerinde nihai degerlendirme
        print("\nTest seti degerlendirmesi baslatiliyor...")
        best_model = YOLO(str(EXPORT_BEST_PATH))
        best_model.val(data=str(DATA_YAML.resolve()), split="test", imgsz=640, batch=16, device=0)
    else:
        print(f"Uyari: {best_weights} bulunamadi.")


if __name__ == "__main__":
    main()
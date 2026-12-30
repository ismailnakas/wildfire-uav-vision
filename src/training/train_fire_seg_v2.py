import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

DATA_YAML = Path("configs/fire_seg_v2.yaml")
PRETRAINED_MODEL = Path("models/pretrained/yolo11m-seg.pt")  # s -> m yükseltmesi
EXPORT_BEST_PATH = Path("models/trained/fire_seg_v2.pt")

PROJECT_DIR = "runs/fire_seg"
RUN_NAME = "yolo11m_960_v2"


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Config bulunamadi: {DATA_YAML.resolve()}. "
            "Once python scripts/prepare_v2_dataset.py komutunu calistir."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU algilanamadi!")

    PRETRAINED_MODEL.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_BEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"GPU Aktif: {torch.cuda.get_device_name(0)}")
    model = YOLO(str(PRETRAINED_MODEL))

    results = model.train(
        data=str(DATA_YAML.resolve()),
        epochs=80,
        patience=20,
        imgsz=960,            # 640 -> 960: küçük alev ve ince ufuk dumanı için büyük sıçrama
        batch=4,              # 8GB VRAM + yolo11m-seg + 960 + mask_ratio=2 için OOM-güvenli
        device=0,
        workers=4,
        amp=True,
        cache=False,
        cos_lr=True,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,

        # --- v2 Segmentasyon & İHA İyileştirmeleri ---
        mask_ratio=2,         # 4 -> 2: 2 kat daha keskin maske sınırları
        erasing=0.0,          # 0.4 -> 0.0: Küçük hedeflerin rastgele silinmesini engeller
        copy_paste=0.2,       # 0.0 -> 0.2: Alev/duman maskelerini farklı ormanlara kopyalar
        degrees=15.0,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        mosaic=1.0,
        close_mosaic=10,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, EXPORT_BEST_PATH)
        print(f"\nv2 Egitim tamamlandi! Model kaydedildi: {EXPORT_BEST_PATH}")

        print("\nTest seti nihai degerlendirmesi baslatiliyor...")
        best_model = YOLO(str(EXPORT_BEST_PATH))
        best_model.val(data=str(DATA_YAML.resolve()), split="test", imgsz=960, batch=4, device=0)
    else:
        print(f"Uyari: {best_weights} bulunamadi.")


if __name__ == "__main__":
    main()
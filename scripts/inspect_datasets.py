from pathlib import Path
from collections import Counter
import yaml

RAW_DIR = Path("data/raw")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def inspect_dataset(ds_path: Path):
    print("=" * 65)
    print(f"VERI SETI: {ds_path.name}")

    # 1. data.yaml kontrolü
    yaml_files = list(ds_path.rglob("*.yaml")) + list(ds_path.rglob("*.yml"))
    if yaml_files:
        with open(yaml_files[0], "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        print(f"  YAML ({yaml_files[0].name}) -> Siniflar: {data.get('names', 'Bulunamadi')}")
    else:
        print("  YAML -> Bulunamadi")

    # 2. Görsel sayısı
    images = [p for p in ds_path.rglob("*") if p.suffix.lower() in IMG_EXTS]
    print(f"  Toplam Gorsel: {len(images)}")

    # 3. Etiket formatı ve sınıf dağılımı analizi
    bbox_lines = 0
    poly_lines = 0
    invalid_lines = 0
    empty_files = 0
    label_files = 0
    class_counts = Counter()

    for txt_path in ds_path.rglob("*.txt"):
        if txt_path.name.lower() in {"readme.txt", "classes.txt", "requirements.txt"}:
            continue

        lines = [line.strip() for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
        label_files += 1

        if not lines:
            empty_files += 1
            continue

        for line in lines:
            parts = line.split()
            try:
                cls_id = int(float(parts[0]))
            except ValueError:
                invalid_lines += 1
                continue

            class_counts[cls_id] += 1
            if len(parts) == 5:
                bbox_lines += 1
            elif len(parts) >= 7 and len(parts) % 2 == 1:
                poly_lines += 1
            else:
                invalid_lines += 1

    print(f"  Etiket Dosyasi: {label_files} (Bos/Arka Plan: {empty_files})")
    print(f"  Format -> BBox Satiri: {bbox_lines} | Poligon (Seg) Satiri: {poly_lines} | Gecersiz: {invalid_lines}")
    print(f"  Sinif ID Dagilimi: {dict(sorted(class_counts.items()))}")

    if poly_lines > 0 and bbox_lines == 0:
        print("  DURUM: Saf Segmentasyon (YOLO-seg hazir)")
    elif bbox_lines > 0 and poly_lines == 0:
        print("  DURUM: Saf Detection (Sadece BBox - Seg icin donusum gerekir)")
    elif bbox_lines > 0 and poly_lines > 0:
        print("  DURUM: Karisik (Hem BBox hem Poligon var - Temizlik gerekir)")
    else:
        print("  DURUM: Etiket bulunamadi veya farkli format (JSON/XML/PNG maske olabilir)")


if __name__ == "__main__":
    if not RAW_DIR.exists():
        print("data/raw klasoru bulunamadi!")
    else:
        for sub in sorted(RAW_DIR.iterdir()):
            if sub.is_dir():
                inspect_dataset(sub)
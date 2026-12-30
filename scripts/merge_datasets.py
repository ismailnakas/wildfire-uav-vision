import random
import shutil
from collections import Counter
from pathlib import Path
import yaml

# ==========================================
# AYARLAR
# ==========================================
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
CONFIG_OUT = Path("configs/fire_det.yaml")

DRY_RUN = False               # Doğrudan birleştirme yapar (kontrol için True yapabilirsin)
TRAIN_ONLY_VAL_RATIO = 0.15   # Val/test klasörü olmayan setlerden ayrılacak oran
RANDOM_SEED = 42

# Tüm 39.165 görseli birleştirmek için None bırak.
# Hızlı eğitim ve sınıf dengesi için örn. ds2/ds4'ü sınırlamak istersen: {"ds2": 6000, "ds4": 5000}
MAX_IMAGES_PER_DS = {}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_class_name(name: str):
    n = str(name).strip().lower()
    if any(k in n for k in ["fire", "flame", "wildfire", "alev", "yangin"]):
        return 0  # fire
    if any(k in n for k in ["smoke", "duman"]):
        return 1  # smoke
    return None


def load_class_map(ds_path: Path):
    yaml_files = list(ds_path.rglob("*.yaml")) + list(ds_path.rglob("*.yml"))
    raw_names = None
    for yf in yaml_files:
        with open(yf, "r", encoding="utf-8", errors="ignore") as f:
            data = yaml.safe_load(f)
        if isinstance(data, dict) and "names" in data:
            raw_names = data["names"]
            break

    if raw_names is None:
        return None, None

    if isinstance(raw_names, list):
        id_to_name = {i: name for i, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        id_to_name = {int(k): v for k, v in raw_names.items()}
    else:
        return None, None

    id_map = {}
    for old_id, name in id_to_name.items():
        new_id = normalize_class_name(name)
        if new_id is not None:
            id_map[old_id] = new_id

    return id_to_name, id_map


def detect_split(img_path: Path, ds_root: Path):
    rel_parts = [p.lower() for p in img_path.relative_to(ds_root).parts[:-1]]
    if "valid" in rel_parts or "val" in rel_parts:
        return "val"
    if "test" in rel_parts:
        return "test"
    return "train"


def find_label_path(img_path: Path):
    stem_txt = img_path.stem + ".txt"

    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            candidate = Path(*parts[:i], "labels", *parts[i + 1 : -1], stem_txt)
            if candidate.exists():
                return candidate

    same_dir = img_path.with_suffix(".txt")
    if same_dir.exists():
        return same_dir

    sibling = img_path.parent.parent / "labels" / stem_txt
    if sibling.exists():
        return sibling

    return None


def poly_to_bbox(coords):
    """Poligon koordinatlarını [x_center, y_center, width, height] formatına çevirir."""
    xs = coords[0::2]
    ys = coords[1::2]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    w = max(0.0, x_max - x_min)
    h = max(0.0, y_max - y_min)
    xc = x_min + w / 2.0
    yc = y_min + h / 2.0
    return [xc, yc, w, h]


def remap_and_clean_label(lbl_path: Path, id_map: dict):
    new_lines = []
    class_counter = Counter()
    converted_polys = 0
    dropped_invalid = 0

    raw_text = lbl_path.read_text(encoding="utf-8", errors="ignore")
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()

        try:
            old_cls = int(float(parts[0]))
            coords = [min(1.0, max(0.0, float(x))) for x in parts[1:]]
        except ValueError:
            dropped_invalid += 1
            continue

        if old_cls not in id_map:
            continue

        # 4 değer varsa standart BBox; 6 veya daha fazla çift değer varsa poligondur → BBox'a çevir
        if len(coords) == 4:
            bbox = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            bbox = poly_to_bbox(coords)
            converted_polys += 1
        else:
            dropped_invalid += 1
            continue

        # Sıfır genişlik/yükseklik kontrolü
        if bbox[2] <= 0.0001 or bbox[3] <= 0.0001:
            dropped_invalid += 1
            continue

        new_cls = id_map[old_cls]
        class_counter[new_cls] += 1
        coord_str = " ".join(f"{c:.6f}" for c in bbox)
        new_lines.append(f"{new_cls} {coord_str}")

    return new_lines, class_counter, converted_polys, dropped_invalid


def main():
    if not RAW_DIR.exists():
        print(f"HATA: {RAW_DIR} bulunamadı.")
        return

    random.seed(RANDOM_SEED)

    if not DRY_RUN:
        if OUT_DIR.exists():
            shutil.rmtree(OUT_DIR)
        for split in ["train", "val", "test"]:
            (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_splits = Counter()
    total_classes = Counter()

    for ds_path in sorted(RAW_DIR.iterdir()):
        if not ds_path.is_dir():
            continue

        print("=" * 70)
        print(f"ISLENIYOR: {ds_path.name}")

        id_to_name, id_map = load_class_map(ds_path)
        if id_to_name is None:
            print("  [ATLANDI] data.yaml bulunamadı.")
            continue

        print(f"  Sinif Eslesmesi : {id_to_name} -> {id_map} (0=fire, 1=smoke)")

        images = sorted([p for p in ds_path.rglob("*") if p.suffix.lower() in IMG_EXTS])

        # İsteğe bağlı üst sınır (örneğin aşırı büyük setleri dengelemek için)
        cap = MAX_IMAGES_PER_DS.get(ds_path.name)
        if cap and len(images) > cap:
            random.shuffle(images)
            images = images[:cap]
            print(f"  [BILGI] Ust sinir uygulandi: {cap} gorsel secildi.")

        split_buckets = {"train": [], "val": [], "test": []}
        for img in images:
            sp = detect_split(img, ds_path)
            split_buckets[sp].append(img)

        if len(split_buckets["val"]) == 0 and len(split_buckets["test"]) == 0:
            random.shuffle(split_buckets["train"])
            val_count = int(len(split_buckets["train"]) * TRAIN_ONLY_VAL_RATIO)
            split_buckets["val"] = split_buckets["train"][:val_count]
            split_buckets["train"] = split_buckets["train"][val_count:]

        ds_splits = Counter()
        ds_classes = Counter()
        polys_fixed = 0
        invalids_dropped = 0
        missing_lbl = 0

        for split, img_list in split_buckets.items():
            for idx, img_path in enumerate(img_list):
                lbl_path = find_label_path(img_path)
                if lbl_path is None:
                    missing_lbl += 1
                    continue

                clean_lines, cls_cnt, p_conv, inv_drop = remap_and_clean_label(lbl_path, id_map)
                polys_fixed += p_conv
                invalids_dropped += inv_drop

                ds_splits[split] += 1
                ds_classes.update(cls_cnt)
                total_splits[split] += 1
                total_classes.update(cls_cnt)

                if not DRY_RUN:
                    new_stem = f"{ds_path.name}_{idx:06d}"
                    dst_img = OUT_DIR / "images" / split / f"{new_stem}{img_path.suffix.lower()}"
                    dst_lbl = OUT_DIR / "labels" / split / f"{new_stem}.txt"

                    shutil.copy2(img_path, dst_img)
                    dst_lbl.write_text("\n".join(clean_lines), encoding="utf-8")

        print(f"  Gorseller       : train={ds_splits['train']}, val={ds_splits['val']}, test={ds_splits['test']}")
        print(f"  Kutular         : fire(0)={ds_classes[0]}, smoke(1)={ds_classes[1]}")
        print(f"  Temizlik        : Poligon->BBox={polys_fixed} | Silinen Bozuk Satir={invalids_dropped} | Eksik Etiket={missing_lbl}")

    print("\n" + "=" * 70)
    print("BIRLESTIRME TAMAMLANDI - NIHAI OZET")
    print(f"  Toplam Gorsel   : train={total_splits['train']}, val={total_splits['val']}, test={total_splits['test']}")
    print(f"  Toplam Kutu     : fire(0)={total_classes[0]}, smoke(1)={total_classes[1]}")

    if not DRY_RUN:
        CONFIG_OUT.parent.mkdir(parents=True, exist_ok=True)
        yaml_content = {
            "path": str(OUT_DIR.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "fire", 1: "smoke"},
        }
        with open(CONFIG_OUT, "w", encoding="utf-8") as f:
            yaml.safe_dump(yaml_content, f, sort_keys=False)
        print(f"  Config Dosyasi  : {CONFIG_OUT}")


if __name__ == "__main__":
    main()
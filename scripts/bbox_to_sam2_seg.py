import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm
from ultralytics import SAM

# ==========================================
# AYARLAR
# ==========================================
IN_DIR = Path("data/processed")
OUT_DIR = Path("data/processed_seg")
CONFIG_OUT = Path("configs/fire_seg.yaml")
SAM_WEIGHTS = "models/pretrained/sam2.1_b.pt"
DEVICE = 0  # CUDA GPU (CPU için "cpu" yap)

# ÖNCE True BIRAKIP 15 SANİYEDE visual_check KLASÖRÜNÜ KONTROL ET.
# Maskeler temiz görünüyorsa False YAPIP 5.500 GÖRSSELLİK TAM DÖNÜŞÜMÜ BAŞLAT.
TEST_MODE = False

TARGET_PER_SPLIT = (
    {"train": 60, "val": 0, "test": 0}
    if TEST_MODE
    else {"train": 4500, "val": 700, "test": 300}
)

# Yanlış pozitifleri azaltmak için eklenecek boş (arka plan) görsel oranı
BACKGROUND_RATIO = 0.06

# Poligon sadeleştirme katsayısı
POLY_EPSILON_FACTOR = 0.002

# Yarı saydam dumanda SAM maskesi kutunun %15'inden küçük kalırsa BBox poligonuna dön
SMOKE_MIN_AREA_RATIO = 0.15

# Gözle kontrol için kaydedilecek örnek görsel sayısı
VISUAL_CHECK_COUNT = 30
VIS_SAMPLE_PROB = 0.6 if TEST_MODE else 0.03

RANDOM_SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_yolo_bboxes(lbl_path: Path):
    """YOLO BBox .txt dosyasını okur -> [(cls_id, xc, yc, w, h), ...]"""
    items = []
    if not lbl_path.exists():
        return items
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
            if w > 0.001 and h > 0.001:
                items.append((cls_id, xc, yc, w, h))
        except ValueError:
            continue
    return items


def select_balanced_subset(split: str, target_count: int):
    """Sınıf (fire/smoke) ve kaynak (ds1-ds4) dengesini gözeterek alt küme seçer."""
    if target_count <= 0:
        return []

    img_dir = IN_DIR / "images" / split
    lbl_dir = IN_DIR / "labels" / split
    if not img_dir.exists():
        return []

    buckets = {
        "both": [],
        "smoke_only": [],
        "fire_by_ds": defaultdict(list),
        "background": [],
    }

    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes = parse_yolo_bboxes(lbl_path)

        if not boxes:
            buckets["background"].append(img_path)
            continue

        classes = {b[0] for b in boxes}
        if 0 in classes and 1 in classes:
            buckets["both"].append(img_path)
        elif 1 in classes:
            buckets["smoke_only"].append(img_path)
        elif 0 in classes:
            ds_prefix = img_path.stem.split("_")[0]
            buckets["fire_by_ds"][ds_prefix].append(img_path)

    for key in ["both", "smoke_only", "background"]:
        random.shuffle(buckets[key])
    for ds_key in buckets["fire_by_ds"]:
        random.shuffle(buckets["fire_by_ds"][ds_key])

    selected = []

    # 1. Arka plan (negatif) örnekleri ekle
    bg_quota = min(len(buckets["background"]), int(target_count * BACKGROUND_RATIO))
    selected.extend(buckets["background"][:bg_quota])
    remaining = target_count - len(selected)

    # 2. Duman dengesini korumak için 'both' ve 'smoke_only' havuzlarına öncelik ver
    both_take = min(len(buckets["both"]), int(remaining * 0.35))
    selected.extend(buckets["both"][:both_take])
    remaining -= both_take

    smoke_take = min(len(buckets["smoke_only"]), int(remaining * 0.45))
    selected.extend(buckets["smoke_only"][:smoke_take])
    remaining -= smoke_take

    # 3. Kalan kotayı ds1-ds4 'fire_only' havuzlarından eşit doldur
    ds_keys = sorted(buckets["fire_by_ds"].keys())
    ds_indices = {k: 0 for k in ds_keys}
    while remaining > 0 and ds_keys:
        progressed = False
        for k in ds_keys:
            idx = ds_indices[k]
            if idx < len(buckets["fire_by_ds"][k]):
                selected.append(buckets["fire_by_ds"][k][idx])
                ds_indices[k] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break

    if remaining > 0:
        leftovers = buckets["both"][both_take:] + buckets["smoke_only"][smoke_take:]
        selected.extend(leftovers[:remaining])

    random.shuffle(selected)
    return selected


def bbox_to_rect_poly(xc: float, yc: float, w: float, h: float):
    """BBox koordinatlarını 4 köşeli normalize poligona çevirir (fallback)."""
    x1 = max(0.0, xc - w / 2.0)
    y1 = max(0.0, yc - h / 2.0)
    x2 = min(1.0, xc + w / 2.0)
    y2 = min(1.0, yc + h / 2.0)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def extract_clean_polygon(mask_tensor, box_xyxy, img_w: int, img_h: int):
    """SAM binary maskesini BBox içine kırpar, gürültüyü temizler ve tek dış kontur çıkarır."""
    mask_np = (mask_tensor.cpu().numpy() > 0.5).astype(np.uint8)
    if mask_np.shape != (img_h, img_w):
        mask_np = cv2.resize(mask_np, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    # BBox dışına taşan pikselleri sıfırla (Leakage önleme)
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)

    clipped = np.zeros_like(mask_np)
    clipped[y1:y2, x1:x2] = mask_np[y1:y2, x1:x2]

    # Küçük delikleri kapat ve kopuk gürültüleri sil
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clipped = cv2.morphologyEx(clipped, cv2.MORPH_CLOSE, kernel)
    clipped = cv2.morphologyEx(clipped, cv2.MORPH_OPEN, kernel)

    # Sadece en büyük dış konturu al (ekranı kesen karalama çizgilerini engeller)
    contours, _ = cv2.findContours(clipped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 25:
        return None

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, POLY_EPSILON_FACTOR * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        return None

    norm = np.zeros((len(approx), 2), dtype=np.float32)
    norm[:, 0] = np.clip(approx[:, 0] / img_w, 0.0, 1.0)
    norm[:, 1] = np.clip(approx[:, 1] / img_h, 0.0, 1.0)
    return norm


def poly_area_norm(poly_xy: np.ndarray):
    """Shoelace formülü ile normalize poligon alanını hesaplar."""
    x = poly_xy[:, 0]
    y = poly_xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def draw_visual_sample(img_bgr: np.ndarray, seg_lines: list, save_path: Path):
    """Kontrol amacıyla poligon maskelerini görsel üzerine yarı saydam çizer."""
    h, w = img_bgr.shape[:2]
    overlay = img_bgr.copy()
    colors = {0: (0, 69, 255), 1: (200, 200, 200)}  # 0: fire, 1: smoke
    names = {0: "fire", 1: "smoke"}

    for line in seg_lines:
        parts = line.split()
        cls_id = int(parts[0])
        coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        pts = np.zeros_like(coords, dtype=np.int32)
        pts[:, 0] = (coords[:, 0] * w).astype(np.int32)
        pts[:, 1] = (coords[:, 1] * h).astype(np.int32)

        color = colors.get(cls_id, (0, 255, 0))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img_bgr, [pts], isClosed=True, color=color, thickness=2)
        cv2.putText(
            img_bgr,
            names.get(cls_id, str(cls_id)),
            tuple(pts[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    blended = cv2.addWeighted(overlay, 0.35, img_bgr, 0.65, 0)
    cv2.imwrite(str(save_path), blended)


def main():
    random.seed(RANDOM_SEED)
    Path(SAM_WEIGHTS).parent.mkdir(parents=True, exist_ok=True)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ["train", "val", "test"]:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    vis_dir = OUT_DIR / "visual_check"
    vis_dir.mkdir(parents=True, exist_ok=True)

    print(f"MOD: {'HIZLI TEST (60 Gorsel)' if TEST_MODE else 'TAM DONUSUM (5.500 Gorsel)'}")
    print(f"SAM 2 modeli yukleniyor: {SAM_WEIGHTS}")
    sam_model = SAM(SAM_WEIGHTS)

    total_stats = Counter()
    vis_saved = 0

    for split, target_count in TARGET_PER_SPLIT.items():
        selected_imgs = select_balanced_subset(split, target_count)
        if not selected_imgs:
            continue

        print(f"\n[{split.upper()}] Secilen gorsel sayisi: {len(selected_imgs)}")

        for img_path in tqdm(selected_imgs, desc=f"SAM2 {split}"):
            lbl_path = IN_DIR / "labels" / split / f"{img_path.stem}.txt"
            boxes = parse_yolo_bboxes(lbl_path)

            dst_img = OUT_DIR / "images" / split / img_path.name
            dst_lbl = OUT_DIR / "labels" / split / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dst_img)

            if not boxes:
                dst_lbl.write_text("", encoding="utf-8")
                total_stats["bg_images"] += 1
                continue

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_h, img_w = img_bgr.shape[:2]

            pixel_boxes = []
            for _, xc, yc, w, h in boxes:
                x1 = max(0.0, (xc - w / 2.0) * img_w)
                y1 = max(0.0, (yc - h / 2.0) * img_h)
                x2 = min(float(img_w), (xc + w / 2.0) * img_w)
                y2 = min(float(img_h), (yc + h / 2.0) * img_h)
                pixel_boxes.append([x1, y1, x2, y2])

            results = sam_model.predict(
                source=img_bgr,
                bboxes=pixel_boxes,
                device=DEVICE,
                verbose=False,
            )

            masks_data = results[0].masks.data if (results and results[0].masks is not None) else None
            seg_lines = []

            for i, (cls_id, xc, yc, bw, bh) in enumerate(boxes):
                box_area = bw * bh
                poly = None

                if masks_data is not None and i < len(masks_data):
                    candidate = extract_clean_polygon(masks_data[i], pixel_boxes[i], img_w, img_h)
                    if candidate is not None:
                        area_ratio = poly_area_norm(candidate) / max(box_area, 1e-6)

                        if cls_id == 1 and area_ratio < SMOKE_MIN_AREA_RATIO:
                            poly = bbox_to_rect_poly(xc, yc, bw, bh)
                            total_stats["smoke_fallback"] += 1
                        elif area_ratio >= 0.05:
                            poly = candidate
                            total_stats[f"sam_poly_cls_{cls_id}"] += 1

                if poly is None:
                    poly = bbox_to_rect_poly(xc, yc, bw, bh)
                    total_stats["bbox_fallback"] += 1

                flat_coords = " ".join(f"{v:.6f}" for v in poly.flatten())
                seg_lines.append(f"{cls_id} {flat_coords}")

            dst_lbl.write_text("\n".join(seg_lines), encoding="utf-8")

            if vis_saved < VISUAL_CHECK_COUNT and seg_lines and random.random() < VIS_SAMPLE_PROB:
                draw_visual_sample(img_bgr, seg_lines, vis_dir / f"{split}_{img_path.name}")
                vis_saved += 1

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

    print("\n" + "=" * 65)
    print("SAM 2 SEGMENTASYON DONUSUMU TAMAMLANDI")
    print(f"  SAM Poligon (fire=0)  : {total_stats['sam_poly_cls_0']}")
    print(f"  SAM Poligon (smoke=1) : {total_stats['sam_poly_cls_1']}")
    print(f"  Duman BBox Korumasi   : {total_stats['smoke_fallback']}")
    print(f"  Genel BBox Fallback   : {total_stats['bbox_fallback']}")
    print(f"  Arka Plan Gorselleri  : {total_stats['bg_images']}")
    print(f"  Kontrol Gorselleri    : {vis_dir}")
    print(f"  Egitim Config Dosyasi : {CONFIG_OUT}")


if __name__ == "__main__":
    main()
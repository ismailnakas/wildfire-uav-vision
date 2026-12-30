import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm
from ultralytics import SAM, YOLO

# ==========================================
# AYARLAR (v2 TEMİZ HAVADAN + PSEUDO-LABEL)
# ==========================================
V1_SEG_DIR = Path("data/processed_seg")      # Mevcut v1 SAM2 seti (silinmez)
RAW_BBOX_DIR = Path("data/processed")        # Birleştirilmiş ham BBox havuzu
V2_SEG_DIR = Path("data/processed_seg_v2")   # Yeni temiz v2 seti
CONFIG_OUT = Path("configs/fire_seg_v2.yaml")

SAM_WEIGHTS = "models/pretrained/sam2.1_b.pt"
V1_MODEL_WEIGHTS = Path("models/trained/fire_seg_v1.pt")
DEVICE = 0  # CUDA GPU

# Domain dışı gürültü içeren set (masa üstü alev, iç mekan, haber altyazısı)
EXCLUDED_PREFIXES = ("ds2_",)

# Eksik duman (smoke) etiketi olmayan ve pseudo-label uygulanacak kaynaklar
PSEUDO_SMOKE_PREFIXES = ("ds3_", "ds4_")
PSEUDO_SMOKE_CONF = 0.55   # Yüksek güven eşiği: sadece kesin dumanları ekle

POLY_EPSILON_FACTOR = 0.002
SMOKE_MIN_AREA_RATIO = 0.15
VISUAL_CHECK_COUNT = 30
RANDOM_SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_yolo_bboxes(lbl_path: Path):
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


def bbox_to_rect_poly(xc: float, yc: float, w: float, h: float):
    x1 = max(0.0, xc - w / 2.0)
    y1 = max(0.0, yc - h / 2.0)
    x2 = min(1.0, xc + w / 2.0)
    y2 = min(1.0, yc + h / 2.0)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def extract_clean_polygon(mask_tensor, img_w: int, img_h: int, box_xyxy=None):
    """Binary maskeyi temizleyip (isteğe bağlı BBox içine kırparak) tek dış poligon üretir."""
    mask_np = (mask_tensor.cpu().numpy() > 0.5).astype(np.uint8)
    if mask_np.shape != (img_h, img_w):
        mask_np = cv2.resize(mask_np, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    if box_xyxy is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)
        clipped = np.zeros_like(mask_np)
        clipped[y1:y2, x1:x2] = mask_np[y1:y2, x1:x2]
        mask_np = clipped

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_np = cv2.morphologyEx(mask_np, cv2.MORPH_CLOSE, kernel)
    mask_np = cv2.morphologyEx(mask_np, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 40:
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
    x = poly_xy[:, 0]
    y = poly_xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def draw_visual_sample(img_bgr: np.ndarray, seg_lines: list, save_path: Path):
    h, w = img_bgr.shape[:2]
    overlay = img_bgr.copy()
    colors = {0: (0, 69, 255), 1: (220, 220, 140)}  # 0: fire, 1: smoke (pseudo dahil)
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
        cv2.putText(img_bgr, names.get(cls_id, str(cls_id)), tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    blended = cv2.addWeighted(overlay, 0.35, img_bgr, 0.65, 0)
    cv2.imwrite(str(save_path), blended)


def select_replacement_candidates(split: str, needed: int, existing_names: set):
    """Çıkarılan ds2 görsellerinin yerine ds1/ds3/ds4'ten dengeli yeni adaylar seçer."""
    if needed <= 0:
        return []

    img_dir = RAW_BBOX_DIR / "images" / split
    lbl_dir = RAW_BBOX_DIR / "labels" / split
    if not img_dir.exists():
        return []

    by_ds = defaultdict(list)
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        if img_path.name in existing_names:
            continue
        if img_path.stem.startswith(EXCLUDED_PREFIXES):
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not parse_yolo_bboxes(lbl_path):
            continue  # Sadece etiketli yangın/duman görselleriyle telafi et

        ds_prefix = img_path.stem.split("_")[0]
        by_ds[ds_prefix].append(img_path)

    for k in by_ds:
        random.shuffle(by_ds[k])

    selected = []
    ds_keys = sorted(by_ds.keys())
    ds_idx = {k: 0 for k in ds_keys}

    while len(selected) < needed and ds_keys:
        progressed = False
        for k in ds_keys:
            if ds_idx[k] < len(by_ds[k]):
                selected.append(by_ds[k][ds_idx[k]])
                ds_idx[k] += 1
                progressed = True
                if len(selected) == needed:
                    break
        if not progressed:
            break

    return selected


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadi!")
    if not V1_SEG_DIR.exists():
        raise FileNotFoundError(f"v1 veri seti bulunamadi: {V1_SEG_DIR.resolve()}")
    if not V1_MODEL_WEIGHTS.exists():
        raise FileNotFoundError(f"v1 model agirligi bulunamadi: {V1_MODEL_WEIGHTS.resolve()}")

    random.seed(RANDOM_SEED)

    if V2_SEG_DIR.exists():
        shutil.rmtree(V2_SEG_DIR)
    for split in ["train", "val", "test"]:
        (V2_SEG_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (V2_SEG_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    vis_dir = V2_SEG_DIR / "visual_check_v2"
    vis_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    replacements_to_convert = {}

    # --------------------------------------------------
    # ADIM 1: v1'den ds2 HARIC tum temiz dosyalari kopyala
    # --------------------------------------------------
    print("ADIM 1/3: v1 setinden ds2 haric dosyalar kopyalaniyor...")
    for split in ["train", "val", "test"]:
        src_img_dir = V1_SEG_DIR / "images" / split
        src_lbl_dir = V1_SEG_DIR / "labels" / split
        if not src_img_dir.exists():
            continue

        existing_names = set()
        dropped_ds2 = 0

        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            if img_path.stem.startswith(EXCLUDED_PREFIXES):
                dropped_ds2 += 1
                stats[f"dropped_{split}"] += 1
                continue

            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            shutil.copy2(img_path, V2_SEG_DIR / "images" / split / img_path.name)
            if lbl_path.exists():
                shutil.copy2(lbl_path, V2_SEG_DIR / "labels" / split / lbl_path.name)
            else:
                (V2_SEG_DIR / "labels" / split / f"{img_path.stem}.txt").write_text("", encoding="utf-8")

            existing_names.add(img_path.name)
            stats[f"kept_{split}"] += 1

        candidates = select_replacement_candidates(split, dropped_ds2, existing_names)
        replacements_to_convert[split] = candidates
        print(f"  [{split.upper()}] Korunan: {stats[f'kept_{split}']} | Cikarilan ds2: {dropped_ds2} | Yeni eklenecek: {len(candidates)}")

    # --------------------------------------------------
    # ADIM 2: Sadece yeni eklenen adaylari SAM 2 ile cevir
    # --------------------------------------------------
    total_new = sum(len(v) for v in replacements_to_convert.values())
    if total_new > 0:
        print(f"\nADIM 2/3: {total_new} yeni havadan gorsel SAM 2 ile poligona cevriliyor...")
        sam_model = SAM(SAM_WEIGHTS)
        with torch.inference_mode():
            for split, img_list in replacements_to_convert.items():
                for img_path in tqdm(img_list, desc=f"SAM2 yeni [{split}]"):
                    lbl_path = RAW_BBOX_DIR / "labels" / split / f"{img_path.stem}.txt"
                    boxes = parse_yolo_bboxes(lbl_path)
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
                        source=img_bgr, bboxes=pixel_boxes, device=DEVICE, half=True, verbose=False
                    )
                    masks_data = results[0].masks.data if (results and results[0].masks is not None) else None
                    seg_lines = []

                    for i, (cls_id, xc, yc, bw, bh) in enumerate(boxes):
                        box_area = bw * bh
                        poly = None
                        if masks_data is not None and i < len(masks_data):
                            candidate = extract_clean_polygon(masks_data[i], img_w, img_h, pixel_boxes[i])
                            if candidate is not None:
                                area_ratio = poly_area_norm(candidate) / max(box_area, 1e-6)
                                if cls_id == 1 and area_ratio < SMOKE_MIN_AREA_RATIO:
                                    poly = bbox_to_rect_poly(xc, yc, bw, bh)
                                elif area_ratio >= 0.05:
                                    poly = candidate
                        if poly is None:
                            poly = bbox_to_rect_poly(xc, yc, bw, bh)

                        flat_coords = " ".join(f"{v:.6f}" for v in poly.flatten())
                        seg_lines.append(f"{cls_id} {flat_coords}")

                    shutil.copy2(img_path, V2_SEG_DIR / "images" / split / img_path.name)
                    (V2_SEG_DIR / "labels" / split / f"{img_path.stem}.txt").write_text("\n".join(seg_lines), encoding="utf-8")
                    stats[f"added_{split}"] += 1

        del sam_model
        torch.cuda.empty_cache()

    # --------------------------------------------------
    # ADIM 3: SADECE TRAIN setindeki ds3/ds4 gorsellerine DUMAN pseudo-label ekle
    # (Val ve Test seti 100% saf kalir, veri sizintisi/yanli metrik olusmaz)
    # --------------------------------------------------
    print(f"\nADIM 3/3: TRAIN setindeki ds3/ds4 gorsellerine fire_seg_v1.pt ile duman (smoke) pseudo-label ekleniyor...")
    v1_model = YOLO(str(V1_MODEL_WEIGHTS))
    train_img_dir = V2_SEG_DIR / "images" / "train"
    train_lbl_dir = V2_SEG_DIR / "labels" / "train"

    pseudo_targets = [
        p for p in sorted(train_img_dir.iterdir())
        if p.suffix.lower() in IMG_EXTS and p.stem.startswith(PSEUDO_SMOKE_PREFIXES)
    ]

    vis_saved = 0
    with torch.inference_mode():
        for img_path in tqdm(pseudo_targets, desc="Pseudo-Label Smoke"):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_h, img_w = img_bgr.shape[:2]

            # Sadece cls=1 (smoke) sınıfını yüksek güven eşiğiyle tahmin et
            results = v1_model.predict(
                source=img_bgr,
                conf=PSEUDO_SMOKE_CONF,
                imgsz=640,
                classes=[1],
                device=DEVICE,
                retina_masks=True,
                verbose=False,
            )

            masks_data = results[0].masks.data if (results and results[0].masks is not None) else None
            if masks_data is None or len(masks_data) == 0:
                continue

            new_smoke_lines = []
            for m in masks_data:
                poly = extract_clean_polygon(m, img_w, img_h, box_xyxy=None)
                if poly is not None:
                    flat_coords = " ".join(f"{v:.6f}" for v in poly.flatten())
                    new_smoke_lines.append(f"1 {flat_coords}")

            if new_smoke_lines:
                lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
                existing_lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                merged_lines = existing_lines + new_smoke_lines
                lbl_path.write_text("\n".join(merged_lines), encoding="utf-8")

                stats["pseudo_smoke_images"] += 1
                stats["pseudo_smoke_masks"] += len(new_smoke_lines)

                if vis_saved < VISUAL_CHECK_COUNT and random.random() < 0.08:
                    draw_visual_sample(img_bgr, merged_lines, vis_dir / f"pseudo_{img_path.name}")
                    vis_saved += 1

    # v2 config dosyasini yaz
    CONFIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    yaml_content = {
        "path": str(V2_SEG_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "fire", 1: "smoke"},
    }
    with open(CONFIG_OUT, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_content, f, sort_keys=False)

    print("\n" + "=" * 65)
    print("v2 TEMIZ VERI SETI HAZIR!")
    for sp in ["train", "val", "test"]:
        total_sp = len(list((V2_SEG_DIR / "images" / sp).glob("*")))
        print(f"  {sp.upper():5s} Toplam Gorsel : {total_sp}")
    print(f"  Duman Eklenen Gorsel : {stats['pseudo_smoke_images']} ({stats['pseudo_smoke_masks']} yeni smoke maskesi)")
    print(f"  Kontrol Gorselleri   : {vis_dir}")
    print(f"  Config Dosyasi       : {CONFIG_OUT}")


if __name__ == "__main__":
    main()
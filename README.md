<div align="center">

# 🛰️ Wildfire-UAV Vision: Autonomous Aerial Wildfire Perception, Burned-to-Fuel Spread Physics & Cartographic GIS Suite

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20FP16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Models](https://img.shields.io/badge/YOLO11s--seg-SAHI%20%2B%20SegFormer--B0-10B981)](https://github.com/ultralytics/ultralytics)
[![Edge Ready](https://img.shields.io/badge/NVIDIA%20Jetson-Nano%204GB%20%7C%20Orin%20Zero--PyTorch%20TRT-76B900?logo=nvidia&logoColor=white)](#5-zero-pytorch-nvidia-jetson-nano-4-gb--orin-edge-deployment)
[![VRAM](https://img.shields.io/badge/Active%20VRAM-102%20MB%20(Nano)%20%7C%20285%20MB%20(Full)-00C8FF)](#4-custom-model-performance--edge-benchmark)
[![CI](https://github.com/ismailnakas/wildfire-uav-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/ismailnakas/wildfire-uav-vision/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Pytest-15%2F15%20Passing-22C55E)](#8-automated-testing--verification)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Defense-grade airborne Electro-Optical (EO) wildfire intelligence & tactical decision-support suite scaling from 4 GB shared-memory NVIDIA Jetson Nano (`101.5 MB` active VRAM / Zero-PyTorch TensorRT-ONNX) up to full Ground Control Stations (`~285 MB` active VRAM) — combining custom `YOLO11s-seg` flame segmentation, Burned-Scar → Unburned-Fuel dipole spread physics, forward hazard projection, nadir-gated Safe Zones (HLZ), hybrid smoke-vetoed water detection, and cartographic GIS mapping.**

<br/>

![Live UAV Tactical HUD and 2D Shaded-Relief Cartographic Map](assets/tactical_mission_demo.gif)

*Real-time `MissionEngine` execution on vertical UAV wildfire footage: custom `YOLO11s-seg` active flame mask, dark burned-scar recognition (`12.1%`), temporally locked Burned → Unburned spread vector (`D · 104°`), hatched forward `RISKLI BOLGE` hazard sector, risk-excluded Safe Zone (`GUVENLI BOLGE / HLZ`), and live shaded-relief 2D cartographic map.*

</div>

---

## 🇹🇷 Savunma Sanayii Mühendislik Özeti (Executive Summary — TR)

Bu proje, **orman yangını keşif, gözetleme ve kriz yönetimi görevlerinde uçan mini-İHA ve taktik İHA/SİHA platformları** için geliştirilmiş; **4 GB paylaşımlı bellekli NVIDIA Jetson Nano (`101.5 MB` aktif GPU belleği, Zero-PyTorch mod)** seviyesinden tam donanımlı Yer Kontrol İstasyonlarına (`~285–458 MB` aktif VRAM) kadar ölçeklenebilen uçtan uca bir **Bilgisayarlı Görü ve Taktik Karar Destek** sistemidir.

Standart nesne/segmentasyon demolarından ayrışan **7 temel mühendislik katkısı**:

1. **Fiziksel Temelli & Sarsıntısız Yangın Yayılım Göstergesi (`Burned-Scar → Unburned-Fuel Dipole`):** Klasik kareler arası ağırlık merkezi farkı veya optik akış yöntemleri alev titremesi ve İHA kamera salınımı nedeniyle sürekli yön değiştirir. Bu projede alev cephesini çevreleyen halkasal bölgede **yanmış/kararmış kül ve kömürleşmiş zemin (`charcoal & grey ash`)** ile **yanmamış canlı bitki örtüsü / kuru yakıt (`Excess Green canopy & dry brush`)** arasındaki spektral dipol kuvveti hesaplanır. `ORB + RANSAC` kamera dönüş telafisi, **5° açısal ölü bölge (`deadband`)**, **maksimum 2°/kare dönüş hızı sınırı** ve **12° pusula histerezisi** ile yayılım çubuğu yanmış alandan yanmamış yakıta doğru fiziksel olarak tutarlı ve sabit kilitlenir.
2. **Yayılım Önü İleri Riskli Bölge Projeksiyonu (`Forward Risk Zone`):** Stabilize edilen yayılım birim vektörü boyunca aktif alev cephesi çok adımlı yönsel adveksiyonla ileri taşınarak yangının tehdit ettiği **Riskli Bölge (`RISKLI BOLGE`)** taralı uyarı katmanı olarak hem HUD hem haritalara işlenir. Bu sektör içindeki insan/hayvan/araçlar otomatik olarak risk altında etiketlenir ve güvenli iniş noktası (HLZ) bu bölgenin dışına yerleştirilir.
3. **Dikey (Nadir / Kuşbakışı) İHA Görüş Kilidi (`NadirViewClassifier`):** 2B düzlemsel yayılım vektörü ve dairesel güvenli bölge analizi geometrik olarak yalnızca dikey/kuşbakışı İHA görüntülerinde geçerlidir. Sistem ufuk/gökyüzü oranını, yatay/iç mekan sahne sınıflarını, gece ufuk profilini ve gimbal pitch açısını gerçek zamanlı değerlendirerek **eğik (`oblique`)** görüntülerde yayılım ve güvenli bölge katmanlarını otomatik gizler; yanıltıcı taktik çıktı üretilmesini engeller.
4. **Duman Veto Destekli Hibrit Su İkmal Doğrulaması (`TerrainSegmenter`):** `SegFormer-B0 (ADE20K)` su olasılık haritaları; spektral mavi/camgöbeği doygunluk, yüzey dokusu (`Laplacian`) ve dahili düşük eşikli duman veto maskesiyle (`conf=0.15`) birleştirilerek yoğun gri/mavi duman bulutlarındaki yanlış su alarmları **%0.00** seviyesine indirilmiş; gerçek deniz, göl ve su rezervuarları metrekare (`m²`) ve yangına mesafe (`m`) bilgisiyle doğrulanmıştır.
5. **SAHI Küçük Hedef Tespiti ve Havadan Yanlış Pozitif Filtresi (`LivingDetector`):** `YOLO11s + SAHI` dilimli çıkarımı; fiziksel kutu-alan sınırları, gökyüzü/duman/alev örtüşme reddi ve çok kareli zamansal doğrulama (`min_confirm_hits=2`) ile desteklenerek boş arazi/duman kaynaklı dev kutu halüsinasyonları giderilmiştir.
6. **Çok Katmanlı Kartografik Haritalama & Uydu Destekli Yer Kontrol İstasyonu (`GCS`):** CLAHE + yönlü kabartma (*hillshade*) + topografik izohips dokulu **2D Kartografik Taktik Harita**, Pinhole ışın-düzlem kesişimli **ENU GPS Dünya Radarı**, siyah boşlukları otomatik kırpan **Homografi Ortofoto Mozaik** ve **Esri World Imagery uydu altlıklı** etkileşimli Streamlit GCS arayüzü tek çatı altında sunulmuştur.
7. **Zero-PyTorch NVIDIA Jetson Nano (4 GB) & Orin Gömülü Uç Birim Paketi (`deploy/jetson/`):** 4 GB paylaşımlı RAM'e sahip Jetson Nano'da yalnızca `torch` ve `transformers` import etmenin tüketeceği ~1.4 GB RAM yükünü tamamen ortadan kaldıran; saf **TensorRT / ONNX Runtime + NumPy prototip maske çözücüsü + Sıfır-VRAM spektral arazi/su motoru** (`416×416` çözünürlükte **`32.9 → 13.9 GFLOPs`**, **%57.8 işlem kazancı**) ve katmanlı donanım profilleri (`edge_nano`, `orin_nx`, `gcs_workstation`) geliştirilmiştir.

---

## 1. System Architecture & Multi-Rate Execution Pipeline

To scale cleanly from **4 GB embedded flight computers (`edge_nano`)** to **multi-model Ground Control Stations (`gcs_workstation`)**, `MissionEngine` schedules inference across decoupled temporal strides in **FP16** precision while keeping peak active GPU tensor memory under **102 MB – 458 MB**:

```mermaid
flowchart LR
    A["UAV EO Video Stream\n+ Gimbal/GPS Telemetry"] --> B["FireDetector\nCustom YOLO11s-seg FP16\nEvery Frame (Stride = 1)"]
    A --> C["TerrainSegmenter\nSegFormer-B0 FP16 + Hybrid Water\nCached (Stride = 10)"]
    A --> D["EgoMotionEstimator\nORB + RANSAC Homography\n& HSV Scene-Cut Detector"]

    B --> C
    C --> E["NadirViewClassifier\nVertical (Nadir) vs Oblique\nGeometric View Gate"]
    D --> E

    B --> F["FireSpreadRiskAnalyzer\nBurned-Scar -> Unburned-Fuel Dipole\nLocked Azimuth & Forward Risk Zone"]
    C --> F
    D --> F
    E --> F

    C --> G["HLZAnalyzer\nL2 Distance Transform Safe Zone\nExcludes Fire Buffer & Risk Sector"]
    F --> G
    E --> G

    A --> H["LivingDetector\nYOLO11s + SAHI FP16 (Stride = 5)\nPerson / Animal / Vehicle Danger Check"]
    F --> H

    F --> I["GeoReferencer & Cartographic Suite\n2D Shaded Relief Map · ENU World Radar\nAuto-Cropped Orthophoto Mosaic · Esri Satellite GCS"]
    G --> I
    H --> I
```

---

## 2. Visual Capabilities Showcase

### A. Burned-Scar → Unburned-Fuel Spread Vector & Forward Risk Sector (Nadir Forest Fire)
![Nadir Forest Fire Spread and Shaded Cartographic Map](assets/showcase_nadir_forest_spread.jpg)
*Top-down forest wildfire analysis: smoky charred ground behind the flame front repels the dipole while dense green canopy ahead attracts it (`YAYILIM: D 115°`), projecting an organic hatched `RISKLI BOLGE` (`1684 m²`) over threatened fuel.*

### B. Hybrid Verified Water Resupply Detection & Risk-Excluded Safe Zone (HLZ)
![Verified Coastal Water Detection and Safe Zone HLZ](assets/showcase_coastal_water_hlz.jpg)
*Hybrid semantic + spectral + smoke-veto water verification accurately delineates coastal water (`SU 1845 m²`) while `HLZAnalyzer` locks a safe landing zone (`GUVENLI BOLGE r=10m`) over flat open terrain clear of obstacles and shorelines.*

### C. Persistent ENU World Geo Radar & Auto-Cropped Homography Orthophoto Mosaic
![World Geo Radar and Auto-Cropped Homography Mosaic](assets/showcase_world_radar_and_mosaic.jpg)
*Left: Metric ENU World Radar (`±160 m`) projecting camera ground FOV footprint, accumulated fire trail, dashed forward risk polygon, and Safe Zone `H`. Right: Homography-stitched local orthophoto mosaic (`28 frames`) automatically cropped to active terrain coverage.*

### D. Automatic Oblique / Horizon View Gating
![Oblique Camera View Gating](assets/showcase_oblique_view_gating.jpg)
*When horizon sky (`32.3%`) or shallow gimbal angles indicate an oblique perspective where planar 2D spread vectors and circular landing zones are geometrically invalid, `NadirViewClassifier` automatically suppresses spread/HLZ overlays (`EGIK GORUNTU: YAYILIM VE GUVENLI BOLGE DEVRE DISI`).*

---

## 3. Core Physics & Algorithmic Design

### 3.1 Burned-Scar → Unburned-Fuel Annulus Dipole (`src/analysis/spread_risk_analyzer.py`)
Let $M_{\text{fire}}$ denote the active flame mask with centroid $\mathbf{c} = (c_x, c_y)$ and equivalent radius $r_{\text{eq}} = \sqrt{|M_{\text{fire}}| / \pi}$. Within an annulus $2 \le d(\mathbf{p}, M_{\text{fire}}) \le R_{\text{outer}}$ around the flame perimeter (evaluated on a fast `320 px` proxy grid in `< 0.5 ms`):

* **Unburned Fuel Potential $W_{\text{fuel}}(\mathbf{p})$:** Combines live green canopy via Excess Green index ($\text{ExG} = 2G - R - B > 10,\; G > R + 4$) and dry golden brush ($S \ge 48,\; R > B + 18,\; G > B + 8$).
* **Burned / Charred Scar Potential $W_{\text{burn}}(\mathbf{p})$:** Captures blackened charcoal ($V < 82,\; \text{ExG} < 8$) and achromatic grey wood ash ($S < 48,\; |R - G| < 16,\; \text{ExG} < 6$), excluding roads, water, and sky.
* **Net Dipole Vector:**
  $$\mathbf{F} = \sum_{\mathbf{p} \in \mathcal{A}} \bigl(W_{\text{fuel}}(\mathbf{p}) - W_{\text{burn}}(\mathbf{p})\bigr)\, \exp\!\left(-\frac{d(\mathbf{p}, M_{\text{fire}})}{0.65\,R_{\text{outer}}}\right) \frac{\mathbf{p} - \mathbf{c}}{\|\mathbf{p} - \mathbf{c}\|}$$
  Pixels on the burned side ($\hat{\mathbf{u}}$ pointing backward, $W_{\text{burn}} > 0$) contribute $-W_{\text{burn}}\hat{\mathbf{u}} = +W_{\text{burn}}(-\hat{\mathbf{u}})$, constructively reinforcing the forward pull $+W_{\text{fuel}}\hat{\mathbf{u}}$ toward unburned vegetation.
* **Temporal Stabilization:** Compensated by inter-frame homography yaw $\Delta\phi$, filtered through a **$5.0^\circ$ angular deadband**, circular EMA ($\alpha = 0.08$), **$2.0^\circ/\text{frame}$ rate limiter**, and **$12^\circ$ compass hysteresis**.

### 3.2 Multi-Step Advected Forward Risk Zone & HLZ Exclusion (`src/analysis/hlz_analyzer.py`)
Rather than pasting a rigid triangle at a single centroid, `FireSpreadRiskAnalyzer` advects the actual flame front $M_{\text{fire}}$ forward along stabilized unit vector $\hat{\mathbf{d}}$ over progressive reach fractions $s_k \in [0.18, 1.0] L_{\text{risk}}$ with lateral conical dilation $r_k = 1.5 + 0.55\, s_k \tan(26^\circ)$. The resulting `risk_zone_mask` is subtracted from `HLZAnalyzer`'s candidate `safe_mask`:

$$M_{\text{safe}} = M_{\text{open}} \land \neg\bigl(M_{\text{obstacle}} \lor M_{\text{water}} \lor M_{\text{fire\_buffer}} \lor M_{\text{smoke}} \lor M_{\text{risk\_zone}}\bigr)$$

ensuring the Euclidean $L_2$ distance-transform Safe Zone circle (`H`) never overlaps the advancing fire path.

### 3.3 Pinhole Ray-Plane Georeferencing (`src/mapping/georeferencing.py`)
Given UAV telemetry $(\text{lat}, \text{lon}, h_{\text{AGL}}, \psi, \theta, \phi)$ and camera intrinsics $(\text{FOV}_h, \text{FOV}_v)$, each pixel $(u, v)$ is back-projected into a unit camera ray, rotated into the local East-North-Up (ENU) frame via $\mathbf{R}_{\text{ENU}\leftarrow\text{cam}}(\psi, \theta, \phi)$, and intersected with the ground plane $Z = 0$ to yield metric offsets $(\Delta E, \Delta N)$, dynamic Ground Sample Distance ($\text{GSD}$), and WGS-84 $(\text{lat}, \text{lon})$ coordinates.

---

## 4. Custom Model Performance & Edge Benchmark

### Phase 1 Custom Fire/Smoke Segmentation (`models/trained/fire_seg_v1.pt`)
* **Architecture:** `YOLO11s-seg` (`10.07M` parameters, `32.9 GFLOPs`, `imgsz=640`, `conf=0.35`, `retina_masks=True`)
* **Validation Accuracy:** **Box mAP@50:** `0.749` · **Mask mAP@50:** `0.719`

### Tiered Hardware Profiles & Measured Active VRAM

| Hardware Profile | Target Platform | Input Grid / Compute | Terrain & Living Strategy | Measured Peak Active VRAM |
| :--- | :--- | :---: | :--- | :---: |
| **`edge_nano`** | **Jetson Nano (4 GB, Maxwell `sm_53`)** | `416×416` (`13.9 GFLOPs`, **-57.8%**) | Zero-VRAM Spectral Terrain/Water (`0 MB`), SAHI Off | **101.5 MB** (`0 MB` PyTorch in TRT/ONNX) |
| **`orin_nx`** | **Jetson Orin Nano (8 GB) / Orin NX** | `512×512` (`21.1 GFLOPs`) | SegFormer-B0 (`stride=12`), Single-Pass Living (`stride=6`) | **~245 MB** |
| **`gcs_workstation`** | **Ground Control Station / Laptop GPU** | `640×640` (`32.9 GFLOPs`) | SegFormer-B0 (`stride=10`) + YOLO11s **SAHI** (`stride=5`) | **283.5 – 458.0 MB** |

### PyTorch vs. Zero-PyTorch Edge ONNX Benchmark (`scripts/benchmark_export.py`)
Measured on **NVIDIA GeForce RTX 4070 Laptop GPU** (`opset=17`, `simplify=True`, `FP16`, 10 warmup + 50 timed frames, **including full letterbox preprocessing, NumPy NMS, and `32×160×160` / `32×104×104` prototype mask decoding**):

| Inference Backend / Profile | Execution Provider | Compute | Mean Latency | P95 Latency | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PyTorch (`.pt` `640×640`)** | `cuda:0 (FP16)` | `32.9 GFLOPs` | **10.91 ms** | 11.97 ms | **91.7 FPS** |
| **Zero-PyTorch Edge (`640×640`)** | `ONNXRuntime CUDA (FP16)` | `32.9 GFLOPs` | **18.08 ms** | 18.98 ms | **55.3 FPS** |
| **Jetson Nano Edge (`416×416`)** | `ONNXRuntime CUDA (FP16)` | **`13.9 GFLOPs`** | **11.32 ms** | 12.36 ms | **88.3 FPS** |

---

## 5. Zero-PyTorch NVIDIA Jetson Nano (4 GB) & Orin Edge Deployment

On a **4 GB shared-memory Jetson Nano**, Ubuntu/JetPack reserves ~1.1 GB RAM, and importing desktop `torch` + `transformers` alone consumes ~1.4 GB before loading any model. The **`deploy/jetson/`** package eliminates `torch`, `ultralytics`, `transformers`, and `sahi` completely at runtime (`'torch' in sys.modules == False`):

* **`deploy/jetson/jetson_trt_runtime.py`:** Native **TensorRT 8/10 (`.engine`)** & **ONNX Runtime (`.onnx`)** runner with pure vectorized NumPy YOLO11-seg prototype mask decoding, bounding-box prototype cropping, `LightweightSpectralTerrain` (`< 1.2 ms`, `0 MB VRAM`), and full Nadir-gated Burned → Unburned spread, Forward Risk Zone, and Safe Zone (HLZ) analytics.
* **`deploy/jetson/build_trt_engine.sh`:** Auto-detects Jetson Nano (`sm_53` Maxwell → `416×416` FP16, `512 MB` workspace) vs. Jetson Orin (`sm_87` Ampere → `640×640` FP16/INT8, `2048 MB` workspace), locks `nvpmodel -m 0` + `jetson_clocks`, and builds `.engine` plans via `trtexec`.
* **`deploy/jetson/trt_calibrator.py`:** `IInt8EntropyCalibrator2` calibration cache generator for Jetson Xavier / Orin Tensor Cores & DLA.

```bash
# 1. Export both 416x416 (Jetson Nano) and 640x640 (Orin) FP16 ONNX graphs
python scripts/benchmark_export.py

# 2. Run standalone Zero-PyTorch Edge Mission Pipeline (torch NOT loaded in memory)
python deploy/jetson/jetson_trt_runtime.py \
    --model models/trained/fire_seg_v1_nano416.onnx \
    --source path/to/uav_fire.mp4

# 3. Or run main CLI / GCS under the Jetson Nano 4GB profile (101.5 MB peak VRAM)
python src/pipeline/run_mission.py --profile edge_nano --max-frames 60 --save
```

---

## 6. Repository Structure

```text
wildfire-uav-vision/
├── assets/                          # Animated tactical GIF & high-res showcase figures
├── configs/
│   ├── mission_config.yaml          # Hardware profiles (edge_nano/orin_nx/gcs) & tactical constants
│   ├── fire_seg.yaml                # Phase 1 YOLO11s-seg dataset configuration
│   └── fire_seg_v2.yaml             # High-res 960px segmentation training configuration
├── deploy/
│   └── jetson/
│       ├── jetson_trt_runtime.py    # Zero-PyTorch TensorRT/ONNX YOLO11-seg + Spectral Terrain runner
│       ├── build_trt_engine.sh      # SoC-aware trtexec builder (Maxwell sm_53 FP16 / Orin sm_87 INT8)
│       ├── trt_calibrator.py        # IInt8EntropyCalibrator2 calibration generator for Jetson Orin
│       └── README.md                # Jetson Nano (4 GB) & Orin deployment documentation
├── models/
│   └── trained/
│       └── fire_seg_v1.pt           # Custom-trained YOLO11s-seg wildfire weights (19.6 MB)
├── scripts/
│   ├── benchmark_export.py          # ONNX FP16 exporter & PyTorch vs ORT latency benchmark
│   ├── bbox_to_sam2_seg.py          # SAM 2.1 auto-labeling pipeline (BBox -> polygon masks)
│   ├── mask_to_yolo_seg.py          # Binary PNG mask -> normalized YOLO11-seg polygon converter
│   ├── merge_datasets.py            # Multi-source wildfire dataset harmonizer
│   └── prepare_v2_dataset.py        # Dataset hygiene & split preparation utility
├── src/
│   ├── config.py                    # YAML loader, device resolver & cache directory guard
│   ├── detection/
│   │   ├── fire_detector.py         # FP16 YOLO11s-seg wrapper + dual-threshold smoke veto mask
│   │   ├── living_detector.py       # YOLO11s + SAHI aerial target detector & false-positive filter
│   │   ├── terrain_segmenter.py     # SegFormer-B0 terrain masks + hybrid optical/semantic water
│   │   └── emo_fire_spread.py       # Phase 1 standalone baseline demo script
│   ├── analysis/
│   │   ├── spread_risk_analyzer.py  # NadirViewClassifier + Burned->Unburned dipole & Risk Zone
│   │   └── hlz_analyzer.py          # Hysteresis-locked Safe Zone (HLZ) L2 distance transform
│   ├── mapping/
│   │   ├── georeferencing.py        # Pinhole ray-plane ENU/WGS-84 projector & dynamic GSD
│   │   └── tactical_map.py          # Shaded-relief 2D Map, WorldGeoMapper & VisualMosaicMapper
│   ├── pipeline/
│   │   ├── mission_engine.py        # Unified MissionEngine orchestrator & aerospace HUD renderer
│   │   └── run_mission.py           # CLI mission runner (.mp4 side-by-side video + .json report)
│   ├── training/
│   │   ├── train_fire_seg.py        # YOLO11s-seg training pipeline with UAV wildfire augmentations
│   │   └── train_fire_seg_v2.py     # High-resolution 960px training pipeline
│   └── ui/
│       └── gcs_app.py               # Dark-mode Streamlit Ground Control Station + Esri Satellite GIS
├── tests/
│   ├── test_jetson_edge.py          # 5 Jetson tests (NumPy seg decode, Zero-PyTorch isolation, ONNX IoU)
│   └── test_pipeline_smoke.py       # 10 unit & E2E smoke tests (Nadir, Dipole, HLZ, Water, Mapping)
├── .github/workflows/ci.yml         # Automated GitHub Actions CI across Python 3.11 & 3.12
├── pyproject.toml                   # Project metadata & pytest configuration
├── requirements.txt                 # Production runtime dependencies
└── LICENSE                          # MIT License
```

---

## 7. Quickstart & Usage

### 1. Installation
```bash
git clone https://github.com/ismailnakas/wildfire-uav-vision.git
cd wildfire-uav-vision
pip install -r requirements.txt
```
*(Custom wildfire weights `models/trained/fire_seg_v1.pt` are included directly in the repository; `yolo11s.pt` and `nvidia/segformer-b0-finetuned-ade-512-512` are fetched automatically on first run.)*

### 2. Launch Interactive Ground Control Station (GCS)
```bash
streamlit run src/ui/gcs_app.py
```
* Upload any UAV `.mp4 / .avi / .mov` video or select a clip from `test_videos/`.
* Toggle **Nadir-Only Spread & Safe Zone Gating**, switch live between **2D Shaded Cartographic Map**, **GPS World Radar (ENU)**, and **Homography Orthophoto Mosaic**, inspect **Esri World Imagery satellite GIS polygons**, and download timestamped `.mp4` + `.json` mission reports.

### 3. Run Headless CLI Mission
```bash
# Process a UAV wildfire video and export side-by-side (HUD + Cartographic Map) MP4 & JSON telemetry
python src/pipeline/run_mission.py --source path/to/uav_fire.mp4 --conf 0.35 --alt-m 120 --save

# Quick 45-frame verification run on default test_videos/ directory
python src/pipeline/run_mission.py --max-frames 45 --save
```

### 4. Export ONNX Model & Run GPU Benchmark
```bash
python scripts/benchmark_export.py
```

---

## 8. Automated Testing & Verification

Run the full 15-test unit, Zero-PyTorch edge isolation, and end-to-end smoke suite via `pytest`:

```bash
pytest -v
```

Covered verification assertions (`15/15 PASS`):
* `test_zero_pytorch_subprocess_isolation` — Subprocess verification that `deploy/jetson` + Nadir/Spread/HLZ tactical stack executes end-to-end with `torch`, `ultralytics`, `transformers`, and `sahi` explicitly blocked.
* `test_yolo11_seg_numpy_decoder_box_cropping_and_nms` & `test_onnx_parity_with_pytorch_when_exported` — Pure NumPy prototype mask decoding, letterbox unpadding, box-crop bleed suppression, and `IoU ≥ 0.88` parity against PyTorch `fire_seg_v1.pt`.
* `test_lightweight_spectral_terrain_water_smoke_veto_and_clearings` & `test_hardware_profile_edge_nano_skips_heavy_models` — Zero-VRAM spectral terrain/water validation and `< 350 MB` (`101.5 MB` measured) active VRAM enforcement.
* `test_nadir_view_classifier_gates_oblique_sky_indoor_and_night` — Nadir vs. horizon-sky / indoor / shallow-gimbal classification with temporal hysteresis.
* `test_fire_spread_risk_burned_to_unburned_dipole_and_angular_stability` — Charcoal/ash repulsion + green canopy attraction, forward risk sector placement, `≤ 2°/frame` angular rate limit, and oblique suppression.
* `test_hlz_analyzer_excludes_forward_risk_zone_and_gates_oblique` — Safe Zone (`HLZ`) avoidance of forward risk sector and oblique deactivation.
* `test_hlz_hysteresis_lock_prevents_jumping` — Spatial lock stability across competing clearings.
* `test_georeferencer_nadir_oblique_and_footprint` — Pinhole ENU/WGS-84 ray-plane projection, 4-corner FOV footprint, and altitude-linear GSD scaling.
* `test_living_detector_aerial_false_positive_filters` — Geometric box-area bounds and sky/smoke/flame semantic overlap rejection.
* `test_water_refinement_rejects_smoke_and_detects_lake` — Smoke-plume false-water veto (`0 px` false alarm) alongside true lake extraction.
* `test_cartographic_map_world_radar_and_autocropped_mosaic` — Shaded-relief `640×520` cartographic rendering, ENU radar, and auto-cropped mosaic coverage (`> 85%` active fill).
* `test_mission_engine_synthetic_end_to_end` & `test_mission_engine_real_uav_video_30_frames` — Full multi-model pipeline execution, JSON/MP4 artifact generation, and `< 7.5 GB` VRAM assertion.

---

## 9. Roadmap

* **Closed-Loop MAVLink / ArduPilot SITL Telemetry:** Drop-in replacement of `SimulatedTelemetryProvider` with live `pymavlink` `GLOBAL_POSITION_INT`, `ATTITUDE`, and `MOUNT_ORIENTATION` messages.
* **Synchronized EO + LWIR Thermal Fusion:** Combining `fire_seg_v1` optical segmentation with radiometric LWIR hotspot detection to see active ember fronts through dense smoke canopies.
* **NVIDIA Jetson Orin TensorRT Engine:** Direct deployment of `fire_seg_v1.onnx` under TensorRT FP16/INT8 with DeepStream GStreamer pipelines.

---

## 📄 License

Released under the [MIT License](LICENSE). Copyright © 2026 İsmail Nakaş.

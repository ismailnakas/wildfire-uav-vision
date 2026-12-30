# ⚡ NVIDIA Jetson Nano (4 GB) & Jetson Orin Edge Deployment Guide

Standard desktop Python vision stacks (`PyTorch` + `Ultralytics` + `HuggingFace Transformers` + `SAHI`) consume **~1.4+ GB of host RAM** on import alone — leaving insufficient headroom on a **4 GB shared-memory NVIDIA Jetson Nano** where Ubuntu/JetPack reserves ~1.1 GB.

This directory provides a **Zero-PyTorch Embedded Flight-Computer Runtime** (`jetson_trt_runtime.py`) that executes the full wildfire tactical perception & decision loop using **only `TensorRT` (or `ONNX Runtime`), `OpenCV`, and `NumPy`**.

---

## 📊 Tiered Hardware Profiles

| Profile | Target Flight Computer | Input Grid | Terrain / Water Engine | Living Targets | Total Process RAM / VRAM |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`edge_nano`** | **Jetson Nano (4 GB, Maxwell `sm_53`)** | `416×416` FP16 | Zero-VRAM Spectral/Texture (`< 1.2 ms`) | Off / Single-Pass | **~220 MB Total RAM** (`0 MB` PyTorch) |
| **`orin_nx`** | **Jetson Orin Nano (8 GB) / Orin NX** | `512×512` FP16/INT8 | SegFormer-B0 (`stride=12`) or Spectral | Single-Pass FP16 | **~275 MB Active VRAM** |
| **`gcs_workstation`** | **Ground Control Station / Laptop GPU** | `640×640` FP16 | SegFormer-B0 + Hybrid Water (`stride=10`) | YOLO11s + SAHI | **~285 – 458 MB Active VRAM** |

---

## 🚀 Deployment Steps on Jetson

### 1. Export `416×416` (Jetson Nano) & `640×640` (Orin) ONNX Graphs
On your development workstation:
```bash
python scripts/benchmark_export.py --export-nano
```
This produces:
* `models/trained/fire_seg_v1_nano416.onnx` (`416×416` FP16 — tailored for Jetson Nano 4 GB)
* `models/trained/fire_seg_v1.onnx` (`640×640` FP16 — tailored for Jetson Orin / Workstation)

### 2. Compile Native TensorRT `.engine` on Jetson (`trtexec`)
Copy the `.onnx` file to your Jetson device and run:
```bash
chmod +x deploy/jetson/build_trt_engine.sh

# On Jetson Nano 4 GB (auto-detects Maxwell sm_53, 512 MB workspace, FP16):
sudo ./deploy/jetson/build_trt_engine.sh models/trained/fire_seg_v1_nano416.onnx models/trained/fire_seg_nano416.engine fp16

# On Jetson Orin Nano / Orin NX (Ampere sm_87, FP16 or INT8):
sudo ./deploy/jetson/build_trt_engine.sh models/trained/fire_seg_v1.onnx models/trained/fire_seg_orin640.engine fp16
```

### 3. Run Zero-PyTorch Tactical Mission Loop
`jetson_trt_runtime.py` decodes YOLO11-seg prototype masks (`32×104×104` / `32×160×160`), crops instance boxes, vetoes smoke false alarms, estimates spectral water/clearings, gates oblique camera views, and computes the **Burned-Scar → Unburned-Fuel spread vector, Forward Risk Zone, and Safe Zone (HLZ)** with **`torch` completely absent from `sys.modules`**:

```bash
python deploy/jetson/jetson_trt_runtime.py \
    --model models/trained/fire_seg_nano416.engine \
    --source test_videos/wildfire_test.f397.mp4
```

You can also activate the `edge_nano` or `orin_nx` hardware profile inside the main CLI or Streamlit GCS UI:
```bash
python src/pipeline/run_mission.py --profile edge_nano --max-frames 60 --save
```

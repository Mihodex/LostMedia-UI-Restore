# LostMedia-UI-Restore

**Open-Source 1:1 Video Overlay Removal & Restoration Benchmark for Chinese Lost Media Digital Preservation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20TF32-orange.svg)](https://pytorch.org/)
[![Non-Profit Community](https://img.shields.io/badge/Community-Non--Profit%20Archival-teal.svg)](#about-the-community)

> **中文简介**：面向**中文失传媒体（Chinese Lost Media）非盈利数字保存**的 **1:1 原分辨率视频去叠层/去 UI 复原框架与评测基准**。针对已停服/绝版客户端录屏、早期历史实机归档视频中普遍存在的半透明暗幕、顶部角标、交互选项药丸与右下角水印/UID，提供可复现的 `synthetic + paired` 双模式评测基准与单张消费级 8GB 显卡可运行的 1:1 复原管线，最终目标为社区沉淀一个 **`<1B` 参数的轻量时序视频修复模型或混合解决方案**。

---

## About the Community

This project is initiated by volunteer members of the **Chinese Lost Media Wiki (中文失传媒体维基)** enthusiast community (non-profit, volunteer-driven). Many historical Chinese online-client recordings, defunct event sequences, and early gameplay archives only survive as screen captures containing burned-in player HUDs, semi-transparent dialogue scrims, and user IDs.

Because volunteer archivists operate on consumer hardware (e.g., a single 8GB GPU) and cannot afford commercial cloud rendering, our goal is to build an **open, reproducible benchmark** and a **lightweight (`<1B` parameter) temporally-coherent restoration solution** that preserves archival fidelity without distorting native subtitles or introducing AI hallucination artifacts.

---

## Architecture

```mermaid
flowchart LR
    A["Archival 1080p24 Capture"] --> B["Stage 0: scan_ui.py<br/>2fps Coarse Scan + 24fps ±12f Fade Backtrack"]
    B --> C["Stage 1: restore.py + r4_bar.py<br/>Analytical Unblend + Bar-Only 1:1 Fixed-Shape Cache"]
    C --> D{"Opaque Overlay / Choice Pill?"}
    D -- "Same Camera Verified" --> E["Clean-Frame Borrow<br/>+ Ring Illumination Match + Smoothstep Feather"]
    D -- "Camera Cut / Moving FG" --> F["1:1 Tight-Pill Big-LaMa<br/>(240f Streaming, ~1.5 GB RAM)"]
    E --> G["Stage 2: verify_ui.py & benchmark.py<br/>PSNR/SSIM, ROI-PSNR, Seam-Grad, tL1"]
    F --> G
```

---

## Reproducible Benchmark (`src/benchmark.py`)

We provide a zero-bloat dual-mode benchmark supporting both:
- **`--mode synthetic`**: Deterministic synthetic archival overlays (semi-transparent bottom scrim `α ≤ 0.52`, opaque top-left icons, opaque right-side choice pills, bottom-right UID) with fixed random seed (`2026`) so anyone can reproduce baseline numbers immediately.
- **`--mode paired`**: Real pixel-aligned ground-truth evaluation for `(UI-ON, UI-OFF)` toggle captures (upcoming community dataset release under non-profit research-only licensing).

### Measured Baseline Results (1920×1080, `n=4` real archival scenes, RTX 4060 8GB)

| Method | PSNR↑ (dB) | SSIM↑ | ROI-PSNR↑ (dB) | ROI-L1↓ | Seam-Grad↓ | tL1↓ | Outside-Max↓* | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Passthrough (UI Occluded) | 20.13 | 0.9618 | 8.35 | 76.31 | 1.65 | 61.00 | 112.25 | 659 fps |
| OpenCV Telea | 23.57 | 0.9770 | 18.25 | 19.38 | 7.10 | 29.18 | 112.25 | 9.13 fps |
| **Big-LaMa 1:1 (Single-Frame)** | **23.68** | **0.9792** | **19.22** | **16.35** | **5.07** | **24.23** | **112.25** | **0.65 fps** *(5.5–13.2 fps w/ fixed-shape cache)* |

*\*Note on `Outside-Max = 112.25`*: Pure opaque-mask inpainting does **not** remove the semi-transparent bottom dark scrim outside the opaque UI mask—quantitatively demonstrating why combining **analytical inverse-alpha unblending (`r4_bar.py`)** with **temporally coherent opaque inpainting** is essential.

### Visual Comparison (Synthetic Choice-Pill ROI, 1:1 Crop)
![Synthetic Benchmark Strip](assets/benchmark_synthetic_strip.jpg)

### Real-World 1:1 Archival Restoration Proofs
![1:1 Archival UI Removal](assets/demo_1to1_ui_removal.png)
![Multi-Scene Choice Removal](assets/demo_choice_removal.jpg)

---

## Core Research Challenge (`<1B` Model Roadmap)

Single-frame 1:1 Big-LaMa lacks cross-frame temporal constraints, producing subtle texture drift (`tL1 = 24.23`) and boundary softness (`Seam-Grad = 5.07`) whenever opaque UI overlaps swaying cloth, hair, or foliage across moving shots.

Our open research goal is to develop a **`<1B` parameter, 8GB-VRAM streaming hybrid architecture** combining:
1. Analytical inverse-alpha separation for semi-transparent overlays,
2. Motion-compensated temporal feature propagation for opaque occlusions,
3. Reasoning/vision-guided per-shot routing and automated perceptual QA.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run reproducible synthetic restoration benchmark
python -m src.benchmark --mode synthetic --inputs clean_0.png clean_1.png --lama-pt path/to/big-lama.pt --out-dir ./bench_out

# 2. Run paired ground-truth benchmark (UI-ON vs UI-OFF toggle captures)
python -m src.benchmark --mode paired --inputs ./ui_on/*.png --gt-dir ./ui_off --lama-pt path/to/big-lama.pt --out-dir ./bench_paired

# 3. Stage 0: Pre-scan raw 1080p capture for UI/choice intervals & ±12f fade-in boundaries
python -m src.scan_ui --episode SAMPLE --sources raw_capture.mkv --out-dir ./out_scan

# 4. Stage 2: Verify UI residue & optical-flow continuity
python -m src.verify_ui restored_output.mp4 --mode clip --allow-no-flow
```

## License

Code is released under the [MIT License](LICENSE). Community archival test clips (when published) are provided strictly for **non-profit digital preservation and open research benchmarking**.

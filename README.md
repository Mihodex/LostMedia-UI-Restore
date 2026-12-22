# LostMedia-UI-Restore

**Open-Source 1:1 Video Overlay Removal, Lightweight `1.11M` Temporal Pilot Model & Real Paired Ground-Truth Benchmark for Chinese Lost Media Digital Preservation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20TF32-orange.svg)](https://pytorch.org/)
[![Pilot Model: 1.11M Params](https://img.shields.io/badge/Pilot%20Model-1.11M%20Params%20(4.4MB)-purple.svg)](#self-trained-111m-pilot-model--1b-improvement-roadmap)
[![Non-Profit Community](https://img.shields.io/badge/Community-Non--Profit%20Archival-teal.svg)](#about-the-community)

> **核心宣言**：通过游戏原生 UI 切换获取真实像素对齐的遮挡与无遮挡画面对，为研究**半透明 UI 去除及背景保真重建**提供可复现的非营利科研基准，目标是面向中文失传媒体（Chinese Lost Media）数字保存志愿者沉淀一个 **`<1B` 参数、单张 8GB 消费级显卡可跑的轻量时序修复方案**。

### Real Pixel-Aligned Ground-Truth Visual Proof (`UI-ON | Real GT | Big-LaMa 1:1 | Ours Hybrid`)
![Real Paired 4-Panel Benchmark](assets/benchmark_paired_4panel.jpg)
*Top: Full 1080p archival scene. Bottom: 1:1 native zoom on real opaque choice pill + semi-transparent dark scrim over carved stone balustrade. Single-frame Big-LaMa blurs structural stonework into gray fog; our analytical unblending + tight-mask hybrid preserves stonework details inside the scrim (`ROI-PSNR +0.45 dB`, `ROI-L1 -1.51`), while exposing the exact remaining research gap (learned spatial alpha & temporal alignment).*

---

## Research & Compute Request (90-Day Open Milestone Plan)

We are a non-profit volunteer archival group (**Chinese Lost Media Wiki**) operating on a single consumer **RTX 4060 (8GB VRAM)** with no commercial funding. Full details are in [docs/RESEARCH_APPLICATION_BRIEF.md](docs/RESEARCH_APPLICATION_BRIEF.md).

| Item | Concrete Need / Deliverable |
|---|---|
| **Requested Support** | Research API credits (automated failure-mode diagnosis, per-shot routing, perceptual QA) and/or sponsored GPU runs (~250 A100/H100 GPU-hours: **~140h** `<1B` temporal model training + **~80h** alpha-matte & flow ablations + **~30h** full-episode evaluation) |
| **Current 8GB Bottleneck** | Cannot train multi-frame optical-flow + diffusion/transformer architectures (`>50M` params) at 1080p on 8GB VRAM; forced into single-frame 1:1 Big-LaMa or tiny `1.11M` patch CNN |
| **Day 30 Milestone** | Expand `Pilot Benchmark v0.1` (`n=6` in repo, 47 extracted) → **50+ diverse paired `(UI-ON, UI-OFF)` 1080p video sequences** under non-profit research license |
| **Day 60 Milestone** | Train & open-source **v0.2 Hybrid Model (`50M–300M` params, `<1B`)**: learned spatial alpha-matte branch + optical-flow-warped temporal propagation |
| **Day 90 Acceptance Target** | On real paired benchmark: **`ROI-PSNR ≥ 24.0 dB`**, **`Seam-Grad ≤ 3.5`**, **`Outside-Max ≤ 10`**, runnable at **`≥ 8 fps` on a single 8GB GPU** |

---

## Clear 4-Step Workflow (How the Pipeline Actually Runs)

```mermaid
flowchart LR
    S0["Step 0: UI & Fade Scan<br/>src/scan_ui.py<br/>2fps scan + 24fps ±12f backtrack"] --> S1["Step 1: Semi-Transparent Unblend<br/>src/r4_bar.py<br/>Analytical inverse-alpha on dark scrim"]
    S1 --> S2["Step 2: Opaque Overlay Removal<br/>src/restore.py + src/model_pilot.py<br/>Same-camera borrow OR 1:1 neural inpaint"]
    S2 --> S3["Step 3: Objective 1:1 QA & Bench<br/>src/verify_ui.py + src/benchmark.py<br/>PSNR/SSIM, ROI-PSNR, Seam-Grad, tL1"]
```

1. **Step 0 (`src/scan_ui.py`)**: Scans raw 1080p24 captures on CPU at 2fps (~3 min per 25-min video) to locate opaque choice pills, top-left control icons, overworld HUDs, and pure 0-HUD CG clips; then backtracks **±12 frames at native 24fps** around every choice pill to catch 3–5 frame translucent fade-in/out boundaries.
2. **Step 1 (`src/r4_bar.py`)**: Analytically inverts semi-transparent bottom dialogue scrims while **explicitly excluding crisp native white subtitles** (preventing the "mosaic/censored blur" artifact over moving foreground characters).
3. **Step 2 (`src/restore.py` & `src/model_pilot.py`)**:
   - Checks left-half camera consistency (`mean |Δ| < 7.5`); if static camera, borrows a pre-fade clean frame with local ring illumination matching + smoothstep feathering.
   - On camera cuts / dynamic scenes, falls back to **1:1 native-resolution neural inpainting** with fixed-shape static-context caching (`5.5–13.2 fps` on RTX 4060, `~1.5 GB` peak RAM via 240-frame streaming).
4. **Step 3 (`src/verify_ui.py` & `src/benchmark.py`)**: Runs automated UI-residue, black-frame, and optical-flow checks plus pixel-exact `paired` / `synthetic` restoration benchmarking.

---

## Pilot Benchmark v0.1 (`src/benchmark.py`)

### 1. Real Paired Ground-Truth Evaluation (`data/paired_sample/`, `n=6` real 1920×1080 UI-ON/UI-OFF toggle pairs, RTX 4060 8GB)

- **Capture Protocol**: Recorded via native in-game UI-hide toggle within `0.5–1.0s` on static/near-static shots; frames with network modals or camera drift (`bg_align_l1 > 2.25/255`) are automatically rejected (`data/paired_sample/manifest.json`, alignment `1.00–2.25/255`). 47 total pairs extracted; 6 representative scenes (`21.5 MB` total) are bundled directly in this repo as **Pilot Benchmark v0.1**.

| Method | Params | PSNR↑ (dB) | SSIM↑ | ROI-PSNR↑ (dB) | ROI-L1↓ | Seam-Grad↓ | Outside-Max↓ | Uncached FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Passthrough (UI-ON) | — | 24.34 | **0.9421** | 17.27 | 19.95 | **6.00** | 22.17 | 841.1 |
| OpenCV Telea | — | 24.51 | 0.9302 | 17.44 | 20.45 | 9.57 | 22.17 | 2.06 |
| **Ours-Pilot v0.1 (`model_pilot.py`)** | **1.11M** | 23.60 | 0.8991 | 16.51 | 27.56 | 25.36 | 22.17 | **1.80** |
| Big-LaMa 1:1 (Single-Frame) | ~51M | **25.53** | 0.9367 | 18.48 | 19.11 | 9.06 | 22.17 | 0.41 |
| **Ours-Hybrid (Unblend + Tight 1:1 LaMa)** | **~51M** | 24.64 | 0.9280 | **18.93** | **17.60** | 14.01 | 211.0* | 0.43 |

*\*Key Ablation Finding*: `Ours-Hybrid` achieves the **best occluded-region fidelity (`ROI-PSNR 18.93 dB`, `ROI-L1 17.60`)**, suggesting that decoupling semi-transparent unblending from tight opaque inpainting is effective on this pilot set—while its `Outside-Max = 211.0` quantitatively highlights why a **hardcoded fixed scrim curve** over-brightens non-scrim pixels and should be replaced by a **learned spatial alpha predictor**.

### 2. Deterministic Synthetic Benchmark (`--mode synthetic`, `n=4` 1920×1080 scenes, `seed=2026`)

| Method | PSNR↑ (dB) | SSIM↑ | ROI-PSNR↑ (dB) | ROI-L1↓ | Seam-Grad↓ | tL1↓ |
|---|---:|---:|---:|---:|---:|---:|
| Passthrough (UI Occluded) | 20.13 | 0.9618 | 8.35 | 76.31 | 1.65 | 61.00 |
| OpenCV Telea | 23.57 | 0.9770 | 18.25 | 19.38 | 7.10 | 29.18 |
| Big-LaMa 1:1 (Single-Frame) | 23.68 | 0.9792 | 19.22 | 16.35 | 5.07 | 24.23 |

---

## Self-Trained `1.11M` Pilot Model & `<1B` Improvement Roadmap

We include our own self-trained **`1.11M`-parameter (`4.4 MB`) 3-Frame Temporal Fusion U-Net** ([src/model_pilot.py](src/model_pilot.py) + [weights/pilot_temporal_unet_1.1M.pt](weights/pilot_temporal_unet_1.1M.pt)) trained on a single RTX 4060 (8GB) as an honest, runnable starting point:
- **Design**: Takes 12 channels `(cur_masked_RGB, cur_mask, prev_RGB, prev_mask, next_RGB, next_mask)` and predicts occlusion-gated softmax fusion weights across `(generated_RGB, prev_RGB, next_RGB)`. Runs **4.4× faster** than uncached Big-LaMa (`1.80 fps` vs `0.41 fps`).
- **4 Concrete Improvement Directions (v0.1 `1.11M` → v0.2 `<1B`)**:
  1. **Explicit Optical-Flow Feature Warping**: Pilot v0.1 concatenates unaligned `t-1 / t / t+1` frames, causing blur on camera pans (`>15px/frame`). Adding lightweight RAFT/SpyNet flow warping into the temporal fusion head directly fixes dynamic-background ghosting.
  2. **Learned Spatial Alpha-Matte Head (`I = (1-α)B + αF`)**: Replaces our fixed bottom-scrim curve with a per-pixel `(α, F)` prediction head trained on our real paired `(UI-ON, UI-OFF)` captures—targeting `Outside-Max` over-brightening and aiming to preserve fine stonework/cloth texture under semi-transparent UI.
  3. **Scale Capacity (`1.11M → 50M–300M`, strictly `<1B`) with Perceptual + Gradient Loss**: Pilot v0.1's `Seam-Grad = 25.36` stems from pure L1 training on tiny `192×96` synthetic patches. Scaling to a multi-scale Fourier/Transformer bottleneck (`<1B`) with adversarial/LPIPS + boundary-gradient loss targets substantial reduction in patch seams.
  4. **Multimodal/Reasoning Per-Shot Router & Perceptual QA**: Automatically routes each shot among *static borrow*, *analytical unblend*, *flow-guided temporal propagation*, or *editorial cut* when opaque occlusion exceeds 1s over moving foregrounds.

---

## One-Command Quickstart (Runnable Out-of-the-Box on Bundled Repo Data)

No external downloads are required to reproduce `Passthrough`, `OpenCV Telea`, and `Ours-Pilot (1.11M)` immediately on our bundled real data:

```bash
pip install -r requirements.txt

# 1. Reproduce Real Paired Ground-Truth Benchmark on bundled 6 pairs (CPU/GPU, ~0.8 GB VRAM)
python -m src.benchmark --mode paired \
  --inputs data/paired_sample/ui_on/*.png \
  --gt-dir data/paired_sample/ui_off \
  --out-dir ./out_paired_bench

# 2. (Optional) Include Big-LaMa 1:1 baseline (download big-lama.pt from https://github.com/enesmsahin/simple-lama-inpainting)
python -m src.benchmark --mode paired \
  --inputs data/paired_sample/ui_on/*.png \
  --gt-dir data/paired_sample/ui_off \
  --lama-pt ./weights/big-lama.pt \
  --out-dir ./out_paired_lama

# 3. Stage 0: Scan bundled real 12s dynamic story video clips (night + daylight camera cuts)
python -m src.scan_ui --episode DEMO \
  --sources data/unpaired_video_sample/sample_story_01_12s.mp4 data/unpaired_video_sample/sample_story_02_12s.mp4 \
  --out-dir ./out_scan

# 4. Stage 2: Run full UI residue + optical-flow verification gate
python -m src.verify_ui data/unpaired_video_sample/sample_story_01_12s.mp4 --mode clip --flow
```

---

## About the Community & Licensing

Initiated by volunteer members of the **Chinese Lost Media Wiki (中文失传媒体维基)** non-profit community to preserve unrecoverable Chinese online-client recordings and historical screen-captured archives.  
- **Code & Pilot Weights (`1.11M`)**: Released under the [MIT License](LICENSE).
- **Bundled Archival Sample Media (`data/`)**: Provided strictly for **non-profit digital preservation and open research benchmarking**.

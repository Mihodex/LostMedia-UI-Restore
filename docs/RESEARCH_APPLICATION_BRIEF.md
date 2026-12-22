# Non-Profit Research & Compute Application Brief — LostMedia-UI-Restore

> **Applicable Programs**: GPT-Ada / Voyager / OpenAI Researcher Access Program / Community Compute Grants.  
> **Usage**: Copy the English section directly into application forms; replace `<YOUR_GITHUB_URL>` after pushing.

---

## English Application Statement (Ready to Submit)

**Project Name**: LostMedia-UI-Restore — Open Benchmark & `<1B` Lightweight Temporal Restoration for Chinese Lost Media Archival Video  
**Organization / Affiliation**: Volunteer Member, Chinese Lost Media Wiki (Non-Profit Community Digital Preservation Group)  
**Repository**: https://github.com/Mihodex/LostMedia-UI-Restore

**1. Public-Interest Mission & Problem**  
As volunteer members of the Chinese Lost Media Wiki community, we work on preserving historical Chinese online-client recordings, defunct event sequences, and unrecoverable screen-captured archives. Many surviving archival recordings are degraded by burned-in player HUDs, semi-transparent dialogue scrims, interactive overlays, and user IDs. Restoring these recordings cleanly at native 1080p—without blurring native subtitles or hallucinating false details—is a practical computer vision problem directly serving non-profit cultural preservation.

**2. Open Code & Quantitative Baseline Built So Far**  
We have open-sourced our 1:1 native-resolution restoration pipeline and reproducible dual-mode benchmark (`src/benchmark.py`), runnable on a single consumer GPU (RTX 4060, 8GB VRAM):
- **Stage 0 Overlay & Fade-Boundary Scanner (`src/scan_ui.py`)**: 2fps CPU coarse scan + 24fps ±12f boundary backtracking to pinpoint translucent fade-in/out frames.
- **1:1 Hybrid Restoration (`src/restore.py`, `src/r4_bar.py`)**: Analytical inverse-alpha unblending for semi-transparent scrims + fixed-shape static-context caching (`5.5–13.2 fps` at 1080p, `~1.5 GB` peak RAM via 240-frame streaming) + camera-verified frame borrowing / 1:1 tight-pill Big-LaMa fallback.
- **Real Paired Ground-Truth Benchmark (`data/paired_sample/`, `n=6` real 1920×1080 UI-ON/UI-OFF toggle pairs, alignment `1.00–2.25/255`)**: Evaluated directly against real pixel-aligned UI-OFF ground truth, single-frame Big-LaMa 1:1 gains only `+1.21 dB` in `ROI-PSNR` (`17.27 → 18.48 dB`) while *worsening* boundary gradient jump (`Seam-Grad: 6.00 → 9.06`) and degrading full-frame `SSIM` (`0.9421 → 0.9367`) because opaque inpainting blurs background textures under semi-transparent scrims instead of separating alpha.
- **Reproducible Synthetic Benchmark (`src/benchmark.py`)**: On synthetic 1080p archival overlays (`seed=2026`), single-frame Big-LaMa achieves `ROI-PSNR = 19.22 dB`, `Seam-Grad = 5.07`, `tL1 = 24.23`, and leaves semi-transparent scrims unhandled outside opaque masks (`Outside-Max = 112.25`).
- **Open Non-Profit Licensing**: 6 curated real pairs are already included in the repository (`<25 MB` total), with 47+ extracted real pairs available under non-profit research/benchmark licensing.

**3. What We Are Requesting & Expected Deliverable**  
Because we are a non-profit volunteer group unable to fund large-scale commercial compute, we respectfully apply for **research API credits / experimental evaluation access (or sponsored experiment runs)**. Our concrete goal is to design and openly release a **`<1B` parameter, single-8GB-GPU deployable solution** (combining analytical inverse-alpha, temporal feature propagation, and multimodal/reasoning-guided per-shot restoration routing & perceptual QA) so community archivists worldwide can restore lost screen-captured media naturally and reproducibly.

---

## 中文申请说明（参考对照）

**项目名称**：LostMedia-UI-Restore —— 面向中文失传媒体数字保存的 1:1 视频去叠层评测基准与 `<1B` 轻量修复方案  
**身份说明**：中文失传媒体维基（Chinese Lost Media Wiki）民间非盈利爱好者社团成员。  

**核心诉求与诚实说明**：  
- 我们正在对绝版在线客户端与早期录屏等中文失传媒体进行数字修复与保存，并已开源 1:1 原分辨率复原代码与可复现双模式基准（`src/benchmark.py`，含实测基线：`Big-LaMa 1:1` 虽将遮挡区 `ROI-PSNR` 从 `8.35 dB` 提至 `19.22 dB`，但边界梯度跳变 `Seam-Grad=5.07` 与时序残差 `tL1=24.23` 在动态前景下仍不够自然）。
- 作为非盈利民间社团，我们无力承担高额商业算力费用，但愿意提供**非盈利科研与开源基准授权的真实「开/关 UI」像素对齐配对样本**；希望申请实验代跑或 API Key 科研支持，最终沉淀一个 **`<1B` 参数、单张 8GB 消费级显卡可跑的轻量时序修复模型或混合方案**并开源回馈社区。

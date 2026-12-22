"""src/benchmark.py — Dual-Mode (Synthetic + Paired) Image/Video UI Restoration Benchmark.

Implements the LostMedia-UI-Restore evaluation suite:
  - Mode 1 (`--mode synthetic`): Deterministic synthetic overlay benchmark (semi-transparent dark scrim,
    opaque choice pills, corner badge, crisp white subtitles) on any clean 1080p images/video.
  - Mode 2 (`--mode paired`): Real pixel-aligned ground-truth benchmark for UI-ON vs UI-OFF paired captures.

Core Metrics:
  - PSNR (dB, higher better) / SSIM (0..1, higher better): Full-frame fidelity
  - ROI-PSNR (dB, higher better) / ROI-L1 (0..255, lower better): Strictly inside UI occlusion mask
  - Seam-Grad (lower better): Mask boundary normal-gradient discrepancy vs ground truth
  - Outside-Max (0..255, lower better): Max pixel error outside UI mask (0 = zero collateral corruption)
  - tL1 (lower better, video/multi-frame): Frame-to-frame temporal residual discrepancy vs ground truth
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def compute_ssim_fast(img1: np.ndarray, img2: np.ndarray) -> float:
    """Standard luminance SSIM (Gaussian window 11x11, sigma=1.5) with zero extra dependencies."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
    return float(ssim_map.mean())


def compute_seam_grad(pred: np.ndarray, gt: np.ndarray, mask_bool: np.ndarray) -> float:
    """Measure gradient discontinuity specifically along the 4px boundary band of the UI mask."""
    m_u8 = mask_bool.astype(np.uint8) * 255
    band = (cv2.dilate(m_u8, np.ones((9, 9), np.uint8)) > 0) & (cv2.erode(m_u8, np.ones((5, 5), np.uint8)) == 0)
    if not np.any(band):
        return 0.0
    gp = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gg = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad_p = np.hypot(cv2.Sobel(gp, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gp, cv2.CV_32F, 0, 1, ksize=3))
    grad_g = np.hypot(cv2.Sobel(gg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gg, cv2.CV_32F, 0, 1, ksize=3))
    return float(np.abs(grad_p[band] - grad_g[band]).mean())


def score_frame(pred: np.ndarray, gt: np.ndarray, mask_bool: np.ndarray) -> dict[str, float]:
    diff_all = pred.astype(np.float32) - gt.astype(np.float32)
    mse_all = float(np.mean(diff_all * diff_all))
    psnr_all = 99.0 if mse_all < 1e-6 else float(10.0 * math.log10(65025.0 / mse_all))
    ssim_all = compute_ssim_fast(pred, gt)

    if np.any(mask_bool):
        d_roi = diff_all[mask_bool]
        roi_l1 = float(np.abs(d_roi).mean())
        mse_roi = float(np.mean(d_roi * d_roi))
        roi_psnr = 99.0 if mse_roi < 1e-6 else float(10.0 * math.log10(65025.0 / mse_roi))
    else:
        roi_l1, roi_psnr = 0.0, 99.0

    outside_max = int(np.max(cv2.absdiff(pred, gt)[~mask_bool])) if np.any(~mask_bool) else 0
    seam_grad = compute_seam_grad(pred, gt, mask_bool)
    return {
        "psnr": round(psnr_all, 3),
        "ssim": round(ssim_all, 5),
        "roi_psnr": round(roi_psnr, 3),
        "roi_l1": round(roi_l1, 3),
        "seam_grad": round(seam_grad, 3),
        "outside_max": outside_max,
    }


def compute_tl1(preds: list[np.ndarray], gts: list[np.ndarray], masks: list[np.ndarray]) -> float:
    if len(preds) < 2:
        return 0.0
    vals = []
    for i in range(1, len(preds)):
        m = masks[i] | masks[i - 1]
        if not np.any(m):
            continue
        dp = preds[i].astype(np.float32) - preds[i - 1].astype(np.float32)
        dg = gts[i].astype(np.float32) - gts[i - 1].astype(np.float32)
        vals.append(float(np.abs(dp[m] - dg[m]).mean()))
    return round(float(np.mean(vals)), 3) if vals else 0.0


def synthesize_game_ui(clean_bgr: np.ndarray, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically overlay realistic archival game UI (corner icons, choice pills, UID, dark scrim)."""
    rng = np.random.default_rng(seed)
    h, w = clean_bgr.shape[:2]
    ui = clean_bgr.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    # 1) Semi-transparent bottom dialogue scrim (alpha gradient 0 -> 0.52)
    y_scrim = int(h * 0.78)
    for y in range(y_scrim, h):
        a = 0.52 * ((y - y_scrim) / max(1, h - 1 - y_scrim)) ** 1.3
        ui[y] = np.clip(ui[y].astype(np.float32) * (1.0 - a) + 10.0 * a, 0, 255).astype(np.uint8)

    # 2) Top-left control icons (opaque)
    for cx in [74, 134, 194, 254]:
        cv2.circle(ui, (cx, 48), 20, (235, 232, 224), -1)
        cv2.circle(ui, (cx, 48), 16, (42, 48, 60), 2)
        cv2.circle(mask, (cx, 48), 24, 255, -1)

    # 3) Right-side opaque interactive choice pills (2 stacked pills)
    x0, x1 = int(w * 0.67), int(w * 0.94)
    for py in [int(h * 0.64), int(h * 0.71)]:
        cv2.rectangle(ui, (x0, py - 24), (x1, py + 24), (36, 40, 48), -1)
        cv2.rectangle(ui, (x0, py - 24), (x1, py + 24), (215, 195, 145), 2)
        cv2.circle(ui, (x0 + 26, py), 10, (240, 238, 232), -1)
        cv2.line(ui, (x0 + 50, py), (x0 + 220 + int(rng.integers(0, 80)), py), (242, 240, 236), 4)
        cv2.rectangle(mask, (x0 - 6, py - 30), (x1 + 6, py + 30), 255, -1)

    # 4) Bottom-right UID watermark
    ux0, uy0, ux1, uy1 = int(w * 0.875), int(h * 0.955), int(w * 0.99), int(h * 0.988)
    cv2.putText(ui, "UID: 600000000", (ux0 + 6, uy1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2)
    cv2.rectangle(mask, (ux0 - 4, uy0 - 4), (ux1 + 4, uy1 + 4), 255, -1)

    return ui, (mask > 127)


def run_telea(bgr: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    return cv2.inpaint(bgr, mask_bool.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)


def run_big_lama_1to1(bgr: np.ndarray, mask_bool: np.ndarray, lama_model, device) -> np.ndarray:
    """1:1 native-resolution Big-LaMa applied per connected UI region (zero downscaling!)."""
    out = bgr.copy()
    m_u8 = mask_bool.astype(np.uint8) * 255
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(m_u8, np.ones((25, 25), np.uint8)))
    H, W = bgr.shape[:2]
    for lbl in range(1, n_lbl):
        x, y, bw, bh, area = stats[lbl]
        if area < 50:
            continue
        pad = 48
        y0, y1 = max(0, y - pad), min(H, y + bh + pad)
        x0, x1 = max(0, x - pad), min(W, x + bw + pad)
        crop = out[y0:y1, x0:x1]
        sub_m = (m_u8[y0:y1, x0:x1] > 127).astype(np.float32)
        ch, cw = crop.shape[:2]
        ph, pw = (8 - ch % 8) % 8, (8 - cw % 8) % 8
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            sub_m_p = np.pad(sub_m, ((0, ph), (0, pw)), mode="constant", constant_values=0)
        else:
            sub_m_p = sub_m
        with torch.no_grad():
            pred = lama_model(
                torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device),
                torch.from_numpy(sub_m_p).unsqueeze(0).unsqueeze(0).to(device),
            )[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:ch, :cw]
        pred_bgr = cv2.cvtColor((pred * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        sub_out = out[y0:y1, x0:x1]
        sub_out[sub_m > 0.5] = pred_bgr[sub_m > 0.5]
    return out


def run_benchmark(mode: str, inputs: list[Path], gt_dir: Path | None, lama_pt: Path | None, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gts, uis, masks = [], [], []
    if mode == "synthetic":
        for i, p in enumerate(inputs):
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_AREA)
            ui, m = synthesize_game_ui(im, seed=2026 + i)
            gts.append(im)
            uis.append(ui)
            masks.append(m)
    elif mode == "paired":
        assert gt_dir is not None, "--gt-dir required for paired mode"
        for p in inputs:
            ui = cv2.imread(str(p))
            gt = cv2.imread(str(gt_dir / p.name))
            if ui is None or gt is None:
                continue
            diff = np.mean(np.abs(ui.astype(np.float32) - gt.astype(np.float32)), axis=2)
            m = cv2.dilate((diff > 10.0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 127
            gts.append(gt)
            uis.append(ui)
            masks.append(m)
    assert gts, "No valid benchmark images loaded!"

    methods = ["passthrough", "opencv_telea"]
    lama_model, device = None, None
    if lama_pt and lama_pt.exists() and torch is not None and torch.cuda.is_available():
        device = torch.device("cuda")
        lama_model = torch.jit.load(str(lama_pt), map_location=device).eval()
        # Warmup
        _ = run_big_lama_1to1(uis[0], masks[0], lama_model, device)
        torch.cuda.synchronize()
        methods.append("big_lama_1to1")

    results = {}
    sample_vis = {"gt": gts[0], "ui": uis[0]}
    for meth in methods:
        preds = []
        t0 = time.time()
        for ui, m in zip(uis, masks):
            if meth == "passthrough":
                preds.append(ui.copy())
            elif meth == "opencv_telea":
                preds.append(run_telea(ui, m))
            elif meth == "big_lama_1to1":
                preds.append(run_big_lama_1to1(ui, m, lama_model, device))
        if meth == "big_lama_1to1" and torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t0
        frame_scores = [score_frame(p, g, m) for p, g, m in zip(preds, gts, masks)]
        agg = {k: round(float(np.mean([s[k] for s in frame_scores])), 4) for k in frame_scores[0]}
        agg["tL1"] = compute_tl1(preds, gts, masks)
        agg["fps"] = round(len(preds) / max(1e-4, dt), 2)
        results[meth] = agg
        sample_vis[meth] = preds[0]

    # Save visual comparison strip on the choice-pill ROI (y=620..880, x=1220..1860 -> 640x260)
    crops = []
    for lbl, key in [("Ground Truth", "gt"), ("UI Occluded", "ui"), ("OpenCV Telea", "opencv_telea"), ("Big-LaMa 1:1", "big_lama_1to1")]:
        if key not in sample_vis:
            continue
        c = sample_vis[key][620:880, 1220:1860].copy()
        cv2.putText(c, lbl, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        crops.append(c)
    strip_path = out_dir / "benchmark_synthetic_strip.jpg"
    cv2.imwrite(str(strip_path), np.hstack(crops), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    summary = {"mode": mode, "n_frames": len(gts), "resolution": "1920x1080", "results": results, "strip": str(strip_path)}
    (out_dir / "benchmark_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="LostMedia-UI-Restore Dual-Mode Benchmark")
    ap.add_argument("--mode", choices=["synthetic", "paired"], default="synthetic")
    ap.add_argument("--inputs", nargs="+", required=True, help="Clean images (synthetic) or UI-ON images (paired)")
    ap.add_argument("--gt-dir", default=None, help="Directory of UI-OFF ground-truth images (paired mode)")
    ap.add_argument("--lama-pt", default=None, help="Optional path to big-lama.pt TorchScript weights")
    ap.add_argument("--out-dir", default="./bench_out")
    args = ap.parse_args()
    run_benchmark(
        args.mode,
        [Path(p) for p in args.inputs],
        Path(args.gt_dir) if args.gt_dir else None,
        Path(args.lama_pt) if args.lama_pt else None,
        Path(args.out_dir),
    )


if __name__ == "__main__":
    main()

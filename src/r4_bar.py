"""work/r4_bar.py — Self-contained white-cloth safe inverse-alpha bar repair (decoupled from EP01_PREP)."""
from __future__ import annotations

import cv2 as cv
import numpy as np

cv.setNumThreads(2)
base = np.load("D:/GameRestore/release_candidate/alpha/template.npy").astype("f")


def fit(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Recover local transmission from unprotected rows on both sides of the body."""
    rows = np.r_[855:886:3, 1013:1078:3]
    z = a[rows, ::4].astype("f")
    g = b[rows, ::4].astype("f") + 1.6
    u = z.mean(2)
    v = g.mean(2)
    m = base[rows - 820, ::4]
    ok = (u > 75) & (g.max(2) < 248) & (m > 0.065) & (v - u > 5)
    ok[:, 226:254] = False
    k = (v - u) / (np.maximum(v - 17, 1) * np.maximum(m, 0.05))
    ok &= (k > 0.78) & (k < 1.32)
    if ok.sum() < 120:
        return None
    neutral = (z.max(2) - z.min(2) < 52) & ok
    scale = np.median(k[neutral]) if neutral.sum() > 180 else np.median(k[ok])
    weight = ok.astype("f") + neutral * 5
    def avg(t):
        return cv.GaussianBlur(t.sum(0, keepdims=True).astype("f"), (67, 1), 10)
    r = (avg(k * weight) + scale * 8) / (avg(weight) + 8)
    return cv.resize(np.float32(np.clip(r, 0.88, 1.18)), (1920, 1))[0]


def repair(a: np.ndarray, b: np.ndarray, mode: int = 2, local: bool = False) -> float:
    """Estimate actual inverse gain from the cache below native caption protection."""
    raw = a[1012:1034:2, 520:1400:4, 1].astype("f")
    out = b[1012:1034:2, 520:1400:4, 1].astype("f")
    ok = (raw > 54) & (out < 247) & (out > raw + 5)
    if ok.sum() < 240:
        return 0
    k = ((out - raw) / np.maximum(out - 17, 1) / np.maximum(base[192:214:2, 520:1400:4], 0.08))[ok]
    s = float(np.median(k))
    if not 0.72 < s < 1.34:
        return 0
    s = float(np.clip(s + 0.033, 0.88, 1.18))
    z = a[906:1026, 140:1780]
    g = b[906:1026, 140:1780]
    alpha = base[86:206, 140:1780] * np.float32(s)
    if local:
        f = fit(a, b)
        if f is not None:
            alpha = base[86:206, 140:1780] * f[None, 140:1780]
    y = cv.cvtColor(z, cv.COLOR_BGR2GRAY)
    v = cv.dilate(y, np.ones((3, 3), "uint8"))
    dark = cv.erode(y, np.ones((9, 9), "uint8"))
    ink = ((y > 195) & (cv.subtract(v, dark) > 52)) | ((y > 138) & (cv.subtract(y, cv.blur(y, (9, 9))) > 20))
    if mode == 1:
        ink[:] = False
    preserve = cv.GaussianBlur(cv.dilate(ink.astype("f"), np.ones((3, 3), "uint8")), (5, 5), 0.95)
    preserve[ink] = 1
    if mode == 3:
        val = 255 * np.maximum(0, ((z.astype("f") / 255) ** 2.2 - (1 - (1 - alpha[:, :, None]) ** 2.2) * (17 / 255) ** 2.2)) / (1 - alpha[:, :, None]) ** 2.2
        val = 255 * (val / 255) ** (1 / 2.2)
    else:
        val = (z - 17 * alpha[:, :, None]) / (1 - alpha[:, :, None])
    if local:
        val -= 1.6
    w = np.clip((cv.cvtColor(val, cv.COLOR_BGR2GRAY) - cv.cvtColor(g, cv.COLOR_BGR2GRAY).astype("f") - 5) / 12, 0, 1) * (1 - preserve)
    w *= np.clip((y.astype("f") - 95) / 36, 0, 1)
    if local:
        band = a[900:918, 320:1600].astype("i2")
        chroma = band[:, :, 2] + band[:, :, 1] - 2 * band[:, :, 0]
        m = ((chroma[6:12] - (chroma[:6] + chroma[12:]) * 0.5) > 24) & (band[6:12, :, 1] - (band[:6, :, 1] + band[12:, :, 1]) * 0.5 > 4)
        line = cv.morphologyEx(m.astype("uint8"), cv.MORPH_OPEN, np.ones((1, 14), "uint8"))
        if (line[:, :640] & line[:, 640:][:, ::-1]).sum(1).max() > 32:
            w[:17] = 0
    else:
        ridge = cv.subtract(z[2:5, :, 2], z[2:5, :, 0])
        if (ridge > 60).sum() > 260:
            w[:17] = 0
    w[94:, 770:870] = 0
    w[119:] = 0
    g[:] = cv.blendLinear(g, np.clip(val + 0.5, 0, 255).astype("uint8"), 1 - w, w)
    return s


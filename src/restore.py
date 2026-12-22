"""work/live/restore.py — 1:1 native-resolution GR42 + Big-LaMa + choice/hzj restoration engine.
Distilled from EP06 V3.1 golden candidate (zero 0.5x downscaling, zero native-subtitle wiping).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "work") not in sys.path:
    sys.path.insert(0, str(ROOT / "work"))

import r4_bar  # noqa: E402
import run_edl_clean as edl_clean  # noqa: E402

LAMA_PT = ROOT / "tools/lama/big-lama.pt"
ICON_PATH = ROOT / "assets/templates/choice_icon.png"
FONT_OPPOSANS = r"assets/fonts/subtitle_font.ttf"


def find_ffmpeg() -> str:
    hits = sorted(glob.glob(str(ROOT / ".cache/a02-ffmpeg/*/bin/ffmpeg.exe")))
    if not hits:
        raise FileNotFoundError("ffmpeg.exe not found under .cache/a02-ffmpeg")
    return hits[-1]


def find_ffprobe() -> str:
    hits = sorted(glob.glob(str(ROOT / ".cache/a02-ffmpeg/*/bin/ffprobe.exe")))
    if not hits:
        raise FileNotFoundError("ffprobe.exe not found under .cache/a02-ffmpeg")
    return hits[-1]


def smooth_alpha(mask_u8: np.ndarray, radius: float = 6.0) -> np.ndarray:
    m = (mask_u8 > 127).astype(np.uint8) * 255
    d = cv2.distanceTransform(255 - m, cv2.DIST_L2, 5)
    a = np.clip(1.0 - d / max(1.0, float(radius)), 0.0, 1.0)
    return (a * a * (3.0 - 2.0 * a))[..., None].astype(np.float32)


def detect_choice_mask_tight(bgr: np.ndarray, icon_gray: np.ndarray | None = None) -> np.ndarray:
    """Detect exact choice-box pills in y=520..900, x=1140..1900 at 1:1 native resolution."""
    roi = bgr[520:900, 1140:1900]
    m = np.zeros(roi.shape[:2], np.uint8)
    if icon_gray is None and ICON_PATH.exists():
        icon_gray = cv2.imread(str(ICON_PATH), 0)
    if icon_gray is not None:
        g = cv2.cvtColor(bgr[550:870, 1260:1340], cv2.COLOR_BGR2GRAY)
        s = cv2.matchTemplate(g, icon_gray, cv2.TM_CCOEFF_NORMED).max(1)
        ys = [
            int(i + 564)
            for i in np.where((s > 0.70) & (s == cv2.dilate(s[:, None], np.ones((39, 1), np.uint8)).ravel()))[0]
            if min(abs(i + 564 - j) for j in (653, 728, 802)) < 18
        ]
        for y in ys:
            yl = y - 520
            cv2.rectangle(m, (40, max(0, yl - 36)), (755, min(379, yl + 36)), 255, -1)
    return m


class NativeRestorer:
    """Single-GPU-resident 1:1 bar-only GR42 + fixed-shape static-context cache + Big-LaMa restorer."""

    def __init__(self) -> None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gr = edl_clean.ResidentGameRestore()

        # Bar-only ink mask: strip yellow speaker name + gold divider, skip white subtitle band (r4_bar keeps crisp native sub!)
        orig_ink = self.gr.net.ink

        def ink_bar_only(a, l, span, mask0=None, fade=False):
            m = orig_ink(a, l, span, mask0, fade)
            if l > 0 and l + 12 < m.shape[0]:
                m[l + 12 :, :] = 0
            return m

        self.gr.net.ink = ink_bar_only

        # Fixed-shape 1:1 static-context cache (ZERO downscaling, ZERO cuDNN re-tuning, ZERO flicker)
        orig_paint = self.gr.net.paint
        self._paint_cache: dict = {}

        def cached_paint(a, m):
            if not m.any():
                return a.copy()
            key = a.shape
            entry = self._paint_cache.get(key)
            if entry is not None:
                pa, pm, pz = entry
                m_cur = m > 0
                m_prv = pm > 0
                if int(np.count_nonzero(m_cur & ~m_prv)) <= max(16, int(0.015 * np.count_nonzero(m_cur))):
                    d = np.mean(np.abs(a[::4, ::4].astype(np.int16) - pa[::4, ::4].astype(np.int16)))
                    if d < 3.0:
                        out = a.copy()
                        out[m_cur] = pz[m_cur]
                        return out
            res = orig_paint(a, m)
            self._paint_cache[key] = (a.copy(), m.copy(), res.copy())
            return res

        self.gr.net.paint = cached_paint
        self.lama = self.gr.net.net
        self.m_uid = np.zeros((96, 256), np.uint8)
        self.m_uid[56:94, 16:252] = 255
        self._uid_cache = None
        self.icon_gray = cv2.imread(str(ICON_PATH), 0) if ICON_PATH.exists() else None
        self.font29 = ImageFont.truetype(FONT_OPPOSANS, 29)

    def reset_caches(self) -> None:
        self._paint_cache.clear()
        self._uid_cache = None

    def lama_1to1(self, bgr: np.ndarray, y0: int, y1: int, x0: int, x1: int, mask_u8: np.ndarray, feather: float = 5.0) -> np.ndarray:
        if not np.any(mask_u8 > 127):
            return bgr
        crop = bgr[y0:y1, x0:x1]
        h, w = crop.shape[:2]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        m01 = (mask_u8 > 127).astype(np.float32)
        if ph or pw:
            rgb_p = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            m_p = np.pad(m01, ((0, ph), (0, pw)), mode="constant", constant_values=0)
        else:
            rgb_p, m_p = rgb, m01
        with torch.no_grad():
            pred = self.lama(
                torch.from_numpy(rgb_p).permute(2, 0, 1).unsqueeze(0).to(self.device),
                torch.from_numpy(m_p).unsqueeze(0).unsqueeze(0).to(self.device),
            )[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:h, :w]
        pred_bgr = cv2.cvtColor((pred * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        a = smooth_alpha(mask_u8, feather)
        out = bgr.copy()
        out[y0:y1, x0:x1] = (crop.astype(np.float32) * (1.0 - a) + pred_bgr.astype(np.float32) * a).astype(np.uint8)
        return out

    def clean_uid_1to1(self, bgr: np.ndarray) -> np.ndarray:
        crop = bgr[984:1080, 1664:1920]
        if self._uid_cache is not None:
            prev_c, prev_out = self._uid_cache
            if np.mean(np.abs(crop[:52, ::2].astype(np.int16) - prev_c[:52, ::2].astype(np.int16))) < 2.0:
                out = bgr.copy()
                out[984:1080, 1664:1920] = prev_out
                return out
        out = self.lama_1to1(bgr, 984, 1080, 1664, 1920, self.m_uid, feather=6.0)
        self._uid_cache = (crop.copy(), out[984:1080, 1664:1920].copy())
        return out

    def clean_chunk_gr42(self, raw_frames: list[np.ndarray], passthrough_cg: bool = False) -> list[np.ndarray]:
        if passthrough_cg:
            return [self.clean_uid_1to1(f) for f in raw_frames]
        cln = self.gr.process_bgr_frames([f.copy() for f in raw_frames])
        out = []
        for o, c in zip(raw_frames, cln):
            r4_bar.repair(o, c, mode=2, local=True)
            out.append(self.clean_uid_1to1(c))
        return out

    def replace_subtitle_line_1to1(self, bgr: np.ndarray, text: str, x0: int = 620, x1: int = 1300, align_right_x: int | None = None) -> np.ndarray:
        """Surgical 1:1 replacement of a native subtitle line (e.g., hzj -> 旅行者) aligned to detected y_top."""
        roi = bgr[908:978, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hp = cv2.subtract(gray, cv2.erode(gray, np.ones((9, 9), np.uint8)))
        hits = ((gray[8:58, 12:-12] > 160) & (hp[8:58, 12:-12] > 26)).astype(np.uint8) * 255
        if np.count_nonzero(hits) < 30:
            return bgr
        ys = np.where(hits > 0)[0]
        y_top = 908 + 8 + int(ys.min())
        m = np.zeros(roi.shape[:2], np.uint8)
        m[8:58, 12:-12] = hits
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14, 14)))
        clean = self.lama_1to1(bgr, 908, 978, x0, x1, m, feather=4.5)
        pil = Image.fromarray(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)).convert("RGBA")
        ov = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        bb = dr.textbbox((0, 0), text, font=self.font29)
        tw = bb[2] - bb[0]
        tx = (align_right_x - tw) if align_right_x is not None else ((1920 - tw) // 2)
        ty = y_top - 4
        dr.text((tx + 1, ty + 2), text, font=self.font29, fill=(10, 12, 16, 185))
        dr.text((tx, ty), text, font=self.font29, fill=(248, 248, 248, 255), stroke_width=1, stroke_fill=(24, 28, 32, 195))
        return cv2.cvtColor(np.array(Image.alpha_composite(pil, ov).convert("RGB")), cv2.COLOR_RGB2BGR)

    def clean_choice_interval(self, frames: list[np.ndarray], f0: int, f1: int) -> None:
        """In-place same-camera-verified borrow OR 1:1 tight-pill Big-LaMa (NEVER cross-shot rectangular paste!)."""
        n = len(frames)
        f0 = max(0, f0)
        f1 = min(n, f1)
        if f0 >= f1:
            return
        y0, y1, x0, x1 = 520, 900, 1140, 1900
        mid_f = frames[(f0 + f1) // 2]
        ref = None
        for cand in ([f0 - 3, f0 - 1, f1 + 2, f1 + 5] if f0 >= 3 else [f1 + 2, f1 + 5]):
            if 0 <= cand < n and not (f0 <= cand < f1):
                d_left = np.mean(np.abs(frames[cand][120:840:4, 80:960:4].astype(np.float32) - mid_f[120:840:4, 80:960:4].astype(np.float32)))
                if d_left < 7.5:
                    ref = frames[cand]
                    break

        union_m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for idx in range(f0, f1, 2):
            union_m |= detect_choice_mask_tight(frames[idx], self.icon_gray)
        if np.count_nonzero(union_m) < 400 and ref is not None:
            ref_roi = ref[y0:y1, x0:x1].astype(np.float32)
            for idx in range(f0, f1, 3):
                diff = np.mean(np.abs(frames[idx][y0:y1, x0:x1].astype(np.float32) - ref_roi), axis=2)
                union_m |= (diff > 12.0).astype(np.uint8) * 255
        if np.count_nonzero(union_m) < 400:
            union_m[120:320, 100:750] = 255
        union_m = cv2.dilate(union_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14, 14)))

        if ref is not None:
            ref_roi = ref[y0:y1, x0:x1].astype(np.float32)
            alpha = smooth_alpha(union_m, radius=10.0)
            ring = (cv2.dilate(union_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0) & (union_m == 0)
            for idx in range(f0, f1):
                cur_roi = frames[idx][y0:y1, x0:x1].astype(np.float32)
                if np.count_nonzero(ring) > 100:
                    gain = np.clip((np.mean(cur_roi[ring], axis=0) + 1.0) / (np.mean(ref_roi[ring], axis=0) + 1.0), 0.90, 1.12)
                    adj_ref = np.clip(ref_roi * gain, 0, 255)
                else:
                    adj_ref = ref_roi
                frames[idx][y0:y1, x0:x1] = np.clip(cur_roi * (1.0 - alpha) + adj_ref * alpha, 0, 255).astype(np.uint8)
        else:
            last_in, last_out = None, None
            for idx in range(f0, f1):
                roi = frames[idx][y0:y1, x0:x1]
                if last_in is not None and np.mean(np.abs(roi[::4, ::4].astype(np.int16) - last_in[::4, ::4].astype(np.int16))) < 2.2:
                    frames[idx][y0:y1, x0:x1] = last_out
                else:
                    cleaned = self.lama_1to1(frames[idx], y0, y1, x0, x1, union_m, feather=8.0)
                    last_in = roi.copy()
                    last_out = cleaned[y0:y1, x0:x1].copy()
                    frames[idx] = cleaned


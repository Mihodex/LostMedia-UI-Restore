#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""live_verify.py — 3D 实机剪辑硬验收脚本（逐帧查切口瞬闪 UI / 黑屏 / 音画同步 / 原声截断 / 过场时长）。

退出码:
  0 = 全部客观门禁通过
  2 = 发现硬伤（附带具体帧号与时码）
  1 = 输入或环境错误
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import media_tools


def probe_media(video_path: pathlib.Path) -> dict:
    ffprobe = media_tools.ensure("ffprobe")["ffprobe"]
    cmd = [
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8")
    return json.loads(out)


def check_streams(info: dict, mode: str, max_transition_s: float) -> tuple[list[dict], dict]:
    issues: list[dict] = []
    streams = info.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not v_streams:
        issues.append({"check": "video_stream", "severity": "FAIL", "detail": "缺少视频流"})
        return issues, {}
    if not a_streams:
        issues.append({"check": "audio_stream", "severity": "FAIL", "detail": "缺少音频流"})

    vs = v_streams[0]
    w, h = int(vs.get("width", 0)), int(vs.get("height", 0))
    fps_str = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "24/1"
    num, den = (int(x) for x in fps_str.split("/")) if "/" in fps_str else (int(fps_str), 1)
    fps = num / den if den else 24.0
    v_dur = float(vs.get("duration") or info.get("format", {}).get("duration") or 0.0)
    a_dur = float(a_streams[0].get("duration") or v_dur) if a_streams else 0.0

    if v_dur <= 0.1:
        issues.append({"check": "duration", "severity": "FAIL", "detail": f"视频时长异常: {v_dur:.3f}s"})
    if a_streams and abs(v_dur - a_dur) > 0.15:
        issues.append({
            "check": "av_sync",
            "severity": "FAIL",
            "detail": f"音画时长差过大: video={v_dur:.3f}s, audio={a_dur:.3f}s (diff={abs(v_dur - a_dur):.3f}s)",
        })
    if mode == "transition" and v_dur > max_transition_s:
        issues.append({
            "check": "transition_duration",
            "severity": "FAIL",
            "detail": f"过场时长 {v_dur:.2f}s 超过上限 {max_transition_s:.1f}s（防止硬拉静画凑秒）",
        })

    meta = {"width": w, "height": h, "fps": round(fps, 3), "video_dur_s": round(v_dur, 3), "audio_dur_s": round(a_dur, 3)}
    return issues, meta


def check_audio_edges(video_path: pathlib.Path, duration_s: float) -> list[dict]:
    """检测开头/结尾 80ms 是否存在高能量硬切断（防止官方原声掐字）。"""
    issues: list[dict] = []
    if duration_s < 0.5:
        return issues
    ffmpeg = media_tools.ensure("ffmpeg")["ffmpeg"]
    try:
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(video_path), "-map", "0:a:0",
             "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
            capture_output=True,
        )
        if proc.returncode != 0 or proc.stderr.strip():
            stderr = proc.stderr.decode("utf-8", errors="replace")
            err_preview = (stderr.strip().splitlines() or ["解码失败"])[0]
            issues.append({
                "check": "audio_decode_error",
                "severity": "FAIL",
                "detail": f"音频解码报错（拼接或编码异常）: {err_preview}",
            })
            if proc.returncode != 0:
                return issues
        samples = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) < 3200:
            return issues
        overall_rms = float(np.sqrt(np.mean(samples ** 2))) + 1e-6
        head_rms = float(np.sqrt(np.mean(samples[:640] ** 2)))   # 40ms
        tail_rms = float(np.sqrt(np.mean(samples[-640:] ** 2)))  # 40ms
        if head_rms > max(0.08, overall_rms * 1.4):
            issues.append({
                "check": "audio_head_clip",
                "severity": "WARN",
                "detail": f"开头 40ms 音频能量偏高 (rms={head_rms:.3f}, avg={overall_rms:.3f})，请核对句首是否被切断",
            })
        if tail_rms > max(0.08, overall_rms * 1.4):
            issues.append({
                "check": "audio_tail_clip",
                "severity": "WARN",
                "detail": f"结尾 40ms 音频能量偏高 (rms={tail_rms:.3f}, avg={overall_rms:.3f})，请核对句尾是否被切断",
            })
    except Exception as exc:
        issues.append({"check": "audio_edge_probe", "severity": "WARN", "detail": f"音频边缘检查异常: {exc}"})
    return issues


def _diamond_refs():
    # Native dialogue indicator phases, R18 frames 17050, 14452, 17178.
    path = pathlib.Path(__file__).with_name("live_dialogue_diamond.png")
    data = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if data is None or data.shape != (99, 33, 3):
        raise ValueError(f"Invalid dialogue reference: {path}")
    return np.vsplit(data[:, :, 2].astype(np.float32) - data[:, :, 0], 3)


def _native_diamond(frame, refs):
    """Informational only. A native dialogue marker can accompany valid subtitles."""
    h, w = frame.shape[:2]
    if h < 360 or abs(w / h - 16 / 9) > .02:
        return False
    crop = frame[round(h*1024/1080):round(h*1065/1080), round(w*940/1920):round(w*981/1920)]
    if crop.shape[:2] != (41, 41):
        crop = cv2.resize(crop, (41, 41))
    chroma = crop[:, :, 2].astype(np.float32) - crop[:, :, 0]
    return chroma.max() >= 20 and any(
        cv2.minMaxLoc(cv2.matchTemplate(chroma, ref, cv2.TM_CCOEFF_NORMED))[1] > .75
        for ref in refs
    )


def _interface_hint(gray: np.ndarray, template: np.ndarray) -> float:
    """Match the native Chinese PC toggle text, excluding the moving black band."""
    h, w = gray.shape
    if h < 360 or abs(w / h - 16 / 9) > .02:
        return 0.0
    box = gray[round(h * 1048 / 1080):, round(w * 876 / 1920):round(w * 1044 / 1920)]
    if box.shape != (32, 168):
        box = cv2.resize(box, (168, 32), interpolation=cv2.INTER_LINEAR)
    score = cv2.matchTemplate(box, template, cv2.TM_CCOEFF_NORMED)
    return float(cv2.minMaxLoc(score)[1])


def _load_hint() -> np.ndarray:
    # Native 1080p glyphs only, R18 frame 15886, x=878:1042 y=1055:1069.
    source = pathlib.Path(__file__).with_name("live_interface_hint.png")
    data = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if data is None or data.shape != (14, 164) or data.std() < 1:
        raise ValueError(f"Invalid interface hint reference: {source}")
    return data


def _caption_contrast(gray):
    """Detect compact strokes on native dialogue, exploration and CG baselines.

    Values are 8-bit luma, coordinates in the 1080p reference layout.
    Opposite gradients two pixels apart count strokes, not isolated edges.
    """
    if gray.shape != (1080, 1920):
        gray = cv2.resize(gray, (1920, 1080))
    stripe = gray[892:908, 845:1075]
    surround = cv2.addWeighted(gray[885:901, 845:1075], .5, gray[899:915, 845:1075], .5, 0)
    line = cv2.subtract(surround, stripe) > 18
    divider = bool(((line[:, 90:135].sum(1) > 34) & (line[:, 135:180].sum(1) > 22)).any())
    candidates = []
    for y, h, left, right in ((926, 30, 360, 1560), (994, 30, 680, 1240), (894, 26, 710, 1210)):
        a = gray[y-h//2:y+h//2, left:right]
        dx = cv2.Sobel(a, cv2.CV_16S, 1, 0, ksize=1)
        dy = cv2.Sobel(a, cv2.CV_16S, 0, 1, ksize=1)
        hor = ((dx[:, 2:] > 7) & (dx[:, :-2] < -7)) | ((dx[:, 2:] < -7) & (dx[:, :-2] > 7))
        ver = ((dy[2:] > 7) & (dy[:-2] < -7)) | ((dy[2:] < -7) & (dy[:-2] > 7))
        strokes = hor[1:-1].astype(np.float32) + ver[:, 1:-1]
        density = cv2.boxFilter(strokes, -1, (32, h-2), normalize=False)[(h-2)//2, 16:-16]
        threshold = 440
        if y == 926 and divider:
            threshold = 275
        if density.max() < threshold:
            continue
        # Select non-overlapping character-sized patches, including faint adjacent text.
        limit = max(380, .80 * density.max()) if density.max() >= 440 else threshold
        for _ in range(12):
            j = int(density.argmax())
            score = int(density[j])
            if score < limit:
                break
            density[max(0, j-30):j+31] = 0
            x = left + 17 + j
            patch = gray[y-h//2:y+h//2, x-16:x+16]
            low, high = np.percentile(patch, (10, 90))
            if high < 180 or (score < 440 and high-low > 145):
                continue
            # Compare bright stroke cores with their immediate 5x5 surroundings.
            rim = cv2.erode(patch, None, iterations=2)
            mask = (patch >= high - 10) & (cv2.subtract(patch, rim) >= 10)
            if mask.sum() < 24:
                continue
            delta = float(np.median(cv2.subtract(patch, rim)[mask]))
            candidates.append(dict(x=x, y=y, strokes=score, luma_delta=round(delta, 1),
                                   ink=round(float(high), 1), local_p10=round(float(low), 1)))
    return min(candidates, key=lambda p: p["luma_delta"], default=None)


def _hud_refs():
    # E6_02 at 742s (UID prefix only), 76s (controls), 869–872.25s (digit shapes).
    def read(name, shape):
        path = pathlib.Path(__file__).with_name(f"live_{name}.png")
        a = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
        if a is None or a.shape != shape or a.std() < 1:
            raise ValueError(f"Invalid HUD reference: {path}")
        return a

    digits = np.stack(np.hsplit(read("damage", (24, 128)), 8)).reshape(8, -1).astype(np.float32)
    digits -= digits.mean(axis=1, keepdims=True)
    digits /= np.maximum(1, np.linalg.norm(digits, axis=1, keepdims=True))
    return read("uid", (21, 50)), read("controls", (47, 356)), digits, read("burn_pair", (14, 17))


def _small_orange(mask, ref, boxes):
    # The narrow "1" in small burning damage is often just two pixels wide.
    # Match the full pair locally instead of accepting isolated thin strokes.
    x, y, w, h, area = boxes.T
    possible = boxes[(w >= 5) & (w <= 10) & (h >= 9) & (h <= 15) &
                     (area >= .26*w*h) & (area <= .68*w*h)]
    for x, y, w, h, _ in possible.tolist():
        patch = mask[max(y-3, 0):y+16, max(x-3, 0):x+19]
        if patch.shape[0] >= 14 and patch.shape[1] >= 17:
            score = cv2.minMaxLoc(cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED))[1]
            if score > .70:
                return {"xy": [280+2*x, 140+2*y], "pair_score": round(score, 3)}


def _damage(frame, digits, burn_pair):
    """Find aligned bright or orange glyphs, then verify shapes on a normalized grid."""
    area = frame[140:860, 280:1640]
    small = cv2.resize(area, (680, 360), interpolation=cv2.INTER_AREA)
    for lo, hi in [((164, 164, 164), (255, 255, 255)), ((0, 126, 228), (72, 185, 255))]:
        mask = cv2.inRange(small, lo, hi)
        if cv2.countNonZero(mask) < 40:
            continue
        boxes = cv2.connectedComponentsWithStats(mask)[2][1:]
        if lo[0] == 0 and len(boxes):
            pair = _small_orange(mask, burn_pair, boxes)
            if pair:
                return pair
        if len(boxes) < 2:
            continue
        x, y, w, h, count = boxes.T
        boxes = boxes[(h >= 10) & (h <= 39) & (w >= 3) & (w <= h) &
                      (count >= .22*w*h) & (count <= .92*w*h)]
        boxes = sorted(boxes.tolist())
        if len(boxes) < 2:
            continue

        def score(box):
            x, y, w, h, _ = box
            patch = mask[y:y+h, x:x+w]
            q = cv2.resize(patch, (16, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            q -= q.mean()
            return float((digits @ q).max() / max(1., np.linalg.norm(q)))

        for k, a in enumerate(boxes):
            x, y, w, h, _ = a
            for b in boxes[k+1:]:
                gap = b[0]-x-w
                if gap > h*.45:
                    break
                if gap < -1 or abs(y-b[1]) > .14*h or abs(h-b[3]) > .18*h:
                    continue
                scores = (score(a), score(b))
                if min(scores) >= .47 and sum(scores) >= 1.22:
                    return {"xy": [280+2*x, 140+2*y], "size": [2*(b[0]+b[2]-x), 2*h],
                            "scores": [round(v, 3) for v in scores]}


def _hud_hits(frame, gray, refs):
    uid, buttons, digits, burn_pair = refs
    h, w = gray.shape
    if h < 360 or abs(w/h - 16/9) > .02:
        return
    if (h, w) != (1080, 1920):
        frame = cv2.resize(frame, (1920, 1080))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for kind, roi, ref in (("uid_prefix", gray[1050:1079, 1678:1736], uid),
                           ("four_controls", gray[20:75, 42:406], buttons)):
        score = cv2.minMaxLoc(cv2.matchTemplate(roi, ref, cv2.TM_CCOEFF_NORMED))[1]
        if score >= .68:
            yield {"type": kind, "score": round(score, 3)}
    damage = _damage(frame, digits, burn_pair)
    if damage:
        yield {"type": "damage_digits", **damage}


class _DigitTrack:
    """Verify neighboring glyphs against a recent direct detection, never fill gaps by time alone."""
    def __init__(self):
        self.previous = None
        self.anchors = []
        self.hits = {}

    def reset(self):
        self.previous = None
        self.anchors.clear()

    @staticmethod
    def edges(a):
        f = a.astype(np.float32)
        return f - cv2.GaussianBlur(f, (13, 13), 2.5)

    def match(self, gray, anchor, backward=False):
        origin, x, y, patch = anchor
        h, w = patch.shape
        left, top = max(0, x-132), max(0, y-100)
        roi = self.edges(gray[top:y+h+100, left:x+w+132])
        best = 0
        for scale in ((1., 1.15, 1.3, 1.45) if backward else (1., .95, .9, .85, .8, .75, .7, .65, .6, .55, .5, .45)):
            if w*scale < 19:
                break
            ref = cv2.resize(patch, None, fx=scale, fy=scale)
            corr = cv2.matchTemplate(roi, ref, cv2.TM_CCOEFF_NORMED)
            lo, hi, p, q = cv2.minMaxLoc(corr)
            # A bright flash can invert the first, semi-transparent digit frame.
            if backward and h >= 30 and -lo > .29 and abs(left+p[0]-x) <= 10 and abs(top+p[1]-y) <= 10:
                return dict(anchor=origin, xy=[left+p[0], top+p[1]], score=round(-lo, 3), inverted=True)
            if hi > best:
                best = hi
                result = dict(anchor=origin, xy=[left+q[0], top+q[1]], score=round(hi, 3))
        return result if best >= (.68 if h < 18 else .54) else None

    def push(self, gray, idx, direct):
        if gray.shape != (1080, 1920):
            gray = cv2.resize(gray, (1920, 1080))
        self.anchors = [a for a in self.anchors if idx-a[0] <= 20]
        if direct:
            self.hits[idx] = direct
            x, y = direct["xy"]
            w, h = direct.get("size", (30, 24))
            patch = self.edges(gray[y-6:y+h+5, x-6:x+w+6])[3:6+round(h*.76), 3:-3]
            anchor = (idx, x-3, y-3, patch)
            if self.previous is not None and idx-1 not in self.hits:
                hit = self.match(self.previous, anchor, True)
                if hit:
                    self.hits[idx-1] = hit
            self.anchors = [anchor] + self.anchors[:2]
        elif self.anchors:
            found = [h for a in self.anchors if (h := self.match(gray, a))]
            # Reacquisition after a gap needs stronger evidence than a continuous track.
            if idx-1 not in self.hits:
                found = [h for h in found if h["score"] >= .63]
            if found:
                match = max(found, key=lambda h: h["score"])
                self.hits[idx] = match
                if match["score"] >= .80:
                    self.anchors = [(i, *match["xy"], p) if i == match["anchor"] else (i, x, y, p)
                                    for i, x, y, p in self.anchors]
        self.previous = gray


def _motion_context(previous, current, shift):
    """Check whether the apparent jump moves features across the picture together."""
    a, b = previous[10:132, 14:306], current[10:132, 14:306]
    diff = cv2.mean(cv2.absdiff(a, b))[0]
    detail = {"picture_mad": round(diff, 2)}
    if min(cv2.mean(a)[0], cv2.mean(b)[0]) < 6:
        return dict(detail, category="dark_transition")
    pts = cv2.goodFeaturesToTrack(a, 160, .008, 7)
    if pts is None or len(pts) < 12:
        return dict(detail, category="uncertain")
    opts = dict(winSize=(17, 17), maxLevel=3)
    # Initialize large displacements using the dense estimate; check reverse consistency.
    dst, ok, err = cv2.calcOpticalFlowPyrLK(a, b, pts, pts+shift, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
    back, found, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, dst-shift, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
    keep = (ok.ravel() > 0) & (found.ravel() > 0) & (err.ravel() < 20)
    keep &= np.linalg.norm((back-pts).reshape(-1, 2), axis=1) < 1.5
    detail["tracked_fraction"] = round(float(keep.mean()), 3)
    if keep.sum() >= 6:
        p, q = pts[keep, 0], dst[keep, 0]
        mat, mask = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=2.0)
        if mat is not None:
            inliers = mask.ravel() > 0
            matches = p[inliers]
            cells = np.floor(matches / [73, 61]).astype(int)
            coverage = len(np.unique(cells, axis=0))
            speed = float(np.median(np.linalg.norm((q-p)[inliers], axis=1)))*6
            detail.update(cells=coverage, coherent_px=round(speed, 2),
                          support=round(len(matches)/len(pts), 3))
            broad = coverage >= 6 and len(matches)/len(pts) >= .20 and inliers.mean() >= .55
            if coverage >= 4 and (len(matches)/len(pts) >= .32 or broad):
                if speed >= 5:
                    return dict(detail, category="camera_candidate")
                return dict(detail, category="local_motion")
    if diff > 14 and keep.mean() < .18:
        return dict(detail, category="possible_cut_or_flash")
    return dict(detail, category="uncertain")


def _black_context(hits, levels, total, fps):
    """Classify complete runs using actual adjacent samples, never bridge unscanned gaps."""
    def ramp(values):
        return (all(x is not None for x in values) and values[-1] - values[0] >= 10
                and values[0] <= 22 and sum(b-a > 1 for a, b in zip(values, values[1:])) >= 3
                and all(b >= a-2 for a, b in zip(values, values[1:])))

    events = []
    for a, b in _frame_spans(hits):
        left = [levels.get(a-i-1) for i in range(6)]
        right = [levels.get(b+i) for i in range(6)]
        if a == 0 and b == total:
            category = "all_black"
        elif b-a > fps:
            category = "long_black"
        elif (a == 0 and ramp(right)) or (b == total and ramp(left)):
            category = "edge_fade"
        elif ramp(left) and ramp(right):
            category = "two_sided_fade"
        elif left[0] is None or right[0] is None:
            category = "incomplete_context"
        elif min(left[0], right[0]) >= 30:
            category = "abrupt_black"
        else:
            category = "uncertain"
        events.append(dict(frames=[a, b], start_s=round(a/fps, 3), category=category,
                           before=left[::-1], after=right))
    return events


class _Motion:
    """Consecutive DIS flow in 1080p units, following audit_episode_flow.py."""
    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.previous = None
        self.history = []
        self.pairs = 0
        self.cuts = []
        self.jolts = []

    def reset(self):
        self.previous = None
        self.history.clear()

    def push(self, gray, idx):
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        last, self.previous = self.previous, small
        if last is None:
            return
        self.pairs += 1
        flow = self.dis.calc(last, small, None)[10:132:3, 14:306:3].reshape(-1, 2)
        vector = np.median(flow, axis=0)
        speed = float(np.median(np.linalg.norm(flow, axis=1))) * 6
        residual = float(np.median(np.linalg.norm(flow-vector, axis=1))) * 6
        diff = cv2.mean(cv2.absdiff(last, small))[0]
        if diff > 44 and residual > 12:
            self.cuts.append(idx)
            self.history.clear()
            return
        self.history.append((speed, residual, last, small, vector))
        self.history = self.history[-5:]
        if len(self.history) < 5:
            return
        peak, spread, a, b, shift = self.history[2]
        left, right = (sum(item[0] for item in group)/2 for group in (self.history[:2], self.history[3:]))
        if peak >= 7 and spread < max(3, peak*.75) and (
            peak >= 2.8*max(1, left, right) or (min(left, right) < .7 < max(left, right) and abs(left-right) > 4)
        ):
            self.jolts.append({"frame": idx-2, "before": round(left, 2), "speed": round(peak, 2),
                                "after": round(right, 2), **_motion_context(a, b, shift)})


def _analyze_frame(frame_bgr: np.ndarray, idx: int, fps: float, *, gray=None, template=None) -> list[dict]:
    """对单帧执行已知 UI 区域（黑屏 / 金色确认提示 / 亮底字幕风险）快速检测。"""
    h, w = frame_bgr.shape[:2]
    if gray is None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    t_s = round(idx / fps, 3)
    hits: list[dict] = []

    if template is not None:
        score = _interface_hint(gray, template)
        if score >= 0.60:
            hits.append({"type": "interface_hint", "frame": idx, "time_s": t_s, "score": round(score, 4)})

    # 1. 纯黑屏 / 加载黑帧
    mean_luma = cv2.mean(gray)[0]
    if mean_luma < 6.0 and float(np.percentile(gray, 99)) < 18.0:
        hits.append({"type": "black_frame", "frame": idx, "time_s": t_s, "mean_luma": round(mean_luma, 2)})

    # 2. 右侧选项金色确认图标 / 高饱和暖金条（原神对话选项区 x: 0.62..0.95, y: 0.45..0.82）
    option = np.s_[int(h * 0.45):int(h * 0.82), int(w * 0.62):int(w * 0.95)]
    opt_hsv = cv2.cvtColor(frame_bgr[option], cv2.COLOR_BGR2HSV)
    gold_mask = cv2.inRange(opt_hsv, (15, 145, 180), (32, 255, 255))
    gold_ratio = cv2.countNonZero(gold_mask) / gold_mask.size
    # 同时看该区域是否存在极细的水平亮线（选项淡线）
    opt_gray = gray[option]
    row_means = np.mean(opt_gray, axis=1) if gold_ratio > 0.025 else ()
    if len(row_means) > 4:
        line_spikes = np.abs(row_means[1:-1] - 0.5 * (row_means[:-2] + row_means[2:]))
        max_line_spike = float(np.max(line_spikes))
    else:
        max_line_spike = 0.0
    if gold_ratio > 0.025 and max_line_spike > 18.0:
        hits.append({
            "type": "possible_option_or_gold_prompt",
            "frame": idx,
            "time_s": t_s,
            "gold_ratio": round(gold_ratio, 4),
            "line_spike": round(max_line_spike, 1),
        })

    # 3. 亮底白字风险区（字幕区 y: 0.82..0.93, x: 0.20..0.80）
    sub_gray = gray[int(h * 0.82):int(h * 0.93), int(w * 0.20):int(w * 0.80)]
    sub_mean = cv2.mean(sub_gray)[0]
    sub_hi = cv2.countNonZero(cv2.compare(sub_gray, 235, cv2.CMP_GT)) / sub_gray.size if sub_mean > 195 else 0.0
    if sub_mean > 195.0 and sub_hi > 0.02:
        detail = _caption_contrast(gray)
        if detail:
            # Review threshold, not a perceptual pass/fail standard.
            kind = "bright_subtitle_risk" if detail["luma_delta"] < 100 else "bright_subtitle_clear"
            hits.append({"type": kind, "frame": idx, "time_s": t_s, "sub_bg_luma": round(sub_mean, 1), **detail})
        else:
            hits.append({"type": "bright_no_caption", "frame": idx, "time_s": t_s})

    return hits


def _frame_spans(hits: list[dict]) -> list[list[int]]:
    """Return half-open frame ranges so reviewers can revisit every hit."""
    spans: list[list[int]] = []
    for hit in hits:
        frame = hit["frame"]
        if spans and spans[-1][1] == frame:
            spans[-1][1] = frame + 1
        else:
            spans.append([frame, frame + 1])
    return spans


def scan_frames(
    video_path: pathlib.Path,
    fps: float,
    duration_s: float,
    cuts: list[float],
    window_s: float,
    mode: str,
    scan_all: bool = False,
    flow: bool = False,
    verified_cuts: bool = False,
) -> tuple[list[dict], dict]:
    """逐帧扫描切口窗口（或整个短片），不靠 2fps 低频抽样。"""
    try:
        template = _load_hint()
        diamond_refs = _diamond_refs()
        hud_refs = _hud_refs()
    except (OSError, ValueError, cv2.error) as exc:
        return [{"check": "interface_template", "severity": "FAIL", "detail": str(exc)}], {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [{"check": "video_decode", "severity": "FAIL", "detail": "OpenCV 无法解码视频"}], {}

    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or round(duration_s * fps))
    ranges: list[tuple[int, int]] = []
    if scan_all:
        ranges.append((0, total_frames - 1))
    elif cuts:
        for c in cuts:
            s = max(0, int((c - window_s) * fps))
            e = min(total_frames - 1, int((c + window_s) * fps))
            ranges.append((s, e))
        # 首尾也必查 0.5s
        ranges.append((0, min(total_frames - 1, int(0.5 * fps))))
        ranges.append((max(0, total_frames - int(0.5 * fps)), total_frames - 1))
    elif duration_s <= 120.0 or mode in ("clip", "transition"):
        ranges.append((0, total_frames - 1))
    else:
        # 整集未传 cuts 时：首尾各 2s + 每 15s 查 1s 连续逐帧窗口
        ranges.append((0, min(total_frames - 1, int(2.0 * fps))))
        t = 15.0
        while t < duration_s - 2.0:
            s = int(t * fps)
            ranges.append((s, min(total_frames - 1, s + int(fps))))
            t += 15.0
        ranges.append((max(0, total_frames - int(2.0 * fps)), total_frames - 1))

    # 合并重叠区间
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for s, e in ranges:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    hits_by_type: dict[str, list[dict]] = {}
    scanned = 0
    static_run = 0
    max_static_run = 0
    prev_small = None
    failures = []
    diamonds = []
    motion = _Motion() if flow else None
    cut_frames = {round(t*fps) for t in cuts} if verified_cuts else set()
    tracker = _DigitTrack()
    levels = {}

    for s, e in merged:
        if s != int(cap.get(cv2.CAP_PROP_POS_FRAMES)) and not cap.set(cv2.CAP_PROP_POS_FRAMES, s):
            failures.append(s)
            continue
        if motion:
            motion.reset()
        tracker.reset()
        prev_small = None
        static_run = 0
        for idx in range(s, e + 1):
            ok, frame = cap.read()
            if not ok:
                failures.append(idx)
                break
            scanned += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            levels[idx] = round(cv2.mean(gray)[0], 2)
            if motion:
                motion.push(gray, idx)
            if idx in cut_frames:
                tracker.reset()
            direct = None
            for hit in _hud_hits(frame, gray, hud_refs):
                if hit["type"] == "damage_digits":
                    direct = hit
                    continue
                hit.update(frame=idx, time_s=round(idx / fps, 3))
                hits_by_type.setdefault(hit["type"], []).append(hit)
            tracker.push(gray, idx, direct)
            if _native_diamond(frame, diamond_refs):
                diamonds.append({"frame": idx})
            for h in _analyze_frame(frame, idx, fps, gray=gray, template=template):
                hits_by_type.setdefault(h["type"], []).append(h)

            # 静帧/冻结检测（用于过场与防 PPT 门禁）
            small = cv2.resize(gray, (160, 90))
            if prev_small is not None:
                diff = float(np.mean(cv2.absdiff(small, prev_small)))
                if diff < 0.8:
                    static_run += 1
                    max_static_run = max(max_static_run, static_run)
                else:
                    static_run = 0
            prev_small = small

    cap.release()
    if tracker.hits:
        hits_by_type["damage_digits"] = [
            dict(hit, type="damage_digits", frame=i, time_s=round(i/fps, 3))
            for i, hit in sorted(tracker.hits.items())
        ]
    # Only exact, hash-verified edit boundaries can remove a jolt from the review list.
    edit_jolts = []
    if motion:
        edit_jolts = [j for j in motion.jolts if j["frame"] in cut_frames]
        motion.jolts = [j for j in motion.jolts if j["frame"] not in cut_frames]

    issues: list[dict] = []
    if height < 360 or abs(width / height - 16 / 9) > .02:
        issues.append({"check": "hint_layout", "severity": "WARN",
                       "detail": "非标准 16:9 画面或分辨率过低，未检查底部提示"})
    if failures:
        issues.append({"check": "video_decode", "severity": "FAIL",
                       "detail": f"无法完成指定帧窗口解码，首个缺失帧 {failures[0]}"})
    # 超过 3.5 秒静止（防 PPT 门禁）
    max_static_s = round(max_static_run / fps, 2) if fps else 0.0
    if mode == "transition" and max_static_s > 3.5:
        issues.append({
            "check": "static_freeze",
            "severity": "FAIL",
            "detail": f"过场存在连续静止/极低变化 {max_static_s}s（超过 3.5s 防 PPT 红线）",
        })

    black_events = _black_context(hits_by_type.get("black_frame", []), levels, total_frames, fps)
    inner_blacks = [e for e in black_events if e["category"] not in ("edge_fade", "two_sided_fade")]
    fades = [e for e in black_events if e not in inner_blacks]
    if fades:
        issues.append({"check": "black_fade", "severity": "WARN",
                       "detail": f"疑似渐黑转场 {len(fades)} 段，需核对原录", "samples": fades})
    if inner_blacks:
        issues.append({
            "check": "inner_black_frames",
            "severity": "FAIL",
            "detail": f"未解释黑画面 {len(inner_blacks)} 段，首个 {inner_blacks[0]['start_s']}s",
            "samples": inner_blacks[:5],
        })

    hints = hits_by_type.get("interface_hint", [])
    if hints:
        spans = _frame_spans(hints)
        issues.append({
            "check": "interface_hint", "severity": "FAIL",
            "detail": f"显示界面提示 {len(spans)} 段、{len(hints)} 帧，首个 {hints[0]['time_s']}s",
            "events": [{"frames": [a, b], "start_s": round(a/fps, 3), "end_exclusive_s": round(b/fps, 3)}
                       for a, b in spans],
            "samples": hints,
        })

    opt_hits = hits_by_type.get("possible_option_or_gold_prompt", [])
    if opt_hits:
        issues.append({
            "check": "transient_ui_hits",
            "severity": "WARN",
            "detail": f"右侧选项/金色提示区命中 {len(opt_hits)} 帧（首个 {opt_hits[0]['time_s']}s），须放大目视确认",
            "samples": opt_hits[:8],
        })

    sub_hits = hits_by_type.get("bright_subtitle_risk", [])
    for kind, label in (("uid_prefix", "UID 前缀"), ("four_controls", "左上四按钮"), ("damage_digits", "战斗数字候选")):
        found = hits_by_type.get(kind, [])
        if found:
            issues.append({"check": kind, "severity": "WARN" if kind == "damage_digits" else "FAIL",
                           "detail": f"{label} {len(found)} 帧，首个 {found[0]['time_s']}s", "samples": found[:10]})
    priority = [j for j in motion.jolts if j.get("category") in ("camera_candidate", "uncertain")] if motion else []
    if motion and motion.jolts:
        issues.append({"check": "flow_jolt", "severity": "WARN",
                       "detail": f"光流突变 {len(motion.jolts)} 处，优先复核 {len(priority)} 处",
                       "samples": (priority + [j for j in motion.jolts if j not in priority])[:10]})
    if sub_hits:
        issues.append({
            "check": "bright_subtitle_risk",
            "severity": "WARN",
            "detail": f"亮底字幕区高风险 {len(sub_hits)} 帧（首个 {sub_hits[0]['time_s']}s），请核白字描边可读性",
            "samples": sub_hits[:5],
        })

    stats = {
        "black_events": black_events,
        "optical_flow": {"pairs": motion.pairs, "cut_or_flash": motion.cuts, "jolts": motion.jolts,
                         "priority_frames": [j["frame"] for j in priority],
                         "verified_edit_jolts": edit_jolts} if motion else None,
        "verified_edit_count": len(cut_frames),
        "damage_measurements": hits_by_type.get("damage_digits", []),
        "caption_measurements": sorted(sub_hits + hits_by_type.get("bright_subtitle_clear", []), key=lambda r: r["frame"]),
        "native_dialogue_marker": {"frames": len(diamonds), "spans": _frame_spans(diamonds)},
        "hint_layout_supported": height >= 360 and abs(width / height - 16 / 9) <= .02,
        "full_scan": scanned == total_frames and scanned > 0 and not failures,
        "scanned_frames": scanned,
        "total_frames": total_frames,
        "max_static_s": max_static_s,
        "ranges_count": len(merged),
        "hit_frame_spans": {
            kind: _frame_spans(hits) for kind, hits in hits_by_type.items()
        },
    }
    return issues, stats


def main() -> int:
    p = argparse.ArgumentParser(description="3D 实机剪辑硬验收门禁")
    p.add_argument("video", type=pathlib.Path, help="待验收视频路径")
    p.add_argument("--mode", choices=["clip", "episode", "transition"], default="clip")
    cut_source = p.add_mutually_exclusive_group()
    cut_source.add_argument("--cuts", default="", help="逗号分隔切口秒位，如 11.75,29.13（对每个切口前后逐帧扫描）")
    cut_source.add_argument("--cuts-from", type=pathlib.Path, help="读取同 SHA256 装配清单里的 cuts 秒位")
    p.add_argument("--window", type=float, default=0.75, help="切口前后逐帧扫描窗口（秒）")
    p.add_argument("--flow", action="store_true", help="逐对计算 DIS 光流，切口窗口之间不跨帧（episode 模式默认强制开启）")
    p.add_argument("--allow-no-flow", action="store_true", help="仅限诊断：允许 episode 模式跳过光流（报告标 diagnostic_only，不可作正式签收）")
    p.add_argument("--scan-all", action="store_true", help="逐帧扫描整集，而非只扫切口窗口")
    p.add_argument("--max-transition-s", type=float, default=8.0, help="过场最大允许时长（秒）")
    p.add_argument("--strict", action="store_true", help="将 WARN 也视为 FAIL")
    p.add_argument("--out", type=pathlib.Path, help="可选：写入 JSON 报告路径")
    p.add_argument("--agent", help="持有工程写锁的代理名，也可用 WB_AGENT")
    p.add_argument("--session", help="持有工程写锁的会话，也可用 WB_SESSION")
    args = p.parse_args()
    if args.out:
        from agent_lock import require_project_write

        require_project_write(args.out, args.agent, args.session)
        inputs = [args.video, args.cuts_from, pathlib.Path(__file__),
                  *(pathlib.Path(__file__).with_name(n) for n in ("live_interface_hint.png", "live_dialogue_diamond.png",
                      "live_controls.png", "live_uid.png", "live_damage.png", "live_burn_pair.png"))]
        if any(path and path.resolve() == args.out.resolve() for path in inputs):
            p.error("报告路径不能覆盖视频或装配清单")
    cv2.setNumThreads(2)

    if not args.video.exists():
        print(f"[ERR] 文件不存在: {args.video}")
        return 1

    video_sha = None
    try:
        cuts = [float(x.strip()) for x in args.cuts.split(",") if x.strip()]
        if args.cuts_from:
            manifest = json.loads(args.cuts_from.read_text(encoding="utf-8"))
            with args.video.open("rb") as media:
                video_sha = hashlib.file_digest(media, "sha256").hexdigest()
            if manifest.get("sha256") != video_sha:
                raise ValueError("装配清单与视频 SHA256 不一致")
            cuts = manifest["cuts"]
            if not isinstance(cuts, list) or not cuts:
                raise ValueError("装配清单缺实际切口")
            cuts = [float(cut) for cut in cuts]
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"[ERR] 无法读取切口：{exc}")
        return 1
    info = probe_media(args.video)
    issues, meta = check_streams(info, args.mode, args.max_transition_s)
    if meta:
        if args.cuts_from and any(not math.isfinite(cut) or not 0 < cut < meta["video_dur_s"] for cut in cuts):
            print("[ERR] 装配清单有超出正片范围的切口")
            return 1
        issues.extend(check_audio_edges(args.video, meta["video_dur_s"]))
        effective_flow = bool(args.flow or (args.mode == "episode" and not args.allow_no_flow))
        frame_issues, stats = scan_frames(args.video, meta["fps"], meta["video_dur_s"], cuts, args.window,
                                          args.mode, args.scan_all, effective_flow, verified_cuts=bool(args.cuts_from))
        issues.extend(frame_issues)
        if effective_flow and stats.get("total_frames", 0) >= 2:
            of = stats.get("optical_flow")
            if not isinstance(of, dict) or int(of.get("pairs") or 0) <= 0:
                issues.append({
                    "check": "optical_flow_not_computed",
                    "severity": "FAIL",
                    "detail": "正式验收要求光流实测 pairs > 0，当前为 0，拒绝通过",
                })
    else:
        stats = {}

    fails = [i for i in issues if i["severity"] == "FAIL"]
    warns = [i for i in issues if i["severity"] == "WARN"]
    passed = (len(fails) == 0) and (not args.strict or len(warns) == 0)

    report = {
        "video": str(args.video),
        "mode": args.mode,
        "passed": passed,
        "meta": meta,
        "cuts": cuts,
        "scan_stats": stats,
        "fails": fails,
        "warns": warns,
    }
    if args.mode == "episode" and args.allow_no_flow and not args.flow:
        report["diagnostic_only"] = True
    if args.out:
        if video_sha is None:
            with args.video.open("rb") as media:
                video_sha = hashlib.file_digest(media, "sha256").hexdigest()
        report["sha256"] = video_sha
        require_project_write(args.out, args.agent, args.session)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {args.video.name} | {meta.get('width')}x{meta.get('height')}@{meta.get('fps')}fps | {meta.get('video_dur_s')}s | scanned={stats.get('scanned_frames', 0)}f")
    for f in fails:
        print(f"  [FAIL] {f['check']}: {f['detail']}")
    for w in warns:
        print(f"  [WARN] {w['check']}: {w['detail']}")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())


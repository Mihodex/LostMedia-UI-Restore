"""work/live/scan.py — Stage 0 CPU Pre-Scanner for Raw Episode Recordings.
Performs fast 2fps coarse scan + 24fps ±12f boundary backtrack on choice pills, detects:
  1. Choice-box intervals (with fade-in first frame & disappear last frame) + contact sheet
  2. World/errand HUD intervals (mini-map + party list = cut candidates)
  3. Pure 0-HUD CG passthrough intervals (no 4-buttons, no dialogue bar, no mini-map)
  4. Subtitle presence & exact y-band anchor
Emits <EP>_scan_report.json, <EP>_STAGE0_CHOICES.jpg, and SHA256-bound <EP>_episode_spec.json (locked: false).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np

from .restore import ICON_PATH, find_ffmpeg, find_ffprobe


def sha256_head(path: Path) -> str:
    """Fast deterministic fingerprint (size + first/last 4MB SHA256) + full size for spec binding."""
    sz = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(sz).encode())
    with path.open("rb") as f:
        h.update(f.read(4 * 1024 * 1024))
        if sz > 8 * 1024 * 1024:
            f.seek(sz - 4 * 1024 * 1024)
            h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()


def probe_duration(path: Path, fp: str) -> float:
    out = subprocess.check_output([fp, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], text=True)
    return float(out.strip())


def has_choice_pill(bgr: np.ndarray, icon_gray: np.ndarray | None, thresh: float = 0.68) -> tuple[bool, list[int]]:
    if icon_gray is None:
        return False, []
    g = cv2.cvtColor(bgr[550:870, 1260:1340], cv2.COLOR_BGR2GRAY)
    s = cv2.matchTemplate(g, icon_gray, cv2.TM_CCOEFF_NORMED).max(1)
    ys = [
        int(i + 564)
        for i in np.where((s > thresh) & (s == cv2.dilate(s[:, None], np.ones((39, 1), np.uint8)).ravel()))[0]
        if min(abs(i + 564 - j) for j in (653, 728, 802)) < 20
    ]
    return len(ys) > 0, ys


def has_world_hud(bgr: np.ndarray) -> bool:
    """Detect overworld/errand HUD (top-left circular mini-map + right party-list HP bars)."""
    # Right party list (x=1710..1900, y=240..540) has distinctive bright green/white HP bars or icons
    # Top-left mini-map (x=42..225, y=24..206) has high circular edge density + bright white icon
    mm = cv2.cvtColor(bgr[26:202, 44:220], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(mm, 80, 180)
    # Bottom-left 'Enter' chat badge (x=28..92, y=1025..1060) is a dead giveaway for overworld exploration!
    bl = bgr[1024:1062, 24:105]
    bl_g = cv2.cvtColor(bl, cv2.COLOR_BGR2GRAY)
    enter_hits = int(np.count_nonzero((bl_g > 180) & (cv2.subtract(bl_g, cv2.erode(bl_g, np.ones((5, 5), np.uint8))) > 35)))
    # Top-right icon cluster (x=1620..1900, y=18..72)
    tr = cv2.cvtColor(bgr[18:72, 1620:1900], cv2.COLOR_BGR2GRAY)
    tr_bright = int(np.count_nonzero(tr > 215))
    return (np.count_nonzero(edges) > 1600 and tr_bright > 450) or (enter_hits > 60 and tr_bright > 350)


def has_dialogue_ui(bgr: np.ndarray) -> tuple[bool, bool]:
    """Return (has_4btn_top_left, has_gold_speaker_bar)."""
    tl = cv2.cvtColor(bgr[22:68, 52:265], cv2.COLOR_BGR2GRAY)
    tl_bright = int(np.count_nonzero(tl > 200))
    has_4btn = 180 < tl_bright < 4200
    # Gold speaker name / divider line in y=840..920, x=640..1280
    bar = bgr[845:920, 640:1280]
    b, g, r = cv2.split(bar)
    gold = (cv2.subtract(r, b) > 45) & (g > 75) & (cv2.subtract(r, g) > 4)
    has_gold = int(np.count_nonzero(gold)) > 110
    return has_4btn, has_gold


def merge_intervals(flags: list[bool], dt: float, min_dur: float = 0.5, gap_merge: float = 1.0) -> list[dict]:
    segs = []
    in_seg = False
    st = 0
    for i, fl in enumerate(flags):
        if fl and not in_seg:
            in_seg = True
            st = i
        elif not fl and in_seg:
            in_seg = False
            segs.append([st * dt, i * dt])
    if in_seg:
        segs.append([st * dt, len(flags) * dt])
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] <= gap_merge:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [{"start_s": round(a, 3), "end_s": round(b, 3), "dur_s": round(b - a, 3)} for a, b in merged if (b - a) >= min_dur]


def refine_choice_boundary_24fps(src: Path, ff: str, t_approx: float, icon_gray: np.ndarray | None, is_start: bool) -> float:
    """24fps ±12f boundary backtrack around detected choice interval to catch translucent fade-in/out."""
    t0 = max(0.0, t_approx - 0.65)
    n_f = 32
    buf = subprocess.check_output([
        ff, "-v", "error", "-ss", f"{t0:.4f}", "-i", str(src),
        "-an", "-vf", "fps=24,scale=1920:1080", "-frames:v", str(n_f),
        "-pix_fmt", "bgr24", "-f", "rawvideo", "-"
    ])
    arr = np.frombuffer(buf, np.uint8).reshape(-1, 1080, 1920, 3)
    hits = [i for i in range(arr.shape[0]) if has_choice_pill(arr[i], icon_gray, thresh=0.58)[0]]
    if not hits:
        return round(t_approx, 3)
    if is_start:
        # Back off 4 extra frames before first 0.58 match to kill translucent fade-in!
        return round(max(0.0, t0 + (hits[0] - 4) / 24.0), 3)
    return round(t0 + (hits[-1] + 3) / 24.0, 3)


def scan_episode(episode: str, sources: list[Path], out_dir: Path, chapter_title: str, eyecatch_title: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ff, fp = find_ffmpeg(), find_ffprobe()
    icon_gray = cv2.imread(str(ICON_PATH), 0) if ICON_PATH.exists() else None
    t_all = time.time()

    report_sources = []
    choice_tiles = []
    all_choices = []
    all_world_cuts = []
    all_cg_pass = []

    for si, src in enumerate(sources):
        t0 = time.time()
        dur = probe_duration(src, fp)
        fhash = sha256_head(src)
        print(f"  [Scan {si+1}/{len(sources)}] {src.name} ({dur:.1f}s) at 2fps...", flush=True)

        # Stream 2fps frames (1920x1080) — super fast CPU scan (~20-35s per 10m MKV!)
        dec = subprocess.Popen([
            ff, "-v", "error", "-i", str(src),
            "-an", "-vf", "fps=2,scale=1920:1080",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "-"
        ], stdout=subprocess.PIPE)
        fbytes = 1920 * 1080 * 3
        f_choice, f_world, f_dlg, f_cg = [], [], [], []
        idx = 0
        while True:
            b = dec.stdout.read(fbytes)
            if len(b) < fbytes:
                break
            fr = np.frombuffer(b, np.uint8).reshape(1080, 1920, 3)
            ch_ok, _ = has_choice_pill(fr, icon_gray)
            w_ok = has_world_hud(fr)
            b4, gold = has_dialogue_ui(fr)
            dlg_ok = b4 or gold
            # Pure CG: NOT world HUD, NOT 4-button/gold-bar, NOT choice, NOT black screen
            mean_l = float(fr[120:960:8, 120:1800:8].mean())
            cg_ok = (not w_ok) and (not dlg_ok) and (not ch_ok) and (mean_l > 12.0)
            f_choice.append(ch_ok)
            f_world.append(w_ok)
            f_dlg.append(dlg_ok)
            f_cg.append(cg_ok)
            idx += 1
        dec.stdout.close()
        dec.wait()

        ch_segs = merge_intervals(f_choice, 0.5, min_dur=0.5, gap_merge=1.0)
        world_segs = merge_intervals(f_world, 0.5, min_dur=2.0, gap_merge=2.0)
        cg_segs = merge_intervals(f_cg, 0.5, min_dur=4.0, gap_merge=1.5)
        dlg_segs = merge_intervals(f_dlg, 0.5, min_dur=1.5, gap_merge=2.0)

        # Refine every detected choice boundary at 24fps (±12f) + grab contact sheet thumbnail!
        refined_choices = []
        for ci, seg in enumerate(ch_segs):
            st_24 = refine_choice_boundary_24fps(src, ff, seg["start_s"], icon_gray, is_start=True)
            ed_24 = refine_choice_boundary_24fps(src, ff, seg["end_s"], icon_gray, is_start=False)
            mid = (seg["start_s"] + seg["end_s"]) / 2.0
            buf = subprocess.check_output([
                ff, "-v", "error", "-ss", f"{mid:.3f}", "-i", str(src),
                "-frames:v", "1", "-vf", "scale=640:360", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"
            ])
            tile = np.frombuffer(buf, np.uint8).reshape(360, 640, 3).copy()
            c_idx = len(all_choices)
            cv2.putText(tile, f"#{c_idx:02d} {src.stem[:5]} {st_24:.1f}-{ed_24:.1f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
            choice_tiles.append(tile)
            rec = {"id": f"CH{c_idx:02d}", "source": src.stem, "start_s": st_24, "end_s": ed_24, "dur_s": round(ed_24 - st_24, 3), "keep_lumine_card": False, "lines": [], "dusk": False}
            refined_choices.append(rec)
            all_choices.append(rec)

        for w in world_segs:
            all_world_cuts.append({"source": src.stem, **w, "reason": "overworld_hud_candidate"})
        for cg in cg_segs:
            all_cg_pass.append({"source": src.stem, **cg})

        report_sources.append({
            "id": src.stem,
            "file": str(src.resolve()),
            "sha256_fast": fhash,
            "duration_s": round(dur, 3),
            "frames_24fps": int(round(dur * 24)),
            "dialogue_segments": dlg_segs,
            "choice_segments": refined_choices,
            "world_hud_cut_candidates": world_segs,
            "cg_passthrough_candidates": cg_segs,
        })
        print(f"    Done {src.name} in {time.time()-t0:.1f}s: choices={len(refined_choices)}, world_cuts={len(world_segs)}, cg_pass={len(cg_segs)}", flush=True)

    # Save choice contact sheet
    sheet_path = out_dir / f"{episode}_STAGE0_CHOICES.jpg"
    if choice_tiles:
        while len(choice_tiles) % 4 != 0:
            choice_tiles.append(np.zeros((360, 640, 3), np.uint8))
        sheet = np.vstack([np.hstack(choice_tiles[i : i + 4]) for i in range(0, len(choice_tiles), 4)])
        cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    scan_report = {
        "episode": episode,
        "elapsed_s": round(time.time() - t_all, 1),
        "sources": report_sources,
        "summary": {
            "total_raw_s": round(sum(s["duration_s"] for s in report_sources), 1),
            "choices_count": len(all_choices),
            "world_hud_cut_candidates": len(all_world_cuts),
            "cg_passthrough_candidates": len(all_cg_pass),
        },
        "choices_sheet": str(sheet_path) if choice_tiles else None,
    }
    report_path = out_dir / f"{episode}_scan_report.json"
    report_path.write_text(json.dumps(scan_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Emit draft declarative episode_spec.json (locked: false — requires review & lock before Stage 2 GPU!)
    spec = {
        "episode": episode,
        "locked": False,
        "sources": [{"id": s["id"], "file": s["file"], "sha256_fast": s["sha256_fast"], "duration_s": s["duration_s"]} for s in report_sources],
        "video": {"width": 1920, "height": 1080, "fps": 24, "colorspace": "bt709"},
        "roi_profile": "auto_gr42_bar_only",
        "keep_ranges": [],
        "cut_ranges": all_world_cuts,
        "clean_choices": all_choices,
        "cg_passthrough": all_cg_pass,
        "hzj_replacements": [],
        "lumine_cards": [],
        "chapter": {"title": chapter_title, "frames": 66},
        "eyecatch": {"title": eyecatch_title, "frames": 72, "split_source": "", "split_s": 0.0},
        "packaging": "OP_V5.3+ED5",
        "spoiler_limit": "no_future_boss_or_fatui_reveal",
    }
    spec_path = out_dir / f"{episode}_episode_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE Stage 0 {episode}: report={report_path.name}, spec={spec_path.name}, choices={len(all_choices)}, sheet={sheet_path.name}", flush=True)
    return scan_report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 CPU pre-scanner for raw episode recordings")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chapter-title", default="第七话 · 风的旅人")
    ap.add_argument("--eyecatch-title", default="自由之城 · 蒙德")
    args = ap.parse_args()
    scan_episode(args.episode, [Path(p) for p in args.sources], Path(args.out_dir), args.chapter_title, args.eyecatch_title)


if __name__ == "__main__":
    main()


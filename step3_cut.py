#!/usr/bin/env python3
"""
Step 3: Cut the clips and convert them to vertical 9:16 (1080x1920).

Reads clips.json from Step 2. You choose the framing each run:
  1) Crop      : crops a 9:16 slice out of the 16:9 frame. You pick the horizontal
                 position (50 = center, 0 = far left, 100 = far right).
  2) Blur fit  : whole 16:9 video in the middle, blurred copy as background.
  3) Face crop : finds the face (OpenCV) and centers the crop on it. Best for
                 talking-head videos; on gameplay it may lock onto a facecam.

Checkpoint: it cuts clip 1 first as a preview, then asks before doing the rest.
Encodes with NVIDIA NVENC when available, otherwise CPU (libx264).
Output: clips_out/<video_id>/clip_01_8m27s.mp4 ...

Usage:
    python step3_cut.py                       # newest clips_work/*/clips.json
    python step3_cut.py clips_work/ID/clips.json
Face crop needs:  pip install opencv-python
"""
import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from step1_find_peaks import ask, ask_yes_no, fmt_time

OUT_W, OUT_H = 1080, 1920


def find_clips_json(path_arg):
    if path_arg:
        return Path(path_arg)
    found = sorted(Path("clips_work").glob("*/clips.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not found:
        sys.exit("No clips.json found. Run step2_boundaries.py first.")
    return found[0]


def probe_size(video):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True)
    try:
        w, h = r.stdout.strip().split(",")[:2]
        return int(w), int(h)
    except ValueError:
        sys.exit(f"Could not read video size: {r.stderr.strip()}")


def has_nvenc():
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return "h264_nvenc" in r.stdout


def crop_width(src_w, src_h):
    return min(int(src_h * 9 / 16) // 2 * 2, src_w // 2 * 2)


def detect_face_x(video, start, end):
    """Median horizontal face centre (pixels) over the clip, or None."""
    try:
        import cv2
    except ImportError:
        print("  OpenCV not installed (pip install opencv-python). Using center crop.")
        return None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print("  OpenCV couldn't open the video. Using center crop.")
        return None
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    xs, t = [], start
    while t < end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            if len(faces):
                x, _, w, _ = max(faces, key=lambda f: f[2] * f[3])
                xs.append(x + w / 2)
        t += 1.0
    cap.release()
    print(f"  Face found in {len(xs)} sampled frames.")
    return statistics.median(xs) if len(xs) >= 3 else None


def build_filter(mode, src_w, src_h, x_frac=0.5, face_x=None):
    if mode == "blur":
        return (f"[0:v]split=2[bg][fg];"
                f"[bg]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
                f"crop={OUT_W}:{OUT_H},boxblur=25:3[b];"
                f"[fg]scale={OUT_W}:-2[f];"
                f"[b][f]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]")
    cw = crop_width(src_w, src_h)
    if mode == "face" and face_x is not None:
        x = int(face_x - cw / 2)
    else:
        x = int(round((src_w - cw) * x_frac))
    x = max(0, min(x, src_w - cw))
    return (f"[0:v]crop={cw}:{src_h}:{x}:0,"
            f"scale={OUT_W}:{OUT_H}:flags=lanczos,format=yuv420p[v]")


def encode_args(nvenc):
    if nvenc:
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21", "-b:v", "0"]
    return ["-c:v", "libx264", "-crf", "20", "-preset", "medium"]


def cut_clip(video, clip, vf, out, nvenc):
    def run(use_nvenc):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-ss", str(clip["start"]), "-i", str(video), "-t", str(clip["duration"]),
               "-filter_complex", vf, "-map", "[v]", "-map", "0:a?",
               *encode_args(use_nvenc), "-c:a", "aac", "-b:a", "192k",
               "-movflags", "+faststart", str(out)]
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    r = run(nvenc)
    if r.returncode != 0 and nvenc:
        print("  NVENC failed, retrying on CPU...")
        r = run(False)
        nvenc = False
    if r.returncode != 0:
        print(f"  FFmpeg error: {r.stderr.strip()[:400]}")
        return False, nvenc
    return True, nvenc


def choose_framing():
    print("\nHow should I frame the vertical video this run?")
    print("  1) Crop (you choose the horizontal position)")
    print("  2) Blur fit (full video in the middle, blurred background)")
    print("  3) Face crop (follows the face; best for talking-head videos)")
    while True:
        c = ask("Choose 1, 2 or 3: ")
        if c == "1":
            raw = ask("Horizontal position, 0=left 50=center 100=right [50]: ")
            try:
                pos = float(raw) if raw else 50.0
            except ValueError:
                pos = 50.0
            return "crop", max(0.0, min(pos, 100.0)) / 100
        if c == "2":
            return "blur", 0.5
        if c == "3":
            return "face", 0.5


def main():
    ap = argparse.ArgumentParser(description="Step 3: cut and convert to 9:16.")
    ap.add_argument("clips", nargs="?", help="path to clips.json (default: newest)")
    ap.add_argument("--out", default="clips_out", help="output folder (default: clips_out)")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH.")

    cj = find_clips_json(args.clips)
    data = json.loads(cj.read_text(encoding="utf-8"))
    video, clips = data["video_path"], data["clips"]
    if not clips:
        sys.exit("clips.json has no clips.")
    if not Path(video).exists():
        sys.exit(f"Video not found: {video}")

    sel_file = cj.parent / "selection.json"
    if sel_file.exists():
        n_sel = len(json.loads(sel_file.read_text(encoding="utf-8"))["peaks"])
        if n_sel > len(clips):
            print(f"\nNote: you selected {n_sel} peaks in Step 1, but clips.json has only "
                  f"{len(clips)} (clips you skip in Step 2 are not saved). "
                  f"Re-run step2_boundaries.py if that wasn't intended.")

    src_w, src_h = probe_size(video)
    nvenc = has_nvenc()
    out_dir = Path(args.out) / data["video_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{data['title']}: {len(clips)} clip(s), source {src_w}x{src_h}, "
          f"encoder: {'NVIDIA NVENC' if nvenc else 'CPU (libx264)'}")

    preview = ask_yes_no("Cut clip 1 first as a preview before doing the rest?")
    mode, x_frac = choose_framing()

    def render(clip):
        face_x = detect_face_x(video, clip["start"], clip["end"]) if mode == "face" else None
        vf = build_filter(mode, src_w, src_h, x_frac, face_x)
        tag = {"blur": "blur", "face": "face"}.get(mode, f"crop{int(round(x_frac * 100))}")
        name = (f"clip_{clip['index']:02d}_{int(clip['start'] // 60)}m"
                f"{int(clip['start'] % 60):02d}s_{tag}.mp4")
        out = out_dir / name
        print(f"Cutting clip {clip['index']} ({fmt_time(clip['start'])}-{fmt_time(clip['end'])}) -> {out}")
        ok, _ = cut_clip(video, clip, vf, out, nvenc)
        return ok

    done = set()
    if preview:
        while True:
            if render(clips[0]):
                done.add(clips[0]["index"])
            print(f"\nOpen and watch: {out_dir}")
            choice = ask("[c]ontinue with all clips / [r]etry another framing / [q]uit: ").lower()
            if choice == "r":
                mode, x_frac = choose_framing()
                continue
            if choice == "q":
                sys.exit(0)
            break

    for clip in clips:
        if clip["index"] in done:
            continue
        if render(clip):
            done.add(clip["index"])

    print(f"\nDone: {len(done)}/{len(clips)} clip(s) in {out_dir}")
    print("Step 3 done. Come back to the chat for Step 4 (subtitles).")


if __name__ == "__main__":
    main()

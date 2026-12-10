#!/usr/bin/env python3
"""
Step 1: Find the most-replayed moments of a YouTube video.

What it does (asking you at each checkpoint):
  1. Fetches video info and the "most replayed" heatmap via yt-dlp.
  2. Lists the top peak moments.
  3. Lets YOU choose which peaks to keep.
  4. Optionally downloads the video (up to 1080p, mp4).
  5. Saves selection.json for Step 2 (clip boundaries and cutting).

Usage:
    python step1_find_peaks.py "https://www.youtube.com/watch?v=XXXXXXXXXXX"
    python step1_find_peaks.py URL --top 5 --out clips_work
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

try:
    import yt_dlp
except ImportError:
    sys.exit("yt-dlp is not installed. Run: pip install -r requirements.txt")


def fmt_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        sys.exit(0)


def ask_yes_no(prompt: str) -> bool:
    while True:
        answer = ask(f"{prompt} [y/n]: ").lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


def fetch_info(url: str) -> dict:
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def find_peaks(heatmap: list, top_n: int, min_gap: float = 30.0) -> list:
    """Return up to top_n peak moments, best first, at least min_gap seconds apart."""
    n = len(heatmap)
    values = [seg["value"] for seg in heatmap]

    # Light smoothing (3-point moving average) so single noisy bars don't dominate.
    smooth = []
    for i in range(n):
        window = values[max(0, i - 1): i + 2]
        smooth.append(sum(window) / len(window))

    # Local maxima.
    candidates = []
    for i in range(n):
        left = smooth[i - 1] if i > 0 else float("-inf")
        right = smooth[i + 1] if i < n - 1 else float("-inf")
        if smooth[i] >= left and smooth[i] >= right:
            candidates.append(i)
    candidates.sort(key=lambda i: smooth[i], reverse=True)

    peaks = []
    for i in candidates:
        seg = heatmap[i]
        mid = (seg["start_time"] + seg["end_time"]) / 2
        if all(abs(mid - p["peak_time"]) >= min_gap for p in peaks):
            peaks.append({
                "rank": len(peaks) + 1,
                "peak_time": round(mid, 2),
                "start_time": round(seg["start_time"], 2),
                "end_time": round(seg["end_time"], 2),
                "score": round(smooth[i], 4),
            })
        if len(peaks) >= top_n:
            break
    return peaks


def parse_selection(text: str, max_rank: int):
    """'1,3,5' / '1-3' / 'all' -> sorted list of ranks, or None if invalid."""
    text = text.lower().replace(" ", "")
    if text == "all":
        return list(range(1, max_rank + 1))
    chosen = set()
    try:
        for part in text.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                chosen.update(range(int(a), int(b) + 1))
            elif part:
                chosen.add(int(part))
    except ValueError:
        return None
    if not chosen or any(r < 1 or r > max_rank for r in chosen):
        return None
    return sorted(chosen)


def download_video(url: str, folder: Path) -> str:
    opts = {
        "format": "bv*[height<=1080]+ba/b[height<=1080]",
        "merge_output_format": "mp4",
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return info["requested_downloads"][0]["filepath"]


def main():
    parser = argparse.ArgumentParser(description="Step 1: find most-replayed moments.")
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--top", type=int, help="how many peaks to list")
    parser.add_argument("--out", default="clips_work", help="working folder (default: clips_work)")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        print("WARNING: ffmpeg was not found on PATH. Downloading/merging and later steps need it.")

    print("Fetching video info...")
    try:
        info = fetch_info(args.url)
    except Exception as e:  # yt-dlp raises several error types
        sys.exit(f"Could not fetch the video: {e}\nTip: try `pip install -U yt-dlp`.")

    title = info.get("title", "Unknown title")
    duration = info.get("duration") or 0
    video_id = info["id"]
    print(f"\nTitle:    {title}")
    print(f"Duration: {fmt_time(duration)}")

    heatmap = info.get("heatmap")
    if not heatmap:
        print("\nThis video has NO 'most replayed' data (common for newer, short, or low-view videos).")
        print("Fallback options for a later step: score moments by audio energy or transcript content.")
        sys.exit(0)

    # CHECKPOINT 1: how many peaks
    top_n = args.top
    while not top_n or top_n < 1:
        raw = ask("\nHow many peak moments should I list? ")
        top_n = int(raw) if raw.isdigit() else 0

    peaks = find_peaks(heatmap, top_n)
    print(f"\nTop {len(peaks)} most-replayed moments (score 0-1, 1 = most replayed):\n")
    for p in peaks:
        print(f"  #{p['rank']:<2} {fmt_time(p['peak_time']):>8}   score {p['score']:.2f}"
              f"   (segment {fmt_time(p['start_time'])}-{fmt_time(p['end_time'])})")

    # CHECKPOINT 2: which peaks to keep
    selected = None
    while selected is None:
        raw = ask("\nWhich peaks do you want? (e.g. 1,3,5 or 1-3 or 'all' or 'q' to quit): ")
        if raw.lower() == "q":
            sys.exit(0)
        selected = parse_selection(raw, len(peaks))
        if selected is None:
            print("Didn't understand that. Use numbers from the list.")
    peaks = [p for p in peaks if p["rank"] in selected]

    folder = Path(args.out) / video_id
    folder.mkdir(parents=True, exist_ok=True)

    # CHECKPOINT 3: download
    video_path = None
    if ask_yes_no("\nDownload the video now (up to 1080p)?"):
        print("Downloading...")
        video_path = download_video(args.url, folder)
        print(f"Saved: {video_path}")

    selection = {
        "url": args.url,
        "video_id": video_id,
        "title": title,
        "duration": duration,
        "video_path": video_path,
        "peaks": peaks,
    }
    out_file = folder / "selection.json"
    out_file.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"\nSaved selection: {out_file}")
    print("Step 1 done. Come back to the chat for Step 2 (clip boundaries).")


if __name__ == "__main__":
    main()

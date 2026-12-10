#!/usr/bin/env python3
"""
Step 2: Decide where each clip starts and ends.

Reads the selection.json from Step 1, then (you choose each run):
  1) Whisper sentence snapping : transcribe around each peak, cut at sentence breaks
  2) Fixed window              : N seconds before / after the peak
  3) Audio pauses              : cut at quiet moments (no transcription needed)

Clips are 15-30 s by default (hard limit 60 s). You can review every clip
(accept / edit / skip) or accept everything automatically.
Output: clips.json next to selection.json (used by Step 3).

Usage:
    python step2_boundaries.py                      # uses newest clips_work/*/selection.json
    python step2_boundaries.py clips_work/ID/selection.json --model large-v3
"""
import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from step1_find_peaks import ask, ask_yes_no, download_video, fmt_time

HARD_MAX = 60.0
WINDOW = 45.0  # seconds of audio analysed on each side of a peak


# ---------- helpers ----------
def parse_time(text):
    """'83', '1:23' or '1:02:03' -> seconds, or None if invalid."""
    try:
        vals = [float(p) for p in text.strip().split(":")]
    except ValueError:
        return None
    if not 1 <= len(vals) <= 3:
        return None
    t = 0.0
    for v in vals:
        t = t * 60 + v
    return t


def choose_window(peak, starts, ends, lo, hi, target):
    """Pick (start, end) from candidate cut points: contains the peak, lo-hi long,
    closest to target length, with the peak a bit past the middle (lead-up first)."""
    best = None
    for s in starts:
        if s > peak:
            continue
        for e in ends:
            if e <= s or e < peak:
                continue
            d = e - s
            if d < lo or d > hi:
                continue
            pos = (peak - s) / d
            cost = abs(d - target) / target + abs(pos - 0.55) * 1.5
            if best is None or cost < best[0]:
                best = (cost, s, e)
    return (best[1], best[2]) if best else None


def soft_snap(start, end, peak, sents, lo, hi):
    """Nudge a fixed window so it doesn't cut through the middle of a sentence."""
    for s in sents:
        if s["start"] < start < s["end"]:
            if end - s["start"] <= hi:
                start = s["start"]
            elif s["end"] < peak and end - s["end"] >= lo:
                start = s["end"]
            break
    for s in sents:
        if s["start"] < end < s["end"]:
            if s["end"] - start <= hi:
                end = s["end"]
            elif s["start"] > peak and s["start"] - start >= lo:
                end = s["start"]
            break
    return start, end


def add_cuda_dll_dirs():
    """On Windows, make the pip-installed NVIDIA libraries (cuBLAS/cuDNN) findable."""
    import os
    import site
    if os.name != "nt":
        return
    roots = list(site.getsitepackages())
    roots.append(str(Path(sys.prefix) / "Lib" / "site-packages"))
    for root in roots:
        for bin_dir in (Path(root) / "nvidia").glob("*/bin"):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(bin_dir))
            except (OSError, AttributeError):
                pass


def fixed_window(peak, pre, post, duration):
    total = pre + post
    end = min(duration, peak + post)
    start = max(0.0, end - total)
    end = min(duration, start + total)
    return start, end


def build_sentences(words):
    """Group Whisper words into sentence-like chunks (punctuation, pause, or 8 s cap)."""
    sents, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 99
        if (w["word"].strip().endswith((".", "?", "!", "…")) or gap > 0.6
                or (w["end"] - cur[0]["start"]) > 8 or nxt is None):
            sents.append({
                "start": cur[0]["start"], "end": w["end"],
                "text": "".join(x["word"] for x in cur).strip(), "words": cur,
            })
            cur = []
    return sents


def run_ffmpeg(args):
    return subprocess.run(["ffmpeg", "-hide_banner", "-y", *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


_uid = itertools.count(1)  # unique temp names so a viewer holding a file open never blocks us


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)])
        else:
            subprocess.run(["xdg-open", str(path)])
    except Exception as e:
        print(f"  Couldn't open it automatically ({e}). Open it yourself: {path}")


def show_filmstrip(video, start, end, tmp, n=8):
    """Grab n frames across the window, tile them into one image, and open it."""
    dur = end - start
    out = tmp / f"strip_{next(_uid)}.png"
    r = run_ffmpeg(["-ss", str(start), "-t", str(dur), "-i", str(video), "-an",
                    "-vf", f"fps={n / dur:.5f},scale=320:-2,tile=4x{(n + 3) // 4}",
                    "-frames:v", "1", str(out)])
    if r.returncode != 0 or not out.exists():
        print("  Couldn't build the filmstrip.")
        return
    times = ", ".join(fmt_time(start + i * dur / n) for i in range(n))
    print(f"  Filmstrip opened (left to right, top to bottom): {times}")
    open_file(out)


def play_preview(video, start, end, tmp):
    """Cut a small fast copy of the window and open it in the default player."""
    out = tmp / f"preview_{next(_uid)}.mp4"
    print("  Making preview...")
    r = run_ffmpeg(["-ss", str(start), "-i", str(video), "-t", str(end - start),
                    "-vf", "scale=-2:360", "-c:v", "libx264", "-preset", "ultrafast",
                    "-crf", "28", "-c:a", "aac", "-b:a", "96k", str(out)])
    if r.returncode != 0 or not out.exists():
        print("  Couldn't build the preview.")
        return
    open_file(out)


def extract_audio(video, w0, w1, wav):
    run_ffmpeg(["-ss", str(w0), "-t", str(w1 - w0), "-i", str(video),
                "-vn", "-ac", "1", "-ar", "16000", str(wav)])


def silence_points(video, w0, w1):
    r = run_ffmpeg(["-ss", str(w0), "-t", str(w1 - w0), "-i", str(video), "-vn",
                    "-af", "silencedetect=noise=-35dB:d=0.35", "-f", "null", "-"])
    s = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    e = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    return [w0 + (a + b) / 2 for a, b in zip(s, e)]


class Transcriber:
    """faster-whisper on the GPU; falls back to CPU if CUDA isn't set up."""

    def __init__(self, model_name, language, task="transcribe"):
        self.model_name, self.language, self.task = model_name, language, task
        self.model = self.device = None

    def _load(self, device, compute):
        add_cuda_dll_dirs()
        from faster_whisper import WhisperModel
        print(f"Loading Whisper '{self.model_name}' on {device} (first time downloads the model)...")
        self.model = WhisperModel(self.model_name, device=device, compute_type=compute)
        self.device = device

    def _run(self, wav, task=None):
        # Load the 16 kHz mono WAV ourselves so faster-whisper never needs PyAV.
        import wave
        import numpy as np
        with wave.open(str(wav), "rb") as wf:
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        audio = audio.astype(np.float32) / 32768.0
        segments, info = self.model.transcribe(
            audio, language=self.language, task=task or self.task,
            word_timestamps=True, vad_filter=True)
        words = [{"word": w.word, "start": w.start, "end": w.end}
                 for seg in segments for w in (seg.words or [])]
        return words, info.language

    def transcribe(self, wav, task=None):
        if self.model is None:
            try:
                self._load("cuda", "float16")
            except Exception as e:
                print(f"GPU load failed ({e}). Using CPU instead (slower).")
                self._load("cpu", "int8")
        try:
            return self._run(wav, task)
        except Exception as e:
            cuda_error = any(k in str(e).lower() for k in
                             ("cuda", "cublas", "cudnn", "cudart", "gpu", "out of memory"))
            if self.device == "cuda" and cuda_error:
                print(f"GPU transcription failed ({e}). Switching to CPU (slower).")
                self._load("cpu", "int8")
                return self._run(wav, task)
            raise


# ---------- main ----------
def find_selection(path_arg):
    if path_arg:
        return Path(path_arg)
    found = sorted(Path("clips_work").glob("*/selection.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not found:
        sys.exit("No selection.json found. Run step1_find_peaks.py first.")
    return found[0]


def main():
    ap = argparse.ArgumentParser(description="Step 2: choose clip boundaries.")
    ap.add_argument("selection", nargs="?", help="path to selection.json (default: newest)")
    ap.add_argument("--min", type=float, default=15.0, help="min clip length (s)")
    ap.add_argument("--max", type=float, default=30.0, help="max clip length (s)")
    ap.add_argument("--model", default="large-v3", help="faster-whisper model")
    ap.add_argument("--language", default=None, help="force language code, e.g. en (default: auto)")
    args = ap.parse_args()

    lo, hi = args.min, min(args.max, HARD_MAX)
    target = (lo + hi) / 2
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH.")

    sel_path = find_selection(args.selection)
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    folder = sel_path.parent
    duration = float(sel["duration"])
    print(f"\nProject: {sel['title']}  ({len(sel['peaks'])} peaks selected)")

    # Video needed
    video = sel.get("video_path")
    if not video or not Path(video).exists():
        if not ask_yes_no("The video isn't downloaded yet. Download it now?"):
            sys.exit("Step 2 needs the video file. Exiting.")
        video = download_video(sel["url"], folder)
        sel["video_path"] = video
        sel_path.write_text(json.dumps(sel, indent=2), encoding="utf-8")

    # CHECKPOINT 1: method
    print("\nHow should I decide clip start/end this run?")
    print("  1) Whisper sentence snapping (most accurate, needs GPU/CPU transcription)")
    print("  2) Fixed window around the peak")
    print("  3) Audio pauses (cuts at quiet moments)")
    mode = ""
    while mode not in ("1", "2", "3"):
        mode = ask("Choose 1, 2 or 3: ")

    pre, post = 10.0, 15.0
    if mode == "2":
        raw = ask("Seconds BEFORE the peak [10]: ")
        pre = float(raw) if raw.replace(".", "", 1).isdigit() else 10.0
        raw = ask("Seconds AFTER the peak [15]: ")
        post = float(raw) if raw.replace(".", "", 1).isdigit() else 15.0
        if pre + post > HARD_MAX:
            print(f"Total capped to {HARD_MAX:.0f}s.")
            post = HARD_MAX - pre

    # CHECKPOINT 2: review level
    review = ask_yes_no("\nReview each clip before saving? (n = accept all automatically)")

    transcriber = Transcriber(args.model, args.language) if mode == "1" else None
    tmp = folder / "tmp"
    tmp.mkdir(exist_ok=True)
    clips = []

    for peak in sel["peaks"]:
        p = peak["peak_time"]
        w0, w1 = max(0.0, p - WINDOW), min(duration, p + WINDOW)
        print(f"\n--- Peak #{peak['rank']} at {fmt_time(p)} ---")
        text, words, how = "", [], "fixed"
        window = None

        if mode == "1":
            wav = tmp / f"peak{peak['rank']}.wav"
            extract_audio(video, w0, w1, wav)
            print("Transcribing...")
            raw_words, lang = transcriber.transcribe(wav)
            for w in raw_words:
                w["start"] += w0
                w["end"] += w0
            sents = build_sentences(raw_words)
            print(f"  Heard {len(sents)} sentence(s) near the peak.")
            window = choose_window(p, [s["start"] for s in sents],
                                   [s["end"] for s in sents], lo, hi, target)
            soft = False
            if window is None and sents:
                fw = fixed_window(p, 10.0, 15.0, duration)
                window = soft_snap(fw[0], fw[1], p, sents, lo, hi)
                soft = True
            if window:
                how = f"whisper ({lang})" + (", soft-snapped" if soft else "")
                s0, e0 = window
                words = [w for w in raw_words if w["start"] >= s0 - 0.01 and w["end"] <= e0 + 0.01]
                text = " ".join(s["text"] for s in sents if s["start"] >= s0 - 0.01 and s["end"] <= e0 + 0.01)
        elif mode == "3":
            pts = silence_points(video, w0, w1)
            window = choose_window(p, pts, pts, lo, hi, target)
            if window:
                how = "audio pauses"

        if window is None:
            if mode != "2":
                print("Couldn't find clean cut points here; using a fixed window instead.")
            window = fixed_window(p, pre if mode == "2" else 10.0, post if mode == "2" else 15.0, duration)

        start, end = window
        need_strip = True
        # CHECKPOINT 3: per-clip review
        while True:
            print(f"Proposed: {fmt_time(start)} -> {fmt_time(end)}  ({end - start:.1f}s, {how})")
            if text:
                print(f"  Transcript: {text[:200]}")
            if not review:
                break
            if need_strip:
                show_filmstrip(video, start, end, tmp)
                need_strip = False
            choice = ask("[a]ccept / [e]dit times / [p]lay preview / [s]kip : ").lower()
            if choice == "p":
                play_preview(video, start, end, tmp)
                continue
            if choice in ("a", ""):
                break
            if choice == "s":
                start = None
                break
            if choice == "e":
                ns = parse_time(ask("  New start (e.g. 8:35): "))
                ne = parse_time(ask("  New end   (e.g. 9:00): "))
                if ns is None or ne is None or not 0 <= ns < ne <= duration:
                    print("  Invalid times.")
                elif ne - ns > HARD_MAX:
                    print(f"  Too long (max {HARD_MAX:.0f}s).")
                else:
                    if ne - ns < lo:
                        print(f"  Note: shorter than {lo:.0f}s.")
                    start, end, how = ns, ne, "manual"
                    need_strip = True
                    words = [w for w in words if w["start"] >= start and w["end"] <= end]
        if start is None:
            print("Skipped.")
            continue

        clips.append({
            "index": len(clips) + 1, "peak_rank": peak["rank"], "peak_time": p,
            "start": round(start, 2), "end": round(end, 2),
            "duration": round(end - start, 2), "method": how,
            "transcript": text, "words": words,
        })

    out = {"video_path": video, "video_id": sel["video_id"], "title": sel["title"], "clips": clips}
    out_file = folder / "clips.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nSaved {len(clips)} clip(s): {out_file}")
    print("Step 2 done. Come back to the chat for Step 3 (vertical conversion and cutting).")


if __name__ == "__main__":
    main()

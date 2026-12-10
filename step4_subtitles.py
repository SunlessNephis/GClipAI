#!/usr/bin/env python3
"""
Step 4: Add subtitles to the vertical clips (burned-in video + .srt file).

Reads clips.json (Step 2) and the vertical clips from clips_out/ (Step 3).
Each run you choose:
  - Language : English / Japanese / auto-detect / other code
  - Style    : classic lines / short punchy chunks / word-by-word highlight
  - Position : lower-middle (above app buttons) / dead center
Checkpoints: review and fix captions per clip, then a preview of clip 1.

Output: clips_out/<video_id>/final/clip_01_..._blur.mp4 and .srt

Usage:
    python step4_subtitles.py                  # newest clips_work/*/clips.json
    python step4_subtitles.py clips.json --font "Yu Gothic"
"""
import argparse
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from step1_find_peaks import ask, ask_yes_no, fmt_time
from step2_boundaries import Transcriber, extract_audio, open_file
from step3_cut import encode_args, has_nvenc

HARD_END = (".", "?", "!", "…", "。", "？", "！")
SOFT_END = (",", ";", ":", "、", "，")

STYLES = {
    "classic": dict(size=58, outline=4, max_units=52, max_tokens=14, max_dur=4.5, karaoke=False),
    "punchy": dict(size=96, outline=6, max_units=16, max_tokens=4, max_dur=2.0, karaoke=False),
    "karaoke": dict(size=72, outline=5, max_units=40, max_tokens=6, max_dur=3.0, karaoke=True),
}


def load_env_file():
    """Load KEY=VALUE lines from a .env file (project folder or next to this script)
    into the environment, without overriding variables that are already set."""
    for folder in (Path.cwd(), Path(__file__).resolve().parent):
        env = folder / ".env"
        if not env.is_file():
            continue
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value
        return env
    return None


# ---------- text helpers ----------
def is_cjk(ch):
    return "\u3000" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef"


def has_cjk(text):
    return any(is_cjk(c) for c in text)


def units(text):
    """Rough on-screen width: CJK characters are twice as wide as Latin ones."""
    return sum(2 if is_cjk(c) else 1 for c in text.strip())


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ass_time(t):
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def cue_text(cue):
    return "".join(t["word"] for t in cue["tokens"]).strip()


# ---------- caption building ----------
def build_cues(words, st, duration):
    cues, cur = [], []

    def flush():
        nonlocal cur
        if cur:
            cues.append({"start": cur[0]["start"], "end": cur[-1]["end"], "tokens": cur})
            cur = []

    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        text = w["word"].strip()
        u = sum(units(x["word"]) for x in cur)
        latin_tokens = sum(1 for x in cur if not has_cjk(x["word"]))
        gap = (nxt["start"] - w["end"]) if nxt else 99
        full = nxt is not None and (
            u + units(nxt["word"]) > st["max_units"]
            or (latin_tokens >= st["max_tokens"] and not has_cjk(nxt["word"])))
        if (nxt is None or full or gap > 0.7 or text.endswith(HARD_END)
                or (text.endswith(SOFT_END) and u >= 0.6 * st["max_units"])
                or (w["end"] - cur[0]["start"]) >= st["max_dur"]):
            flush()

    # Hold each caption a little, but never into the next one or past the clip end.
    for i, c in enumerate(cues):
        limit = cues[i + 1]["start"] if i + 1 < len(cues) else duration
        c["end"] = max(min(c["end"] + 0.2, limit, duration), c["start"] + 0.3)
    return cues


def retokenize(cue, new_text):
    """After a manual edit, spread the new words evenly over the caption's time span."""
    s, e = cue["tokens"][0]["start"], cue["tokens"][-1]["end"]
    new_text = new_text.strip()
    if has_cjk(new_text) and " " not in new_text:
        parts = list(new_text)
    else:
        parts = [(" " if j else "") + p for j, p in enumerate(new_text.split())]
    if not parts:
        return
    step = (e - s) / len(parts)
    cue["tokens"] = [{"word": p, "start": s + j * step, "end": s + (j + 1) * step}
                     for j, p in enumerate(parts)]


# ---------- file writers ----------
def write_srt(cues, path):
    lines = []
    for i, c in enumerate(cues, 1):
        lines += [str(i), f"{srt_time(c['start'])} --> {srt_time(c['end'])}", cue_text(c), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def esc_ass(t):
    return t.replace("{", "(").replace("}", ")")


def ass_text(cue, karaoke):
    toks = cue["tokens"]
    if not karaoke:
        return esc_ass(cue_text(cue))
    out = []
    for j, t in enumerate(toks):
        nxt_start = toks[j + 1]["start"] if j + 1 < len(toks) else t["end"]
        k = max(1, round((nxt_start - t["start"]) * 100))
        word = t["word"].lstrip() if j == 0 else t["word"]
        out.append(f"{{\\k{k}}}{esc_ass(word)}")
    return "".join(out)


def write_ass(cues, st, position, font, path):
    align, margin_v = (2, 420) if position == "lower" else (5, 0)
    primary = "&H0000FFFF" if st["karaoke"] else "&H00FFFFFF"  # yellow = highlighted words
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n"
        "WrapStyle: 0\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{st['size']},{primary},&H00FFFFFF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{st['outline']},2,{align},80,80,{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    body = "".join(
        f"Dialogue: 0,{ass_time(c['start'])},{ass_time(c['end'])},Default,,0,0,0,,"
        f"{ass_text(c, st['karaoke'])}\n" for c in cues)
    path.write_text(header + body, encoding="utf-8")


def burn(src, ass_path, out, nvenc):
    """Burn the .ass file into the video. Runs inside the .ass folder so the filter
    path is a plain filename (avoids Windows drive-letter escaping problems)."""
    def run(use_nvenc):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src.resolve()),
               "-vf", f"ass={ass_path.name}", "-map", "0:v", "-map", "0:a?",
               *encode_args(use_nvenc), "-pix_fmt", "yuv420p", "-c:a", "copy",
               "-movflags", "+faststart", str(out.resolve())]
        return subprocess.run(cmd, cwd=str(ass_path.parent), capture_output=True,
                              text=True, encoding="utf-8", errors="replace")

    r = run(nvenc)
    if r.returncode != 0 and nvenc:
        print("  NVENC failed, retrying on CPU...")
        r = run(False)
    if r.returncode != 0:
        print(f"  FFmpeg error: {r.stderr.strip()[:500]}")
        return False
    return True


# ---------- interaction ----------
def choose_language():
    """Returns (audio_language, task). task 'translate' makes English subtitles from other speech."""
    print("\nWhat is the audio in this video?")
    print("  1) English (subtitles as heard)")
    print("  2) Mainly Japanese -> translate into English subtitles")
    print("  3) Auto-detect each clip (subtitles in whatever language is heard)")
    print("  4) Another language (type its code, e.g. ko, es, tl)")
    while True:
        c = ask("Choose 1-4: ")
        if c == "1":
            return "en", "transcribe"
        if c == "2":
            return "ja", "translate"
        if c == "3":
            return None, "transcribe"
        if c == "4":
            code = ask("Language code: ").lower()
            if code:
                translate = ask_yes_no("Translate it into English subtitles?")
                return code, "translate" if translate else "transcribe"


def choose_engine(language):
    """Pick how Japanese (or other) speech becomes English. Returns (engine, translator)."""
    print("\nTranslation engine:")
    print("  1) DeepL (better quality; needs a DeepL API key, a free plan exists)")
    print("  2) Whisper built-in translation (no key needed)")
    c = ""
    while c not in ("1", "2"):
        c = ask("Choose 1 or 2: ")
    if c == "2":
        return "whisper", None
    try:
        import deepl
    except ImportError:
        print("The 'deepl' package isn't installed (pip install deepl). Using Whisper translation.")
        return "whisper", None
    key = os.environ.get("DEEPL_API_KEY") or getpass.getpass(
        "DeepL API key (hidden, used for this run only; or set DEEPL_API_KEY): ").strip()
    try:
        translator = deepl.Translator(key)
        usage = translator.get_usage()
        used = getattr(getattr(usage, "character", None), "count", None)
        limit = getattr(getattr(usage, "character", None), "limit", None)
        if used is not None and limit:
            print(f"DeepL connected. Characters used this period: {used:,} / {limit:,}")
    except Exception as e:
        print(f"DeepL key check failed ({e}). Using Whisper translation.")
        return "whisper", None
    return "deepl", translator


def split_sentences(words):
    """Group source-language words into sentences for translation."""
    sents, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 99
        if (nxt is None or w["word"].strip().endswith(HARD_END)
                or gap > 1.0 or (w["end"] - cur[0]["start"]) > 15):
            sents.append(cur)
            cur = []
    return sents


def spread_words(text, start, end):
    """Place English words across a time span, longer words taking more time."""
    parts = text.split()
    if not parts:
        return []
    weights = [len(p) + 1 for p in parts]
    total, t, out = sum(weights), start, []
    for j, (p, wt) in enumerate(zip(parts, weights)):
        d = (end - start) * wt / total
        out.append({"word": (" " if j else "") + p, "start": t, "end": t + d})
        t += d
    return out


def deepl_translate_words(words, translator, source_code):
    """Translate sentence by sentence with DeepL and re-time the English words."""
    sents = [s for s in split_sentences(words) if "".join(w["word"] for w in s).strip()]
    if not sents:
        return []
    texts = ["".join(w["word"] for w in s).strip() for s in sents]
    results = translator.translate_text(texts, source_lang=source_code.upper(), target_lang="EN-US")
    out = []
    for s, r in zip(sents, results):
        out += spread_words(r.text, s[0]["start"], s[-1]["end"])
    return out


def choose_look():
    print("\nCaption style:")
    print("  1) Classic lines (full sentences)")
    print("  2) Punchy (2-4 big words at a time)")
    print("  3) Karaoke (word-by-word highlight)")
    style = ""
    while style not in ("1", "2", "3"):
        style = ask("Choose 1, 2 or 3: ")
    print("\nCaption position:")
    print("  1) Lower-middle (above the app buttons)")
    print("  2) Dead center")
    pos = ""
    while pos not in ("1", "2"):
        pos = ask("Choose 1 or 2: ")
    return ["classic", "punchy", "karaoke"][int(style) - 1], "lower" if pos == "1" else "center"


def review_clip(clip):
    while True:
        print(f"\nClip {clip['index']} ({clip['lang'] or '?'}): {len(clip['cues'])} caption(s)")
        for n, c in enumerate(clip["cues"], 1):
            print(f"  {n}) {c['start']:5.1f}-{c['end']:5.1f}s  {cue_text(c)}")
        choice = ask("[a]ccept / [e]dit a caption / [d]elete a caption / [s]kip captions for this clip: ").lower()
        if choice in ("a", ""):
            return
        if choice == "s":
            clip["skip"] = True
            return
        if choice in ("e", "d"):
            n = ask("  Caption number: ")
            if not n.isdigit() or not 1 <= int(n) <= len(clip["cues"]):
                print("  Invalid number.")
                continue
            idx = int(n) - 1
            if choice == "d":
                del clip["cues"][idx]
            else:
                new = ask("  New text: ")
                if new:
                    retokenize(clip["cues"][idx], new)


def find_clips_json(path_arg):
    if path_arg:
        return Path(path_arg)
    found = sorted(Path("clips_work").glob("*/clips.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not found:
        sys.exit("No clips.json found. Run step2_boundaries.py first.")
    return found[0]


def collect_vertical_files(out_dir):
    """{tag: {clip_index: path}} from Step 3 filenames like clip_01_8m32s_blur.mp4"""
    found = {}
    for f in sorted(out_dir.glob("clip_*.mp4")):
        m = re.match(r"clip_(\d+)_\d+m\d+s_(.+)$", f.stem)
        if m:
            found.setdefault(m.group(2), {})[int(m.group(1))] = f
    return found


def main():
    ap = argparse.ArgumentParser(description="Step 4: add subtitles.")
    ap.add_argument("clips", nargs="?", help="path to clips.json (default: newest)")
    ap.add_argument("--out", default="clips_out", help="Step 3 output folder (default: clips_out)")
    ap.add_argument("--model", default="large-v3", help="faster-whisper model")
    ap.add_argument("--font", default=None, help="force a font name (default: Arial / Yu Gothic for Japanese)")
    args = ap.parse_args()

    load_env_file()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH.")
    cj = find_clips_json(args.clips)
    data = json.loads(cj.read_text(encoding="utf-8"))
    out_dir = Path(args.out) / data["video_id"]
    files = collect_vertical_files(out_dir)
    if not files:
        sys.exit(f"No vertical clips in {out_dir}. Run step3_cut.py first.")

    # CHECKPOINT 1: which framing version to subtitle
    tag = next(iter(files))
    if len(files) > 1:
        tags = list(files)
        print("\nFound several versions of the clips:")
        for i, t in enumerate(tags, 1):
            print(f"  {i}) {t}  ({len(files[t])} clip(s))")
        pick = ""
        while not (pick.isdigit() and 1 <= int(pick) <= len(tags)):
            pick = ask("Which version should get subtitles? ")
        tag = tags[int(pick) - 1]

    clips = []
    for c in data["clips"]:
        src = files[tag].get(c["index"])
        if src is None:
            print(f"Note: no '{tag}' file for clip {c['index']}; skipping it.")
            continue
        clips.append({**c, "src": src, "lang": None, "skip": False, "cues": []})
    if not clips:
        sys.exit("Nothing to subtitle.")

    # CHECKPOINT 2: choices for this run
    language, task = choose_language()
    engine, translator = ("whisper", None)
    if task == "translate":
        engine, translator = choose_engine(language)
    # With DeepL, Whisper only transcribes the original speech; DeepL does the translating.
    whisper_task = "translate" if (task == "translate" and engine == "whisper") else "transcribe"
    style_name, position = choose_look()
    review = ask_yes_no("\nReview and fix captions for each clip?")
    preview = ask_yes_no("Burn clip 1 first as a preview before doing the rest?")

    # Words: reuse Step 2's Whisper words when the language matches, else transcribe the clip
    transcriber = Transcriber(args.model, language, whisper_task)
    tmp = out_dir / "tmp_sub"
    tmp.mkdir(exist_ok=True)
    for clip in clips:
        m = re.search(r"whisper \((\w+)", clip.get("method", ""))
        if (whisper_task == "transcribe" and clip.get("words") and m
                and (language is None or language == m.group(1))):
            clip["words"] = [
                {"word": w["word"], "start": max(0.0, w["start"] - clip["start"]),
                 "end": min(clip["duration"], w["end"] - clip["start"])}
                for w in clip["words"]]
            clip["lang"] = m.group(1)
            print(f"Clip {clip['index']}: reusing Whisper words from Step 2.")
        else:
            print(f"Clip {clip['index']}: transcribing...")
            wav = tmp / f"c{clip['index']}.wav"
            extract_audio(clip["src"], 0, clip["duration"], wav)
            clip["words"], clip["lang"] = transcriber.transcribe(wav)
        if engine == "deepl":
            try:
                clip["words"] = deepl_translate_words(clip["words"], translator, language)
                clip["lang"] = f"{clip['lang']}->en (DeepL)"
            except Exception as e:
                print(f"  DeepL failed for clip {clip['index']} ({e}). Using Whisper translation instead.")
                wav = tmp / f"c{clip['index']}.wav"
                extract_audio(clip["src"], 0, clip["duration"], wav)
                clip["words"], clip["lang"] = transcriber.transcribe(wav, task="translate")
                clip["lang"] = f"{clip['lang']}->en"
        elif task == "translate":
            clip["lang"] = f"{clip['lang']}->en"

    nvenc = has_nvenc()
    final_dir = out_dir / "final"
    final_dir.mkdir(exist_ok=True)

    def render(clip):
        dest = final_dir / clip["src"].name
        if clip["skip"] or not clip["cues"]:
            shutil.copy(clip["src"], dest)
            print(f"Clip {clip['index']}: no captions, copied as is -> {dest}")
            return True
        st = STYLES[style_name]
        font = args.font or ("Yu Gothic" if has_cjk(" ".join(cue_text(c) for c in clip["cues"])) else "Arial")
        write_srt(clip["cues"], dest.with_suffix(".srt"))
        ass = final_dir / f"{clip['src'].stem}.ass"
        write_ass(clip["cues"], st, position, font, ass)
        print(f"Clip {clip['index']}: burning captions ({font}) -> {dest}")
        ok = burn(clip["src"], ass, dest, nvenc)
        if ok:
            ass.unlink(missing_ok=True)
        return ok

    while True:
        st = STYLES[style_name]
        for clip in clips:
            clip["skip"] = False
            clip["cues"] = build_cues(clip["words"], st, clip["duration"])
            if not clip["cues"]:
                print(f"Clip {clip['index']}: no speech found.")
        if review:
            for clip in clips:
                if clip["cues"]:
                    review_clip(clip)
        first = next((c for c in clips if c["cues"] and not c["skip"]), None)
        if preview and first:
            if render(first):
                open_file(final_dir / first["src"].name)
            choice = ask("\n[c]ontinue with all clips / [r]etry another style or position / [q]uit: ").lower()
            if choice == "r":
                style_name, position = choose_look()
                continue
            if choice == "q":
                sys.exit(0)
            done = {first["index"]}
        else:
            done = set()
        break

    for clip in clips:
        if clip["index"] not in done and render(clip):
            done.add(clip["index"])

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nDone: {len(done)}/{len(clips)} clip(s) in {final_dir}")


if __name__ == "__main__":
    main()

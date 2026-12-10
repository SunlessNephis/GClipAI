# Stream & Video Clipper: Project Handoff

Upload this file at the start of a new chat and say: "Continue this project from the handoff."
Last updated: 2026-11-17

## 1. Goal
A program that automatically makes short clips (15-30 s target, never over 60 s) from:
- **Videos:** user pastes a YouTube link; the tool finds the most-replayed moments and clips them.
- **Live streams:** clip start/end is triggered by chat engagement (keyword/message-rate spikes) or by a manual toggle/command.
- Automatic subtitles using Whisper.

## 2. Working preferences (how the user wants me to work)
- **Ask for human input at every major step** (checkpoints below). Do not run ahead.
- Clarify before coding; do not dump all the code at once.
- The user may later request adjustments, e.g. **machine learning for transcription and keyword valuing** (scoring moments by what is said).

## 3. Decisions made
| Topic | Decision |
|---|---|
| Platforms for live mode | Multiple (Twitch, YouTube Live, Kick) |
| How it runs | Local Python tool; CLI first, simple GUI later |
| Build order | 1) YouTube link clipper, 2) live stream clipper |
| Output format | Vertical 9:16 (TikTok/Shorts/Reels) |
| Vertical conversion method | **Chosen per run** (center crop / face-subject tracking / blurred-background fit) |
| Clips per video | **Set per run** by the user |
| Subtitles | Whisper; **both** burned-in and a separate `.srt` |
| Approval/review level | **Set per run** (review every candidate / only final clips / auto-export) |
| Hardware | Windows + NVIDIA GPU, so faster-whisper `large-v3` on CUDA and FFmpeg NVENC encoding |

## 4. Planned stack
- `yt-dlp` for metadata, the "most replayed" heatmap, and downloading
- `FFmpeg` (with NVENC) for cutting, cropping, and burning in subtitles
- `faster-whisper` (CUDA) for transcription with word-level timestamps
- Live mode (later): Twitch IRC/EventSub, YouTube Live chat (API or pytchat), Kick (unofficial websocket, may break), plus a rolling video buffer so clips can include the moments *before* a chat spike

## 5. Build plan and checkpoints
1. **Step 1: Peak finder** (DONE, code delivered): fetch video info, read heatmap, list top peaks, user picks peaks, optionally download video, save `selection.json`.
2. **Step 2: Clip boundaries**: choose start/end around each peak (15-30 s, max 60). Checkpoint: user approves/adjusts boundaries.
3. **Step 3: Cutting and vertical conversion**: user chooses framing method this run. Checkpoint: preview/approve clips.
4. **Step 4: Subtitles**: faster-whisper, burned-in + `.srt`. Still to ask: subtitle language and caption style (font, size, position, word highlighting).
5. **Step 5: GUI**.
6. **Step 6: Live mode**: chat-spike detection, keyword triggers, manual start/stop toggle, rolling buffer.

## 6. Technical notes and known caveats
- YouTube has **no official API for "most replayed"**. yt-dlp exposes it as `info["heatmap"]` (a list of `{start_time, end_time, value}`), but only for videos that have the data (usually longer, popular videos). **Fallback when missing:** score moments by audio energy and/or transcript content. Not built yet; offer this to the user.
- yt-dlp breaks often when YouTube changes; the first fix for extraction errors is `pip install -U yt-dlp`.
- FFmpeg must be installed and on PATH (needed for merging video/audio).
- Kick chat has no official stable API; expect fragility.
- Respect creators' rights and platform ToS when clipping and reposting other people's content.

## 7. Step 1 deliverables
- `step1_find_peaks.py`: the script
- `requirements.txt`
- Output: `clips_work/<video_id>/selection.json` (and the downloaded `.mp4` if the user agrees), which Step 2 reads.

`selection.json` shape:
```json
{
  "url": "...", "video_id": "...", "title": "...", "duration": 1234,
  "video_path": "clips_work/<id>/<id>.mp4",
  "peaks": [ {"rank": 1, "peak_time": 312.5, "start_time": 300.0, "end_time": 325.0, "score": 0.97} ]
}
```

## 8. Open questions for later
- Subtitle language(s) and caption styling
- Whether to build the audio/transcript fallback scoring (and the ML keyword-valuing idea) before or after live mode
- Where to save output clips (default `clips_out/`)

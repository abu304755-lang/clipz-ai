import os
import re
import subprocess
import tempfile
from pathlib import Path

import gradio as gr
import yt_dlp
from faster_whisper import WhisperModel

APP_DIR = Path("/tmp/clipz_ai")
APP_DIR.mkdir(exist_ok=True)

MAX_MINUTES = int(os.getenv("MAX_VIDEO_MINUTES", "60"))
MAX_CLIPS = 5
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")


def run(cmd):
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stdout[-5000:])
    return p.stdout


def valid_url(url):
    pattern = r"^https?://(www\.)?(youtube\.com|youtu\.be|m\.youtube\.com|twitch\.tv)/"
    return bool(re.match(pattern, (url or "").strip(), re.I))


def download_video(url, workdir):
    if not valid_url(url):
        raise ValueError("Paste a valid public YouTube or Twitch VOD URL.")

    opts = {
        "outtmpl": str(workdir / "source.%(ext)s"),
        "format": "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 25,
        "retries": 2,
        "match_filter": yt_dlp.utils.match_filter_func(
            f"duration <= {MAX_MINUTES * 60}"
        ),
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)

    candidates = [
        p for p in workdir.glob("source.*")
        if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")
    ]
    if not candidates:
        raise RuntimeError(
            "The video could not be downloaded or the platform did not provide "
            "a compatible format."
        )

    return candidates[0], info.get("title", "video"), info.get("duration", 0)


def transcribe(video):
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(video),
        vad_filter=True,
        word_timestamps=False,
    )

    rows = []
    for segment in segments:
        txt = (segment.text or "").strip()
        if txt:
            rows.append({
                "start": float(segment.start),
                "end": float(segment.end),
                "text": txt,
            })
    return rows


def make_candidates(rows, duration, clip_len=35):
    # Sliding windows every 12 seconds; score transcript excitement and speech density.
    windows = []
    start = 0.0

    while start < max(0, duration - 5):
        end = min(start + clip_len, duration)
        parts = [
            row for row in rows
            if row["end"] > start and row["start"] < end
        ]
        text = " ".join(row["text"] for row in parts).strip()

        if len(text.split()) >= 12:
            words = re.findall(r"[A-Za-z']+", text.lower())
            excitement = sum(word in {
                "wow", "what", "bro", "no", "oh", "damn", "crazy",
                "insane", "wait", "lets", "let's", "omg", "nah",
                "yes", "yeah", "run", "help", "screaming", "laughing",
            } for word in words)
            punctuation = text.count("!") + text.count("?")
            density = min(len(words) / max(clip_len, 1), 4)
            score = excitement * 1.7 + punctuation * 1.2 + density * 2
            windows.append((score, start, end, text))

        start += 12

    windows.sort(reverse=True, key=lambda item: item[0])

    chosen = []
    for item in windows:
        _, start, end, _ = item
        if all(end <= chosen_start or start >= chosen_end
               for _, chosen_start, chosen_end, _ in chosen):
            chosen.append(item)
        if len(chosen) >= MAX_CLIPS:
            break

    return sorted(chosen, key=lambda item: item[1])


def ass_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def write_ass(rows, start, end, path):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,62,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,1,0,0,0,100,100,0,0,1,5,2,2,70,70,250,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]
    for row in rows:
        caption_start = max(0, row["start"] - start)
        caption_end = min(end - start, row["end"] - start)
        if caption_end <= caption_start:
            continue

        caption = (
            row["text"]
            .replace("{", "")
            .replace("}", "")
            .replace("\n", " ")
        )
        lines.append(
            f"Dialogue: 0,{ass_time(caption_start)},{ass_time(caption_end)},"
            f"Default,,0,0,0,,{caption}\n"
        )

    path.write_text("".join(lines), encoding="utf-8")


def render_clip(video, rows, start, end, idx, outdir):
    ass_file = outdir / f"captions_{idx}.ass"
    write_ass(rows, start, end, ass_file)

    output = outdir / f"clip_{idx}.mp4"
    vf = f"scale=-2:1280,crop=720:1280,ass={ass_file.as_posix()}"

    run([
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", str(video),
        "-t", str(end - start),
        "-vf", vf,
        "-r", "30",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "24",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(output),
    ])

    return output


def process(url, consent, progress=gr.Progress()):
    if not consent:
        raise gr.Error("Please confirm you have permission to use this video.")
    if not (url or "").strip():
        raise gr.Error("Paste a YouTube or Twitch VOD link.")

    workdir = Path(tempfile.mkdtemp(prefix="clipz_"))

    try:
        progress(0.05, desc="Checking link and downloading video…")
        video, title, duration = download_video(url.strip(), workdir)

        if duration and duration > MAX_MINUTES * 60:
            raise gr.Error(
                f"This demo is limited to {MAX_MINUTES} minutes per video."
            )

        progress(0.28, desc="Transcribing audio for highlight detection…")
        rows = transcribe(video)
        if not rows:
            raise gr.Error("No speech was detected in this video.")

        progress(0.60, desc="Finding exciting moments…")
        actual_duration = duration or max(row["end"] for row in rows)
        picks = make_candidates(rows, actual_duration)

        if not picks:
            raise gr.Error(
                "No suitable highlight windows found. Try a video with clear speech."
            )

        outputs = []
        for i, (_, start, end, _) in enumerate(picks, 1):
            progress(
                0.60 + 0.08 * i,
                desc=f"Rendering clip {i}/{len(picks)} with captions…",
            )
            outputs.append(
                render_clip(video, rows, start, end, i, workdir)
            )

        return (
            [str(path) for path in outputs],
            f"Finished: {len(outputs)} clips from “{title}”. "
            "Captions are burned in.",
        )

    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Could not create clips: {exc}")


with gr.Blocks(
    title="Clipz AI",
    theme=gr.themes.Soft(primary_hue="purple"),
) as demo:
    gr.Markdown(
        "# ✂️ CLIPZ AI\n"
        "Paste a public YouTube or Twitch VOD link. Clipz will transcribe it, "
        "rank likely highlights, add captions and render vertical MP4 clips."
    )
    gr.Markdown(
        f"**Demo limits:** up to {MAX_MINUTES} minutes per source video, "
        f"up to {MAX_CLIPS} clips. Processing may be slow on free CPU hosting."
    )

    url = gr.Textbox(
        label="YouTube or Twitch VOD link",
        placeholder="https://www.youtube.com/watch?v=… or "
                    "https://www.twitch.tv/videos/…",
    )
    consent = gr.Checkbox(
        label="I own this video or have permission to download, edit and publish clips from it."
    )
    go = gr.Button("Generate my clips", variant="primary")
    gallery = gr.Files(
        label="Download your vertical MP4 clips",
        file_count="multiple",
    )
    status = gr.Markdown()

    go.click(
        process,
        inputs=[url, consent],
        outputs=[gallery, status],
    )

    gr.Markdown(
        "Note: Highlight detection is an automatic transcript-based estimate, "
        "not a guarantee of the funniest moments. Some videos may be unavailable "
        "due to platform restrictions, age gates, region limits or creator settings. "
        "Use only videos you have rights to use."
    )

demo.queue(max_size=2).launch(
    server_name="0.0.0.0",
    server_port=7860,
)

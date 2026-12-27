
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

MAX_MINUTES = int(os.getenv("MAX_VIDEO_MINUTES", "20"))
MAX_CLIPS = 5
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")


def run(cmd):
    process = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    if process.returncode != 0:
        raise RuntimeError(process.stdout[-5000:])

    return process.stdout


def valid_url(url):
    pattern = (
        r"^https?://(www\.)?"
        r"(youtube\.com|youtu\.be|m\.youtube\.com|twitch\.tv)/"
    )
    return bool(re.match(pattern, (url or "").strip(), re.I))


def download_video(url, workdir):
    if not valid_url(url):
        raise ValueError(
            "Please enter a valid public YouTube or Twitch video URL."
        )

    opts = {
        "outtmpl": str(workdir / "source.%(ext)s"),
        "format": "best[height<=720]/best",
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
        "socket_timeout": 60,
        "retries": 3,
        "continuedl": True,
        "overwrites": True,
        "merge_output_format": "mp4",
        "match_filter": yt_dlp.utils.match_filter_func(
            f"duration <= {MAX_MINUTES * 60}"
        ),
    }

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)

            possible_files = []

            for item in info.get("requested_downloads", []):
                filepath = item.get("filepath")
                if filepath:
                    possible_files.append(Path(filepath))

            possible_files.append(Path(ydl.prepare_filename(info)))

        possible_files.extend(workdir.glob("source.*"))

        for path in possible_files:
            if (
                path.exists()
                and path.is_file()
                and path.stat().st_size > 0
                and path.suffix.lower() in (
                    ".mp4", ".mkv", ".webm", ".mov", ".ts"
                )
            ):
                return (
                    path,
                    info.get("title", "video"),
                    info.get("duration", 0),
                )

        found = [p.name for p in workdir.iterdir() if p.is_file()]

        raise RuntimeError(
            "Download finished but no supported video file was found. "
            f"Files found: {found}"
        )

    except Exception as exc:
        raise RuntimeError(
            f"Video download failed: {str(exc)}"
        ) from exc


def transcribe(video):
    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type="int8",
    )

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

            excitement = sum(
                word in {
                    "wow", "what", "bro", "no", "oh", "damn",
                    "crazy", "insane", "wait", "lets", "let's",
                    "omg", "nah", "yes", "yeah", "run", "help",
                    "screaming", "laughing",
                }
                for word in words
            )

            punctuation = text.count("!") + text.count("?")
            density = min(len(words) / max(clip_len, 1), 4)

            score = (
                excitement * 1.7
                + punctuation * 1.2
                + density * 2
            )

            windows.append((score, start, end, text))

        start += 12

    windows.sort(reverse=True, key=lambda item: item[0])

    chosen = []

    for item in windows:
        _, start, end, _ = item

        if all(
            end <= chosen_start or start >= chosen_end
            for _, chosen_start, chosen_end, _ in chosen
        ):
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
            f"Dialogue: 0,{ass_time(caption_start)},"
            f"{ass_time(caption_end)},Default,,0,0,0,,{caption}\n"
        )

    path.write_text("".join(lines), encoding="utf-8")


def render_clip(video, rows, start, end, idx, outdir):
    ass_file = outdir / f"captions_{idx}.ass"
    write_ass(rows, start, end, ass_file)

    output = outdir / f"clip_{idx}.mp4"

    vf = (
        "scale=720:1280:force_original_aspect_ratio=increase,"
        "crop=720:1280,"
        f"ass={ass_file.as_posix()}"
    )

    run([
        "ffmpeg",
        "-y",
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
        raise gr.Error(
            "Please confirm that you have permission to use this video."
        )

    if not (url or "").strip():
        raise gr.Error("Please paste a video link.")

    workdir = Path(tempfile.mkdtemp(prefix="clipz_"))

    try:
        progress(0.05, desc="Checking link and downloading video...")

        video, title, duration = download_video(
            url.strip(),
            workdir,
        )

        if duration and duration > MAX_MINUTES * 60:
            raise gr.Error(
                f"This demo is limited to {MAX_MINUTES} minutes."
            )

        progress(0.28, desc="Transcribing audio...")

        rows = transcribe(video)

        if not rows:
            raise gr.Error("No speech was detected in this video.")

        progress(0.60, desc="Finding exciting moments...")

        actual_duration = duration or max(
            row["end"] for row in rows
        )

        picks = make_candidates(rows, actual_duration)

        if not picks:
            raise gr.Error(
                "No suitable highlights found. Try a video with clear speech."
            )

        outputs = []

        for i, (_, start, end, _) in enumerate(picks, 1):
            progress(
                0.60 + 0.08 * i,
                desc=f"Rendering clip {i}/{len(picks)}...",
            )

            outputs.append(
                render_clip(
                    video,
                    rows,
                    start,
                    end,
                    i,
                    workdir,
                )
            )

        return (
            [str(path) for path in outputs],
            f"Finished: {len(outputs)} clips from '{title}'. "
            "Captions are burned in.",
        )

    except gr.Error:
        raise

    except Exception as exc:
        raise gr.Error(
            f"Could not create clips: {str(exc)}"
        )


with gr.Blocks(
    title="Clipz AI",
    theme=gr.themes.Soft(primary_hue="purple"),
) as demo:

    gr.Markdown(
        "# ✂️ CLIPZ AI\n"
        "Turn authorized video links into automatic highlight clips."
    )

    gr.Markdown(
        f"**Demo limits:** {MAX_MINUTES} minutes per video, "
        f"up to {MAX_CLIPS} clips. Free hosting may be slow."
    )

    url = gr.Textbox(
        label="YouTube or Twitch VOD link",
        placeholder="Paste a public video link here",
    )

    consent = gr.Checkbox(
        label=(
            "I own this video or have permission to download, "
            "edit and publish clips from it."
        )
    )

    go = gr.Button(
        "Generate my clips",
        variant="primary",
    )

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
        "Some videos cannot be downloaded because of platform "
        "restrictions, creator settings, or hosting limitations. "
        "Use only videos you have rights to use."
    )


demo.queue(max_size=2).launch(
    server_name="0.0.0.0",
    server_port=7860,
)

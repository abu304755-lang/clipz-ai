
import os
import re
import gc
import subprocess
import tempfile
import textwrap
from pathlib import Path

import gradio as gr
import yt_dlp
from faster_whisper import WhisperModel


# ---------------- SETTINGS ----------------

APP_DIR = Path("/tmp/clipz_ai")
APP_DIR.mkdir(parents=True, exist_ok=True)

MAX_MINUTES = int(os.getenv("MAX_VIDEO_MINUTES", "20"))
MAX_CLIPS = 5
CLIP_SECONDS = 30
CHUNK_SECONDS = 60
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}

_whisper_model = None


# ---------------- URL CHECK ----------------

def valid_url(url):
    url = (url or "").strip().lower()

    allowed = (
        "youtube.com/",
        "youtu.be/",
        "twitch.tv/",
    )

    return (
        url.startswith(("https://", "http://"))
        and any(domain in url for domain in allowed)
    )


# ---------------- COMMAND HELPER ----------------

def run_command(command, error_message):
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            error_message + ": " + result.stderr[-1200:]
        )


# ---------------- VIDEO DOWNLOAD ----------------

def download_video(url, workdir):
    if not valid_url(url):
        raise ValueError("Enter a valid public YouTube or Twitch URL.")

    options = {
        "outtmpl": str(workdir / "source.%(ext)s"),
        "format": "best[height<=480]/best[height<=720]/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "socket_timeout": 45,
        "retries": 3,
        "fragment_retries": 3,
        "merge_output_format": "mp4",
        "js_runtimes": {"deno": {}},
        "remote_components": ["ejs:github"],
    }

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)

            duration = info.get("duration")

            if duration and duration > MAX_MINUTES * 60:
                raise ValueError(
                    f"Video is too long. Maximum is {MAX_MINUTES} minutes."
                )

            ydl.download([url])

            files = [
                p for p in workdir.glob("source.*")
                if p.is_file()
                and p.stat().st_size > 0
                and p.suffix.lower() in VIDEO_EXTENSIONS
            ]

            if not files:
                raise RuntimeError(
                    "Download finished but no supported video file was found."
                )

            return max(files, key=lambda p: p.stat().st_size), info.get("title", "video")

    except Exception as exc:
        raise RuntimeError(
            f"Video download failed: {str(exc)[:1200]}"
        ) from exc


# ---------------- VIDEO DURATION ----------------

def get_duration(video):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError("Could not read video duration.")

    return float(result.stdout.strip())


# ---------------- WHISPER MODEL ----------------

def get_whisper():
    global _whisper_model

    if _whisper_model is None:
        _whisper_model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=1,
            num_workers=1,
        )

    return _whisper_model


# ---------------- LOW-MEMORY TRANSCRIPTION ----------------

def transcribe_in_chunks(video, workdir):
    model = get_whisper()

    audio_dir = workdir / "audio_chunks"
    audio_dir.mkdir(exist_ok=True)

    pattern = audio_dir / "chunk_%03d.wav"

    run_command(
        [
            "ffmpeg", "-y",
            "-threads", "1",
            "-i", str(video),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            "-f", "segment",
            "-segment_time", str(CHUNK_SECONDS),
            "-reset_timestamps", "1",
            str(pattern),
        ],
        "Could not extract audio"
    )

    audio_files = sorted(audio_dir.glob("chunk_*.wav"))

    if not audio_files:
        raise RuntimeError("No audio was found in this video.")

    all_segments = []

    for index, audio_file in enumerate(audio_files):
        offset = index * CHUNK_SECONDS

        segments, info = model.transcribe(
            str(audio_file),
            beam_size=1,
            vad_filter=True,
        )

        for segment in segments:
            caption = segment.text.strip()

            if caption:
                all_segments.append({
                    "start": float(segment.start) + offset,
                    "end": float(segment.end) + offset,
                    "text": caption,
                })

        del segments
        audio_file.unlink(missing_ok=True)
        gc.collect()

    if not all_segments:
        raise RuntimeError(
            "No speech detected. Try a video with clear spoken audio."
        )

    return all_segments


# ---------------- HIGHLIGHT DETECTION ----------------

def score_segment(segment):
    text = segment["text"].lower()
    words = text.split()

    score = min(len(words), 30) * 0.15

    exciting_words = [
        "wow", "crazy", "insane", "amazing", "unbelievable",
        "no way", "what", "omg", "bro", "wait", "really",
        "incredible", "let's go", "oh my god", "seriously",
        "never", "best", "worst", "huge", "secret",
        "finally", "impossible", "winner", "win", "lost",
    ]

    for word in exciting_words:
        if word in text:
            score += 2.0

    score += text.count("!") * 1.5
    score += text.count("?") * 0.5

    if text.isupper() and len(text) > 5:
        score += 1.0

    return score


def make_candidates(segments, duration):
    clip_length = min(CLIP_SECONDS, duration)

    if duration <= clip_length:
        return [(0, duration)]

    ranked = sorted(segments, key=score_segment, reverse=True)
    chosen = []

    for segment in ranked:
        center = (segment["start"] + segment["end"]) / 2

        start = max(
            0,
            min(center - clip_length / 2, duration - clip_length),
        )

        end = start + clip_length

        overlaps = any(
            abs(start - old_start) < clip_length * 0.75
            for old_start, old_end in chosen
        )

        if not overlaps:
            chosen.append((start, end))

        if len(chosen) >= MAX_CLIPS:
            break

    if not chosen:
        chosen = [(0, clip_length)]

    return sorted(chosen)


# ---------------- SUBTITLES ----------------

def ass_time(seconds):
    seconds = max(0, seconds)

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    whole_seconds = int(seconds % 60)
    centiseconds = int((seconds - int(seconds)) * 100)

    return (
        f"{hours}:{minutes:02d}:"
        f"{whole_seconds:02d}.{centiseconds:02d}"
    )


def clean_caption(text):
    text = text.replace("{", "(").replace("}", ")")
    text = text.replace("\\", "")
    return text.strip()


def write_ass(segments, clip_start, clip_end, output):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,52,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,45,45,150,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]

    for segment in segments:
        start = max(segment["start"], clip_start)
        end = min(segment["end"], clip_end)

        if end <= start:
            continue

        caption = clean_caption(segment["text"])
        caption = "\\N".join(textwrap.wrap(caption, width=35))

        lines.append(
            f"Dialogue: 0,{ass_time(start - clip_start)},"
            f"{ass_time(end - clip_start)},Default,,0,0,0,,{caption}\n"
        )

    output.write_text("".join(lines), encoding="utf-8")


# ---------------- CREATE VERTICAL CLIPS ----------------

def render_clip(video, segments, start, end, output, workdir, number):
    subtitle_file = workdir / f"captions_{number}.ass"

    write_ass(segments, start, end, subtitle_file)

    duration = end - start

    video_filter = (
        "scale=720:1280:force_original_aspect_ratio=increase,"
        "crop=720:1280,"
        f"subtitles={subtitle_file.as_posix()}"
    )

    command = [
        "ffmpeg", "-y",
        "-threads", "1",
        "-filter_threads", "1",
        "-ss", str(start),
        "-i", str(video),
        "-t", str(duration),
        "-vf", video_filter,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-threads", "1",
        "-crf", "28",
        "-c:a", "aac",
        "-b:a", "96k",
        "-movflags", "+faststart",
        str(output),
    ]

    run_command(command, "FFmpeg could not create a clip")

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("The clip file was not created.")

    return output


# ---------------- MAIN PROCESS ----------------

def process_video(url, permission):
    if not permission:
        raise gr.Error(
            "Please confirm that you own the video or have permission to use it."
        )

    url = (url or "").strip()

    if not valid_url(url):
        raise gr.Error("Enter a valid YouTube or Twitch URL.")

    workdir = Path(tempfile.mkdtemp(prefix="job_", dir=APP_DIR))

    try:
        video, title = download_video(url, workdir)

        duration = get_duration(video)

        if duration > MAX_MINUTES * 60:
            raise RuntimeError(
                f"Video is too long. Maximum is {MAX_MINUTES} minutes."
            )

        if duration < 5:
            raise RuntimeError("The video is too short.")

        segments = transcribe_in_chunks(video, workdir)

        candidates = make_candidates(segments, duration)

        if not candidates:
            raise RuntimeError("No highlights could be found.")

        output_files = []

        for index, (start, end) in enumerate(candidates, start=1):
            output = workdir / f"clip_{index:02d}.mp4"

            render_clip(
                video,
                segments,
                start,
                end,
                output,
                workdir,
                index,
            )

            output_files.append(str(output))
            gc.collect()

        return (
            output_files,
            f"Finished! Created {len(output_files)} vertical clips from: {title}",
        )

    except Exception as exc:
        raise gr.Error(
            f"Could not create clips: {str(exc)[:1800]}"
        ) from exc


# ---------------- USER INTERFACE ----------------

with gr.Blocks(title="Clipz AI") as app:
    gr.Markdown(
        """
        # ✂️ Clipz AI

        Paste a public YouTube or Twitch video link.

        Clipz AI will:
        - Find potential highlights
        - Generate captions
        - Create vertical 9:16 clips
        - Give you downloadable MP4 files

        **Free hosting has limited processing power. Short videos work best.**
        """
    )

    video_url = gr.Textbox(
        label="YouTube or Twitch video link",
        placeholder="Paste your video URL here...",
        lines=1,
    )

    permission = gr.Checkbox(
        label="I own this video or have permission to download, edit, and publish it.",
        value=False,
    )

    create_button = gr.Button("✨ Create Clips", variant="primary")

    result_message = gr.Markdown()

    downloads = gr.File(
        label="Your downloadable clips",
        file_count="multiple",
    )

    create_button.click(
        fn=process_video,
        inputs=[video_url, permission],
        outputs=[downloads, result_message],
    )


if __name__ == "__main__":
    app.queue(
        max_size=1,
        default_concurrency_limit=1,
    )

    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
    

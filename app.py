
import os
import re
import gc
import glob
import shutil
import subprocess
import tempfile
from pathlib import Path

import gradio as gr
import yt_dlp
from faster_whisper import WhisperModel


# =========================
# CLIPZ AI SETTINGS
# =========================

APP_DIR = Path("/tmp/clipz_ai")
APP_DIR.mkdir(exist_ok=True)

MAX_MINUTES = int(os.getenv("MAX_VIDEO_MINUTES", "20"))
MAX_CLIPS = 5
CLIP_SECONDS = 30
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")

VIDEO_WIDTH = 720
VIDEO_HEIGHT = 1280

_model = None


# =========================
# WHISPER MODEL
# =========================

def get_model():
    global _model

    if _model is None:
        _model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=1,
            num_workers=1
        )

    return _model


# =========================
# COMMAND RUNNER
# =========================

def run_command(command):
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr[-3000:] if result.stderr else "Command failed"
        )


# =========================
# URL VALIDATION
# =========================

def valid_url(url):
    if not url:
        return False

    url = url.strip().lower()

    return (
        url.startswith("https://youtube.com/")
        or url.startswith("https://www.youtube.com/")
        or url.startswith("https://youtu.be/")
        or url.startswith("https://m.youtube.com/")
        or url.startswith("https://twitch.tv/")
        or url.startswith("https://www.twitch.tv/")
    )


# =========================
# DOWNLOAD VIDEO
# =========================

def download_video(url, workdir):
    output_template = str(workdir / "source.%(ext)s")

    options = {
        "format": "best[height<=480]/best[height<=720]/best",
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "concurrent_fragment_downloads": 2,
        "socket_timeout": 30,
        "js_runtimes": {"deno": {}},
        "remote_components": ["ejs:github"],
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

        duration = info.get("duration")

        if duration and duration > MAX_MINUTES * 60:
            raise ValueError(
                f"Video is too long. Maximum allowed is {MAX_MINUTES} minutes."
            )

        ydl.download([url])

    files = [
        p for p in workdir.iterdir()
        if p.is_file()
        and p.name.startswith("source.")
        and p.suffix.lower() in (
            ".mp4", ".mkv", ".webm", ".mov", ".m4v"
        )
    ]

    if not files:
        raise RuntimeError("Video download finished but no video file was found.")

    video = max(files, key=lambda p: p.stat().st_size)

    return video, duration


# =========================
# VIDEO DURATION
# =========================

def get_duration(video):
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video)
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError("Could not read video duration.")

    return float(result.stdout.strip())


# =========================
# EXTRACT AUDIO IN CHUNKS
# =========================

def extract_audio_chunks(video, workdir):
    audio_dir = workdir / "audio_chunks"
    audio_dir.mkdir(exist_ok=True)

    pattern = str(audio_dir / "chunk_%03d.wav")

    run_command([
        "ffmpeg",
        "-y",
        "-threads", "1",
        "-i", str(video),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-f", "segment",
        "-segment_time", "60",
        "-reset_timestamps", "1",
        pattern
    ])

    chunks = sorted(audio_dir.glob("chunk_*.wav"))

    if not chunks:
        raise RuntimeError("No audio was found in this video.")

    return audio_dir, chunks


# =========================
# TRANSCRIBE AUDIO
# =========================

def transcribe_video(video, workdir, progress):
    model = get_model()

    audio_dir, chunks = extract_audio_chunks(video, workdir)

    all_segments = []

    for index, chunk in enumerate(chunks):
        progress(
            0.30 + (index / max(len(chunks), 1)) * 0.25,
            desc=f"Transcribing audio {index + 1}/{len(chunks)}"
        )

        segments, info = model.transcribe(
            str(chunk),
            beam_size=1,
            vad_filter=True
        )

        offset = index * 60

        for segment in segments:
            text = segment.text.strip()

            if text:
                all_segments.append({
                    "start": segment.start + offset,
                    "end": segment.end + offset,
                    "text": text
                })

        del segments
        chunk.unlink(missing_ok=True)
        gc.collect()

    shutil.rmtree(audio_dir, ignore_errors=True)

    if not all_segments:
        raise RuntimeError("No speech was detected in the video.")

    return all_segments


# =========================
# FIND VIDEO HIGHLIGHTS
# =========================

def find_highlights(segments, duration):
    candidates = []

    keywords = [
        "wow", "what", "no way", "oh my god",
        "amazing", "crazy", "insane", "let's go",
        "really", "bro", "wait", "finally",
        "help", "win", "won", "lose", "lost",
        "impossible", "unbelievable", "look",
        "holy", "nice", "yes", "no"
    ]

    step = 15
    maximum_start = max(0, int(duration - CLIP_SECONDS))

    for start in range(0, maximum_start + 1, step):
        end = min(start + CLIP_SECONDS, duration)

        selected = [
            s for s in segments
            if s["start"] < end and s["end"] > start
        ]

        text = " ".join(s["text"] for s in selected).lower()

        if not text.strip():
            continue

        score = len(text.split()) * 0.15

        for word in keywords:
            if word in text:
                score += 3

        score += text.count("!") * 2
        score += text.count("?")

        candidates.append({
            "start": start,
            "end": end,
            "score": score
        })

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    chosen = []

    for candidate in candidates:
        too_close = any(
            abs(candidate["start"] - item["start"]) < CLIP_SECONDS
            for item in chosen
        )

        if not too_close:
            chosen.append(candidate)

        if len(chosen) >= MAX_CLIPS:
            break

    chosen.sort(key=lambda item: item["start"])

    if not chosen:
        raise RuntimeError("Could not find suitable highlights.")

    return chosen


# =========================
# ASS CAPTIONS
# =========================

def ass_timestamp(seconds):
    seconds = max(0, seconds)

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    centiseconds = int((secs - int(secs)) * 100)

    return (
        f"{hours}:{minutes:02d}:"
        f"{int(secs):02d}.{centiseconds:02d}"
    )


def create_ass_file(segments, clip, output):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,1,3,1,2,35,35,100,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]

    for segment in segments:
        start = max(segment["start"], clip["start"])
        end = min(segment["end"], clip["end"])

        if end <= start:
            continue

        text = segment["text"].strip()
        text = text.replace("\\", "")
        text = text.replace("{", "")
        text = text.replace("}", "")
        text = text.replace("\n", " ")

        if not text:
            continue

        relative_start = start - clip["start"]
        relative_end = end - clip["start"]

        lines.append(
            "Dialogue: 0,"
            + ass_timestamp(relative_start)
            + ","
            + ass_timestamp(relative_end)
            + ",Default,,0,0,0,,"
            + text
            + "\n"
        )

    output.write_text("".join(lines), encoding="utf-8")


# =========================
# FULL-SCREEN 9:16 RENDER
# =========================

def render_clip(video, clip, segments, index, workdir):
    output = workdir / f"clip_{index + 1}.mp4"
    ass_file = workdir / f"captions_{index + 1}.ass"

    create_ass_file(segments, clip, ass_file)

    # Background fills the entire 9:16 screen.
    # Foreground shows the COMPLETE original video frame.
    # No cropping of the livestream.

    filter_complex = (
        "[0:v]split=2[bg][fg];"
        "[bg]"
        "scale=720:1280:force_original_aspect_ratio=increase,"
        "crop=720:1280,"
        "boxblur=20:10[background];"
        "[fg]"
        "scale=720:1280:force_original_aspect_ratio=decrease"
        "[foreground];"
        "[background][foreground]"
        "overlay=(W-w)/2:(H-h)/2,"
        f"ass={ass_file.as_posix()}"
        "[v]"
    )

    run_command([
        "ffmpeg",
        "-y",
        "-ss", str(clip["start"]),
        "-i", str(video),
        "-t", str(clip["end"] - clip["start"]),
        "-filter_complex_threads", "1",
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-map", "0:a?",
        "-threads", "1",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "27",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "96k",
        "-movflags", "+faststart",
        str(output)
    ])

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"Clip {index + 1} was not created.")

    return output


# =========================
# MAIN PROCESS
# =========================

def process_video(url, permission, progress=gr.Progress()):
    if not permission:
        raise gr.Error(
            "Please confirm that you own the video or have permission to use it."
        )

    if not valid_url(url):
        raise gr.Error(
            "Please enter a valid YouTube or Twitch video URL."
        )

    workdir = Path(tempfile.mkdtemp(
        prefix="job_",
        dir=str(APP_DIR)
    ))

    try:
        progress(0.05, desc="Downloading video...")

        video, known_duration = download_video(
            url.strip(),
            workdir
        )

        duration = get_duration(video)

        if duration > MAX_MINUTES * 60:
            raise ValueError(
                f"Video is too long. Maximum allowed is {MAX_MINUTES} minutes."
            )

        progress(0.25, desc="Preparing audio...")

        segments = transcribe_video(
            video,
            workdir,
            progress
        )

        progress(0.60, desc="Finding highlights...")

        highlights = find_highlights(
            segments,
            duration
        )

        clips = []

        for index, clip in enumerate(highlights):
            progress(
                0.65 + (index / max(len(highlights), 1)) * 0.30,
                desc=f"Creating vertical clip {index + 1}/{len(highlights)}"
            )

            output = render_clip(
                video,
                clip,
                segments,
                index,
                workdir
            )

            clips.append(str(output))

        progress(1.0, desc="Your clips are ready!")

        return clips

    except Exception as error:
        raise gr.Error(
            f"Could not create clips: {str(error)}"
        )


# =========================
# GRADIO APP
# =========================

with gr.Blocks(
    title="Clipz AI",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # 🎬 Clipz AI

        Paste a YouTube or Twitch video link.

        Automatically find highlights, add captions,
        and create vertical 9:16 clips.

        **Full livestream screen visible — no cropping!**
        """
    )

    url_input = gr.Textbox(
        label="Video URL",
        placeholder="Paste your YouTube or Twitch link here",
        lines=1
    )

    permission = gr.Checkbox(
        label="I own this video or have permission to download, edit, and publish it.",
        value=False
    )

    create_button = gr.Button(
        "🚀 Create Clips",
        variant="primary"
    )

    output_files = gr.Files(
        label="Your generated clips"
    )

    create_button.click(
        fn=process_video,
        inputs=[url_input, permission],
        outputs=output_files
    )

demo.queue(
    max_size=1,
    default_concurrency_limit=1
)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.getenv("PORT", "10000"))
)

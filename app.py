
import os
import re
import gc
import time
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
import yt_dlp
from faster_whisper import WhisperModel


APP_DIR = Path("/tmp/clipz_ai")
APP_DIR.mkdir(exist_ok=True)

MAX_MINUTES = int(os.getenv("MAX_VIDEO_MINUTES", "5"))
MAX_CLIPS = 5
CLIP_SECONDS = 30
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")
OUTPUT_WIDTH = 540
OUTPUT_HEIGHT = 960

whisper_model = None


def log(message):
    print(f"[Clipz AI] {message}", flush=True)


def run_command(command):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n" + result.stderr[-5000:]
        )
    return result.stdout


def valid_url(url):
    try:
        host = (urlparse(url.strip()).hostname or "").lower()
        return (
            host == "youtube.com"
            or host.endswith(".youtube.com")
            or host == "youtu.be"
            or host == "twitch.tv"
            or host.endswith(".twitch.tv")
        )
    except Exception:
        return False


def download_video(url, job_dir):
    output_template = str(job_dir / "source.%(ext)s")

    options = {
        "format": "best[height<=480]/best[height<=720]/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
        "socket_timeout": 60,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
        "file_access_retries": 3,
        "skip_unavailable_fragments": True,
        "concurrent_fragment_downloads": 1,
        "continuedl": True,
        "merge_output_format": "mp4",
        "restrictfilenames": True,
        "progress_hooks": [
            lambda data: log(
                f"Download: {data.get('status', 'working')} "
                f"{data.get('_percent_str', '')}"
            )
        ],
    }

    log("Starting video download...")

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url.strip(), download=True)

    candidates = [
        p for p in job_dir.glob("source.*")
        if p.is_file() and p.stat().st_size > 0
    ]

    requested = info.get("requested_downloads") or []

    for item in requested:
        if isinstance(item, dict):
            filepath = item.get("filepath") or item.get("_filename")
        elif isinstance(item, (str, os.PathLike)):
            filepath = str(item)
        else:
            filepath = None

        if filepath:
            path = Path(filepath)
            if path.exists() and path.is_file():
                candidates.append(path)

    candidates = list(dict.fromkeys(candidates))

    if not candidates:
        raise RuntimeError(
            "Download finished, but no supported video file was found."
        )

    video = max(candidates, key=lambda p: p.stat().st_size)

    log(f"Downloaded file: {video}")
    return video, info.get("title", "Video")


def get_duration(video):
    output = run_command([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video)
    ])
    return float(output.strip())


def load_whisper():
    global whisper_model

    if whisper_model is None:
        log("Loading Whisper model...")
        whisper_model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=1,
            num_workers=1
        )

    return whisper_model


def extract_audio_chunks(video, job_dir, duration):
    chunks = []
    chunk_seconds = 60
    total = int((duration + chunk_seconds - 1) // chunk_seconds)

    for index in range(total):
        start = index * chunk_seconds
        length = min(chunk_seconds, duration - start)

        output = job_dir / f"audio_{index:03d}.wav"

        log(f"Extracting audio chunk {index + 1}/{total}...")

        run_command([
            "ffmpeg",
            "-y",
            "-ss", str(start),
            "-i", str(video),
            "-t", str(length),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(output)
        ])

        chunks.append((output, start))

    return chunks


def transcribe_video(video, job_dir, duration):
    model = load_whisper()
    chunks = extract_audio_chunks(video, job_dir, duration)

    all_segments = []

    try:
        for index, (audio_file, offset) in enumerate(chunks):
            log(f"Transcribing audio chunk {index + 1}/{len(chunks)}...")

            segments, _ = model.transcribe(
                str(audio_file),
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False
            )

            for segment in segments:
                text = segment.text.strip()
                if text:
                    all_segments.append({
                        "start": segment.start + offset,
                        "end": segment.end + offset,
                        "text": text
                    })

            audio_file.unlink(missing_ok=True)
            gc.collect()

    finally:
        for audio_file, _ in chunks:
            audio_file.unlink(missing_ok=True)

    return all_segments


def find_highlights(segments, duration):
    if not segments:
        raise RuntimeError(
            "No speech was detected. This version needs spoken audio "
            "to find highlights."
        )

    keywords = [
        "wow", "what", "crazy", "bro", "no way", "oh my",
        "let's go", "amazing", "insane", "really", "wait",
        "goal", "win", "lost", "funny", "help", "run",
        "fight", "look", "yeah", "no", "yes", "seriously"
    ]

    windows = []
    step = 10

    for start in range(0, max(1, int(duration)), step):
        end = min(start + CLIP_SECONDS, duration)

        if end - start < 10:
            continue

        text = " ".join(
            s["text"]
            for s in segments
            if s["start"] < end and s["end"] > start
        ).lower()

        if not text.strip():
            continue

        score = len(text.split()) * 0.2

        for keyword in keywords:
            score += text.count(keyword) * 3

        score += text.count("!") * 2
        score += text.count("?") * 1.5

        windows.append({
            "start": float(start),
            "end": float(end),
            "score": score
        })

    windows.sort(key=lambda item: item["score"], reverse=True)

    selected = []

    for candidate in windows:
        overlaps = any(
            abs(candidate["start"] - chosen["start"]) < CLIP_SECONDS
            for chosen in selected
        )

        if not overlaps:
            selected.append(candidate)

        if len(selected) >= MAX_CLIPS:
            break

    selected.sort(key=lambda item: item["start"])
    return selected


def ass_time(seconds):
    centiseconds = int(seconds * 100)
    hours = centiseconds // 360000
    minutes = (centiseconds // 6000) % 60
    secs = (centiseconds // 100) % 60
    cs = centiseconds % 100
    return f"{hours}:{minutes:02}:{secs:02}.{cs:02}"


def escape_ass_text(text):
    text = text.replace("\\", "\\\\")
    text = text.replace("{", "\\{").replace("}", "\\}")
    return text.replace("\n", " ")


def create_ass(segments, clip, output):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 540
PlayResY: 960
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,30,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2,0,2,25,25,100,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]

    for segment in segments:
        start = max(segment["start"], clip["start"])
        end = min(segment["end"], clip["end"])

        if end <= start:
            continue

        relative_start = start - clip["start"]
        relative_end = end - clip["start"]
        text = escape_ass_text(segment["text"])

        lines.append(
            f"Dialogue: 0,{ass_time(relative_start)},"
            f"{ass_time(relative_end)},Default,,0,0,0,,{text}\n"
        )

    output.write_text("".join(lines), encoding="utf-8")


def render_with_progress(command, duration):
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    last_percent = -5
    recent_output = []

    for line in process.stdout:
        line = line.strip()

        if line:
            recent_output.append(line)
            recent_output = recent_output[-30:]

        if line.startswith("out_time_ms="):
            try:
                elapsed = int(line.split("=", 1)[1]) / 1000000
                percent = min(100, int(elapsed / duration * 100))

                if percent >= last_percent + 5:
                    log(f"Rendering progress: {percent}%")
                    last_percent = percent
            except (ValueError, ZeroDivisionError):
                pass

        elif line == "progress=end":
            log("FFmpeg finished rendering.")

    process.wait()

    if process.returncode != 0:
        raise RuntimeError(
            "FFmpeg rendering failed:\n" + "\n".join(recent_output[-20:])
        )


def render_clip(video, clip, segments, job_dir, number):
    output = job_dir / f"clip_{number}.mp4"
    subtitle = job_dir / f"captions_{number}.ass"

    create_ass(segments, clip, subtitle)

    clip_duration = clip["end"] - clip["start"]

    subtitle_path = str(subtitle).replace("\\", "/")
    subtitle_path = subtitle_path.replace(":", r"\:")
    subtitle_path = subtitle_path.replace("'", r"\'")
    subtitle_path = subtitle_path.replace(",", r"\,")

    filter_complex = (
        "[0:v]split=2[bg][fg];"
        "[bg]"
        f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:"
        "force_original_aspect_ratio=increase,"
        f"crop={OUTPUT_WIDTH}:{OUTPUT_HEIGHT},"
        "boxblur=8:2[background];"
        "[fg]"
        f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:"
        "force_original_aspect_ratio=decrease"
        "[foreground];"
        "[background][foreground]"
        "overlay=(W-w)/2:(H-h)/2,"
        f"ass='{subtitle_path}'"
        "[v]"
    )

    command = [
        "ffmpeg",
        "-y",
        "-ss", str(clip["start"]),
        "-i", str(video),
        "-t", str(clip_duration),
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-threads", "1",
        "-crf", "28",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "80k",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        "-nostats",
        str(output)
    ]

    log(f"Rendering clip {number}...")
    render_with_progress(command, clip_duration)

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"Clip {number} was not created.")

    log(f"Clip {number} completed: {output}")
    return output


def process_video(url, permission, progress=gr.Progress()):
    if not permission:
        raise gr.Error(
            "Please confirm that you own the video or have permission "
            "to download, edit and publish it."
        )

    if not valid_url(url):
        raise gr.Error("Please enter a valid YouTube or Twitch URL.")

    job_dir = Path(tempfile.mkdtemp(prefix="job_", dir=APP_DIR))

    try:
        progress(0.05, desc="Downloading video...")
        video, title = download_video(url, job_dir)

        progress(0.20, desc="Checking video...")
        duration = get_duration(video)

        if duration <= 0:
            raise RuntimeError("Could not read video duration.")

        if duration > MAX_MINUTES * 60:
            raise RuntimeError(
                f"Video is {duration / 60:.1f} minutes long. "
                f"Maximum allowed is {MAX_MINUTES} minutes on this setup."
            )

        log(f"Processing video: {title}")
        log(f"Video duration: {duration:.1f} seconds")

        progress(0.30, desc="Transcribing audio...")
        segments = transcribe_video(video, job_dir, duration)

        progress(0.55, desc="Finding highlights...")
        highlights = find_highlights(segments, duration)

        if not highlights:
            raise RuntimeError(
                "Could not find suitable spoken highlights in this video."
            )

        outputs = []

        for index, clip in enumerate(highlights, start=1):
            progress(
                0.55 + (index - 1) / len(highlights) * 0.40,
                desc=f"Rendering clip {index}/{len(highlights)}..."
            )

            output = render_clip(
                video, clip, segments, job_dir, index
            )
            outputs.append(str(output))

        progress(1.0, desc="Finished!")

        log(f"Successfully created {len(outputs)} clips.")

        return (
            f"Finished! Created {len(outputs)} clips.",
            outputs
        )

    except Exception as error:
        log("ERROR: " + str(error))
        traceback.print_exc()
        raise gr.Error(str(error))

    finally:
        gc.collect()


with gr.Blocks(title="Clipz AI") as demo:
    gr.Markdown(
        """
        # ✂️ Clipz AI

        Turn your permitted YouTube or Twitch videos into vertical clips.

        **Paste a video URL, confirm your permission, and create clips.**
        """
    )

    url_input = gr.Textbox(
        label="YouTube or Twitch video URL",
        placeholder="Paste your video URL here..."
    )

    permission = gr.Checkbox(
        label=(
            "I own this video or have permission to download, edit "
            "and publish it."
        )
    )

    create_button = gr.Button(
        "Create Clips",
        variant="primary"
    )

    status = gr.Textbox(
        label="Status",
        interactive=False
    )

    clips = gr.Files(
        label="Your generated clips",
        file_types=[".mp4"]
    )

    create_button.click(
        fn=process_video,
        inputs=[url_input, permission],
        outputs=[status, clips]
    )

demo.queue(
    max_size=1,
    default_concurrency_limit=1
)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
    

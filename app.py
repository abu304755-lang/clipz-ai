
import os
import re
import gc
import textwrap
import tempfile
import subprocess
import traceback
import zipfile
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

MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny.en")

WIDTH = 720
HEIGHT = 1280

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
        raise RuntimeError(result.stderr[-4000:])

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
    template = str(job_dir / "source.%(ext)s")

    options = {
        "format": "best[height<=720]/best",
        "outtmpl": template,
        "noplaylist": True,
        "quiet": False,
        "socket_timeout": 60,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
        "file_access_retries": 3,
        "skip_unavailable_fragments": True,
        "concurrent_fragment_downloads": 1,
        "continuedl": True,
        "merge_output_format": "mp4",
        "progress_hooks": [
            lambda d: log(
                "Download: " + d.get("_percent_str", "")
                if d.get("status") == "downloading"
                else "Download finished."
            )
        ]
    }

    log("Downloading video...")

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url.strip(), download=True)

    candidates = [
        p for p in job_dir.glob("source.*")
        if p.is_file() and p.stat().st_size > 0
    ]

    for item in info.get("requested_downloads") or []:
        if isinstance(item, dict):
            filepath = item.get("filepath") or item.get("_filename")
        elif isinstance(item, (str, os.PathLike)):
            filepath = str(item)
        else:
            filepath = None

        if filepath:
            p = Path(filepath)
            if p.exists() and p.is_file():
                candidates.append(p)

    candidates = list(dict.fromkeys(candidates))

    if not candidates:
        raise RuntimeError("No downloaded video file was found.")

    video = max(candidates, key=lambda p: p.stat().st_size)

    log(f"Downloaded: {video}")

    return video, info.get("title", "Video")


def get_video_info(video):
    output = run_command([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        str(video)
    ])

    width, height = output.strip().split("x")

    duration = float(run_command([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video)
    ]).strip())

    return int(width), int(height), duration


def transcribe_video(video, job_dir, duration):
    global whisper_model

    all_segments = []
    chunk_seconds = 60
    total = int((duration + chunk_seconds - 1) // chunk_seconds)

    try:
        log(f"Loading Whisper {MODEL_SIZE}...")

        whisper_model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=1,
            num_workers=1
        )

        for index in range(total):
            start = index * chunk_seconds
            length = min(chunk_seconds, duration - start)

            audio = job_dir / f"audio_{index}.wav"

            log(f"Extracting audio {index + 1}/{total}...")

            run_command([
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", str(video),
                "-t", str(length),
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                str(audio)
            ])

            log(f"Transcribing audio {index + 1}/{total}...")

            try:
                segments, _ = whisper_model.transcribe(
                    str(audio),
                    language="en",
                    beam_size=3,
                    vad_filter=True,
                    condition_on_previous_text=False
                )

                for segment in segments:
                    if segment.text.strip():
                        all_segments.append({
                            "start": segment.start + start,
                            "end": segment.end + start,
                            "text": segment.text.strip()
                        })

            finally:
                audio.unlink(missing_ok=True)
                gc.collect()

    finally:
        log("Unloading Whisper to free memory...")
        whisper_model = None
        gc.collect()

    log("Transcription complete.")

    return all_segments


def find_highlights(segments, duration):
    if not segments:
        raise RuntimeError("No speech detected in the video.")

    keywords = [
        "wow", "crazy", "bro", "no way", "oh my",
        "let's go", "amazing", "insane", "wait",
        "goal", "win", "lost", "funny", "help",
        "fight", "look", "yeah", "yes", "seriously"
    ]

    windows = []

    for start in range(0, max(1, int(duration)), 10):
        end = min(start + CLIP_SECONDS, duration)

        if end - start < 10:
            continue

        content = " ".join(
            s["text"] for s in segments
            if s["start"] < end and s["end"] > start
        ).lower()

        if not content:
            continue

        score = len(content.split()) * 0.2

        for word in keywords:
            score += content.count(word) * 3

        score += content.count("!") * 2
        score += content.count("?") * 1.5

        windows.append({
            "start": float(start),
            "end": float(end),
            "score": score
        })

    windows.sort(key=lambda x: x["score"], reverse=True)

    selected = []

    for item in windows:
        if any(
            abs(item["start"] - old["start"]) < CLIP_SECONDS
            for old in selected
        ):
            continue

        selected.append(item)

        if len(selected) >= MAX_CLIPS:
            break

    selected.sort(key=lambda x: x["start"])

    return selected


def ass_time(seconds):
    value = int(seconds * 100)

    hours = value // 360000
    minutes = (value // 6000) % 60
    secs = (value // 100) % 60
    cs = value % 100

    return f"{hours}:{minutes:02}:{secs:02}.{cs:02}"


def create_ass(segments, clip, output, source_width, source_height):
    scale = min(
        WIDTH / source_width,
        HEIGHT / source_height
    )

    displayed_height = source_height * scale
    video_bottom = (
        (HEIGHT - displayed_height) / 2 + displayed_height
    )

    bottom_margin = max(
        48,
        int(HEIGHT - video_bottom + 45)
    )

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,42,&H00FFFFFF,&H000000FF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,35,35,{bottom_margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]

    for segment in segments:
        start = max(segment["start"], clip["start"])
        end = min(segment["end"], clip["end"])

        if end <= start:
            continue

        text = re.sub(
            r"\s+",
            " ",
            segment["text"]
        ).strip()

        wrapped = textwrap.wrap(
            text,
            width=30,
            break_long_words=True,
            break_on_hyphens=False
        )

        if not wrapped:
            continue

        caption = r"\N".join(wrapped[:2])
        caption = caption.replace("{", r"\{")
        caption = caption.replace("}", r"\}")

        lines.append(
            f"Dialogue: 0,"
            f"{ass_time(start - clip['start'])},"
            f"{ass_time(end - clip['start'])},"
            f"Default,,0,0,0,,{caption}\n"
        )

    output.write_text(
        "".join(lines),
        encoding="utf-8"
    )


def render_with_progress(command, duration):
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    last_percent = -5
    recent = []

    for line in process.stdout:
        line = line.strip()

        if not line:
            continue

        recent.append(line)
        recent = recent[-25:]

        if line.startswith("out_time_ms="):
            try:
                elapsed = int(line.split("=", 1)[1]) / 1000000
                percent = min(
                    100,
                    int(elapsed / duration * 100)
                )

                if percent >= last_percent + 5:
                    log(f"Rendering: {percent}%")
                    last_percent = percent

            except (ValueError, ZeroDivisionError):
                pass

        if line == "progress=end":
            log("FFmpeg finished.")

    process.wait()

    if process.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed:\n" + "\n".join(recent[-15:])
        )


def render_clip(
    video,
    clip,
    segments,
    job_dir,
    number,
    source_width,
    source_height
):
    output = job_dir / f"clip_{number}.mp4"
    subtitle = job_dir / f"captions_{number}.ass"

    create_ass(
        segments,
        clip,
        subtitle,
        source_width,
        source_height
    )

    subtitle_path = str(subtitle).replace("\\", "/")
    subtitle_path = subtitle_path.replace(":", r"\:")
    subtitle_path = subtitle_path.replace("'", r"\'")
    subtitle_path = subtitle_path.replace(",", r"\,")

    filters = (
        "[0:v]split=2[bg][fg];"
        "[bg]"
        f"scale={WIDTH}:{HEIGHT}:"
        "force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},"
        "boxblur=6:2[background];"
        "[fg]"
        f"scale={WIDTH}:{HEIGHT}:"
        "force_original_aspect_ratio=decrease"
        "[foreground];"
        "[background][foreground]"
        "overlay=(W-w)/2:(H-h)/2,"
        f"ass='{subtitle_path}'"
        "[v]"
    )

    duration = clip["end"] - clip["start"]

    command = [
        "ffmpeg", "-y",
        "-ss", str(clip["start"]),
        "-i", str(video),
        "-t", str(duration),
        "-filter_complex_threads", "1",
        "-filter_complex", filters,
        "-map", "[v]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-threads", "1",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "96k",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        "-nostats",
        str(output)
    ]

    log(f"Rendering clip {number}...")

    render_with_progress(command, duration)

    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"Clip {number} was not created.")

    log(f"Clip {number} completed.")

    return output


def create_zip(outputs, job_dir):
    zip_path = job_dir / "ClipzAI_Clips.zip"

    log("Creating ZIP download...")

    # MP4 files are already compressed, so avoid expensive recompression.
    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_STORED
    ) as archive:

        for index, clip_path in enumerate(outputs, start=1):
            clip_path = Path(clip_path)

            if not clip_path.exists():
                raise RuntimeError(
                    f"Clip {index} is missing before ZIP creation."
                )

            archive.write(
                clip_path,
                arcname=f"Clip_{index}.mp4"
            )

    if not zip_path.exists() or zip_path.stat().st_size == 0:
        raise RuntimeError("ZIP file could not be created.")

    log(
        f"ZIP ready: {zip_path} "
        f"({zip_path.stat().st_size} bytes)"
    )

    return zip_path


def process_video(url, permission, progress=gr.Progress()):
    if not permission:
        raise gr.Error(
            "Confirm that you own the video or have permission to edit it."
        )

    if not valid_url(url):
        raise gr.Error("Enter a valid YouTube or Twitch URL.")

    job_dir = Path(
        tempfile.mkdtemp(prefix="job_", dir=APP_DIR)
    )

    try:
        progress(0.05, desc="Downloading video...")

        video, title = download_video(url, job_dir)

        progress(0.20, desc="Checking video...")

        source_width, source_height, duration = get_video_info(video)

        log(f"Processing: {title}")
        log(f"Resolution: {source_width}x{source_height}")
        log(f"Duration: {duration:.1f} seconds")

        if duration <= 0:
            raise RuntimeError("Invalid video duration.")

        if duration > MAX_MINUTES * 60:
            raise RuntimeError(
                f"Video is {duration / 60:.1f} minutes. "
                f"Maximum is {MAX_MINUTES} minutes."
            )

        progress(0.30, desc="Transcribing audio...")

        segments = transcribe_video(
            video,
            job_dir,
            duration
        )

        progress(0.55, desc="Finding highlights...")

        highlights = find_highlights(
            segments,
            duration
        )

        if not highlights:
            raise RuntimeError("No suitable highlights found.")

        # Whisper is unloaded before video rendering.
        gc.collect()

        outputs = []

        for index, clip in enumerate(highlights, start=1):
            progress(
                0.55 + (index - 1) / len(highlights) * 0.35,
                desc=f"Rendering clip {index}/{len(highlights)}..."
            )

            output = render_clip(
                video,
                clip,
                segments,
                job_dir,
                index,
                source_width,
                source_height
            )

            outputs.append(output)

        progress(0.93, desc="Packaging clips...")

        zip_path = create_zip(
            outputs,
            job_dir
        )

        progress(1.0, desc="Finished!")

        log(f"Created {len(outputs)} clips successfully.")

        return (
            f"Success! Created {len(outputs)} clips. "
            "Download your ZIP file below.",
            str(zip_path)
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

        Create vertical clips from videos you have permission to edit.

        - 720 × 1280 output
        - English captions
        - Captions positioned inside the video
        - Original audio
        - Up to 5 clips
        - One ZIP download
        """
    )

    url_input = gr.Textbox(
        label="YouTube or Twitch URL",
        placeholder="Paste your video URL..."
    )

    permission = gr.Checkbox(
        label=(
            "I own this video or have permission to download, "
            "edit and publish it."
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

    download_file = gr.File(
        label="Download all clips",
        file_types=[".zip"],
        interactive=False
    )

    create_button.click(
        fn=process_video,
        inputs=[url_input, permission],
        outputs=[status, download_file]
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
    

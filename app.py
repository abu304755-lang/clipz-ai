
import os
import re
import gc
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr
import yt_dlp
from faster_whisper import WhisperModel


# ==========================================
# SETTINGS
# ==========================================

APP_DIR = Path("/tmp/clipz_ai")
APP_DIR.mkdir(parents=True, exist_ok=True)

MAX_MINUTES = int(os.getenv("MAX_VIDEO_MINUTES", "20"))
MAX_CLIPS = 5
CLIP_SECONDS = 30
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".ts", ".m4v"
}

os.environ["OMP_NUM_THREADS"] = "1"


# ==========================================
# HELPERS
# ==========================================

def run_command(command):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr[-3000:] or "Command failed"
        )

    return result


def valid_url(url):
    try:
        parsed = urlparse(url.strip())

        if parsed.scheme != "https":
            return False

        host = (parsed.hostname or "").lower()

        return (
            host == "twitch.tv"
            or host.endswith(".twitch.tv")
            or host == "youtube.com"
            or host.endswith(".youtube.com")
            or host == "youtu.be"
            or host.endswith(".youtu.be")
        )

    except Exception:
        return False


def get_video_duration(video):
    result = run_command([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video)
    ])

    return float(result.stdout.strip())


# ==========================================
# DOWNLOAD VIDEO
# ==========================================

def download_video(url, job_dir, progress):

    if not valid_url(url):
        raise RuntimeError("Please enter a valid YouTube or Twitch URL.")

    output_template = str(job_dir / "source.%(ext)s")
    last_percent = [-1]

    def download_hook(data):
        status = data.get("status")

        if status == "downloading":
            downloaded = data.get("downloaded_bytes", 0)
            total = (
                data.get("total_bytes")
                or data.get("total_bytes_estimate")
            )

            if total:
                percent = int(downloaded * 100 / total)

                if percent != last_percent[0]:
                    last_percent[0] = percent

                    print(
                        f"DOWNLOAD PROGRESS: {percent}%",
                        flush=True
                    )

                    progress(
                        min(percent / 100, 1.0),
                        desc=f"Downloading video: {percent}%"
                    )

        elif status == "finished":
            print("Download finished. Preparing video...", flush=True)

    def duration_filter(info, *, incomplete):
        duration = info.get("duration")

        if duration and duration > MAX_MINUTES * 60:
            return (
                f"Video is too long. Maximum allowed is "
                f"{MAX_MINUTES} minutes."
            )

        return None

    options = {
        "format": "best[height<=480]/best[height<=720]/best",
        "outtmpl": output_template,
        "socket_timeout": 60,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
        "file_access_retries": 3,
        "skip_unavailable_fragments": True,
        "concurrent_fragment_downloads": 1,
        "continuedl": True,
        "noplaylist": True,
        "merge_output_format": "mp4",
        "progress_hooks": [download_hook],
        "match_filter": duration_filter,
        "quiet": False,
        "no_warnings": False,
        "overwrites": True,
    }

    print("Starting video download...", flush=True)

    candidates = []
    title = "video"

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)

        if not info:
            raise RuntimeError("Could not retrieve video information.")

        if isinstance(info, dict):
            title = info.get("title", "video")

            # Handle requested_downloads safely.
            # Some yt-dlp versions return Path objects instead of dictionaries.
            for item in info.get("requested_downloads", []) or []:

                filepath = None

                if isinstance(item, dict):
                    filepath = (
                        item.get("filepath")
                        or item.get("_filename")
                    )

                elif isinstance(item, (str, os.PathLike)):
                    filepath = item

                if filepath:
                    candidates.append(Path(filepath))

            # Also check yt-dlp's prepared filename.
            try:
                prepared = ydl.prepare_filename(info)

                if prepared:
                    candidates.append(Path(prepared))

            except Exception as error:
                print(
                    f"Could not prepare filename: {error}",
                    flush=True
                )

    # Check files created in the job folder.
    candidates.extend(job_dir.glob("source.*"))

    # Remove duplicate paths while preserving order.
    unique_candidates = []

    for candidate in candidates:
        candidate = Path(candidate)

        if candidate not in unique_candidates:
            unique_candidates.append(candidate)

    for candidate in unique_candidates:

        if (
            candidate.exists()
            and candidate.is_file()
            and candidate.stat().st_size > 0
            and candidate.suffix.lower() in VIDEO_EXTENSIONS
            and not candidate.name.endswith(".part")
        ):
            print(
                f"Downloaded file: {candidate}",
                flush=True
            )

            return candidate, title

    raise RuntimeError(
        "Download finished, but no usable video file was found."
    )


# ==========================================
# AUDIO EXTRACTION
# ==========================================

def extract_audio_chunks(video, job_dir):

    duration = get_video_duration(video)

    if duration > MAX_MINUTES * 60:
        raise RuntimeError(
            f"Video is longer than {MAX_MINUTES} minutes."
        )

    chunks = []
    chunk_length = 60

    start = 0
    index = 0

    while start < duration:

        chunk_path = job_dir / f"audio_{index}.wav"

        run_command([
            "ffmpeg",
            "-y",
            "-ss", str(start),
            "-i", str(video),
            "-t", str(chunk_length),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(chunk_path)
        ])

        if (
            chunk_path.exists()
            and chunk_path.stat().st_size > 1000
        ):
            chunks.append((chunk_path, start))

        start += chunk_length
        index += 1

    return chunks, duration


# ==========================================
# TRANSCRIPTION
# ==========================================

def transcribe_video(chunks, progress):

    print("Loading Whisper model...", flush=True)

    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type="int8",
        cpu_threads=1,
        num_workers=1
    )

    all_segments = []

    for index, (chunk_path, offset) in enumerate(chunks):

        print(
            f"Transcribing audio chunk {index + 1}/{len(chunks)}",
            flush=True
        )

        segments, _ = model.transcribe(
            str(chunk_path),
            beam_size=1,
            vad_filter=True
        )

        for segment in segments:

            text = segment.text.strip()

            if text:
                all_segments.append({
                    "start": segment.start + offset,
                    "end": segment.end + offset,
                    "text": text
                })

        progress(
            (index + 1) / max(len(chunks), 1),
            desc=f"Transcribing: {index + 1}/{len(chunks)}"
        )

        chunk_path.unlink(missing_ok=True)
        gc.collect()

    del model
    gc.collect()

    return all_segments


# ==========================================
# AUTOMATIC HIGHLIGHT DETECTION
# ==========================================

KEYWORDS = [
    "wow", "what", "no way", "crazy", "insane",
    "bro", "oh my god", "let's go", "unbelievable",
    "amazing", "wait", "help", "winner", "fight",
    "goal", "score", "laugh", "funny", "seriously"
]


def find_highlights(segments, duration):

    candidates = []

    for segment in segments:

        text = segment["text"].lower()
        score = 0

        for word in KEYWORDS:
            if word in text:
                score += 2

        if "!" in text or "?" in text:
            score += 1

        if len(text) > 35:
            score += 1

        center = (
            segment["start"] + segment["end"]
        ) / 2

        start = max(0, center - CLIP_SECONDS / 2)
        end = min(duration, start + CLIP_SECONDS)

        if end - start < 10:
            continue

        candidates.append({
            "start": start,
            "end": end,
            "score": score
        })

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []

    for candidate in candidates:

        overlap = any(
            abs(candidate["start"] - item["start"]) < 25
            for item in selected
        )

        if not overlap:
            selected.append(candidate)

        if len(selected) >= MAX_CLIPS:
            break

    if not selected:
        selected = [{
            "start": max(0, duration / 2 - CLIP_SECONDS / 2),
            "end": min(duration, duration / 2 + CLIP_SECONDS / 2),
            "score": 0
        }]

    return sorted(
        selected,
        key=lambda item: item["start"]
    )


# ==========================================
# CAPTIONS
# ==========================================

def ass_time(seconds):

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    return (
        f"{hours}:{minutes:02d}:"
        f"{secs:05.2f}"
    )


def clean_caption(text):

    text = text.replace("\\", "")
    text = text.replace("{", "")
    text = text.replace("}", "")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def create_ass_file(segments, clip, path):

    header = """[Script Info]
Title: Clipz AI Captions
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,3,1,2,45,45,150,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header]

    for segment in segments:

        start = max(
            segment["start"],
            clip["start"]
        )

        end = min(
            segment["end"],
            clip["end"]
        )

        if end <= start:
            continue

        relative_start = start - clip["start"]
        relative_end = end - clip["start"]

        text = clean_caption(segment["text"])

        if not text:
            continue

        lines.append(
            "Dialogue: 0,"
            + ass_time(relative_start)
            + ","
            + ass_time(relative_end)
            + ",Default,,0,0,0,,"
            + text
            + "\n"
        )

    path.write_text(
        "".join(lines),
        encoding="utf-8"
    )


# ==========================================
# VERTICAL VIDEO RENDERING
# ==========================================

def render_clip(
    video,
    clip,
    segments,
    output_path,
    index,
    job_dir
):

    ass_path = job_dir / f"captions_{index}.ass"

    create_ass_file(
        segments,
        clip,
        ass_path
    )

    safe_ass_path = (
        str(ass_path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )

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
        f"ass='{safe_ass_path}'"
        "[v]"
    )

    length = clip["end"] - clip["start"]

    print(
        f"Rendering clip {index}...",
        flush=True
    )

    run_command([
        "ffmpeg",
        "-y",
        "-ss", str(clip["start"]),
        "-i", str(video),
        "-t", str(length),
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "26",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "96k",
        "-movflags", "+faststart",
        str(output_path)
    ])

    return output_path


# ==========================================
# MAIN PROCESS
# ==========================================

def process_video(url, permission, progress=gr.Progress()):

    if not permission:
        raise gr.Error(
            "Please confirm that you own this video "
            "or have permission to edit it."
        )

    if not valid_url(url):
        raise gr.Error(
            "Please enter a valid YouTube or Twitch URL."
        )

    job_dir = Path(
        tempfile.mkdtemp(
            prefix="job_",
            dir=str(APP_DIR)
        )
    )

    try:

        progress(
            0.02,
            desc="Starting Clipz AI..."
        )

        print("NEW CLIPZ AI JOB", flush=True)

        # 1. Download
        progress(
            0.05,
            desc="Downloading video..."
        )

        video, title = download_video(
            url.strip(),
            job_dir,
            progress
        )

        print(
            f"Processing video: {title}",
            flush=True
        )

        # 2. Extract audio
        progress(
            0.55,
            desc="Extracting audio..."
        )

        chunks, duration = extract_audio_chunks(
            video,
            job_dir
        )

        if not chunks:
            raise RuntimeError(
                "No audio could be extracted from this video."
            )

        # 3. Transcribe
        progress(
            0.60,
            desc="Transcribing audio..."
        )

        segments = transcribe_video(
            chunks,
            progress
        )

        if not segments:
            raise RuntimeError(
                "No speech was detected in the video."
            )

        # 4. Find highlights
        progress(
            0.78,
            desc="Finding highlights..."
        )

        highlights = find_highlights(
            segments,
            duration
        )

        # 5. Create clips
        outputs = []

        for index, clip in enumerate(
            highlights,
            start=1
        ):

            progress(
                0.80 + (index / len(highlights)) * 0.18,
                desc=f"Creating clip {index}/{len(highlights)}..."
            )

            output_path = (
                job_dir / f"Clipz_AI_{index}.mp4"
            )

            render_clip(
                video,
                clip,
                segments,
                output_path,
                index,
                job_dir
            )

            outputs.append(str(output_path))
            gc.collect()

        progress(
            1.0,
            desc="Finished!"
        )

        print(
            "ALL CLIPS CREATED SUCCESSFULLY",
            flush=True
        )

        return (
            f"Success! Created {len(outputs)} clips.",
            outputs
        )

    except Exception as error:

        print(
            f"CLIPZ AI ERROR: {error}",
            flush=True
        )

        raise gr.Error(
            f"Could not create clips: {str(error)}"
        )


# ==========================================
# GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Clipz AI",
    theme=gr.themes.Soft()
) as app:

    gr.Markdown(
        """
        # 🎬 Clipz AI

        ### Turn your videos into automatic clips.

        Paste a YouTube or Twitch video link.
        """
    )

    url_input = gr.Textbox(
        label="Video URL",
        placeholder="Paste your YouTube or Twitch link here",
        lines=2
    )

    permission_input = gr.Checkbox(
        label=(
            "I own this video or have permission "
            "to download, edit and publish it."
        ),
        value=False
    )

    create_button = gr.Button(
        "🚀 Create Clips",
        variant="primary"
    )

    status_output = gr.Textbox(
        label="Status",
        interactive=False
    )

    clips_output = gr.Files(
        label="Your Downloadable Clips"
    )

    create_button.click(
        fn=process_video,
        inputs=[
            url_input,
            permission_input
        ],
        outputs=[
            status_output,
            clips_output
        ]
    )


app.queue(
    max_size=1,
    default_concurrency_limit=1
)

app.launch(
    server_name="0.0.0.0",
    server_port=int(os.getenv("PORT", "10000"))
)

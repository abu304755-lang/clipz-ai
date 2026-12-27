
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import gradio as gr
import yt_dlp
from faster_whisper import WhisperModel


MAX_MINUTES = int(os.getenv("MAX_VIDEO_MINUTES", "20"))
MAX_CLIPS = 5
MODEL_SIZE = os.getenv("WHISPER_MODEL", "tiny")

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"
}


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
    pattern = (
        r"^https?://(www\.)?"
        r"(youtube\.com|youtu\.be|m\.youtube\.com|twitch\.tv)/"
    )
    return bool(re.match(pattern, (url or "").strip(), re.I))


def get_duration(video):
    result = run([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video),
    ])

    return float(result.strip())


def download_video(url, workdir):
    if not valid_url(url):
        raise ValueError("Please enter a valid public video URL.")

    opts = {
        "outtmpl": str(workdir / "source.%(ext)s"),
        "format": "best[height<=720]/best",
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
        "socket_timeout": 60,
        "retries": 3,
        "merge_output_format": "mp4",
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
                and path.suffix.lower() in VIDEO_EXTENSIONS
            ):
                return path, info.get("title", "video")

        raise RuntimeError(
            "The platform did not provide a downloadable video file."
        )

    except Exception as exc:
        raise RuntimeError(f"Download failed: {exc}") from exc


def prepare_video(url, upload, workdir):
    if upload:
        original = Path(upload)

        if not original.exists():
            raise RuntimeError("Uploaded video file could not be found.")

        if original.suffix.lower() not in VIDEO_EXTENSIONS:
            raise RuntimeError(
                "Unsupported file type. Please upload an MP4, "
                "MOV, MKV, WEBM, AVI or M4V video."
            )

        destination = workdir / f"uploaded{original.suffix.lower()}"
        shutil.copy2(original, destination)

        return destination, original.name

    if (url or "").strip():
        return download_video(url.strip(), workdir)

    raise ValueError("Please upload a video or paste a video link.")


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


def process(url, upload, consent, progress=gr.Progress()):
    if not consent:
        raise gr.Error(
            "Please confirm you have permission to use this video."
        )

    workdir = Path(tempfile.mkdtemp(prefix="clipz_"))

    try:
        progress(0.05, desc="Preparing your video...")

        video, title = prepare_video(url, upload, workdir)

        progress(0.15, desc="Checking video duration...")

        duration = get_duration(video)

        if duration <= 0:
            raise RuntimeError("Could not read the video duration.")

        if duration > MAX_MINUTES * 60:
            raise gr.Error(
                f"Video is too long. Maximum length is {MAX_MINUTES} minutes."
            )

        progress(0.25, desc="Transcribing audio with AI...")

        rows = transcribe(video)

        if not rows:
            raise gr.Error("No speech was detected in this video.")

        progress(0.55, desc="Finding exciting moments...")

        picks = make_candidates(rows, duration)

        if not picks:
            raise gr.Error(
                "No suitable highlights found. Try a video with clear speech."
            )

        outputs = []

        for i, (_, start, end, _) in enumerate(picks, 1):
            progress(
                0.55 + 0.09 * i,
                desc=f"Creating clip {i}/{len(picks)}...",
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
            f"Finished! Created {len(outputs)} clips from {title}.",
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
        "Upload your video or paste an authorized video link. "
        "Clipz AI finds highlights, adds captions and creates vertical clips."
    )

    gr.Markdown(
        f"**Limits:** {MAX_MINUTES} minutes per video, "
        f"up to {MAX_CLIPS} clips. Free hosting may be slow."
    )

    upload = gr.File(
        label="Upload a video from your phone",
        file_types=["video"],
        type="filepath",
    )

    gr.Markdown("**OR paste an authorized YouTube or Twitch link**")

    url = gr.Textbox(
        label="Video link",
        placeholder="Paste a public video URL here",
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
        label="Your downloadable vertical MP4 clips",
        file_count="multiple",
    )

    status = gr.Markdown()

    go.click(
        process,
        inputs=[url, upload, consent],
        outputs=[gallery, status],
    )

    gr.Markdown(
        "Use only footage you have rights to use. "
        "Some external links may not be downloadable. "
        "Processing is limited by the free server's memory and CPU."
    )


demo.queue(max_size=2).launch(
    server_name="0.0.0.0",
    server_port=7860,
)

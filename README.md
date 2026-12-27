---
title: Clipz AI
emoji: ✂️
colorFrom: purple
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# Clipz AI

A mobile-friendly demo that accepts public YouTube/Twitch VOD URLs, transcribes speech with Faster-Whisper, estimates highlight windows from transcript features, burns captions into vertical 720p MP4 clips, and provides downloads.

## Important limits
- This is a prototype, not a commercial-grade AI editor.
- Free CPU hosting can be slow, sleep when inactive, or run out of memory/time.
- The default maximum source duration is 60 minutes. Set `MAX_VIDEO_MINUTES` in the Space variables to change it (higher values may exceed free resource limits).
- Highlight ranking is heuristic/transcript-based, not true semantic video understanding.
- Some YouTube/Twitch videos cannot be fetched because of platform restrictions, age gates, region limits, login requirements, or creator settings.
- Use only videos you own or have permission to download, edit, and publish. Respect platform terms and copyright.
- The app does not promise unlimited free processing. Hosting limits and policies can change.

## Deploy
1. Create a Hugging Face account at https://huggingface.co/join.
2. Create a new Space, choose **Docker** as the SDK.
3. Upload `README.md`, `app.py`, `requirements.txt`, and `Dockerfile` to the Space (or connect a GitHub repository).
4. Wait for the Space to build, then open its public URL on your phone.
5. Paste a public VOD URL, tick the permission checkbox, and tap **Generate my clips**.

You do not need to share your password or login code with anyone.

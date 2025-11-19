# LongVidQA – Long Video Question Answering + Highlight Generator

This repo is a modular Python implementation of a long-video QA and highlight pipeline originally built in a Jupyter notebook.

It can:

1. **Download or load a video** (YouTube or local).
2. **Transcribe audio with Whisper** (word timestamps).
3. **Detect shots** and **chunk the video** into overlapping text–aligned segments.
4. **Embed segments** using SentenceTransformers (text) and CLIP (frames).
5. **Retrieve relevant segments** for a natural language question with late fusion + MMR.
6. **Answer extractively** from retrieved segments.
7. **Create a 60–90s highlight reel** around the answer evidence.

---

## Features

- Whisper-based transcription (`openai-whisper`)
- Shot detection via `scenedetect`
- Text embeddings via `sentence-transformers/all-MiniLM-L6-v2`
- Frame embeddings via `open_clip_torch` (ViT-B-32)
- FAISS index for fast similarity search
- Simple extractive QA baseline and highlight generator

---

## Installation

### 1. System dependencies

You **must** have `ffmpeg` installed and on your PATH.

- Ubuntu/Debian:

  ```bash
  sudo apt-get update
  sudo apt-get install ffmpeg

from typing import List, Dict
from pathlib import Path
import re

import whisper

from .io import extract_audio
from .config import DEVICE, WHISPER_MODEL, SENTENCE_GAP_SEC


def seconds_to_hhmmss(t: float) -> str:
    """Convert seconds to HH:MM:SS.ss string."""
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - 3600 * h - 60 * m
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def sentence_split(words: List[Dict], gap: float = SENTENCE_GAP_SEC) -> List[Dict]:
    """
    Group Whisper word-level timestamps into sentence-level segments based on time gaps.
    Each output dict has: {"start", "end", "text"}.
    """
    if not words:
        return []

    out: List[List[Dict]] = []
    cur: List[Dict] = [words[0]]

    for w in words[1:]:
        if w["start"] - cur[-1]["end"] > gap:
            out.append(cur)
            cur = [w]
        else:
            cur.append(w)
    out.append(cur)

    sents: List[Dict] = []
    for sent_words in out:
        s = {
            "start": float(sent_words[0]["start"]),
            "end": float(sent_words[-1]["end"]),
            "text": "".join([w["word"] for w in sent_words]).strip(),
        }
        sents.append(s)
    return sents


def transcribe_video_to_words(
    video_mp4: Path,
    workdir: Path,
    model_name: str = WHISPER_MODEL,
) -> List[Dict]:
    """
    Extract audio from video, run Whisper, and return a flat per-word list:
    [{"word": str, "start": float, "end": float}, ...]
    """
    audio_wav = workdir / "audio.wav"
    extract_audio(video_mp4, audio_wav, sr=16000)

    model = whisper.load_model(model_name, device=DEVICE)
    result = model.transcribe(str(audio_wav), word_timestamps=True, verbose=False)

    words: List[Dict] = []
    for segment in result["segments"]:
        word_timings = segment.get("words", None)
        if not word_timings:
            continue
        for w in word_timings:
            # Skip pure whitespace tokens
            if re.match(r"^\s+$", w["word"]):
                continue
            words.append(
                {
                    "word": w["word"],
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                }
            )

    return words

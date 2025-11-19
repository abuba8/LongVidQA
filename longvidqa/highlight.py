from pathlib import Path
from typing import List, Dict

from .io import build_highlight_ffmpeg

def build_highlight(
    evidence: List[Dict],
    video_mp4: Path,
    out_path: Path,
    pad_each: float = 1.0,
    max_total: float = 90.0,
) -> Path:
    """Build 60–90s highlight from evidence spans."""
    spans = []
    total = 0.0
    for e in evidence:
        st = max(0.0, e["start"] - pad_each)
        en = e["end"] + pad_each
        dur = en - st
        if total + dur > max_total:
            break
        spans.append((st, en))
        total += dur
    if not spans:
        raise ValueError("No spans to build highlight.")

    return build_highlight_ffmpeg(spans, video_mp4, out_path, with_audio=True)

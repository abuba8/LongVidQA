from pathlib import Path
from typing import List, Dict, Tuple

from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
import numpy as np

from .config import (
    SENTENCE_GAP_SEC,
    SHOT_SNAP_SEC,
    MAX_CHUNK_SEC,
    MIN_CHUNK_SEC,
    STRIDE_SEC,
)
from .transcription import sentence_split

def detect_shots(path: Path, threshold: float = 1.0) -> List[Tuple[float, float]]:
    """Return list of (start_sec, end_sec) for each shot."""
    video_manager = VideoManager([str(path)])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)
    scene_list = scene_manager.get_scene_list()
    shots = [(s.get_seconds(), e.get_seconds()) for s, e in scene_list]
    video_manager.release()
    return shots

def snap_to_shots(s_start: float, s_end: float, shots, snap: float = SHOT_SNAP_SEC):
    if not shots:
        return s_start, s_end
    starts = [abs(s_start - st) for st, _ in shots]
    ends   = [abs(s_end - en) for _, en in shots]
    if starts and min(starts) <= snap:
        s_start = shots[int(np.argmin(starts))][0]
    if ends and min(ends) <= snap:
        s_end   = shots[int(np.argmin(ends))][1]
    return s_start, s_end

def build_segments(words: List[Dict], video_mp4: Path, shots_threshold: float = 1.0):
    """Full temporal segmentation pipeline (sentence + shot fusion + chunking)."""
    shots = detect_shots(video_mp4, threshold=shots_threshold)
    sents = sentence_split(words, gap=SENTENCE_GAP_SEC)

    raw_spans = []
    for s in sents:
        st, en = snap_to_shots(s["start"], s["end"], shots)
        raw_spans.append({
            "start": max(0.0, st),
            "end": max(st + 0.1, en),
            "text": s["text"],
            "shot_id": None,
        })

    segments = []
    i = 0
    while i < len(raw_spans):
        cur_start = raw_spans[i]["start"]
        cur_end   = raw_spans[i]["end"]
        cur_text  = raw_spans[i]["text"]
        j = i + 1

        # Grow until minimum chunk length
        while j < len(raw_spans) and (cur_end - cur_start) < MIN_CHUNK_SEC:
            cur_end  = raw_spans[j]["end"]
            cur_text += " " + raw_spans[j]["text"]
            j += 1

        # Clip to max length
        if (cur_end - cur_start) > MAX_CHUNK_SEC:
            cur_end = cur_start + MAX_CHUNK_SEC

        segments.append({
            "start": cur_start,
            "end": cur_end,
            "text": cur_text.strip(),
            "shot_id": None,
        })

        target_start = cur_start + STRIDE_SEC
        while i < len(raw_spans) and raw_spans[i]["start"] < target_start:
            i += 1

    return segments

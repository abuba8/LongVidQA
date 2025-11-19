from pathlib import Path
from typing import List, Dict, Optional, Tuple
import time

import numpy as np

from .config import (
    DEFAULT_WORKDIR,
    DEVICE,
    TOPK,
)
from .io import (
    ensure_workdir,
    download_youtube,
)
from .transcription import transcribe_video_to_words
from .segmentation import build_segments
from .embeddings import EmbeddingModels, build_faiss_index
from .qa import retrieve_topk, extractive_answer
from .highlight import build_highlight

class LongVidQAPipeline:
    """
    End-to-end LongVidQA pipeline:
    - Download / load video
    - Transcribe via Whisper
    - Temporal chunking + shot alignment
    - Embeddings + FAISS
    - Retrieval + extractive Q&A
    - Highlight generation
    """

    def __init__(self, workdir: Path = DEFAULT_WORKDIR):
        self.workdir = Path(workdir)
        self.frames_dir = ensure_workdir(self.workdir)

        self.video_mp4: Optional[Path] = None
        self.words: Optional[List[Dict]] = None
        self.segments: Optional[List[Dict]] = None

        self.emb_models = EmbeddingModels()
        self.text_emb_matrix: Optional[np.ndarray] = None
        self.frame_emb_matrix: Optional[np.ndarray] = None
        self.faiss_index = None  # not used directly, but could be extended

    # --------- Video input ---------
    def from_youtube(self, url: str):
        """Download a YouTube video and set as current video."""
        self.video_mp4 = self.workdir / "video.mp4"
        download_youtube(url, self.video_mp4)
        return self

    def from_file(self, src_path: Path):
        """Use an existing local file (assumed to be mp4) as current video."""
        src_path = Path(src_path)
        if not src_path.exists():
            raise FileNotFoundError(src_path)
        self.video_mp4 = src_path
        return self

    # --------- Preprocessing / indexing ---------
    def transcribe(self):
        if self.video_mp4 is None:
            raise ValueError("No video set. Call from_youtube() or from_file() first.")
        self.words = transcribe_video_to_words(self.video_mp4, self.workdir)
        return self

    def segment(self):
        if self.words is None:
            raise ValueError("No transcription yet. Call transcribe() first.")
        self.segments = build_segments(self.words, self.video_mp4)
        return self

    def build_index(self):
        if self.segments is None:
            raise ValueError("No segments yet. Call segment() first.")
        texts = [s["text"] for s in self.segments]

        # Text embeddings
        print("Encoding text embeddings...")
        self.text_emb_matrix = self.emb_models.encode_texts(texts)

        # Frame embeddings
        print("Encoding frame embeddings (center frame per segment)...")
        self.frame_emb_matrix = self.emb_models.encode_segments_frames(
            self.segments, self.video_mp4, self.frames_dir
        )

        # FAISS index (if you want fast retrieval directly)
        self.faiss_index = build_faiss_index(self.text_emb_matrix)
        return self

    # --------- QA ---------
    def ask(self, question: str, k: int = TOPK, verbose: bool = True):
        if self.segments is None or self.text_emb_matrix is None:
            raise ValueError("Index not built. Call build_index() first.")

        t0 = time.time()
        pairs = retrieve_topk(
            question,
            self.segments,
            self.text_emb_matrix,
            self.frame_emb_matrix,
            self.emb_models,
            k=k,
        )
        ans, ev = extractive_answer(question, self.segments, pairs)
        latency_ms = int((time.time() - t0) * 1000)

        if verbose:
            print(question)
            print(f"Latency: {latency_ms} ms")
            print("Answer:", ans)
            print("\nEvidence:")
            for e in ev:
                print(f" - [{e['hhmmss']}] score={e['score']:.3f}  {e['text'][:140]}")

        return ans, ev

    # --------- Highlight ---------
    def build_highlight_from_evidence(
        self,
        evidence: List[Dict],
        out_name: str = "highlight.mp4",
        pad_each: float = 0.5,
        max_total: float = 75.0,
    ) -> Path:
        if self.video_mp4 is None:
            raise ValueError("No video loaded.")
        out_path = self.workdir / out_name
        return build_highlight(evidence, self.video_mp4, out_path, pad_each, max_total)

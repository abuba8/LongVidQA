from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
import open_clip
import faiss

from .config import (
    DEVICE,
    TEXT_EMBED_MODEL,
    FRAME_EMBED_MODEL,
    FUSION_W_TEXT,
    FUSION_W_FRAME,
)
from .io import extract_center_frame

class EmbeddingModels:
    def __init__(self):
        # Text encoder
        self.text_model = SentenceTransformer(TEXT_EMBED_MODEL, device=DEVICE)

        # CLIP image/text encoders
        clip_name, clip_tag = FRAME_EMBED_MODEL
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            clip_name, pretrained=clip_tag, device=DEVICE
        )
        self.clip_model.eval()
        self.clip_tokenizer = open_clip.get_tokenizer(clip_name)

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        embs = self.text_model.encode(
            texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
        )
        return embs.astype("float32")

    def encode_query_text(self, query: str) -> np.ndarray:
        v = self.text_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        return v.astype("float32")

    def encode_segments_frames(
        self,
        segments: List[Dict],
        video_mp4: Path,
        frames_dir: Path,
    ) -> Optional[np.ndarray]:
        """Center frame for each segment -> CLIP embedding matrix or None."""
        frame_embs: List[Optional[np.ndarray]] = []
        for idx, seg in enumerate(segments):
            img_path = frames_dir / f"seg_{idx:05d}.png"
            p = extract_center_frame(video_mp4, seg["start"], seg["end"], img_path)
            if p is None:
                frame_embs.append(None)
                continue
            img = Image.open(p).convert("RGB")
            with torch.no_grad():
                image = self.clip_preprocess(img).unsqueeze(0).to(DEVICE)
                fea = self.clip_model.encode_image(image)
                fea = fea / fea.norm(dim=-1, keepdim=True)
            frame_embs.append(fea.squeeze(0).detach().cpu().numpy())

        if all(e is None for e in frame_embs):
            return None

        dim = frame_embs[0].shape[0] if frame_embs[0] is not None else 512
        mat = []
        for e in frame_embs:
            if e is None:
                mat.append(np.zeros(dim, dtype="float32"))
            else:
                mat.append(e.astype("float32"))
        return np.stack(mat, axis=0)

    def encode_query_for_frames(self, query: str) -> np.ndarray:
        """Map raw query text into CLIP text space."""
        with torch.no_grad():
            tokens = self.clip_tokenizer([query]).to(DEVICE)
            tfea = self.clip_model.encode_text(tokens)
            tfea = tfea / tfea.norm(dim=-1, keepdim=True)
        q_img = tfea.squeeze(0).detach().cpu().numpy().astype("float32")
        return q_img

def build_faiss_index(text_emb_matrix: np.ndarray) -> faiss.IndexFlatIP:
    """Build FAISS index for cosine similarity (embeds should be normalized)."""
    dim = text_emb_matrix.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(text_emb_matrix)
    return index

def late_fusion_scores(
    query: str,
    q_vec: np.ndarray,
    text_mat: np.ndarray,
    frame_mat: Optional[np.ndarray],
    emb_models: EmbeddingModels,
    w_text: float = FUSION_W_TEXT,
    w_frame: float = FUSION_W_FRAME,
) -> np.ndarray:
    text_scores = text_mat @ q_vec
    if frame_mat is None:
        return text_scores
    q_img = emb_models.encode_query_for_frames(query)
    frame_scores = frame_mat @ q_img
    return w_text * text_scores + w_frame * frame_scores

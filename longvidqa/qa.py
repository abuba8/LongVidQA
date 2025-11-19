from typing import List, Dict, Tuple
import numpy as np
import re

from .config import TOPK, MAX_ANSWER_SENTENCES
from .transcription import seconds_to_hhmmss
from .embeddings import late_fusion_scores, EmbeddingModels

def overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))

def mmr_select(
    candidates: List[Dict],
    sims: np.ndarray,
    k: int = TOPK,
    lambda_: float = 0.7,
) -> List[int]:
    """Maximal Marginal Relevance over provided similarity scores."""
    if len(candidates) == 0:
        return []
    selected: List[int] = []
    remaining = list(range(len(candidates)))
    best = int(np.argmax(sims))
    selected.append(best)
    remaining.remove(best)

    while len(selected) < min(k, len(candidates)):
        mmr_scores = []
        for idx in remaining:
            div = max(
                [
                    overlap(
                        candidates[idx]["start"],
                        candidates[idx]["end"],
                        candidates[j]["start"],
                        candidates[j]["end"],
                    )
                    for j in selected
                ]
                + [0.0]
            )
            seg_len = max(1e-3, candidates[idx]["end"] - candidates[idx]["start"])
            div_norm = div / seg_len
            score = lambda_ * sims[idx] - (1 - lambda_) * div_norm
            mmr_scores.append((score, idx))
        mmr_scores.sort(reverse=True)
        selected.append(mmr_scores[0][1])
        remaining.remove(mmr_scores[0][1])
    return selected

def retrieve_topk(
    query: str,
    segments: List[Dict],
    text_emb_matrix,
    frame_emb_matrix,
    emb_models: EmbeddingModels,
    k: int = TOPK,
) -> List[Tuple[int, float]]:
    qv = emb_models.encode_query_text(query)
    sims = late_fusion_scores(
        query, qv, text_emb_matrix, frame_emb_matrix, emb_models
    )
    selected = mmr_select(segments, sims, k=k, lambda_=0.7)
    pairs = [(int(i), float(sims[i])) for i in selected]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs

def extractive_answer(
    q: str,
    segments: List[Dict],
    topk_pairs: List[Tuple[int, float]],
) -> Tuple[str, List[Dict]]:
    key = [w.lower() for w in re.findall(r"[A-Za-z0-9\-]+", q) if len(w) >= 3]
    evid = []
    for idx, score in topk_pairs:
        s = segments[idx]
        evid.append({**s, "score": score, "seg_id": idx})

    ranked_sentences = []
    for e in evid:
        sentences = re.split(r'(?<=[.!?])\s+', e["text"])
        for sent in sentences:
            l = sent.lower()
            hit = sum(l.count(k) for k in key) + 1e-6
            ranked_sentences.append((hit * e["score"], sent.strip(), e))

    ranked_sentences.sort(key=lambda x: x[0], reverse=True)

    answer_sents, used = [], set()
    for _, sent, e in ranked_sentences:
        if len(answer_sents) >= MAX_ANSWER_SENTENCES:
            break
        if not sent:
            continue
        if (e["seg_id"], sent) in used:
            continue
        answer_sents.append(sent)
        used.add((e["seg_id"], sent))

    answer = (
        " ".join(answer_sents)
        if answer_sents
        else "I might be unsure; check the evidence below."
    )

    evidence = [
        {
            "segment_id": e["seg_id"],
            "start": e["start"],
            "end": e["end"],
            "text": e["text"],
            "score": float(e["score"]),
            "hhmmss": f"{seconds_to_hhmmss(e['start'])}–{seconds_to_hhmmss(e['end'])}",
        }
        for e in evid[:3]
    ]
    return answer, evidence

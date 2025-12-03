from __future__ import annotations

from typing import List, Tuple

from sentence_transformers import CrossEncoder

from app import config


_reranker_model: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = CrossEncoder(config.RERANKER_MODEL_NAME)
    return _reranker_model


def rerank(
    query: str, candidates: List[Tuple[dict, float]]
) -> List[Tuple[dict, float]]:
    """
    FAISS'ten gelen (chunk_metadata, skor) listesini Cross-Encoder ile yeniden sırala.
    """
    if not candidates:
        return []

    model = get_reranker()
    pairs = [(query, c[0]["text"]) for c in candidates]
    scores = model.predict(pairs)

    reranked = []
    for cand, score in zip(candidates, scores):
        meta, _old_score = cand
        reranked.append((meta, float(score)))

    reranked.sort(key=lambda x: x[1], reverse=True)
    return reranked



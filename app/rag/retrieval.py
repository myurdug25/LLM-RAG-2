from __future__ import annotations

from typing import List, Tuple

from app import config
from app.rag.index import search_index
from app.rag import rerank as rerank_mod


def retrieve(
    query: str, top_k: int | None = None, use_rerank: bool | None = None
) -> List[Tuple[dict, float]]:
    """
    FAISS araması + opsiyonel Cross-Encoder rerank.
    """
    if top_k is None:
        top_k = config.DEFAULT_TOP_K
    if use_rerank is None:
        use_rerank = config.ENABLE_RERANKER

    initial = search_index(query, top_k=top_k)
    if not initial:
        return []

    if not use_rerank:
        return initial

    return rerank_mod.rerank(query, initial)



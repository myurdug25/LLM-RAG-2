from __future__ import annotations

from typing import Any, Dict, List

from app import config
from app.rag import retrieval
from app.rag import llm


def rag_answer(
    query: str,
    top_k: int,
    use_rerank: bool,
) -> Dict[str, Any]:
    """
    Uçtan uca RAG pipeline: retrieve + generate.
    """
    retrieved = retrieval.retrieve(query, top_k=top_k, use_rerank=use_rerank)
    chunk_dicts: List[dict] = []
    for meta, score in retrieved:
        item = dict(meta)
        item["score"] = score
        chunk_dicts.append(item)

    # Bağlam zayıfsa genel cevap hakkı tanı (config ile kontrol edilebilir)
    allow_general = config.ALLOW_GENERAL_FALLBACK
    answer = llm.generate_answer(
        query,
        chunk_dicts,
        allow_general_fallback=allow_general,
    )

    return {
        "answer": answer,
        "chunks": chunk_dicts,
    }



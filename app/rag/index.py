from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from app import config
from app.rag.chunking import Chunk
from app.rag.embeddings import embed_texts


def build_faiss_index(chunks: List[Chunk]) -> None:
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)

    # Vektörleri normalize ederek kosinüs benzeri skor elde ediyoruz
    faiss.normalize_L2(vectors)
    index.add(vectors)

    faiss.write_index(index, str(config.FAISS_INDEX_PATH))

    # Metadata kaydet
    with open(config.CHUNKS_METADATA_PATH, "w", encoding="utf-8") as f:
        for chunk, vec in zip(chunks, vectors):
            meta = {
                "id": chunk.id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "order": chunk.order,
                "source": chunk.source,
            }
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")


def load_faiss_index() -> faiss.IndexFlatIP | None:
    if not config.FAISS_INDEX_PATH.exists():
        return None
    index = faiss.read_index(str(config.FAISS_INDEX_PATH))
    return index


def load_chunks_metadata() -> List[dict]:
    if not config.CHUNKS_METADATA_PATH.exists():
        return []
    items: List[dict] = []
    with open(config.CHUNKS_METADATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def search_index(
    query: str, top_k: int
) -> List[Tuple[dict, float]]:
    """
    FAISS index üzerinde arama yapar ve (chunk_metadata, skor) listesi döner.
    Index yoksa boş liste döner (genel fallback modu için).
    """
    index = load_faiss_index()
    if index is None:
        return []
    
    metadata = load_chunks_metadata()
    if not metadata:
        return []

    query_vec = embed_texts([query])
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, top_k)

    results: List[Tuple[dict, float]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        meta = metadata[idx]
        results.append((meta, float(score)))
    return results



from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app import config


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    order: int
    source: str


def _split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def chunk_document(doc_id: str, text: str, source: str) -> List[Chunk]:
    """
    Tek bir dokümanı konfigüre edilen chunk ayarlarıyla böler.
    """
    parts = _split_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    chunks: List[Chunk] = []
    for i, part in enumerate(parts):
        chunk_id = f"{doc_id}-{i}"
        chunks.append(
            Chunk(
                id=chunk_id,
                doc_id=doc_id,
                text=part,
                order=i,
                source=source,
            )
        )
    return chunks



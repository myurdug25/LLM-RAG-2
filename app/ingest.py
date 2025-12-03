from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

import pdfplumber

from app import config
from app.rag.chunking import Chunk, chunk_document
from app.rag.index import build_faiss_index


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: Path) -> str:
    texts: List[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            texts.append(t)
    return "\n".join(texts)


def load_documents() -> List[Chunk]:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunks: List[Chunk] = []

    for path in config.DATA_DIR.glob("**/*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in {".txt", ".pdf"}:
            continue

        if ext == ".txt":
            text = read_txt(path)
        else:
            text = read_pdf(path)

        if not text.strip():
            continue

        # doc_id için stabil bir hash kullan
        h = hashlib.md5(str(path).encode("utf-8")).hexdigest()[:8]
        doc_id = f"{path.stem}-{h}"
        doc_chunks = chunk_document(doc_id=doc_id, text=text, source=str(path))
        chunks.extend(doc_chunks)

    return chunks


def main() -> None:
    print(f"Veriler {config.DATA_DIR} klasöründen okunuyor...")
    chunks = load_documents()
    if not chunks:
        print("Hiç doküman bulunamadı. Lütfen data/ klasörüne .txt veya .pdf dosyaları ekleyin.")
        return

    print(f"Toplam chunk sayısı: {len(chunks)}")
    print("FAISS index oluşturuluyor...")
    build_faiss_index(chunks)
    print("Tamamlandı. Index ve metadata artifacts klasörüne kaydedildi.")


if __name__ == "__main__":
    main()



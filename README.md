## RAG Soru-Cevap Botu (Ücretsiz HF Modelleri ile)

Bu proje, TXT / PDF dokümanları üzerinde çalışan, **Retrieval-Augmented Generation (RAG)** tabanlı bir soru-cevap sistemidir:

- **Embeddings + FAISS** ile doküman indeksleme
- **Chunking** ile uzun dokümanları parçalayıp arama yapılabilir hale getirme
- **Cross-Encoder reranking (opsiyonel)** ile daha isabetli sıralama
- **Ücretsiz yerel HuggingFace LLM** ile cevap üretimi
- **FastAPI** ile REST API
- Basit bir **web arayüzü (HTML/JS)** ile demo
- Cevap içinde **kaynak parça (source) ve alıntı** gösterimi

### 1. Kurulum

1. Python 3.10+ kurulu olmalı.
2. Gerekli paketleri yükleyin:

```bash
pip install -r requirements.txt
```

3. İlk indeksleme için `data/` klasörüne `.txt` ve `.pdf` dokümanlarınızı koyun.

### 2. Kullanılan Ücretsiz Modeller

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Reranker (Cross-Encoder, opsiyonel)**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **LLM (yerel, ücretsiz)**: varsayılan olarak `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
  - Bu model HuggingFace üzerinden otomatik indirilir, CPU’da da çalışabilir (yavaş olabilir).
  - İsterseniz daha büyük / farklı bir HF chat modeline geçebilirsiniz (config üzerinden).

### 3. Proje Yapısı

- `app/main.py` — FastAPI uygulaması ve API uçları
- `app/config.py` — yapılandırma ve model adları
- `app/rag/chunking.py` — metinleri chunk’lara böler
- `app/rag/embeddings.py` — embedding hesaplama
- `app/rag/index.py` — FAISS index oluşturma ve yükleme
- `app/rag/retrieval.py` — retrieval + opsiyonel reranking
- `app/rag/llm.py` — LLM istemcisi (HF Transformers ile)
- `app/rag/pipeline.py` — uçtan uca RAG pipeline
- `app/ingest.py` — `data/` klasöründen doküman okuyup indeksleyen script
- `static/index.html` — basit web arayüzü

### 4. İndeksleme (Ingestion)

`data/` klasörüne TXT/PDF dosyalarınızı koyduktan sonra:

```bash
python -m app.ingest
```

Bu komut:

- Dokümanları okur
- Chunk’lara böler
- Embedding’leri hesaplar
- FAISS index ve metadata’yı `artifacts/` klasörüne kaydeder

### 5. API’yi Çalıştırma

```bash
uvicorn app.main:app --reload
```

Varsayılan olarak:

- API: `http://127.0.0.1:8000`
- Web UI: `http://127.0.0.1:8000`

### 6. Örnek API İstekleri

#### Soru Sorma

```bash
curl -X POST "http://127.0.0.1:8000/api/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\": \"Bu dokümanlarda RAG nedir?\", \"top_k\": 5, \"use_rerank\": true}"
```

Yanıtta:

- `answer`: LLM’in ürettiği cevap
- `chunks`: kullanılan ilgili parça listesi (kaynak, skor, metin)

### 7. Web Arayüzü

Tarayıcıdan `http://127.0.0.1:8000` adresine giderek:

- Bir soru yazabilir
- Cevabı ve hangi parçalardan üretildiğini görebilirsiniz.

### 8. Konfigürasyon

`app/config.py` içinden:

- Embedding model adı
- Reranker model adı (ve aktif/pasif)
- LLM model adı
- Chunk boyutu, overlap, `top_k` gibi parametreleri değiştirebilirsiniz.

### 9. Notlar

- İlk çalıştırmada HF modellerini indirmek zaman alabilir.
- CPU üzerinde LLM inference yavaş olabilir; daha güçlü bir makine veya GPU kullanmanız tavsiye edilir.
- İsterseniz LLM katmanını OpenAI veya Ollama gibi başka sağlayıcılarla da değiştirebilirsiniz (sadece `app/rag/llm.py` içinde client mantığını uyarlamanız yeterlidir).



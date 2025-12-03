from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

# Veri ve artefakt yolları
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = ARTIFACTS_DIR / "index.faiss"
CHUNKS_METADATA_PATH = ARTIFACTS_DIR / "chunks_metadata.jsonl"

# Embedding / Reranker / LLM modelleri (tamamı ücretsiz HF modelleri)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ENABLE_RERANKER = True

# Küçük, ücretsiz, chat tarzı LLM (CPU'da da çalışabilir, yavaş olabilir)
LLM_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LLM_MAX_NEW_TOKENS = 350  # Daha detaylı cevap için artırıldı
LLM_TEMPERATURE = 0.6  # Dengeli: hem hızlı hem yeterince yaratıcı
LLM_REPETITION_PENALTY = 1.15
LLM_TOP_P = 0.85
LLM_TOP_K = 40

# Retrieval bağlamı zayıfsa / yoksa genel amaçlı cevap üretimine izin ver
ALLOW_GENERAL_FALLBACK = True

# Chunking ayarları
CHUNK_SIZE = 500  # karakter bazlı
CHUNK_OVERLAP = 100

# Retrieval ayarları
DEFAULT_TOP_K = 5



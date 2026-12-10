"""All tunable knobs in one place. Override any value via env vars."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


# --- Database ---
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")

# --- Docs & Chunking knobs ---
DOCS_DIR = Path(os.getenv("DOCS_DIR", str(ROOT_DIR / "data" / "docs")))
SPLIT_HEADING_LEVEL = int(os.getenv("SPLIT_HEADING_LEVEL", "3"))  # split on #, ##, ###
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "1200"))       # sub-split sections larger than this
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))
MIN_CHUNK_CHARS = int(os.getenv("MIN_CHUNK_CHARS", "80"))
PREPEND_CONTEXT = _env_bool("PREPEND_CONTEXT", True)              # prepend page/heading breadcrumb

# --- Local embedding & reranking models (sentence-transformers) ---
# Fast alternatives:
#   EMBED_MODEL="BAAI/bge-base-en-v1.5" (768 dims -> update EMBED_DIM & schema.sql)
#   RERANK_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2" (tiny, ~90MB)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = int(os.getenv("EMBED_DIM", "384"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
USE_RERANKER = _env_bool("USE_RERANKER", True)

# --- Hybrid search & RRF knobs ---
# SEARCH_MODE: "hybrid", "vector", or "keyword"
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "20"))    # results pulled from each search leg
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "20"))  # merged candidates passed to reranker
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "5"))     # final results returned
RRF_K = int(os.getenv("RRF_K", "60"))                # Reciprocal Rank Fusion constant
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "1.0"))
KEYWORD_WEIGHT = float(os.getenv("KEYWORD_WEIGHT", "1.0"))
FTS_LANGUAGE = os.getenv("FTS_LANGUAGE", "english")

# --- Local Ollama LLM (for eval answer generation & LLM-as-a-judge) ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)

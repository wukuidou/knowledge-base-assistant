"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings for LLM, embedding, retrieval, and web API."""

    # LLM (OpenAI-compatible endpoint, e.g., DeepSeek / OpenAI / Ollama / vLLM)
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "deepseek-chat")
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )

    # Embedding & optional Cross-Encoder reranker
    embedding_backend: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "huggingface")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    )
    embedding_api_key: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_API_KEY", os.getenv("LLM_API_KEY", "")
        )
    )
    embedding_base_url: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_BASE_URL",
            os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        )
    )
    hf_endpoint: str = field(
        default_factory=lambda: os.getenv("HF_ENDPOINT", "")
    )
    rerank_model: str = field(
        default_factory=lambda: os.getenv("RERANK_MODEL", "")
    )

    # Storage & data paths
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", "data"))
    )
    storage_dir: Path = field(
        default_factory=lambda: Path(os.getenv("STORAGE_DIR", "storage/chroma_db"))
    )
    collection_name: str = field(
        default_factory=lambda: os.getenv("COLLECTION_NAME", "knowledge_base")
    )

    # Chunking & retrieval parameters
    text_chunk_size: int = field(
        default_factory=lambda: int(os.getenv("TEXT_CHUNK_SIZE", "500"))
    )
    text_chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("TEXT_CHUNK_OVERLAP", "60"))
    )
    code_chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CODE_CHUNK_SIZE", "320"))
    )
    code_chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CODE_CHUNK_OVERLAP", "40"))
    )
    retrieval_top_k: int = field(
        default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "5"))
    )
    retrieval_candidates: int = field(
        default_factory=lambda: int(os.getenv("RETRIEVAL_CANDIDATES", "20"))
    )
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    bm25_weight: float = field(
        default_factory=lambda: float(os.getenv("BM25_WEIGHT", "1.0"))
    )
    dense_weight: float = field(
        default_factory=lambda: float(os.getenv("DENSE_WEIGHT", "1.0"))
    )

    # Agent & API controls
    max_agent_steps: int = field(
        default_factory=lambda: int(os.getenv("MAX_AGENT_STEPS", "4"))
    )
    session_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("SESSION_TTL_SECONDS", "3600"))
    )
    max_history_messages: int = field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_MESSAGES", "10"))
    )
    max_upload_files: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_FILES", "10"))
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))
    )
    cors_origins: str = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "*")
    )
    allow_insecure_local_dev: bool = field(
        default_factory=lambda: _as_bool(os.getenv("DEBUG"), default=False)
    )


def get_settings() -> Settings:
    """Create a fresh Settings snapshot and apply optional HF mirror env."""
    settings = Settings()
    if settings.hf_endpoint and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = settings.hf_endpoint
    return settings

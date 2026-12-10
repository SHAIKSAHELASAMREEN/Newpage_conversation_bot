"""Runtime configuration, read once from environment variables.

Everything tunable lives here so behaviour is reproducible from an .env file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto"))  # auto | anthropic | mock
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-opus-5-5"))
    llm_effort: str = field(default_factory=lambda: os.getenv("LLM_EFFORT", "medium"))  # low | medium | high
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 8000))  # thinking tokens count toward this

    # --- Embeddings ---
    embeddings_provider: str = field(default_factory=lambda: os.getenv("EMBEDDINGS_PROVIDER", "auto"))  # auto | fastembed | hashing
    embeddings_model: str = field(default_factory=lambda: os.getenv("EMBEDDINGS_MODEL", "BAAI/bge-small-en-v1.5"))

    # --- Chunking / retrieval ---
    chunk_max_words: int = field(default_factory=lambda: _int("CHUNK_MAX_WORDS", 170))
    chunk_soft_min_words: int = field(default_factory=lambda: _int("CHUNK_SOFT_MIN_WORDS", 70))
    retrieval_total_k: int = field(default_factory=lambda: _int("RETRIEVAL_TOTAL_K", 14))
    retrieval_max_per_doc: int = field(default_factory=lambda: _int("RETRIEVAL_MAX_PER_DOC", 5))
    retrieval_min_per_doc: int = field(default_factory=lambda: _int("RETRIEVAL_MIN_PER_DOC", 2))

    # --- Limits / guardrails ---
    max_upload_bytes: int = field(default_factory=lambda: _int("MAX_UPLOAD_BYTES", 5 * 1024 * 1024))
    max_doc_chars: int = field(default_factory=lambda: _int("MAX_DOC_CHARS", 60_000))
    max_jobs_per_session: int = field(default_factory=lambda: _int("MAX_JOBS_PER_SESSION", 8))
    max_question_chars: int = field(default_factory=lambda: _int("MAX_QUESTION_CHARS", 1500))
    history_turns: int = field(default_factory=lambda: _int("HISTORY_TURNS", 4))  # past Q/A pairs sent back to the LLM
    session_ttl_seconds: int = field(default_factory=lambda: _int("SESSION_TTL_SECONDS", 2 * 60 * 60))
    max_sessions: int = field(default_factory=lambda: _int("MAX_SESSIONS", 200))

    # --- Observability ---
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    log_content: bool = field(default_factory=lambda: os.getenv("LOG_CONTENT", "0") == "1")  # resumes are PII: off by default


def get_settings() -> Settings:
    return Settings()

"""Central configuration.

Every tunable value lives here so the retrieval experiments in Phase 3 have a
single place to change. Backends are selected by env var so the same code runs
against a free-tier API or a fully local model.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
STORAGE_DIR = ROOT / "storage"
COLLECTION = "enterprise_docs"


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Retrieval tuning -------------------------------------------------------
CHUNK_SIZE = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 120)
TOP_K = _int("TOP_K", 4)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "aicredits").strip().lower()
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "aicredits").strip().lower()

# One OpenAI-compatible gateway serving both chat and embeddings, so a single
# key covers the whole system.
AICREDITS_BASE_URL = os.getenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1").rstrip("/")


def get_embeddings():
    """Build the embedding backend.

    Providers:
      aicredits - OpenAI-compatible gateway (default). One key for everything.
      api       - OpenAI directly.
      local     - sentence-transformers, no network and no per-chunk cost.
    """
    provider = EMBEDDING_PROVIDER

    if provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=os.getenv(
                "LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

    if provider == "aicredits":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            # Un-namespaced on purpose. AICredits lists both
            # `openai/text-embedding-3-small` and `text-embedding-3-small` in
            # its catalog, but /v1/embeddings only accepts the latter.
            model=os.getenv("AICREDITS_EMBED_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("AICREDITS_API_KEY"),
            base_url=AICREDITS_BASE_URL,
        )

    if provider == "api":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER={EMBEDDING_PROVIDER!r}; "
        "expected 'aicredits', 'api' or 'local'"
    )


def get_llm(temperature: float = 0.0):
    """Build the chat backend. temperature=0 by default for reproducible answers."""
    provider = LLM_PROVIDER

    if provider == "aicredits":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("AICREDITS_MODEL", "google/gemini-2.5-flash"),
            api_key=os.getenv("AICREDITS_API_KEY"),
            base_url=AICREDITS_BASE_URL,
            temperature=temperature,
        )

    if provider == "groq":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            temperature=temperature,
        )

    if provider == "ollama":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
            temperature=temperature,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            temperature=temperature,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER={LLM_PROVIDER!r}; "
        "expected 'aicredits', 'groq', 'openai' or 'ollama'"
    )


def check_env() -> list[str]:
    """Return a list of human-readable configuration problems. Empty means OK."""
    problems: list[str] = []

    if LLM_PROVIDER == "aicredits" and not os.getenv("AICREDITS_API_KEY"):
        problems.append("AICREDITS_API_KEY is not set (needed for LLM_PROVIDER=aicredits).")
    if LLM_PROVIDER == "groq" and not os.getenv("GROQ_API_KEY"):
        problems.append("GROQ_API_KEY is not set (needed for LLM_PROVIDER=groq).")
    if LLM_PROVIDER == "openai" and not os.getenv("OPENAI_API_KEY"):
        problems.append("OPENAI_API_KEY is not set (needed for LLM_PROVIDER=openai).")
    if EMBEDDING_PROVIDER == "api" and not os.getenv("OPENAI_API_KEY"):
        problems.append(
            "OPENAI_API_KEY is not set (needed for EMBEDDING_PROVIDER=api). "
            "Set EMBEDDING_PROVIDER=aicredits or local instead."
        )
    if EMBEDDING_PROVIDER == "aicredits" and not os.getenv("AICREDITS_API_KEY"):
        problems.append("AICREDITS_API_KEY is not set (needed for EMBEDDING_PROVIDER=aicredits).")

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        problems.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    return problems

"""Semantic search over the built index.

This is the stage that decides the quality of everything downstream: the LLM
can only answer from what is returned here, so a retrieval miss becomes a
wrong-but-confident answer rather than an obvious failure.
"""

from __future__ import annotations

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

import config


def open_store(collection: str = config.COLLECTION) -> Chroma:
    if not config.STORAGE_DIR.exists():
        raise FileNotFoundError(
            f"No index at {config.STORAGE_DIR}. Run `python ingest.py` first."
        )
    client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
    return Chroma(
        client=client,
        collection_name=collection,
        embedding_function=config.get_embeddings(),
    )


def retrieve(
    question: str,
    k: int | None = None,
    store: Chroma | None = None,
    source_filter: str | None = None,
) -> list[Document]:
    """Return the `k` chunks most semantically similar to `question`.

    `source_filter` restricts the search to a single document, which is useful
    for "what does this one manual say" style questions.
    """
    store = store if store is not None else open_store()
    where = {"source": source_filter} if source_filter else None
    return store.similarity_search(question, k=k or config.TOP_K, filter=where)


def retrieve_with_scores(
    question: str, k: int | None = None, store: Chroma | None = None
) -> list[tuple[Document, float]]:
    """Like `retrieve`, but also returns the similarity score for each chunk.

    Useful for debugging: if scores are uniformly low the question probably
    falls outside the corpus, and no amount of prompt tuning will fix that.
    """
    store = store if store is not None else open_store()
    return store.similarity_search_with_score(question, k=k or config.TOP_K)


def format_sources(docs: list[Document]) -> list[str]:
    """De-duplicate chunks into `file.pdf p.3` style citation tags."""
    tags: list[str] = []
    for doc in docs:
        tag = f"{doc.metadata.get('source', 'unknown')} p.{doc.metadata.get('page', '?')}"
        if tag not in tags:
            tags.append(tag)
    return tags

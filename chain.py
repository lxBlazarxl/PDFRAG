"""End-to-end wiring: question in, cited answer out.

`DocumentAssistant` opens the index once and reuses it, so batch evaluation
pays the store-construction cost a single time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document

import config
from answer import answer
from retrieve import format_sources, retrieve


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list[str]
    chunks: list[Document] = field(repr=False)


class DocumentAssistant:
    """Query interface over the indexed corpus."""

    def __init__(self, store: Chroma | None = None, llm=None):
        self._store = store
        self._llm = llm

    @property
    def store(self) -> Chroma:
        if self._store is None:
            from retrieve import open_store

            self._store = open_store()
        return self._store

    @property
    def llm(self):
        if self._llm is None:
            self._llm = config.get_llm()
        return self._llm

    def ask(self, question: str, k: int | None = None, source_filter: str | None = None) -> RAGResponse:
        docs = retrieve(question, k=k, store=self.store, source_filter=source_filter)
        return RAGResponse(
            question=question,
            answer=answer(question, docs, llm=self.llm),
            sources=format_sources(docs),
            chunks=docs,
        )

    def ask_batch(self, questions: list[str], k: int | None = None) -> list[RAGResponse]:
        """Same as `ask`, reused across questions. Used by the eval harness."""
        return [self.ask(q, k=k) for q in questions]


def ask(question: str, k: int | None = None, source_filter: str | None = None) -> RAGResponse:
    """Convenience one-shot helper for scripts and notebooks."""
    return DocumentAssistant().ask(question, k=k, source_filter=source_filter)

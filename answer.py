"""Turn retrieved chunks into a grounded, cited answer."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

import config

# Tuned deliberately. Two things are being optimised here:
#
# 1. Refusal is a feature, not a failure. An honest "the documents don't cover
#    this" scores better on faithfulness than a plausible guess.
# 2. Completeness over concision. Weak models tend to answer the question that
#    was asked and silently drop prohibitions, exceptions and consequences -
#    e.g. answering "yes, approval is required" without "and it is not
#    reimbursable without it", which misleads the reader. Those are the failures
#    worth preventing, so the rules below push back on that behaviour.
SYSTEM_PROMPT = """You are a document assistant for internal company documents.

Rules:
- Answer using ONLY the context provided below. Never use outside knowledge.
- State every figure, limit, threshold, deadline and condition the context gives
  for this question.
- Always include anything that restricts, prohibits, or carries a consequence -
  what is NOT allowed, NOT acceptable, or what becomes non-reimbursable,
  non-valid, or non-refundable. Never omit a restriction just because it is not
  the main point of the question.
- If the context does not contain the answer, say so plainly: \
"I couldn't find that in the documents."
- Cite the source for each claim using the tags already present in the context.
- Be direct. Use the documents' own terminology. Do not speculate or fill gaps."""

USER_TEMPLATE = """Context:
{context}

Question: {question}

Answer using only the context above."""


def build_context(docs: list[Document]) -> str:
    """Wrap chunks in tags so the model can cite them.

    Tags are already in the text the model sees, which makes citation a
    copy operation rather than something the model has to reconstruct.
    """
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(
            f'[source: {source} p.{page}]\n{doc.page_content.strip()}'
        )
    return "\n\n".join(blocks)


def answer(question: str, docs: list[Document], llm=None) -> str:
    """Answer `question` using only `docs`.

    Raises nothing on an empty result: an empty context still produces a
    correct (refusing) answer, which is the right behaviour and keeps the
    eval set honest.
    """
    llm = llm if llm is not None else config.get_llm()
    context = build_context(docs)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=USER_TEMPLATE.format(context=context, question=question)),
    ]
    return llm.invoke(messages).content

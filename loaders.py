"""PDF loading.

`langchain-community` is sunset (2026), so this uses `pypdf` directly. That
drops a deprecated dependency and is short enough to audit.
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

# A word broken across a line ends in a hyphen: "circu-\nlar". Extraction keeps
# both fragments, so the word "circular" is genuinely absent from the document
# and keyword search cannot find it. Joining them back is the single highest-value
# repair available, because it changes what the text actually contains rather than
# just how it looks.
_HYPHEN_BREAK = re.compile(r"([a-z]{2,})-\n+([a-z]{2,})")
# A hyphen, a blank line, then lowercase: usually a genuine compound that was
# split across a paragraph break ("semi-\n\nconductor"), so the hyphen is kept.
_HYPHEN_COMPOUND = re.compile(r"([a-z])-\n\n+([a-z])")
_BLANKS = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t]{2,}")


def repair_text(text: str) -> str:
    """Undo the extraction damage that is cheap and safe to undo."""
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _HYPHEN_COMPOUND.sub(r"\1-\2", text)
    text = _BLANKS.sub(r"\n\n", text)
    return _SPACES.sub(" ", text)


class PDFLoader:
    """Load a PDF into one `Document` per page, with citation metadata.

    Mirrors the shape of the old `PyPDFLoader`: `.load()` returns documents
    whose `metadata['source']` and `metadata['page']` drive citations later.
    """

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

    def load(self) -> list[Document]:
        reader = PdfReader(str(self.file_path))
        docs: list[Document] = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = repair_text(page.extract_text() or "").strip()
            if not text:
                continue  # blank or image-only page
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": self.file_path.name,
                        "page": page_no,
                    },
                )
            )
        if not docs:
            raise ValueError(
                f"No extractable text in {self.file_path.name}. "
                "It may be a scan - OCR would be needed."
            )
        return docs

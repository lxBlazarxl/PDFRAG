"""Build the vector index.

Run once per corpus change:

    python ingest.py            # rebuild data/ -> storage/
    python ingest.py --append   # add new PDFs without dropping the old index

The index is disposable: it can always be regenerated from the PDFs, which is
why `storage/` is gitignored.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from loaders import PDFLoader


def load_documents(data_dir: Path) -> list[Document]:
    """Load every PDF in `data_dir`, normalising metadata for citations."""
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs in {data_dir}. Add some, or run `python make_sample_docs.py`."
        )

    docs: list[Document] = []
    for pdf in pdfs:
        try:
            pages = PDFLoader(pdf).load()
        except ValueError as exc:
            print(f"  skipping {pdf.name}: {exc}")
            continue
        docs.extend(pages)
        print(f"  {pdf.name}: {len(pages)} pages")
    if not docs:
        raise RuntimeError(f"No readable PDFs in {data_dir}.")
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split pages into overlapping chunks.

    Recursive splitting prefers natural boundaries (paragraph, then sentence)
    over fixed offsets, so chunks stay semantically whole.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


def build_index(
    data_dir: Path = config.DATA_DIR,
    collection: str = config.COLLECTION,
    append: bool = False,
) -> Chroma:
    docs = load_documents(data_dir)
    chunks = chunk_documents(docs)
    print(f"  {len(docs)} pages -> {len(chunks)} chunks")

    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))

    if not append:
        try:
            client.delete_collection(collection)
            print(f"  dropped previous collection '{collection}'")
        except Exception:
            pass  # nothing to drop on a first run

    store = Chroma(
        client=client,
        collection_name=collection,
        embedding_function=config.get_embeddings(),
    )
    store.add_documents(chunks)

    by_source: dict[str, int] = {}
    for chunk in chunks:
        name = chunk.metadata.get("source", "?")
        by_source[name] = by_source.get(name, 0) + 1
    for name, count in sorted(by_source.items()):
        print(f"  indexed {count:>4} chunks from {name}")

    return store


def main() -> None:
    problems = config.check_env()
    if problems:
        raise SystemExit("Configuration problems:\n  - " + "\n  - ".join(problems))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append", action="store_true", help="keep existing index")
    parser.add_argument("--data", type=Path, default=config.DATA_DIR)
    args = parser.parse_args()

    print(f"Indexing {args.data} (chunk={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    build_index(data_dir=args.data, append=args.append)
    print("Done. Index written to", config.STORAGE_DIR)


if __name__ == "__main__":
    main()

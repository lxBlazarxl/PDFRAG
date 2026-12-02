"""Command line interface.

    python cli.py index                  # build the index from data/*.pdf
    python cli.py ask "leave policy?"     # one-shot question
    python cli.py ask "..." --debug       # also print the retrieved chunks
    python cli.py chat                   # interactive REPL
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config


def _guard() -> None:
    problems = config.check_env()
    if problems:
        print("Configuration problems:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        raise SystemExit(1)


def cmd_index(args: argparse.Namespace) -> None:
    from ingest import build_index

    print(f"Indexing {args.data} (chunk={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    build_index(data_dir=args.data, append=args.append)
    print(f"Done -> {config.STORAGE_DIR}")


def _print_response(response, show_chunks: bool) -> None:
    print(f"\nQ: {response.question}\n")
    print(response.answer)
    print(f"\nSources: {', '.join(response.sources) or '(none)'}")

    if show_chunks:
        print("\n--- retrieved chunks ---")
        for i, doc in enumerate(response.chunks, start=1):
            src = doc.metadata.get("source", "?")
            page = doc.metadata.get("page", "?")
            preview = doc.page_content.strip().replace("\n", " ")[:240]
            print(f"[{i}] {src} p.{page}: {preview}...")


def cmd_ask(args: argparse.Namespace) -> None:
    from chain import DocumentAssistant

    _guard()
    assistant = DocumentAssistant()
    response = assistant.ask(args.question, k=args.k, source_filter=args.source)
    _print_response(response, show_chunks=args.debug)


def cmd_chat(args: argparse.Namespace) -> None:
    from chain import DocumentAssistant

    _guard()
    assistant = DocumentAssistant()
    print(f"Ask about {config.DATA_DIR} (top-{args.k} chunks). Ctrl-D to exit.\n")

    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            return

        response = assistant.ask(question, k=args.k)
        print(f"\n{response.answer}")
        print(f"  [{', '.join(response.sources) or 'no sources'}]\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="build the vector index")
    p_index.add_argument("--data", type=Path, default=config.DATA_DIR)
    p_index.add_argument("--append", action="store_true", help="keep existing chunks")
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="ask a single question")
    p_ask.add_argument("question")
    p_ask.add_argument("--k", type=int, default=None, help="chunks to retrieve")
    p_ask.add_argument("--source", default=None, help="restrict to one PDF filename")
    p_ask.add_argument("--debug", action="store_true", help="print retrieved chunks")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="interactive session")
    p_chat.add_argument("--k", type=int, default=None)
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

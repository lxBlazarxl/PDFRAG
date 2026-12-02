"""Web interface.

    python app.py              # launches in your browser
    python app.py --share      # also expose it on your network

Design notes:

- **Sources and retrieved passages are visible, not hidden.** Showing the exact
  chunks the model was given is the strongest available evidence that the system
  reads the documents rather than recalling an answer from memory. An examiner
  can open the PDF and check the claim in seconds.
- **Offline mode reuses `demo.py`'s cache.** A presentation must not depend on
  wifi, a paid API, or a third-party gateway staying up. Offline mode answers
  from recorded answers and never touches the network.
- **The index is opened once**, lazily, and reused across questions.
"""

from __future__ import annotations

import argparse
import json

import gradio as gr

import config
from demo import REPLAY, cache_path

_assistant = None
_missing_examples: list[str] = []


def get_assistant():
    """Open the index once and hold onto it."""
    global _assistant
    if _assistant is None:
        from chain import DocumentAssistant

        _assistant = DocumentAssistant()
    return _assistant


def _offline_answer(question: str) -> dict | None:
    path = cache_path(question, REPLAY)
    if path.exists():
        return json.loads(path.read_text())
    return None


def respond(question: str, k: int, source_filter: str, offline: bool):
    """Answer one question. Returns (answer, sources, passages)."""
    question = (question or "").strip()
    if not question:
        return "", "", ""

    if offline:
        payload = _offline_answer(question)
        if payload is None:
            return (
                "**No recorded answer for that question.**\n\n"
                "Offline mode only replays questions recorded earlier.\n\n"
                "Try one of the example questions, or turn offline mode off, or "
                "record more with:\n\n```\npython demo.py --record\n```",
                "",
                "",
            )
        answer = payload["answer"]
        sources = payload.get("sources", [])
        chunks = payload.get("chunks", [])
        passages = _format_passages(chunks)
        return answer, _format_sources(sources), passages

    store = get_assistant().store
    total = store._collection.count()
    if total == 0:
        return (
            "**The index is empty.**\n\nRun this first:\n\n```\npython cli.py index\n```",
            "",
            "",
        )

    try:
        response = get_assistant().ask(question, k=k, source_filter=source_filter or None)
    except Exception as exc:  # noqa: BLE001
        return f"**Error:** `{type(exc).__name__}: {exc}`", "", ""

    passages = _format_passages(
        [
            {
                "source": doc.metadata.get("source", "?"),
                "page": doc.metadata.get("page", "?"),
                "text": doc.page_content,
            }
            for doc in response.chunks
        ]
    )
    return response.answer, _format_sources(response.sources), passages


def _format_sources(sources: list[str]) -> str:
    if not sources:
        return "_No sources returned._"
    lines = "\n".join(f"- `{s}`" for s in sources)
    return f"**Sources ({len(sources)})**\n\n{lines}"


def _format_passages(chunks: list[dict]) -> str:
    if not chunks:
        return "_Nothing retrieved._"
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        text = " ".join(chunk["text"].split())
        blocks.append(
            f"**[{i}] {chunk['source']} — page {chunk['page']}**\n\n"
            f"> {text}\n\n---\n"
        )
    return "\n".join(blocks)


def _corpus_summary() -> str:
    try:
        store = get_assistant().store
        count = store._collection.count()
    except Exception as exc:  # noqa: BLE001
        return f"### Corpus not indexed\n\n`{exc}`\n\nRun `python cli.py index`."
    return f"### Corpus indexed\n**{count} chunks** ready to search."


def build_demo():
    # Note: Gradio 6 moved `theme` from the Blocks constructor to launch().
    with gr.Blocks(title="Enterprise Document RAG") as demo:
        gr.Markdown("# Enterprise Document RAG\nAsk questions about the indexed documents. "
                    "Answers are grounded in the retrieved passages and cite the source page.")

        with gr.Row():
            with gr.Column(scale=3):
                question = gr.Textbox(
                    label="Your question",
                    placeholder="e.g. How many days of annual leave do permanent employees get?",
                    lines=2,
                )
                with gr.Row():
                    offline = gr.Checkbox(
                        value=False,
                        label="Offline (replay recorded answers, no API calls)",
                    )
                    submit = gr.Button("Ask", variant="primary", scale=2)

                answer = gr.Markdown()
                sources_md = gr.Markdown()
                # The Accordion is a layout container and cannot receive output
                # directly; the Markdown inside it is the actual output target.
                with gr.Accordion("Retrieved passages — what the model was actually given",
                                  open=False):
                    passages = gr.Markdown()

            with gr.Column(scale=1):
                gr.Markdown(_corpus_summary())
                gr.Markdown(
                    f"""### Configuration
- **Chat model** `{config.LLM_PROVIDER}`
- **Embeddings** `{config.EMBEDDING_PROVIDER}`
- **Chunk size** {config.CHUNK_SIZE}
- **Overlap** {config.CHUNK_OVERLAP}"""
                )
                k = gr.Slider(1, 10, value=config.TOP_K, step=1, label="Passages to retrieve (k)")
                source_filter = gr.Textbox(label="Restrict to one PDF (optional)",
                                           placeholder="filename.pdf")
                gr.Markdown("### Try asking")
                gr.Markdown(
                    "How many days of annual leave do permanent employees get?\n\n"
                    "What is an accretion disk?\n\n"
                    "Do I need a VPN if I am working from a coffee shop?\n\n"
                    "What is the hotel rate cap for domestic travel?"
                )

        submit.click(respond, [question, k, source_filter, offline],
                     [answer, sources_md, passages])
        question.submit(respond, [question, k, source_filter, offline],
                        [answer, sources_md, passages])

    return demo


def _lan_addresses() -> list[str]:
    """Best-effort local IPv4 addresses, so the correct URL is obvious."""
    import socket

    found: set[str] = set()
    try:
        # Not connecting anywhere: this just asks the OS which interface it
        # would use to reach the internet, and reports the local address.
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))
            found.add(probe.getsockname()[0])
        finally:
            probe.close()
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass

    found.discard("127.0.0.1")
    return sorted(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="public link (needs gradio login)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="interface to bind. 0.0.0.0 (default) = reachable from other "
             "machines; 127.0.0.1 = this machine only",
    )
    args = parser.parse_args()

    problems = config.check_env()
    if problems:
        print("Note: running with configuration problems:")
        for problem in problems:
            print(f"  - {problem}")
        print("\nOffline mode will still work. Live mode will not.\n")

    if args.host == "0.0.0.0":
        print("Listening on all interfaces.")
        print("Anyone on this network can reach the interface.")
        for address in _lan_addresses():
            print(f"  Open:  http://{address}:{args.port}")
        print(f"  Local: http://127.0.0.1:{args.port}")
        if not _lan_addresses():
            print("  (no LAN address detected - try 'ip addr' to find one)")
        print()

    build_demo().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()

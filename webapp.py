"""Single-file web app: upload PDFs, build the index, ask questions.

    python webapp.py                 # http://<server-ip>:8000
    python webapp.py --port 8000
    python webapp.py --host 127.0.0.1

Stdlib only (`http.server`), so this adds no dependencies and has no framework
to keep current. The UI is one self-contained `index.html`.

Endpoints
    GET  /                 the page
    GET  /api/status       corpus + index state
    POST /api/upload       multipart PDF upload -> data/
    POST /api/index        rebuild the index (calls the API, costs money)
    POST /api/ask          {question, k, source} -> answer + sources + passages
    DELETE /api/doc        {name} remove one PDF

Security notes, since this can write to disk and spend money:
- Uploads are restricted to `.pdf`, size-capped, and written by **basename
  only** so a crafted name cannot escape `data/` or overwrite `config.py`.
- Binds to 0.0.0.0 by default because the project lives on a home server.
  Anyone on the LAN can upload and trigger a paid re-index. Use
  `--host 127.0.0.1` if that is not wanted, and do not expose it to the internet.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import config

ROOT = Path(__file__).parent
HTML_PATH = ROOT / "index.html"

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")

# Indexing is slow (one API call per chunk) and mutates the store, so it runs on
# a background thread with a status flag the UI polls.
_index_lock = threading.Lock()
_index_status: dict[str, object] = {"state": "idle", "message": "", "chunks": None}


def safe_filename(raw: str) -> str:
    """Reduce an uploaded name to a harmless basename."""
    name = Path(raw.replace("\\", "/")).name          # drop any directory part
    name = SAFE_NAME.sub("_", name).strip("._") or "upload.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name[:120]


def corpus_state() -> dict:
    """What is in data/, and is the index built?"""
    pdfs = sorted(p.name for p in config.DATA_DIR.glob("*.pdf")) if config.DATA_DIR.exists() else []
    info: dict = {
        "pdfs": pdfs,
        "count": len(pdfs),
        "indexed_chunks": None,
        "indexed_files": [],
        "config": {
            "llm": config.LLM_PROVIDER,
            "embeddings": config.EMBEDDING_PROVIDER,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "top_k": config.TOP_K,
        },
        "problems": config.check_env(),
        "indexing": dict(_index_status),
    }
    try:
        store = _get_store()
        if store is not None:
            total = store._collection.count()
            info["indexed_chunks"] = total
            rows = store._collection.get(include=["metadatas"])
            info["indexed_files"] = sorted({m.get("source", "?") for m in rows["metadatas"]})
    except Exception as exc:  # noqa: BLE001
        info["index_error"] = f"{type(exc).__name__}: {exc}"
    return info


_store = None


def _get_store():
    global _store
    if _store is None:
        from retrieve import open_store

        _store = open_store()
    return _store


def _reset_store() -> None:
    """Drop the cached handle so the next query reopens a rebuilt index."""
    global _store
    _store = None


def _run_index() -> None:
    """Rebuild the index in the background."""
    from ingest import build_index

    try:
        _index_status.update(state="running", message="Reading PDFs and embedding chunks...", chunks=None)
        store = build_index(data_dir=config.DATA_DIR, append=False)
        _reset_store()
        count = store._collection.count()
        _index_status.update(state="done", message=f"Indexed {count} chunks.", chunks=count)
    except Exception as exc:  # noqa: BLE001
        _index_status.update(state="error", message=f"{type(exc).__name__}: {exc}", chunks=None)
        traceback.print_exc()


def do_upload(raw_name: str, data: bytes) -> tuple[bool, str]:
    """Validate and store one uploaded PDF. Returns (ok, message)."""
    if len(data) > MAX_UPLOAD_BYTES:
        return False, f"Too large ({len(data) / 1e6:.1f} MB). Limit is {MAX_UPLOAD_BYTES / 1e6:.0f} MB."
    if not data.startswith(b"%PDF"):
        return False, "Not a PDF file (missing %PDF header)."
    if len(data) < 500:
        return False, "File is too small to be a real PDF."

    name = safe_filename(raw_name)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / name).write_bytes(data)

    try:
        from loaders import PDFLoader

        pages = len(PDFLoader(config.DATA_DIR / name).load())
        if pages == 0:
            raise ValueError("no text")
        return True, f"{name} uploaded ({pages} pages). Run the indexer to include it."
    except Exception as exc:  # noqa: BLE001
        note = " - it appears to be a scan with no text layer" if "extractable text" in str(exc) else f" - {exc}"
        return False, f"{name} uploaded but could not be read: no text layer{note}"


def do_ask(question: str, k: int, source: str) -> dict:
    from chain import DocumentAssistant

    store = _get_store()
    if store._collection.count() == 0:
        return {"error": "The index is empty. Upload a PDF and run the indexer first."}

    response = DocumentAssistant(store=store).ask(
        question, k=k or None, source_filter=source or None
    )
    return {
        "question": question,
        "answer": response.answer,
        "sources": response.sources,
        "passages": [
            {
                "source": doc.metadata.get("source", "?"),
                "page": doc.metadata.get("page", "?"),
                "text": " ".join(doc.page_content.split()),
            }
            for doc in response.chunks
        ],
        "model": os.getenv("AICREDITS_MODEL", "?"),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "DocumentRAG/1.0"

    # --- helpers ---------------------------------------------------------

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int = 200) -> None:
        if not HTML_PATH.exists():
            self._send_json({"error": f"{HTML_PATH.name} is missing"}, 500)
            return
        body = HTML_PATH.read_bytes()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode() or "{}")
        except json.JSONDecodeError:
            return {}

    def log_message(self, fmt: str, *args) -> None:
        print(f"  {self.address_string()} {fmt % args}")

    # --- routes ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send_html()
        elif path == "/api/status":
            self._send_json(corpus_state())
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        try:
            if path == "/api/ask":
                data = self._read_json()
                question = (data.get("question") or "").strip()
                if not question:
                    return self._send_json({"error": "Empty question."}, 400)
                k = int(data.get("k") or config.TOP_K)
                result = do_ask(question, k, (data.get("source") or "").strip())
                status = 400 if "error" in result else 200
                return self._send_json(result, status)

            if path == "/api/index":
                if not _index_lock.acquire(blocking=False):
                    return self._send_json({"error": "An index run is already in progress."}, 409)
                try:
                    _index_status.update(state="starting", message="Starting...", chunks=None)
                    threading.Thread(target=_run_index, daemon=True).start()
                finally:
                    # Released immediately: the guard is against double-submit,
                    # not against concurrent status reads.
                    threading.Timer(0.01, _index_lock.release).start()
                return self._send_json({"message": "Indexing started. Poll /api/status."})

            if path == "/api/upload":
                return self._handle_upload()

            return self._send_json({"error": "not found"}, 404)

        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_DELETE(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path != "/api/doc":
            return self._send_json({"error": "not found"}, 404)
        name = safe_filename((self._read_json().get("name") or ""))
        target = config.DATA_DIR / name
        if not target.exists():
            return self._send_json({"error": f"{name} not found"}, 404)
        target.unlink()
        _index_status.update(state="idle", message=f"{name} deleted. Re-run the indexer.", chunks=None)
        return self._send_json({"message": f"{name} deleted."})

    # --- multipart upload ------------------------------------------------

    def _handle_upload(self) -> None:
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            return self._send_json({"error": "Expected multipart/form-data."}, 400)

        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD_BYTES * 2:
            return self._send_json({"error": "Request too large."}, 413)

        raw = self.rfile.read(length)
        results = []
        for filename, payload in parse_multipart(raw, boundary=ctype.split("boundary=")[-1].encode()):
            if not filename:
                continue
            ok, message = do_upload(filename, payload)
            results.append({"ok": ok, "message": message})

        if not results:
            return self._send_json({"error": "No file found in the upload."}, 400)
        return self._send_json({"results": results, "state": corpus_state()})

    # --- avoid default logging noise -------------------------------------

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            pass


def parse_multipart(raw: bytes, boundary: bytes):
    """Yield (filename, file_bytes) pairs from a multipart/form-data body.

    Hand-rolled because `cgi.FieldStorage` was removed in Python 3.13, and
    because the `email` parser is awkward for large binaries.
    """
    delimiter = b"--" + boundary
    for part in raw.split(delimiter):
        part = part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        head, _, body = part.partition(b"\r\n\r\n")
        if not _:
            continue
        headers = head.decode("utf-8", "replace")
        if "filename=" not in headers:
            continue
        raw_name = re.search(r'filename="([^"]*)"', headers)
        if not raw_name:
            continue
        yield raw_name.group(1), body


def lan_addresses() -> list[str]:
    found: set[str] = set()
    try:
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
    found.discard("127.0.1.1")
    found.discard("127.0.0.1")
    return sorted(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    problems = config.check_env()
    if problems:
        print("Configuration problems:")
        for problem in problems:
            print(f"  - {problem}")
        print("\nUploading and indexing will fail until these are fixed.\n")

    print("Document RAG")
    print(f"  corpus : {config.DATA_DIR}")
    print(f"  index  : {config.STORAGE_DIR}")
    if args.host == "0.0.0.0":
        print("\n  Listening on all interfaces (anyone on the LAN can upload and spend API credit):")
        for address in lan_addresses():
            print(f"    http://{address}:{args.port}")
        print(f"    http://127.0.0.1:{args.port}")
    else:
        print(f"\n  http://127.0.0.1:{args.port}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

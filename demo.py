"""Demonstration mode.

Run this in front of an examiner:

    python demo.py            # cached answers instant, no API, no cost
    python demo.py --live     # fresh answers from the API (~3-4s each)
    python demo.py --live --record

Why the cache matters: a demo depends on wifi, a paid API and a third-party
gateway. If any of those hiccups while someone is watching, the project looks
broken. `--record` captures a run, and every later run replays it, so the
demonstration itself is deterministic and cannot fail.

Answers are also shown alongside the exact chunks they were written from,
which is the strongest possible evidence that the system is grounded rather
than guessing.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import config

CACHE_DIR = Path(__file__).parent / "cache"

# Modes:
#   replay  - read `recorded_*.json`, never touches the network
#   record  - call the API, write `recorded_*.json` for future replays
#   live    - call the API, write `live_*.json`, nothing persisted for reuse
REPLAY, RECORD, LIVE = "replay", "record", "live"

# Chosen to show four different behaviours: a plain lookup, a composite
# question, an unanswerable one (refusal), and a scoped one.
SCRIPT: list[dict[str, str]] = [
    {
        "note": "A straightforward lookup with a page citation.",
        "question": "How many days of annual leave do permanent employees get?",
    },
    {
        "note": "Two facts from different sections - shows it retrieves, not memorises.",
        "question": "How much maternity leave am I entitled to, and how much is paid?",
    },
    {
        "note": "Nothing in the documents covers this. It should refuse, not invent.",
        "question": "What is the tuition reimbursement limit for a master's degree?",
    },
    {
        "note": "A prohibition. Watch whether the answer includes what is NOT allowed.",
        "question": "Do I need approval before booking a flight?",
    },
]


def cache_path(question: str, mode: str) -> Path:
    stem = "".join(c if c.isalnum() else "_" for c in question)[:60]
    tag = "live" if mode == LIVE else "recorded"
    return CACHE_DIR / f"{tag}_{stem}.json"


def run_one(question: str, mode: str) -> dict:
    path = cache_path(question, mode)

    if mode == REPLAY:
        if not path.exists():
            raise FileNotFoundError(
                f"No recorded answer for: {question}\n"
                f"Record the demos first:  python demo.py --record"
            )
        return json.loads(path.read_text())

    from chain import DocumentAssistant

    response = DocumentAssistant().ask(question)
    payload = {
        "question": question,
        "answer": response.answer,
        "sources": response.sources,
        "chunks": [
            {
                "source": doc.metadata.get("source", "?"),
                "page": doc.metadata.get("page", "?"),
                "text": doc.page_content.strip(),
            }
            for doc in response.chunks
        ],
        "recorded_at": datetime.now().isoformat(),
        "model": __import__("os").getenv("AICREDITS_MODEL"),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return payload


def display(index: int, step: dict, payload: dict) -> None:
    print("=" * 72)
    print(f"  DEMO {index}   {step['note']}")
    print("=" * 72)
    print(f"\n  Q: {payload['question']}\n")
    for block in payload["answer"].strip().splitlines():
        print(f"     {block}")
    print(f"\n  Sources: {', '.join(payload['sources']) or '(none)'}")
    print("\n  Retrieved context (what the model was actually given):")
    for i, chunk in enumerate(payload["chunks"], start=1):
        preview = " ".join(chunk["text"].split())[:150]
        print(f"     [{i}] {chunk['source']} p.{chunk['page']}")
        print(f"         {preview}...")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="call the API, no recording")
    parser.add_argument("--record", action="store_true", help="call the API and record for replay")
    parser.add_argument("--all", action="store_true", help="run unattended, no pauses")
    args = parser.parse_args()

    mode = RECORD if args.record else (LIVE if args.live else REPLAY)

    if mode == REPLAY:
        missing = [s for s in SCRIPT if not cache_path(s["question"], REPLAY).exists()]
        if missing:
            print(f"Cache incomplete - {len(missing)} of {len(SCRIPT)} demos missing.")
            print("Record them first:  python demo.py --record")
            raise SystemExit(1)
        print("Replay mode: recorded answers, instant, no network needed.\n")
    elif mode == RECORD:
        print("Record mode: calling the API and saving answers for future replays.\n")
    else:
        print("Live mode: each answer takes a few seconds and costs a fraction of a rupee.\n")

    for i, step in enumerate(SCRIPT, start=1):
        try:
            payload = run_one(step["question"], mode)
        except Exception as exc:  # noqa: BLE001
            print(f"\n  DEMO {i} FAILED: {type(exc).__name__}: {exc}\n")
            if not args.all:
                raise SystemExit(1) from exc
            continue

        display(i, step, payload)

        if not args.all:
            try:
                input("  Press Enter for the next demo (Ctrl-C to stop)... ")
            except (EOFError, KeyboardInterrupt):
                print()
                return

    print("Demo complete.\n")


if __name__ == "__main__":
    main()

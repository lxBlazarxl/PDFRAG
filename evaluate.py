"""Evaluation harness.

Two layers:

1. Deterministic checks (always run, no LLM judge) — retrieval hit rate, key-fact
   coverage, citation correctness, refusal accuracy. These are cheap, reproducible,
   and the numbers to put in the report.
2. RAGAS metrics (optional, `--ragas`) — faithfulness and answer relevancy. Useful,
   but version-fragile and cost an LLM call per question, so it never blocks a run.

Usage:
    python evaluate.py
    python evaluate.py --ragas --limit 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import config
from chain import DocumentAssistant

EVAL_PATH = Path(__file__).parent / "eval" / "eval_set.jsonl"

_STOPWORDS = {
    "a", "an", "the", "is", "are", "of", "to", "in", "on", "for", "and", "or",
    "do", "does", "i", "you", "my", "we", "it", "that", "this", "be", "can",
    "must", "with", "at", "by", "from", "as", "if", "so", "than", "up", "out",
}


@dataclass
class Case:
    id: str
    question: str
    expected_source: str | None
    key_facts: list[str]
    unanswerable: bool = False


@dataclass
class CaseResult:
    id: str
    question: str
    expected_source: str | None
    retrieved_sources: list[str]
    answer: str
    retrieval_hit: bool
    citation_ok: bool
    fact_coverage: float
    refused: bool
    latency_ms: int
    contexts: list[str] = field(default_factory=list, repr=False)
    missing_facts: list[str] = field(default_factory=list)


# --- helpers ---------------------------------------------------------------

def load_cases(path: Path = EVAL_PATH) -> list[Case]:
    if not path.exists():
        raise FileNotFoundError(f"No eval set at {path}")
    cases = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            cases.append(Case(**json.loads(line)))
    return cases


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def fact_present(fact: str, answer: str) -> bool:
    """Substring match first, then content-token overlap as a fallback.

    Exact substring alone is brittle: a correct answer saying "Multi-factor
    authentication is required" would be scored as a miss for the key fact
    "mandatory".
    """
    fact_norm, answer_norm = normalise(fact), normalise(answer)
    if fact_norm and fact_norm in answer_norm:
        return True

    tokens = [t for t in fact_norm.split() if t not in _STOPWORDS and len(t) > 2]
    if not tokens:
        return False
    hits = sum(1 for t in tokens if t in answer_norm)
    return hits / len(tokens) >= 0.5


def looks_like_refusal(answer: str) -> bool:
    markers = (
        "couldn't find", "could not find", "not found", "no information",
        "does not", "doesn't", "not covered", "unable to", "not specified",
        "no mention", "cannot determine", "don't have",
    )
    return any(marker in answer.lower() for marker in markers)


# --- core evaluation -------------------------------------------------------

def run(limit: int | None = None, verbose: bool = True) -> tuple[list[CaseResult], dict]:
    from time import perf_counter

    cases = load_cases()
    if limit:
        cases = cases[:limit]

    assistant = DocumentAssistant()
    results: list[CaseResult] = []

    for case in cases:
        start = perf_counter()
        response = assistant.ask(case.question)
        elapsed = int((perf_counter() - start) * 1000)

        retrieved = list(response.sources)
        if case.unanswerable:
            retrieval_hit = True  # nothing to retrieve; graded on refusal instead
            citation_ok = True
        else:
            expected = case.expected_source or ""
            retrieval_hit = any(expected in src for src in retrieved)
            # Every cited page must come from the document that should hold the answer.
            citation_ok = bool(retrieved) and all(expected in src for src in retrieved)

        missing = [fact for fact in case.key_facts if not fact_present(fact, response.answer)]
        covered = len(case.key_facts) - len(missing)
        coverage = covered / len(case.key_facts) if case.key_facts else 1.0
        refused = looks_like_refusal(response.answer)

        result = CaseResult(
            id=case.id,
            question=case.question,
            expected_source=case.expected_source,
            retrieved_sources=retrieved,
            answer=response.answer,
            retrieval_hit=retrieval_hit,
            citation_ok=citation_ok,
            fact_coverage=round(coverage, 3),
            refused=refused,
            latency_ms=elapsed,
            contexts=[doc.page_content for doc in response.chunks],
            missing_facts=missing,
        )
        results.append(result)

        if verbose:
            mark = "ok  " if (retrieval_hit and citation_ok and coverage >= 0.999) else "MISS"
            print(f"  [{mark}] {case.id}  hit={retrieval_hit} cite={citation_ok} "
                  f"facts={coverage:.0%} {elapsed}ms")

    answerable = [r for r in results if r.expected_source]
    unanswerable = [r for r in results if not r.expected_source]

    summary = {
        "n": len(results),
        "retrieval_hit_rate": round(
            sum(r.retrieval_hit for r in answerable) / len(answerable), 3
        ) if answerable else 0.0,
        "citation_accuracy": round(
            sum(r.citation_ok for r in answerable) / len(answerable), 3
        ) if answerable else 0.0,
        "fact_coverage": round(
            sum(r.fact_coverage for r in answerable) / len(answerable), 3
        ) if answerable else 0.0,
        "refusal_accuracy": round(
            sum(r.refused for r in unanswerable) / len(unanswerable), 3
        ) if unanswerable else 0.0,
        "mean_latency_ms": int(sum(r.latency_ms for r in results) / len(results)) if results else 0,
    }
    return results, summary


def run_ragas(results: list[CaseResult]) -> dict:
    """Optional LLM-judged metrics. Never fatal - a failure here is informative."""
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError as exc:
        return {"error": f"ragas not installed ({exc})"}

    cases = {c.id: c for c in load_cases()}
    samples = [
        {
            "user_input": r.question,
            "response": r.answer,
            "contexts": r.contexts,
            "reference": " ".join(cases[r.id].key_facts),
        }
        for r in results
    ]

    try:
        scored = ragas_evaluate(
            dataset=Dataset.from_list(samples),
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=LangchainLLMWrapper(config.get_llm(temperature=0.0)),
            embeddings=LangchainEmbeddingsWrapper(config.get_embeddings()),
        )
        return {k: round(float(v), 3) for k, v in scored.items() if isinstance(v, (int, float))}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"ragas run failed ({type(exc).__name__}: {exc})"}


# --- reporting -------------------------------------------------------------

def write_report(results: list[CaseResult], summary: dict, extra: dict | None) -> Path:
    out = Path(__file__).parent / "eval" / "RESULTS.md"
    lines = [
        f"# Evaluation results ({date.today().isoformat()})",
        "",
        "Generated by `python evaluate.py`. Do not edit by hand.",
        "",
        "## Deterministic metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Questions | {summary['n']} |",
        f"| Retrieval hit rate | {summary['retrieval_hit_rate']:.1%} |",
        f"| Citation accuracy | {summary['citation_accuracy']:.1%} |",
        f"| Key-fact coverage | {summary['fact_coverage']:.1%} |",
        f"| Refusal accuracy (unanswerable) | {summary['refusal_accuracy']:.1%} |",
        f"| Mean latency | {summary['mean_latency_ms']} ms |",
        "",
        f"Config: chunk={config.CHUNK_SIZE} overlap={config.CHUNK_OVERLAP} top_k={config.TOP_K}",
        "",
    ]

    if extra:
        lines += ["## RAGAS metrics", "", "| Metric | Value |", "|---|---|"]
        for key, value in extra.items():
            lines.append(f"| {key} | {value} |")
        lines.append("")

    failures = [r for r in results if not (r.retrieval_hit and r.citation_ok)]
    lines += ["## Citation failures", ""]
    if failures:
        lines += ["| id | question | expected | cited |", "|---|---|---|---|"]
        for r in failures:
            lines.append(
                f"| {r.id} | {r.question} | {r.expected_source or '-'} | "
                f"{', '.join(r.retrieved_sources) or '-'} |"
            )
    else:
        lines.append("None - every answerable question cited only its own source document.")
    lines.append("")

    partial = [r for r in results if r.missing_facts]
    lines += ["## Incomplete answers", ""]
    if partial:
        lines += [
            "Facts the answer did not contain. Each row is either a retrieval miss "
            "(the fact was never in the retrieved chunks) or a generation miss "
            "(the fact was in context but not used).",
            "",
            "| id | missing fact | fact was in context? |",
            "|---|---|---|",
        ]
        for r in partial:
            haystack = " ".join(r.contexts).lower()
            for fact in r.missing_facts:
                in_context = fact.lower() in haystack
                lines.append(
                    f"| {r.id} | {fact} | {'yes - generation miss' if in_context else 'no - retrieval miss'} |"
                )
    else:
        lines.append("None - every answer contained all its expected key facts.")
    lines.append("")

    if partial:
        lines += ["### What was actually said", ""]
        for r in partial:
            lines.append(f"**{r.id}** — {r.question}")
            lines.append("")
            lines.append(f"> {' '.join(r.answer.split())}")
            lines.append("")

    out.write_text("\n".join(lines))
    return out


def save_snapshot(results: list[CaseResult], summary: dict, extra: dict | None) -> Path:
    """Machine-readable copy, so runs can be compared later."""
    out_dir = Path(__file__).parent / "eval" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}.json"
    payload = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "llm_model": os.getenv("AICREDITS_MODEL"),
            "embed_model": os.getenv("AICREDITS_EMBED_MODEL"),
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "top_k": config.TOP_K,
        },
        "summary": summary,
        "ragas": extra,
        "cases": [
            {
                "id": r.id,
                "retrieval_hit": r.retrieval_hit,
                "citation_ok": r.citation_ok,
                "fact_coverage": r.fact_coverage,
                "refused": r.refused,
                "latency_ms": r.latency_ms,
                "missing_facts": r.missing_facts,
            }
            for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def previous_summary() -> tuple[dict, Path] | None:
    run_dir = Path(__file__).parent / "eval" / "runs"
    snapshots = sorted(run_dir.glob("*.json")) if run_dir.exists() else []
    # The current run's snapshot is written after this, so the newest existing
    # file is always the previous run.
    if not snapshots:
        return None
    latest = snapshots[-1]
    try:
        return json.loads(latest.read_text()).get("summary", {}), latest
    except (json.JSONDecodeError, OSError):
        return None


def print_delta(summary: dict) -> None:
    prior = previous_summary()
    if not prior:
        return
    old, path = prior
    print(f"\n  change vs {path.name}:")
    for key in ("retrieval_hit_rate", "citation_accuracy", "fact_coverage",
                "refusal_accuracy", "mean_latency_ms"):
        if key not in old:
            continue
        diff = summary[key] - old[key]
        print(f"    {key:<22} {old[key]} -> {summary[key]}  ({diff:+.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ragas", action="store_true", help="also run LLM-judged metrics")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-snapshot", action="store_true")
    args = parser.parse_args()

    problems = config.check_env()
    if problems:
        raise SystemExit("Configuration problems:\n  - " + "\n  - ".join(problems))

    print(f"Evaluating {EVAL_PATH.name} against the current index\n")
    results, summary = run(limit=args.limit, verbose=not args.quiet)

    extra = run_ragas(results) if args.ragas else None

    print("\n" + "=" * 60)
    for key, value in summary.items():
        print(f"  {key:<22} {value}")
    if extra:
        for key, value in extra.items():
            print(f"  {key:<22} {value}")
    print("=" * 60)

    print_delta(summary)
    path = write_report(results, summary, extra)
    print(f"\nReport written to {path}")

    if not args.no_snapshot:
        print(f"Snapshot written to {save_snapshot(results, summary, extra)}")


if __name__ == "__main__":
    main()

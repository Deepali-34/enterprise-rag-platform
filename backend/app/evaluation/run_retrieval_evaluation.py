import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from langchain_core.documents import Document

from app.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

DEFAULT_K = 3
DEFAULT_BENCHMARK = Path(__file__).with_name("benchmark.json")
DEFAULT_REPORT_DIR = Path(__file__).with_name("reports")


def source_identifier(document: Document) -> str:
    """Return a stable source filename for a retrieved document."""
    metadata = document.metadata or {}
    source = metadata.get("source") or metadata.get("filename")

    if not source:
        raise ValueError(
            "A retrieved document has no source or filename metadata. "
            "Evaluation requires source metadata."
        )

    return Path(str(source).replace("\\", "/")).name


def unique_sources(documents: Iterable[Document]) -> list[str]:
    """Return unique source filenames in retrieval ranking order."""
    sources = []
    seen = set()

    for document in documents:
        source = source_identifier(document)

        if source not in seen:
            seen.add(source)
            sources.append(source)

    return sources


def evaluate_benchmark(
    benchmark: dict,
    retriever: Callable[[str], list[Document]],
    k: int = DEFAULT_K,
) -> dict:
    """Evaluate a retrieval function against manually verified source labels."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")

    queries = benchmark.get("queries")

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "Benchmark contains no queries. Add queries and verified "
            "'relevant_sources' to benchmark.json."
        )

    results = []

    for index, item in enumerate(queries, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Benchmark query {index} must be an object.")

        question = item.get("query")
        relevant_sources = item.get("relevant_sources")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Benchmark query {index} has an empty query.")

        if (
            not isinstance(relevant_sources, list)
            or not relevant_sources
            or not all(
                isinstance(source, str) and source.strip()
                for source in relevant_sources
            )
        ):
            raise ValueError(
                f"Query {index} must contain at least one manually verified "
                "'relevant_sources' filename."
            )

        relevant = list(dict.fromkeys(
            Path(source.replace("\\", "/")).name
            for source in relevant_sources
        ))

        started = time.perf_counter()
        documents = retriever(question)
        latency_ms = (time.perf_counter() - started) * 1000

        if documents is None:
            raise ValueError(
                f"Retriever returned None for benchmark query {index}."
            )

        retrieved = unique_sources(documents)
        retrieved_at_k = retrieved[:k]

        results.append({
            "query": question,
            "relevant_sources": relevant,
            "retrieved_sources": retrieved,
            "retrieved_sources_at_k": retrieved_at_k,
            "precision_at_k": precision_at_k(retrieved, relevant, k),
            "recall_at_k": recall_at_k(retrieved, relevant, k),
            "reciprocal_rank": reciprocal_rank(retrieved, relevant),
            "latency_ms": round(latency_ms, 3),
        })

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "k": k,
        "query_count": len(results),
        "metrics": {
            "mean_precision_at_k": statistics.mean(
                item["precision_at_k"] for item in results
            ),
            "mean_recall_at_k": statistics.mean(
                item["recall_at_k"] for item in results
            ),
            "mean_reciprocal_rank": statistics.mean(
                item["reciprocal_rank"] for item in results
            ),
            "average_latency_ms": statistics.mean(
                item["latency_ms"] for item in results
            ),
            "total_latency_ms": sum(
                item["latency_ms"] for item in results
            ),
        },
        "results": results,
    }


def load_benchmark(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        benchmark = json.load(file)

    if not isinstance(benchmark, dict):
        raise ValueError("Benchmark JSON must contain an object.")

    return benchmark


def run_evaluation(
    benchmark_path: Path = DEFAULT_BENCHMARK,
    output_path: Path | None = None,
    retriever: Callable[[str], list[Document]] | None = None,
    k: int = DEFAULT_K,
) -> dict:
    benchmark = load_benchmark(Path(benchmark_path))

    if retriever is None:
        # Import only when running a real evaluation.
        from app.retriever.retriever import search_documents
        retriever = search_documents

    report = evaluate_benchmark(
        benchmark=benchmark,
        retriever=retriever,
        k=k,
    )

    if output_path is None:
        DEFAULT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = DEFAULT_REPORT_DIR / f"retrieval_evaluation_{timestamp}.json"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== RETRIEVAL EVALUATION ==========")
    print(f"Queries evaluated : {report['query_count']}")
    print(f"Precision@{k}       : {report['metrics']['mean_precision_at_k']:.4f}")
    print(f"Recall@{k}          : {report['metrics']['mean_recall_at_k']:.4f}")
    print(f"MRR               : {report['metrics']['mean_reciprocal_rank']:.4f}")
    print(f"Average latency   : {report['metrics']['average_latency_ms']:.3f} ms")
    print(f"Total latency     : {report['metrics']['total_latency_ms']:.3f} ms")
    print(f"JSON report       : {output_path.resolve()}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the Enterprise RAG retrieval pipeline."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help="Path to benchmark JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON report path.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help="Ranking cutoff. Defaults to 3.",
    )
    args = parser.parse_args()

    run_evaluation(
        benchmark_path=args.benchmark,
        output_path=args.output,
        k=args.k,
    )


if __name__ == "__main__":
    main()

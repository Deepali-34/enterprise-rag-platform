import json

import pytest
from langchain_core.documents import Document

from app.evaluation.run_retrieval_evaluation import (
    evaluate_benchmark,
    run_evaluation,
    source_identifier,
    unique_sources,
)


def make_doc(source, content="Test document"):
    return Document(
        page_content=content,
        metadata={"source": source},
    )


def test_source_identifier_returns_filename():
    document = make_doc("folder/subfolder/guide.pdf")
    assert source_identifier(document) == "guide.pdf"


def test_unique_sources_preserves_order_and_removes_duplicate_chunks():
    documents = [
        make_doc("folder/guide.pdf", "Chunk one"),
        make_doc("folder/guide.pdf", "Chunk two"),
        make_doc("folder/policy.pdf"),
    ]

    assert unique_sources(documents) == ["guide.pdf", "policy.pdf"]


def test_evaluate_benchmark_calculates_metrics():
    benchmark = {
        "queries": [
            {
                "query": "What is RAG?",
                "relevant_sources": ["guide.pdf", "policy.pdf"],
            }
        ]
    }

    documents = [
        make_doc("guide.pdf"),
        make_doc("irrelevant.pdf"),
        make_doc("policy.pdf"),
    ]

    report = evaluate_benchmark(
        benchmark,
        retriever=lambda question: documents,
        k=3,
    )

    result = report["results"][0]

    assert report["query_count"] == 1
    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == pytest.approx(1.0)
    assert result["reciprocal_rank"] == pytest.approx(1.0)
    assert result["retrieved_sources_at_k"] == [
        "guide.pdf",
        "irrelevant.pdf",
        "policy.pdf",
    ]
    assert result["latency_ms"] >= 0


def test_evaluate_benchmark_counts_a_source_only_once():
    benchmark = {
        "queries": [
            {
                "query": "Explain RAG",
                "relevant_sources": ["guide.pdf"],
            }
        ]
    }

    documents = [
        make_doc("guide.pdf", "First chunk"),
        make_doc("guide.pdf", "Second chunk"),
        make_doc("other.pdf"),
    ]

    report = evaluate_benchmark(
        benchmark,
        retriever=lambda question: documents,
        k=3,
    )

    assert report["results"][0]["precision_at_k"] == pytest.approx(1 / 3)
    assert report["results"][0]["recall_at_k"] == pytest.approx(1.0)


def test_evaluate_benchmark_rejects_empty_queries():
    with pytest.raises(ValueError, match="no queries"):
        evaluate_benchmark(
            {"queries": []},
            retriever=lambda question: [],
        )


def test_evaluate_benchmark_requires_verified_relevance_labels():
    benchmark = {
        "queries": [
            {
                "query": "Explain RAG",
                "relevant_sources": [],
            }
        ]
    }

    with pytest.raises(ValueError, match="manually verified"):
        evaluate_benchmark(
            benchmark,
            retriever=lambda question: [],
        )


def test_evaluate_benchmark_rejects_documents_without_source():
    benchmark = {
        "queries": [
            {
                "query": "Explain RAG",
                "relevant_sources": ["guide.pdf"],
            }
        ]
    }

    document = Document(page_content="No source metadata")

    with pytest.raises(ValueError, match="no source"):
        evaluate_benchmark(
            benchmark,
            retriever=lambda question: [document],
        )


def test_evaluate_benchmark_rejects_invalid_k():
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_benchmark(
            {"queries": []},
            retriever=lambda question: [],
            k=0,
        )


def test_run_evaluation_writes_json_report(tmp_path):
    benchmark_path = tmp_path / "benchmark.json"
    report_path = tmp_path / "reports" / "report.json"

    benchmark_path.write_text(
        json.dumps({
            "queries": [
                {
                    "query": "Explain RAG",
                    "relevant_sources": ["guide.pdf"],
                }
            ]
        }),
        encoding="utf-8",
    )

    run_evaluation(
        benchmark_path=benchmark_path,
        output_path=report_path,
        retriever=lambda question: [make_doc("guide.pdf")],
    )

    assert report_path.exists()

    saved_report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert saved_report["query_count"] == 1
    assert saved_report["metrics"]["mean_precision_at_k"] == pytest.approx(1 / 3)
    assert saved_report["metrics"]["mean_recall_at_k"] == pytest.approx(1.0)

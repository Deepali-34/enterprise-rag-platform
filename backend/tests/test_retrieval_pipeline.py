import pytest
from langchain_core.documents import Document

from app.retriever import retriever as retrieval_pipeline


def make_doc(content, source="test.pdf", page=1):
    return Document(
        page_content=content,
        metadata={"source": source, "page": page},
    )


def test_search_documents_runs_all_retrieval_stages_in_order(monkeypatch):
    initial_docs = [
        make_doc("Document A"),
        make_doc("Document B"),
        make_doc("Document C"),
        make_doc("Document D"),
        make_doc("Document E"),
    ]
    compressed_docs = initial_docs[:3]
    reranked_docs = [initial_docs[1], initial_docs[0]]

    calls = []

    def fake_multi_query_search(question, k):
        calls.append(("multi_query", question, k))
        return initial_docs

    def fake_compress_documents(
        question, documents, max_documents, min_score
    ):
        calls.append(
            ("compression", question, documents, max_documents, min_score)
        )
        return compressed_docs

    def fake_rerank_documents(question, documents, top_k):
        calls.append(("reranking", question, documents, top_k))
        return reranked_docs

    monkeypatch.setattr(
        retrieval_pipeline, "multi_query_search", fake_multi_query_search
    )
    monkeypatch.setattr(
        retrieval_pipeline, "compress_documents", fake_compress_documents
    )
    monkeypatch.setattr(
        retrieval_pipeline, "rerank_documents", fake_rerank_documents
    )

    result = retrieval_pipeline.search_documents(
        "Explain retrieval augmented generation"
    )

    assert result == reranked_docs
    assert [call[0] for call in calls] == [
        "multi_query",
        "compression",
        "reranking",
    ]

    assert calls[0][1] == "Explain retrieval augmented generation"
    assert calls[0][2] == retrieval_pipeline.INITIAL_TOP_K

    assert calls[1][2] == initial_docs
    assert calls[1][3] == retrieval_pipeline.COMPRESSED_TOP_K
    assert calls[1][4] == retrieval_pipeline.COMPRESSION_MIN_SCORE

    assert calls[2][2] == compressed_docs
    assert calls[2][3] == retrieval_pipeline.FINAL_TOP_K


def test_search_documents_handles_empty_retrieval(monkeypatch):
    calls = []

    monkeypatch.setattr(
        retrieval_pipeline,
        "multi_query_search",
        lambda question, k: [],
    )

    def fake_compression(question, documents, max_documents, min_score):
        calls.append(("compression", documents))
        return []

    def fake_reranking(question, documents, top_k):
        calls.append(("reranking", documents))
        return []

    monkeypatch.setattr(
        retrieval_pipeline, "compress_documents", fake_compression
    )
    monkeypatch.setattr(
        retrieval_pipeline, "rerank_documents", fake_reranking
    )

    result = retrieval_pipeline.search_documents("Explain RAG")

    assert result == []
    assert calls == [
        ("compression", []),
        ("reranking", []),
    ]


def test_search_documents_stops_when_compression_fails(monkeypatch):
    initial_docs = [make_doc("Candidate document")]
    reranker_called = False

    monkeypatch.setattr(
        retrieval_pipeline,
        "multi_query_search",
        lambda question, k: initial_docs,
    )

    def failing_compression(**kwargs):
        raise RuntimeError("Compression failed")

    def fake_reranking(**kwargs):
        nonlocal reranker_called
        reranker_called = True
        return []

    monkeypatch.setattr(
        retrieval_pipeline, "compress_documents", failing_compression
    )
    monkeypatch.setattr(
        retrieval_pipeline, "rerank_documents", fake_reranking
    )

    with pytest.raises(RuntimeError, match="Compression failed"):
        retrieval_pipeline.search_documents("Explain RAG")

    assert reranker_called is False


def test_search_documents_preserves_reranker_output_order(monkeypatch):
    first = make_doc("First document")
    second = make_doc("Second document")
    third = make_doc("Third document")

    expected_order = [third, first, second]

    monkeypatch.setattr(
        retrieval_pipeline,
        "multi_query_search",
        lambda question, k: [first, second, third],
    )
    monkeypatch.setattr(
        retrieval_pipeline,
        "compress_documents",
        lambda **kwargs: [first, second, third],
    )
    monkeypatch.setattr(
        retrieval_pipeline,
        "rerank_documents",
        lambda **kwargs: expected_order,
    )

    result = retrieval_pipeline.search_documents("Explain RAG")

    assert result == expected_order
    assert [doc.page_content for doc in result] == [
        "Third document",
        "First document",
        "Second document",
    ]

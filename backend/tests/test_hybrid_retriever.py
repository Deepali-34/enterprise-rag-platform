import pytest

from langchain_core.documents import Document

from app.retriever.hybrid_retriever import reciprocal_rank_fusion


def make_document(content, source="test.pdf", page=0):
    return Document(
        page_content=content,
        metadata={"source": source, "page": page},
    )


def test_rrf_prefers_dense_rank_one_over_bm25_rank_one():
    dense_document = make_document("Dense result")
    bm25_document = make_document("BM25 result")

    results = reciprocal_rank_fusion(
        dense_documents=[dense_document],
        bm25_documents=[bm25_document],
        k=5,
    )

    assert results[0].page_content == "Dense result"
    assert results[1].page_content == "BM25 result"


def test_rrf_combines_scores_for_duplicate_documents():
    dense_document = make_document("Shared result")
    bm25_document = make_document("Shared result")

    results = reciprocal_rank_fusion(
        dense_documents=[dense_document],
        bm25_documents=[bm25_document],
        k=5,
    )

    assert len(results) == 1
    assert results[0].page_content == "Shared result"
    assert results[0].metadata["hybrid_score"] == pytest.approx(
        round(0.7 / 61 + 0.3 / 61, 6)
    )


def test_rrf_handles_empty_rankings():
    results = reciprocal_rank_fusion(
        dense_documents=[],
        bm25_documents=[],
        k=5,
    )

    assert results == []


def test_rrf_handles_one_empty_ranking():
    document = make_document("Only dense result")

    results = reciprocal_rank_fusion(
        dense_documents=[document],
        bm25_documents=[],
        k=5,
    )

    assert len(results) == 1
    assert results[0].page_content == "Only dense result"


def test_rrf_respects_top_k_limit():
    dense_documents = [
        make_document("Document A"),
        make_document("Document B"),
        make_document("Document C"),
    ]

    results = reciprocal_rank_fusion(
        dense_documents=dense_documents,
        bm25_documents=[],
        k=2,
    )

    assert len(results) == 2
    assert [doc.page_content for doc in results] == [
        "Document A",
        "Document B",
    ]

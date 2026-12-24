
import math
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app.reranker import reranker


def make_document(content, metadata=None):
    return Document(
        page_content=content,
        metadata=metadata or {},
    )


def test_rerank_documents_handles_empty_input():
    result = reranker.rerank_documents(
        question="What is Python?",
        documents=[],
    )

    assert result == []


def test_rerank_documents_sorts_by_score(monkeypatch):
    documents = [
        make_document("Document A"),
        make_document("Document B"),
        make_document("Document C"),
    ]

    mock_model = Mock()
    mock_model.predict.return_value = [0.2, 0.9, 0.5]

    monkeypatch.setattr(reranker, "reranker_model", mock_model)

    results = reranker.rerank_documents(
        question="What is Python?",
        documents=documents,
        top_k=3,
    )

    assert results[0].page_content == "Document B"
    assert results[1].page_content == "Document C"
    assert results[2].page_content == "Document A"


def test_rerank_documents_limits_top_k(monkeypatch):
    documents = [
        make_document("Document A"),
        make_document("Document B"),
        make_document("Document C"),
    ]

    mock_model = Mock()
    mock_model.predict.return_value = [0.2, 0.9, 0.5]

    monkeypatch.setattr(reranker, "reranker_model", mock_model)

    results = reranker.rerank_documents(
        question="Test question",
        documents=documents,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].page_content == "Document B"


def test_rerank_documents_adds_metadata_scores(monkeypatch):
    documents = [
        make_document("Python programming"),
        make_document("Java programming"),
    ]

    mock_model = Mock()
    mock_model.predict.return_value = [0.95, 0.25]

    monkeypatch.setattr(reranker, "reranker_model", mock_model)

    reranker.rerank_documents(
        question="Programming languages",
        documents=documents,
    )

    assert documents[0].metadata["rerank_score"] == 0.95
    assert documents[1].metadata["rerank_score"] == 0.25


def test_rerank_documents_rejects_empty_question():
    with pytest.raises(ValueError, match="Question"):
        reranker.rerank_documents(
            question=" ",
            documents=[make_document("Python")],
        )


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_rerank_documents_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank_documents(
            question="Python",
            documents=[make_document("Python")],
            top_k=top_k,
        )


def test_rerank_documents_rejects_mismatched_scores(monkeypatch):
    documents = [
        make_document("Document A"),
        make_document("Document B"),
    ]

    mock_model = Mock()
    mock_model.predict.return_value = [0.9]

    monkeypatch.setattr(reranker, "reranker_model", mock_model)

    with pytest.raises(ValueError, match="number of scores"):
        reranker.rerank_documents(
            question="Test",
            documents=documents,
        )


def test_rerank_documents_rejects_non_finite_scores(monkeypatch):
    documents = [make_document("Document A")]

    mock_model = Mock()
    mock_model.predict.return_value = [math.nan]

    monkeypatch.setattr(reranker, "reranker_model", mock_model)

    with pytest.raises(ValueError, match="finite"):
        reranker.rerank_documents(
            question="Test",
            documents=documents,
        )

from fastapi import HTTPException
import pytest

from app.api import main
from app.api.main import QuestionRequest


def test_ask_endpoint_uses_langgraph(monkeypatch):
    received = {}

    def fake_run_rag_graph(question, session_id):
        received["question"] = question
        received["session_id"] = session_id

        return {
            "answer": "Answer generated through LangGraph.",
            "sources": [
                {
                    "filename": "guide.pdf",
                    "page": 1
                }
            ]
        }

    monkeypatch.setattr(
        main,
        "run_rag_graph",
        fake_run_rag_graph
    )

    response = main.ask_question(
        QuestionRequest(
            question="Explain RAG",
            session_id="integration-test"
        )
    )

    assert received["question"] == "Explain RAG"
    assert received["session_id"] == "integration-test"
    assert response.answer == "Answer generated through LangGraph."
    assert len(response.sources) == 1
    assert response.sources[0].filename == "guide.pdf"
    assert response.sources[0].page == 1


def test_ask_endpoint_returns_graph_greeting(monkeypatch):
    def fake_run_rag_graph(question, session_id):
        return {
            "answer": (
                "Hello! I'm your document question-answering assistant. "
                "Ask me something about the documents in the knowledge base."
            ),
            "sources": []
        }

    monkeypatch.setattr(
        main,
        "run_rag_graph",
        fake_run_rag_graph
    )

    response = main.ask_question(
        QuestionRequest(question="hello")
    )

    assert "Hello!" in response.answer
    assert response.sources == []


def test_ask_endpoint_converts_value_error_to_http_400(monkeypatch):
    def fake_run_rag_graph(question, session_id):
        raise ValueError("Question cannot be empty.")

    monkeypatch.setattr(
        main,
        "run_rag_graph",
        fake_run_rag_graph
    )

    with pytest.raises(HTTPException) as error:
        main.ask_question(
            QuestionRequest(question=" ")
        )

    assert error.value.status_code == 400

from types import SimpleNamespace
import pytest

from app.agents.rag_graph import (
    build_rag_graph,
    grade_documents,
    rewrite_question,
    run_rag_graph,
)


def make_document(content, metadata=None):
    return SimpleNamespace(
        page_content=content,
        metadata=metadata or {},
    )


def test_greeting_does_not_trigger_retrieval():
    calls = []
    graph = build_rag_graph(
        retrieve_function=lambda q: calls.append(q) or []
    )

    result = graph.invoke({
        "question": "hello",
        "session_id": "test",
    })

    assert "Hello!" in result["answer"]
    assert result["sources"] == []
    assert calls == []


def test_empty_question_raises_error():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        run_rag_graph("   ")


def test_relevant_documents_are_passed_to_rag():
    document = make_document(
        "LangGraph manages agentic workflows and retrieval."
    )
    received = {}

    def fake_rag(question, session_id, retrieved_documents):
        received["question"] = question
        received["documents"] = retrieved_documents
        return {"answer": "Success", "sources": []}

    graph = build_rag_graph(
        rag_function=fake_rag,
        retrieve_function=lambda q: [document],
    )

    result = graph.invoke({
        "question": "Explain LangGraph retrieval",
        "session_id": "test",
    })

    assert result["answer"] == "Success"
    assert received["documents"] == [document]


def test_irrelevant_documents_trigger_one_retry():
    irrelevant = make_document("The weather is sunny today.")
    relevant = make_document(
        "LangGraph supports stateful agentic retrieval workflows."
    )
    calls = []

    def retriever(question):
        calls.append(question)
        return [irrelevant] if len(calls) == 1 else [relevant]

    graph = build_rag_graph(
        rag_function=lambda **kwargs: {
            "answer": "Success",
            "sources": [],
        },
        retrieve_function=retriever,
        rewrite_function=lambda q: "LangGraph agentic retrieval workflow",
    )

    result = graph.invoke({
        "question": "Explain LangGraph retrieval",
        "session_id": "test",
    })

    assert result["answer"] == "Success"
    assert len(calls) == 2


def test_retry_limit_prevents_infinite_loop():
    calls = []

    def retriever(question):
        calls.append(question)
        return [make_document("Unrelated cooking recipe.")]

    graph = build_rag_graph(
        rag_function=lambda **kwargs: {
            "answer": "No relevant information found.",
            "sources": [],
        },
        retrieve_function=retriever,
        rewrite_function=lambda q: "rewritten query",
    )

    result = graph.invoke({
        "question": "Explain LangGraph retrieval",
        "session_id": "test",
    })

    assert len(calls) == 2
    assert result["answer"] == "No relevant information found."


def test_grade_documents_filters_irrelevant_content():
    documents = [
        make_document("LangGraph is used for agentic workflows."),
        make_document("A recipe for chocolate cake."),
    ]

    result = grade_documents(
        "Explain LangGraph agentic workflows",
        documents,
    )

    assert len(result) == 1


def test_rewrite_question_uses_planned_alternative(monkeypatch):
    monkeypatch.setattr(
        "app.agents.rag_graph.plan_query",
        lambda q: [q, "LangGraph agentic retrieval"],
    )

    assert rewrite_question("Explain LangGraph") == (
        "LangGraph agentic retrieval"
    )


def test_rewrite_question_has_safe_fallback(monkeypatch):
    monkeypatch.setattr(
        "app.agents.rag_graph.plan_query",
        lambda q: [q],
    )

    assert rewrite_question("Explain LangGraph") == (
        "Explain LangGraph key concepts"
    )

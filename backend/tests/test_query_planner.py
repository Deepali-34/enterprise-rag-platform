
from types import SimpleNamespace

import pytest

from app.agents import query_planner


def test_extract_valid_json():
    result = query_planner._extract_json(
        '{"queries": ["RAG architecture"]}'
    )
    assert result["queries"] == ["RAG architecture"]


def test_extract_json_from_markdown():
    result = query_planner._extract_json(
        '```json\n{"queries": ["RAG pipeline"]}\n```'
    )
    assert result["queries"] == ["RAG pipeline"]


def test_invalid_json_raises_error():
    with pytest.raises(ValueError):
        query_planner._extract_json("not valid JSON")


def test_plan_query_returns_alternatives(monkeypatch):
    fake_response = SimpleNamespace(
        content='{"queries": ["RAG architecture", "retrieval pipeline"]}'
    )

    fake_llm = SimpleNamespace(
        invoke=lambda prompt: fake_response
    )

    monkeypatch.setattr(query_planner, "llm", fake_llm)

    result = query_planner.plan_query(
        "What is retrieval augmented generation?"
    )

    assert result == [
        "What is retrieval augmented generation?",
        "RAG architecture",
        "retrieval pipeline"
    ]


def test_plan_query_removes_duplicates(monkeypatch):
    fake_response = SimpleNamespace(
        content='{"queries": ["RAG", "rag", "vector search"]}'
    )

    fake_llm = SimpleNamespace(
        invoke=lambda prompt: fake_response
    )

    monkeypatch.setattr(query_planner, "llm", fake_llm)

    result = query_planner.plan_query("RAG")

    assert result == ["RAG", "vector search"]


def test_plan_query_falls_back_when_gemini_fails(monkeypatch):
    def failing_invoke(prompt):
        raise RuntimeError("Gemini quota exceeded")

    fake_llm = SimpleNamespace(
        invoke=failing_invoke
    )

    monkeypatch.setattr(query_planner, "llm", fake_llm)

    result = query_planner.plan_query("Explain RAG")

    assert result == ["Explain RAG"]


def test_empty_question_raises_error():
    with pytest.raises(ValueError):
        query_planner.plan_query("   ")

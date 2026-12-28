from types import SimpleNamespace

import pytest

from app.agents.multi_agent_graph import build_multi_agent_graph


def doc(text, source="guide.pdf", page=1):
    return SimpleNamespace(page_content=text, metadata={"source": source, "page": page})


def test_four_roles_handoff_and_synthesize():
    calls = []
    relevant = doc("LangGraph supports stateful agent workflows.")

    graph = build_multi_agent_graph(
        planner=lambda q: [q, "LangGraph stateful workflows"],
        researcher=lambda q: calls.append(("researcher", q)) or [relevant],
        critic=lambda q, docs: calls.append(("critic", q)) or docs,
        synthesizer=lambda **kwargs: {
            "answer": "Verified answer",
            "sources": [{"filename": "guide.pdf", "page": 1}],
        },
    )

    result = graph.invoke({"question": "Explain LangGraph", "session_id": "test"})

    assert result["answer"] == "Verified answer"
    assert result["sources"][0]["filename"] == "guide.pdf"
    assert result["handoff"] == "supervisor->user"
    assert any(role == "critic" for role, _ in calls)


def test_supervisor_retries_once_then_synthesizes():
    retrieval_count = []
    graph = build_multi_agent_graph(
        planner=lambda q: [q],
        researcher=lambda q: retrieval_count.append(q) or [doc("unrelated")],
        critic=lambda q, docs: [],
        rewriter=lambda q: "rewritten query",
        synthesizer=lambda **kwargs: {"answer": "No relevant context", "sources": []},
        max_retries=1,
    )

    result = graph.invoke({"question": "Explain LangGraph"})

    assert len(retrieval_count) == 2
    assert retrieval_count[-1] == "rewritten query"
    assert result["retry_count"] == 1
    assert result["answer"] == "No relevant context"


def test_empty_question_is_rejected():
    graph = build_multi_agent_graph(
        planner=lambda q: [q],
        researcher=lambda q: [],
        critic=lambda q, docs: [],
        synthesizer=lambda **kwargs: {"answer": "x", "sources": []},
    )
    with pytest.raises(ValueError, match="Question cannot be empty"):
        graph.invoke({"question": "  "})


def test_invalid_retry_limit_is_rejected():
    with pytest.raises(ValueError):
        build_multi_agent_graph(max_retries=-1)
    with pytest.raises(TypeError):
        build_multi_agent_graph(max_retries=True)

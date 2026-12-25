from types import SimpleNamespace

import pytest

from app.agents.rag_graph import build_rag_graph


def make_irrelevant_document():
    return SimpleNamespace(
        page_content="Unrelated cooking recipe and ingredients.",
        metadata={},
    )


def run_with_retry_limit(max_retries):
    retrieval_calls = []

    def retriever(question):
        retrieval_calls.append(question)
        return [make_irrelevant_document()]

    graph = build_rag_graph(
        rag_function=lambda **kwargs: {
            "answer": "Completed safely.",
            "sources": [],
        },
        retrieve_function=retriever,
        rewrite_function=lambda question: question + " additional concepts",
        max_retries=max_retries,
    )

    result = graph.invoke({
        "question": "Explain LangGraph retrieval",
        "session_id": "day-6-test",
    })

    return result, retrieval_calls


def test_zero_retries_performs_only_initial_retrieval():
    result, calls = run_with_retry_limit(0)

    assert len(calls) == 1
    assert result["retry_count"] == 0
    assert result["answer"] == "Completed safely."


def test_one_retry_performs_two_retrievals():
    result, calls = run_with_retry_limit(1)

    assert len(calls) == 2
    assert result["retry_count"] == 1


def test_two_retries_performs_three_retrievals():
    result, calls = run_with_retry_limit(2)

    assert len(calls) == 3
    assert result["retry_count"] == 2


@pytest.mark.parametrize("invalid_value", [True, False, 1.5, "2", None])
def test_invalid_retry_types_are_rejected(invalid_value):
    with pytest.raises(TypeError, match="non-negative integer"):
        build_rag_graph(max_retries=invalid_value)


def test_negative_retry_count_is_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        build_rag_graph(max_retries=-1)

import pytest

from app.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
)


def test_precision_at_k():
    retrieved = ["A", "B", "C", "D"]
    relevant = {"A", "C"}
    assert precision_at_k(retrieved, relevant, k=4) == 0.5


def test_precision_at_k_with_partial_results():
    retrieved = ["A", "B"]
    relevant = {"A", "C"}
    assert precision_at_k(retrieved, relevant, k=5) == 0.2


def test_precision_at_k_handles_empty_results():
    assert precision_at_k([], {"A", "B"}, k=5) == 0.0


def test_precision_at_k_does_not_count_duplicates_twice():
    retrieved = ["A", "A", "B"]
    relevant = {"A", "B"}
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_recall_at_k():
    retrieved = ["A", "B", "C"]
    relevant = {"A", "C", "D"}
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_recall_at_k_handles_no_relevant_documents():
    assert recall_at_k(["A", "B"], set(), k=2) == 0.0


def test_recall_at_k_handles_empty_results():
    assert recall_at_k([], {"A", "B"}, k=5) == 0.0


def test_reciprocal_rank():
    retrieved = ["A", "B", "C"]
    relevant = {"C"}
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1 / 3)


def test_reciprocal_rank_returns_zero_when_not_found():
    assert reciprocal_rank(["A", "B"], {"C"}) == 0.0


def test_mean_reciprocal_rank():
    retrieved = [
        ["A", "B", "C"],
        ["D", "E", "F"],
        ["G", "H", "I"],
    ]
    relevant = [
        {"B"},
        {"D"},
        {"X"},
    ]
    expected = (1 / 2 + 1 + 0) / 3
    assert mean_reciprocal_rank(retrieved, relevant) == pytest.approx(expected)


def test_mean_reciprocal_rank_handles_empty_queries():
    assert mean_reciprocal_rank([], []) == 0.0


def test_mean_reciprocal_rank_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([["A"]], [])


@pytest.mark.parametrize("k", [0, -1, -5])
def test_metrics_reject_invalid_k(k):
    with pytest.raises(ValueError):
        precision_at_k(["A"], {"A"}, k)

    with pytest.raises(ValueError):
        recall_at_k(["A"], {"A"}, k)

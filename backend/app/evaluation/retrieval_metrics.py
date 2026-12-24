from typing import Hashable, Iterable, Sequence, Set


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")


def precision_at_k(
    retrieved_documents: Sequence[Hashable],
    relevant_documents: Iterable[Hashable],
    k: int = 5,
) -> float:
    """Calculate Precision@K."""
    _validate_k(k)

    relevant: Set[Hashable] = set(relevant_documents)
    retrieved = set(retrieved_documents[:k])

    return len(retrieved.intersection(relevant)) / k


def recall_at_k(
    retrieved_documents: Sequence[Hashable],
    relevant_documents: Iterable[Hashable],
    k: int = 5,
) -> float:
    """Calculate Recall@K."""
    _validate_k(k)

    relevant = set(relevant_documents)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_documents[:k])

    return len(retrieved.intersection(relevant)) / len(relevant)


def reciprocal_rank(
    retrieved_documents: Sequence[Hashable],
    relevant_documents: Iterable[Hashable],
) -> float:
    """Calculate reciprocal rank for one query."""
    relevant = set(relevant_documents)

    for rank, document in enumerate(retrieved_documents, start=1):
        if document in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    retrieved_rankings: Sequence[Sequence[Hashable]],
    relevant_rankings: Sequence[Iterable[Hashable]],
) -> float:
    """Calculate MRR across multiple queries."""
    if len(retrieved_rankings) != len(relevant_rankings):
        raise ValueError(
            "Retrieved rankings and relevant rankings "
            "must have the same length"
        )

    if not retrieved_rankings:
        return 0.0

    scores = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(
            retrieved_rankings,
            relevant_rankings,
        )
    ]

    return sum(scores) / len(scores)

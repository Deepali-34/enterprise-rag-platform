
import math
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from app.embeddings.embedding_generator import model


DEFAULT_MAX_DOCUMENTS = 3
DEFAULT_MIN_SCORE = 0.35


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two vectors."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Embedding vectors must have the same dimensions.")

    values_a = [float(value) for value in vector_a]
    values_b = [float(value) for value in vector_b]

    if not all(math.isfinite(value) for value in values_a + values_b):
        raise ValueError("Embedding vectors must contain finite values.")

    dot_product = sum(a * b for a, b in zip(values_a, values_b))

    magnitude_a = math.sqrt(sum(a * a for a in values_a))
    magnitude_b = math.sqrt(sum(b * b for b in values_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def compress_documents(
    question: str,
    documents: List[Document],
    max_documents: int = DEFAULT_MAX_DOCUMENTS,
    min_score: float = DEFAULT_MIN_SCORE,
):
    """
    Rank retrieved documents using semantic similarity.

    Documents above min_score are retained. If none pass the
    threshold, the highest-scoring documents are retained as fallback.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if isinstance(max_documents, bool) or not isinstance(max_documents, int):
        raise ValueError("max_documents must be a positive integer.")

    if max_documents <= 0:
        raise ValueError("max_documents must be a positive integer.")

    if isinstance(min_score, bool):
        raise ValueError("min_score must be a finite number between -1 and 1.")

    try:
        min_score = float(min_score)
    except (TypeError, ValueError):
        raise ValueError("min_score must be a finite number between -1 and 1.")

    if not math.isfinite(min_score) or not -1.0 <= min_score <= 1.0:
        raise ValueError("min_score must be a finite number between -1 and 1.")

    if not documents:
        return []

    question_embedding = model.encode(question)

    document_texts = [
        document.page_content
        for document in documents
    ]

    document_embeddings = model.encode(document_texts)

    if len(document_embeddings) != len(documents):
        raise ValueError(
            "The embedding model returned an unexpected number of document embeddings."
        )

    scored_documents = []

    for document, document_embedding in zip(
        documents,
        document_embeddings,
    ):
        score = cosine_similarity(
            question_embedding,
            document_embedding,
        )

        if not math.isfinite(score):
            raise ValueError("Document similarity score must be finite.")

        if document.metadata is None:
            document.metadata = {}

        document.metadata["compression_score"] = round(float(score), 4)

        scored_documents.append((document, float(score)))

    scored_documents.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    filtered_documents = [
        (document, score)
        for document, score in scored_documents
        if score >= min_score
    ]

    if not filtered_documents:
        print(
            f"[COMPRESSION] No documents reached minimum score "
            f"{min_score}. Keeping highest-scoring candidates."
        )

        filtered_documents = scored_documents[:max_documents]

    compressed_documents = [
        document
        for document, score in filtered_documents[:max_documents]
    ]

    print(f"[COMPRESSION] Input documents: {len(documents)}")
    print(f"[COMPRESSION] Output documents: {len(compressed_documents)}")

    for index, document in enumerate(compressed_documents, start=1):
        metadata = document.metadata or {}

        filename = metadata.get("filename")

        if not filename:
            filename = Path(
                metadata.get("source", "Unknown")
            ).name

        print(
            f"[COMPRESSION] Document {index}: "
            f"{filename} | "
            f"score={metadata.get('compression_score', 'N/A')}"
        )

    return compressed_documents

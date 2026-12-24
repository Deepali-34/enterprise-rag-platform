
import math
from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K = 3

# Model is loaded only when reranking is requested.
reranker_model = None


def _get_reranker_model():
    """Load the CrossEncoder once, when first required."""
    global reranker_model

    if reranker_model is None:
        print(f"[RERANKER] Loading model: {MODEL_NAME}")
        reranker_model = CrossEncoder(MODEL_NAME)

    return reranker_model


def rerank_documents(
    question: str,
    documents: List[Document],
    top_k: int = DEFAULT_TOP_K,
):
    """
    Re-rank documents using CrossEncoder relevance scores.

    Higher scoring documents are returned first.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not documents:
        return []

    pairs = [
        [question, document.page_content]
        for document in documents
    ]

    scores = _get_reranker_model().predict(pairs)

    if len(scores) != len(documents):
        raise ValueError(
            "The reranker returned an unexpected number of scores."
        )

    scored_documents = []

    for document, score in zip(documents, scores):
        score = float(score)

        if not math.isfinite(score):
            raise ValueError("Reranker scores must be finite numbers.")

        if document.metadata is None:
            document.metadata = {}

        document.metadata["rerank_score"] = round(score, 4)

        scored_documents.append((document, score))

    scored_documents.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        document
        for document, score in scored_documents[:top_k]
    ]


def main():

    print("=" * 70)
    print("Enterprise RAG Platform")
    print("Advanced RAG - Re-ranking")
    print("=" * 70)

    question = input("\nEnter your question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    from app.context_compressor.compressor import compress_documents
    from app.retriever.multi_query_retriever import multi_query_search

    print("\nRunning Multi-Query + Hybrid Retrieval...")

    documents = multi_query_search(
        question=question,
        k=5,
    )

    print(f"Retrieved documents: {len(documents)}")

    print("\nRunning Context Compression...")

    compressed_documents = compress_documents(
        question=question,
        documents=documents,
        max_documents=3,
        min_score=0.35,
    )

    print(f"Documents after compression: {len(compressed_documents)}")

    print("\nRunning Cross-Encoder Re-ranking...")

    reranked_documents = rerank_documents(
        question=question,
        documents=compressed_documents,
        top_k=3,
    )

    print("\n" + "=" * 70)
    print("Final Re-ranked Documents")
    print("=" * 70)

    print(f"Final documents: {len(reranked_documents)}")

    for index, document in enumerate(reranked_documents, start=1):
        metadata = document.metadata or {}

        print(f"\nResult {index}")
        print("-" * 50)

        print(f"Source : {metadata.get('source', 'Unknown')}")
        print(f"Page   : {metadata.get('page', 'Unknown')}")
        print(
            f"Compression Score : "
            f"{metadata.get('compression_score', 0)}"
        )
        print(
            f"Re-rank Score : "
            f"{metadata.get('rerank_score', 0)}"
        )

        print("\nContent:")
        print(document.page_content[:500])


if __name__ == "__main__":
    main()

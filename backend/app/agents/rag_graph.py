
import re
from typing import Any, Callable, Dict, List, TypedDict

from langgraph.graph import StateGraph, START, END

from app.rag.rag_chain import ask_rag, retrieve_planned_documents
from app.agents.query_planner import plan_query


MAX_RETRIES = 1

GREETINGS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
}

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "why", "when", "where", "who", "how",
    "explain", "describe", "tell", "me", "about",
    "for", "to", "of", "in", "on", "and", "or",
    "with", "does", "do", "can", "could", "would",
}


class RAGState(TypedDict, total=False):
    question: str
    original_question: str
    session_id: str
    query_type: str
    documents: List[Any]
    answer: str
    sources: List[Dict[str, Any]]
    retry_count: int
    is_relevant: bool


def validate_input(state: RAGState) -> RAGState:
    question = state.get("question", "")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    session_id = state.get("session_id", "default")

    if not isinstance(session_id, str) or not session_id.strip():
        session_id = "default"

    question = question.strip()

    return {
        "question": question,
        "original_question": question,
        "session_id": session_id.strip(),
        "retry_count": 0,
    }


def classify_query(state: RAGState) -> RAGState:
    """
    Recognize standalone greetings regardless of punctuation,
    capitalization or repeated whitespace.

    Messages containing an actual question remain RAG queries.
    """

    question = state.get("question", "")

    if not isinstance(question, str):
        return {"query_type": "rag"}

    # Remove punctuation and symbols, then normalize whitespace.
    normalized = re.sub(r"[^\w\s]", " ", question.casefold())
    normalized = " ".join(normalized.split())

    normalized_greetings = {
        re.sub(r"[^\w\s]", " ", greeting.casefold()).strip()
        for greeting in GREETINGS
    }

    if normalized in normalized_greetings:
        return {"query_type": "conversation"}

    return {"query_type": "rag"}


def route_query(state: RAGState) -> str:
    return state["query_type"]


def respond_directly(state: RAGState) -> RAGState:
    return {
        "answer": (
            "Hello! I'm your document question-answering assistant. "
            "Ask me something about the documents in the knowledge base."
        ),
        "sources": [],
    }


def grade_documents(
    question: str,
    documents: List[Any],
) -> List[Any]:
    """Filter documents using a lightweight keyword relevance score."""

    question_words = {
        word.lower().strip(".,!?;:()[]{}\"'")
        for word in question.split()
        if word.lower().strip(".,!?;:()[]{}\"'") not in STOP_WORDS
    }

    if not question_words:
        return documents

    relevant_documents = []

    for document in documents:
        metadata = getattr(document, "metadata", {}) or {}
        relevance_score = metadata.get("relevance_score")

        if relevance_score is not None:
            try:
                if float(relevance_score) >= 0.35:
                    relevant_documents.append(document)
                    continue
            except (TypeError, ValueError):
                pass

        content = getattr(document, "page_content", "")

        content_words = {
            word.lower().strip(".,!?;:()[]{}\"'")
            for word in content.split()
        }

        overlap = question_words.intersection(content_words)
        score = len(overlap) / len(question_words)

        if score >= 0.20:
            relevant_documents.append(document)

    return relevant_documents


def rewrite_question(question: str) -> str:
    """Generate an alternative retrieval query with a safe fallback."""

    try:
        planned_queries = plan_query(question)

        if isinstance(planned_queries, list) and len(planned_queries) > 1:
            alternative = planned_queries[1]

            if isinstance(alternative, str) and alternative.strip():
                return alternative.strip()

    except Exception:
        pass

    return f"{question.strip()} key concepts"


def route_after_grading(
    state: RAGState,
    max_retries: int = MAX_RETRIES,
) -> str:
    if state.get("is_relevant", False):
        return "generate"

    if state.get("retry_count", 0) < max_retries:
        return "rewrite"

    return "generate"


def build_rag_graph(
    rag_function: Callable = ask_rag,
    retrieve_function: Callable = retrieve_planned_documents,
    grader_function: Callable = grade_documents,
    rewrite_function: Callable = rewrite_question,
    max_retries: int = MAX_RETRIES,
):
    """Build the LangGraph agentic retrieval workflow."""

    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise TypeError("max_retries must be a non-negative integer.")

    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")

    def retrieve_node(state: RAGState) -> RAGState:
        documents = retrieve_function(state["question"])
        return {"documents": documents or []}

    def grade_node(state: RAGState) -> RAGState:
        relevant_documents = grader_function(
            state["question"],
            state.get("documents", []),
        )

        return {
            "documents": relevant_documents,
            "is_relevant": bool(relevant_documents),
        }

    def rewrite_node(state: RAGState) -> RAGState:
        rewritten_question = rewrite_function(state["question"])

        if (
            not isinstance(rewritten_question, str)
            or not rewritten_question.strip()
        ):
            rewritten_question = f"{state['question']} key concepts"

        return {
            "question": rewritten_question.strip(),
            "retry_count": state.get("retry_count", 0) + 1,
        }

    def generate_node(state: RAGState) -> RAGState:
        result = rag_function(
            question=state["original_question"],
            session_id=state["session_id"],
            retrieved_documents=state.get("documents", []),
        )

        return {
            "answer": result["answer"],
            "sources": result["sources"],
        }

    def route_with_retry_limit(state: RAGState) -> str:
        return route_after_grading(state, max_retries)

    workflow = StateGraph(RAGState)

    workflow.add_node("validate_input", validate_input)
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("respond_directly", respond_directly)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("generate", generate_node)

    workflow.add_edge(START, "validate_input")
    workflow.add_edge("validate_input", "classify_query")

    workflow.add_conditional_edges(
        "classify_query",
        route_query,
        {
            "conversation": "respond_directly",
            "rag": "retrieve",
        },
    )

    workflow.add_edge("respond_directly", END)
    workflow.add_edge("retrieve", "grade")

    workflow.add_conditional_edges(
        "grade",
        route_with_retry_limit,
        {
            "generate": "generate",
            "rewrite": "rewrite",
        },
    )

    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("generate", END)

    return workflow.compile()


rag_graph = build_rag_graph()


def run_rag_graph(
    question: str,
    session_id: str = "default",
) -> RAGState:
    return rag_graph.invoke({
        "question": question,
        "session_id": session_id,
    })

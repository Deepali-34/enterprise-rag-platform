import re
from typing import Any, Callable, Dict, List, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

from app.rag.rag_chain import ask_rag, retrieve_planned_documents
from app.agents.query_planner import plan_query
from app.agents.checkpointing import (
    checkpointer,
    invoke_with_checkpoint_lock,
)


MAX_RETRIES = 1

GREETINGS = {
    "hi", "hello", "hey", "good morning",
    "good afternoon", "good evening",
    "thanks", "thank you",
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
    proposed_answer: str
    sources: List[Dict[str, Any]]
    retry_count: int
    is_relevant: bool
    require_approval: bool
    approval_status: str
    approval_decision: bool


def validate_input(state: RAGState) -> RAGState:
    question = state.get("question", "")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    session_id = state.get("session_id", "default")

    if not isinstance(session_id, str) or not session_id.strip():
        session_id = "default"

    require_approval = state.get("require_approval", False)

    if not isinstance(require_approval, bool):
        raise TypeError("require_approval must be a boolean.")

    question = question.strip()

    return {
        "question": question,
        "original_question": question,
        "session_id": session_id.strip(),
        "retry_count": 0,
        "require_approval": require_approval,
        "approval_status": "not_required",
        "approval_decision": False,
    }


def classify_query(state: RAGState) -> RAGState:
    question = state.get("question", "")

    if not isinstance(question, str):
        return {"query_type": "rag"}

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


def route_after_generation(state: RAGState) -> str:
    if state.get("require_approval", False):
        return "approval"

    return "end"


def build_rag_graph(
    rag_function: Callable = ask_rag,
    retrieve_function: Callable = retrieve_planned_documents,
    grader_function: Callable = grade_documents,
    rewrite_function: Callable = rewrite_question,
    max_retries: int = MAX_RETRIES,
    checkpointer=None,
):
    """Build the RAG graph with optional checkpoint persistence."""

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

        answer = result["answer"]

        return {
            "answer": answer,
            "proposed_answer": answer,
            "sources": result["sources"],
        }

    def human_approval_node(state: RAGState) -> RAGState:
        """Pause execution until a human approves or rejects the answer."""

        decision = interrupt({
            "type": "rag_answer_approval",
            "session_id": state["session_id"],
            "question": state["original_question"],
            "proposed_answer": state.get("proposed_answer", ""),
            "sources": state.get("sources", []),
            "message": "Approve or reject this generated answer.",
        })

        if not isinstance(decision, dict) or not isinstance(
            decision.get("approved"), bool
        ):
            raise ValueError(
                "Approval resume payload must contain a boolean 'approved'."
            )

        approved = decision["approved"]

        if approved:
            return {
                "approval_status": "approved",
                "approval_decision": True,
                "answer": state.get("proposed_answer", ""),
            }

        return {
            "approval_status": "rejected",
            "approval_decision": False,
            "answer": "The generated answer was rejected and was not approved for release.",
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
    workflow.add_node("human_approval", human_approval_node)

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

    workflow.add_conditional_edges(
        "generate",
        route_after_generation,
        {
            "approval": "human_approval",
            "end": END,
        },
    )

    workflow.add_edge("human_approval", END)

    return workflow.compile(checkpointer=checkpointer)


# The production graph uses the persistent SQLite checkpointer.
rag_graph = build_rag_graph(checkpointer=checkpointer)


def _session_config(session_id: str) -> dict:
    if not isinstance(session_id, str) or not session_id.strip():
        session_id = "default"

    return {
        "configurable": {
            "thread_id": session_id.strip(),
        }
    }


def run_rag_graph(
    question: str,
    session_id: str = "default",
    require_approval: bool = False,
) -> RAGState:
    """Run a RAG request using a persistent session checkpoint."""

    if not isinstance(require_approval, bool):
        raise TypeError("require_approval must be a boolean.")

    config = _session_config(session_id)

    return invoke_with_checkpoint_lock(
        rag_graph,
        {
            "question": question,
            "session_id": session_id,
            "require_approval": require_approval,
        },
        config,
    )


def resume_rag_graph(
    session_id: str,
    approved: bool,
) -> RAGState:
    """Resume a paused approval workflow using its saved checkpoint."""

    if not isinstance(approved, bool):
        raise TypeError("approved must be a boolean.")

    config = _session_config(session_id)

    return invoke_with_checkpoint_lock(
        rag_graph,
        Command(resume={"approved": approved}),
        config,
    )

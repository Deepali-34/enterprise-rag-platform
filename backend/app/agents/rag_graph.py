from typing import Any, Callable, Dict, List, TypedDict

from langgraph.graph import StateGraph, START, END
from app.rag.rag_chain import ask_rag


class RAGState(TypedDict, total=False):
    question: str
    session_id: str
    query_type: str
    answer: str
    sources: List[Dict[str, Any]]


GREETINGS = {
    "hi", "hello", "hey", "good morning",
    "good afternoon", "good evening",
    "thanks", "thank you"
}


def validate_input(state: RAGState) -> RAGState:
    question = state.get("question", "")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    session_id = state.get("session_id", "default")

    if not isinstance(session_id, str) or not session_id.strip():
        session_id = "default"

    return {
        "question": question.strip(),
        "session_id": session_id.strip(),
    }


def classify_query(state: RAGState) -> RAGState:
    """Classify simple greetings separately from knowledge questions."""

    normalized = state["question"].strip().lower().rstrip("!. ")

    if normalized in GREETINGS:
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


def build_rag_graph(rag_function: Callable = ask_rag):
    """Build a graph with query classification and conditional routing."""

    def execute_rag(state: RAGState) -> RAGState:
        result = rag_function(
            question=state["question"],
            session_id=state["session_id"],
        )

        return {
            "answer": result["answer"],
            "sources": result["sources"],
        }

    workflow = StateGraph(RAGState)

    workflow.add_node("validate_input", validate_input)
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("execute_rag", execute_rag)
    workflow.add_node("respond_directly", respond_directly)

    workflow.add_edge(START, "validate_input")
    workflow.add_edge("validate_input", "classify_query")

    workflow.add_conditional_edges(
        "classify_query",
        route_query,
        {
            "rag": "execute_rag",
            "conversation": "respond_directly",
        },
    )

    workflow.add_edge("execute_rag", END)
    workflow.add_edge("respond_directly", END)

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

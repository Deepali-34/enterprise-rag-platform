from typing import Any, Callable, Dict, List, TypedDict

from langgraph.graph import StateGraph, START, END

from app.rag.rag_chain import ask_rag


class RAGState(TypedDict, total=False):
    question: str
    session_id: str
    answer: str
    sources: List[Dict[str, Any]]


def validate_input(state: RAGState) -> RAGState:
    """Validate and normalize the incoming question."""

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


def build_rag_graph(
    rag_function: Callable = ask_rag,
):
    """Build a LangGraph workflow around the existing RAG pipeline."""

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
    workflow.add_node("execute_rag", execute_rag)

    workflow.add_edge(START, "validate_input")
    workflow.add_edge("validate_input", "execute_rag")
    workflow.add_edge("execute_rag", END)

    return workflow.compile()


rag_graph = build_rag_graph()


def run_rag_graph(
    question: str,
    session_id: str = "default",
) -> RAGState:
    """Execute the compiled Agentic RAG graph."""

    return rag_graph.invoke({
        "question": question,
        "session_id": session_id,
    })

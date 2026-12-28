"""Explicit Planner/Researcher/Critic/Supervisor multi-agent RAG workflow.

This graph is additive: the existing production RAG graph and API remain
unchanged until this workflow is verified and intentionally integrated.
"""
from __future__ import annotations

from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.query_planner import plan_query
from app.agents.rag_graph import grade_documents, rewrite_question
from app.rag.rag_chain import ask_rag, retrieve_planned_documents


class MultiAgentState(TypedDict, total=False):
    question: str
    session_id: str
    planned_queries: list[str]
    documents: list[Any]
    relevant_documents: list[Any]
    critique_passed: bool
    retry_count: int
    max_retries: int
    answer: str
    sources: list[dict[str, Any]]
    handoff: str


def _unique_documents(documents: list[Any]) -> list[Any]:
    """Deduplicate retrieved chunks without losing source metadata."""
    unique: list[Any] = []
    seen: set[tuple[str, str, str]] = set()
    for document in documents:
        metadata = getattr(document, "metadata", {}) or {}
        key = (
            str(metadata.get("source", "")),
            str(metadata.get("page", "")),
            str(getattr(document, "page_content", "")),
        )
        if key not in seen:
            seen.add(key)
            unique.append(document)
    return unique


def build_multi_agent_graph(
    planner: Callable[[str], list[str]] = plan_query,
    researcher: Callable[[str], list[Any]] = retrieve_planned_documents,
    critic: Callable[[str, list[Any]], list[Any]] = grade_documents,
    rewriter: Callable[[str], str] = rewrite_question,
    synthesizer: Callable[..., dict[str, Any]] = ask_rag,
    max_retries: int = 1,
):
    """Build a bounded four-role workflow with explicit state handoffs."""
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise TypeError("max_retries must be a non-negative integer.")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")

    def planner_node(state: MultiAgentState) -> dict[str, Any]:
        question = state.get("question", "")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")
        planned = planner(question.strip())
        queries = [question.strip()]
        if isinstance(planned, list):
            for item in planned:
                if isinstance(item, str) and item.strip():
                    if item.strip().casefold() not in {q.casefold() for q in queries}:
                        queries.append(item.strip())
        return {"planned_queries": queries[:3], "retry_count": 0,
                "handoff": "planner->researcher"}

    def researcher_node(state: MultiAgentState) -> dict[str, Any]:
        found: list[Any] = []
        for query in state.get("planned_queries", [state["question"]]):
            found.extend(researcher(query) or [])
        return {"documents": _unique_documents(found),
                "handoff": "researcher->critic"}

    def critic_node(state: MultiAgentState) -> dict[str, Any]:
        relevant = critic(state["question"], state.get("documents", []))
        return {"relevant_documents": relevant,
                "critique_passed": bool(relevant),
                "handoff": "critic->supervisor"}

    def supervisor_route(state: MultiAgentState) -> str:
        if state.get("critique_passed"):
            return "synthesize"
        if state.get("retry_count", 0) < max_retries:
            return "replan"
        return "synthesize"

    def replan_node(state: MultiAgentState) -> dict[str, Any]:
        rewritten = rewriter(state["question"])
        if not isinstance(rewritten, str) or not rewritten.strip():
            rewritten = state["question"] + " key concepts"
        return {
            "planned_queries": [rewritten.strip()],
            "retry_count": state.get("retry_count", 0) + 1,
            "handoff": "supervisor->researcher",
        }

    def synthesize_node(state: MultiAgentState) -> dict[str, Any]:
        result = synthesizer(
            question=state["question"],
            session_id=state.get("session_id", "default"),
            retrieved_documents=state.get("relevant_documents", []),
        )
        return {
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "handoff": "supervisor->user",
        }

    graph = StateGraph(MultiAgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("critic", critic_node)
    graph.add_node("replan", replan_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "critic")
    graph.add_conditional_edges(
        "critic", supervisor_route,
        {"synthesize": "synthesize", "replan": "replan"},
    )
    graph.add_edge("replan", "researcher")
    graph.add_edge("synthesize", END)
    return graph.compile()


def run_multi_agent_rag(question: str, session_id: str = "default") -> MultiAgentState:
    """Run the four-role graph for one question."""
    return build_multi_agent_graph().invoke(
        {"question": question, "session_id": session_id}
    )

import pytest
from types import SimpleNamespace

from langchain_core.documents import Document

from app.rag import rag_chain


def make_doc(source, content, page=1):
    return Document(
        page_content=content,
        metadata={"source": source, "page": page}
    )


def test_build_context():
    documents = [
        make_doc("file1.pdf", "First document content"),
        make_doc("file2.pdf", "Second document content")
    ]

    context = rag_chain.build_context(documents)

    assert "First document content" in context
    assert "Second document content" in context
    assert "file1.pdf" in context
    assert "file2.pdf" in context
    assert "SOURCE 1" in context
    assert "SOURCE 2" in context


def test_retrieve_planned_documents(monkeypatch):
    queries = [
        "What is RAG?",
        "How does retrieval augmented generation work?"
    ]

    documents_one = [make_doc("file1.pdf", "First document content")]
    documents_two = [make_doc("file2.pdf", "Second document content")]

    monkeypatch.setattr(rag_chain, "plan_query", lambda question: queries)

    def fake_search(query):
        if query == queries[0]:
            return documents_one
        if query == queries[1]:
            return documents_two
        return []

    monkeypatch.setattr(rag_chain, "search_documents", fake_search)

    results = rag_chain.retrieve_planned_documents("What is RAG?")

    assert len(results) == 2
    assert results[0].page_content == "First document content"
    assert results[1].page_content == "Second document content"


def test_ask_rag_returns_fallback_when_no_documents(monkeypatch):
    monkeypatch.setattr(
        rag_chain,
        "retrieve_planned_documents",
        lambda question: []
    )

    result = rag_chain.ask_rag("Explain RAG")

    assert isinstance(result, dict)
    assert result["answer"] == (
        "I could not find that information in the provided documents."
    )
    assert result["sources"] == []


def test_ask_rag_generates_answer(monkeypatch):
    documents = [
        make_doc(
            "guide.pdf",
            "RAG combines retrieval and generation.",
            page=1
        )
    ]

    monkeypatch.setattr(
        rag_chain,
        "retrieve_planned_documents",
        lambda question: documents
    )

    fake_response = SimpleNamespace(
        text="RAG combines retrieval with language generation."
    )

    fake_llm = SimpleNamespace(invoke=lambda prompt: fake_response)

    monkeypatch.setattr(rag_chain, "llm", fake_llm)

    result = rag_chain.ask_rag("  What is RAG?  ")

    assert isinstance(result, dict)
    assert result["answer"] == (
        "RAG combines retrieval with language generation."
    )
    assert len(result["sources"]) == 1
    assert result["sources"][0]["filename"] == "guide.pdf"


def test_ask_rag_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_chain.ask_rag("   ")


def test_ask_rag_uses_graph_documents_without_retrieving_again(monkeypatch):
    documents = [
        make_doc(
            "graph-result.pdf",
            "LangGraph coordinates retrieval and answer generation.",
            page=3
        )
    ]

    def unexpected_retrieval(question):
        raise AssertionError(
            "Retrieval should not run when graph documents are provided."
        )

    monkeypatch.setattr(
        rag_chain,
        "retrieve_planned_documents",
        unexpected_retrieval
    )

    fake_response = SimpleNamespace(
        text="LangGraph coordinates retrieval and answer generation."
    )

    monkeypatch.setattr(
        rag_chain,
        "llm",
        SimpleNamespace(invoke=lambda prompt: fake_response)
    )

    result = rag_chain.ask_rag(
        question="Explain LangGraph",
        session_id="graph-test",
        retrieved_documents=documents
    )

    assert result["answer"] == (
        "LangGraph coordinates retrieval and answer generation."
    )
    assert result["sources"] == [
        {
            "filename": "graph-result.pdf",
            "page": 3
        }
    ]


def test_ask_rag_does_not_retrieve_when_graph_passes_empty_list(monkeypatch):
    def unexpected_retrieval(question):
        raise AssertionError(
            "Retrieval should not run for an explicitly empty graph result."
        )

    monkeypatch.setattr(
        rag_chain,
        "retrieve_planned_documents",
        unexpected_retrieval
    )

    result = rag_chain.ask_rag(
        question="Explain an unrelated topic",
        session_id="graph-empty-test",
        retrieved_documents=[]
    )

    assert result["answer"] == rag_chain.FALLBACK_MESSAGE
    assert result["sources"] == []


# -------------------------------------------------------------
# STREAMING RELIABILITY TESTS - DAY 10
# -------------------------------------------------------------

class FakeStreamingMemory:

    def __init__(self):
        self.saved_turns = []

    def get_history_text(self):
        return ""

    def add_turn(self, question, answer):
        self.saved_turns.append({
            "question": question,
            "answer": answer
        })


def setup_streaming_test(monkeypatch, documents=None, llm_stream=None):
    memory = FakeStreamingMemory()

    monkeypatch.setattr(
        rag_chain.session_memory_manager,
        "get_memory",
        lambda session_id: memory
    )

    monkeypatch.setattr(
        rag_chain,
        "retrieve_planned_documents",
        lambda question: documents if documents is not None else []
    )

    monkeypatch.setattr(
        rag_chain,
        "create_prompt",
        lambda **kwargs: "test prompt"
    )

    if llm_stream is not None:
        monkeypatch.setattr(
            rag_chain,
            "llm",
            SimpleNamespace(stream=llm_stream)
        )

    return memory


def test_stream_rag_returns_fallback_when_no_documents(monkeypatch):
    memory = setup_streaming_test(monkeypatch)

    result = list(
        rag_chain.stream_rag(
            question="Explain an unknown topic",
            session_id="stream-fallback"
        )
    )

    assert result == [rag_chain.FALLBACK_MESSAGE]
    assert len(memory.saved_turns) == 1
    assert memory.saved_turns[0]["answer"] == rag_chain.FALLBACK_MESSAGE


def test_stream_rag_handles_retrieval_failure(monkeypatch):
    memory = setup_streaming_test(monkeypatch)

    def failing_retrieval(question):
        raise RuntimeError("Database connection failed")

    monkeypatch.setattr(
        rag_chain,
        "retrieve_planned_documents",
        failing_retrieval
    )

    result = list(
        rag_chain.stream_rag(
            question="Explain RAG",
            session_id="stream-retrieval-error"
        )
    )

    output = "".join(result)

    assert "[Error:" in output
    assert "retrieving documents" in output
    assert memory.saved_turns == []


def test_stream_rag_handles_generation_failure(monkeypatch):
    documents = [
        make_doc(
            "guide.pdf",
            "RAG combines retrieval and generation."
        )
    ]

    def failing_stream(prompt):
        raise RuntimeError("Generation failed")

    memory = setup_streaming_test(
        monkeypatch,
        documents=documents,
        llm_stream=failing_stream
    )

    result = list(
        rag_chain.stream_rag(
            question="Explain RAG",
            session_id="stream-generation-error"
        )
    )

    output = "".join(result)

    assert "[Error:" in output
    assert "generating the answer" in output
    assert memory.saved_turns == []


def test_stream_rag_preserves_partial_output_on_failure(monkeypatch):
    documents = [
        make_doc(
            "guide.pdf",
            "RAG combines retrieval and generation."
        )
    ]

    def partially_failing_stream(prompt):
        yield SimpleNamespace(text="RAG combines ")
        yield SimpleNamespace(text="retrieval and generation.")
        raise RuntimeError("Connection interrupted")

    memory = setup_streaming_test(
        monkeypatch,
        documents=documents,
        llm_stream=partially_failing_stream
    )

    result = list(
        rag_chain.stream_rag(
            question="Explain RAG",
            session_id="stream-partial-error"
        )
    )

    output = "".join(result)

    assert "RAG combines " in output
    assert "retrieval and generation." in output
    assert "[Error:" in output
    assert memory.saved_turns == []


def test_stream_rag_saves_successful_answer(monkeypatch):
    documents = [
        make_doc(
            "guide.pdf",
            "RAG combines retrieval and generation."
        )
    ]

    def successful_stream(prompt):
        yield SimpleNamespace(text="RAG combines ")
        yield SimpleNamespace(text="retrieval and generation.")

    memory = setup_streaming_test(
        monkeypatch,
        documents=documents,
        llm_stream=successful_stream
    )

    result = list(
        rag_chain.stream_rag(
            question="Explain RAG",
            session_id="stream-success"
        )
    )

    output = "".join(result)

    assert output == "RAG combines retrieval and generation."
    assert len(memory.saved_turns) == 1
    assert memory.saved_turns[0]["question"] == "Explain RAG"
    assert memory.saved_turns[0]["answer"] == output


def test_stream_rag_handles_gemini_rate_limit(monkeypatch):
    documents = [
        make_doc(
            "guide.pdf",
            "RAG combines retrieval and generation."
        )
    ]

    def rate_limited_stream(prompt):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    memory = setup_streaming_test(
        monkeypatch,
        documents=documents,
        llm_stream=rate_limited_stream
    )

    result = list(
        rag_chain.stream_rag(
            question="Explain RAG",
            session_id="stream-rate-limit"
        )
    )

    output = "".join(result)

    assert "too many requests" in output
    assert memory.saved_turns == []

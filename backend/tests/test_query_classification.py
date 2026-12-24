
import pytest

from app.agents.rag_graph import classify_query


@pytest.mark.parametrize(
    "question",
    [
        "Thanks?",
        "Thanks!",
        "THANKS",
        "Hello!!!",
        "hello.",
        "  GOOD MORNING!  ",
        "Hey??",
        "Thank you!",
        "Good afternoon.",
    ],
)
def test_standalone_greetings_are_conversation(question):
    result = classify_query({"question": question})
    assert result["query_type"] == "conversation"


@pytest.mark.parametrize(
    "question",
    [
        "Hi, explain RAG",
        "Hello, what is LangChain?",
        "Hey, explain hybrid retrieval",
        "Thanks for explaining RAG. What is LangGraph?",
        "How does document retrieval work?",
    ],
)
def test_questions_are_classified_as_rag(question):
    result = classify_query({"question": question})
    assert result["query_type"] == "rag"


def test_non_string_question_is_classified_as_rag():
    result = classify_query({"question": None})
    assert result["query_type"] == "rag"

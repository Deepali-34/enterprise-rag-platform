from app.utils.logger import logger
from typing import List, Dict, Any, Optional

from app.retriever.retriever import search_documents
from app.agents.query_planner import plan_query
from app.llm.gemini_llm import llm
from app.memory.conversation_memory import session_memory_manager


FALLBACK_MESSAGE = (
    "I could not find that information in the provided documents."
)


def build_context(documents) -> str:
    """
    Build the document context that will be provided to the LLM.
    """

    if not documents:
        return ""

    context_parts = []

    for index, doc in enumerate(documents, start=1):
        metadata = doc.metadata or {}

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")
        content = doc.page_content.strip()

        if not content:
            continue

        context_parts.append(
            f"""
--- SOURCE {index} ---
Filename: {source}
Page: {page}

Content:
{content}
"""
        )

    return "\n".join(context_parts).strip()




def retrieve_planned_documents(question: str):
    """Retrieve and deduplicate documents using planned queries."""
    queries = plan_query(question)
    documents = []
    seen = set()

    for query in queries:
        for doc in search_documents(query):
            metadata = doc.metadata or {}
            key = (
                metadata.get("source", ""),
                metadata.get("page", 0),
                doc.page_content
            )

            if key not in seen:
                seen.add(key)
                documents.append(doc)

    return documents

def create_prompt(
    context: str,
    question: str,
    conversation_history: str = ""
) -> str:
    """
    Create the document-grounded prompt used by Gemini.
    """

    if conversation_history:
        history_section = f"""
PREVIOUS CONVERSATION:

{conversation_history}
"""
    else:
        history_section = """
PREVIOUS CONVERSATION:

No previous conversation.
"""

    return f"""
You are the final answer generator for an Enterprise RAG Platform.

Your task is to answer the user's CURRENT question using the
provided document context and previous conversation only.

IMPORTANT RULES:

1. Carefully read ALL document sources.
2. Use information directly supported by the documents.
3. You may use previous conversation to understand references
   such as "it", "this", "that", "they", or follow-up questions.
4. Previous conversation provides conversational context only.
   It must NOT be treated as additional factual evidence when
   answering questions about the documents.
5. The document context is the authoritative source for
   document-grounded factual answers.
6. You may combine information from multiple document sources.
7. Do NOT require the exact wording of the user's question
   to appear in the documents.
8. If the documents provide only PART of the answer, explain
   the supported information clearly and honestly.
9. If the documents mention the topic but do not explain it
   in sufficient detail, state what the documents establish
   and clearly say that the detailed explanation is not provided.
10. NEVER invent facts, definitions, mechanisms, examples,
    code, or explanations that are not supported by the documents.
11. Do NOT use outside knowledge.
12. Do NOT mention embeddings, retrieval, vector databases,
    compression, re-ranking, Multi-Query, Hybrid Search,
    or other internal RAG implementation details.
13. Keep the answer concise and directly relevant.
14. Only use the fallback message when the documents contain
    NO relevant information about the current question.

Fallback message:
"{FALLBACK_MESSAGE}"

{history_section}

CURRENT DOCUMENT CONTEXT:
{context}

CURRENT USER QUESTION:
{question}

FINAL ANSWER:
"""


def extract_answer(response) -> str:
    """
    Extract text from the Gemini response.
    """

    answer = getattr(response, "text", None)

    if answer is None:
        answer = str(response)

    return str(answer).strip()


def extract_sources(documents) -> List[Dict[str, Any]]:
    """
    Extract unique source filename/page information.
    """

    sources = []

    for doc in documents:
        metadata = doc.metadata or {}

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", 0)

        source_info = {
            "filename": str(source),
            "page": page
        }

        if source_info not in sources:
            sources.append(source_info)

    return sources


def ask_rag(
    question: str,
    session_id: str = "default",
    retrieved_documents: Optional[List[Any]] = None,
):
    """
    Standard non-streaming RAG pipeline.

    Returns:
        {
            "answer": str,
            "sources": list
        }
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    if not isinstance(session_id, str) or not session_id.strip():
        session_id = "default"
    else:
        session_id = session_id.strip()

    # ---------------------------------------------------------
    # Session memory
    # ---------------------------------------------------------

    memory = session_memory_manager.get_memory(session_id)

    # ---------------------------------------------------------
    # Advanced document retrieval
    # ---------------------------------------------------------

    if retrieved_documents is None:
        documents = retrieve_planned_documents(question)
    else:
        documents = list(retrieved_documents)

    # ---------------------------------------------------------
    # No relevant documents
    # ---------------------------------------------------------

    if not documents:
        answer = FALLBACK_MESSAGE

        memory.add_turn(
            question=question,
            answer=answer
        )

        return {
            "answer": answer,
            "sources": []
        }

    # ---------------------------------------------------------
    # Build document context
    # ---------------------------------------------------------

    context = build_context(documents)

    if not context:
        answer = FALLBACK_MESSAGE

        memory.add_turn(
            question=question,
            answer=answer
        )

        return {
            "answer": answer,
            "sources": extract_sources(documents)
        }

    # ---------------------------------------------------------
    # Previous conversation
    # ---------------------------------------------------------

    conversation_history = memory.get_history_text()

    # ---------------------------------------------------------
    # Create grounded prompt
    # ---------------------------------------------------------

    prompt = create_prompt(
        context=context,
        question=question,
        conversation_history=conversation_history
    )

    # ---------------------------------------------------------
    # Generate complete Gemini response
    # ---------------------------------------------------------

    response = llm.invoke(prompt)

    answer = extract_answer(response)

    # ---------------------------------------------------------
    # Extract sources
    # ---------------------------------------------------------

    sources = extract_sources(documents)

    # ---------------------------------------------------------
    # Save conversation
    # ---------------------------------------------------------

    memory.add_turn(
        question=question,
        answer=answer
    )

    return {
        "answer": answer,
        "sources": sources
    }



def stream_rag(
    question: str,
    session_id: str = "default"
):
    """
    Stream a RAG response with complete error handling.

    Handles memory, retrieval, context, prompt and generation errors.
    Detects Gemini rate limits (429) and service unavailability (503).
    Saves conversation memory only after successful generation,
    except for the normal no-document fallback.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()
    session_id = (session_id or "default").strip() or "default"

    memory = None
    phase = "memory"
    answer_parts = []

    try:
        # 1. Load conversation memory.
        memory = session_memory_manager.get_memory(session_id)

        # 2. Retrieve relevant documents.
        phase = "retrieval"
        documents = retrieve_planned_documents(question)

        # 3. Handle missing documents.
        if not documents:
            answer = FALLBACK_MESSAGE

            memory.add_turn(
                question=question,
                answer=answer
            )

            yield answer
            return

        # 4. Build context.
        phase = "context"
        context = build_context(documents)

        if not context or not context.strip():
            answer = FALLBACK_MESSAGE

            memory.add_turn(
                question=question,
                answer=answer
            )

            yield answer
            return

        # 5. Get conversation history.
        phase = "memory"
        conversation_history = memory.get_history_text()

        # 6. Create grounded prompt.
        phase = "prompt"
        prompt = create_prompt(
            context=context,
            question=question,
            conversation_history=conversation_history
        )

        # 7. Stream the response.
        phase = "generation"

        for chunk in llm.stream(prompt):
            chunk_text = getattr(chunk, "text", None)

            if not chunk_text:
                chunk_content = getattr(chunk, "content", None)

                if isinstance(chunk_content, str):
                    chunk_text = chunk_content

                elif isinstance(chunk_content, list):
                    chunk_text = "".join(
                        item.get("text", "")
                        if isinstance(item, dict)
                        else str(item)
                        for item in chunk_content
                    )

            if not chunk_text:
                continue

            answer_parts.append(chunk_text)
            yield chunk_text

        # 8. Save only a successfully completed answer.
        complete_answer = "".join(answer_parts).strip()

        if complete_answer:
            memory.add_turn(
                question=question,
                answer=complete_answer
            )

        logger.info(
            "RAG streaming completed",
            extra={"session_id": session_id}
        )

    except Exception as error:
        logger.error(
            f"RAG streaming failed during {phase}",
            exc_info=True
        )

        error_message = str(error).upper()

        status_code = getattr(error, "status_code", None)
        error_code = getattr(error, "code", None)

        response = getattr(error, "response", None)

        if response is not None:
            status_code = (
                status_code
                or getattr(response, "status_code", None)
            )

        # Detect Gemini/API rate limits.
        rate_limited = (
            str(status_code) == "429"
            or str(error_code) == "429"
            or "429" in error_message
            or "RESOURCE_EXHAUSTED" in error_message
            or "RATE_LIMIT" in error_message
            or "TOO MANY REQUESTS" in error_message
        )

        # Detect temporary service unavailability.
        unavailable = (
            str(status_code) == "503"
            or str(error_code) == "503"
            or "503" in error_message
            or "UNAVAILABLE" in error_message
        )

        if rate_limited:
            message = (
                "The AI service has received too many requests. "
                "Please wait before trying again."
            )

        elif unavailable:
            message = (
                "AI service is temporarily unavailable. "
                "Please try again later."
            )

        elif phase == "retrieval":
            message = (
                "An error occurred while retrieving documents. "
                "Please check the document database and try again."
            )

        elif phase == "memory":
            message = (
                "An error occurred while accessing conversation memory. "
                "Please try again."
            )

        elif phase == "context":
            message = (
                "An error occurred while building document context. "
                "Please try again."
            )

        elif phase == "prompt":
            message = (
                "An error occurred while preparing the prompt. "
                "Please try again."
            )

        else:
            message = (
                "An error occurred while generating the answer. "
                "Please try again."
            )

        yield f"\n\n[Error: {message}]"
        return

# -------------------------------------------------------------
# CLI TEST
# -------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("Enterprise RAG - Conversational Test")
    print("=" * 60)

    session_id = input("\nEnter session ID: ").strip()

    if not session_id:
        session_id = "default"

    print("\nSession:", session_id)
    print("\nType 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            result = ask_rag(
                question=question,
                session_id=session_id
            )

            print("\nAssistant:")
            print(result["answer"])

            print("\nSources:")

            for source in result["sources"]:
                print(
                    f"- {source['filename']} "
                    f"(Page {source['page']})"
                )

            print()

        except Exception as e:

            print("\nError:", e)

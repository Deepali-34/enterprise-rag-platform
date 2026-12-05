
import json
import re
from typing import List

from app.llm.gemini_llm import llm


MAX_QUERIES = 3


def _extract_json(text: str) -> dict:
    """Extract a JSON object from the model response."""
    cleaned = text.strip()

    # Remove Markdown code fences if present.
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)

        if not match:
            raise ValueError("No valid JSON object found.")

        result = json.loads(match.group(0))

    if not isinstance(result, dict):
        raise ValueError("Planner response must be a JSON object.")

    return result


def plan_query(question: str) -> List[str]:
    """
    Generate alternative search queries for a user question.

    The original question is always retained as the first query.
    """
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    prompt = f"""
You are a query-planning component in an enterprise RAG system.

Analyze the user's question and generate up to 2 alternative
search queries that improve document retrieval.

Rules:
1. Preserve the original meaning.
2. Use clear and specific search language.
3. Do not answer the question.
4. Avoid duplicate queries.
5. Return valid JSON only.

Required JSON format:
{{
    "queries": [
        "alternative query 1",
        "alternative query 2"
    ]
}}

User question:
{question}
"""

    try:
        response = llm.invoke(prompt)
        response_text = response.content

        result = _extract_json(response_text)
        alternatives = result.get("queries", [])

        if not isinstance(alternatives, list):
            return [question]

        queries = [question]

        for query in alternatives:
            if isinstance(query, str) and query.strip():
                cleaned_query = query.strip()

                if cleaned_query.lower() not in {
                    item.lower() for item in queries
                }:
                    queries.append(cleaned_query)

            if len(queries) >= MAX_QUERIES:
                break

        return queries

    except Exception:
        # Retrieval can continue using the original question.
        return [question]

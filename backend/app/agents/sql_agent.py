"""Gemini function-calling agent for safe, read-only SQL analytics."""
from __future__ import annotations

import json
from typing import Any, Callable

from google.genai import types
from pydantic import ValidationError

from app.agents.sql_tools import list_tables, run_readonly_sql
from app.llm.gemini_llm import MODEL_NAME, client
from app.models.agent_models import SQLAgentResponse, SQLToolTrace

MAX_TOOL_ROUNDS = 5

_FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name="list_tables",
        description="List available user tables in the read-only SQLite database.",
        parameters=types.Schema(type="OBJECT", properties={}),
    ),
    types.FunctionDeclaration(
        name="run_readonly_sql",
        description=(
            "Execute exactly one read-only SQLite SELECT or WITH query. "
            "Never use INSERT, UPDATE, DELETE, DDL, PRAGMA, or multiple statements."
        ),
        parameters=types.Schema(
            type="OBJECT",
            required=["query"],
            properties={"query": types.Schema(
                type="STRING",
                description="A single read-only SQLite SELECT or WITH statement.",
            )},
        ),
    ),
]


class GeminiSQLAgent:
    """Runs bounded Gemini tool calls and validates the final structured answer."""

    def __init__(
        self,
        model_client: Any = None,
        table_tool: Callable[..., list[str]] = list_tables,
        query_tool: Callable[..., dict[str, Any]] = run_readonly_sql,
        model: str = MODEL_NAME,
        max_tool_rounds: int = MAX_TOOL_ROUNDS,
    ):
        self.client = model_client or client
        self.table_tool = table_tool
        self.query_tool = query_tool
        self.model = model
        self.max_tool_rounds = max(1, min(max_tool_rounds, MAX_TOOL_ROUNDS))

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if name == "list_tables":
            return {"tables": self.table_tool()}, True
        if name == "run_readonly_sql":
            query = arguments.get("query")
            if not isinstance(query, str):
                return {"error": "The query argument must be a string."}, False
            return self.query_tool(query), True
        return {"error": f"Unsupported tool: {name}"}, False

    def ask(self, question: str) -> SQLAgentResponse:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        contents: list[Any] = [
            "Answer the user's database question using the available tools. "
            "Inspect tables before querying when schema is unknown. "
            "Use only read-only SQL. Do not invent database values. "
            "If the database lacks the requested information, say so.\n"
            f"User question: {question.strip()}"
        ]
        trace: list[SQLToolTrace] = []
        last_query: str | None = None
        last_result: dict[str, Any] = {}

        tool_config = types.GenerateContentConfig(
            tools=[types.Tool(function_declarations=_FUNCTION_DECLARATIONS)]
        )

        for _ in range(self.max_tool_rounds):
            response = self.client.models.generate_content(
                model=self.model, contents=contents, config=tool_config
            )
            candidate = (getattr(response, "candidates", None) or [None])[0]
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            calls = [
                part.function_call for part in parts
                if getattr(part, "function_call", None)
            ]
            if not calls:
                break

            contents.append(content)
            for call in calls:
                name = call.name
                arguments = dict(call.args or {})
                if name == "run_readonly_sql":
                    last_query = arguments.get("query")
                try:
                    result, succeeded = self._execute_tool(name, arguments)
                except Exception as exc:
                    result, succeeded = {"error": str(exc)}, False

                if name in {"list_tables", "run_readonly_sql"}:
                    trace.append(SQLToolTrace(
                        tool_name=name,
                        input_summary=(last_query or "table discovery")[:500],
                        success=succeeded,
                    ))
                if name == "run_readonly_sql" and succeeded:
                    last_result = result

                contents.append(types.Content(
                    role="user",
                    parts=[types.Part.from_function_response(
                        name=name, response=result
                    )],
                ))
        else:
            raise RuntimeError("Gemini exceeded the maximum SQL tool-call rounds.")

        final_prompt = (
            "Return a JSON object matching this schema exactly: "
            "{answer, sql_query, data, columns, row_count, sources, tool_trace}. "
            "Use only the user's question and tool results in this conversation. "
            "Do not invent values.\n"
            f"Original question: {question.strip()}"
        )
        final_response = self.client.models.generate_content(
            model=self.model,
            contents=[*contents, final_prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SQLAgentResponse,
            ),
        )
        try:
            payload = json.loads(final_response.text)
            payload["tool_trace"] = [item.model_dump() for item in trace]
            if last_query and not payload.get("sql_query"):
                payload["sql_query"] = last_query
            if last_result:
                payload["data"] = last_result.get("rows", [])
                payload["columns"] = last_result.get("columns", [])
                payload["row_count"] = last_result.get("row_count", 0)
            return SQLAgentResponse.model_validate(payload)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise RuntimeError("Gemini returned an invalid structured SQL response.") from exc


def ask_sql_agent(question: str) -> SQLAgentResponse:
    """Ask a database question using the configured Gemini SQL agent."""
    return GeminiSQLAgent().ask(question)

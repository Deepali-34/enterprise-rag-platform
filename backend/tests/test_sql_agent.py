import json
from types import SimpleNamespace

import pytest

from app.agents.sql_agent import GeminiSQLAgent


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected Gemini model call.")
        return self.responses.pop(0)


def tool_call_response(name, arguments):
    function_call = SimpleNamespace(
        name=name,
        args=arguments,
    )
    content = SimpleNamespace(
        parts=[SimpleNamespace(function_call=function_call)]
    )
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)]
    )


def no_tool_call_response():
    content = SimpleNamespace(parts=[])
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)]
    )


def final_response():
    return SimpleNamespace(
        text=json.dumps(
            {
                "answer": "There are 3 employees.",
                "sql_query": None,
                "data": [],
                "columns": [],
                "row_count": 0,
                "sources": [],
                "tool_trace": [],
            }
        )
    )


def test_agent_completes_mocked_sql_tool_workflow():
    models = FakeModels(
        [
            tool_call_response(
                "run_readonly_sql",
                {"query": "SELECT COUNT(*) AS total FROM employees"},
            ),
            no_tool_call_response(),
            final_response(),
        ]
    )

    query_calls = []

    def fake_query_tool(query):
        query_calls.append(query)
        return {
            "columns": ["total"],
            "rows": [{"total": 3}],
            "row_count": 1,
            "truncated": False,
        }

    agent = GeminiSQLAgent(
        model_client=SimpleNamespace(models=models),
        query_tool=fake_query_tool,
        table_tool=lambda: ["employees"],
    )

    result = agent.ask("How many employees are there?")

    assert result.answer == "There are 3 employees."
    assert query_calls == [
        "SELECT COUNT(*) AS total FROM employees"
    ]
    assert result.sql_query == (
        "SELECT COUNT(*) AS total FROM employees"
    )
    assert result.data == [{"total": 3}]
    assert result.columns == ["total"]
    assert result.row_count == 1
    assert len(result.tool_trace) == 1
    assert result.tool_trace[0].tool_name == "run_readonly_sql"
    assert result.tool_trace[0].success is True
    assert len(models.calls) == 3


def test_agent_enforces_maximum_tool_rounds():
    repeated_tool_call = tool_call_response(
        "list_tables",
        {},
    )

    models = FakeModels([repeated_tool_call] * 5)

    agent = GeminiSQLAgent(
        model_client=SimpleNamespace(models=models),
        table_tool=lambda: ["employees"],
        max_tool_rounds=5,
    )

    with pytest.raises(
        RuntimeError,
        match="maximum SQL tool-call rounds",
    ):
        agent.ask("List the available tables.")

    assert len(models.calls) == 5

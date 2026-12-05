import sqlite3
import pytest

from app.agents.sql_tools import ReadOnlySQLError, list_tables, run_readonly_sql
from app.agents.sql_agent import GeminiSQLAgent


@pytest.fixture
def sample_db(tmp_path):
    path = tmp_path / "analytics.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, salary INTEGER)"
        )
        connection.executemany(
            "INSERT INTO employees (name, salary) VALUES (?, ?)",
            [("Asha", 50000), ("Ravi", 60000), ("Mina", 70000)],
        )
    return path


def test_list_tables_returns_user_tables(sample_db):
    assert list_tables(sample_db) == ["employees"]


def test_readonly_query_returns_rows_and_columns(sample_db):
    result = run_readonly_sql(
        "SELECT name, salary FROM employees ORDER BY salary DESC", sample_db
    )
    assert result["columns"] == ["name", "salary"]
    assert result["rows"][0] == {"name": "Mina", "salary": 70000}
    assert result["row_count"] == 3
    assert result["truncated"] is False


def test_query_result_is_limited(sample_db):
    result = run_readonly_sql("SELECT * FROM employees", sample_db, max_rows=2)
    assert result["row_count"] == 2
    assert result["truncated"] is True


@pytest.mark.parametrize("query", [
    "DELETE FROM employees",
    "UPDATE employees SET salary = 0",
    "DROP TABLE employees",
    "PRAGMA table_info(employees)",
    "SELECT * FROM employees; DELETE FROM employees",
])
def test_write_or_multiple_statements_are_rejected(sample_db, query):
    with pytest.raises(ReadOnlySQLError):
        run_readonly_sql(query, sample_db)


def test_with_query_is_allowed(sample_db):
    result = run_readonly_sql(
        "WITH high_earners AS (SELECT name FROM employees WHERE salary >= 60000) "
        "SELECT name FROM high_earners ORDER BY name", sample_db
    )
    assert [row["name"] for row in result["rows"]] == ["Mina", "Ravi"]


def test_missing_database_is_reported():
    with pytest.raises(ReadOnlySQLError, match="not configured"):
        list_tables(None)


def test_missing_database_file_is_reported(tmp_path):
    with pytest.raises(ReadOnlySQLError, match="does not exist"):
        list_tables(tmp_path / "missing.db")


def test_empty_query_is_rejected(sample_db):
    with pytest.raises(ReadOnlySQLError, match="cannot be empty"):
        run_readonly_sql("  ", sample_db)


def test_agent_executes_only_registered_readonly_tools(sample_db):
    agent = GeminiSQLAgent(
        model_client=object(),
        table_tool=lambda: list_tables(sample_db),
        query_tool=lambda query: run_readonly_sql(query, sample_db),
    )
    tables, ok = agent._execute_tool("list_tables", {})
    assert ok is True
    assert tables == {"tables": ["employees"]}

    result, ok = agent._execute_tool(
        "run_readonly_sql", {"query": "SELECT COUNT(*) AS total FROM employees"}
    )
    assert ok is True
    assert result["rows"] == [{"total": 3}]


def test_agent_rejects_unknown_tool(sample_db):
    agent = GeminiSQLAgent(model_client=object())
    result, ok = agent._execute_tool("drop_database", {})
    assert ok is False
    assert "Unsupported tool" in result["error"]


def test_agent_rejects_empty_question_without_model_call():
    agent = GeminiSQLAgent(model_client=object())
    with pytest.raises(ValueError, match="Question cannot be empty"):
        agent.ask("   ")

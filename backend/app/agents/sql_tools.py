"""Safe, read-only SQLite tools for the Enterprise RAG agent."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

MAX_RESULT_ROWS = 100
DEFAULT_TIMEOUT_SECONDS = 5.0

_DENIED_ACTIONS = {
    sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_INDEX, sqlite3.SQLITE_CREATE_TEMP_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_TRIGGER, sqlite3.SQLITE_CREATE_TEMP_VIEW,
    sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_INDEX, sqlite3.SQLITE_DROP_TEMP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_TRIGGER, sqlite3.SQLITE_DROP_TEMP_VIEW,
    sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT,
}


class ReadOnlySQLError(ValueError):
    """Raised when a SQL request is invalid or unsafe."""


def _database_path(database_path: str | Path | None = None) -> Path:
    raw_path = database_path or os.getenv("RAG_SQLITE_DB_PATH")
    if not raw_path:
        raise ReadOnlySQLError("SQLite database is not configured. Set RAG_SQLITE_DB_PATH.")
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise ReadOnlySQLError(f"Configured SQLite database does not exist: {path}")
    return path


def _authorizer(action: int, arg1: str | None, arg2: str | None,
                database: str | None, trigger: str | None) -> int:
    if action in _DENIED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in {
        "load_extension", "writefile", "readfile"
    }:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _connect(database_path: str | Path | None = None) -> sqlite3.Connection:
    path = _database_path(database_path)
    connection = sqlite3.connect(
        f"{path.as_uri()}?mode=ro", uri=True, timeout=DEFAULT_TIMEOUT_SECONDS
    )
    connection.row_factory = sqlite3.Row
    connection.set_authorizer(_authorizer)
    return connection


def list_tables(database_path: str | Path | None = None) -> list[str]:
    """Return user table names from the configured SQLite database."""
    try:
        with _connect(database_path) as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [row["name"] for row in rows]
    except sqlite3.Error as exc:
        raise ReadOnlySQLError(f"Unable to inspect database: {exc}") from exc


def run_readonly_sql(
    query: str,
    database_path: str | Path | None = None,
    max_rows: int = MAX_RESULT_ROWS,
) -> dict[str, Any]:
    """Execute one bounded read-only SELECT/WITH query."""
    if not isinstance(query, str) or not query.strip():
        raise ReadOnlySQLError("SQL query cannot be empty.")
    if not 1 <= max_rows <= MAX_RESULT_ROWS:
        raise ReadOnlySQLError(f"max_rows must be between 1 and {MAX_RESULT_ROWS}.")

    normalized = query.strip()
    if normalized.endswith(";"):
        normalized = normalized[:-1].rstrip()
    if ";" in normalized:
        raise ReadOnlySQLError("Only one SQL statement is permitted.")
    first_token = normalized.lstrip("(").split(None, 1)[0].upper()
    if first_token not in {"SELECT", "WITH"}:
        raise ReadOnlySQLError("Only SELECT or WITH queries are permitted.")

    try:
        with _connect(database_path) as connection:
            cursor = connection.execute(normalized)
            columns = [item[0] for item in (cursor.description or [])]
            rows = cursor.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            rows = rows[:max_rows]
            values = [
                {key: (value.hex() if isinstance(value, bytes) else value)
                 for key, value in dict(row).items()}
                for row in rows
            ]
            return {
                "columns": columns, "rows": values,
                "row_count": len(values), "truncated": truncated,
            }
    except sqlite3.Error as exc:
        raise ReadOnlySQLError(f"Read-only SQL execution failed: {exc}") from exc


def sql_result_as_json(result: dict[str, Any]) -> str:
    """Serialize a SQL result for a model tool response."""
    return json.dumps(result, ensure_ascii=False, default=str)

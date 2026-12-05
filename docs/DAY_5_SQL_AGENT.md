# Day 5 — Read-only SQL tools and structured Gemini agent

Day 5 adds a bounded Gemini function-calling workflow that can inspect a SQLite
database and execute read-only analytical queries.

## Capabilities

- Read-only SQLite connections using URI `mode=ro`
- SQLite authorizer denies data/schema changes, attachment, transactions,
  savepoints, and PRAGMA operations
- Only one `SELECT` or `WITH` statement is accepted per query
- Query results are capped at 100 rows by default
- Gemini function calling exposes `list_tables` and `run_readonly_sql`
- Tool execution is bounded to five rounds
- Final output is validated against the Pydantic `SQLAgentResponse` schema
- FastAPI endpoint: `POST /ask/sql`
- Unit tests use temporary SQLite databases and do not call Gemini

## Configuration

Set `RAG_SQLITE_DB_PATH` to the absolute path of an existing SQLite database.
The SQL tools do not create or initialize a database.

PowerShell:

```powershell
$env:RAG_SQLITE_DB_PATH = "C:\data\analytics.db"
```

## API usage

Send a request to `POST /ask/sql`:

```json
{
  "question": "Which employees have a salary above 60000?",
  "session_id": "analytics-session"
}
```

The configured `GOOGLE_API_KEY` is required for Gemini function calling.
The unit tests do not make live Gemini API requests.

## Python usage

```python
from app.agents.sql_agent import ask_sql_agent

result = ask_sql_agent("Which employees have a salary above 60000?")
print(result.model_dump())
```

## Run tests

```powershell
python -m pytest tests/test_sql_tools.py -v
```

## Security boundary

This is a read-only SQLite analytics tool, not a general SQL execution endpoint.
Provision the database separately and restrict file access at the operating-system
level. Do not expose arbitrary database paths to untrusted API clients.

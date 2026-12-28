"""Persistent SQLite checkpoint storage for LangGraph."""

import os
import sqlite3
from pathlib import Path
from threading import RLock

from langgraph.checkpoint.sqlite import SqliteSaver


def _database_path() -> Path:
    configured = os.getenv("LANGGRAPH_CHECKPOINT_DB")

    if configured:
        path = Path(configured).expanduser()
    else:
        backend_dir = Path(__file__).resolve().parents[2]
        path = backend_dir / "data" / "langgraph_checkpoints.sqlite"

    path.parent.mkdir(parents=True, exist_ok=True)
    return path.resolve()


CHECKPOINT_DB_PATH = _database_path()

# One long-lived connection is shared by the application.
# The lock serializes graph operations using this connection.
_connection = sqlite3.connect(
    str(CHECKPOINT_DB_PATH),
    check_same_thread=False,
    timeout=30,
)

checkpointer = SqliteSaver(_connection)
checkpointer.setup()

checkpoint_lock = RLock()


def invoke_with_checkpoint_lock(graph, input_value, config):
    """Run a graph operation safely against the shared SQLite connection."""
    with checkpoint_lock:
        return graph.invoke(input_value, config=config)

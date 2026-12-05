"""Pydantic contracts for structured SQL-agent responses."""
from typing import Any, Literal
from pydantic import BaseModel, Field


class SQLToolTrace(BaseModel):
    tool_name: Literal["list_tables", "run_readonly_sql"]
    input_summary: str = Field(max_length=500)
    success: bool


class SQLAgentResponse(BaseModel):
    answer: str = Field(min_length=1)
    sql_query: str | None = None
    data: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = Field(default=0, ge=0)
    sources: list[str] = Field(default_factory=list)
    tool_trace: list[SQLToolTrace] = Field(default_factory=list)

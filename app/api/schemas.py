"""API request/response schemas."""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request for querying the agent."""

    query: str = Field(..., min_length=1, max_length=10000, description="User query")
    max_loops: Optional[int] = Field(3, ge=1, le=10, description="Max agent loops")


class CitationSchema(BaseModel):
    """Citation in a response."""

    chunk_id: str
    source: str
    page: Optional[int] = None
    snippet: str
    relevance: float


class StepSchema(BaseModel):
    """Agent step in trace."""

    id: str
    phase: str
    input_data: dict[str, Any]
    output_data: dict[str, Any]
    timestamp: str
    duration_ms: float


class QueryResponse(BaseModel):
    """Response from agent query."""

    run_id: str
    query: str
    response: str
    citations: list[CitationSchema]
    clarifying_questions: list[str]
    loop_count: int
    phase: str
    error: Optional[str] = None


class RunListItem(BaseModel):
    """Item in runs list."""

    run_id: str
    query: str
    phase: str
    started_at: str
    completed: bool
    has_error: bool


class RunsListResponse(BaseModel):
    """Response for runs list."""

    runs: list[RunListItem]
    total: int


class RunDetailResponse(BaseModel):
    """Detailed run response."""

    run_id: str
    query: str
    response: str
    citations: list[CitationSchema]
    steps: list[StepSchema]
    loop_count: int
    phase: str
    started_at: str
    completed_at: Optional[str]
    error: Optional[str]
    metrics: Optional[dict[str, Any]] = None


class IngestRequest(BaseModel):
    """Request for document ingestion."""

    path: Optional[str] = Field(None, description="Path to documents")
    force: bool = Field(False, description="Force re-ingestion")


class IngestResponse(BaseModel):
    """Response for ingestion."""

    documents_loaded: int
    chunks_created: int
    success: bool
    message: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    llm_provider: str
    vector_db_type: str
    documents_indexed: int

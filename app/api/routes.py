"""API routes."""

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from app import __version__
from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.agent.state_machine import AgentStateMachine
from app.rag.ingest import DocumentIngestor
from app.rag.chunker import TextChunker
from app.rag.embeddings import get_embedding_service
from app.rag.vectordb import get_vector_db
from app.eval.metrics import EvaluationRunner
from app.api.schemas import (
    QueryRequest, QueryResponse, CitationSchema,
    RunsListResponse, RunListItem, RunDetailResponse, StepSchema,
    IngestRequest, IngestResponse, HealthResponse,
)

logger = get_logger(__name__)
router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Process a query through the agent."""
    settings = get_settings()
    agent = AgentStateMachine()

    try:
        context = await agent.run(request.query)
        citations = [
            CitationSchema(
                chunk_id=c.chunk_id, source=c.source, page=c.page,
                snippet=c.content_snippet[:200], relevance=c.relevance_score
            )
            for c in context.state.citations
        ]
        return QueryResponse(
            run_id=context.run_id,
            query=request.query,
            response=context.state.final_response,
            citations=citations,
            clarifying_questions=context.state.clarifying_questions,
            loop_count=context.loop_count,
            phase=context.current_phase.value,
            error=context.state.error,
        )
    except Exception as e:
        logger.error("Query failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs", response_model=RunsListResponse)
async def list_runs() -> RunsListResponse:
    """List all agent runs."""
    settings = get_settings()
    runs_path = Path(settings.runs_path)
    runs = []

    if runs_path.exists():
        for run_dir in sorted(runs_path.iterdir(), reverse=True):
            if run_dir.is_dir():
                trace_file = run_dir / "trace.json"
                if trace_file.exists():
                    try:
                        with open(trace_file, encoding="utf-8") as f:
                            data = json.load(f)
                        runs.append(RunListItem(
                            run_id=data.get("run_id", ""),
                            query=data.get("original_query", "")[:100],
                            phase=data.get("current_phase", ""),
                            started_at=data.get("started_at", ""),
                            completed=data.get("completed_at") is not None,
                            has_error=data.get("error") is not None,
                        ))
                    except Exception:
                        pass

    return RunsListResponse(runs=runs[:50], total=len(runs))


@router.get("/runs/{run_id}", response_model=RunDetailResponse)
async def get_run(run_id: str) -> RunDetailResponse:
    """Get details of a specific run."""
    settings = get_settings()
    runs_path = Path(settings.runs_path)

    for run_dir in runs_path.iterdir():
        if run_id in run_dir.name:
            trace_file = run_dir / "trace.json"
            if trace_file.exists():
                with open(trace_file, encoding="utf-8") as f:
                    data = json.load(f)
                citations = [
                    CitationSchema(chunk_id=c, source=c.split(",")[0].strip("[]"), page=None, snippet="", relevance=0)
                    for c in data.get("citations", [])
                ]
                steps = [
                    StepSchema(
                        id=s.get("id", ""), phase=s.get("phase", ""),
                        input_data=s.get("input_data", {}), output_data=s.get("output_data", {}),
                        timestamp=s.get("timestamp", ""), duration_ms=s.get("duration_ms", 0)
                    )
                    for s in data.get("steps", [])
                ]
                return RunDetailResponse(
                    run_id=data.get("run_id", ""),
                    query=data.get("original_query", ""),
                    response=data.get("final_response", ""),
                    citations=citations, steps=steps,
                    loop_count=data.get("loop_count", 0),
                    phase=data.get("current_phase", ""),
                    started_at=data.get("started_at", ""),
                    completed_at=data.get("completed_at"),
                    error=data.get("error"),
                )

    raise HTTPException(status_code=404, detail="Run not found")


@router.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest) -> IngestResponse:
    """Ingest documents into vector DB."""
    try:
        ingestor = DocumentIngestor(request.path)
        documents = ingestor.load_all()
        chunker = TextChunker()
        all_chunks = []
        for doc in documents:
            chunks = chunker.chunk_document(doc)
            all_chunks.extend(chunks)
        embedding_service = get_embedding_service()
        vector_db = get_vector_db()
        if request.force:
            vector_db.clear()
        vector_db.add_chunks(all_chunks, embedding_service)
        vector_db.save()
        return IngestResponse(
            documents_loaded=len(documents),
            chunks_created=len(all_chunks),
            success=True, message="Ingestion complete"
        )
    except Exception as e:
        logger.error("Ingestion failed", error=str(e))
        return IngestResponse(documents_loaded=0, chunks_created=0, success=False, message=str(e))


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check."""
    settings = get_settings()
    vector_db = get_vector_db()
    vector_db.load()
    return HealthResponse(
        status="healthy",
        version=__version__,
        llm_provider=settings.llm_provider,
        vector_db_type=settings.vector_db_type,
        documents_indexed=vector_db.count,
    )

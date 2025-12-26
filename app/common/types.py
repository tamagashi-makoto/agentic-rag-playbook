"""Type definitions for the Agentic RAG system."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import uuid4


class AgentPhase(str, Enum):
    """Agent state machine phases."""

    PLAN = "plan"
    RETRIEVE = "retrieve"
    SYNTHESIZE = "synthesize"
    VERIFY = "verify"
    FINAL = "final"
    CLARIFY = "clarify"


@dataclass
class Document:
    """Represents a loaded document."""

    id: str
    content: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, content: str, source: str, **metadata: Any) -> "Document":
        """Create a new document with auto-generated ID."""
        return cls(
            id=str(uuid4()),
            content=content,
            source=source,
            metadata=metadata,
        )


@dataclass
class Chunk:
    """Represents a text chunk from a document."""

    id: str
    content: str
    document_id: str
    source: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        content: str,
        document_id: str,
        source: str,
        chunk_index: int,
        **metadata: Any,
    ) -> "Chunk":
        """Create a new chunk with auto-generated ID."""
        return cls(
            id=f"{document_id}_{chunk_index}",
            content=content,
            document_id=document_id,
            source=source,
            chunk_index=chunk_index,
            metadata=metadata,
        )


@dataclass
class Citation:
    """Represents a citation/reference to source material."""

    chunk_id: str
    source: str
    page: Optional[int] = None
    content_snippet: str = ""
    relevance_score: float = 0.0

    def format(self) -> str:
        """Format citation for display."""
        parts = [f"[{self.source}"]
        if self.page is not None:
            parts.append(f", p.{self.page}")
        parts.append(f", chunk:{self.chunk_id}]")
        return "".join(parts)


@dataclass
class SearchResult:
    """Represents a search result from the vector database."""

    chunk: Chunk
    score: float
    citation: Citation = field(init=False)

    def __post_init__(self) -> None:
        """Initialize citation from chunk."""
        self.citation = Citation(
            chunk_id=self.chunk.id,
            source=self.chunk.source,
            page=self.chunk.metadata.get("page"),
            content_snippet=self.chunk.content[:200],
            relevance_score=self.score,
        )


@dataclass
class ToolCall:
    """Represents a tool invocation."""

    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid4()))


@dataclass
class ToolResult:
    """Represents the result of a tool invocation."""

    tool_call_id: str
    name: str
    result: Any
    error: Optional[str] = None
    success: bool = True


@dataclass
class SubQuery:
    """Represents a decomposed sub-query."""

    query: str
    priority: int = 1
    answered: bool = False
    results: list[SearchResult] = field(default_factory=list)


@dataclass
class VerificationResult:
    """Result of response verification."""

    is_valid: bool
    has_evidence_gaps: bool = False
    has_contradictions: bool = False
    has_hallucination_risk: bool = False
    issues: list[str] = field(default_factory=list)
    suggested_queries: list[str] = field(default_factory=list)


@dataclass
class AgentStep:
    """Represents a single step in the agent's execution."""

    id: str
    phase: AgentPhase
    input_data: dict[str, Any]
    output_data: dict[str, Any]
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    duration_ms: float = 0.0

    @classmethod
    def create(
        cls,
        phase: AgentPhase,
        input_data: dict[str, Any],
        output_data: Optional[dict[str, Any]] = None,
    ) -> "AgentStep":
        """Create a new agent step."""
        return cls(
            id=str(uuid4()),
            phase=phase,
            input_data=input_data,
            output_data=output_data or {},
        )


@dataclass
class AgentState:
    """Represents the full state of an agent run."""

    run_id: str
    original_query: str
    current_phase: AgentPhase
    sub_queries: list[SubQuery] = field(default_factory=list)
    retrieved_chunks: list[SearchResult] = field(default_factory=list)
    draft_response: str = ""
    final_response: str = ""
    citations: list[Citation] = field(default_factory=list)
    clarifying_questions: list[str] = field(default_factory=list)
    steps: list[AgentStep] = field(default_factory=list)
    loop_count: int = 0
    error: Optional[str] = None
    started_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None

    @classmethod
    def create(cls, query: str) -> "AgentState":
        """Create a new agent state for a query."""
        return cls(
            run_id=str(uuid4()),
            original_query=query,
            current_phase=AgentPhase.PLAN,
        )

    def add_step(self, step: AgentStep) -> None:
        """Add a step to the execution history."""
        self.steps.append(step)

    def to_dict(self) -> dict[str, Any]:
        """Convert state to dictionary for serialization."""
        return {
            "run_id": self.run_id,
            "original_query": self.original_query,
            "current_phase": self.current_phase.value,
            "sub_queries": [
                {
                    "query": sq.query,
                    "priority": sq.priority,
                    "answered": sq.answered,
                    "results_count": len(sq.results),
                }
                for sq in self.sub_queries
            ],
            "retrieved_chunks_count": len(self.retrieved_chunks),
            "draft_response": self.draft_response,
            "final_response": self.final_response,
            "citations": [c.format() for c in self.citations],
            "clarifying_questions": self.clarifying_questions,
            "steps": [
                {
                    "id": s.id,
                    "phase": s.phase.value,
                    "input_data": s.input_data,
                    "output_data": s.output_data,
                    "tool_calls": [
                        {"name": tc.name, "arguments": tc.arguments}
                        for tc in s.tool_calls
                    ],
                    "timestamp": s.timestamp.isoformat(),
                    "duration_ms": s.duration_ms,
                }
                for s in self.steps
            ],
            "loop_count": self.loop_count,
            "error": self.error,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


@dataclass
class EvaluationMetrics:
    """Evaluation metrics for a single run."""

    run_id: str
    loop_count: int
    clarification_count: int
    citation_count: int
    faithfulness_score: float
    # Agentic metrics
    decomposition_quality: float
    sub_query_count: int
    sub_query_redundancy: float
    retrieval_efficiency: float
    search_count: int
    avg_top_k: float
    verification_trigger_rate: float
    citation_density: float
    total_duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "run_id": self.run_id,
            "loop_count": self.loop_count,
            "clarification_count": self.clarification_count,
            "citation_count": self.citation_count,
            "faithfulness_score": self.faithfulness_score,
            "decomposition_quality": self.decomposition_quality,
            "sub_query_count": self.sub_query_count,
            "sub_query_redundancy": self.sub_query_redundancy,
            "retrieval_efficiency": self.retrieval_efficiency,
            "search_count": self.search_count,
            "avg_top_k": self.avg_top_k,
            "verification_trigger_rate": self.verification_trigger_rate,
            "citation_density": self.citation_density,
            "total_duration_ms": self.total_duration_ms,
        }

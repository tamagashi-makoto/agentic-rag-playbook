"""Agent state and context definitions."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from app.common.types import (
    AgentPhase,
    AgentState,
    AgentStep,
    Citation,
    SearchResult,
    SubQuery,
    VerificationResult,
)


@dataclass
class AgentContext:
    """Extended context for agent execution.

    This wraps AgentState with additional runtime information.
    """

    state: AgentState
    max_loops: int = 3
    timeout_seconds: int = 120
    verification_count: int = 0
    search_count: int = 0
    total_results_fetched: int = 0

    @classmethod
    def create(
        cls,
        query: str,
        max_loops: int = 3,
        timeout_seconds: int = 120,
    ) -> "AgentContext":
        """Create a new agent context.

        Args:
            query: User's original query.
            max_loops: Maximum number of agent loops.
            timeout_seconds: Timeout for the entire execution.

        Returns:
            AgentContext instance.
        """
        state = AgentState.create(query)
        return cls(
            state=state,
            max_loops=max_loops,
            timeout_seconds=timeout_seconds,
        )

    @property
    def run_id(self) -> str:
        """Get the run ID."""
        return self.state.run_id

    @property
    def current_phase(self) -> AgentPhase:
        """Get the current phase."""
        return self.state.current_phase

    @current_phase.setter
    def current_phase(self, phase: AgentPhase) -> None:
        """Set the current phase."""
        self.state.current_phase = phase

    @property
    def loop_count(self) -> int:
        """Get the loop count."""
        return self.state.loop_count

    def increment_loop(self) -> bool:
        """Increment loop count and check if limit exceeded.

        Returns:
            True if still within limit, False if exceeded.
        """
        self.state.loop_count += 1
        return self.state.loop_count <= self.max_loops

    def add_step(
        self,
        phase: AgentPhase,
        input_data: dict[str, Any],
        output_data: Optional[dict[str, Any]] = None,
    ) -> AgentStep:
        """Add a step to the execution history.

        Args:
            phase: The phase of this step.
            input_data: Input to this step.
            output_data: Output from this step.

        Returns:
            The created step.
        """
        step = AgentStep.create(phase, input_data, output_data)
        self.state.add_step(step)
        return step

    def update_step(
        self,
        step_id: str,
        output_data: dict[str, Any],
        duration_ms: float = 0.0,
    ) -> None:
        """Update a step with output data.

        Args:
            step_id: ID of the step to update.
            output_data: Output data to set.
            duration_ms: Duration of the step.
        """
        for step in self.state.steps:
            if step.id == step_id:
                step.output_data = output_data
                step.duration_ms = duration_ms
                break

    def add_sub_queries(self, queries: list[dict[str, Any]]) -> None:
        """Add sub-queries from planning.

        Args:
            queries: List of sub-query dictionaries.
        """
        for q in queries:
            sub_query = SubQuery(
                query=q.get("query", ""),
                priority=q.get("priority", 1),
            )
            self.state.sub_queries.append(sub_query)

    def add_clarifying_questions(self, questions: list[str]) -> None:
        """Add clarifying questions.

        Args:
            questions: List of clarifying questions.
        """
        self.state.clarifying_questions.extend(questions)

    def add_search_results(self, results: list[SearchResult]) -> None:
        """Add search results.

        Args:
            results: Search results to add.
        """
        self.state.retrieved_chunks.extend(results)
        self.search_count += 1
        self.total_results_fetched += len(results)

    def set_draft_response(self, response: str) -> None:
        """Set the draft response."""
        self.state.draft_response = response

    def set_final_response(self, response: str, citations: list[Citation]) -> None:
        """Set the final response with citations.

        Args:
            response: Final response text.
            citations: Citations for the response.
        """
        self.state.final_response = response
        self.state.citations = citations

    def mark_complete(self, error: Optional[str] = None) -> None:
        """Mark the execution as complete.

        Args:
            error: Optional error message.
        """
        self.state.completed_at = datetime.utcnow()
        self.state.error = error

    def needs_clarification(self) -> bool:
        """Check if clarifying questions were generated."""
        return len(self.state.clarifying_questions) > 0

    def has_sub_queries(self) -> bool:
        """Check if sub-queries exist."""
        return len(self.state.sub_queries) > 0

    def get_unanswered_sub_queries(self) -> list[SubQuery]:
        """Get sub-queries that haven't been answered yet."""
        return [sq for sq in self.state.sub_queries if not sq.answered]

    def mark_sub_query_answered(self, query: str, results: list[SearchResult]) -> None:
        """Mark a sub-query as answered.

        Args:
            query: The query that was answered.
            results: Results for this query.
        """
        for sq in self.state.sub_queries:
            if sq.query == query:
                sq.answered = True
                sq.results = results
                break

    def get_all_results(self) -> list[SearchResult]:
        """Get all retrieved results."""
        return self.state.retrieved_chunks

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            **self.state.to_dict(),
            "max_loops": self.max_loops,
            "verification_count": self.verification_count,
            "search_count": self.search_count,
            "total_results_fetched": self.total_results_fetched,
        }

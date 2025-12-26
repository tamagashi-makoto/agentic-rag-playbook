"""Agentic-specific evaluation metrics."""

from typing import Any

from app.common.logging_config import get_logger
from app.common.types import AgentPhase
from app.agent.state import AgentContext

logger = get_logger(__name__)


class AgenticMetricsCalculator:
    """Calculates agentic-specific metrics for RAG evaluation."""

    def calculate(self, context: AgentContext) -> dict[str, float]:
        """Calculate all agentic metrics."""
        return {
            "decomposition_quality": self._calc_decomposition_quality(context),
            "sub_query_count": len(context.state.sub_queries),
            "redundancy": self._calc_redundancy(context),
            "retrieval_efficiency": self._calc_retrieval_efficiency(context),
            "avg_results_per_search": self._calc_avg_results(context),
            "verification_trigger_rate": self._calc_verification_rate(context),
            "citation_density": self._calc_citation_density(context),
        }

    def _calc_decomposition_quality(self, context: AgentContext) -> float:
        """Calculate quality of query decomposition (0-1)."""
        sub_queries = context.state.sub_queries
        if not sub_queries:
            return 0.5  # Single query, neutral score

        # More sub-queries up to a point is better
        count_score = min(len(sub_queries) / 3, 1.0)

        # Low redundancy is better
        redundancy = self._calc_redundancy(context)
        redundancy_score = 1 - redundancy

        # Completion rate
        answered = sum(1 for sq in sub_queries if sq.answered)
        completion_rate = answered / len(sub_queries) if sub_queries else 0

        quality = (count_score + redundancy_score + completion_rate) / 3
        return round(quality, 2)

    def _calc_redundancy(self, context: AgentContext) -> float:
        """Calculate redundancy among sub-queries (0-1)."""
        sub_queries = context.state.sub_queries
        if len(sub_queries) <= 1:
            return 0.0

        queries = [sq.query.lower() for sq in sub_queries]
        total_pairs = 0
        similar_pairs = 0

        for i, q1 in enumerate(queries):
            for q2 in queries[i + 1:]:
                total_pairs += 1
                words1 = set(q1.split())
                words2 = set(q2.split())
                if words1 and words2:
                    overlap = len(words1 & words2) / min(len(words1), len(words2))
                    if overlap > 0.5:
                        similar_pairs += 1

        return similar_pairs / total_pairs if total_pairs > 0 else 0.0

    def _calc_retrieval_efficiency(self, context: AgentContext) -> float:
        """Calculate retrieval efficiency (0-1)."""
        if context.search_count == 0:
            return 0.0

        results = context.total_results_fetched
        searches = context.search_count

        # Efficiency is high when fewer searches give good results
        avg = results / searches if searches > 0 else 0
        efficiency = min(avg / 5, 1.0)  # Normalize to expected 5 results

        # Penalize excessive searches
        if searches > context.max_loops:
            efficiency *= 0.8

        return round(efficiency, 2)

    def _calc_avg_results(self, context: AgentContext) -> float:
        """Calculate average results per search."""
        if context.search_count == 0:
            return 0.0
        return round(context.total_results_fetched / context.search_count, 1)

    def _calc_verification_rate(self, context: AgentContext) -> float:
        """Calculate rate of verification triggering re-retrieval."""
        verify_steps = [s for s in context.state.steps if s.phase == AgentPhase.VERIFY]
        if not verify_steps:
            return 0.0

        # Check if any verification led to re-retrieval
        retrieval_after_verify = 0
        for i, step in enumerate(context.state.steps):
            if step.phase == AgentPhase.VERIFY:
                # Check if next step is RETRIEVE
                if i + 1 < len(context.state.steps):
                    if context.state.steps[i + 1].phase == AgentPhase.RETRIEVE:
                        retrieval_after_verify += 1

        return round(retrieval_after_verify / len(verify_steps), 2) if verify_steps else 0.0

    def _calc_citation_density(self, context: AgentContext) -> float:
        """Calculate citations per character in response."""
        response = context.state.final_response or ""
        citations = len(context.state.citations)

        if not response:
            return 0.0

        return round(citations / len(response), 4)

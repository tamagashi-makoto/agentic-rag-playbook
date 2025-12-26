"""Retriever agent component."""

import time
from typing import Any

from app.common.logging_config import get_logger
from app.common.types import AgentPhase, SearchResult
from app.agent.state import AgentContext
from app.agent.tools import retrieve

logger = get_logger(__name__)


class RetrieverAgent:
    """Handles the retrieval phase of the agent."""

    def __init__(self, top_k: int = 5):
        """Initialize the retriever agent.

        Args:
            top_k: Default number of results to retrieve per query.
        """
        self.top_k = top_k

    async def retrieve(self, context: AgentContext) -> list[SearchResult]:
        """Execute retrieval for all sub-queries.

        Args:
            context: Agent context with sub-queries.

        Returns:
            List of all search results.
        """
        start_time = time.time()

        # Get unanswered sub-queries
        sub_queries = context.get_unanswered_sub_queries()

        if not sub_queries:
            # If no sub-queries, use original query
            sub_queries = [
                type("SubQuery", (), {"query": context.state.original_query, "priority": 1})()
            ]

        # Create step
        step = context.add_step(
            phase=AgentPhase.RETRIEVE,
            input_data={
                "sub_queries": [sq.query for sq in sub_queries],
            },
        )

        all_results = []
        seen_ids = set()

        for sq in sub_queries:
            try:
                # Call retrieve tool
                results_data = retrieve(query=sq.query, top_k=self.top_k)

                # Convert to SearchResult objects and deduplicate
                from app.common.types import Chunk, SearchResult as SR

                query_results = []
                for r in results_data:
                    if r["chunk_id"] in seen_ids:
                        continue
                    seen_ids.add(r["chunk_id"])

                    chunk = Chunk(
                        id=r["chunk_id"],
                        content=r["content"],
                        document_id="",  # Not available from tool
                        source=r["source"],
                        chunk_index=0,
                        metadata={"page": r.get("page")},
                    )
                    result = SR(chunk=chunk, score=r["score"])
                    query_results.append(result)
                    all_results.append(result)

                # Mark sub-query as answered
                if hasattr(sq, "query"):
                    context.mark_sub_query_answered(sq.query, query_results)

                logger.debug(
                    "Sub-query retrieved",
                    query=sq.query[:50] if hasattr(sq, "query") else "default",
                    results=len(query_results),
                )

            except Exception as e:
                logger.error(
                    "Retrieval failed for sub-query",
                    query=sq.query if hasattr(sq, "query") else "default",
                    error=str(e),
                )

        # Add results to context
        context.add_search_results(all_results)

        # Update step
        duration_ms = (time.time() - start_time) * 1000
        context.update_step(
            step.id,
            {
                "results_count": len(all_results),
                "sources": list(set(r.chunk.source for r in all_results)),
            },
            duration_ms,
        )

        logger.info(
            "Retrieval complete",
            total_results=len(all_results),
            queries_processed=len(sub_queries),
        )

        return all_results

    def format_context(self, results: list[SearchResult], max_length: int = 4000) -> str:
        """Format search results as context for the LLM.

        Args:
            results: Search results.
            max_length: Maximum context length.

        Returns:
            Formatted context string.
        """
        if not results:
            return "No relevant documents found."

        context_parts = []
        current_length = 0

        for i, result in enumerate(results, 1):
            entry = f"[{i}] Source: {result.chunk.source}"
            if result.chunk.metadata.get("page"):
                entry += f" (Page {result.chunk.metadata['page']})"
            entry += f"\n{result.chunk.content}\n"

            if current_length + len(entry) > max_length:
                break

            context_parts.append(entry)
            current_length += len(entry)

        return "\n---\n".join(context_parts)

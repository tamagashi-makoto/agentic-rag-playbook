"""Retriever module with top-k, score threshold, and MMR support."""

from typing import Optional

import numpy as np

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.common.types import SearchResult
from app.rag.embeddings import EmbeddingService, get_embedding_service
from app.rag.vectordb import VectorDB, get_vector_db

logger = get_logger(__name__)


class Retriever:
    """Handles document retrieval with various strategies."""

    def __init__(
        self,
        vector_db: VectorDB | None = None,
        embedding_service: EmbeddingService | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        use_mmr: bool | None = None,
        mmr_lambda: float | None = None,
    ):
        """Initialize the retriever.

        Args:
            vector_db: Vector database instance. Uses default if None.
            embedding_service: Embedding service. Uses default if None.
            top_k: Number of results to retrieve. Uses config default if None.
            score_threshold: Minimum score threshold. Uses config default if None.
            use_mmr: Whether to use MMR for diversity. Uses config default if None.
            mmr_lambda: MMR lambda parameter. Uses config default if None.
        """
        settings = get_settings()

        self.vector_db = vector_db or get_vector_db()
        self.embedding_service = embedding_service or get_embedding_service()
        self.top_k = top_k if top_k is not None else settings.retrieval_top_k
        self.score_threshold = (
            score_threshold
            if score_threshold is not None
            else settings.retrieval_score_threshold
        )
        self.use_mmr = use_mmr if use_mmr is not None else settings.retrieval_use_mmr
        self.mmr_lambda = (
            mmr_lambda if mmr_lambda is not None else settings.retrieval_mmr_lambda
        )

        # Try to load existing index
        self.vector_db.load()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        use_mmr: bool | None = None,
    ) -> list[SearchResult]:
        """Retrieve relevant documents for a query.

        Args:
            query: Search query.
            top_k: Override default top_k.
            score_threshold: Override default score threshold.
            use_mmr: Override default MMR setting.

        Returns:
            List of search results.
        """
        k = top_k or self.top_k
        threshold = score_threshold if score_threshold is not None else self.score_threshold
        mmr = use_mmr if use_mmr is not None else self.use_mmr

        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query)

        # If using MMR, fetch more candidates first
        fetch_k = k * 3 if mmr else k

        # Search vector DB
        results = self.vector_db.search(
            query_embedding=query_embedding,
            top_k=fetch_k,
            score_threshold=threshold,
        )

        if not results:
            logger.debug("No results found", query=query[:100])
            return []

        # Apply MMR if enabled
        if mmr and len(results) > k:
            results = self._apply_mmr(query_embedding, results, k)

        # Ensure we don't return more than requested
        results = results[:k]

        logger.debug(
            "Retrieved documents",
            query=query[:100],
            count=len(results),
            top_score=results[0].score if results else 0,
        )

        return results

    def _apply_mmr(
        self,
        query_embedding: np.ndarray,
        results: list[SearchResult],
        k: int,
    ) -> list[SearchResult]:
        """Apply Maximal Marginal Relevance for diversity.

        MMR = λ * sim(query, doc) - (1-λ) * max(sim(doc, selected_docs))

        Args:
            query_embedding: Query embedding vector.
            results: Candidate results.
            k: Number of results to select.

        Returns:
            Diverse subset of results.
        """
        if len(results) <= k:
            return results

        # Get embeddings for all candidates
        candidate_embeddings = np.array(
            [
                self.embedding_service.embed_text(r.chunk.content)
                for r in results
            ]
        )

        # Normalize embeddings
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        candidate_norms = candidate_embeddings / np.linalg.norm(
            candidate_embeddings, axis=1, keepdims=True
        )

        # Calculate query similarities
        query_sims = np.dot(candidate_norms, query_norm)

        # Select documents using MMR
        selected_indices: list[int] = []
        remaining_indices = list(range(len(results)))

        while len(selected_indices) < k and remaining_indices:
            best_score = float("-inf")
            best_idx = -1

            for idx in remaining_indices:
                # Query similarity term
                query_sim = query_sims[idx]

                # Max similarity to already selected
                if selected_indices:
                    selected_embeddings = candidate_norms[selected_indices]
                    doc_sims = np.dot(selected_embeddings, candidate_norms[idx])
                    max_doc_sim = np.max(doc_sims)
                else:
                    max_doc_sim = 0

                # MMR score
                mmr_score = (
                    self.mmr_lambda * query_sim
                    - (1 - self.mmr_lambda) * max_doc_sim
                )

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx >= 0:
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)

        return [results[i] for i in selected_indices]

    def multi_query_retrieve(
        self,
        queries: list[str],
        top_k: int | None = None,
        deduplicate: bool = True,
    ) -> list[SearchResult]:
        """Retrieve documents for multiple queries.

        Args:
            queries: List of search queries.
            top_k: Top-k per query.
            deduplicate: Whether to remove duplicate chunks.

        Returns:
            Combined and optionally deduplicated results.
        """
        k = top_k or self.top_k
        all_results: list[SearchResult] = []
        seen_ids: set[str] = set()

        for query in queries:
            results = self.retrieve(query, top_k=k)
            for result in results:
                if deduplicate and result.chunk.id in seen_ids:
                    continue
                seen_ids.add(result.chunk.id)
                all_results.append(result)

        # Sort by score and limit
        all_results.sort(key=lambda r: r.score, reverse=True)

        logger.debug(
            "Multi-query retrieval",
            query_count=len(queries),
            total_results=len(all_results),
        )

        return all_results

"""Vector database implementations (FAISS and Chroma)."""

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.common.types import Chunk, SearchResult
from app.rag.embeddings import EmbeddingService

logger = get_logger(__name__)


class VectorDB(ABC):
    """Abstract base class for vector databases."""

    @abstractmethod
    def add_chunks(
        self, chunks: list[Chunk], embedding_service: EmbeddingService
    ) -> None:
        """Add chunks to the vector database.

        Args:
            chunks: List of chunks to add.
            embedding_service: Service to generate embeddings.
        """
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Search for similar chunks.

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of results to return.
            score_threshold: Minimum similarity score.

        Returns:
            List of search results.
        """
        pass

    @abstractmethod
    def save(self) -> None:
        """Persist the vector database to disk."""
        pass

    @abstractmethod
    def load(self) -> bool:
        """Load the vector database from disk.

        Returns:
            True if successful, False otherwise.
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all data from the vector database."""
        pass

    @property
    @abstractmethod
    def count(self) -> int:
        """Get the number of items in the database."""
        pass


class FAISSVectorDB(VectorDB):
    """FAISS-based vector database implementation."""

    def __init__(self, index_path: str | None = None):
        """Initialize FAISS vector database.

        Args:
            index_path: Path to store the index. Uses config default if None.
        """
        settings = get_settings()
        self.index_path = Path(index_path or settings.faiss_index_path)
        self.index = None
        self.chunks: list[Chunk] = []
        self._embedding_dim: int | None = None

    def _ensure_index(self, embedding_dim: int) -> None:
        """Ensure the FAISS index exists.

        Args:
            embedding_dim: Dimension of embeddings.
        """
        if self.index is None:
            try:
                import faiss

                self._embedding_dim = embedding_dim
                # Use IndexFlatIP for inner product (cosine similarity with normalized vectors)
                self.index = faiss.IndexFlatIP(embedding_dim)
                logger.info("Created new FAISS index", dim=embedding_dim)
            except ImportError:
                logger.error("faiss-cpu not installed. Install with: pip install faiss-cpu")
                raise

    def add_chunks(
        self, chunks: list[Chunk], embedding_service: EmbeddingService
    ) -> None:
        """Add chunks to the FAISS index."""
        if not chunks:
            return

        # Generate embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = embedding_service.embed_texts(texts)

        # Normalize for cosine similarity
        faiss = self._import_faiss()
        faiss.normalize_L2(embeddings)

        # Ensure index exists
        self._ensure_index(embeddings.shape[1])

        # Add to index
        self.index.add(embeddings)
        self.chunks.extend(chunks)

        logger.info(
            "Added chunks to FAISS",
            count=len(chunks),
            total=len(self.chunks),
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Search for similar chunks in FAISS."""
        if self.index is None or self.index.ntotal == 0:
            logger.warning("FAISS index is empty")
            return []

        faiss = self._import_faiss()

        # Normalize query embedding
        query = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)

        # Search
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue

            # Convert inner product to similarity score (0-1 for normalized vectors)
            similarity = float(score)

            if score_threshold is not None and similarity < score_threshold:
                continue

            chunk = self.chunks[idx]
            results.append(SearchResult(chunk=chunk, score=similarity))

        return results

    def save(self) -> None:
        """Save FAISS index and chunks to disk."""
        if self.index is None:
            logger.warning("No index to save")
            return

        faiss = self._import_faiss()

        # Create directory
        self.index_path.mkdir(parents=True, exist_ok=True)

        # Save index
        index_file = self.index_path / "index.faiss"
        faiss.write_index(self.index, str(index_file))

        # Save chunks metadata
        chunks_file = self.index_path / "chunks.json"
        chunks_data = [
            {
                "id": c.id,
                "content": c.content,
                "document_id": c.document_id,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "metadata": c.metadata,
            }
            for c in self.chunks
        ]
        with open(chunks_file, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)

        logger.info(
            "Saved FAISS index",
            path=str(self.index_path),
            chunks=len(self.chunks),
        )

    def load(self) -> bool:
        """Load FAISS index and chunks from disk."""
        faiss = self._import_faiss()

        index_file = self.index_path / "index.faiss"
        chunks_file = self.index_path / "chunks.json"

        if not index_file.exists() or not chunks_file.exists():
            logger.info("No existing FAISS index found")
            return False

        try:
            # Load index
            self.index = faiss.read_index(str(index_file))
            self._embedding_dim = self.index.d

            # Load chunks
            with open(chunks_file, "r", encoding="utf-8") as f:
                chunks_data = json.load(f)

            self.chunks = [
                Chunk(
                    id=c["id"],
                    content=c["content"],
                    document_id=c["document_id"],
                    source=c["source"],
                    chunk_index=c["chunk_index"],
                    metadata=c.get("metadata", {}),
                )
                for c in chunks_data
            ]

            logger.info(
                "Loaded FAISS index",
                path=str(self.index_path),
                chunks=len(self.chunks),
            )
            return True

        except Exception as e:
            logger.error("Failed to load FAISS index", error=str(e))
            return False

    def clear(self) -> None:
        """Clear the FAISS index."""
        self.index = None
        self.chunks = []
        logger.info("Cleared FAISS index")

    @property
    def count(self) -> int:
        """Get number of items in the index."""
        return len(self.chunks)

    def _import_faiss(self):
        """Import and return faiss module."""
        try:
            import faiss

            return faiss
        except ImportError:
            logger.error("faiss-cpu not installed")
            raise


class ChromaVectorDB(VectorDB):
    """Chroma-based vector database implementation."""

    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str | None = None,
    ):
        """Initialize Chroma vector database.

        Args:
            persist_directory: Path to store the database. Uses config default if None.
            collection_name: Name of the collection. Uses config default if None.
        """
        settings = get_settings()
        self.persist_directory = persist_directory or settings.chroma_persist_directory
        self.collection_name = collection_name or settings.chroma_collection_name
        self._client = None
        self._collection = None

    @property
    def client(self):
        """Lazy load Chroma client."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings

                self._client = chromadb.Client(
                    Settings(
                        persist_directory=self.persist_directory,
                        anonymized_telemetry=False,
                    )
                )
                logger.info(
                    "Initialized Chroma client",
                    persist_dir=self.persist_directory,
                )
            except ImportError:
                logger.error("chromadb not installed. Install with: pip install chromadb")
                raise
        return self._client

    @property
    def collection(self):
        """Get or create the collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "Got Chroma collection",
                name=self.collection_name,
                count=self._collection.count(),
            )
        return self._collection

    def add_chunks(
        self, chunks: list[Chunk], embedding_service: EmbeddingService
    ) -> None:
        """Add chunks to Chroma."""
        if not chunks:
            return

        # Generate embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = embedding_service.embed_texts(texts)

        # Prepare data for Chroma
        ids = [chunk.id for chunk in chunks]
        documents = texts
        metadatas = [
            {
                "document_id": chunk.document_id,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
                **{k: str(v) for k, v in chunk.metadata.items()},
            }
            for chunk in chunks
        ]

        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
        )

        logger.info(
            "Added chunks to Chroma",
            count=len(chunks),
            total=self.collection.count(),
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Search for similar chunks in Chroma."""
        if self.collection.count() == 0:
            logger.warning("Chroma collection is empty")
            return []

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                # Chroma returns distances; convert to similarity
                distance = results["distances"][0][i] if results["distances"] else 0
                similarity = 1 - distance  # For cosine distance

                if score_threshold is not None and similarity < score_threshold:
                    continue

                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                content = results["documents"][0][i] if results["documents"] else ""

                chunk = Chunk(
                    id=chunk_id,
                    content=content,
                    document_id=metadata.get("document_id", ""),
                    source=metadata.get("source", ""),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    metadata={
                        k: v
                        for k, v in metadata.items()
                        if k not in {"document_id", "source", "chunk_index"}
                    },
                )
                search_results.append(SearchResult(chunk=chunk, score=similarity))

        return search_results

    def save(self) -> None:
        """Persist Chroma to disk."""
        # Chroma auto-persists, but we can force it
        if self._client is not None:
            try:
                self._client.persist()
                logger.info("Persisted Chroma database")
            except AttributeError:
                # Newer versions of Chroma auto-persist
                pass

    def load(self) -> bool:
        """Load Chroma from disk."""
        try:
            # Just accessing the collection will load it
            _ = self.collection
            return self.collection.count() > 0
        except Exception as e:
            logger.error("Failed to load Chroma", error=str(e))
            return False

    def clear(self) -> None:
        """Clear the Chroma collection."""
        try:
            self.client.delete_collection(self.collection_name)
            self._collection = None
            logger.info("Cleared Chroma collection")
        except Exception as e:
            logger.warning("Failed to clear Chroma collection", error=str(e))

    @property
    def count(self) -> int:
        """Get number of items in the collection."""
        return self.collection.count()


def get_vector_db() -> VectorDB:
    """Get a vector database instance based on configuration.

    Returns:
        VectorDB instance (FAISS or Chroma).
    """
    settings = get_settings()

    if settings.vector_db_type == "chroma":
        return ChromaVectorDB()
    else:
        return FAISSVectorDB()

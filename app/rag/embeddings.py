"""Embedding service using sentence-transformers."""

from functools import lru_cache
from typing import Union

import numpy as np

from app.common.config import get_settings
from app.common.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Handles text embedding using sentence-transformers."""

    def __init__(self, model_name: str | None = None):
        """Initialize the embedding service.

        Args:
            model_name: Name of the sentence-transformers model.
                       Uses config default if None.
        """
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._model = None

    @property
    def model(self):
        """Lazy load the embedding model."""
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self):
        """Load the sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model", model=self.model_name)
            model = SentenceTransformer(self.model_name)
            logger.info(
                "Embedding model loaded",
                model=self.model_name,
                embedding_dim=model.get_sentence_embedding_dimension(),
            )
            return model
        except ImportError:
            logger.error(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
            raise
        except Exception as e:
            logger.error("Failed to load embedding model", error=str(e))
            raise

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector as numpy array.
        """
        return self.model.encode(text, convert_to_numpy=True)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.

        Returns:
            Matrix of embedding vectors (num_texts x embedding_dim).
        """
        if not texts:
            return np.array([])

        logger.debug("Embedding texts", count=len(texts))
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100,
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a search query.

        Some models have different encodings for queries vs documents.
        This method allows for that distinction.

        Args:
            query: Query text to embed.

        Returns:
            Query embedding vector.
        """
        # For most sentence-transformers models, query and doc embeddings are the same
        return self.embed_text(query)

    @property
    def embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Get a cached embedding service instance."""
    return EmbeddingService()

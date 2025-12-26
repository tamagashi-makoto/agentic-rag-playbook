"""Text chunking module with RecursiveCharacterTextSplitter-like functionality."""

import re
from typing import Callable

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.common.types import Chunk, Document

logger = get_logger(__name__)


class TextChunker:
    """Recursive character text splitter implementation."""

    DEFAULT_SEPARATORS = [
        "\n\n",  # Paragraph breaks
        "\n",  # Line breaks
        ". ",  # Sentence ends
        "! ",
        "? ",
        "; ",  # Clause breaks
        ", ",  # Phrase breaks
        " ",  # Word breaks
        "",  # Character-level (last resort)
    ]

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
        length_function: Callable[[str], int] | None = None,
    ):
        """Initialize the chunker.

        Args:
            chunk_size: Maximum size of each chunk. Uses config default if None.
            chunk_overlap: Overlap between chunks. Uses config default if None.
            separators: List of separators to try, in order. Uses defaults if None.
            length_function: Function to measure text length. Defaults to len().
        """
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.length_function = length_function or len

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a document into chunks.

        Args:
            document: Document to chunk.

        Returns:
            List of Chunk objects.
        """
        text = document.content
        chunks = self._split_text(text)

        result = []
        for i, chunk_text in enumerate(chunks):
            # Try to extract page number from content if it's a PDF
            page_num = self._extract_page_number(chunk_text, document)

            chunk = Chunk.create(
                content=chunk_text,
                document_id=document.id,
                source=document.source,
                chunk_index=i,
                page=page_num,
                **document.metadata,
            )
            result.append(chunk)

        logger.debug(
            "Chunked document",
            source=document.source,
            chunk_count=len(result),
        )
        return result

    def _split_text(self, text: str) -> list[str]:
        """Recursively split text into chunks.

        Args:
            text: Text to split.

        Returns:
            List of text chunks.
        """
        return self._split_text_recursive(text, self.separators)

    def _split_text_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the given separators.

        Args:
            text: Text to split.
            separators: Separators to try, in order.

        Returns:
            List of text chunks.
        """
        # Base case: text is short enough
        if self.length_function(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # Try each separator
        separator = separators[0] if separators else ""
        remaining_separators = separators[1:] if len(separators) > 1 else [""]

        # Split by the current separator
        if separator:
            splits = text.split(separator)
        else:
            # Character-level split
            splits = list(text)

        # Merge splits into chunks
        chunks = []
        current_chunk: list[str] = []
        current_length = 0

        for split in splits:
            split_length = self.length_function(split)

            # If this single split is too long, recursively split it
            if split_length > self.chunk_size:
                # First, finish the current chunk if any
                if current_chunk:
                    chunk_text = separator.join(current_chunk)
                    chunks.append(chunk_text.strip())
                    current_chunk = []
                    current_length = 0

                # Recursively split the oversized piece
                sub_chunks = self._split_text_recursive(split, remaining_separators)
                chunks.extend(sub_chunks)
                continue

            # Calculate new length with separator
            new_length = current_length + split_length
            if current_chunk:
                new_length += len(separator)

            # Check if adding this split would exceed the limit
            if new_length > self.chunk_size and current_chunk:
                # Finish current chunk
                chunk_text = separator.join(current_chunk)
                chunks.append(chunk_text.strip())

                # Start new chunk with overlap
                overlap_chunks = self._get_overlap_chunks(
                    current_chunk, separator
                )
                current_chunk = overlap_chunks
                current_length = self.length_function(separator.join(current_chunk))

            # Add split to current chunk
            current_chunk.append(split)
            current_length = self.length_function(separator.join(current_chunk))

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = separator.join(current_chunk)
            if chunk_text.strip():
                chunks.append(chunk_text.strip())

        return chunks

    def _get_overlap_chunks(
        self, chunks: list[str], separator: str
    ) -> list[str]:
        """Get chunks to include for overlap.

        Args:
            chunks: Current list of splits.
            separator: Separator used between splits.

        Returns:
            Splits to include as overlap in the next chunk.
        """
        if not self.chunk_overlap or not chunks:
            return []

        overlap_chunks = []
        overlap_length = 0

        # Work backwards through chunks
        for chunk in reversed(chunks):
            chunk_len = len(chunk) + (len(separator) if overlap_chunks else 0)
            if overlap_length + chunk_len > self.chunk_overlap:
                break
            overlap_chunks.insert(0, chunk)
            overlap_length += chunk_len

        return overlap_chunks

    def _extract_page_number(self, chunk_text: str, document: Document) -> int | None:
        """Try to extract page number from chunk text.

        Args:
            chunk_text: The chunk text.
            document: Original document.

        Returns:
            Page number if found, None otherwise.
        """
        # Look for [Page N] markers from PDF extraction
        match = re.search(r"\[Page (\d+)\]", chunk_text)
        if match:
            return int(match.group(1))
        return None

    def chunk_text(self, text: str) -> list[str]:
        """Simple method to chunk raw text.

        Args:
            text: Text to chunk.

        Returns:
            List of text chunks.
        """
        return self._split_text(text)

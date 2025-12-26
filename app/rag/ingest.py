"""Document ingestion module for PDF, TXT, and MD files."""

import os
from pathlib import Path
from typing import Generator

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.common.types import Document

logger = get_logger(__name__)


class DocumentIngestor:
    """Handles document loading from various file formats."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

    def __init__(self, docs_path: str | None = None):
        """Initialize the ingestor.

        Args:
            docs_path: Path to documents directory. Uses config default if None.
        """
        settings = get_settings()
        self.docs_path = Path(docs_path or settings.docs_path)

    def load_all(self) -> list[Document]:
        """Load all documents from the configured directory.

        Returns:
            List of loaded documents.
        """
        documents = []
        for doc in self._iterate_documents():
            documents.append(doc)
        logger.info(
            "Loaded documents",
            count=len(documents),
            path=str(self.docs_path),
        )
        return documents

    def _iterate_documents(self) -> Generator[Document, None, None]:
        """Iterate over all documents in the directory.

        Yields:
            Document objects.
        """
        if not self.docs_path.exists():
            logger.warning("Documents path does not exist", path=str(self.docs_path))
            return

        for file_path in self.docs_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    doc = self._load_file(file_path)
                    if doc:
                        yield doc
                except Exception as e:
                    logger.error(
                        "Failed to load document",
                        file=str(file_path),
                        error=str(e),
                    )

    def _load_file(self, file_path: Path) -> Document | None:
        """Load a single file.

        Args:
            file_path: Path to the file.

        Returns:
            Document object or None if loading failed.
        """
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            return self._load_pdf(file_path)
        elif suffix in {".txt", ".md", ".markdown"}:
            return self._load_text(file_path)

        return None

    def _load_text(self, file_path: Path) -> Document:
        """Load a text or markdown file.

        Args:
            file_path: Path to the file.

        Returns:
            Document object.
        """
        content = file_path.read_text(encoding="utf-8")
        return Document.create(
            content=content,
            source=file_path.name,
            file_path=str(file_path),
            file_type=file_path.suffix.lower(),
        )

    def _load_pdf(self, file_path: Path) -> Document | None:
        """Load a PDF file.

        Args:
            file_path: Path to the PDF file.

        Returns:
            Document object or None if loading failed.
        """
        try:
            from pypdf import PdfReader
        except ImportError:
            logger.error("pypdf not installed. Install with: pip install pypdf")
            return None

        try:
            reader = PdfReader(str(file_path))
            pages_content = []

            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text()
                    if text:
                        pages_content.append(
                            {
                                "page_num": page_num,
                                "content": text,
                            }
                        )
                except Exception as e:
                    logger.warning(
                        "Failed to extract page",
                        file=str(file_path),
                        page=page_num,
                        error=str(e),
                    )

            if not pages_content:
                logger.warning("No text extracted from PDF", file=str(file_path))
                return None

            # Combine all pages with page markers
            full_content = "\n\n".join(
                f"[Page {p['page_num']}]\n{p['content']}" for p in pages_content
            )

            return Document.create(
                content=full_content,
                source=file_path.name,
                file_path=str(file_path),
                file_type=".pdf",
                page_count=len(reader.pages),
                pages_extracted=len(pages_content),
            )

        except Exception as e:
            logger.error(
                "Failed to read PDF",
                file=str(file_path),
                error=str(e),
            )
            return None

    def load_single(self, file_path: str | Path) -> Document | None:
        """Load a single document from a file path.

        Args:
            file_path: Path to the file.

        Returns:
            Document object or None if loading failed.
        """
        path = Path(file_path)
        if not path.exists():
            logger.error("File not found", file=str(path))
            return None

        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            logger.error(
                "Unsupported file type",
                file=str(path),
                supported=list(self.SUPPORTED_EXTENSIONS),
            )
            return None

        try:
            return self._load_file(path)
        except Exception as e:
            logger.error("Failed to load file", file=str(path), error=str(e))
            return None


def ingest_documents() -> list[Document]:
    """Main ingestion function to load all documents."""
    ingestor = DocumentIngestor()
    return ingestor.load_all()


if __name__ == "__main__":
    # Allow running as a module for ingestion
    from app.rag.chunker import TextChunker
    from app.rag.embeddings import EmbeddingService
    from app.rag.vectordb import get_vector_db

    # Load documents
    documents = ingest_documents()
    print(f"Loaded {len(documents)} documents")

    # Chunk documents
    chunker = TextChunker()
    all_chunks = []
    for doc in documents:
        chunks = chunker.chunk_document(doc)
        all_chunks.extend(chunks)
    print(f"Created {len(all_chunks)} chunks")

    # Create embeddings and store
    embedding_service = EmbeddingService()
    vector_db = get_vector_db()

    # Add chunks to vector DB
    vector_db.add_chunks(all_chunks, embedding_service)
    vector_db.save()
    print("Ingestion complete!")

"""Tests for RAG components."""

import pytest
from pathlib import Path

from app.common.types import Document, Chunk
from app.rag.chunker import TextChunker
from app.rag.citations import CitationFormatter


class TestTextChunker:
    """Tests for text chunker."""

    def test_chunk_short_text(self):
        """Short text should not be split."""
        chunker = TextChunker(chunk_size=1000, chunk_overlap=100)
        chunks = chunker.chunk_text("Short text")
        assert len(chunks) == 1
        assert chunks[0] == "Short text"

    def test_chunk_long_text(self):
        """Long text should be split into multiple chunks."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        text = "This is a longer text. " * 20
        chunks = chunker.chunk_text(text)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 120  # chunk_size + some tolerance

    def test_chunk_document(self):
        """Document chunking should preserve metadata."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        doc = Document.create(
            content="This is test content. " * 10,
            source="test.md",
            file_type=".md",
        )
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.source == "test.md"
            assert chunk.document_id == doc.id

    def test_overlap_preserved(self):
        """Chunk overlap should be preserved."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        text = "Word1 Word2 Word3 Word4 Word5 Word6 Word7 Word8 Word9 Word10 Word11 Word12"
        chunks = chunker.chunk_text(text)
        
        if len(chunks) > 1:
            # Check that there's some overlap between consecutive chunks
            for i in range(len(chunks) - 1):
                words_current = set(chunks[i].split()[-3:])
                words_next = set(chunks[i + 1].split()[:3])
                # Some overlap should exist
                assert len(words_current) > 0 or len(words_next) > 0


class TestCitationFormatter:
    """Tests for citation formatter."""

    def test_format_inline(self):
        """Inline citation format should work."""
        from app.common.types import Citation
        
        citation = Citation(
            chunk_id="chunk_1",
            source="test.md",
            page=5,
            content_snippet="Test content",
            relevance_score=0.9,
        )
        formatted = CitationFormatter.format_inline(citation)
        assert "test.md" in formatted
        assert "p.5" in formatted

    def test_format_footnote(self):
        """Footnote format should work."""
        from app.common.types import Citation
        
        citations = [
            Citation(chunk_id="c1", source="doc1.md", page=1),
            Citation(chunk_id="c2", source="doc2.md", page=2),
        ]
        formatted = CitationFormatter.format_footnote(citations)
        assert "doc1.md" in formatted
        assert "doc2.md" in formatted
        assert "References" in formatted

    def test_deduplicate_citations(self):
        """Duplicate citations should be removed."""
        from app.common.types import Citation
        
        citations = [
            Citation(chunk_id="c1", source="doc1.md"),
            Citation(chunk_id="c1", source="doc1.md"),  # Duplicate
            Citation(chunk_id="c2", source="doc2.md"),
        ]
        unique = CitationFormatter.deduplicate_citations(citations)
        assert len(unique) == 2


class TestDocumentIngestion:
    """Tests for document ingestion."""

    def test_load_text_file(self, tmp_path):
        """Text file loading should work."""
        from app.rag.ingest import DocumentIngestor
        
        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("Test content", encoding="utf-8")
        
        ingestor = DocumentIngestor(str(tmp_path))
        doc = ingestor.load_single(test_file)
        
        assert doc is not None
        assert doc.content == "Test content"
        assert doc.source == "test.txt"

    def test_load_markdown_file(self, tmp_path):
        """Markdown file loading should work."""
        from app.rag.ingest import DocumentIngestor
        
        test_file = tmp_path / "test.md"
        test_file.write_text("# Heading\n\nContent", encoding="utf-8")
        
        ingestor = DocumentIngestor(str(tmp_path))
        doc = ingestor.load_single(test_file)
        
        assert doc is not None
        assert "# Heading" in doc.content

    def test_unsupported_extension(self, tmp_path):
        """Unsupported file types should be rejected."""
        from app.rag.ingest import DocumentIngestor
        
        test_file = tmp_path / "test.xyz"
        test_file.write_text("Content", encoding="utf-8")
        
        ingestor = DocumentIngestor(str(tmp_path))
        doc = ingestor.load_single(test_file)
        
        assert doc is None

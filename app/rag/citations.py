"""Citation formatting utilities."""

from app.common.types import Citation, SearchResult


class CitationFormatter:
    """Formats citations for display in responses."""

    @staticmethod
    def format_inline(citation: Citation) -> str:
        """Format a citation for inline use in text.

        Args:
            citation: Citation to format.

        Returns:
            Formatted citation string like [source.pdf, p.5, chunk:abc123].
        """
        return citation.format()

    @staticmethod
    def format_footnote(citations: list[Citation], include_snippets: bool = True) -> str:
        """Format citations as footnotes.

        Args:
            citations: List of citations.
            include_snippets: Whether to include content snippets.

        Returns:
            Formatted footnotes section.
        """
        if not citations:
            return ""

        lines = ["", "---", "**References:**", ""]

        for i, citation in enumerate(citations, 1):
            line = f"{i}. **{citation.source}**"
            if citation.page is not None:
                line += f" (Page {citation.page})"
            line += f" [Chunk: {citation.chunk_id}]"

            if citation.relevance_score > 0:
                line += f" (Relevance: {citation.relevance_score:.2f})"

            lines.append(line)

            if include_snippets and citation.content_snippet:
                snippet = citation.content_snippet.strip()
                if len(snippet) > 200:
                    snippet = snippet[:197] + "..."
                lines.append(f"   > {snippet}")
                lines.append("")

        return "\n".join(lines)

    @staticmethod
    def format_structured(citations: list[Citation]) -> list[dict]:
        """Format citations as structured data.

        Args:
            citations: List of citations.

        Returns:
            List of citation dictionaries.
        """
        return [
            {
                "id": c.chunk_id,
                "source": c.source,
                "page": c.page,
                "snippet": c.content_snippet,
                "relevance": c.relevance_score,
            }
            for c in citations
        ]

    @staticmethod
    def extract_citations(results: list[SearchResult]) -> list[Citation]:
        """Extract citations from search results.

        Args:
            results: Search results.

        Returns:
            List of citations.
        """
        return [result.citation for result in results]

    @staticmethod
    def deduplicate_citations(citations: list[Citation]) -> list[Citation]:
        """Remove duplicate citations.

        Args:
            citations: List of citations.

        Returns:
            Deduplicated list.
        """
        seen = set()
        unique = []
        for citation in citations:
            if citation.chunk_id not in seen:
                seen.add(citation.chunk_id)
                unique.append(citation)
        return unique

    @classmethod
    def format_response_with_citations(
        cls,
        response: str,
        citations: list[Citation],
        style: str = "footnote",
    ) -> str:
        """Format a response with citations appended.

        Args:
            response: The main response text.
            citations: Citations to include.
            style: Citation style ('footnote' or 'inline').

        Returns:
            Response with citations.
        """
        unique_citations = cls.deduplicate_citations(citations)

        if style == "inline":
            # Append inline citations at the end
            citation_refs = ", ".join(c.format() for c in unique_citations[:5])
            if len(unique_citations) > 5:
                citation_refs += f" (+{len(unique_citations) - 5} more)"
            return f"{response}\n\nSources: {citation_refs}"
        else:
            # Append as footnotes
            footnotes = cls.format_footnote(unique_citations)
            return f"{response}{footnotes}"

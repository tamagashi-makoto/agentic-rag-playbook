"""Agent tools for retrieval, summarization, and verification."""

import json
from typing import Any, Callable

from app.common.logging_config import get_logger
from app.common.types import SearchResult, VerificationResult
from app.llm.base import ToolDefinition
from app.rag.retriever import Retriever
from app.rag.embeddings import get_embedding_service

logger = get_logger(__name__)

# Global retriever instance (lazy loaded)
_retriever = None


def get_retriever() -> Retriever:
    """Get or create the retriever instance."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def retrieve(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve relevant documents for a query.

    Args:
        query: Search query.
        top_k: Number of results to return.

    Returns:
        List of search result dictionaries.
    """
    retriever = get_retriever()
    results = retriever.retrieve(query, top_k=top_k)

    logger.info("Tool: retrieve", query=query[:50], results=len(results))

    return [
        {
            "chunk_id": r.chunk.id,
            "content": r.chunk.content,
            "source": r.chunk.source,
            "score": r.score,
            "page": r.chunk.metadata.get("page"),
        }
        for r in results
    ]


def summarize(text: str, max_length: int = 200) -> str:
    """Summarize a piece of text.

    This is a simple extractive summarizer. For production,
    you might want to use the LLM for abstractive summarization.

    Args:
        text: Text to summarize.
        max_length: Maximum length of summary.

    Returns:
        Summary string.
    """
    if len(text) <= max_length:
        return text

    # Simple extractive: take first sentences up to max_length
    sentences = text.replace("\n", " ").split(". ")
    summary_parts = []
    current_length = 0

    for sentence in sentences:
        if current_length + len(sentence) + 2 <= max_length:
            summary_parts.append(sentence)
            current_length += len(sentence) + 2
        else:
            break

    summary = ". ".join(summary_parts)
    if summary and not summary.endswith("."):
        summary += "."

    logger.debug("Tool: summarize", input_length=len(text), output_length=len(summary))

    return summary if summary else text[:max_length] + "..."


def judge_faithfulness(answer: str, sources: list[str]) -> dict[str, Any]:
    """Judge whether an answer is faithful to the sources.

    This is a simplified heuristic-based checker.
    For production, use an LLM-based approach.

    Args:
        answer: The generated answer.
        sources: List of source texts.

    Returns:
        Faithfulness judgment dictionary.
    """
    if not sources:
        return {
            "is_faithful": False,
            "confidence": 0.0,
            "issues": ["No sources provided"],
            "coverage": 0.0,
        }

    # Combine sources
    combined_sources = " ".join(sources).lower()
    answer_lower = answer.lower()

    # Simple heuristics:
    # 1. Check if key terms from answer appear in sources
    answer_words = set(answer_lower.split())
    source_words = set(combined_sources.split())

    # Remove common words
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
                  "have", "has", "had", "do", "does", "did", "will", "would", "could",
                  "should", "may", "might", "must", "shall", "can", "to", "of", "in",
                  "for", "on", "with", "at", "by", "from", "as", "into", "through",
                  "and", "or", "but", "if", "then", "else", "when", "where", "why",
                  "how", "all", "each", "every", "both", "few", "more", "most", "other",
                  "some", "such", "no", "not", "only", "same", "so", "than", "too",
                  "very", "just", "also", "now", "here", "there", "this", "that"}

    answer_keywords = answer_words - stop_words
    source_keywords = source_words - stop_words

    if not answer_keywords:
        coverage = 1.0
    else:
        overlap = answer_keywords & source_keywords
        coverage = len(overlap) / len(answer_keywords)

    # Determine faithfulness
    is_faithful = coverage >= 0.5
    confidence = min(coverage + 0.2, 1.0)  # Add base confidence

    issues = []
    if coverage < 0.3:
        issues.append("Low coverage of answer terms in sources")
    if coverage < 0.5:
        issues.append("Some claims may not be supported by sources")

    result = {
        "is_faithful": is_faithful,
        "confidence": round(confidence, 2),
        "coverage": round(coverage, 2),
        "issues": issues,
    }

    logger.debug(
        "Tool: judge_faithfulness",
        is_faithful=is_faithful,
        confidence=confidence,
    )

    return result


def propose_followups(context: str) -> list[str]:
    """Propose follow-up questions based on context.

    Args:
        context: Current context/conversation.

    Returns:
        List of suggested follow-up questions.
    """
    # Simple template-based follow-ups
    followups = [
        "この内容についてさらに詳しく教えてください。",
        "具体的な実装例はありますか？",
        "関連する他のトピックは何ですか？",
    ]

    logger.debug("Tool: propose_followups", count=len(followups))

    return followups


# Tool definitions for LLM
TOOL_DEFINITIONS = [
    ToolDefinition(
        name="retrieve",
        description="Search for relevant documents in the knowledge base. Use this to find information related to a query.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to find relevant documents",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default: 5)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        function=retrieve,
    ),
    ToolDefinition(
        name="summarize",
        description="Summarize a piece of text to a shorter form.",
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to summarize",
                },
                "max_length": {
                    "type": "integer",
                    "description": "Maximum length of the summary (default: 200)",
                    "default": 200,
                },
            },
            "required": ["text"],
        },
        function=summarize,
    ),
    ToolDefinition(
        name="judge_faithfulness",
        description="Check if an answer is faithful to and supported by the source documents.",
        parameters={
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "The answer to verify",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of source texts to check against",
                },
            },
            "required": ["answer", "sources"],
        },
        function=judge_faithfulness,
    ),
    ToolDefinition(
        name="propose_followups",
        description="Propose follow-up questions based on the current context.",
        parameters={
            "type": "object",
            "properties": {
                "context": {
                    "type": "string",
                    "description": "The current conversation or context",
                },
            },
            "required": ["context"],
        },
        function=propose_followups,
    ),
]


def get_tool_definitions() -> list[ToolDefinition]:
    """Get all available tool definitions."""
    return TOOL_DEFINITIONS


def get_tool_by_name(name: str) -> ToolDefinition | None:
    """Get a tool definition by name.

    Args:
        name: Tool name.

    Returns:
        ToolDefinition or None if not found.
    """
    for tool in TOOL_DEFINITIONS:
        if tool.name == name:
            return tool
    return None


def execute_tool(name: str, arguments: dict[str, Any]) -> Any:
    """Execute a tool by name with given arguments.

    Args:
        name: Tool name.
        arguments: Tool arguments.

    Returns:
        Tool result.

    Raises:
        ValueError: If tool not found.
    """
    tool = get_tool_by_name(name)
    if tool is None:
        raise ValueError(f"Unknown tool: {name}")

    logger.info("Executing tool", name=name, args=list(arguments.keys()))

    try:
        result = tool.function(**arguments)
        return result
    except Exception as e:
        logger.error("Tool execution failed", name=name, error=str(e))
        raise

"""Faithfulness evaluation for RAG responses."""

from app.common.logging_config import get_logger

logger = get_logger(__name__)


class FaithfulnessEvaluator:
    """Evaluates if responses are faithful to source documents."""

    STOP_WORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "to", "of", "in",
        "for", "on", "with", "at", "by", "from", "as", "into", "through",
        "and", "or", "but", "if", "then", "else", "when", "where", "why",
        "how", "all", "each", "every", "both", "few", "more", "most", "other",
        "some", "such", "no", "not", "only", "same", "so", "than", "too",
        "very", "just", "also", "now", "this", "that", "these", "those",
    }

    def evaluate(self, response: str, sources: list[str]) -> float:
        """Evaluate faithfulness of response to sources.

        Returns a score between 0 and 1.
        """
        if not response or not sources:
            return 0.0

        # Combine sources
        combined = " ".join(sources).lower()
        response_lower = response.lower()

        # Extract keywords
        response_words = set(response_lower.split()) - self.STOP_WORDS
        source_words = set(combined.split()) - self.STOP_WORDS

        if not response_words:
            return 1.0

        # Calculate overlap
        overlap = response_words & source_words
        coverage = len(overlap) / len(response_words)

        # Boost score slightly (base confidence)
        score = min(coverage + 0.15, 1.0)

        logger.debug("Faithfulness evaluated", coverage=coverage, score=score)
        return round(score, 2)

    def identify_unsupported_claims(self, response: str, sources: list[str]) -> list[str]:
        """Identify parts of response not supported by sources."""
        if not response or not sources:
            return []

        combined = " ".join(sources).lower()
        sentences = response.replace("\n", " ").split(". ")
        unsupported = []

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            words = set(sentence.lower().split()) - self.STOP_WORDS
            if not words:
                continue
            source_words = set(combined.split())
            overlap = words & source_words
            if len(overlap) / len(words) < 0.3:
                unsupported.append(sentence)

        return unsupported

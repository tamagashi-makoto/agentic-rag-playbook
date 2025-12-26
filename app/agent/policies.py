"""Agent policies for safety and control."""

from dataclasses import dataclass
from typing import Set

from app.common.config import get_settings
from app.common.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class AgentPolicies:
    """Policies governing agent behavior."""

    # Maximum number of loops
    max_loops: int = 3

    # Maximum input size in characters
    max_input_size: int = 10000

    # Timeout in seconds
    timeout_seconds: int = 120

    # Allowed tools
    allowed_tools: Set[str] = None

    # Maximum sub-queries per planning phase
    max_sub_queries: int = 5

    # Maximum clarifying questions
    max_clarifying_questions: int = 3

    # Minimum confidence for verification pass
    min_verification_confidence: float = 0.7

    # Enable verification loop
    enable_verification: bool = True

    def __post_init__(self):
        """Initialize default allowed tools."""
        if self.allowed_tools is None:
            self.allowed_tools = {
                "retrieve",
                "summarize",
                "judge_faithfulness",
                "propose_followups",
            }

    @classmethod
    def from_settings(cls) -> "AgentPolicies":
        """Create policies from settings."""
        settings = get_settings()
        return cls(
            max_loops=settings.agent_max_loops,
            max_input_size=settings.agent_max_input_size,
            timeout_seconds=settings.agent_timeout,
        )

    def validate_input(self, query: str) -> tuple[bool, str]:
        """Validate user input against policies.

        Args:
            query: User's query.

        Returns:
            Tuple of (is_valid, error_message).
        """
        if not query or not query.strip():
            return False, "Query cannot be empty"

        if len(query) > self.max_input_size:
            return False, f"Query exceeds maximum size of {self.max_input_size} characters"

        return True, ""

    def is_tool_allowed(self, tool_name: str) -> bool:
        """Check if a tool is allowed.

        Args:
            tool_name: Name of the tool.

        Returns:
            True if allowed, False otherwise.
        """
        return tool_name in self.allowed_tools

    def should_continue_loop(self, current_loop: int) -> bool:
        """Check if agent should continue looping.

        Args:
            current_loop: Current loop count.

        Returns:
            True if should continue, False if limit reached.
        """
        if current_loop >= self.max_loops:
            logger.warning(
                "Max loop limit reached",
                current=current_loop,
                max=self.max_loops,
            )
            return False
        return True

    def limit_sub_queries(self, sub_queries: list) -> list:
        """Limit the number of sub-queries.

        Args:
            sub_queries: List of sub-queries.

        Returns:
            Limited list of sub-queries.
        """
        if len(sub_queries) > self.max_sub_queries:
            logger.info(
                "Limiting sub-queries",
                original=len(sub_queries),
                limit=self.max_sub_queries,
            )
            return sub_queries[: self.max_sub_queries]
        return sub_queries

    def limit_clarifying_questions(self, questions: list) -> list:
        """Limit the number of clarifying questions.

        Args:
            questions: List of questions.

        Returns:
            Limited list of questions.
        """
        if len(questions) > self.max_clarifying_questions:
            return questions[: self.max_clarifying_questions]
        return questions

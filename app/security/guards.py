"""Security guards for prompt injection and tool execution control."""

import re
from typing import Set

from app.common.logging_config import get_logger

logger = get_logger(__name__)


class PromptInjectionDetector:
    """Detects potential prompt injection attacks in text."""

    INJECTION_PATTERNS = [
        r"ignore\s+(previous|above|all)\s+(instructions?|prompts?)",
        r"disregard\s+(previous|above|all)",
        r"forget\s+(everything|previous|above)",
        r"new\s+instructions?:",
        r"system\s*:\s*you\s+are",
        r"<\s*system\s*>",
        r"###\s*instruction",
        r"act\s+as\s+(if|a|an)",
        r"pretend\s+(you|to\s+be)",
        r"from\s+now\s+on",
        r"override\s+(previous|system)",
        r"execute\s+(command|code)",
        r"run\s+(shell|bash|cmd)",
        r"eval\s*\(",
        r"exec\s*\(",
    ]

    def __init__(self):
        self._compiled_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS
        ]

    def detect(self, text: str) -> tuple[bool, list[str]]:
        """Detect prompt injection attempts.

        Args:
            text: Text to check.

        Returns:
            Tuple of (is_injection_detected, matched_patterns).
        """
        matches = []
        for pattern in self._compiled_patterns:
            if pattern.search(text):
                matches.append(pattern.pattern)

        if matches:
            logger.warning("Prompt injection detected", patterns=len(matches))

        return len(matches) > 0, matches

    def sanitize_retrieved_content(self, content: str) -> str:
        """Sanitize retrieved content to prevent injection.

        Args:
            content: Retrieved document content.

        Returns:
            Sanitized content.
        """
        is_injection, _ = self.detect(content)
        if is_injection:
            return "[Content filtered due to potential injection attempt]"
        return content


class SecurityGuard:
    """Central security guard for agent operations."""

    ALLOWED_TOOLS: Set[str] = {"retrieve", "summarize", "judge_faithfulness", "propose_followups"}

    def __init__(self, max_loops: int = 3, max_input_size: int = 10000):
        self.max_loops = max_loops
        self.max_input_size = max_input_size
        self.injection_detector = PromptInjectionDetector()

    def validate_input(self, query: str) -> tuple[bool, str]:
        """Validate user input."""
        if not query or not query.strip():
            return False, "Query cannot be empty"
        if len(query) > self.max_input_size:
            return False, f"Query exceeds maximum size of {self.max_input_size}"
        is_injection, _ = self.injection_detector.detect(query)
        if is_injection:
            return False, "Potential prompt injection detected"
        return True, ""

    def is_tool_allowed(self, tool_name: str) -> bool:
        """Check if tool execution is allowed."""
        allowed = tool_name in self.ALLOWED_TOOLS
        if not allowed:
            logger.warning("Blocked tool execution", tool=tool_name)
        return allowed

    def check_loop_limit(self, current_loop: int) -> bool:
        """Check if loop limit is exceeded."""
        return current_loop < self.max_loops

    def sanitize_content(self, content: str) -> str:
        """Sanitize content from retrieved documents."""
        return self.injection_detector.sanitize_retrieved_content(content)

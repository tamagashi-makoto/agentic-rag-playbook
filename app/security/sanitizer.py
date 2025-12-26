"""Input sanitization utilities."""

import re
from typing import Any

from app.common.logging_config import get_logger

logger = get_logger(__name__)


class InputSanitizer:
    """Sanitizes user inputs and masks sensitive data."""

    SENSITIVE_PATTERNS = [
        (r"(?i)(api[_-]?key|apikey)\s*[:=]\s*['\"]?([a-zA-Z0-9_-]{20,})['\"]?", r"\1=***MASKED***"),
        (r"(?i)(password|passwd|pwd)\s*[:=]\s*['\"]?([^\s'\"]+)['\"]?", r"\1=***MASKED***"),
        (r"(?i)(secret|token)\s*[:=]\s*['\"]?([a-zA-Z0-9_-]{20,})['\"]?", r"\1=***MASKED***"),
        (r"(?i)(bearer\s+)([a-zA-Z0-9_.-]+)", r"\1***MASKED***"),
        (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "***EMAIL***"),
    ]

    def __init__(self, max_length: int = 10000):
        self.max_length = max_length
        self._compiled_patterns = [
            (re.compile(p), r) for p, r in self.SENSITIVE_PATTERNS
        ]

    def sanitize(self, text: str) -> str:
        """Sanitize input text."""
        if not text:
            return ""
        if len(text) > self.max_length:
            text = text[:self.max_length]
            logger.warning("Input truncated", original_length=len(text))
        for pattern, replacement in self._compiled_patterns:
            text = pattern.sub(replacement, text)
        return text

    def mask_for_logging(self, data: dict[str, Any]) -> dict[str, Any]:
        """Mask sensitive fields in a dictionary for logging."""
        sensitive_keys = {"api_key", "apikey", "password", "secret", "token", "auth"}
        
        def mask_value(key: str, value: Any) -> Any:
            if isinstance(value, dict):
                return {k: mask_value(k, v) for k, v in value.items()}
            if isinstance(value, str):
                if any(s in key.lower() for s in sensitive_keys):
                    return "***MASKED***" if len(value) > 0 else ""
                return self.sanitize(value)
            return value
        
        return {k: mask_value(k, v) for k, v in data.items()}

"""Base LLM class and interfaces."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class ToolDefinition:
    """Definition of a tool that can be called by the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., Any]


@dataclass
class LLMResponse:
    """Response from an LLM call."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    raw_response: Any = None

    @property
    def has_tool_calls(self) -> bool:
        """Check if response contains tool calls."""
        return len(self.tool_calls) > 0


class BaseLLM(ABC):
    """Abstract base class for LLM implementations."""

    def __init__(self, model: str | None = None, **kwargs: Any):
        """Initialize the LLM.

        Args:
            model: Model name/identifier.
            **kwargs: Additional configuration.
        """
        self.model = model
        self.config = kwargs

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional parameters.

        Returns:
            LLMResponse object.
        """
        pass

    @abstractmethod
    async def generate_with_tools(
        self,
        prompt: str,
        tools: list[ToolDefinition],
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response with tool calling capability.

        Args:
            prompt: User prompt.
            tools: Available tool definitions.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional parameters.

        Returns:
            LLMResponse object, potentially with tool_calls.
        """
        pass

    def format_messages(
        self,
        prompt: str,
        system_prompt: str | None = None,
        context: str | None = None,
    ) -> list[dict[str, str]]:
        """Format messages for the LLM.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.
            context: Additional context to include.

        Returns:
            List of message dictionaries.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_content = prompt
        if context:
            user_content = f"Context:\n{context}\n\nUser Query:\n{prompt}"

        messages.append({"role": "user", "content": user_content})

        return messages

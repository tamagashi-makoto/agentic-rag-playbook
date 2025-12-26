"""Anthropic Claude LLM implementation."""

from typing import Any

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.llm.base import BaseLLM, LLMResponse, ToolDefinition

logger = get_logger(__name__)


class AnthropicLLM(BaseLLM):
    """Anthropic Claude API LLM implementation."""

    def __init__(self, model: str | None = None, **kwargs: Any):
        """Initialize Anthropic LLM.

        Args:
            model: Model name (e.g., 'claude-3-sonnet-20240229').
            **kwargs: Additional configuration.
        """
        settings = get_settings()
        model = model or settings.anthropic_model
        super().__init__(model=model, **kwargs)

        self.api_key = settings.anthropic_api_key
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        self._client = None

    @property
    def client(self):
        """Lazy load Anthropic client."""
        if self._client is None:
            try:
                from anthropic import AsyncAnthropic

                self._client = AsyncAnthropic(api_key=self.api_key)
                logger.info("Initialized Anthropic client", model=self.model)
            except ImportError:
                raise ImportError(
                    "anthropic package not installed. Install with: pip install anthropic"
                )
        return self._client

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response using Claude."""
        messages = [{"role": "user", "content": prompt}]

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt or "",
            messages=messages,
            temperature=temperature,
            **kwargs,
        )

        content = ""
        for block in response.content:
            if block.type == "text":
                content += block.text

        return LLMResponse(
            content=content,
            model=response.model,
            finish_reason=response.stop_reason or "stop",
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
            },
            raw_response=response,
        )

    async def generate_with_tools(
        self,
        prompt: str,
        tools: list[ToolDefinition],
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response with tool use."""
        messages = [{"role": "user", "content": prompt}]

        # Convert tools to Anthropic format
        anthropic_tools = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools
        ]

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt or "",
            messages=messages,
            tools=anthropic_tools if anthropic_tools else None,
            temperature=temperature,
            **kwargs,
        )

        content = ""
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "arguments": block.input,
                })

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=response.model,
            finish_reason="tool_calls" if tool_calls else (response.stop_reason or "stop"),
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
            },
            raw_response=response,
        )

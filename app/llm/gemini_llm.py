"""Google Gemini LLM implementation."""

from typing import Any

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.llm.base import BaseLLM, LLMResponse, ToolDefinition

logger = get_logger(__name__)


class GeminiLLM(BaseLLM):
    """Google Gemini API LLM implementation."""

    def __init__(self, model: str | None = None, **kwargs: Any):
        """Initialize Gemini LLM.

        Args:
            model: Model name (e.g., 'gemini-pro').
            **kwargs: Additional configuration.
        """
        settings = get_settings()
        model = model or settings.gemini_model
        super().__init__(model=model, **kwargs)

        self.api_key = settings.google_api_key
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        self._model_instance = None

    @property
    def model_instance(self):
        """Lazy load Gemini model."""
        if self._model_instance is None:
            try:
                import google.generativeai as genai

                genai.configure(api_key=self.api_key)
                self._model_instance = genai.GenerativeModel(self.model)
                logger.info("Initialized Gemini client", model=self.model)
            except ImportError:
                raise ImportError(
                    "google-generativeai package not installed. "
                    "Install with: pip install google-generativeai"
                )
        return self._model_instance

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response using Gemini."""
        import google.generativeai as genai

        # Combine system prompt with user prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        response = await self.model_instance.generate_content_async(
            full_prompt,
            generation_config=generation_config,
        )

        return LLMResponse(
            content=response.text,
            model=self.model,
            finish_reason="stop",
            usage={},  # Gemini doesn't provide token counts in the same way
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
        """Generate a response with function calling.

        Note: Gemini function calling has different formatting.
        For simplicity, we use prompt-based tool calling here.
        """
        import google.generativeai as genai

        # Build tool descriptions into prompt
        tool_descriptions = []
        for tool in tools:
            tool_descriptions.append(
                f"- {tool.name}: {tool.description}"
            )

        tool_prompt = """Available tools:
{}

If you need to use a tool, respond with a JSON object:
{{"tool_call": {{"name": "tool_name", "arguments": {{...}}}}}}

Otherwise, respond normally.
""".format("\n".join(tool_descriptions))

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{tool_prompt}\n\n{prompt}"
        else:
            full_prompt = f"{tool_prompt}\n\n{prompt}"

        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        response = await self.model_instance.generate_content_async(
            full_prompt,
            generation_config=generation_config,
        )

        content = response.text

        # Try to parse tool calls from response
        tool_calls = []
        try:
            import json
            import re

            # Look for JSON tool call in response
            json_match = re.search(r'\{"tool_call":\s*\{[^}]+\}\}', content)
            if json_match:
                parsed = json.loads(json_match.group())
                if "tool_call" in parsed:
                    tc = parsed["tool_call"]
                    tool_calls.append({
                        "id": f"call_{hash(content) % 10000}",
                        "name": tc["name"],
                        "arguments": tc.get("arguments", {}),
                    })
                    # Remove tool call from content
                    content = content.replace(json_match.group(), "").strip()
        except (json.JSONDecodeError, KeyError):
            pass

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            model=self.model,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage={},
            raw_response=response,
        )

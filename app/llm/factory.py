"""LLM factory for creating LLM instances."""

from functools import lru_cache

from app.common.config import get_settings
from app.common.logging_config import get_logger
from app.llm.base import BaseLLM

logger = get_logger(__name__)


def get_llm(provider: str | None = None) -> BaseLLM:
    """Get an LLM instance based on the provider.

    Args:
        provider: LLM provider name. Uses config default if None.
                 Options: 'stub', 'openai', 'gemini', 'anthropic'

    Returns:
        BaseLLM instance.

    Raises:
        ValueError: If provider is unknown.
    """
    settings = get_settings()
    provider = provider or settings.llm_provider

    logger.info("Creating LLM instance", provider=provider)

    if provider == "stub":
        from app.llm.stub import StubLLM

        return StubLLM()

    elif provider == "openai":
        from app.llm.openai_llm import OpenAILLM

        return OpenAILLM()

    elif provider == "gemini":
        from app.llm.gemini_llm import GeminiLLM

        return GeminiLLM()

    elif provider == "anthropic":
        from app.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM()

    else:
        raise ValueError(
            f"Unknown LLM provider: {provider}. "
            f"Valid options: stub, openai, gemini, anthropic"
        )


@lru_cache(maxsize=1)
def get_default_llm() -> BaseLLM:
    """Get a cached default LLM instance."""
    return get_llm()

import os

from app.config import Settings
from app.llm.base import LLM


def build_llm(s: Settings) -> LLM:
    provider = s.llm_provider
    if provider == "auto":
        provider = "anthropic" if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") else "mock"
    if provider == "anthropic":
        from app.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM(s.llm_model, s.llm_effort)
    from app.llm.mock_llm import MockLLM

    return MockLLM()

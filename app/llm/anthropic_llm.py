from __future__ import annotations

from typing import Iterator

import anthropic

from app.llm.base import Delta, LLMError, LLMEvent, Usage


class AnthropicLLM:
    def __init__(self, model: str, effort: str, client: anthropic.Anthropic | None = None):
        self.model, self.effort = model, effort
        self.name = f"anthropic:{model}"
        # max_retries handles 429/5xx/connection resets with backoff inside the SDK.
        self._client = client or anthropic.Anthropic(max_retries=3, timeout=120.0)

    def stream(self, system: str, messages: list[dict], max_tokens: int) -> Iterator[LLMEvent]:
        try:
            with self._client.messages.stream(
                model=self.model, max_tokens=max_tokens, system=system, messages=messages,
                output_config={"effort": self.effort},
            ) as s:
                for text in s.text_stream:
                    yield Delta(text)
                final = s.get_final_message()
        except anthropic.AuthenticationError as e:
            raise LLMError("The server's Anthropic credentials were rejected. Check ANTHROPIC_API_KEY.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("The model is rate-limited right now. Please retry in a moment.") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the model API. Please retry.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"The model API returned an error ({e.status_code}).") from e
        yield Usage(final.usage.input_tokens, final.usage.output_tokens, final.stop_reason, final.model)

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol


class LLMError(RuntimeError):
    """Failure with a message that is safe to show to the end user."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None
    model: str = ""


@dataclass
class Delta:
    text: str


LLMEvent = Delta | Usage


class LLM(Protocol):
    name: str

    def stream(self, system: str, messages: list[dict], max_tokens: int) -> Iterator[LLMEvent]:
        """Yield Delta(text) chunks, then exactly one Usage at the end."""
        ...

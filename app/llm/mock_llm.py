"""Offline stand-in for the LLM: an *extractive* answer built from the retrieved chunks.

Used for tests, CI, and demo mode when no API key is configured. It is intentionally obvious
that it isn't a real model, and it exercises the whole pipeline (citations, guardrails,
streaming, UI) deterministically.
"""
from __future__ import annotations

import re
from typing import Iterator

from app.llm.base import Delta, LLMEvent, Usage

_CHUNK = re.compile(r'<chunk id="([^"]+)" section="([^"]*)">\n(.*?)\n</chunk>', re.S)


class MockLLM:
    name = "mock"

    def stream(self, system: str, messages: list[dict], max_tokens: int) -> Iterator[LLMEvent]:
        last = messages[-1]["content"]
        chunks = _CHUNK.findall(last)
        if not chunks:
            text = "I couldn't find anything relevant in the uploaded documents. [[NO_EVIDENCE]]"
        else:
            lines = ["**Demo mode - no LLM API key configured.** Here are the most relevant excerpts I retrieved "
                     "(a real model would synthesise an answer from them):", ""]
            for cid, section, body in chunks[:6]:
                first = next((ln.strip(" -•*") for ln in body.split("\n") if ln.strip()), "")
                lines.append(f"- **{section}**: {first[:160]}{"…" if len(first) > 160 else ""} [{cid}]")
            text = "\n".join(lines)
        for i in range(0, len(text), 24):
            yield Delta(text[i:i + 24])
        yield Usage(len(last) // 4, len(text) // 4, "end_turn", "mock")

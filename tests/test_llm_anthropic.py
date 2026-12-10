"""AnthropicLLM against a stubbed SDK client: verifies request shape, event translation and error mapping
without network or credentials. (A live smoke test needs a real key - see README.)"""
import anthropic
import httpx2 as httpx
import pytest

from app.llm.anthropic_llm import AnthropicLLM
from app.llm.base import Delta, LLMError, Usage


class _Final:
    class usage:
        input_tokens, output_tokens = 120, 40
    stop_reason, model = "end_turn", "claude-opus-5-5"


class _Stream:
    text_stream = iter(["Hel", "lo [R-1]"])
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def get_final_message(self): return _Final()


class _Messages:
    def __init__(self, raises=None): self.kwargs, self.raises = None, raises
    def stream(self, **kw):
        self.kwargs = kw
        if self.raises: raise self.raises
        return _Stream()


class _Client:
    def __init__(self, **kw): self.messages = _Messages(**kw)


def test_streams_deltas_then_usage():
    c = _Client()
    events = list(AnthropicLLM("claude-opus-5-5", "medium", client=c).stream("sys", [{"role": "user", "content": "q"}], 1000))
    assert [e.text for e in events if isinstance(e, Delta)] == ["Hel", "lo [R-1]"]
    u = events[-1]
    assert isinstance(u, Usage) and (u.input_tokens, u.output_tokens, u.stop_reason) == (120, 40, "end_turn")
    kw = c.messages.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "sys" and kw["output_config"] == {"effort": "medium"}
    assert "temperature" not in kw and "thinking" not in kw  # rejected / unnecessary on current models


def _status_error(cls, code):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(code, request=req), body=None)


@pytest.mark.parametrize("exc,needle", [
    (_status_error(anthropic.AuthenticationError, 401), "credentials"),
    (_status_error(anthropic.RateLimitError, 429), "rate-limited"),
    (_status_error(anthropic.InternalServerError, 500), "500"),
])
def test_errors_become_user_safe_messages(exc, needle):
    with pytest.raises(LLMError, match=needle):
        list(AnthropicLLM("m", "low", client=_Client(raises=exc)).stream("s", [], 10))

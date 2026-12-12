"""LLM access behind a small interface, so the provider can be swapped (or faked in tests).

`GeminiClient` uses the google-genai SDK. Transient failures (rate limits, overload) are retried with
exponential backoff; everything else is raised immediately.
"""
import logging
import time
from dataclasses import dataclass
from typing import Callable, Protocol, TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    def generate(self, prompt: str, *, system: str | None = None, json_output: bool = False,
                 max_output_tokens: int | None = None) -> LLMResult: ...


def call_with_retry(fn: Callable[[], T], *, is_retryable: Callable[[Exception], bool], retries: int = 4,
                    base_delay: float = 2.0, sleep: Callable[[float], None] = time.sleep) -> T:
    """Call fn(); on a retryable error wait base_delay * 2**attempt seconds and try again."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classification is delegated to is_retryable
            if attempt == retries or not is_retryable(exc):
                raise
            delay = base_delay * (2 ** attempt)
            log.warning("Retryable LLM error (%s, code=%s); retrying in %.1fs", type(exc).__name__, getattr(exc, "code", None), delay)
            sleep(delay)
    raise AssertionError("unreachable")


class GeminiClient:
    RETRYABLE_CODES = {429, 500, 502, 503, 504}

    def __init__(self, api_key: str, model: str, retries: int = 4):
        from google import genai  # lazy import

        self.model = model
        self.retries = retries
        self._client = genai.Client(api_key=api_key)

    @classmethod
    def _is_retryable(cls, exc: Exception) -> bool:
        return getattr(exc, "code", None) in cls.RETRYABLE_CODES

    def generate(self, prompt: str, *, system: str | None = None, json_output: bool = False,
                 max_output_tokens: int | None = None) -> LLMResult:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json" if json_output else None)
        response = call_with_retry(
            lambda: self._client.models.generate_content(model=self.model, contents=prompt, config=config),
            is_retryable=self._is_retryable, retries=self.retries)
        usage = getattr(response, "usage_metadata", None)
        return LLMResult(
            text=response.text or "",
            prompt_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            completion_tokens=getattr(usage, "candidates_token_count", 0) or 0)

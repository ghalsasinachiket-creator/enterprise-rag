import pytest

from app.llm import GeminiClient, call_with_retry


class Flaky:
    def __init__(self, failures, code=503):
        self.failures, self.code, self.calls = failures, code, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            err = RuntimeError("boom")
            err.code = self.code
            raise err
        return "ok"


def run(fn, retries=3):
    delays = []
    out = call_with_retry(fn, is_retryable=GeminiClient._is_retryable, retries=retries, base_delay=1, sleep=delays.append)
    return out, delays


def test_succeeds_after_transient_failures_with_exponential_backoff():
    out, delays = run(Flaky(2))
    assert out == "ok" and delays == [1, 2]


def test_gives_up_after_max_retries():
    f = Flaky(10)
    with pytest.raises(RuntimeError):
        run(f, retries=3)
    assert f.calls == 4


def test_non_retryable_error_is_raised_immediately():
    f = Flaky(10, code=400)
    with pytest.raises(RuntimeError):
        run(f)
    assert f.calls == 1

"""Integration tests: composing CircuitBreaker + RetryPolicy."""

from __future__ import annotations

import pytest

from aiobreakers import (
    BreakerConfig,
    CircuitBreaker,
    CircuitOpenError,
    RetryConfig,
    RetryExhaustedError,
    RetryPolicy,
)
from conftest import TransientError


class TestComposition:
    """Retry wrapping a circuit breaker (retry → breaker → function)."""

    def test_retry_and_breaker_sync(self) -> None:
        """Retry retries through the breaker. Breaker tracks failures."""
        breaker = CircuitBreaker("api", BreakerConfig(failure_threshold=5))
        retry = RetryPolicy(
            "api-retry", RetryConfig(max_retries=3, base_delay=0.01)
        )
        calls = 0

        @retry
        @breaker
        def flaky_call() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise TransientError("flaky")
            return "ok"

        result = flaky_call()
        assert result == "ok"
        assert calls == 3
        assert breaker.metrics.total_failures == 2
        assert breaker.metrics.total_successes == 1

    @pytest.mark.asyncio
    async def test_retry_and_breaker_async(self) -> None:
        """Async version of retry + breaker composition."""
        breaker = CircuitBreaker("api", BreakerConfig(failure_threshold=5))
        retry = RetryPolicy(
            "api-retry", RetryConfig(max_retries=3, base_delay=0.01)
        )
        calls = 0

        @retry
        @breaker
        async def flaky_call() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise TransientError("flaky")
            return "ok"

        result = await flaky_call()
        assert result == "ok"
        assert calls == 3

    def test_retry_respects_circuit_open(self) -> None:
        """When the breaker opens, retry should stop (CircuitOpenError is not retryable)."""
        breaker = CircuitBreaker("api", BreakerConfig(failure_threshold=2))
        retry = RetryPolicy(
            "api-retry",
            RetryConfig(
                max_retries=5,
                base_delay=0.01,
                retryable_exceptions=(TransientError,),
            ),
        )

        @retry
        @breaker
        def always_fail() -> None:
            raise TransientError("down")

        # The breaker trips after 2 failures. On attempt 3 the breaker is open
        # and raises CircuitOpenError (not a TransientError), so retry stops.
        with pytest.raises(CircuitOpenError):
            always_fail()

        assert breaker.is_open
        assert breaker.metrics.total_failures == 2

    def test_breaker_inside_retry_with_exhaustion(self) -> None:
        """When retryable_exceptions includes CircuitOpenError, retry exhausts."""
        breaker = CircuitBreaker("api", BreakerConfig(failure_threshold=1))
        retry = RetryPolicy(
            "api-retry",
            RetryConfig(
                max_retries=2,
                base_delay=0.01,
                retryable_exceptions=(TransientError, CircuitOpenError),
            ),
        )

        @retry
        @breaker
        def always_fail() -> None:
            raise TransientError("down")

        with pytest.raises(RetryExhaustedError):
            always_fail()


class TestHooksComposed:
    """Event hooks fire correctly in composed scenarios."""

    def test_both_hooks_fire(self) -> None:
        breaker_events: list[str] = []
        retry_events: list[tuple[int, str]] = []

        breaker = CircuitBreaker("api", BreakerConfig(failure_threshold=5))
        breaker.on_failure(lambda b: breaker_events.append("breaker_fail"))
        breaker.on_success(lambda b: breaker_events.append("breaker_ok"))

        retry = RetryPolicy(
            "api-retry", RetryConfig(max_retries=3, base_delay=0.01)
        )
        retry.on_retry(lambda a, e, d: retry_events.append((a, str(e))))

        calls = 0

        @retry
        @breaker
        def flaky_call() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise TransientError("flaky")
            return "ok"

        result = flaky_call()
        assert result == "ok"

        # Breaker saw 2 failures + 1 success
        assert breaker_events.count("breaker_fail") == 2
        assert breaker_events.count("breaker_ok") == 1

        # Retry retried 2 times
        assert len(retry_events) == 2


class TestMetricsComposed:
    """Metrics are correct in composed scenarios."""

    def test_both_metrics_correct(self) -> None:
        breaker = CircuitBreaker("api", BreakerConfig(failure_threshold=10))
        retry = RetryPolicy(
            "api-retry", RetryConfig(max_retries=3, base_delay=0.01)
        )
        calls = 0

        @retry
        @breaker
        def flaky_call() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise TransientError("flaky")
            return "ok"

        flaky_call()

        bm = breaker.get_metrics()
        rm = retry.get_metrics()

        assert bm["total_calls"] == 3
        assert bm["total_failures"] == 2
        assert bm["total_successes"] == 1

        assert rm["total_retries"] == 2
        assert rm["total_exhausted"] == 0


class TestImports:
    """Public API import tests."""

    def test_all_public_exports_importable(self) -> None:
        import aiobreakers

        assert hasattr(aiobreakers, "CircuitBreaker")
        assert hasattr(aiobreakers, "CircuitState")
        assert hasattr(aiobreakers, "BreakerConfig")
        assert hasattr(aiobreakers, "BreakerMetrics")
        assert hasattr(aiobreakers, "CircuitOpenError")
        assert hasattr(aiobreakers, "RetryPolicy")
        assert hasattr(aiobreakers, "RetryConfig")
        assert hasattr(aiobreakers, "BackoffStrategy")
        assert hasattr(aiobreakers, "RetryExhaustedError")
        assert hasattr(aiobreakers, "__version__")

    def test_version_is_string(self) -> None:
        from aiobreakers import __version__

        assert isinstance(__version__, str)
        assert "." in __version__

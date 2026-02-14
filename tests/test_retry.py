"""Tests for RetryPolicy with backoff strategies."""

from __future__ import annotations

import pytest

from aiobreakers import (
    BackoffStrategy,
    RetryConfig,
    RetryExhaustedError,
    RetryPolicy,
)
from conftest import PermanentError, TransientError

# ── Basic Retry ────────────────────────────────────────────────────────


class TestBasicRetry:
    """Core retry behavior."""

    def test_no_retry_on_success(self) -> None:
        retry = RetryPolicy("test", RetryConfig(max_retries=3))
        calls = 0

        def succeed() -> str:
            nonlocal calls
            calls += 1
            return "ok"

        result = retry.call_sync(succeed)
        assert result == "ok"
        assert calls == 1

    def test_retries_on_failure(self) -> None:
        retry = RetryPolicy(
            "test", RetryConfig(max_retries=3, base_delay=0.01, max_delay=0.01)
        )
        calls = 0

        def fail_twice() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise TransientError("not yet")
            return "ok"

        result = retry.call_sync(fail_twice)
        assert result == "ok"
        assert calls == 3

    def test_exhausts_retries(self) -> None:
        retry = RetryPolicy(
            "test", RetryConfig(max_retries=2, base_delay=0.01, max_delay=0.01)
        )

        def always_fail() -> None:
            raise TransientError("always")

        with pytest.raises(RetryExhaustedError) as exc_info:
            retry.call_sync(always_fail)

        assert exc_info.value.attempts == 3  # 1 initial + 2 retries
        assert isinstance(exc_info.value.last_exception, TransientError)

    def test_zero_retries_raises_immediately(self) -> None:
        retry = RetryPolicy("test", RetryConfig(max_retries=0))

        with pytest.raises(TransientError):
            retry.call_sync(lambda: (_ for _ in ()).throw(TransientError()))

    @pytest.mark.asyncio
    async def test_async_retry(self) -> None:
        retry = RetryPolicy(
            "test", RetryConfig(max_retries=3, base_delay=0.01, max_delay=0.01)
        )
        calls = 0

        async def fail_once() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise TransientError("first fail")
            return "ok"

        result = await retry.call_async(fail_once)
        assert result == "ok"
        assert calls == 2


# ── Decorator ──────────────────────────────────────────────────────────


class TestDecorator:
    """Decorator for sync and async functions."""

    def test_sync_decorator(self) -> None:
        retry = RetryPolicy("test", RetryConfig(max_retries=2, base_delay=0.01))
        calls = 0

        @retry
        def fragile() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise TransientError("oops")
            return "recovered"

        result = fragile()
        assert result == "recovered"
        assert calls == 2

    @pytest.mark.asyncio
    async def test_async_decorator(self) -> None:
        retry = RetryPolicy("test", RetryConfig(max_retries=2, base_delay=0.01))
        calls = 0

        @retry
        async def fragile() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise TransientError("oops")
            return "recovered"

        result = await fragile()
        assert result == "recovered"
        assert calls == 2

    def test_decorator_preserves_function_name(self) -> None:
        retry = RetryPolicy("test")

        @retry
        def my_function() -> None:
            pass

        assert my_function.__name__ == "my_function"

    @pytest.mark.asyncio
    async def test_async_decorator_preserves_function_name(self) -> None:
        retry = RetryPolicy("test")

        @retry
        async def my_async_function() -> None:
            pass

        assert my_async_function.__name__ == "my_async_function"


# ── Exception Filtering ────────────────────────────────────────────────


class TestExceptionFiltering:
    """Retryable and non-retryable exception types."""

    def test_retryable_exceptions_only_retries_listed(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                max_retries=3,
                base_delay=0.01,
                retryable_exceptions=(TransientError,),
            ),
        )

        # PermanentError not in retryable → should not retry
        with pytest.raises(PermanentError):
            retry.call_sync(lambda: (_ for _ in ()).throw(PermanentError("perm")))

    def test_retryable_exceptions_retries_listed(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                max_retries=1,
                base_delay=0.01,
                retryable_exceptions=(TransientError,),
            ),
        )
        calls = 0

        def fail_with_transient() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise TransientError("transient")
            return "ok"

        result = retry.call_sync(fail_with_transient)
        assert result == "ok"
        assert calls == 2

    def test_non_retryable_exceptions_skips_listed(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                max_retries=3,
                base_delay=0.01,
                non_retryable_exceptions=(PermanentError,),
            ),
        )

        # PermanentError in non_retryable → should not retry
        with pytest.raises(PermanentError):
            retry.call_sync(lambda: (_ for _ in ()).throw(PermanentError("perm")))

    def test_non_retryable_takes_precedence(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                max_retries=3,
                base_delay=0.01,
                retryable_exceptions=(TransientError, PermanentError),
                non_retryable_exceptions=(PermanentError,),
            ),
        )

        # PermanentError is in both → non_retryable wins
        with pytest.raises(PermanentError):
            retry.call_sync(lambda: (_ for _ in ()).throw(PermanentError("perm")))


# ── Backoff Strategies ─────────────────────────────────────────────────


class TestBackoffStrategies:
    """Delay calculation for each strategy."""

    def test_exponential_delay(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                max_retries=5,
                base_delay=1.0,
                max_delay=60.0,
                strategy=BackoffStrategy.EXPONENTIAL,
            ),
        )

        # attempt 0 → 1.0, attempt 1 → 2.0, attempt 2 → 4.0
        assert retry._calculate_delay(0) == 1.0
        assert retry._calculate_delay(1) == 2.0
        assert retry._calculate_delay(2) == 4.0
        assert retry._calculate_delay(3) == 8.0

    def test_exponential_capped_by_max_delay(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                base_delay=1.0,
                max_delay=10.0,
                strategy=BackoffStrategy.EXPONENTIAL,
            ),
        )

        assert retry._calculate_delay(10) == 10.0  # 1024 capped to 10

    def test_full_jitter_bounded(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                base_delay=1.0,
                max_delay=60.0,
                strategy=BackoffStrategy.FULL_JITTER,
            ),
        )

        for _ in range(100):
            delay = retry._calculate_delay(2)
            assert 0.0 <= delay <= 4.0  # ceiling = min(1*2^2, 60) = 4

    def test_equal_jitter_bounded(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                base_delay=1.0,
                max_delay=60.0,
                strategy=BackoffStrategy.EQUAL_JITTER,
            ),
        )

        for _ in range(100):
            delay = retry._calculate_delay(2)
            # ceiling = 4, half = 2 → range is [2, 4]
            assert 2.0 <= delay <= 4.0

    def test_decorrelated_bounded(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                base_delay=1.0,
                max_delay=60.0,
                strategy=BackoffStrategy.DECORRELATED,
            ),
        )

        for _ in range(50):
            delay = retry._calculate_delay(0)
            assert 0.0 <= delay <= 60.0


# ── Event Hooks ────────────────────────────────────────────────────────


class TestRetryHooks:
    """on_retry callback invocation."""

    def test_on_retry_fires(self) -> None:
        events: list[tuple[int, str, float]] = []
        retry = RetryPolicy(
            "test", RetryConfig(max_retries=2, base_delay=0.01)
        )
        retry.on_retry(lambda attempt, err, delay: events.append(
            (attempt, str(err), delay)
        ))

        calls = 0

        def fail_once() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise TransientError("oops")
            return "ok"

        retry.call_sync(fail_once)

        assert len(events) == 1
        assert events[0][0] == 1  # First retry
        assert "oops" in events[0][1]

    def test_on_retry_not_called_on_success(self) -> None:
        events: list[int] = []
        retry = RetryPolicy("test", RetryConfig(max_retries=3))
        retry.on_retry(lambda a, e, d: events.append(a))

        retry.call_sync(lambda: "ok")
        assert events == []

    def test_on_retry_callback_error_does_not_propagate(self) -> None:
        def bad_callback(attempt: int, err: BaseException, delay: float) -> None:
            raise RuntimeError("callback bug")

        retry = RetryPolicy(
            "test", RetryConfig(max_retries=2, base_delay=0.01)
        )
        retry.on_retry(bad_callback)

        calls = 0

        def fail_once() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise TransientError("oops")
            return "ok"

        # Should not raise despite callback error
        result = retry.call_sync(fail_once)
        assert result == "ok"

    def test_chained_on_retry(self) -> None:
        events_a: list[int] = []
        events_b: list[int] = []

        retry = (
            RetryPolicy("test", RetryConfig(max_retries=2, base_delay=0.01))
            .on_retry(lambda a, e, d: events_a.append(a))
            .on_retry(lambda a, e, d: events_b.append(a))
        )

        calls = 0

        def fail_once() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise TransientError("oops")
            return "ok"

        retry.call_sync(fail_once)
        assert events_a == [1]
        assert events_b == [1]


# ── Metrics ────────────────────────────────────────────────────────────


class TestRetryMetrics:
    """Retry metrics tracking."""

    def test_initial_metrics(self) -> None:
        retry = RetryPolicy("test")
        m = retry.get_metrics()
        assert m["name"] == "test"
        assert m["total_retries"] == 0
        assert m["total_exhausted"] == 0

    def test_metrics_after_retries(self) -> None:
        retry = RetryPolicy(
            "test", RetryConfig(max_retries=3, base_delay=0.01)
        )
        calls = 0

        def fail_twice() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise TransientError("oops")
            return "ok"

        retry.call_sync(fail_twice)

        m = retry.get_metrics()
        assert m["total_retries"] == 2

    def test_metrics_after_exhaustion(self) -> None:
        retry = RetryPolicy(
            "test", RetryConfig(max_retries=1, base_delay=0.01)
        )

        with pytest.raises(RetryExhaustedError):
            retry.call_sync(lambda: (_ for _ in ()).throw(TransientError()))

        m = retry.get_metrics()
        assert m["total_exhausted"] == 1

    def test_config_in_metrics(self) -> None:
        retry = RetryPolicy(
            "test",
            RetryConfig(
                max_retries=5,
                base_delay=2.0,
                max_delay=120.0,
                strategy=BackoffStrategy.EQUAL_JITTER,
            ),
        )
        m = retry.get_metrics()
        assert m["config"]["max_retries"] == 5
        assert m["config"]["base_delay"] == 2.0
        assert m["config"]["max_delay"] == 120.0
        assert m["config"]["strategy"] == "equal_jitter"


# ── RetryExhaustedError ───────────────────────────────────────────────


class TestRetryExhaustedError:
    """RetryExhaustedError attributes."""

    def test_error_attributes(self) -> None:
        original = TransientError("original")
        err = RetryExhaustedError(3, original)

        assert err.attempts == 3
        assert err.last_exception is original
        assert "3 attempts" in str(err)
        assert "original" in str(err)

    def test_error_chaining(self) -> None:
        retry = RetryPolicy(
            "test", RetryConfig(max_retries=1, base_delay=0.01)
        )

        with pytest.raises(RetryExhaustedError) as exc_info:
            retry.call_sync(lambda: (_ for _ in ()).throw(TransientError("root")))

        assert exc_info.value.__cause__ is not None
        assert isinstance(exc_info.value.__cause__, TransientError)

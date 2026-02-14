"""Retry policy with different backoff strategies."""

import asyncio

from aiobreakers import BackoffStrategy, RetryConfig, RetryExhaustedError, RetryPolicy


async def main() -> None:
    # Full jitter: randomized exponential backoff (recommended for most use cases)
    retry = RetryPolicy(
        "api-retry",
        RetryConfig(
            max_retries=4,
            base_delay=0.5,
            max_delay=10.0,
            strategy=BackoffStrategy.FULL_JITTER,
        ),
    )

    # Log each retry attempt
    retry.on_retry(
        lambda attempt, err, delay: print(
            f"  Retry {attempt}: {err} — waiting {delay:.2f}s"
        )
    )

    try:
        result = await retry.call_async(flaky_service)
        print(f"  Result: {result}")
    except RetryExhaustedError as e:
        print(f"  All retries exhausted: {e}")

    print(f"\nMetrics: {retry.get_metrics()}")


_call_count = 0


async def flaky_service() -> str:
    """Fails the first 3 times, succeeds on the 4th."""
    global _call_count
    _call_count += 1
    if _call_count < 4:
        raise TimeoutError(f"attempt {_call_count} timed out")
    return "success!"


if __name__ == "__main__":
    asyncio.run(main())

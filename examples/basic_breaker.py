"""Basic circuit breaker usage."""

import asyncio
import random

from aiobreakers import BreakerConfig, CircuitBreaker, CircuitOpenError


async def main() -> None:
    # Configure a breaker: trips after 3 failures, recovers after 5s
    breaker = CircuitBreaker(
        "payment-api",
        BreakerConfig(failure_threshold=3, recovery_timeout=5.0),
    )

    # Register event hooks
    breaker.on_open(lambda b: print(f"  [ALERT] {b.name} circuit OPENED"))
    breaker.on_close(lambda b: print(f"  [OK]    {b.name} circuit CLOSED"))
    breaker.on_half_open(lambda b: print(f"  [PROBE] {b.name} circuit HALF_OPEN"))

    # Simulate API calls
    for i in range(10):
        try:
            result = await breaker.call_async(unreliable_api)
            print(f"  Call {i + 1}: {result}")
        except CircuitOpenError as e:
            print(f"  Call {i + 1}: REJECTED — {e}")
        except ConnectionError as e:
            print(f"  Call {i + 1}: FAILED — {e}")

        await asyncio.sleep(0.5)

    print(f"\nMetrics: {breaker.get_metrics()}")


async def unreliable_api() -> str:
    """Simulates an API that fails ~50% of the time."""
    if random.random() < 0.5:
        raise ConnectionError("connection refused")
    return "200 OK"


if __name__ == "__main__":
    asyncio.run(main())

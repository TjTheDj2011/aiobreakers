"""Sync usage — no asyncio required."""

from aiobreakers import BreakerConfig, CircuitBreaker, RetryConfig, RetryPolicy


def main() -> None:
    breaker = CircuitBreaker("db", BreakerConfig(failure_threshold=2))
    retry = RetryPolicy("db-retry", RetryConfig(max_retries=3, base_delay=0.1))

    @retry
    @breaker
    def query_db(sql: str) -> str:
        # In real code: return db.execute(sql)
        return f"result for: {sql}"

    # Direct call
    print(query_db("SELECT 1"))

    # Context manager style
    with breaker:
        print("Inside breaker context — protected block")

    # Programmatic call
    result = retry.call_sync(lambda: "manual call")
    print(result)


if __name__ == "__main__":
    main()

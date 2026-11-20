"""Pure Functional Token Bucket Rate Limiter.

Operates deterministically by taking current timestamp as an explicit argument,
avoiding system clock side effects and guaranteeing idempotency.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimiterState:
    """Immutable state snapshot of the token bucket."""

    capacity: float
    refill_rate_per_second: float
    current_tokens: float
    last_refill_millis: int


@dataclass(frozen=True)
class ConsumptionResult:
    """Result of an attempted token consumption operation."""

    allowed: bool
    tokens_remaining: float
    next_state: RateLimiterState


class TokenBucketRateLimiter:
    """Deterministic token bucket rate limiter without system clock dependencies."""

    def __init__(self, capacity: float, refill_rate_per_second: float) -> None:
        if capacity <= 0.0:
            raise ValueError(f"Capacity must be positive: {capacity}")
        if refill_rate_per_second <= 0.0:
            raise ValueError(f"Refill rate must be positive: {refill_rate_per_second}")

        self.capacity: float = capacity
        self.refill_rate_per_second: float = refill_rate_per_second

    def create_initial_state(self, start_timestamp_millis: int) -> RateLimiterState:
        """Create initial state full of tokens at the designated initial timestamp."""
        return RateLimiterState(
            capacity=self.capacity,
            refill_rate_per_second=self.refill_rate_per_second,
            current_tokens=self.capacity,
            last_refill_millis=start_timestamp_millis,
        )

    def consume(
        self,
        current_state: RateLimiterState,
        requested_tokens: float,
        current_timestamp_millis: int,
    ) -> ConsumptionResult:
        """Evaluate consumption request and return new immutable state."""
        if requested_tokens <= 0.0:
            raise ValueError("Requested tokens must be positive")

        # Handle backward time movement deterministically by clamping to 0 elapsed time
        elapsed_millis = max(0, current_timestamp_millis - current_state.last_refill_millis)
        elapsed_seconds = elapsed_millis / 1000.0

        # Refill tokens proportional to elapsed time
        refilled_tokens = elapsed_seconds * current_state.refill_rate_per_second
        available_tokens = min(current_state.capacity, current_state.current_tokens + refilled_tokens)

        if available_tokens >= requested_tokens:
            new_tokens = available_tokens - requested_tokens
            next_state = RateLimiterState(
                capacity=current_state.capacity,
                refill_rate_per_second=current_state.refill_rate_per_second,
                current_tokens=new_tokens,
                last_refill_millis=current_timestamp_millis,
            )
            return ConsumptionResult(
                allowed=True,
                tokens_remaining=round(new_tokens, 4),
                next_state=next_state,
            )
        else:
            # Denied: tokens not decremented, but last_refill_millis is updated
            next_state = RateLimiterState(
                capacity=current_state.capacity,
                refill_rate_per_second=current_state.refill_rate_per_second,
                current_tokens=available_tokens,
                last_refill_millis=current_timestamp_millis,
            )
            return ConsumptionResult(
                allowed=False,
                tokens_remaining=round(available_tokens, 4),
                next_state=next_state,
            )


def execute_rate_limiter_test() -> list[tuple[bool, float]]:
    """Test deterministic series of token consumes across mock timestamps."""
    limiter = TokenBucketRateLimiter(capacity=10.0, refill_rate_per_second=2.0)
    # Start at timestamp 0 ms
    state = limiter.create_initial_state(start_timestamp_millis=0)

    results: list[tuple[bool, float]] = []

    # 1. Consume 8 tokens at 0 ms -> Allowed (2 tokens remain)
    r1 = limiter.consume(state, requested_tokens=8.0, current_timestamp_millis=0)
    assert r1.allowed and abs(r1.tokens_remaining - 2.0) < 1e-4
    results.append((r1.allowed, r1.tokens_remaining))
    state = r1.next_state

    # 2. Consume 4 tokens at 500 ms -> Refilled 1.0 token -> 3.0 total < 4.0 -> Denied
    r2 = limiter.consume(state, requested_tokens=4.0, current_timestamp_millis=500)
    assert not r2.allowed and abs(r2.tokens_remaining - 3.0) < 1e-4
    results.append((r2.allowed, r2.tokens_remaining))
    state = r2.next_state

    # 3. Consume 4 tokens at 2000 ms -> Refilled 3.0 tokens -> 6.0 total >= 4.0 -> Allowed (2.0 remain)
    r3 = limiter.consume(state, requested_tokens=4.0, current_timestamp_millis=2000)
    assert r3.allowed and abs(r3.tokens_remaining - 2.0) < 1e-4
    results.append((r3.allowed, r3.tokens_remaining))

    return results


if __name__ == "__main__":
    outcomes = execute_rate_limiter_test()
    formatted = ";".join(f"{allowed}:{rem:.1f}" for allowed, rem in outcomes)
    print(f"LIMITER_TEST:{formatted}")

# [END_LOGIC_BLOCK]

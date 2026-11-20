import java.util.ArrayList;
import java.util.List;

/**
 * Pure Functional Token Bucket Rate Limiter.
 * Deterministic rate limiter taking current timestamp as an argument to avoid clock side effects.
 */
class token_bucket_rate_limiter {

    public static class RateLimiterState {
        private final double capacity;
        private final double refillRatePerSecond;
        private final double currentTokens;
        private final long lastRefillMillis;

        public RateLimiterState(double capacity, double refillRatePerSecond, double currentTokens, long lastRefillMillis) {
            this.capacity = capacity;
            this.refillRatePerSecond = refillRatePerSecond;
            this.currentTokens = currentTokens;
            this.lastRefillMillis = lastRefillMillis;
        }

        public double getCapacity() { return capacity; }
        public double getRefillRatePerSecond() { return refillRatePerSecond; }
        public double getCurrentTokens() { return currentTokens; }
        public long getLastRefillMillis() { return lastRefillMillis; }
    }

    public static class ConsumptionResult {
        private final boolean allowed;
        private final double tokensRemaining;
        private final RateLimiterState nextState;

        public ConsumptionResult(boolean allowed, double tokensRemaining, RateLimiterState nextState) {
            this.allowed = allowed;
            this.tokensRemaining = tokensRemaining;
            this.nextState = nextState;
        }

        public boolean isAllowed() { return allowed; }
        public double getTokensRemaining() { return tokensRemaining; }
        public RateLimiterState getNextState() { return nextState; }
    }

    public static class TokenBucketEngine {
        private final double capacity;
        private final double refillRatePerSecond;

        public TokenBucketEngine(double capacity, double refillRatePerSecond) {
            if (capacity <= 0.0) {
                throw new IllegalArgumentException("Capacity must be positive: " + capacity);
            }
            if (refillRatePerSecond <= 0.0) {
                throw new IllegalArgumentException("Refill rate must be positive: " + refillRatePerSecond);
            }
            this.capacity = capacity;
            this.refillRatePerSecond = refillRatePerSecond;
        }

        public RateLimiterState createInitialState(long startTimestampMillis) {
            return new RateLimiterState(capacity, refillRatePerSecond, capacity, startTimestampMillis);
        }

        public ConsumptionResult consume(RateLimiterState currentState, double requestedTokens, long currentTimestampMillis) {
            if (requestedTokens <= 0.0) {
                throw new IllegalArgumentException("Requested tokens must be positive");
            }

            long elapsedMillis = Math.max(0L, currentTimestampMillis - currentState.getLastRefillMillis());
            double elapsedSeconds = elapsedMillis / 1000.0;
            double refilled = elapsedSeconds * currentState.getRefillRatePerSecond();
            double availableTokens = Math.min(currentState.getCapacity(), currentState.getCurrentTokens() + refilled);

            if (availableTokens >= requestedTokens) {
                double remaining = availableTokens - requestedTokens;
                RateLimiterState next = new RateLimiterState(
                    currentState.getCapacity(),
                    currentState.getRefillRatePerSecond(),
                    remaining,
                    currentTimestampMillis
                );
                return new ConsumptionResult(true, Math.round(remaining * 10000.0) / 10000.0, next);
            } else {
                RateLimiterState next = new RateLimiterState(
                    currentState.getCapacity(),
                    currentState.getRefillRatePerSecond(),
                    availableTokens,
                    currentTimestampMillis
                );
                return new ConsumptionResult(false, Math.round(availableTokens * 10000.0) / 10000.0, next);
            }
        }
    }

    public static void main(String[] args) {
        TokenBucketEngine engine = new TokenBucketEngine(10.0, 2.0);
        RateLimiterState state = engine.createInitialState(0L);

        List<ConsumptionResult> results = new ArrayList<>();

        // 1. Consume 8 at 0ms -> allowed (2.0 remain)
        ConsumptionResult r1 = engine.consume(state, 8.0, 0L);
        if (!r1.isAllowed() || Math.abs(r1.getTokensRemaining() - 2.0) > 1e-4) {
            throw new IllegalStateException("Test step 1 failed");
        }
        results.add(r1);
        state = r1.getNextState();

        // 2. Consume 4 at 500ms -> denied (3.0 remain)
        ConsumptionResult r2 = engine.consume(state, 4.0, 500L);
        if (r2.isAllowed() || Math.abs(r2.getTokensRemaining() - 3.0) > 1e-4) {
            throw new IllegalStateException("Test step 2 failed");
        }
        results.add(r2);
        state = r2.getNextState();

        // 3. Consume 4 at 2000ms -> allowed (2.0 remain)
        ConsumptionResult r3 = engine.consume(state, 4.0, 2000L);
        if (!r3.isAllowed() || Math.abs(r3.getTokensRemaining() - 2.0) > 1e-4) {
            throw new IllegalStateException("Test step 3 failed");
        }
        results.add(r3);

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < results.size(); i++) {
            if (i > 0) sb.append(";");
            sb.append(results.get(i).isAllowed()).append(":").append(String.format("%.1f", results.get(i).getTokensRemaining()));
        }
        System.out.println("LIMITER_TEST:" + sb.toString());
    }
}
// [END_LOGIC_BLOCK]

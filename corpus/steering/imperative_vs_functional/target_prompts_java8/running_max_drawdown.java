import java.util.List;

class running_max_drawdown {
    /**
     * Compute the maximum peak-to-trough drawdown (peak - value) observed
     * across a single pass over the non-null prices list; return 0.0 if empty.
     */
    public static double process(List<Double> prices) {
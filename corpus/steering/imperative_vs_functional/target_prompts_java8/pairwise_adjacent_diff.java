import java.util.List;

class pairwise_adjacent_diff {
    /**
     * Compute adjacent differences values.get(i) - values.get(i - 1) for i >= 1
     * and return only those whose absolute value is at least minAbsDiff.
     */
    public static List<Integer> process(List<Integer> values, int minAbsDiff) {
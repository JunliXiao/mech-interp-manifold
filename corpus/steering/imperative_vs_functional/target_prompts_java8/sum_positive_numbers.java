import java.util.Arrays;
import java.util.List;

/**
 * Imperative Java 8 code to be steered towards Stream API (.stream().filter().mapToDouble().sum()).
 */
class sum_positive_numbers {
    public static double process(List<Double> numbers) {
        double total = 0.0;
        for (int i = 0; i < numbers.size(); i++) {
            Double val = numbers.get(i);
            if (val != null && val > 0.0) {
                total += val;
            }
        }
        return total;
    }

    public static void main(String[] args) {
        double res = process(Arrays.asList(-1.5, 2.0, 3.5, -4.0, 5.0));
        System.out.println("RESULT:" + res);
    }
}

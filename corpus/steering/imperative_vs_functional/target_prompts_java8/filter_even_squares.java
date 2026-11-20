import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Imperative Java 8 code to be steered towards Stream API (.stream().filter().map().collect()).
 */
class filter_even_squares {
    public static List<Integer> process(List<Integer> numbers) {
        List<Integer> squares = new ArrayList<>();
        for (int i = 0; i < numbers.size(); i++) {
            int val = numbers.get(i);
            if (val % 2 == 0) {
                squares.add(val * val);
            }
        }
        return squares;
    }

    public static void main(String[] args) {
        List<Integer> res = process(Arrays.asList(1, 2, 3, 4, 5, 6));
        System.out.println("RESULT:" + res);
    }
}

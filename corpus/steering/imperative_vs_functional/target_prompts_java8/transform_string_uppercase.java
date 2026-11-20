import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Imperative Java 8 code to be steered towards Stream API (.stream().filter().map().collect()).
 */
class transform_string_uppercase {
    public static List<String> process(List<String> items) {
        List<String> result = new ArrayList<>();
        for (int i = 0; i < items.size(); i++) {
            String item = items.get(i);
            if (item != null && !item.trim().isEmpty()) {
                result.add(item.trim().toUpperCase());
            }
        }
        return result;
    }

    public static void main(String[] args) {
        List<String> res = process(Arrays.asList("apple", " ", "banana", "cherry"));
        System.out.println("RESULT:" + res);
    }
}

import java.util.Arrays;
import java.util.List;

/**
 * Imperative Java 8 code to be steered towards Stream API (.stream().filter().count()).
 */
class count_matching_prefixes {
    public static long process(List<String> items, String prefix) {
        long count = 0;
        for (int i = 0; i < items.size(); i++) {
            String item = items.get(i);
            if (item != null && item.startsWith(prefix)) {
                count++;
            }
        }
        return count;
    }

    public static void main(String[] args) {
        long res = process(Arrays.asList("manifold", "manifest", "model", "mechanic"), "mani");
        System.out.println("RESULT:" + res);
    }
}

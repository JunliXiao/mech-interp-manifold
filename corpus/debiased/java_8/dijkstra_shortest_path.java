import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;



class Struct_01 {

    public static class Struct_02 {
        private final int var_01;
        private final int var_02;

        public Struct_02(int var_01, int var_02) {
            if (var_02 < 0) {
                throw new IllegalArgumentException("Negative weight not allowed: " + var_02);
            }
            this.var_01 = var_01;
            this.var_02 = var_02;
        }

        public int fn_01() {
            return var_01;
        }

        public int fn_02() {
            return var_02;
        }
    }

    public static class Struct_03 implements Comparable<Struct_03> {
        private final int var_03;
        private final int var_04;

        public Struct_03(int var_03, int var_04) {
            this.var_03 = var_03;
            this.var_04 = var_04;
        }

        public int fn_03() {
            return var_03;
        }

        public int fn_04() {
            return var_04;
        }

        @Override
        public int compareTo(Struct_03 var_05) {
            return Integer.compare(this.var_04, var_05.var_04);
        }
    }

    public static class Struct_04 {
        private final int var_06;
        private final Map<Integer, Integer> var_07;
        private final Map<Integer, Integer> var_08;

        public Struct_04(int var_06, Map<Integer, Integer> var_07, Map<Integer, Integer> var_08) {
            this.var_06 = var_06;
            this.var_07 = var_07;
            this.var_08 = var_08;
        }

        public Map<Integer, Integer> fn_05() {
            return var_07;
        }

        public List<Integer> fn_06(int var_09) {
            if (!var_07.containsKey(var_09) || var_07.get(var_09) == -1) {
                return Collections.emptyList();
            }
            List<Integer> var_10 = new ArrayList<>();
            Integer var_11 = var_09;
            while (var_11 != null) {
                var_10.add(var_11);
                if (var_11 == var_06) {
                    break;
                }
                var_11 = var_08.get(var_11);
            }
            Collections.reverse(var_10);
            if (!var_10.isEmpty() && var_10.get(0) == var_06) {
                return var_10;
            }
            return Collections.emptyList();
        }
    }

    public static class Struct_05 {
        private final int var_12;
        private final List<List<Struct_02>> var_13;

        public Struct_05(int var_12) {
            if (var_12 <= 0) {
                throw new IllegalArgumentException("Vertex count must be positive");
            }
            this.var_12 = var_12;
            this.var_13 = new ArrayList<>();
            for (int var_14 = 0; var_14 < var_12; var_14++) {
                this.var_13.add(new ArrayList<Struct_02>());
            }
        }

        public void fn_07(int var_06, int var_01, int var_02) {
            if (var_06 < 0 || var_06 >= var_12 || var_01 < 0 || var_01 >= var_12) {
                throw new IndexOutOfBoundsException("Vertex index out of range");
            }
            var_13.get(var_06).add(new Struct_02(var_01, var_02));
        }

        public Struct_04 fn_08(int var_06) {
            if (var_06 < 0 || var_06 >= var_12) {
                throw new IndexOutOfBoundsException("Source vertex out of bounds: " + var_06);
            }

            Map<Integer, Integer> var_07 = new HashMap<>();
            Map<Integer, Integer> var_08 = new HashMap<>();
            Set<Integer> var_15 = new HashSet<>();

            for (int var_16 = 0; var_16 < var_12; var_16++) {
                var_07.put(var_16, -1);
                var_08.put(var_16, null);
            }

            var_07.put(var_06, 0);
            PriorityQueue<Struct_03> var_17 = new PriorityQueue<>();
            var_17.offer(new Struct_03(var_06, 0));

            while (!var_17.isEmpty()) {
                Struct_03 var_18 = var_17.poll();
                int var_19 = var_18.fn_03();

                if (var_15.contains(var_19)) {
                    continue;
                }
                var_15.add(var_19);

                for (Struct_02 var_20 : var_13.get(var_19)) {
                    int var_16 = var_20.fn_01();
                    int var_02 = var_20.fn_02();

                    if (var_15.contains(var_16)) {
                        continue;
                    }

                    int var_21 = var_18.fn_04() + var_02;
                    int var_22 = var_07.get(var_16);
                    if (var_22 == -1 || var_21 < var_22) {
                        var_07.put(var_16, var_21);
                        var_08.put(var_16, var_19);
                        var_17.offer(new Struct_03(var_16, var_21));
                    }
                }
            }

            return new Struct_04(var_06, var_07, var_08);
        }
    }

    public static void main(String[] args) {
        Struct_05 var_23 = new Struct_05(6);
        var_23.fn_07(0, 1, 7);
        var_23.fn_07(0, 2, 9);
        var_23.fn_07(0, 5, 14);
        var_23.fn_07(1, 2, 10);
        var_23.fn_07(1, 3, 15);
        var_23.fn_07(2, 3, 11);
        var_23.fn_07(2, 5, 2);
        var_23.fn_07(3, 4, 6);
        var_23.fn_07(4, 5, 9);

        Struct_04 var_24 = var_23.fn_08(0);
        List<Integer> var_10 = var_24.fn_06(4);

        if (var_24.fn_05().get(4) != 26) {
            throw new IllegalStateException("Test failed: distance to 4 should be 26");
        }

        StringBuilder var_25 = new StringBuilder();
        for (int var_14 = 0; var_14 < 6; var_14++) {
            if (var_14 > 0) var_25.append(",");
            var_25.append(var_14).append(":").append(var_24.fn_05().get(var_14));
        }
        System.out.println("DIST:[" + var_25.toString() + "];PATH:" + var_10.toString());
    }
}
// [END_LOGIC_BLOCK]

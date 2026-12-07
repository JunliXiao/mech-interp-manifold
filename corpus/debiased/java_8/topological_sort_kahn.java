import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Queue;



class Struct_01 {

    public static class Struct_02 {
        private final boolean var_01;
        private final List<String> var_02;

        public Struct_02(boolean var_01, List<String> var_02) {
            this.var_01 = var_01;
            this.var_02 = var_02;
        }

        public boolean fn_01() {
            return var_01;
        }

        public List<String> fn_02() {
            return var_02;
        }
    }

    public static class Struct_03 {
        private final Map<String, List<String>> var_03;
        private final Map<String, Integer> var_04;

        public Struct_03() {
            this.var_03 = new HashMap<>();
            this.var_04 = new HashMap<>();
        }

        public void fn_03(String var_05) {
            if (!var_03.containsKey(var_05)) {
                var_03.put(var_05, new ArrayList<String>());
            }
            if (!var_04.containsKey(var_05)) {
                var_04.put(var_05, 0);
            }
        }

        public void fn_04(String var_06, String var_07) {
            fn_03(var_06);
            fn_03(var_07);
            var_03.get(var_06).add(var_07);
            var_04.put(var_07, var_04.get(var_07) + 1);
        }

        public Struct_02 sort() {
            Map<String, Integer> var_08 = new HashMap<>(var_04);
            List<String> var_09 = new ArrayList<>();

            for (Map.Entry<String, Integer> var_10 : var_08.entrySet()) {
                if (var_10.getValue() == 0) {
                    var_09.add(var_10.getKey());
                }
            }

            
            Collections.sort(var_09);
            Queue<String> var_11 = new ArrayDeque<>(var_09);
            List<String> var_12 = new ArrayList<>();

            while (!var_11.isEmpty()) {
                String var_13 = var_11.poll();
                var_12.add(var_13);

                List<String> var_14 = new ArrayList<>(var_03.get(var_13));
                Collections.sort(var_14);

                for (String var_15 : var_14) {
                    int var_16 = var_08.get(var_15) - 1;
                    var_08.put(var_15, var_16);
                    if (var_16 == 0) {
                        var_11.offer(var_15);
                    }
                }
            }

            boolean var_01 = var_12.size() != var_04.size();
            return new Struct_02(var_01, var_01 ? Collections.<String>emptyList() : var_12);
        }
    }

    public static void main(String[] args) {
        Struct_03 var_17 = new Struct_03();
        var_17.fn_04("var_18", "var_19");
        var_17.fn_04("var_20", "var_19");
        var_17.fn_04("var_19", "package");
        var_17.fn_04("package", "var_21");

        Struct_02 var_22 = var_17.sort();
        if (var_22.fn_01()) {
            throw new IllegalStateException("DAG should not contain a cycle");
        }

        Struct_03 var_23 = new Struct_03();
        var_23.fn_04("var_24", "var_25");
        var_23.fn_04("var_25", "var_26");
        var_23.fn_04("var_26", "var_24");
        Struct_02 var_27 = var_23.sort();

        if (!var_27.fn_01()) {
            throw new IllegalStateException("Cyclic graph went undetected");
        }

        StringBuilder var_28 = new StringBuilder();
        for (int var_29 = 0; var_29 < var_22.fn_02().size(); var_29++) {
            if (var_29 > 0) var_28.append(",");
            var_28.append(var_22.fn_02().get(var_29));
        }
        System.out.println("TOPO_ORDER:" + var_28.toString() + ";CYCLE_DETECTED:" + var_27.fn_01());
    }
}
// [END_LOGIC_BLOCK]

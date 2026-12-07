import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;



class Struct_01 {

    public static class Struct_02 {
        private final String var_01;
        private final String var_02;
        private final int var_03;

        public Struct_02(String var_01, String var_02, int var_03) {
            this.var_01 = var_01;
            this.var_02 = var_02;
            this.var_03 = var_03;
        }

        public String fn_01() { return var_01; }
        public String fn_02() { return var_02; }
        public int fn_03() { return var_03; }
    }

    public interface Struct_03 {
        void handle(Struct_02 var_04);
    }

    public static class Struct_04 {
        final int var_05;
        final Struct_03 var_06;

        public Struct_04(int var_05, Struct_03 var_06) {
            this.var_05 = var_05;
            this.var_06 = var_06;
        }
    }

    public static class Struct_05 {
        private final Map<String, List<Struct_04>> var_07 = new HashMap<>();
        private final List<Struct_02> var_08 = new ArrayList<>();
        private int var_09 = 1;

        public int fn_04(String var_01, Struct_03 var_06) {
            if (var_01 == null || var_01.isEmpty()) {
                throw new IllegalArgumentException("Topic cannot be empty");
            }
            int var_10 = var_09++;
            if (!var_07.containsKey(var_01)) {
                var_07.put(var_01, new ArrayList<Struct_04>());
            }
            var_07.get(var_01).add(new Struct_04(var_10, var_06));
            return var_10;
        }

        public boolean fn_05(String var_01, int var_11) {
            if (!var_07.containsKey(var_01)) {
                return false;
            }
            List<Struct_04> var_12 = var_07.get(var_01);
            Iterator<Struct_04> var_13 = var_12.iterator();
            while (var_13.hasNext()) {
                if (var_13.next().var_05 == var_11) {
                    var_13.remove();
                    return true;
                }
            }
            return false;
        }

        public int fn_06(String var_01, String var_02) {
            int var_14 = var_08.size() + 1;
            Struct_02 var_04 = new Struct_02(var_01, var_02, var_14);
            var_08.add(var_04);

            int var_15 = 0;
            if (var_07.containsKey(var_01)) {
                List<Struct_04> var_16 = var_07.get(var_01);
                for (int var_17 = 0; var_17 < var_16.size(); var_17++) {
                    var_16.get(var_17).var_06.handle(var_04);
                    var_15++;
                }
            }
            return var_15;
        }

        public int fn_07() {
            return var_08.size();
        }
    }

    public static void main(String[] args) {
        Struct_05 var_18 = new Struct_05();
        final List<String> var_19 = new ArrayList<>();

        Struct_03 var_20 = new Struct_03() {
            @Override
            public void handle(Struct_02 var_04) {
                var_19.add("AUDIT:" + var_04.fn_01() + ":" + var_04.fn_02());
            }
        };

        Struct_03 var_21 = new Struct_03() {
            @Override
            public void handle(Struct_02 var_04) {
                var_19.add("METRIC:" + var_04.fn_01() + ":" + var_04.fn_02());
            }
        };

        int var_22 = var_18.fn_04("user.created", var_20);
        int var_23 = var_18.fn_04("user.created", var_21);
        var_18.fn_04("order.placed", var_20);

        int var_24 = var_18.fn_06("user.created", "var_25");
        if (var_24 != 2) throw new IllegalStateException("Expected 2 deliveries");

        var_18.fn_05("user.created", var_23);
        int var_26 = var_18.fn_06("user.created", "var_27");
        if (var_26 != 1) throw new IllegalStateException("Expected 1 delivery");

        int var_28 = var_18.fn_06("order.placed", "ORD-101");
        if (var_28 != 1) throw new IllegalStateException("Expected 1 delivery");

        StringBuilder var_29 = new StringBuilder();
        for (int var_17 = 0; var_17 < var_19.size(); var_17++) {
            if (var_17 > 0) var_29.append(";");
            var_29.append(var_19.get(var_17));
        }
        System.out.println("DELIVERED_EVENTS:" + var_18.fn_07() + ";LOGS:" + var_29.toString());
    }
}
// [END_LOGIC_BLOCK]

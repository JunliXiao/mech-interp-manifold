import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;



class Struct_01 {

    public static class Struct_02 {
        String var_01;
        int var_02;
        Struct_02 var_03;
        Struct_02 next;

        public Struct_02() {
            this.var_01 = "";
            this.var_02 = 0;
        }

        public Struct_02(String var_01, int var_02) {
            this.var_01 = var_01;
            this.var_02 = var_02;
        }
    }

    public static class Struct_03 {
        private final int var_04;
        private int size;
        private final Map<String, Struct_02> var_05;
        private final Struct_02 var_06;
        private final Struct_02 var_07;

        public Struct_03(int var_04) {
            if (var_04 <= 0) {
                throw new IllegalArgumentException("Cache capacity must be strictly positive: " + var_04);
            }
            this.var_04 = var_04;
            this.size = 0;
            this.var_05 = new HashMap<>();

            this.var_06 = new Struct_02();
            this.var_07 = new Struct_02();
            this.var_06.next = this.var_07;
            this.var_07.var_03 = this.var_06;
        }

        private void fn_01(Struct_02 var_08) {
            var_08.var_03 = var_06;
            var_08.next = var_06.next;
            var_06.next.var_03 = var_08;
            var_06.next = var_08;
        }

        private void fn_02(Struct_02 var_08) {
            Struct_02 var_09 = var_08.var_03;
            Struct_02 var_10 = var_08.next;
            if (var_09 != null) {
                var_09.next = var_10;
            }
            if (var_10 != null) {
                var_10.var_03 = var_09;
            }
        }

        private void fn_03(Struct_02 var_08) {
            fn_02(var_08);
            fn_01(var_08);
        }

        private Struct_02 fn_04() {
            Struct_02 var_11 = var_07.var_03;
            if (var_11 == null || var_11 == var_06) {
                throw new IllegalStateException("Cannot pop from empty LRU cache");
            }
            fn_02(var_11);
            return var_11;
        }

        public Integer get(String var_01) {
            Struct_02 var_08 = var_05.get(var_01);
            if (var_08 == null) {
                return null;
            }
            fn_03(var_08);
            return var_08.var_02;
        }

        public void put(String var_01, int var_02) {
            Struct_02 var_08 = var_05.get(var_01);
            if (var_08 != null) {
                var_08.var_02 = var_02;
                fn_03(var_08);
                return;
            }

            Struct_02 var_12 = new Struct_02(var_01, var_02);
            var_05.put(var_01, var_12);
            fn_01(var_12);
            size++;

            if (size > var_04) {
                Struct_02 var_13 = fn_04();
                var_05.remove(var_13.var_01);
                size--;
            }
        }

        public List<String> fn_05() {
            List<String> var_14 = new ArrayList<>();
            Struct_02 var_15 = var_06.next;
            while (var_15 != null && var_15 != var_07) {
                var_14.add(var_15.var_01);
                var_15 = var_15.next;
            }
            return var_14;
        }
    }

    public static void main(String[] args) {
        Struct_03 var_16 = new Struct_03(3);
        var_16.put("var_17", 100);
        var_16.put("var_18", 200);
        var_16.put("var_19", 300);

        Integer var_20 = var_16.get("var_17");
        if (var_20 == null || var_20 != 100) {
            throw new IllegalStateException("Expected key alpha to yield 100");
        }

        var_16.put("var_21", 400);
        if (var_16.get("var_18") != null) {
            throw new IllegalStateException("Key beta was expected to be evicted");
        }

        List<String> var_14 = var_16.fn_05();
        StringBuilder var_22 = new StringBuilder();
        for (int var_23 = 0; var_23 < var_14.size(); var_23++) {
            if (var_23 > 0) var_22.append(",");
            var_22.append(var_14.get(var_23));
        }
        System.out.println("LRU_KEYS:" + var_22.toString());
    }
}
// [END_LOGIC_BLOCK]

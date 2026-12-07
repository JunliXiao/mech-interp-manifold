import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;



class Struct_01 {

    public static class Struct_02 {
        Map<Character, Struct_02> var_01;
        boolean var_02;
        Integer var_03;

        public Struct_02() {
            this.var_01 = new HashMap<>();
            this.var_02 = false;
            this.var_03 = null;
        }
    }

    public static class Struct_03 {
        private final Struct_02 var_04;
        private int var_05;

        public Struct_03() {
            this.var_04 = new Struct_02();
            this.var_05 = 0;
        }

        public void fn_01(String var_06, int var_03) {
            if (var_06 == null || var_06.isEmpty()) {
                throw new IllegalArgumentException("Word cannot be empty");
            }
            Struct_02 var_07 = var_04;
            for (int var_08 = 0; var_08 < var_06.length(); var_08++) {
                char var_09 = var_06.charAt(var_08);
                if (!var_07.var_01.containsKey(var_09)) {
                    var_07.var_01.put(var_09, new Struct_02());
                }
                var_07 = var_07.var_01.get(var_09);
            }
            if (!var_07.var_02) {
                var_05++;
            }
            var_07.var_02 = true;
            var_07.var_03 = var_03;
        }

        public Integer fn_02(String var_06) {
            if (var_06 == null) return null;
            Struct_02 var_07 = var_04;
            for (int var_08 = 0; var_08 < var_06.length(); var_08++) {
                char var_09 = var_06.charAt(var_08);
                if (!var_07.var_01.containsKey(var_09)) {
                    return null;
                }
                var_07 = var_07.var_01.get(var_09);
            }
            return var_07.var_02 ? var_07.var_03 : null;
        }

        public boolean startsWith(String var_10) {
            if (var_10 == null) return false;
            Struct_02 var_07 = var_04;
            for (int var_08 = 0; var_08 < var_10.length(); var_08++) {
                char var_09 = var_10.charAt(var_08);
                if (!var_07.var_01.containsKey(var_09)) {
                    return false;
                }
                var_07 = var_07.var_01.get(var_09);
            }
            return true;
        }

        private void fn_03(Struct_02 var_11, String var_12, List<String> var_13) {
            if (var_11.var_02) {
                var_13.add(var_12);
            }
            List<Character> var_14 = new ArrayList<>(var_11.var_01.keySet());
            Collections.sort(var_14);
            for (Character var_09 : var_14) {
                fn_03(var_11.var_01.get(var_09), var_12 + var_09, var_13);
            }
        }

        public List<String> fn_04(String var_10) {
            if (var_10 == null) return Collections.emptyList();
            Struct_02 var_07 = var_04;
            for (int var_08 = 0; var_08 < var_10.length(); var_08++) {
                char var_09 = var_10.charAt(var_08);
                if (!var_07.var_01.containsKey(var_09)) {
                    return Collections.emptyList();
                }
                var_07 = var_07.var_01.get(var_09);
            }
            List<String> var_13 = new ArrayList<>();
            fn_03(var_07, var_10, var_13);
            return var_13;
        }
    }

    public static void main(String[] args) {
        Struct_03 var_15 = new Struct_03();
        var_15.fn_01("var_16", 101);
        var_15.fn_01("var_17", 102);
        var_15.fn_01("var_18", 103);
        var_15.fn_01("var_19", 201);
        var_15.fn_01("var_20", 202);
        var_15.fn_01("var_21", 301);

        Integer var_22 = var_15.fn_02("var_17");
        if (var_22 == null || var_22 != 102) {
            throw new IllegalStateException("Expected manifest score 102");
        }
        if (var_15.fn_02("var_23") != null) {
            throw new IllegalStateException("Prefix man should not be exact word");
        }

        boolean var_24 = var_15.startsWith("var_25");
        if (!var_24 || var_15.startsWith("var_26")) {
            throw new IllegalStateException("Prefix check failed");
        }

        List<String> var_27 = var_15.fn_04("var_28");
        StringBuilder var_29 = new StringBuilder();
        for (int var_08 = 0; var_08 < var_27.size(); var_08++) {
            if (var_08 > 0) var_29.append(",");
            var_29.append(var_27.get(var_08));
        }
        System.out.println("WORDS:" + var_29.toString() + ";SCORE:" + var_22 + ";EXISTS:" + var_24);
    }
}
// [END_LOGIC_BLOCK]

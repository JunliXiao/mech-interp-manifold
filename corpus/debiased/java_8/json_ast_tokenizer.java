import java.util.ArrayList;
import java.util.List;



class Struct_01 {

    public enum Struct_02 {
        var_01,
        var_02,
        var_03,
        var_04,
        var_05,
        var_06,
        var_07,
        var_08,
        var_09,
        var_10
    }

    public static class Struct_03 {
        private final Struct_02 var_11;
        private final String var_12;
        private final int var_13;

        public Struct_03(Struct_02 var_11, String var_12, int var_13) {
            this.var_11 = var_11;
            this.var_12 = var_12;
            this.var_13 = var_13;
        }

        public Struct_02 fn_01() { return var_11; }
        public String fn_02() { return var_12; }
        public int fn_03() { return var_13; }
    }

    public static class Struct_04 {
        private final String var_14;
        private int var_15;
        private final int length;

        public Struct_04(String var_14) {
            this.var_14 = var_14 != null ? var_14 : "";
            this.var_15 = 0;
            this.length = this.var_14.length();
        }

        public List<Struct_03> fn_04() {
            List<Struct_03> var_16 = new ArrayList<>();
            while (var_15 < length) {
                char var_17 = var_14.charAt(var_15);
                if (var_17 == ' ' || var_17 == '\t' || var_17 == '\r' || var_17 == '\n') {
                    var_15++;
                } else if (var_17 == '{') {
                    var_16.add(new Struct_03(Struct_02.var_01, "{", var_15++));
                } else if (var_17 == '}') {
                    var_16.add(new Struct_03(Struct_02.var_02, "}", var_15++));
                } else if (var_17 == '[') {
                    var_16.add(new Struct_03(Struct_02.var_03, "[", var_15++));
                } else if (var_17 == ']') {
                    var_16.add(new Struct_03(Struct_02.var_04, "]", var_15++));
                } else if (var_17 == ':') {
                    var_16.add(new Struct_03(Struct_02.var_05, ":", var_15++));
                } else if (var_17 == ',') {
                    var_16.add(new Struct_03(Struct_02.var_06, ",", var_15++));
                } else if (var_17 == '"') {
                    var_16.add(fn_05());
                } else if (var_17 == '-' || (var_17 >= '0' && var_17 <= '9')) {
                    var_16.add(fn_06());
                } else if (Character.isLetter(var_17)) {
                    var_16.add(fn_07());
                } else {
                    throw new IllegalArgumentException("Unexpected character at " + var_15 + ": '" + var_17 + "'");
                }
            }
            return var_16;
        }

        private Struct_03 fn_05() {
            int var_18 = var_15;
            var_15++; 
            StringBuilder var_19 = new StringBuilder();
            while (var_15 < length && var_14.charAt(var_15) != '"') {
                if (var_14.charAt(var_15) == '\\') {
                    var_15++;
                }
                var_19.append(var_14.charAt(var_15));
                var_15++;
            }
            if (var_15 >= length) {
                throw new IllegalArgumentException("Unterminated string");
            }
            var_15++; 
            return new Struct_03(Struct_02.var_07, var_19.toString(), var_18);
        }

        private Struct_03 fn_06() {
            int var_18 = var_15;
            if (var_14.charAt(var_15) == '-') {
                var_15++;
            }
            while (var_15 < length && (Character.isDigit(var_14.charAt(var_15)) || var_14.charAt(var_15) == '.')) {
                var_15++;
            }
            return new Struct_03(Struct_02.var_08, var_14.substring(var_18, var_15), var_18);
        }

        private Struct_03 fn_07() {
            int var_18 = var_15;
            while (var_15 < length && Character.isLetter(var_14.charAt(var_15))) {
                var_15++;
            }
            String var_20 = var_14.substring(var_18, var_15);
            if ("true".equals(var_20) || "false".equals(var_20)) {
                return new Struct_03(Struct_02.var_09, var_20, var_18);
            } else if ("null".equals(var_20)) {
                return new Struct_03(Struct_02.var_10, var_20, var_18);
            }
            throw new IllegalArgumentException("Unrecognized keyword at " + var_18 + ": " + var_20);
        }
    }

    public static void main(String[] args) {
        String var_21 = "{\"var_22\": \"var_23\", \"var_24\": 36, \"var_25\": true, \"var_26\": null}";
        Struct_04 var_27 = new Struct_04(var_21);
        List<Struct_03> var_16 = var_27.fn_04();

        if (var_16.size() != 17) {
            throw new IllegalStateException("Expected 17 tokens, got " + var_16.size());
        }

        int var_28 = 0;
        for (int var_29 = 0; var_29 < var_16.size(); var_29++) {
            if (var_16.get(var_29).fn_01() == Struct_02.var_07) {
                var_28++;
            }
        }

        System.out.println("TOKENS:" + var_16.size() + ";STRINGS:" + var_28);
    }
}
// [END_LOGIC_BLOCK]

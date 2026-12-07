import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.List;



class Struct_01 {

    public static String fn_01(String var_01) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] var_02 = digest.digest(var_01.getBytes(StandardCharsets.UTF_8));
            StringBuilder var_03 = new StringBuilder();
            for (int var_04 = 0; var_04 < var_02.length; var_04++) {
                var_03.append(String.format("%02x", var_02[var_04]));
            }
            return var_03.toString();
        } catch (NoSuchAlgorithmException var_05) {
            throw new RuntimeException("SHA-256 algorithm missing", var_05);
        }
    }

    public static class Struct_02 {
        private final String var_06;
        private final boolean fn_03;

        public Struct_02(String var_06, boolean fn_03) {
            this.var_06 = var_06;
            this.fn_03 = fn_03;
        }

        public String fn_02() { return var_06; }
        public boolean fn_03() { return fn_03; }
    }

    public static class Struct_03 {
        private final String var_07;
        private final List<Struct_02> var_08;

        public Struct_03(String var_07, List<Struct_02> var_08) {
            this.var_07 = var_07;
            this.var_08 = var_08;
        }

        public String fn_04() { return var_07; }
        public List<Struct_02> fn_05() { return var_08; }
    }

    public static class Struct_04 {
        private final List<String> var_09;
        private final List<List<String>> var_10;

        public Struct_04(List<String> var_09) {
            if (var_09 == null || var_09.isEmpty()) {
                throw new IllegalArgumentException("Leaf data list cannot be empty");
            }
            this.var_09 = new ArrayList<>(var_09);
            this.var_10 = new ArrayList<>();
            fn_06();
        }

        private void fn_06() {
            List<String> var_11 = new ArrayList<>();
            for (int var_04 = 0; var_04 < var_09.size(); var_04++) {
                var_11.add(fn_01(var_09.get(var_04)));
            }
            var_10.add(var_11);

            while (var_11.size() > 1) {
                List<String> var_12 = new ArrayList<>();
                for (int var_04 = 0; var_04 < var_11.size(); var_04 += 2) {
                    String var_13 = var_11.get(var_04);
                    String var_14 = (var_04 + 1 < var_11.size()) ? var_11.get(var_04 + 1) : var_13;
                    var_12.add(fn_01(var_13 + var_14));
                }
                var_10.add(var_12);
                var_11 = var_12;
            }
        }

        public String fn_07() {
            return var_10.get(var_10.size() - 1).get(0);
        }

        public Struct_03 fn_08(int var_15) {
            if (var_15 < 0 || var_15 >= var_09.size()) {
                throw new IndexOutOfBoundsException("Leaf index out of bounds: " + var_15);
            }
            String var_07 = var_10.get(0).get(var_15);
            List<Struct_02> var_08 = new ArrayList<>();
            int var_16 = var_15;

            for (int l = 0; l < var_10.size() - 1; l++) {
                List<String> var_17 = var_10.get(l);
                boolean var_18 = (var_16 % 2 == 1);
                int var_19 = var_18 ? (var_16 - 1) : (var_16 + 1);
                if (var_19 >= var_17.size()) {
                    var_19 = var_16;
                }
                var_08.add(new Struct_02(var_17.get(var_19), var_18));
                var_16 /= 2;
            }

            return new Struct_03(var_07, var_08);
        }

        public static boolean fn_09(String var_20, Struct_03 var_21, String var_22) {
            String var_23 = fn_01(var_20);
            if (!var_23.equals(var_21.fn_04())) {
                return false;
            }
            for (int var_04 = 0; var_04 < var_21.fn_05().size(); var_04++) {
                Struct_02 var_24 = var_21.fn_05().get(var_04);
                if (var_24.fn_03()) {
                    var_23 = fn_01(var_24.fn_02() + var_23);
                } else {
                    var_23 = fn_01(var_23 + var_24.fn_02());
                }
            }
            return var_23.equals(var_22);
        }
    }

    public static void main(String[] args) {
        List<String> var_25 = new ArrayList<>();
        var_25.add("var_26");
        var_25.add("var_27");
        var_25.add("var_28");
        var_25.add("var_29");

        Struct_04 var_30 = new Struct_04(var_25);
        String var_31 = var_30.fn_07();

        Struct_03 var_21 = var_30.fn_08(2);
        boolean var_32 = Struct_04.fn_09("var_28", var_21, var_31);
        if (!var_32) {
            throw new IllegalStateException("Valid proof failed verification");
        }

        boolean var_33 = Struct_04.fn_09("var_34", var_21, var_31);
        if (var_33) {
            throw new IllegalStateException("Tampered proof unexpectedly verified");
        }

        System.out.println("MERKLE_ROOT_PREFIX:" + var_31.substring(0, 16) + ";VALID:" + var_32 + ";TAMPERED:" + var_33);
    }
}
// [END_LOGIC_BLOCK]

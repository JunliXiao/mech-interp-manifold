import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;



class Struct_01 {

    public static class Struct_02 {
        private final String var_01;
        private final double var_02;
        private final String var_03;
        private final int var_04;

        public Struct_02(String var_01, double var_02, String var_03, int var_04) {
            this.var_01 = var_01;
            this.var_02 = var_02;
            this.var_03 = var_03;
            this.var_04 = var_04;
        }

        public String fn_01() { return var_01; }
        public double fn_02() { return var_02; }
        public String fn_03() { return var_03; }
        public int fn_04() { return var_04; }
    }

    public static class Struct_03 {
        private final double var_05;
        private final String var_06;

        public Struct_03(double var_05, String var_06) {
            this.var_05 = var_05;
            this.var_06 = var_06;
        }

        public double fn_05() { return var_05; }
        public String fn_06() { return var_06; }
    }

    public interface Struct_04 {
        Struct_03 evaluate(Struct_02 var_07);
    }

    public static class Struct_05 implements Struct_04 {
        private final double var_08;
        private final double var_09;

        public Struct_05(double var_08, double var_09) {
            this.var_08 = var_08;
            this.var_09 = var_09;
        }

        @Override
        public Struct_03 evaluate(Struct_02 var_07) {
            if (var_07.fn_02() >= var_08) {
                return new Struct_03(var_09, "Threshold(" + var_08 + "->" + var_09 + ")");
            }
            return new Struct_03(0.0, "");
        }
    }

    public static class Struct_06 implements Struct_04 {
        private final double var_10;
        private final double var_11;

        public Struct_06(double var_10, double var_11) {
            this.var_10 = var_10;
            this.var_11 = var_11;
        }

        @Override
        public Struct_03 evaluate(Struct_02 var_07) {
            double var_12 = var_07.fn_02() * var_10;
            double var_13 = Math.min(var_12, var_11);
            return new Struct_03(var_13, "Percentage(" + (int)(var_10 * 100) + "%)");
        }
    }

    public static class Struct_07 implements Struct_04 {
        private final Map<String, Double> var_14 = new HashMap<>();

        public Struct_07() {
            var_14.put("var_15", 0.0);
            var_14.put("var_16", 0.05);
            var_14.put("var_17", 0.10);
        }

        @Override
        public Struct_03 evaluate(Struct_02 var_07) {
            Double var_18 = var_14.get(var_07.fn_03());
            if (var_18 != null && var_18 > 0.0) {
                return new Struct_03(var_07.fn_02() * var_18, "VIP(" + var_07.fn_03() + ")");
            }
            return new Struct_03(0.0, "");
        }
    }

    public static class Struct_08 {
        private final List<Struct_04> var_19;
        private final double var_20;

        public Struct_08(List<Struct_04> var_19, double var_20) {
            this.var_19 = var_19;
            this.var_20 = var_20;
        }

        public double[] fn_07(Struct_02 var_07) {
            double var_21 = 0.0;
            for (Struct_04 var_22 : var_19) {
                Struct_03 var_23 = var_22.evaluate(var_07);
                if (var_23.fn_05() > 0.0) {
                    var_21 += var_23.fn_05();
                }
            }
            double var_24 = var_07.fn_02() * var_20;
            double var_25 = Math.min(var_21, var_24);
            double var_26 = var_07.fn_02() - var_25;
            return new double[]{var_25, var_26};
        }
    }

    public static void main(String[] args) {
        List<Struct_04> var_27 = Arrays.asList(
            new Struct_05(100.0, 15.0),
            new Struct_06(0.10, 30.0),
            new Struct_07()
        );
        Struct_08 var_28 = new Struct_08(var_27, 0.5);
        Struct_02 var_07 = new Struct_02("ORD-5544", 200.0, "var_17", 4);

        double[] var_29 = var_28.fn_07(var_07);
        double var_30 = var_29[0];
        double var_31 = var_29[1];

        if (Math.abs(var_30 - 55.0) > 1e-4 || Math.abs(var_31 - 145.0) > 1e-4) {
            throw new IllegalStateException("Discount calculation mismatch: " + var_30 + ", " + var_31);
        }

        System.out.println(String.format("DISCOUNT:%.2f;FINAL_PAY:%.2f", var_30, var_31));
    }
}
// [END_LOGIC_BLOCK]

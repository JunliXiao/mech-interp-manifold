import java.util.ArrayList;
import java.util.List;



class Struct_01 {

    public static class Struct_02 {
        private final double var_01;
        private final double var_02;
        private final double var_03;
        private final long var_04;

        public Struct_02(double var_01, double var_02, double var_03, long var_04) {
            this.var_01 = var_01;
            this.var_02 = var_02;
            this.var_03 = var_03;
            this.var_04 = var_04;
        }

        public double fn_01() { return var_01; }
        public double fn_02() { return var_02; }
        public double fn_03() { return var_03; }
        public long fn_04() { return var_04; }
    }

    public static class Struct_03 {
        private final boolean var_05;
        private final double var_06;
        private final Struct_02 var_07;

        public Struct_03(boolean var_05, double var_06, Struct_02 var_07) {
            this.var_05 = var_05;
            this.var_06 = var_06;
            this.var_07 = var_07;
        }

        public boolean fn_05() { return var_05; }
        public double fn_06() { return var_06; }
        public Struct_02 fn_07() { return var_07; }
    }

    public static class Struct_04 {
        private final double var_01;
        private final double var_02;

        public Struct_04(double var_01, double var_02) {
            if (var_01 <= 0.0) {
                throw new IllegalArgumentException("Capacity must be positive: " + var_01);
            }
            if (var_02 <= 0.0) {
                throw new IllegalArgumentException("Refill rate must be positive: " + var_02);
            }
            this.var_01 = var_01;
            this.var_02 = var_02;
        }

        public Struct_02 fn_08(long var_08) {
            return new Struct_02(var_01, var_02, var_01, var_08);
        }

        public Struct_03 fn_09(Struct_02 var_09, double var_10, long var_11) {
            if (var_10 <= 0.0) {
                throw new IllegalArgumentException("Requested tokens must be positive");
            }

            long var_12 = Math.max(0L, var_11 - var_09.fn_04());
            double var_13 = var_12 / 1000.0;
            double var_14 = var_13 * var_09.fn_02();
            double var_15 = Math.min(var_09.fn_01(), var_09.fn_03() + var_14);

            if (var_15 >= var_10) {
                double var_16 = var_15 - var_10;
                Struct_02 next = new Struct_02(
                    var_09.fn_01(),
                    var_09.fn_02(),
                    var_16,
                    var_11
                );
                return new Struct_03(true, Math.round(var_16 * 10000.0) / 10000.0, next);
            } else {
                Struct_02 next = new Struct_02(
                    var_09.fn_01(),
                    var_09.fn_02(),
                    var_15,
                    var_11
                );
                return new Struct_03(false, Math.round(var_15 * 10000.0) / 10000.0, next);
            }
        }
    }

    public static void main(String[] args) {
        Struct_04 var_17 = new Struct_04(10.0, 2.0);
        Struct_02 var_18 = var_17.fn_08(0L);

        List<Struct_03> var_19 = new ArrayList<>();

        
        Struct_03 var_20 = var_17.fn_09(var_18, 8.0, 0L);
        if (!var_20.fn_05() || Math.abs(var_20.fn_06() - 2.0) > 1e-4) {
            throw new IllegalStateException("Test step 1 failed");
        }
        var_19.add(var_20);
        var_18 = var_20.fn_07();

        
        Struct_03 var_21 = var_17.fn_09(var_18, 4.0, 500L);
        if (var_21.fn_05() || Math.abs(var_21.fn_06() - 3.0) > 1e-4) {
            throw new IllegalStateException("Test step 2 failed");
        }
        var_19.add(var_21);
        var_18 = var_21.fn_07();

        
        Struct_03 var_22 = var_17.fn_09(var_18, 4.0, 2000L);
        if (!var_22.fn_05() || Math.abs(var_22.fn_06() - 2.0) > 1e-4) {
            throw new IllegalStateException("Test step 3 failed");
        }
        var_19.add(var_22);

        StringBuilder var_23 = new StringBuilder();
        for (int var_24 = 0; var_24 < var_19.size(); var_24++) {
            if (var_24 > 0) var_23.append(";");
            var_23.append(var_19.get(var_24).fn_05()).append(":").append(String.format("%.1f", var_19.get(var_24).fn_06()));
        }
        System.out.println("LIMITER_TEST:" + var_23.toString());
    }
}
// [END_LOGIC_BLOCK]

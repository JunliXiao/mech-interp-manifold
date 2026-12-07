import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;



class Struct_01 {

    public enum Struct_02 {
        var_01,
        var_02,
        var_03,
        var_04,
        var_05,
        var_06,
        var_07
    }

    public enum Struct_03 {
        var_08,
        var_09,
        var_10,
        var_11,
        var_12,
        var_13
    }

    public static class Struct_04 {
        private final Struct_02 var_14;
        private final Struct_03 var_15;
        private final Struct_02 var_16;
        private final String var_17;

        public Struct_04(Struct_02 var_14, Struct_03 var_15, Struct_02 var_16, String var_17) {
            this.var_14 = var_14;
            this.var_15 = var_15;
            this.var_16 = var_16;
            this.var_17 = var_17;
        }

        public Struct_02 fn_01() { return var_14; }
        public Struct_03 fn_02() { return var_15; }
        public Struct_02 fn_03() { return var_16; }
        public String fn_04() { return var_17; }
    }

    public static class Struct_05 {
        private final String var_18;
        private Struct_02 var_19;
        private final List<Struct_04> var_20;
        private static final Map<String, Struct_02> var_21 = new HashMap<>();

        static {
            var_21.put("CREATED:SUBMIT_FOR_PAYMENT", Struct_02.var_02);
            var_21.put("CREATED:CANCEL_ORDER", Struct_02.var_06);
            var_21.put("PAYMENT_PENDING:CONFIRM_PAYMENT", Struct_02.var_03);
            var_21.put("PAYMENT_PENDING:CANCEL_ORDER", Struct_02.var_06);
            var_21.put("PAID:SHIP_ORDER", Struct_02.var_04);
            var_21.put("PAID:REFUND_ORDER", Struct_02.var_07);
            var_21.put("SHIPPED:DELIVER_ORDER", Struct_02.var_05);
            var_21.put("DELIVERED:REFUND_ORDER", Struct_02.var_07);
        }

        public Struct_05(String var_18) {
            this.var_18 = var_18;
            this.var_19 = Struct_02.var_01;
            this.var_20 = new ArrayList<>();
        }

        public boolean fn_05(Struct_03 var_15, String var_17) {
            String var_22 = var_19.name() + ":" + var_15.name();
            if (!var_21.containsKey(var_22)) {
                return false;
            }
            Struct_02 var_23 = var_21.get(var_22);
            var_20.add(new Struct_04(var_19, var_15, var_23, var_17));
            var_19 = var_23;
            return true;
        }

        public Struct_02 fn_06() {
            return var_19;
        }

        public boolean fn_07() {
            return var_19 == Struct_02.var_06 ||
                   var_19 == Struct_02.var_07 ||
                   var_19 == Struct_02.var_05;
        }

        public List<Struct_04> fn_08() {
            return var_20;
        }
    }

    public static void main(String[] args) {
        Struct_05 var_24 = new Struct_05("ORD-90210");
        if (!var_24.fn_05(Struct_03.var_08, "Customer checkout")) {
            throw new IllegalStateException("Failed to submit for payment");
        }
        if (var_24.fn_05(Struct_03.var_10, "Premature shipping")) {
            throw new IllegalStateException("Should not ship unpaid order");
        }
        if (!var_24.fn_05(Struct_03.var_09, "Payment confirmed")) {
            throw new IllegalStateException("Failed to confirm payment");
        }
        if (!var_24.fn_05(Struct_03.var_10, "Shipped by warehouse")) {
            throw new IllegalStateException("Failed to ship order");
        }
        if (!var_24.fn_05(Struct_03.var_11, "Delivered to customer")) {
            throw new IllegalStateException("Failed to deliver order");
        }

        List<Struct_04> var_20 = var_24.fn_08();
        StringBuilder var_25 = new StringBuilder();
        for (int var_26 = 0; var_26 < var_20.size(); var_26++) {
            if (var_26 > 0) var_25.append(";");
            var_25.append(var_20.get(var_26).fn_01().name()).append("->").append(var_20.get(var_26).fn_03().name());
        }
        System.out.println("STATE_FLOW:" + var_25.toString() + ";TERMINAL:" + var_24.fn_07());
    }
}
// [END_LOGIC_BLOCK]

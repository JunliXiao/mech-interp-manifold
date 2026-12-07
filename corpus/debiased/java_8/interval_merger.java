import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;



class Struct_01 {

    public static class Struct_02 {
        private final int var_01;
        private final int var_02;

        public Struct_02(int var_01, int var_02) {
            if (var_01 > var_02) {
                throw new IllegalArgumentException("Invalid interval: start " + var_01 + " > end " + var_02);
            }
            this.var_01 = var_01;
            this.var_02 = var_02;
        }

        public int fn_01() { return var_01; }
        public int fn_02() { return var_02; }

        public boolean fn_03(Struct_02 var_03) {
            return Math.max(this.var_01, var_03.var_01) <= Math.min(this.var_02, var_03.var_02);
        }

        @Override
        public String toString() {
            return "[" + var_01 + "," + var_02 + "]";
        }
    }

    public static class Struct_03 {

        public static List<Struct_02> fn_04(List<Struct_02> var_04) {
            if (var_04 == null || var_04.isEmpty()) {
                return Collections.emptyList();
            }

            List<Struct_02> var_05 = new ArrayList<>(var_04);
            Collections.sort(var_05, new Comparator<Struct_02>() {
                @Override
                public int compare(Struct_02 var_06, Struct_02 var_07) {
                    if (var_06.fn_01() != var_07.fn_01()) {
                        return Integer.compare(var_06.fn_01(), var_07.fn_01());
                    }
                    return Integer.compare(var_06.fn_02(), var_07.fn_02());
                }
            });

            List<Struct_02> var_08 = new ArrayList<>();
            var_08.add(var_05.get(0));

            for (int var_09 = 1; var_09 < var_05.size(); var_09++) {
                Struct_02 var_10 = var_05.get(var_09);
                Struct_02 var_11 = var_08.get(var_08.size() - 1);

                if (var_10.fn_01() <= var_11.fn_02()) {
                    int var_12 = Math.max(var_11.fn_02(), var_10.fn_02());
                    var_08.set(var_08.size() - 1, new Struct_02(var_11.fn_01(), var_12));
                } else {
                    var_08.add(var_10);
                }
            }
            return var_08;
        }

        public static List<Struct_02> fn_05(Struct_02 var_13, List<Struct_02> var_14) {
            List<Struct_02> var_15 = new ArrayList<>();
            for (int var_09 = 0; var_09 < var_14.size(); var_09++) {
                if (var_13.fn_03(var_14.get(var_09))) {
                    var_15.add(var_14.get(var_09));
                }
            }
            return var_15;
        }

        public static List<Struct_02> fn_06(int var_16, int var_17, List<Struct_02> var_18) {
            if (var_16 >= var_17) {
                return Collections.emptyList();
            }
            List<Struct_02> var_08 = fn_04(var_18);
            List<Struct_02> var_19 = new ArrayList<>();
            int var_20 = var_16;

            for (int var_09 = 0; var_09 < var_08.size(); var_09++) {
                Struct_02 var_21 = var_08.get(var_09);
                if (var_21.fn_02() <= var_16) continue;
                if (var_21.fn_01() >= var_17) break;

                int var_22 = Math.max(var_20, var_21.fn_01());
                if (var_22 > var_20) {
                    var_19.add(new Struct_02(var_20, var_22));
                }
                var_20 = Math.max(var_20, var_21.fn_02());
            }

            if (var_20 < var_17) {
                var_19.add(new Struct_02(var_20, var_17));
            }
            return var_19;
        }
    }

    public static void main(String[] args) {
        List<Struct_02> var_23 = new ArrayList<>();
        var_23.add(new Struct_02(1, 4));
        var_23.add(new Struct_02(3, 7));
        var_23.add(new Struct_02(9, 12));
        var_23.add(new Struct_02(11, 15));
        var_23.add(new Struct_02(18, 20));

        List<Struct_02> var_08 = Struct_03.fn_04(var_23);
        if (var_08.size() != 3 || var_08.get(0).fn_02() != 7) {
            throw new IllegalStateException("Merge test failed");
        }

        List<Struct_02> var_15 = Struct_03.fn_05(new Struct_02(6, 10), var_08);
        if (var_15.size() != 2) {
            throw new IllegalStateException("Conflict detection failed");
        }

        List<Struct_02> var_19 = Struct_03.fn_06(0, 24, var_08);
        if (var_19.size() != 4) {
            throw new IllegalStateException("Gap detection failed");
        }

        StringBuilder var_24 = new StringBuilder();
        for (int var_09 = 0; var_09 < var_08.size(); var_09++) {
            if (var_09 > 0) var_24.append(",");
            var_24.append(var_08.get(var_09).toString());
        }

        StringBuilder var_25 = new StringBuilder();
        for (int var_09 = 0; var_09 < var_15.size(); var_09++) {
            if (var_09 > 0) var_25.append(",");
            var_25.append(var_15.get(var_09).toString());
        }

        StringBuilder var_26 = new StringBuilder();
        for (int var_09 = 0; var_09 < var_19.size(); var_09++) {
            if (var_09 > 0) var_26.append(",");
            var_26.append(var_19.get(var_09).toString());
        }

        System.out.println("MERGED:" + var_24.toString() + ";CONFLICTS:" + var_25.toString() + ";GAPS:" + var_26.toString());
    }
}
// [END_LOGIC_BLOCK]

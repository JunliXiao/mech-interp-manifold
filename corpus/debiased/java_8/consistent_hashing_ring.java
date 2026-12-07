import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.TreeMap;



class Struct_01 {

    public static long fn_01(String var_01) {
        long var_02 = 2166136261L;
        long var_03 = 16777619L;
        long var_04 = var_02;
        byte[] var_05 = var_01.getBytes();
        for (int var_06 = 0; var_06 < var_05.length; var_06++) {
            var_04 ^= (var_05[var_06] & 0xFF);
            var_04 = (var_04 * var_03) & 0xFFFFFFFFL;
        }
        return var_04;
    }

    public static class Struct_02 {
        private final int var_07;
        private final TreeMap<Long, String> var_08;
        private final Set<String> var_09;

        public Struct_02(int var_07) {
            if (var_07 <= 0) {
                throw new IllegalArgumentException("Replicas count must be positive");
            }
            this.var_07 = var_07;
            this.var_08 = new TreeMap<>();
            this.var_09 = new HashSet<>();
        }

        public void fn_02(String var_10) {
            if (var_10 == null || var_10.isEmpty()) {
                throw new IllegalArgumentException("Node identifier cannot be empty");
            }
            if (var_09.contains(var_10)) {
                return;
            }
            var_09.add(var_10);
            for (int var_06 = 0; var_06 < var_07; var_06++) {
                String var_11 = var_10 + "#VN" + var_06;
                long var_12 = fn_01(var_11);
                var_08.put(var_12, var_10);
            }
        }

        public void fn_03(String var_10) {
            if (!var_09.contains(var_10)) {
                return;
            }
            var_09.remove(var_10);
            for (int var_06 = 0; var_06 < var_07; var_06++) {
                String var_11 = var_10 + "#VN" + var_06;
                long var_12 = fn_01(var_11);
                var_08.remove(var_12);
            }
        }

        public String fn_04(String var_13) {
            if (var_08.isEmpty()) {
                return null;
            }
            long var_14 = fn_01(var_13);
            Long var_15 = var_08.ceilingKey(var_14);
            if (var_15 == null) {
                var_15 = var_08.firstKey();
            }
            return var_08.get(var_15);
        }
    }

    public static void main(String[] args) {
        Struct_02 var_08 = new Struct_02(3);
        var_08.fn_02("node-alpha");
        var_08.fn_02("node-beta");
        var_08.fn_02("node-gamma");

        String[] var_16 = new String[]{"user:1001", "user:1002", "user:1003", "user:1004", "user:1005"};
        for (int var_06 = 0; var_06 < var_16.length; var_06++) {
            String var_10 = var_08.fn_04(var_16[var_06]);
            if (var_10 == null) {
                throw new IllegalStateException("Key should map to a valid node");
            }
        }

        var_08.fn_03("node-beta");
        StringBuilder var_17 = new StringBuilder();
        for (int var_06 = 0; var_06 < var_16.length; var_06++) {
            String var_10 = var_08.fn_04(var_16[var_06]);
            if ("node-beta".equals(var_10)) {
                throw new IllegalStateException("Key routed to removed node");
            }
            if (var_06 > 0) var_17.append(";");
            var_17.append(var_16[var_06]).append("->").append(var_10);
        }
        System.out.println("RING_ALLOCATIONS:" + var_17.toString());
    }
}
// [END_LOGIC_BLOCK]

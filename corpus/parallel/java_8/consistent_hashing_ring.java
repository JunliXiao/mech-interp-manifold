import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.TreeMap;

/**
 * Consistent Hashing Ring with Virtual Node Replicas.
 * Employs deterministic 32-bit FNV-1a hashing to distribute keys across cluster nodes.
 */
class consistent_hashing_ring {

    public static long fnv1a32(String text) {
        long fnvOffset = 2166136261L;
        long fnvPrime = 16777619L;
        long hashVal = fnvOffset;
        byte[] bytes = text.getBytes();
        for (int i = 0; i < bytes.length; i++) {
            hashVal ^= (bytes[i] & 0xFF);
            hashVal = (hashVal * fnvPrime) & 0xFFFFFFFFL;
        }
        return hashVal;
    }

    public static class HashRingEngine {
        private final int replicas;
        private final TreeMap<Long, String> ring;
        private final Set<String> nodes;

        public HashRingEngine(int replicas) {
            if (replicas <= 0) {
                throw new IllegalArgumentException("Replicas count must be positive");
            }
            this.replicas = replicas;
            this.ring = new TreeMap<>();
            this.nodes = new HashSet<>();
        }

        public void addNode(String node) {
            if (node == null || node.isEmpty()) {
                throw new IllegalArgumentException("Node identifier cannot be empty");
            }
            if (nodes.contains(node)) {
                return;
            }
            nodes.add(node);
            for (int i = 0; i < replicas; i++) {
                String vnodeKey = node + "#VN" + i;
                long vnodeHash = fnv1a32(vnodeKey);
                ring.put(vnodeHash, node);
            }
        }

        public void removeNode(String node) {
            if (!nodes.contains(node)) {
                return;
            }
            nodes.remove(node);
            for (int i = 0; i < replicas; i++) {
                String vnodeKey = node + "#VN" + i;
                long vnodeHash = fnv1a32(vnodeKey);
                ring.remove(vnodeHash);
            }
        }

        public String getNode(String key) {
            if (ring.isEmpty()) {
                return null;
            }
            long keyHash = fnv1a32(key);
            Long targetHash = ring.ceilingKey(keyHash);
            if (targetHash == null) {
                targetHash = ring.firstKey();
            }
            return ring.get(targetHash);
        }
    }

    public static void main(String[] args) {
        HashRingEngine ring = new HashRingEngine(3);
        ring.addNode("node-alpha");
        ring.addNode("node-beta");
        ring.addNode("node-gamma");

        String[] testKeys = new String[]{"user:1001", "user:1002", "user:1003", "user:1004", "user:1005"};
        for (int i = 0; i < testKeys.length; i++) {
            String node = ring.getNode(testKeys[i]);
            if (node == null) {
                throw new IllegalStateException("Key should map to a valid node");
            }
        }

        ring.removeNode("node-beta");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < testKeys.length; i++) {
            String node = ring.getNode(testKeys[i]);
            if ("node-beta".equals(node)) {
                throw new IllegalStateException("Key routed to removed node");
            }
            if (i > 0) sb.append(";");
            sb.append(testKeys[i]).append("->").append(node);
        }
        System.out.println("RING_ALLOCATIONS:" + sb.toString());
    }
}
// [END_LOGIC_BLOCK]

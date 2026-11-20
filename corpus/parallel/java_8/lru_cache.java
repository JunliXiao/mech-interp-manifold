import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * LRU (Least Recently Used) Cache Implementation.
 * Uses a doubly linked list coupled with a HashMap for O(1) access and eviction.
 */
class lru_cache {

    public static class DListNode {
        String key;
        int value;
        DListNode prev;
        DListNode next;

        public DListNode() {
            this.key = "";
            this.value = 0;
        }

        public DListNode(String key, int value) {
            this.key = key;
            this.value = value;
        }
    }

    public static class LRUCacheEngine {
        private final int capacity;
        private int size;
        private final Map<String, DListNode> cacheMap;
        private final DListNode head;
        private final DListNode tail;

        public LRUCacheEngine(int capacity) {
            if (capacity <= 0) {
                throw new IllegalArgumentException("Cache capacity must be strictly positive: " + capacity);
            }
            this.capacity = capacity;
            this.size = 0;
            this.cacheMap = new HashMap<>();

            this.head = new DListNode();
            this.tail = new DListNode();
            this.head.next = this.tail;
            this.tail.prev = this.head;
        }

        private void addNodeToHead(DListNode node) {
            node.prev = head;
            node.next = head.next;
            head.next.prev = node;
            head.next = node;
        }

        private void removeNode(DListNode node) {
            DListNode prevNode = node.prev;
            DListNode nextNode = node.next;
            if (prevNode != null) {
                prevNode.next = nextNode;
            }
            if (nextNode != null) {
                nextNode.prev = prevNode;
            }
        }

        private void moveToHead(DListNode node) {
            removeNode(node);
            addNodeToHead(node);
        }

        private DListNode popTail() {
            DListNode res = tail.prev;
            if (res == null || res == head) {
                throw new IllegalStateException("Cannot pop from empty LRU cache");
            }
            removeNode(res);
            return res;
        }

        public Integer get(String key) {
            DListNode node = cacheMap.get(key);
            if (node == null) {
                return null;
            }
            moveToHead(node);
            return node.value;
        }

        public void put(String key, int value) {
            DListNode node = cacheMap.get(key);
            if (node != null) {
                node.value = value;
                moveToHead(node);
                return;
            }

            DListNode newNode = new DListNode(key, value);
            cacheMap.put(key, newNode);
            addNodeToHead(newNode);
            size++;

            if (size > capacity) {
                DListNode tailNode = popTail();
                cacheMap.remove(tailNode.key);
                size--;
            }
        }

        public List<String> orderedKeys() {
            List<String> keys = new ArrayList<>();
            DListNode curr = head.next;
            while (curr != null && curr != tail) {
                keys.add(curr.key);
                curr = curr.next;
            }
            return keys;
        }
    }

    public static void main(String[] args) {
        LRUCacheEngine cache = new LRUCacheEngine(3);
        cache.put("alpha", 100);
        cache.put("beta", 200);
        cache.put("gamma", 300);

        Integer valAlpha = cache.get("alpha");
        if (valAlpha == null || valAlpha != 100) {
            throw new IllegalStateException("Expected key alpha to yield 100");
        }

        cache.put("delta", 400);
        if (cache.get("beta") != null) {
            throw new IllegalStateException("Key beta was expected to be evicted");
        }

        List<String> keys = cache.orderedKeys();
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < keys.size(); i++) {
            if (i > 0) sb.append(",");
            sb.append(keys.get(i));
        }
        System.out.println("LRU_KEYS:" + sb.toString());
    }
}
// [END_LOGIC_BLOCK]

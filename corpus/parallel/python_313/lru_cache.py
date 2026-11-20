"""LRU (Least Recently Used) Cache Implementation.

Combines a doubly-linked list with a hash map to achieve O(1) time
complexity for both cache lookup and element eviction.
"""

from __future__ import annotations

from dataclasses import dataclass


class DListNode:
    """Internal doubly linked list node holding key-value mapping."""

    def __init__(self, key: str = "", value: int = 0) -> None:
        self.key: str = key
        self.value: int = value
        self.prev: DListNode | None = None
        self.next: DListNode | None = None


class LRUCache:
    """Fixed-capacity Least Recently Used Cache."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"Cache capacity must be strictly positive: {capacity}")
        self.capacity: int = capacity
        self.size: int = 0
        self.cache_map: dict[str, DListNode] = {}

        # Sentinel pseudo-head and pseudo-tail nodes
        self.head: DListNode = DListNode()
        self.tail: DListNode = DListNode()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _add_node_to_head(self, node: DListNode) -> None:
        """Insert node right after pseudo-head (most recently used)."""
        node.prev = self.head
        node.next = self.head.next
        if self.head.next is not None:
            self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node: DListNode) -> None:
        """Unlink an existing node from the doubly linked list."""
        prev_node = node.prev
        next_node = node.next
        if prev_node is not None:
            prev_node.next = next_node
        if next_node is not None:
            next_node.prev = prev_node

    def _move_to_head(self, node: DListNode) -> None:
        """Relocate an existing node to the most recently used position."""
        self._remove_node(node)
        self._add_node_to_head(node)

    def _pop_tail(self) -> DListNode:
        """Evict and return the least recently used node right before tail."""
        res = self.tail.prev
        if res is None or res == self.head:
            raise RuntimeError("Cannot pop from empty LRU cache list")
        self._remove_node(res)
        return res

    def get(self, key: str) -> int | None:
        """Retrieve value by key and update recency. Returns None if absent."""
        node = self.cache_map.get(key)
        if node is None:
            return None
        self._move_to_head(node)
        return node.value

    def put(self, key: str, value: int) -> None:
        """Insert or update key-value pair, evicting LRU element if capacity is exceeded."""
        node = self.cache_map.get(key)
        if node is not None:
            node.value = value
            self._move_to_head(node)
            return

        new_node = DListNode(key=key, value=value)
        self.cache_map[key] = new_node
        self._add_node_to_head(new_node)
        self.size += 1

        if self.size > self.capacity:
            tail_node = self._pop_tail()
            del self.cache_map[tail_node.key]
            self.size -= 1

    def ordered_keys(self) -> list[str]:
        """Return list of keys ordered from most to least recently used."""
        keys: list[str] = []
        curr = self.head.next
        while curr is not None and curr != self.tail:
            keys.append(curr.key)
            curr = curr.next
        return keys


def execute_lru_test() -> list[str]:
    """Execute a deterministic sequence of operations to verify LRU correctness."""
    cache = LRUCache(capacity=3)
    cache.put("alpha", 100)
    cache.put("beta", 200)
    cache.put("gamma", 300)

    # Touch "alpha", making "beta" the LRU entry
    val_alpha = cache.get("alpha")
    assert val_alpha == 100, f"Expected 100, got {val_alpha}"

    # Insert "delta", which should evict "beta"
    cache.put("delta", 400)
    assert cache.get("beta") is None, "Key 'beta' should have been evicted"

    # Verify current ordered keys
    keys = cache.ordered_keys()
    assert keys == ["delta", "alpha", "gamma"], f"Unexpected key order: {keys}"
    return keys


if __name__ == "__main__":
    final_keys = execute_lru_test()
    print("LRU_KEYS:" + ",".join(final_keys))

# [END_LOGIC_BLOCK]

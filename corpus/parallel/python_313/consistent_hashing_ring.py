"""Consistent Hashing Ring with Virtual Node Replicas.

Maps arbitrary string keys to distributed backend cluster nodes using
a deterministic 32-bit FNV-1a hash ring to ensure strict idempotency.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass


def fnv1a_32(text: str) -> int:
    """Deterministic 32-bit FNV-1a non-cryptographic hash."""
    fnv_offset = 2166136261
    fnv_prime = 16777619
    hash_val = fnv_offset
    for byte in text.encode("utf-8"):
        hash_val ^= byte
        hash_val = (hash_val * fnv_prime) & 0xFFFFFFFF
    return hash_val


class ConsistentHashRing:
    """Consistent hashing ring distributing keys across physical nodes via virtual replicas."""

    def __init__(self, replicas: int = 3) -> None:
        if replicas <= 0:
            raise ValueError("Replicas count must be positive")
        self.replicas: int = replicas
        self.ring: dict[int, str] = {}
        self.sorted_hashes: list[int] = []
        self.nodes: set[str] = set()

    def add_node(self, node: str) -> None:
        """Add physical node and its virtual replicas onto the hash ring."""
        if not node:
            raise ValueError("Node identifier cannot be empty")
        if node in self.nodes:
            return
        self.nodes.add(node)

        for i in range(self.replicas):
            vnode_key = f"{node}#VN{i}"
            vnode_hash = fnv1a_32(vnode_key)
            self.ring[vnode_hash] = node
            bisect.insort(self.sorted_hashes, vnode_hash)

    def remove_node(self, node: str) -> None:
        """Remove physical node and all associated virtual replicas from ring."""
        if node not in self.nodes:
            return
        self.nodes.remove(node)

        for i in range(self.replicas):
            vnode_key = f"{node}#VN{i}"
            vnode_hash = fnv1a_32(vnode_key)
            if vnode_hash in self.ring:
                del self.ring[vnode_hash]
                idx = bisect.bisect_left(self.sorted_hashes, vnode_hash)
                if idx < len(self.sorted_hashes) and self.sorted_hashes[idx] == vnode_hash:
                    self.sorted_hashes.pop(idx)

    def get_node(self, key: str) -> str | None:
        """Map key to the closest node clockwise along the ring."""
        if not self.sorted_hashes:
            return None

        key_hash = fnv1a_32(key)
        # Find first virtual node with hash >= key_hash
        idx = bisect.bisect_left(self.sorted_hashes, key_hash)
        if idx == len(self.sorted_hashes):
            # Wrap around to beginning of ring
            idx = 0

        target_hash = self.sorted_hashes[idx]
        return self.ring[target_hash]


def execute_consistent_hashing_test() -> list[tuple[str, str | None]]:
    """Verify deterministic key distribution across nodes with addition and removal."""
    ring = ConsistentHashRing(replicas=3)
    ring.add_node("node-alpha")
    ring.add_node("node-beta")
    ring.add_node("node-gamma")

    test_keys = ["user:1001", "user:1002", "user:1003", "user:1004", "user:1005"]
    initial_allocations = [(k, ring.get_node(k)) for k in test_keys]

    # Verify every key mapped to an active node
    for key, node in initial_allocations:
        assert node in {"node-alpha", "node-beta", "node-gamma"}

    # Remove node-beta and verify re-routing
    ring.remove_node("node-beta")
    post_removal = [(k, ring.get_node(k)) for k in test_keys]
    for key, node in post_removal:
        assert node in {"node-alpha", "node-gamma"}, f"Key {key} still routed to removed node"

    return post_removal


if __name__ == "__main__":
    allocations = execute_consistent_hashing_test()
    formatted = ";".join(f"{k}->{n}" for k, n in allocations)
    print(f"RING_ALLOCATIONS:{formatted}")

# [END_LOGIC_BLOCK]

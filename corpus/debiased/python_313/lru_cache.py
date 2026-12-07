"""LRU (Least Recently Used) Cache Implementation.

Combines a doubly-linked list with a hash map to achieve O(1) time
complexity for both cache lookup and element eviction.
"""
from __future__ import annotations
from dataclasses import dataclass

class Struct_01:
    """Logic block operation."""

    def __init__(self, var_01: str='', var_02: int=0) -> None:
        self.var_01: str = var_01
        self.var_02: int = var_02
        self.prev: Struct_01 | None = None
        self.next: Struct_01 | None = None

class Struct_02:
    """Logic block operation."""

    def __init__(self, var_03: int) -> None:
        if var_03 <= 0:
            raise ValueError(f'Cache capacity must be strictly positive: {var_03}')
        self.var_03: int = var_03
        self.size: int = 0
        self.cache_map: dict[str, Struct_01] = {}
        self.head: Struct_01 = Struct_01()
        self.tail: Struct_01 = Struct_01()
        self.head.next = self.tail
        self.tail.prev = self.head

    def fn_01(self, var_04: Struct_01) -> None:
        """Logic block operation."""
        var_04.prev = self.head
        var_04.next = self.head.next
        if self.head.next is not None:
            self.head.next.prev = var_04
        self.head.next = var_04

    def fn_02(self, var_04: Struct_01) -> None:
        """Logic block operation."""
        var_05 = var_04.prev
        var_06 = var_04.next
        if var_05 is not None:
            var_05.next = var_06
        if var_06 is not None:
            var_06.prev = var_05

    def fn_03(self, var_04: Struct_01) -> None:
        """Logic block operation."""
        self.fn_02(var_04)
        self.fn_01(var_04)

    def fn_04(self) -> Struct_01:
        """Logic block operation."""
        var_07 = self.tail.prev
        if var_07 is None or var_07 == self.head:
            raise RuntimeError('Cannot pop from empty LRU cache list')
        self.fn_02(var_07)
        return var_07

    def get(self, var_01: str) -> int | None:
        """Logic block operation."""
        var_04 = self.cache_map.get(var_01)
        if var_04 is None:
            return None
        self.fn_03(var_04)
        return var_04.var_02

    def fn_05(self, var_01: str, var_02: int) -> None:
        """Logic block operation."""
        var_04 = self.cache_map.get(var_01)
        if var_04 is not None:
            var_04.var_02 = var_02
            self.fn_03(var_04)
            return
        var_08 = Struct_01(var_01=var_01, var_02=var_02)
        self.cache_map[var_01] = var_08
        self.fn_01(var_08)
        self.size += 1
        if self.size > self.var_03:
            var_09 = self.fn_04()
            del self.cache_map[var_09.var_01]
            self.size -= 1

    def fn_06(self) -> list[str]:
        """Logic block operation."""
        keys: list[str] = []
        var_10 = self.head.next
        while var_10 is not None and var_10 != self.tail:
            keys.append(var_10.var_01)
            var_10 = var_10.next
        return keys

def fn_07() -> list[str]:
    """Logic block operation."""
    var_11 = Struct_02(var_03=3)
    var_11.fn_05('alpha', 100)
    var_11.fn_05('beta', 200)
    var_11.fn_05('gamma', 300)
    var_12 = var_11.get('alpha')
    assert var_12 == 100, f'Expected 100, got {var_12}'
    var_11.fn_05('delta', 400)
    assert var_11.get('beta') is None, "Key 'beta' should have been evicted"
    keys = var_11.fn_06()
    assert keys == ['delta', 'alpha', 'gamma'], f'Unexpected key order: {keys}'
    return keys
if __name__ == '__main__':
    var_13 = fn_07()
    print('LRU_KEYS:' + ','.join(var_13))
# [END_LOGIC_BLOCK]

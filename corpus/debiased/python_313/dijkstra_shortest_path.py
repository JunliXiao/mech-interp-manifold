"""Dijkstra Shortest Path Algorithm with Priority Queue.

Computes the shortest path from a source vertex to all other vertices
in a weighted directed graph with non-negative edge weights.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import heapq

@dataclass(frozen=True)
class Struct_01:
    """Logic block operation."""
    var_01: int
    var_02: int

    def __post_init__(self) -> None:
        if self.var_02 < 0:
            raise ValueError(f'Negative weight not allowed: {self.var_02}')

@dataclass(frozen=True)
class Struct_02:
    """Logic block operation."""
    var_03: int
    var_04: dict[int, int]
    var_05: dict[int, int | None]

    def fn_01(self, var_06: int) -> list[int]:
        """Logic block operation."""
        if var_06 not in self.var_04 or self.var_04[var_06] == -1:
            return []
        var_07: list[int] = []
        var_08: int | None = var_06
        while var_08 is not None:
            var_07.append(var_08)
            if var_08 == self.var_03:
                break
            var_08 = self.var_05.get(var_08)
        var_07.reverse()
        return var_07 if var_07 and var_07[0] == self.var_03 else []

class Struct_03:
    """Logic block operation."""

    def __init__(self, var_09: int) -> None:
        if var_09 <= 0:
            raise ValueError('Vertex count must be positive')
        self.var_09 = var_09
        self.adjacency: dict[int, list[Struct_01]] = {var_10: [] for var_10 in range(var_09)}

    def fn_02(self, var_03: int, var_01: int, var_02: int) -> None:
        """Logic block operation."""
        if not (0 <= var_03 < self.var_09 and 0 <= var_01 < self.var_09):
            raise IndexError('Vertex index out of range')
        self.adjacency[var_03].append(Struct_01(var_01=var_01, var_02=var_02))

    def fn_03(self, var_03: int) -> Struct_02:
        """Logic block operation."""
        if not 0 <= var_03 < self.var_09:
            raise IndexError(f'Source vertex {var_03} out of bounds')
        var_04: dict[int, int] = {var_11: -1 for var_11 in range(self.var_09)}
        var_05: dict[int, int | None] = {var_11: None for var_11 in range(self.var_09)}
        var_12: set[int] = set()
        var_04[var_03] = 0
        var_13: list[tuple[int, int]] = [(0, var_03)]
        while var_13:
            var_14, var_15 = heapq.heappop(var_13)
            if var_15 in var_12:
                continue
            var_12.add(var_15)
            for var_16 in self.adjacency[var_15]:
                var_11 = var_16.var_01
                var_02 = var_16.var_02
                if var_11 in var_12:
                    continue
                var_17 = var_14 + var_02
                if var_04[var_11] == -1 or var_17 < var_04[var_11]:
                    var_04[var_11] = var_17
                    var_05[var_11] = var_15
                    heapq.heappush(var_13, (var_17, var_11))
        return Struct_02(var_03=var_03, var_04=var_04, var_05=var_05)

def fn_04() -> tuple[dict[int, int], list[int]]:
    """Logic block operation."""
    var_18 = Struct_03(var_09=6)
    var_18.fn_02(0, 1, 7)
    var_18.fn_02(0, 2, 9)
    var_18.fn_02(0, 5, 14)
    var_18.fn_02(1, 2, 10)
    var_18.fn_02(1, 3, 15)
    var_18.fn_02(2, 3, 11)
    var_18.fn_02(2, 5, 2)
    var_18.fn_02(3, 4, 6)
    var_18.fn_02(4, 5, 9)
    var_19 = var_18.fn_03(var_03=0)
    var_20 = var_19.fn_01(var_06=4)
    var_21 = {0: 0, 1: 7, 2: 9, 3: 20, 4: 26, 5: 11}
    assert var_19.var_04 == var_21, f'Distance mismatch: {var_19.var_04}'
    assert var_20 == [0, 2, 3, 4], f'Path mismatch: {var_20}'
    return (var_19.var_04, var_20)
if __name__ == '__main__':
    var_04, var_07 = fn_04()
    var_22 = ','.join((f'{var_23}:{var_11}' for var_23, var_11 in sorted(var_04.items())))
    print(f'DIST:[{var_22}];PATH:{var_07}')
# [END_LOGIC_BLOCK]

"""Kahn's Algorithm for Directed Acyclic Graph (DAG) Topological Sorting.

Detects cycles and produces a linear ordering of vertices consistent
with the directed edge dependencies.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class Struct_01:
    """Logic block operation."""
    var_01: bool
    var_02: list[str]

class Struct_02:
    """Logic block operation."""

    def __init__(self) -> None:
        self.adjacency: dict[str, list[str]] = {}
        self.in_degree: dict[str, int] = {}

    def fn_01(self, var_03: str) -> None:
        """Logic block operation."""
        if var_03 not in self.adjacency:
            self.adjacency[var_03] = []
        if var_03 not in self.in_degree:
            self.in_degree[var_03] = 0

    def fn_02(self, var_04: str, var_05: str) -> None:
        """Logic block operation."""
        self.fn_01(var_04)
        self.fn_01(var_05)
        self.adjacency[var_04].append(var_05)
        self.in_degree[var_05] += 1

    def sort(self) -> Struct_01:
        """Logic block operation."""
        var_06: dict[str, int] = dict(self.in_degree)
        var_07 = [var_03 for var_03, var_08 in var_06.items() if var_08 == 0]
        var_07.sort()
        var_09: deque[str] = deque(var_07)
        var_10: list[str] = []
        while var_09:
            var_11 = var_09.popleft()
            var_10.append(var_11)
            var_12 = sorted(self.adjacency.get(var_11, []))
            for var_13 in var_12:
                var_06[var_13] -= 1
                if var_06[var_13] == 0:
                    var_09.append(var_13)
        var_01 = len(var_10) != len(self.in_degree)
        return Struct_01(var_01=var_01, var_02=[] if var_01 else var_10)

def fn_03() -> tuple[list[str], bool]:
    """Logic block operation."""
    var_14 = Struct_02()
    var_14.fn_02('compile', 'test')
    var_14.fn_02('lint', 'test')
    var_14.fn_02('test', 'package')
    var_14.fn_02('package', 'deploy')
    var_15 = var_14.sort()
    assert not var_15.var_01, 'DAG incorrectly classified as cyclic'
    assert var_15.var_02 == ['compile', 'lint', 'test', 'package', 'deploy']
    var_16 = Struct_02()
    var_16.fn_02('A', 'B')
    var_16.fn_02('B', 'C')
    var_16.fn_02('C', 'A')
    var_17 = var_16.sort()
    assert var_17.var_01, 'Cycle went undetected'
    return (var_15.var_02, var_17.var_01)
if __name__ == '__main__':
    var_18, var_19 = fn_03()
    print(f"TOPO_ORDER:{','.join(var_18)};CYCLE_DETECTED:{var_19}")
# [END_LOGIC_BLOCK]

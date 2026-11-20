"""Kahn's Algorithm for Directed Acyclic Graph (DAG) Topological Sorting.

Detects cycles and produces a linear ordering of vertices consistent
with the directed edge dependencies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TopoSortResult:
    """Output container for topological sorting result."""

    has_cycle: bool
    sorted_order: list[str]


class KahnTopologicalSorter:
    """Topological sorting engine using Kahn's in-degree reduction algorithm."""

    def __init__(self) -> None:
        self.adjacency: dict[str, list[str]] = {}
        self.in_degree: dict[str, int] = {}

    def add_node(self, node: str) -> None:
        """Register a node in the graph."""
        if node not in self.adjacency:
            self.adjacency[node] = []
        if node not in self.in_degree:
            self.in_degree[node] = 0

    def add_dependency(self, prerequisite: str, dependent: str) -> None:
        """Add a directed edge indicating prerequisite must precede dependent."""
        self.add_node(prerequisite)
        self.add_node(dependent)
        self.adjacency[prerequisite].append(dependent)
        self.in_degree[dependent] += 1

    def sort(self) -> TopoSortResult:
        """Compute topological sort using Kahn's algorithm."""
        # Work on a copy of in-degrees to preserve idempotency
        current_in_degrees: dict[str, int] = dict(self.in_degree)

        # Initialize queue with all vertices having in-degree of 0
        # Sort node names to guarantee strict deterministic tie-breaking
        zero_in_degree_nodes = [
            node for node, deg in current_in_degrees.items() if deg == 0
        ]
        zero_in_degree_nodes.sort()
        queue: deque[str] = deque(zero_in_degree_nodes)

        visited_order: list[str] = []

        while queue:
            # Pop next available independent vertex
            curr = queue.popleft()
            visited_order.append(curr)

            # Reduce in-degree for all downstream dependent nodes
            downstream = sorted(self.adjacency.get(curr, []))
            for neighbor in downstream:
                current_in_degrees[neighbor] -= 1
                if current_in_degrees[neighbor] == 0:
                    queue.append(neighbor)

        # If visited count does not equal total node count, a cycle exists
        has_cycle = len(visited_order) != len(self.in_degree)
        return TopoSortResult(
            has_cycle=has_cycle,
            sorted_order=[] if has_cycle else visited_order,
        )


def execute_kahn_test() -> tuple[list[str], bool]:
    """Execute test on a DAG and cyclic graph to verify sorting behavior."""
    sorter = KahnTopologicalSorter()
    # Build build dependency pipeline:
    # "compile" -> "test" -> "package" -> "deploy"
    # "lint" -> "test"
    sorter.add_dependency("compile", "test")
    sorter.add_dependency("lint", "test")
    sorter.add_dependency("test", "package")
    sorter.add_dependency("package", "deploy")

    dag_res = sorter.sort()
    assert not dag_res.has_cycle, "DAG incorrectly classified as cyclic"
    assert dag_res.sorted_order == ["compile", "lint", "test", "package", "deploy"]

    # Now introduce a circular dependency: deploy -> compile
    cyclic_sorter = KahnTopologicalSorter()
    cyclic_sorter.add_dependency("A", "B")
    cyclic_sorter.add_dependency("B", "C")
    cyclic_sorter.add_dependency("C", "A")
    cycle_res = cyclic_sorter.sort()
    assert cycle_res.has_cycle, "Cycle went undetected"

    return dag_res.sorted_order, cycle_res.has_cycle


if __name__ == "__main__":
    order, cycle_detected = execute_kahn_test()
    print(f"TOPO_ORDER:{','.join(order)};CYCLE_DETECTED:{cycle_detected}")

# [END_LOGIC_BLOCK]

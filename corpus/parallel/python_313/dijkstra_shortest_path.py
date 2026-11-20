"""Dijkstra Shortest Path Algorithm with Priority Queue.

Computes the shortest path from a source vertex to all other vertices
in a weighted directed graph with non-negative edge weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq


@dataclass(frozen=True)
class Edge:
    """Directed edge with destination vertex and non-negative weight."""

    target: int
    weight: int

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError(f"Negative weight not allowed: {self.weight}")


@dataclass(frozen=True)
class PathResult:
    """Result of Dijkstra execution containing distances and shortest paths."""

    source: int
    distances: dict[int, int]
    predecessors: dict[int, int | None]

    def get_path(self, destination: int) -> list[int]:
        """Reconstruct shortest path sequence from source to destination."""
        if destination not in self.distances or self.distances[destination] == -1:
            return []
        path: list[int] = []
        curr: int | None = destination
        while curr is not None:
            path.append(curr)
            if curr == self.source:
                break
            curr = self.predecessors.get(curr)
        path.reverse()
        return path if path and path[0] == self.source else []


class DijkstraGraph:
    """Adjacency-list based directed graph with Dijkstra pathfinding."""

    def __init__(self, num_vertices: int) -> None:
        if num_vertices <= 0:
            raise ValueError("Vertex count must be positive")
        self.num_vertices = num_vertices
        self.adjacency: dict[int, list[Edge]] = {i: [] for i in range(num_vertices)}

    def add_edge(self, source: int, target: int, weight: int) -> None:
        """Add a weighted directed edge to the graph."""
        if not (0 <= source < self.num_vertices and 0 <= target < self.num_vertices):
            raise IndexError("Vertex index out of range")
        self.adjacency[source].append(Edge(target=target, weight=weight))

    def compute_shortest_paths(self, source: int) -> PathResult:
        """Execute Dijkstra's algorithm from the designated source vertex."""
        if not (0 <= source < self.num_vertices):
            raise IndexError(f"Source vertex {source} out of bounds")

        # Initialize distance map with sentinel -1 representing infinity
        distances: dict[int, int] = {v: -1 for v in range(self.num_vertices)}
        predecessors: dict[int, int | None] = {v: None for v in range(self.num_vertices)}
        visited: set[int] = set()

        distances[source] = 0
        # Priority queue stores tuples of (current_distance, vertex_id)
        pq: list[tuple[int, int]] = [(0, source)]

        while pq:
            curr_dist, u = heapq.heappop(pq)

            if u in visited:
                continue
            visited.add(u)

            for edge in self.adjacency[u]:
                v = edge.target
                weight = edge.weight

                if v in visited:
                    continue

                new_dist = curr_dist + weight
                if distances[v] == -1 or new_dist < distances[v]:
                    distances[v] = new_dist
                    predecessors[v] = u
                    heapq.heappush(pq, (new_dist, v))

        return PathResult(source=source, distances=distances, predecessors=predecessors)


def execute_dijkstra_test() -> tuple[dict[int, int], list[int]]:
    """Self-contained verification run verifying graph path computation."""
    graph = DijkstraGraph(num_vertices=6)
    # Add graph edges
    graph.add_edge(0, 1, 7)
    graph.add_edge(0, 2, 9)
    graph.add_edge(0, 5, 14)
    graph.add_edge(1, 2, 10)
    graph.add_edge(1, 3, 15)
    graph.add_edge(2, 3, 11)
    graph.add_edge(2, 5, 2)
    graph.add_edge(3, 4, 6)
    graph.add_edge(4, 5, 9)

    result = graph.compute_shortest_paths(source=0)
    path_to_4 = result.get_path(destination=4)

    expected_distances = {0: 0, 1: 7, 2: 9, 3: 20, 4: 26, 5: 11}
    assert result.distances == expected_distances, f"Distance mismatch: {result.distances}"
    assert path_to_4 == [0, 2, 3, 4], f"Path mismatch: {path_to_4}"
    return result.distances, path_to_4


if __name__ == "__main__":
    distances, path = execute_dijkstra_test()
    # Pure deterministic output for idempotency
    formatted = ",".join(f"{k}:{v}" for k, v in sorted(distances.items()))
    print(f"DIST:[{formatted}];PATH:{path}")

# [END_LOGIC_BLOCK]

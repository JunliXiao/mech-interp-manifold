import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * Dijkstra Shortest Path Algorithm with Priority Queue.
 * Computes shortest paths in a directed weighted graph with non-negative weights.
 */
class dijkstra_shortest_path {

    public static class Edge {
        private final int target;
        private final int weight;

        public Edge(int target, int weight) {
            if (weight < 0) {
                throw new IllegalArgumentException("Negative weight not allowed: " + weight);
            }
            this.target = target;
            this.weight = weight;
        }

        public int getTarget() {
            return target;
        }

        public int getWeight() {
            return weight;
        }
    }

    public static class PathNode implements Comparable<PathNode> {
        private final int vertex;
        private final int distance;

        public PathNode(int vertex, int distance) {
            this.vertex = vertex;
            this.distance = distance;
        }

        public int getVertex() {
            return vertex;
        }

        public int getDistance() {
            return distance;
        }

        @Override
        public int compareTo(PathNode other) {
            return Integer.compare(this.distance, other.distance);
        }
    }

    public static class PathResult {
        private final int source;
        private final Map<Integer, Integer> distances;
        private final Map<Integer, Integer> predecessors;

        public PathResult(int source, Map<Integer, Integer> distances, Map<Integer, Integer> predecessors) {
            this.source = source;
            this.distances = distances;
            this.predecessors = predecessors;
        }

        public Map<Integer, Integer> getDistances() {
            return distances;
        }

        public List<Integer> getPath(int destination) {
            if (!distances.containsKey(destination) || distances.get(destination) == -1) {
                return Collections.emptyList();
            }
            List<Integer> path = new ArrayList<>();
            Integer curr = destination;
            while (curr != null) {
                path.add(curr);
                if (curr == source) {
                    break;
                }
                curr = predecessors.get(curr);
            }
            Collections.reverse(path);
            if (!path.isEmpty() && path.get(0) == source) {
                return path;
            }
            return Collections.emptyList();
        }
    }

    public static class DijkstraGraph {
        private final int numVertices;
        private final List<List<Edge>> adjacency;

        public DijkstraGraph(int numVertices) {
            if (numVertices <= 0) {
                throw new IllegalArgumentException("Vertex count must be positive");
            }
            this.numVertices = numVertices;
            this.adjacency = new ArrayList<>();
            for (int i = 0; i < numVertices; i++) {
                this.adjacency.add(new ArrayList<Edge>());
            }
        }

        public void addEdge(int source, int target, int weight) {
            if (source < 0 || source >= numVertices || target < 0 || target >= numVertices) {
                throw new IndexOutOfBoundsException("Vertex index out of range");
            }
            adjacency.get(source).add(new Edge(target, weight));
        }

        public PathResult computeShortestPaths(int source) {
            if (source < 0 || source >= numVertices) {
                throw new IndexOutOfBoundsException("Source vertex out of bounds: " + source);
            }

            Map<Integer, Integer> distances = new HashMap<>();
            Map<Integer, Integer> predecessors = new HashMap<>();
            Set<Integer> visited = new HashSet<>();

            for (int v = 0; v < numVertices; v++) {
                distances.put(v, -1);
                predecessors.put(v, null);
            }

            distances.put(source, 0);
            PriorityQueue<PathNode> pq = new PriorityQueue<>();
            pq.offer(new PathNode(source, 0));

            while (!pq.isEmpty()) {
                PathNode current = pq.poll();
                int u = current.getVertex();

                if (visited.contains(u)) {
                    continue;
                }
                visited.add(u);

                for (Edge edge : adjacency.get(u)) {
                    int v = edge.getTarget();
                    int weight = edge.getWeight();

                    if (visited.contains(v)) {
                        continue;
                    }

                    int newDist = current.getDistance() + weight;
                    int currentDistV = distances.get(v);
                    if (currentDistV == -1 || newDist < currentDistV) {
                        distances.put(v, newDist);
                        predecessors.put(v, u);
                        pq.offer(new PathNode(v, newDist));
                    }
                }
            }

            return new PathResult(source, distances, predecessors);
        }
    }

    public static void main(String[] args) {
        DijkstraGraph graph = new DijkstraGraph(6);
        graph.addEdge(0, 1, 7);
        graph.addEdge(0, 2, 9);
        graph.addEdge(0, 5, 14);
        graph.addEdge(1, 2, 10);
        graph.addEdge(1, 3, 15);
        graph.addEdge(2, 3, 11);
        graph.addEdge(2, 5, 2);
        graph.addEdge(3, 4, 6);
        graph.addEdge(4, 5, 9);

        PathResult result = graph.computeShortestPaths(0);
        List<Integer> path = result.getPath(4);

        if (result.getDistances().get(4) != 26) {
            throw new IllegalStateException("Test failed: distance to 4 should be 26");
        }

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 6; i++) {
            if (i > 0) sb.append(",");
            sb.append(i).append(":").append(result.getDistances().get(i));
        }
        System.out.println("DIST:[" + sb.toString() + "];PATH:" + path.toString());
    }
}
// [END_LOGIC_BLOCK]

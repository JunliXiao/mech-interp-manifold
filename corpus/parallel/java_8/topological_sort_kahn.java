import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Queue;

/**
 * Kahn's Algorithm for Directed Acyclic Graph (DAG) Topological Sorting.
 * Detects cycles and produces a deterministic linear ordering of nodes.
 */
class topological_sort_kahn {

    public static class TopoResult {
        private final boolean hasCycle;
        private final List<String> sortedOrder;

        public TopoResult(boolean hasCycle, List<String> sortedOrder) {
            this.hasCycle = hasCycle;
            this.sortedOrder = sortedOrder;
        }

        public boolean isHasCycle() {
            return hasCycle;
        }

        public List<String> getSortedOrder() {
            return sortedOrder;
        }
    }

    public static class KahnGraph {
        private final Map<String, List<String>> adjacency;
        private final Map<String, Integer> inDegrees;

        public KahnGraph() {
            this.adjacency = new HashMap<>();
            this.inDegrees = new HashMap<>();
        }

        public void addNode(String node) {
            if (!adjacency.containsKey(node)) {
                adjacency.put(node, new ArrayList<String>());
            }
            if (!inDegrees.containsKey(node)) {
                inDegrees.put(node, 0);
            }
        }

        public void addDependency(String prerequisite, String dependent) {
            addNode(prerequisite);
            addNode(dependent);
            adjacency.get(prerequisite).add(dependent);
            inDegrees.put(dependent, inDegrees.get(dependent) + 1);
        }

        public TopoResult sort() {
            Map<String, Integer> currentInDegrees = new HashMap<>(inDegrees);
            List<String> zeroInDegreeNodes = new ArrayList<>();

            for (Map.Entry<String, Integer> entry : currentInDegrees.entrySet()) {
                if (entry.getValue() == 0) {
                    zeroInDegreeNodes.add(entry.getKey());
                }
            }

            // Sort initial zero-in-degree vertices for deterministic tie-breaking
            Collections.sort(zeroInDegreeNodes);
            Queue<String> queue = new ArrayDeque<>(zeroInDegreeNodes);
            List<String> visitedOrder = new ArrayList<>();

            while (!queue.isEmpty()) {
                String curr = queue.poll();
                visitedOrder.add(curr);

                List<String> neighbors = new ArrayList<>(adjacency.get(curr));
                Collections.sort(neighbors);

                for (String neighbor : neighbors) {
                    int deg = currentInDegrees.get(neighbor) - 1;
                    currentInDegrees.put(neighbor, deg);
                    if (deg == 0) {
                        queue.offer(neighbor);
                    }
                }
            }

            boolean hasCycle = visitedOrder.size() != inDegrees.size();
            return new TopoResult(hasCycle, hasCycle ? Collections.<String>emptyList() : visitedOrder);
        }
    }

    public static void main(String[] args) {
        KahnGraph graph = new KahnGraph();
        graph.addDependency("compile", "test");
        graph.addDependency("lint", "test");
        graph.addDependency("test", "package");
        graph.addDependency("package", "deploy");

        TopoResult dagRes = graph.sort();
        if (dagRes.isHasCycle()) {
            throw new IllegalStateException("DAG should not contain a cycle");
        }

        KahnGraph cyclicGraph = new KahnGraph();
        cyclicGraph.addDependency("A", "B");
        cyclicGraph.addDependency("B", "C");
        cyclicGraph.addDependency("C", "A");
        TopoResult cycleRes = cyclicGraph.sort();

        if (!cycleRes.isHasCycle()) {
            throw new IllegalStateException("Cyclic graph went undetected");
        }

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < dagRes.getSortedOrder().size(); i++) {
            if (i > 0) sb.append(",");
            sb.append(dagRes.getSortedOrder().get(i));
        }
        System.out.println("TOPO_ORDER:" + sb.toString() + ";CYCLE_DETECTED:" + cycleRes.isHasCycle());
    }
}
// [END_LOGIC_BLOCK]

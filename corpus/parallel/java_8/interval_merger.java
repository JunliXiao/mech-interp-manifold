import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

/**
 * Interval Merger and Schedule Conflict Detector.
 * Merges overlapping intervals, identifies conflicting bookings, and extracts free schedule gaps.
 */
class interval_merger {

    public static class Interval {
        private final int start;
        private final int end;

        public Interval(int start, int end) {
            if (start > end) {
                throw new IllegalArgumentException("Invalid interval: start " + start + " > end " + end);
            }
            this.start = start;
            this.end = end;
        }

        public int getStart() { return start; }
        public int getEnd() { return end; }

        public boolean overlapsWith(Interval other) {
            return Math.max(this.start, other.start) <= Math.min(this.end, other.end);
        }

        @Override
        public String toString() {
            return "[" + start + "," + end + "]";
        }
    }

    public static class ScheduleEngine {

        public static List<Interval> mergeIntervals(List<Interval> intervals) {
            if (intervals == null || intervals.isEmpty()) {
                return Collections.emptyList();
            }

            List<Interval> sorted = new ArrayList<>(intervals);
            Collections.sort(sorted, new Comparator<Interval>() {
                @Override
                public int compare(Interval o1, Interval o2) {
                    if (o1.getStart() != o2.getStart()) {
                        return Integer.compare(o1.getStart(), o2.getStart());
                    }
                    return Integer.compare(o1.getEnd(), o2.getEnd());
                }
            });

            List<Interval> merged = new ArrayList<>();
            merged.add(sorted.get(0));

            for (int i = 1; i < sorted.size(); i++) {
                Interval curr = sorted.get(i);
                Interval prev = merged.get(merged.size() - 1);

                if (curr.getStart() <= prev.getEnd()) {
                    int newEnd = Math.max(prev.getEnd(), curr.getEnd());
                    merged.set(merged.size() - 1, new Interval(prev.getStart(), newEnd));
                } else {
                    merged.add(curr);
                }
            }
            return merged;
        }

        public static List<Interval> findConflicts(Interval target, List<Interval> existing) {
            List<Interval> conflicts = new ArrayList<>();
            for (int i = 0; i < existing.size(); i++) {
                if (target.overlapsWith(existing.get(i))) {
                    conflicts.add(existing.get(i));
                }
            }
            return conflicts;
        }

        public static List<Interval> findFreeGaps(int boundaryStart, int boundaryEnd, List<Interval> schedule) {
            if (boundaryStart >= boundaryEnd) {
                return Collections.emptyList();
            }
            List<Interval> merged = mergeIntervals(schedule);
            List<Interval> gaps = new ArrayList<>();
            int currPos = boundaryStart;

            for (int i = 0; i < merged.size(); i++) {
                Interval interval = merged.get(i);
                if (interval.getEnd() <= boundaryStart) continue;
                if (interval.getStart() >= boundaryEnd) break;

                int effectiveStart = Math.max(currPos, interval.getStart());
                if (effectiveStart > currPos) {
                    gaps.add(new Interval(currPos, effectiveStart));
                }
                currPos = Math.max(currPos, interval.getEnd());
            }

            if (currPos < boundaryEnd) {
                gaps.add(new Interval(currPos, boundaryEnd));
            }
            return gaps;
        }
    }

    public static void main(String[] args) {
        List<Interval> raw = new ArrayList<>();
        raw.add(new Interval(1, 4));
        raw.add(new Interval(3, 7));
        raw.add(new Interval(9, 12));
        raw.add(new Interval(11, 15));
        raw.add(new Interval(18, 20));

        List<Interval> merged = ScheduleEngine.mergeIntervals(raw);
        if (merged.size() != 3 || merged.get(0).getEnd() != 7) {
            throw new IllegalStateException("Merge test failed");
        }

        List<Interval> conflicts = ScheduleEngine.findConflicts(new Interval(6, 10), merged);
        if (conflicts.size() != 2) {
            throw new IllegalStateException("Conflict detection failed");
        }

        List<Interval> gaps = ScheduleEngine.findFreeGaps(0, 24, merged);
        if (gaps.size() != 4) {
            throw new IllegalStateException("Gap detection failed");
        }

        StringBuilder sbM = new StringBuilder();
        for (int i = 0; i < merged.size(); i++) {
            if (i > 0) sbM.append(",");
            sbM.append(merged.get(i).toString());
        }

        StringBuilder sbC = new StringBuilder();
        for (int i = 0; i < conflicts.size(); i++) {
            if (i > 0) sbC.append(",");
            sbC.append(conflicts.get(i).toString());
        }

        StringBuilder sbG = new StringBuilder();
        for (int i = 0; i < gaps.size(); i++) {
            if (i > 0) sbG.append(",");
            sbG.append(gaps.get(i).toString());
        }

        System.out.println("MERGED:" + sbM.toString() + ";CONFLICTS:" + sbC.toString() + ";GAPS:" + sbG.toString());
    }
}
// [END_LOGIC_BLOCK]

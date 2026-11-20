"""Interval Merger and Schedule Conflict Detector.

Merges overlapping contiguous time intervals, detects conflicts for incoming
bookings, and identifies available gap intervals within schedule boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    """Discrete time interval defined by start and end integer bounds."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError(f"Invalid interval: start {self.start} > end {self.end}")

    def overlaps_with(self, other: Interval) -> bool:
        """Check if this interval overlaps with another interval."""
        return max(self.start, other.start) <= min(self.end, other.end)


class IntervalScheduleManager:
    """Manager for merging and scheduling discrete intervals."""

    @staticmethod
    def merge_intervals(intervals: list[Interval]) -> list[Interval]:
        """Merge all overlapping or consecutive intervals into minimal disjoint intervals."""
        if not intervals:
            return []

        # Sort intervals deterministically by start bound, then end bound
        sorted_intervals = sorted(intervals, key=lambda x: (x.start, x.end))
        merged: list[Interval] = [sorted_intervals[0]]

        for curr in sorted_intervals[1:]:
            prev = merged[-1]
            if curr.start <= prev.end:
                # Overlapping or contiguous: extend previous interval
                new_end = max(prev.end, curr.end)
                merged[-1] = Interval(start=prev.start, end=new_end)
            else:
                merged.append(curr)

        return merged

    @staticmethod
    def find_conflicts(target: Interval, existing: list[Interval]) -> list[Interval]:
        """Identify all existing intervals that intersect with target."""
        conflicts: list[Interval] = []
        for interval in existing:
            if target.overlaps_with(interval):
                conflicts.append(interval)
        return conflicts

    @staticmethod
    def find_free_gaps(boundary_start: int, boundary_end: int, schedule: list[Interval]) -> list[Interval]:
        """Identify all unoccupied gaps within boundary bounds."""
        if boundary_start >= boundary_end:
            return []

        merged = IntervalScheduleManager.merge_intervals(schedule)
        gaps: list[Interval] = []
        curr_pos = boundary_start

        for interval in merged:
            if interval.end <= boundary_start:
                continue
            if interval.start >= boundary_end:
                break

            effective_start = max(curr_pos, interval.start)
            if effective_start > curr_pos:
                gaps.append(Interval(start=curr_pos, end=effective_start))
            curr_pos = max(curr_pos, interval.end)

        if curr_pos < boundary_end:
            gaps.append(Interval(start=curr_pos, end=boundary_end))

        return gaps


def execute_interval_test() -> tuple[list[str], list[str], list[str]]:
    """Verify interval merging, conflict detection, and gap finding."""
    raw_schedule = [
        Interval(1, 4),
        Interval(3, 7),
        Interval(9, 12),
        Interval(11, 15),
        Interval(18, 20),
    ]

    # Step 1: Merge
    merged = IntervalScheduleManager.merge_intervals(raw_schedule)
    assert merged == [Interval(1, 7), Interval(9, 15), Interval(18, 20)]

    # Step 2: Conflict search for booking (6, 10)
    conflicts = IntervalScheduleManager.find_conflicts(Interval(6, 10), merged)
    assert conflicts == [Interval(1, 7), Interval(9, 15)]

    # Step 3: Find gaps in range (0, 24)
    gaps = IntervalScheduleManager.find_free_gaps(0, 24, merged)
    assert gaps == [Interval(0, 1), Interval(7, 9), Interval(15, 18), Interval(20, 24)]

    merged_str = [f"[{i.start},{i.end}]" for i in merged]
    conflicts_str = [f"[{i.start},{i.end}]" for i in conflicts]
    gaps_str = [f"[{i.start},{i.end}]" for i in gaps]

    return merged_str, conflicts_str, gaps_str


if __name__ == "__main__":
    m_list, c_list, g_list = execute_interval_test()
    print(f"MERGED:{','.join(m_list)};CONFLICTS:{','.join(c_list)};GAPS:{','.join(g_list)}")

# [END_LOGIC_BLOCK]

"""Interval Merger and Schedule Conflict Detector.

Merges overlapping contiguous time intervals, detects conflicts for incoming
bookings, and identifies available gap intervals within schedule boundaries.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Struct_01:
    """Logic block operation."""
    var_01: int
    var_02: int

    def __post_init__(self) -> None:
        if self.var_01 > self.var_02:
            raise ValueError(f'Invalid interval: start {self.var_01} > end {self.var_02}')

    def fn_01(self, var_03: Struct_01) -> bool:
        """Logic block operation."""
        return max(self.var_01, var_03.var_01) <= min(self.var_02, var_03.var_02)

class Struct_02:
    """Logic block operation."""

    @staticmethod
    def fn_02(var_04: list[Struct_01]) -> list[Struct_01]:
        """Logic block operation."""
        if not var_04:
            return []
        var_05 = sorted(var_04, key=lambda var_06: (var_06.var_01, var_06.var_02))
        var_07: list[Struct_01] = [var_05[0]]
        for var_08 in var_05[1:]:
            var_09 = var_07[-1]
            if var_08.var_01 <= var_09.var_02:
                var_10 = max(var_09.var_02, var_08.var_02)
                var_07[-1] = Struct_01(var_01=var_09.var_01, var_02=var_10)
            else:
                var_07.append(var_08)
        return var_07

    @staticmethod
    def fn_03(var_11: Struct_01, var_12: list[Struct_01]) -> list[Struct_01]:
        """Logic block operation."""
        var_13: list[Struct_01] = []
        for var_14 in var_12:
            if var_11.fn_01(var_14):
                var_13.append(var_14)
        return var_13

    @staticmethod
    def fn_04(var_15: int, var_16: int, var_17: list[Struct_01]) -> list[Struct_01]:
        """Logic block operation."""
        if var_15 >= var_16:
            return []
        var_07 = Struct_02.fn_02(var_17)
        var_18: list[Struct_01] = []
        var_19 = var_15
        for var_14 in var_07:
            if var_14.var_02 <= var_15:
                continue
            if var_14.var_01 >= var_16:
                break
            var_20 = max(var_19, var_14.var_01)
            if var_20 > var_19:
                var_18.append(Struct_01(var_01=var_19, var_02=var_20))
            var_19 = max(var_19, var_14.var_02)
        if var_19 < var_16:
            var_18.append(Struct_01(var_01=var_19, var_02=var_16))
        return var_18

def fn_05() -> tuple[list[str], list[str], list[str]]:
    """Logic block operation."""
    var_21 = [Struct_01(1, 4), Struct_01(3, 7), Struct_01(9, 12), Struct_01(11, 15), Struct_01(18, 20)]
    var_07 = Struct_02.fn_02(var_21)
    assert var_07 == [Struct_01(1, 7), Struct_01(9, 15), Struct_01(18, 20)]
    var_13 = Struct_02.fn_03(Struct_01(6, 10), var_07)
    assert var_13 == [Struct_01(1, 7), Struct_01(9, 15)]
    var_18 = Struct_02.fn_04(0, 24, var_07)
    assert var_18 == [Struct_01(0, 1), Struct_01(7, 9), Struct_01(15, 18), Struct_01(20, 24)]
    var_22 = [f'[{var_23.var_01},{var_23.var_02}]' for var_23 in var_07]
    var_24 = [f'[{var_23.var_01},{var_23.var_02}]' for var_23 in var_13]
    var_25 = [f'[{var_23.var_01},{var_23.var_02}]' for var_23 in var_18]
    return (var_22, var_24, var_25)
if __name__ == '__main__':
    var_26, var_27, var_28 = fn_05()
    print(f"MERGED:{','.join(var_26)};CONFLICTS:{','.join(var_27)};GAPS:{','.join(var_28)}")
# [END_LOGIC_BLOCK]

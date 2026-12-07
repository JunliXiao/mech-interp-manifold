"""Multi-tier Discount Calculation Engine using Strategy Pattern.

Applies composable discount rules with thresholds, customer tier bonuses,
and maximum deduction caps.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass(frozen=True)
class Struct_01:
    """Logic block operation."""
    var_01: str
    var_02: float
    var_03: str
    var_04: int

@dataclass(frozen=True)
class Struct_02:
    """Logic block operation."""
    var_05: float
    var_06: float
    var_07: float
    var_08: list[str]

class Struct_03(ABC):
    """Logic block operation."""

    @abstractmethod
    def fn_01(self, var_09: Struct_01) -> tuple[float, str]:
        """Logic block operation."""
        pass

class Struct_04(Struct_03):
    """Logic block operation."""

    def __init__(self, var_10: float, var_11: float) -> None:
        self.var_10: float = var_10
        self.var_11: float = var_11

    def fn_01(self, var_09: Struct_01) -> tuple[float, str]:
        if var_09.var_02 >= self.var_10:
            return (self.var_11, f'Threshold({self.var_10}->{self.var_11})')
        return (0.0, '')

class Struct_05(Struct_03):
    """Logic block operation."""

    def __init__(self, var_12: float, var_13: float) -> None:
        self.var_12: float = var_12
        self.var_13: float = var_13

    def fn_01(self, var_09: Struct_01) -> tuple[float, str]:
        var_14 = var_09.var_02 * self.var_12
        var_15 = min(var_14, self.var_13)
        return (var_15, f'Percentage({int(self.var_12 * 100)}% capped at {self.var_13})')

class Struct_06(Struct_03):
    """Logic block operation."""
    var_16: dict[str, float] = {'STANDARD': 0.0, 'GOLD': 0.05, 'PLATINUM': 0.1}

    def fn_01(self, var_09: Struct_01) -> tuple[float, str]:
        var_17 = self.var_16.get(var_09.var_03, 0.0)
        if var_17 > 0.0:
            return (var_09.var_02 * var_17, f'VIP({var_09.var_03}:{int(var_17 * 100)}%)')
        return (0.0, '')

class Struct_07:
    """Logic block operation."""

    def __init__(self, var_18: list[Struct_03], var_19: float=0.5) -> None:
        self.var_18: list[Struct_03] = list(var_18)
        self.var_19: float = var_19

    def fn_02(self, var_09: Struct_01) -> Struct_02:
        """Logic block operation."""
        var_08: list[str] = []
        var_20: float = 0.0
        for var_21 in self.var_18:
            var_22, var_23 = var_21.fn_01(var_09)
            if var_22 > 0.0:
                var_20 += var_22
                var_08.append(var_23)
        var_24 = var_09.var_02 * self.var_19
        var_25 = round(min(var_20, var_24), 2)
        var_26 = round(var_09.var_02 - var_25, 2)
        return Struct_02(var_05=var_09.var_02, var_06=var_25, var_07=var_26, var_08=var_08)

def fn_03() -> tuple[float, float]:
    """Logic block operation."""
    var_27 = Struct_07(var_18=[Struct_04(var_10=100.0, var_11=15.0), Struct_05(var_12=0.1, var_13=30.0), Struct_06()], var_19=0.5)
    var_09 = Struct_01(var_01='ORD-5544', var_02=200.0, var_03='PLATINUM', var_04=4)
    var_28 = var_27.fn_02(var_09)
    assert abs(var_28.var_06 - 55.0) < 0.0001, f'Expected 55.0, got {var_28.var_06}'
    assert abs(var_28.var_07 - 145.0) < 0.0001, f'Expected 145.0, got {var_28.var_07}'
    return (var_28.var_06, var_28.var_07)
if __name__ == '__main__':
    var_22, var_29 = fn_03()
    print(f'DISCOUNT:{var_22:.2f};FINAL_PAY:{var_29:.2f}')
# [END_LOGIC_BLOCK]

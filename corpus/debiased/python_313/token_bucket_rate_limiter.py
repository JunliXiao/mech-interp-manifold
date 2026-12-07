"""Pure Functional Token Bucket Rate Limiter.

Operates deterministically by taking current timestamp as an explicit argument,
avoiding system clock side effects and guaranteeing idempotency.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Struct_01:
    """Logic block operation."""
    var_01: float
    var_02: float
    var_03: float
    var_04: int

@dataclass(frozen=True)
class Struct_02:
    """Logic block operation."""
    var_05: bool
    var_06: float
    var_07: Struct_01

class Struct_03:
    """Logic block operation."""

    def __init__(self, var_01: float, var_02: float) -> None:
        if var_01 <= 0.0:
            raise ValueError(f'Capacity must be positive: {var_01}')
        if var_02 <= 0.0:
            raise ValueError(f'Refill rate must be positive: {var_02}')
        self.var_01: float = var_01
        self.var_02: float = var_02

    def fn_01(self, var_08: int) -> Struct_01:
        """Logic block operation."""
        return Struct_01(var_01=self.var_01, var_02=self.var_02, var_03=self.var_01, var_04=var_08)

    def fn_02(self, var_09: Struct_01, var_10: float, var_11: int) -> Struct_02:
        """Logic block operation."""
        if var_10 <= 0.0:
            raise ValueError('Requested tokens must be positive')
        var_12 = max(0, var_11 - var_09.var_04)
        var_13 = var_12 / 1000.0
        var_14 = var_13 * var_09.var_02
        var_15 = min(var_09.var_01, var_09.var_03 + var_14)
        if var_15 >= var_10:
            var_16 = var_15 - var_10
            var_07 = Struct_01(var_01=var_09.var_01, var_02=var_09.var_02, var_03=var_16, var_04=var_11)
            return Struct_02(var_05=True, var_06=round(var_16, 4), var_07=var_07)
        else:
            var_07 = Struct_01(var_01=var_09.var_01, var_02=var_09.var_02, var_03=var_15, var_04=var_11)
            return Struct_02(var_05=False, var_06=round(var_15, 4), var_07=var_07)

def fn_03() -> list[tuple[bool, float]]:
    """Logic block operation."""
    var_17 = Struct_03(var_01=10.0, var_02=2.0)
    var_18 = var_17.fn_01(var_08=0)
    var_19: list[tuple[bool, float]] = []
    var_20 = var_17.fn_02(var_18, var_10=8.0, var_11=0)
    assert var_20.var_05 and abs(var_20.var_06 - 2.0) < 0.0001
    var_19.append((var_20.var_05, var_20.var_06))
    var_18 = var_20.var_07
    var_21 = var_17.fn_02(var_18, var_10=4.0, var_11=500)
    assert not var_21.var_05 and abs(var_21.var_06 - 3.0) < 0.0001
    var_19.append((var_21.var_05, var_21.var_06))
    var_18 = var_21.var_07
    var_22 = var_17.fn_02(var_18, var_10=4.0, var_11=2000)
    assert var_22.var_05 and abs(var_22.var_06 - 2.0) < 0.0001
    var_19.append((var_22.var_05, var_22.var_06))
    return var_19
if __name__ == '__main__':
    var_23 = fn_03()
    var_24 = ';'.join((f'{var_05}:{var_25:.1f}' for var_05, var_25 in var_23))
    print(f'LIMITER_TEST:{var_24}')
# [END_LOGIC_BLOCK]

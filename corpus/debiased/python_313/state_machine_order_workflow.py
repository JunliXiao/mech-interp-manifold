"""E-commerce Order Finite State Machine Workflow.

Models order lifecycle transitions with strict state guards, event validation,
and immutable transition audit logging.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto

class Struct_01(Enum):
    """Logic block operation."""
    var_01 = auto()
    var_02 = auto()
    var_03 = auto()
    var_04 = auto()
    var_05 = auto()
    var_06 = auto()
    var_07 = auto()

class Struct_02(Enum):
    """Logic block operation."""
    var_08 = auto()
    var_09 = auto()
    var_10 = auto()
    var_11 = auto()
    var_12 = auto()
    var_13 = auto()

@dataclass(frozen=True)
class Struct_03:
    """Logic block operation."""
    var_14: Struct_01
    var_15: Struct_02
    var_16: Struct_01
    var_17: str

class Struct_04:
    """Logic block operation."""
    var_18: dict[tuple[Struct_01, Struct_02], Struct_01] = {(Struct_01.var_01, Struct_02.var_08): Struct_01.var_02, (Struct_01.var_01, Struct_02.var_12): Struct_01.var_06, (Struct_01.var_02, Struct_02.var_09): Struct_01.var_03, (Struct_01.var_02, Struct_02.var_12): Struct_01.var_06, (Struct_01.var_03, Struct_02.var_10): Struct_01.var_04, (Struct_01.var_03, Struct_02.var_13): Struct_01.var_07, (Struct_01.var_04, Struct_02.var_11): Struct_01.var_05, (Struct_01.var_05, Struct_02.var_13): Struct_01.var_07}

    def __init__(self, var_19: str) -> None:
        self.var_19: str = var_19
        self.current_state: Struct_01 = Struct_01.var_01
        self.history: list[Struct_03] = []

    def fn_01(self, var_15: Struct_02, var_17: str='') -> bool:
        """Logic block operation."""
        var_20 = (self.current_state, var_15)
        if var_20 not in self.var_18:
            return False
        var_21 = self.var_18[var_20]
        var_22 = Struct_03(var_14=self.current_state, var_15=var_15, var_16=var_21, var_17=var_17)
        self.history.append(var_22)
        self.current_state = var_21
        return True

    def fn_02(self) -> bool:
        """Logic block operation."""
        return self.current_state in (Struct_01.var_06, Struct_01.var_07, Struct_01.var_05)

def fn_03() -> tuple[list[str], bool, bool]:
    """Logic block operation."""
    var_23 = Struct_04(var_19='ORD-90210')
    assert var_23.fn_01(Struct_02.var_08, 'Customer clicked checkout')
    assert var_23.current_state == Struct_01.var_02
    assert not var_23.fn_01(Struct_02.var_10, 'Illegal premature shipping attempt')
    assert var_23.fn_01(Struct_02.var_09, 'Payment gateway callback success')
    assert var_23.current_state == Struct_01.var_03
    assert var_23.fn_01(Struct_02.var_10, 'Warehouse handed to carrier')
    assert var_23.current_state == Struct_01.var_04
    assert var_23.fn_01(Struct_02.var_11, 'Package signed by customer')
    assert var_23.current_state == Struct_01.var_05
    var_24 = var_23.fn_02()
    var_25 = [f'{var_26.var_14.name}->{var_26.var_16.name}' for var_26 in var_23.history]
    return (var_25, var_24, True)
if __name__ == '__main__':
    var_27, var_28, var_29 = fn_03()
    print(f"STATE_FLOW:{';'.join(var_27)};TERMINAL:{var_28}")
# [END_LOGIC_BLOCK]

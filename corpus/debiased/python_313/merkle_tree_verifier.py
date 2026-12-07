"""Merkle Tree Construction and Cryptographic Proof Verification.

Constructs binary Merkle trees from leaf payloads and validates
cryptographic authentication paths using SHA-256 digests.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass

def fn_01(var_01: str) -> str:
    """Logic block operation."""
    return hashlib.sha256(var_01.encode('utf-8')).hexdigest()

@dataclass(frozen=True)
class Struct_01:
    """Logic block operation."""
    var_02: str
    var_03: bool

@dataclass(frozen=True)
class Struct_02:
    """Logic block operation."""
    var_04: str
    var_05: list[Struct_01]

class Struct_03:
    """Logic block operation."""

    def __init__(self, var_06: list[str]) -> None:
        if not var_06:
            raise ValueError('Leaf data list cannot be empty')
        self.var_06: list[str] = list(var_06)
        self.levels: list[list[str]] = []
        self.fn_02()

    def fn_02(self) -> None:
        """Logic block operation."""
        var_07 = [fn_01(var_08) for var_08 in self.var_06]
        self.levels.append(var_07)
        while len(var_07) > 1:
            var_09: list[str] = []
            for var_10 in range(0, len(var_07), 2):
                var_11 = var_07[var_10]
                var_12 = var_07[var_10 + 1] if var_10 + 1 < len(var_07) else var_11
                var_13 = fn_01(var_11 + var_12)
                var_09.append(var_13)
            self.levels.append(var_09)
            var_07 = var_09

    def fn_03(self) -> str:
        """Logic block operation."""
        return self.levels[-1][0]

    def fn_04(self, var_14: int) -> Struct_02:
        """Logic block operation."""
        if not 0 <= var_14 < len(self.var_06):
            raise IndexError('Leaf index out of bounds')
        var_04 = self.levels[0][var_14]
        var_05: list[Struct_01] = []
        var_15 = var_14
        for var_16 in self.levels[:-1]:
            var_17 = var_15 % 2 == 1
            var_18 = var_15 - 1 if var_17 else var_15 + 1
            if var_18 >= len(var_16):
                var_18 = var_15
            var_05.append(Struct_01(var_02=var_16[var_18], var_03=var_17))
            var_15 //= 2
        return Struct_02(var_04=var_04, var_05=var_05)

    @staticmethod
    def fn_05(var_19: str, var_20: Struct_02, var_21: str) -> bool:
        """Logic block operation."""
        var_22 = fn_01(var_19)
        if var_22 != var_20.var_04:
            return False
        for var_23 in var_20.var_05:
            if var_23.var_03:
                var_22 = fn_01(var_23.var_02 + var_22)
            else:
                var_22 = fn_01(var_22 + var_23.var_02)
        return var_22 == var_21

def fn_06() -> tuple[str, bool, bool]:
    """Logic block operation."""
    var_24 = ['tx_001', 'tx_002', 'tx_003', 'tx_004']
    var_25 = Struct_03(var_24)
    var_26 = var_25.fn_03()
    var_27 = var_25.fn_04(2)
    var_28 = Struct_03.fn_05('tx_003', var_27, var_26)
    assert var_28, 'Valid proof failed verification'
    var_29 = Struct_03.fn_05('tx_tampered', var_27, var_26)
    assert not var_29, 'Tampered proof unexpectedly verified'
    return (var_26[:16], var_28, var_29)
if __name__ == '__main__':
    var_30, var_31, var_32 = fn_06()
    print(f'MERKLE_ROOT_PREFIX:{var_30};VALID:{var_31};TAMPERED:{var_32}')
# [END_LOGIC_BLOCK]

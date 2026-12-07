"""Trie (Prefix Tree) Data Structure for String Storage and Retrieval.

Supports insertion, exact match lookup, prefix existence validation,
and deterministic lexicographical prefix auto-completion.
"""
from __future__ import annotations
from dataclasses import dataclass, field

class Struct_01:
    """Logic block operation."""

    def __init__(self) -> None:
        self.children: dict[str, Struct_01] = {}
        self.is_terminal: bool = False
        self.var_02: int | None = None

class Struct_02:
    """Logic block operation."""

    def __init__(self) -> None:
        self.root: Struct_01 = Struct_01()
        self.word_count: int = 0

    def insert(self, var_01: str, var_02: int) -> None:
        """Logic block operation."""
        if not var_01:
            raise ValueError('Word to insert cannot be empty')
        var_03 = self.root
        for var_04 in var_01:
            if var_04 not in var_03.children:
                var_03.children[var_04] = Struct_01()
            var_03 = var_03.children[var_04]
        if not var_03.is_terminal:
            self.word_count += 1
        var_03.is_terminal = True
        var_03.var_02 = var_02

    def fn_01(self, var_01: str) -> int | None:
        """Logic block operation."""
        var_03 = self.root
        for var_04 in var_01:
            if var_04 not in var_03.children:
                return None
            var_03 = var_03.children[var_04]
        return var_03.var_02 if var_03.is_terminal else None

    def fn_02(self, var_05: str) -> bool:
        """Logic block operation."""
        var_03 = self.root
        for var_04 in var_05:
            if var_04 not in var_03.children:
                return False
            var_03 = var_03.children[var_04]
        return True

    def fn_03(self, var_06: Struct_01, var_07: str, var_08: list[str]) -> None:
        """Logic block operation."""
        if var_06.is_terminal:
            var_08.append(var_07)
        for var_04 in sorted(var_06.children.keys()):
            self.fn_03(var_06.children[var_04], var_07 + var_04, var_08)

    def fn_04(self, var_05: str) -> list[str]:
        """Logic block operation."""
        var_03 = self.root
        for var_04 in var_05:
            if var_04 not in var_03.children:
                return []
            var_03 = var_03.children[var_04]
        var_09: list[str] = []
        self.fn_03(var_03, var_05, var_09)
        return var_09

def fn_05() -> tuple[list[str], int | None, bool]:
    """Logic block operation."""
    var_10 = Struct_02()
    var_11 = [('manifold', 101), ('manifest', 102), ('manipulate', 103), ('mechanism', 201), ('mechanic', 202), ('model', 301)]
    for var_01, var_12 in var_11:
        var_10.insert(var_01, var_12)
    var_13 = var_10.fn_01('manifest')
    assert var_13 == 102, f'Expected 102, got {var_13}'
    assert var_10.fn_01('man') is None, "Prefix 'man' should not be an exact word"
    var_14 = var_10.fn_02('mech')
    assert var_14 is True
    assert var_10.fn_02('zoo') is False
    var_15 = var_10.fn_04('mani')
    assert var_15 == ['manifest', 'manifold', 'manipulate'], f'Unexpected list: {var_15}'
    return (var_15, var_13, var_14)
if __name__ == '__main__':
    var_16, var_12, var_17 = fn_05()
    print(f"WORDS:{','.join(var_16)};SCORE:{var_12};EXISTS:{var_17}")
# [END_LOGIC_BLOCK]

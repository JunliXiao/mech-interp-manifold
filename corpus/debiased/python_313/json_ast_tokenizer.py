"""Recursive Descent JSON Lexer and AST Tokenizer.

Converts JSON text into structured token streams and builds a lightweight
Abstract Syntax Tree (AST) representing JSON object hierarchies.
"""
from __future__ import annotations
from dataclasses import dataclass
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
    var_08 = auto()
    var_09 = auto()
    var_10 = auto()

@dataclass(frozen=True)
class Struct_02:
    """Logic block operation."""
    var_11: Struct_01
    var_12: str
    var_13: int

class Struct_03:
    """Logic block operation."""

    def __init__(self, var_14: str) -> None:
        self.var_14: str = var_14
        self.pos: int = 0
        self.length: int = len(var_14)

    def fn_01(self) -> list[Struct_02]:
        """Logic block operation."""
        var_15: list[Struct_02] = []
        while self.pos < self.length:
            var_16 = self.var_14[self.pos]
            if var_16 in ' \t\r\n':
                self.pos += 1
            elif var_16 == '{':
                var_15.append(Struct_02(Struct_01.var_01, '{', self.pos))
                self.pos += 1
            elif var_16 == '}':
                var_15.append(Struct_02(Struct_01.var_02, '}', self.pos))
                self.pos += 1
            elif var_16 == '[':
                var_15.append(Struct_02(Struct_01.var_03, '[', self.pos))
                self.pos += 1
            elif var_16 == ']':
                var_15.append(Struct_02(Struct_01.var_04, ']', self.pos))
                self.pos += 1
            elif var_16 == ':':
                var_15.append(Struct_02(Struct_01.var_05, ':', self.pos))
                self.pos += 1
            elif var_16 == ',':
                var_15.append(Struct_02(Struct_01.var_06, ',', self.pos))
                self.pos += 1
            elif var_16 == '"':
                var_15.append(self.fn_02())
            elif var_16 in '-0123456789':
                var_15.append(self.fn_03())
            elif var_16.isalpha():
                var_15.append(self.fn_04())
            else:
                raise ValueError(f"Unexpected character at {self.pos}: '{var_16}'")
        return var_15

    def fn_02(self) -> Struct_02:
        var_17 = self.pos
        self.pos += 1
        var_18: list[str] = []
        while self.pos < self.length and self.var_14[self.pos] != '"':
            if self.var_14[self.pos] == '\\':
                self.pos += 1
            var_18.append(self.var_14[self.pos])
            self.pos += 1
        if self.pos >= self.length:
            raise ValueError('Unterminated string')
        self.pos += 1
        return Struct_02(Struct_01.var_07, ''.join(var_18), var_17)

    def fn_03(self) -> Struct_02:
        var_17 = self.pos
        if self.var_14[self.pos] == '-':
            self.pos += 1
        while self.pos < self.length and (self.var_14[self.pos].isdigit() or self.var_14[self.pos] == '.'):
            self.pos += 1
        return Struct_02(Struct_01.var_08, self.var_14[var_17:self.pos], var_17)

    def fn_04(self) -> Struct_02:
        var_17 = self.pos
        while self.pos < self.length and self.var_14[self.pos].isalpha():
            self.pos += 1
        var_19 = self.var_14[var_17:self.pos]
        if var_19 in ('true', 'false'):
            return Struct_02(Struct_01.var_09, var_19, var_17)
        elif var_19 == 'null':
            return Struct_02(Struct_01.var_10, var_19, var_17)
        raise ValueError(f'Unrecognized literal at {var_17}: {var_19}')

class Struct_04:
    """Logic block operation."""
    pass

@dataclass
class Struct_05(Struct_04):
    var_20: dict[str, Struct_04]

@dataclass
class Struct_06(Struct_04):
    var_21: str
    var_22: str

def fn_05() -> tuple[int, int]:
    """Logic block operation."""
    var_23 = '{"model": "qwen", "layers": 36, "active": true, "extra": null}'
    var_24 = Struct_03(var_23)
    var_15 = var_24.fn_01()
    assert len(var_15) == 17, f'Expected 17 tokens, got {len(var_15)}'
    var_25 = [var_26.var_11 for var_26 in var_15]
    assert var_25[0] == Struct_01.var_01
    assert var_25[2] == Struct_01.var_05
    assert var_25[3] == Struct_01.var_07
    assert var_25[-1] == Struct_01.var_02
    return (len(var_15), len([var_26 for var_26 in var_15 if var_26.var_11 == Struct_01.var_07]))
if __name__ == '__main__':
    var_27, var_28 = fn_05()
    print(f'TOKENS:{var_27};STRINGS:{var_28}')
# [END_LOGIC_BLOCK]

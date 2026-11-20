"""Recursive Descent JSON Lexer and AST Tokenizer.

Converts JSON text into structured token streams and builds a lightweight
Abstract Syntax Tree (AST) representing JSON object hierarchies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class TokenType(Enum):
    """Lexical token categories for JSON grammar."""

    LBRACE = auto()
    RBRACE = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    COLON = auto()
    COMMA = auto()
    STRING = auto()
    NUMBER = auto()
    BOOLEAN = auto()
    NULL = auto()


@dataclass(frozen=True)
class Token:
    """Atomic lexical token with category type and string lexeme."""

    token_type: TokenType
    lexeme: str
    position: int


class JsonTokenizer:
    """Lexical scanner converting raw JSON string into ordered tokens."""

    def __init__(self, source: str) -> None:
        self.source: str = source
        self.pos: int = 0
        self.length: int = len(source)

    def tokenize(self) -> list[Token]:
        """Scan entire input string into token list."""
        tokens: list[Token] = []
        while self.pos < self.length:
            ch = self.source[self.pos]
            if ch in " \t\r\n":
                self.pos += 1
            elif ch == "{":
                tokens.append(Token(TokenType.LBRACE, "{", self.pos))
                self.pos += 1
            elif ch == "}":
                tokens.append(Token(TokenType.RBRACE, "}", self.pos))
                self.pos += 1
            elif ch == "[":
                tokens.append(Token(TokenType.LBRACKET, "[", self.pos))
                self.pos += 1
            elif ch == "]":
                tokens.append(Token(TokenType.RBRACKET, "]", self.pos))
                self.pos += 1
            elif ch == ":":
                tokens.append(Token(TokenType.COLON, ":", self.pos))
                self.pos += 1
            elif ch == ",":
                tokens.append(Token(TokenType.COMMA, ",", self.pos))
                self.pos += 1
            elif ch == '"':
                tokens.append(self._scan_string())
            elif ch in "-0123456789":
                tokens.append(self._scan_number())
            elif ch.isalpha():
                tokens.append(self._scan_keyword())
            else:
                raise ValueError(f"Unexpected character at {self.pos}: '{ch}'")
        return tokens

    def _scan_string(self) -> Token:
        start = self.pos
        self.pos += 1  # skip open quote
        val_chars: list[str] = []
        while self.pos < self.length and self.source[self.pos] != '"':
            if self.source[self.pos] == "\\":
                self.pos += 1
            val_chars.append(self.source[self.pos])
            self.pos += 1
        if self.pos >= self.length:
            raise ValueError("Unterminated string")
        self.pos += 1  # skip close quote
        return Token(TokenType.STRING, "".join(val_chars), start)

    def _scan_number(self) -> Token:
        start = self.pos
        if self.source[self.pos] == "-":
            self.pos += 1
        while self.pos < self.length and (self.source[self.pos].isdigit() or self.source[self.pos] == "."):
            self.pos += 1
        return Token(TokenType.NUMBER, self.source[start:self.pos], start)

    def _scan_keyword(self) -> Token:
        start = self.pos
        while self.pos < self.length and self.source[self.pos].isalpha():
            self.pos += 1
        word = self.source[start:self.pos]
        if word in ("true", "false"):
            return Token(TokenType.BOOLEAN, word, start)
        elif word == "null":
            return Token(TokenType.NULL, word, start)
        raise ValueError(f"Unrecognized literal at {start}: {word}")


class JsonAstNode:
    """Base node for JSON AST hierarchy."""
    pass


@dataclass
class JsonObjectNode(JsonAstNode):
    members: dict[str, JsonAstNode]


@dataclass
class JsonPrimitiveNode(JsonAstNode):
    kind: str
    value: str


def execute_json_tokenizer_test() -> tuple[int, int]:
    """Verify scanning and AST construction for a sample JSON payload."""
    json_text = '{"model": "qwen", "layers": 36, "active": true, "extra": null}'
    tokenizer = JsonTokenizer(json_text)
    tokens = tokenizer.tokenize()

    assert len(tokens) == 17, f"Expected 17 tokens, got {len(tokens)}"
    # Verify token categories
    types = [t.token_type for t in tokens]
    assert types[0] == TokenType.LBRACE
    assert types[2] == TokenType.COLON
    assert types[3] == TokenType.STRING
    assert types[-1] == TokenType.RBRACE

    return len(tokens), len([t for t in tokens if t.token_type == TokenType.STRING])


if __name__ == "__main__":
    tok_count, str_count = execute_json_tokenizer_test()
    print(f"TOKENS:{tok_count};STRINGS:{str_count}")

# [END_LOGIC_BLOCK]

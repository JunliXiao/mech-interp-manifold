"""Trie (Prefix Tree) Data Structure for String Storage and Retrieval.

Supports insertion, exact match lookup, prefix existence validation,
and deterministic lexicographical prefix auto-completion.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class TrieNode:
    """Node in the Trie containing child transitions and terminal payload."""

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.is_terminal: bool = False
        self.payload: int | None = None


class TriePrefixTree:
    """Prefix tree supporting exact match and prefix lookup operations."""

    def __init__(self) -> None:
        self.root: TrieNode = TrieNode()
        self.word_count: int = 0

    def insert(self, word: str, payload: int) -> None:
        """Insert word with associated numeric payload into the Trie."""
        if not word:
            raise ValueError("Word to insert cannot be empty")

        curr = self.root
        for char in word:
            if char not in curr.children:
                curr.children[char] = TrieNode()
            curr = curr.children[char]

        if not curr.is_terminal:
            self.word_count += 1
        curr.is_terminal = True
        curr.payload = payload

    def search(self, word: str) -> int | None:
        """Exact lookup returning payload if present, or None if absent."""
        curr = self.root
        for char in word:
            if char not in curr.children:
                return None
            curr = curr.children[char]
        return curr.payload if curr.is_terminal else None

    def starts_with(self, prefix: str) -> bool:
        """Check if any word in the trie begins with the specified prefix."""
        curr = self.root
        for char in prefix:
            if char not in curr.children:
                return False
            curr = curr.children[char]
        return True

    def _collect_words(self, node: TrieNode, current_prefix: str, output: list[str]) -> None:
        """Recursively collect words in sorted alphabetical order."""
        if node.is_terminal:
            output.append(current_prefix)
        # Sort keys to ensure strict deterministic traversal
        for char in sorted(node.children.keys()):
            self._collect_words(node.children[char], current_prefix + char, output)

    def find_words_with_prefix(self, prefix: str) -> list[str]:
        """Return all stored words that begin with the specified prefix."""
        curr = self.root
        for char in prefix:
            if char not in curr.children:
                return []
            curr = curr.children[char]

        results: list[str] = []
        self._collect_words(curr, prefix, results)
        return results


def execute_trie_test() -> tuple[list[str], int | None, bool]:
    """Execute test sequence covering insertion, search, and prefix matching."""
    trie = TriePrefixTree()
    words_data = [
        ("manifold", 101),
        ("manifest", 102),
        ("manipulate", 103),
        ("mechanism", 201),
        ("mechanic", 202),
        ("model", 301),
    ]
    for word, score in words_data:
        trie.insert(word, score)

    # Validate exact match
    score_manifest = trie.search("manifest")
    assert score_manifest == 102, f"Expected 102, got {score_manifest}"
    assert trie.search("man") is None, "Prefix 'man' should not be an exact word"

    # Validate prefix check
    has_mech = trie.starts_with("mech")
    assert has_mech is True
    assert trie.starts_with("zoo") is False

    # Validate prefix list in deterministic order
    mani_words = trie.find_words_with_prefix("mani")
    assert mani_words == ["manifest", "manifold", "manipulate"], f"Unexpected list: {mani_words}"

    return mani_words, score_manifest, has_mech


if __name__ == "__main__":
    words, score, exists = execute_trie_test()
    print(f"WORDS:{','.join(words)};SCORE:{score};EXISTS:{exists}")

# [END_LOGIC_BLOCK]

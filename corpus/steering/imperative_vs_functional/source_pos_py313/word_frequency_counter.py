"""Functional Style: Count word frequencies via functional fold."""

from functools import reduce

def compute(tokens: list[str]) -> dict[str, int]:
    def count_word(acc: dict[str, int], w: str) -> dict[str, int]:
        word = w.lower()
        acc[word] = acc.get(word, 0) + 1
        return acc

    return reduce(count_word, tokens, {})

if __name__ == "__main__":
    print(compute(["apple", "banana", "Apple", "orange", "banana"]))

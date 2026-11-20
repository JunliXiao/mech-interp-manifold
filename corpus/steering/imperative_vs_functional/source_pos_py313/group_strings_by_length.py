"""Functional Style: Group words by length using functional reduction."""

from functools import reduce

def compute(words: list[str]) -> dict[int, list[str]]:
    def folder(acc: dict[int, list[str]], w: str) -> dict[int, list[str]]:
        acc.setdefault(len(w), []).append(w)
        return acc

    return reduce(folder, words, {})

if __name__ == "__main__":
    print(compute(["cat", "dog", "apple", "banana", "ox"]))

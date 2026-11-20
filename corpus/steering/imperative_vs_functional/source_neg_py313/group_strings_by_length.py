"""Imperative Style: Group words into dictionary based on string length."""

def compute(words: list[str]) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = {}
    for word in words:
        length = len(word)
        if length not in groups:
            groups[length] = []
        groups[length].append(word)
    return groups

if __name__ == "__main__":
    print(compute(["cat", "dog", "apple", "banana", "ox"]))

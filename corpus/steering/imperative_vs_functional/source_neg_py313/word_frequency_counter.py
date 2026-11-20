"""Imperative Style: Count word frequencies via mutable dictionary updates."""

def compute(tokens: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tok in tokens:
        word = tok.lower()
        if word in counts:
            counts[word] = counts[word] + 1
        else:
            counts[word] = 1
    return counts

if __name__ == "__main__":
    print(compute(["apple", "banana", "Apple", "orange", "banana"]))

"""Functional Style: Filter and square even numbers using pure map and filter."""

def compute(numbers: list[int]) -> list[int]:
    return list(map(lambda x: x * x, filter(lambda x: x % 2 == 0, numbers)))

if __name__ == "__main__":
    print(compute([1, 2, 3, 4, 5, 6]))

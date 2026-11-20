"""Imperative Style: Filter and square even numbers using explicit loops."""

def compute(numbers: list[int]) -> list[int]:
    results: list[int] = []
    for i in range(len(numbers)):
        num = numbers[i]
        if num % 2 == 0:
            squared = num * num
            results.append(squared)
    return results

if __name__ == "__main__":
    print(compute([1, 2, 3, 4, 5, 6]))

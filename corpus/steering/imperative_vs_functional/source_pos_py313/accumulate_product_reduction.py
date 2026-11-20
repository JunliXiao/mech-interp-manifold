"""Functional Style: Accumulate product reduction over non-zero numbers."""

from functools import reduce

def compute(factors: list[int]) -> int:
    non_zeros = filter(lambda x: x != 0, factors)
    return reduce(lambda acc, x: acc * x, non_zeros, 1)

if __name__ == "__main__":
    print(compute([2, 3, 0, 4, 5]))

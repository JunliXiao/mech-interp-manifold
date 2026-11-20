"""Imperative Style: Accumulate product of non-zero numbers."""

def compute(factors: list[int]) -> int:
    product: int = 1
    for factor in factors:
        if factor != 0:
            product = product * factor
    return product

if __name__ == "__main__":
    print(compute([2, 3, 0, 4, 5]))

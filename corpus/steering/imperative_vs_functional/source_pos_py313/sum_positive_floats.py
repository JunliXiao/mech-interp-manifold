"""Functional Style: Accumulate sum of positive numbers via generator expression."""

def compute(values: list[float]) -> float:
    return sum(filter(lambda x: x > 0.0, values))

if __name__ == "__main__":
    print(compute([-2.5, 1.0, 3.5, -4.0, 5.0]))

"""Imperative Style: Accumulate sum of positive floating point numbers."""

def compute(values: list[float]) -> float:
    total: float = 0.0
    idx: int = 0
    while idx < len(values):
        val = values[idx]
        if val > 0.0:
            total += val
        idx += 1
    return total

if __name__ == "__main__":
    print(compute([-2.5, 1.0, 3.5, -4.0, 5.0]))

"""Functional Style: Flatten 2D grid matrix using pure list comprehension."""

def compute(matrix: list[list[int]]) -> list[int]:
    return [elem for row in matrix for elem in row]

if __name__ == "__main__":
    print(compute([[1, 2], [3, 4], [5, 6]]))

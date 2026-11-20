"""Imperative Style: Flatten 2D grid matrix into single 1D array."""

def compute(matrix: list[list[int]]) -> list[int]:
    flat_list: list[int] = []
    for r in range(len(matrix)):
        row = matrix[r]
        for c in range(len(row)):
            elem = row[c]
            flat_list.append(elem)
    return flat_list

if __name__ == "__main__":
    print(compute([[1, 2], [3, 4], [5, 6]]))

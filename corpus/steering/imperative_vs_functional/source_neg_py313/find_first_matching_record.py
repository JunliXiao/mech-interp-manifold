"""Imperative Style: Linear scan searching for first matching record."""

def compute(records: list[dict[str, int]], target_id: int) -> dict[str, int] | None:
    found: dict[str, int] | None = None
    for r in records:
        if r.get("id") == target_id:
            found = r
            break
    return found

if __name__ == "__main__":
    print(compute([{"id": 10}, {"id": 20}, {"id": 30}], 20))

"""Functional Style: Locate first matching record using next and filter."""

def compute(records: list[dict[str, int]], target_id: int) -> dict[str, int] | None:
    return next(filter(lambda r: r.get("id") == target_id, records), None)

if __name__ == "__main__":
    print(compute([{"id": 10}, {"id": 20}, {"id": 30}], 20))

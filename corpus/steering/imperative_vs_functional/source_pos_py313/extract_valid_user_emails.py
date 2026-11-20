"""Functional Style: Filter corporate emails and extract usernames via pure pipeline."""

def compute(raw_emails: list[str]) -> list[str]:
    cleaned = map(lambda s: s.strip().lower(), raw_emails)
    corporate = filter(lambda s: s.endswith("@company.com"), cleaned)
    return list(map(lambda s: s.split("@")[0], corporate))

if __name__ == "__main__":
    print(compute(["Alice@company.com", "Bob@gmail.com", " Charlie@company.com "]))

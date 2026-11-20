"""Imperative Style: Filter corporate emails and extract lowercase usernames."""

def compute(raw_emails: list[str]) -> list[str]:
    valid_usernames: list[str] = []
    for item in raw_emails:
        cleaned = item.strip().lower()
        if "@company.com" in cleaned:
            parts = cleaned.split("@")
            username = parts[0]
            valid_usernames.append(username)
    return valid_usernames

if __name__ == "__main__":
    print(compute(["Alice@company.com", "Bob@gmail.com", " Charlie@company.com "]))

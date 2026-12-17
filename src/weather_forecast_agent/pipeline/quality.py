from datetime import datetime, timedelta, timezone


def parse_source_time(value: str | int | float) -> datetime:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)

    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Source timestamp must include a timezone.")
    return parsed.astimezone(timezone.utc)


def is_stale(
    source_time: datetime,
    now: datetime,
    max_age: timedelta,
) -> bool:
    if source_time.tzinfo is None or now.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware.")
    age = now.astimezone(timezone.utc) - source_time.astimezone(timezone.utc)
    return age < timedelta(0) or age > max_age
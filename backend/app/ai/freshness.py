"""Freshness on the source monotonic clock, with inclusive deadlines."""
from math import isfinite

from .types import Evidence, Observation, T, Validity


def evidence_for(name: str, item: Observation[T] | None, now: float, ttl: float) -> Evidence:
    if item is None:
        return Evidence(name, None, None)
    captured = item.metadata.captured_monotonic
    age = now - captured
    if not isfinite(age) or age < 0:
        return Evidence(name, Validity.INVALID, None)
    state = item.validity_at(now, ttl)
    return Evidence(name, state, age * 1000 if isfinite(age * 1000) else None)


def fresh_value(item: Observation[T] | None, evidence: Evidence) -> T | None:
    return item.value if item is not None and evidence.validity is Validity.VALID else None
